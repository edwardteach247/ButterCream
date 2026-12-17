//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::atomic::{AtomicU64, Ordering};

use larp_shader::{ResourceType, RootType, UsedResource};

use crate::askwhy::{Ask, Who};
use crate::descriptor::View;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;
use crate::tablefill::Described;

/// A root argument as the title set it.
#[derive(Debug, Clone, Copy, Default)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    /// Root 32-bit constants (backing dwords live in reusable `State::root_constants`).
    Constants,
    /// A root view's GPU address, and the size the engine's setter stored
    /// for it right before the bind (`crate::rootsize`; 0: none).
    View(u64, u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

const FF_TOPOLOGY: u16 = 1 << 0;
const FF_VIEWPORTS: u16 = 1 << 1;
const FF_SCISSORS: u16 = 1 << 2;
const FF_BLEND: u16 = 1 << 3;
const FF_STENCIL: u16 = 1 << 4;
const FF_DEPTH_BOUNDS: u16 = 1 << 5;
const FF_TARGETS: u16 = 1 << 6;
const FF_SHADING_RATE: u16 = 1 << 7;
const FF_SHADING_RATE_IMG: u16 = 1 << 8;

#[inline]
fn viewports_eq(a: &[D3D12_VIEWPORT], b: &[D3D12_VIEWPORT]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b.iter()).all(|(x, y)| {
            x.TopLeftX.to_bits() == y.TopLeftX.to_bits()
                && x.TopLeftY.to_bits() == y.TopLeftY.to_bits()
                && x.Width.to_bits() == y.Width.to_bits()
                && x.Height.to_bits() == y.Height.to_bits()
                && x.MinDepth.to_bits() == y.MinDepth.to_bits()
                && x.MaxDepth.to_bits() == y.MaxDepth.to_bits()
        })
}

#[inline]
fn rects_eq(a: &[RECT], b: &[RECT]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b.iter()).all(|(x, y)| {
            x.left == y.left && x.top == y.top && x.right == y.right && x.bottom == y.bottom
        })
}

#[inline]
fn f32_array_eq<const N: usize>(a: &[f32; N], b: &[f32; N]) -> bool {
    a.iter().zip(b.iter()).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Lock-free per-`State` bump slab for `t252` descriptor table lists: leases a
/// single 64 KiB slice from `HostList::scratch_view_aligned` and sub-allocates
/// 16-byte-aligned table lists in ~4 integer instructions without locking
/// `HostList::scratch` ~10k times/frame.
const TABLE_SLAB_BYTES: u64 = 64 << 10;

struct TableSlab {
    list_id: u64,
    heap_key: usize,
    chunk: usize,
    base_offset: u64,
    used: u64,
    cap: u64,
    data: *mut u8,
    /// `quad_abs + 1` when carved from the unified 32 MiB ReBAR `SlotTableRing`
    /// (`0` when backed by a per-`HostList` `Scratch` chunk).
    ring_quad_abs: u64,
}

impl Default for TableSlab {
    fn default() -> Self {
        Self {
            list_id: 0,
            heap_key: 0,
            chunk: 0,
            base_offset: 0,
            used: 0,
            cap: 0,
            data: std::ptr::null_mut(),
            ring_quad_abs: 0,
        }
    }
}

// SAFETY: `TableSlab` is only dereferenced by the single thread recording into
// its owning `State`, and cleared before `State` is recycled or moved across
// threads (`State::clear_into`, `State::replay`).
unsafe impl Send for TableSlab {}

impl TableSlab {
    #[inline]
    fn clear(&mut self) {
        self.list_id = 0;
        self.heap_key = 0;
        self.chunk = 0;
        self.base_offset = 0;
        self.used = 0;
        self.cap = 0;
        self.data = std::ptr::null_mut();
        self.ring_quad_abs = 0;
    }
}

/// Per-stage bind fast-skip cache for consecutive draws sharing the exact same
/// pipeline stage, descriptor tables, heap, `stage::moved()`, and `seen` counts.
const STAGE_BIND_PERSISTENT_MAX: usize = 4;
const STAGE_BIND_MADE_MAX: usize = 8;
const STAGE_BIND_WAYS: usize = 4;
#[cfg(not(feature = "diagnostics"))]
const STAGE_BIND_DEFAULT_WAYS: usize = 0;

#[cfg(not(feature = "diagnostics"))]
struct StageBindCacheInsert<'a> {
    bl: BoundLists<'a>,
    plan: &'a crate::pipeline::host::Plan,
    compute: bool,
    bind_idx: usize,
    stage_idx: usize,
    cache_ways: usize,
    list_id: u64,
    pso_raw: usize,
    now: Counts,
    shift_epoch: u64,
    list_view_ptr: u64,
    made_mask: u64,
    made_offsets: &'a [u32; MADE_INLINE_SLOTS],
}

#[cfg_attr(feature = "diagnostics", allow(dead_code))]
#[derive(Clone, Copy)]
struct StageBindCache {
    list_id: u64,
    part: u64,
    live: u64,
    heap_key: usize,
    pso_raw: usize,
    stage_idx: u8,
    table_gen: u64,
    constants_gen: u64,
    has_indexed: bool,
    counts: Counts,
    shift_epoch: u64,
    persistent_len: u8,
    persistent: [(u32, u64); STAGE_BIND_PERSISTENT_MAX],
    list_view_ptr: u64,
    made_mask: u64,
    made_len: u8,
    made: [(u8, u32); STAGE_BIND_MADE_MAX],
}

impl Default for StageBindCache {
    fn default() -> Self {
        Self {
            list_id: 0,
            part: 0,
            live: 0,
            heap_key: 0,
            pso_raw: 0,
            stage_idx: 0,
            table_gen: 0,
            constants_gen: 0,
            has_indexed: false,
            counts: Counts::default(),
            shift_epoch: 0,
            persistent_len: 0,
            persistent: [(0, 0); STAGE_BIND_PERSISTENT_MAX],
            list_view_ptr: 0,
            made_mask: 0,
            made_len: 0,
            made: [(0, 0); STAGE_BIND_MADE_MAX],
        }
    }
}

/// Active associativity of `State::stage_bind_cache` (`LARP_STAGE_CACHE_WAYS=0..=4`,
/// default `0` / disabled since Tracy profiling showed a 99.42% miss rate on
/// transient tables while inline storage bloated `State` by ~10 KiB and hurt
/// `land: lists reset`). Opt-in via `LARP_STAGE_CACHE_WAYS=1..=4`.
#[cfg(not(feature = "diagnostics"))]
#[inline(always)]
fn stage_cache_ways() -> usize {
    static WAYS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(u8::MAX);
    let w = WAYS.load(Ordering::Relaxed);
    if w != u8::MAX {
        return usize::from(w);
    }
    #[cold]
    #[inline(never)]
    fn init() -> usize {
        let w = std::env::var("LARP_STAGE_CACHE_WAYS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(STAGE_BIND_DEFAULT_WAYS, |n| n.min(STAGE_BIND_WAYS)) as u8;
        WAYS.store(w, Ordering::Relaxed);
        usize::from(w)
    }
    init()
}

const MADE_INLINE_SLOTS: usize = 16;

#[inline]
fn find_made_offset(made: &[(u8, u32)], slot: u8) -> Option<u32> {
    for &(s, off) in made {
        if s == slot {
            return Some(off);
        }
    }
    None
}

/// Default ON (`LARP_PRECISE_GFX_UAV_STAGE=0` disables): mark `STAGE_GFX_UAV`
/// only for graphics pipelines whose shaders actually store to buffer or image
/// UAVs (`HostPipeline::any_uav_writes`), restoring `narrow_barriers` precision
/// across thousands of read-only G-buffer/shadow draws per frame.
#[inline(always)]
fn precise_gfx_uav_stage() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| {
            let on = !std::env::var("LARP_PRECISE_GFX_UAV_STAGE").is_ok_and(|v| {
                matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
            });
            tracing::info!(on, "draw: precise graphics UAV stage tracking (LARP_PRECISE_GFX_UAV_STAGE)");
            on
        });
        STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
        on
    }
    init()
}

/// Default ON (`LARP_SHARED_TABLE_READS=0` disables): when stage 0 of a
/// multi-stage graphics pipeline builds/stands a root descriptor table shared
/// with a later stage, pre-ready the union of both stages' `named_bits` in one
/// `stand()` pass so stage 1 hits `fast_placed`.
#[cfg(not(feature = "diagnostics"))]
#[inline(always)]
fn shared_table_reads_enabled() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| {
            let on = !std::env::var("LARP_SHARED_TABLE_READS").is_ok_and(|v| {
                matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
            });
            tracing::info!(on, "draw: shared multi-stage table pre-readiness (LARP_SHARED_TABLE_READS)");
            on
        });
        STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
        on
    }
    init()
}

/// Outlined `AtomicU8` mirror of `crate::w4::stats_on()` so `std::env::var_os`
/// never inlines into `State::bind_inner`.
#[inline(always)]
fn w4_stats_on_fast() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        let on = crate::w4::stats_on();
        STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
        on
    }
    init()
}

#[inline(always)]
fn mesh_rest_on_fast() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        let on = crate::mesh_rest::mode() != crate::mesh_rest::Mode::Off;
        STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
        on
    }
    init()
}

#[inline(always)]
fn mesh_rest_direct_fast() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        let on = crate::mesh_rest::rest_direct();
        STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
        on
    }
    init()
}

#[inline(always)]
fn cull_wait_chain_fast() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        let on = crate::cullfirst::cull_wait_chain();
        STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
        on
    }
    init()
}

#[inline(always)]
fn fsr_reactive_enabled_fast() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        let on = crate::fsr_reactive::enabled();
        STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
        on
    }
    init()
}

#[inline(always)]
fn dlss_wanted_fast() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        let on = crate::dlss::wanted();
        STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
        on
    }
    init()
}

/// Only AMD FidelityFX FSR (`ffx::Library::Amd`) consumes `fsr_reactive` snapshots
/// (`fsr.rs`); when `OWN` is active without NGX, `dlss::create_context` can fall
/// back to AMD FSR if the title invokes FidelityFX itself.
#[inline(always)]
const fn fsr_reactive_upscaler_needs_capture(upscaler: u32, has_ngx: bool, fsr_ready: bool) -> bool {
    fsr_ready && (upscaler == crate::dlss::FSR || (upscaler == crate::dlss::OWN && !has_ngx))
}

/// True only when `LARP_FSR_REACTIVE` is enabled AND AMD FSR can actually run
/// for the current upscaler choice (live-updates on F10 upscaler toggles).
/// Avoids blocking graphics MDEI or calling `before_target_draw` under DLSS,
/// DLSS-RR, XeSS, DittoSR, or `LARP_INFINITE_GPU_SIM`.
#[inline(always)]
fn fsr_reactive_active() -> bool {
    if !fsr_reactive_enabled_fast() || !dlss_wanted_fast() {
        return false;
    }
    let u = crate::dlss::upscaler();
    if u != crate::dlss::FSR && u != crate::dlss::OWN {
        return false;
    }
    fsr_reactive_upscaler_needs_capture(
        u,
        crate::dlss::ngx().is_some(),
        crate::fsr::ready(crate::ffx::Library::Amd),
    )
}

/// Default ON (`LARP_DRAW_DIRTY_SKIP=0` disables): zero-dirty fast path in
/// `State::execute_indirect` that skips `prepare_with_pipeline` when graphics
/// state, host pipeline, epochs, persistent table writes, and plane-pass state
/// are completely unchanged since the previous eligible draw on this list.
#[cfg(not(feature = "diagnostics"))]
#[inline(always)]
fn draw_dirty_skip_enabled() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| {
            let on = !std::env::var("LARP_DRAW_DIRTY_SKIP").is_ok_and(|v| {
                matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
            });
            tracing::info!(on, "draw: zero-dirty ExecuteIndirect prepare skip (LARP_DRAW_DIRTY_SKIP)");
            on
        });
        STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
        on
    }
    init()
}

/// Default ON (`LARP_BATCH_RECT_EXPAND=0` disables): on a `RectIndirectCache`
/// miss for a single GPU-owned `DRAW` rect record (`kind == 0`, `stride == 16`,
/// `max == 1`, `count.is_none()`), batch-expand up to 128 contiguous records
/// within the backing shadow in one compute dispatch so subsequent draws hit
/// `RectIndirectCache` with zero extra dispatches or clamp barriers.
#[inline(always)]
fn batch_rect_expand_enabled() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| {
            let on = !std::env::var("LARP_BATCH_RECT_EXPAND").is_ok_and(|v| {
                matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
            });
            tracing::info!(on, "draw: batched zero-GS indirect rect expansion (LARP_BATCH_RECT_EXPAND)");
            on
        });
        STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
        on
    }
    init()
}

const RECT_INDIRECT_CACHE_SLOTS: usize = 16;

/// What a depth view does with its texture ([`depth_state`]): writes it
/// or only tests it, as the legacy state of each
/// (`crate::host::HostList::uses`).
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;

#[cfg(feature = "diagnostics")]
thread_local! {
    /// The grid of pixels last read after a draw on this thread
    /// (`State::cells_after`): the host list, the target and the grid's
    /// first slot. The next draw there takes it as its "before".
    static CELLS_READ: std::cell::Cell<(usize, usize, u64)> = const { std::cell::Cell::new((0, 0, 0)) };
}

/// The pixel shaders of the title's decoration bake (the title:
/// `PS_BakeDecorations_*`), by the first 16 hex digits of their hash as the
/// frame listings print it. They draw into a 256x256 corner of 2048x2048
/// targets and name no texture in a table.
pub(crate) const BAKE_PIXEL_SHADERS: [&str; 12] = [
    // PS_BakeDecorations_*
    "c0a7fe77b1862e10",
    "0d1575a396dfe513",
    "b7cfd8dda91ebb6b",
    "280967ad158cee0b",
    // PS_DecorationBlend_* (one-time character decoration passes, #335)
    "fcee612943c008e0",
    "d126bcae5d5d8d26",
    // One-time env BRDF / area light / hair phase LUT integration (e4d137db, #335):
    // dropped once, these targets stay zeroed (black skin, crushed interiors).
    "a467d848ace5810d",
    "8992ac65c3b6b5eb",
    "f9b6e2728e0628b0",
    "1b86ffadd1d70850",
    "8919e24c5ce2816a",
    "2a0d503ba0532798",
];

// A buffer range a shader names through an unordered access view is given
// to shaders as written (snapshot before the submission, compare and write
// back after) only if that shader's code can store to buffers. The title
// binds buffers its shaders only read through such views, and every range
// declared costs a snapshot and a compare of its bytes: 3.97 GB a frame in
// 31 submissions, 0.49 s of snapshots and 0.28 s of comparing.

/// What the quad sample mask does to a draw ([`State::quad_class`]).
#[derive(Clone, Copy)]
enum Quad {
    /// Every pixel of the quad as the pipeline's own sample mask has it: drawn
    /// with the pipeline.
    Whole,
    /// Bit `(x & 1) | (y & 1) << 1` set: the pixel at window position (x, y)
    /// has a sample enabled; and whether a pixel has some of its samples but
    /// not all (drawn as if all were: the variant kills whole pixels).
    Pixels(u32, bool),
}

/// Diagnostics: the quad sample mask's counts ([`quad_report`]).
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
enum QuadN {
    /// Per frame: masks set, of them not all enabled, of those put back by a
    /// pipeline set before a draw used them, and of those a draw used (of
    /// several set before one draw, the last).
    Set,
    SetOther,
    ResetUnused,
    UsedSets,
    /// Per frame: draws with a mask other than their pipeline's, by the
    /// pixels of the quad it enables (none: drawn for what their first stage
    /// stores), then 1 to 4.
    Pixels0,
    Pixels1,
    Pixels2,
    Pixels3,
    Pixels4,
    /// Per frame: of those, drawn with the variant, drawn whole, and with a
    /// pixel of only some of its samples; draws not recorded (no pixel).
    Variant,
    Whole,
    Partial,
    Skipped,
    /// Since the start: pixel programs' variants translated, of programs the
    /// console depth-tests before they run, of those storing through views;
    /// variant pipelines made, of them given a pixel stage.
    Translated,
    TranslatedFirst,
    TranslatedFirstStores,
    Made,
    MadeStage,
}

#[cfg(feature = "diagnostics")]
static QUAD: [AtomicU64; 18] = [const { AtomicU64::new(0) }; 18];

#[cfg(feature = "diagnostics")]
fn quad_count(n: impl Into<usize>, by: u64) {
    QUAD[n.into()].fetch_add(by, Ordering::Relaxed);
}

#[cfg(feature = "diagnostics")]
impl From<QuadN> for usize {
    fn from(n: QuadN) -> usize {
        n as usize
    }
}

/// Diagnostics: a pixel program's quad mask variant was translated; whether the
/// console depth-tests the program before it runs, and whether it stores.
#[cfg(feature = "diagnostics")]
pub(crate) fn quad_variant_translated(first: bool, stores: bool) {
    quad_count(QuadN::Translated, 1);
    if first {
        quad_count(QuadN::TranslatedFirst, 1);
        if stores {
            quad_count(QuadN::TranslatedFirstStores, 1);
        }
    }
}

/// Diagnostics: a quad mask variant pipeline was made; whether it was given a
/// pixel stage.
#[cfg(feature = "diagnostics")]
pub(crate) fn quad_variant_made(stage: bool) {
    quad_count(QuadN::Made, 1);
    if stage {
        quad_count(QuadN::MadeStage, 1);
    }
}

/// Diagnostics: each distinct quad sample mask value, the first time it is set
/// (at most 1,024 of them).
#[cfg(feature = "diagnostics")]
fn quad_value_seen(mask: u64) {
    static SEEN: std::sync::Mutex<Option<crate::host::FastSet<u64>>> = std::sync::Mutex::new(None);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let seen = seen.get_or_insert_with(Default::default);
    if seen.len() < 1024 && seen.insert(mask) {
        let fields = [0, 1, 2, 3].map(|i| format!("{:#06x}", (mask >> (16 * i)) & 0xffff));
        tracing::debug!(
            frame = crate::frame::current(),
            "quad sample mask: first set: {mask:#018x} (by pixel of the quad, x even y even, x odd y even, x even y \
             odd, x odd y odd: {})",
            fields.join(" ")
        );
    }
}

/// The quad sample mask lines (diagnostics), per frame and since the start.
#[cfg(feature = "diagnostics")]
fn quad_report(frames: f64) {
    use QuadN::*;
    let take = |n: QuadN| QUAD[n as usize].swap(0, Ordering::Relaxed) as f64 / frames;
    let [set, other, reset, used] = [Set, SetOther, ResetUnused, UsedSets].map(take);
    let [p0, p1, p2, p3, p4] = [Pixels0, Pixels1, Pixels2, Pixels3, Pixels4].map(take);
    let [variant, whole, partial, skipped] = [Variant, Whole, Partial, Skipped].map(take);
    let total = |n: QuadN| QUAD[n as usize].load(Ordering::Relaxed);
    tracing::debug!(
        "  quad sample mask, per frame: {set:.1} set ({other:.1} not all enabled, {used:.1} of those used by a draw, \
         {reset:.1} put back by a pipeline set before any draw used them); draws with a mask other than their \
         pipeline's: {:.1} by the pixels of the quad enabled: 1 {p1:.1}, 2 {p2:.1}, 3 {p3:.1}, 4 (fewer samples) \
         {p4:.1}, none {p0:.1} (drawn for their stores); {variant:.1} drawn with the variant, {whole:.1} drawn whole \
         (its variant not made yet, or none), {partial:.1} with a pixel of only some of its samples enabled (drawn as \
         all of them); {skipped:.1} draws not recorded (no pixel enabled); since the start: {} pixel programs' \
         variants translated ({} of programs the console depth-tests before they run, {} of those storing through \
         views, which the variant runs for pixels the depth test rejects), {} variant pipelines made ({} given a pixel \
         stage)",
        p0 + p1 + p2 + p3 + p4,
        total(Translated),
        total(TranslatedFirst),
        total(TranslatedFirstStores),
        total(Made),
        total(MadeStage),
    );
}

/// The indirect lines (diagnostics): root views inside list blocks, per
/// frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_report(frames: f64) {
    split_report(frames);
    quad_report(frames);
    let views = UPLOAD_VIEWS[0].swap(0, Ordering::Relaxed);
    let bytes = UPLOAD_VIEWS[1].swap(0, Ordering::Relaxed);
    if views > 0 {
        tracing::debug!(
            "  root views inside a block their list handed out (the list's allocation method): {:.1} a frame, {:.3} MB \
             a frame of blocks shown from the list's upload memory, no copy of title memory",
            views as f64 / frames,
            bytes as f64 / 1e6 / frames,
        );
    }
}

/// Diagnostics: an unordered access view a command binds, as
/// [`State::note_views`] tells them apart: title memory `[start, end)`, or a
/// texture by the title's resource (a placed one by its memory's address).
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum ViewKey {
    Range(u64, u64),
    Texture(usize),
}

#[cfg(feature = "diagnostics")]
impl ViewKey {
    /// Whether the two name memory in common.
    fn meets(&self, other: &ViewKey) -> bool {
        match (self, other) {
            (ViewKey::Range(a, b), ViewKey::Range(c, d)) => a < d && c < b,
            (ViewKey::Texture(a), ViewKey::Texture(b)) => a == b,
            _ => false,
        }
    }
}

/// Diagnostics: a view bound in a host list: the title's barrier calls
/// ordering execute-indirect recorded into the list before its last bind,
/// and the barrier calls of any kind before its last bind by a command
/// that may store, if one did (`crate::barriers::epochs`).
#[cfg(feature = "diagnostics")]
struct Bound {
    key: ViewKey,
    ordering: u64,
    stored: Option<u64>,
}

/// Diagnostics: the unordered access views bound in one host list (its
/// number, [`HostList::id`]), whether an indirect execution of the title's
/// record was recorded into it, and the keys of the command in hand.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
struct Views {
    list: u64,
    bound: Vec<Bound>,
    indirect: bool,
    keys: Vec<ViewKey>,
}

#[cfg(feature = "diagnostics")]
impl crate::host::Reuse for Views {
    fn reuse(&mut self) {
        self.list = 0;
        self.bound.reuse();
        self.indirect = false;
        self.keys.reuse();
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires D3D12; two real shader-visible heaps, no title"]
fn every_rebound_stride_table_lives_until_the_list_is_released() {
    let list = crate::host::host().unwrap().new_list().unwrap();
    let heaps = [crate::descriptor::test_view_heap(), crate::descriptor::test_view_heap()];
    let mut state = Box::<State>::default();
    for heap in &heaps {
        state.set_heaps(&[std::ptr::from_ref(heap.as_ref()).cast()]);
        let host = heap.host().unwrap();
        assert_eq!(state.heap_buffers(&list), host.strides_gpu());
    }
    for heap in &heaps {
        assert!(list.kept_for_test(heap.host().unwrap().strides_buffer().unwrap()));
    }
    list.close();
    list.release();
    for heap in &heaps {
        assert!(!list.kept_for_test(heap.host().unwrap().strides_buffer().unwrap()));
    }
}

/// Inline small-vec for root 32-bit constants (up to 16 dwords inline with zero
/// heap allocation or pointer chasing; spills transparently for > 16 dwords).
#[derive(Clone)]
struct RootConstants {
    inline: [u32; 16],
    len: usize,
    spill: Vec<u32>,
}

impl Default for RootConstants {
    #[inline]
    fn default() -> Self {
        Self {
            inline: [0; 16],
            len: 0,
            spill: Vec::new(),
        }
    }
}

impl RootConstants {
    #[inline(always)]
    fn as_slice(&self) -> &[u32] {
        if self.len <= 16 {
            &self.inline[..self.len]
        } else {
            self.spill.as_slice()
        }
    }

    #[inline(always)]
    fn get(&self, idx: usize) -> Option<u32> {
        if idx < self.len {
            if self.len <= 16 {
                Some(self.inline[idx])
            } else {
                Some(self.spill[idx])
            }
        } else {
            None
        }
    }

    #[inline(always)]
    fn clear(&mut self) {
        self.len = 0;
        if !self.spill.is_empty() {
            self.spill.clear();
        }
    }

    #[inline]
    fn write(&mut self, start: usize, values: &[u32], fresh: bool) -> bool {
        let end = start + values.len();
        if end <= 16 {
            if self.len > 16 {
                // Returning from spilled mode (only happens on `fresh`).
                self.spill.clear();
                self.len = 0;
            }
            if self.len < end {
                if start > self.len {
                    // SAFETY: `self.len < start <= end <= 16`.
                    unsafe { zero_u32_inline(self.inline.as_mut_ptr().add(self.len), start - self.len) };
                }
                // SAFETY: `end <= 16`; `values` cannot alias `self.inline`.
                unsafe { copy_u32_inline(values.as_ptr(), self.inline.as_mut_ptr().add(start), values.len()) };
                self.len = end;
                true
            } else if fresh || self.inline[start..end] != *values {
                // SAFETY: `end <= 16`; `values` cannot alias `self.inline`.
                unsafe { copy_u32_inline(values.as_ptr(), self.inline.as_mut_ptr().add(start), values.len()) };
                true
            } else {
                false
            }
        } else {
            self.write_spill(start, values, fresh)
        }
    }

    #[cold]
    #[inline(never)]
    fn write_spill(&mut self, start: usize, values: &[u32], fresh: bool) -> bool {
        let end = start + values.len();
        if self.len <= 16 {
            self.spill.clear();
            self.spill.extend_from_slice(&self.inline[..self.len]);
        }
        if self.spill.len() < end {
            self.spill.resize(end, 0);
            // SAFETY: `end == self.spill.len()`; `values` cannot alias `self.spill`.
            unsafe { copy_u32_inline(values.as_ptr(), self.spill.as_mut_ptr().add(start), values.len()) };
            self.len = self.spill.len();
            true
        } else if fresh || self.spill[start..end] != *values {
            // SAFETY: `end <= self.spill.len()`; `values` cannot alias `self.spill`.
            unsafe { copy_u32_inline(values.as_ptr(), self.spill.as_mut_ptr().add(start), values.len()) };
            true
        } else {
            false
        }
    }

    fn retained_bytes(&self) -> usize {
        retained_vec_bytes(&self.spill)
    }
}

/// What one title list has set, and what its host list was last given.
#[derive(Clone, Copy, Default)]
struct ListView {
    slot: u32,
    base: u64,
    width: u64,
}

#[derive(Default)]
pub(crate) struct State {
    hud_radar_group: u8,
    /// True while bound render/depth targets are halved by `crate::ui_half` (W4A).
    ui_halved: bool,
    /// True after a culling compute shader dispatched on this recording until a
    /// downstream mesh pass consumes or clears it (`V3-6.3` Work Graphs bridge).
    cull_chain_dispatched: bool,
    pipeline: usize,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    /// Reusable inline-16 backing storage for `Root::Constants` slots (graphics, compute).
    root_constants: [Vec<RootConstants>; 2],
    vertex: [VertexView; 32],
    /// Bitmask of non-default slots in `vertex` so `State::clear` skips zeroing
    /// untouched slots (avoids unconditional 768-byte memset every list reset).
    vertex_mask: u32,
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// The bound targets as one number, for the zones of the card's time
    /// (`crate::cardzones::mark`): another set, another zone.
    targets_key: u64,
    /// What the bound depth view needs of its texture ([`depth_state`]):
    /// `DEPTH_WRITE` or `DEPTH_READ`.
    depth_state: u32,
    /// The host list's last uses of its textures (`HostList::uses_key`)
    /// and the depth view's use when the targets were last noted as used:
    /// while both are the same they are not noted again
    /// ([`State::targets_used`]). Dropped whenever the targets are set.
    targets_noted: Option<((u64, u64), u32)>,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the title set that goes straight onto the host list, kept for
    /// the host list that continues this one after a cut ([`State::replay`]):
    /// whether a topology was set, the render target and depth handles, the
    /// viewports, the scissors, the blend factor and the stencil reference.
    topology_set: bool,
    target_handles: Vec<u64>,
    depth_handle: u64,
    targets_set: bool,
    /// The views those handles named when the title set the targets: what
    /// the host list is given when the targets are set on it again
    /// ([`State::set_again`]), whatever the title wrote into the
    /// descriptors since.
    target_views: Vec<crate::descriptor::RtvRecord>,
    depth_view: Option<crate::descriptor::RtvRecord>,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// Variable-rate shading base rate and combiners (`RSSetShadingRate`).
    shading_rate: Option<(u32, Option<[u32; 2]>)>,
    /// Variable-rate shading screen-space image title resource (`RSSetShadingRateImage`).
    shading_rate_image: usize,
    /// Validated (or downsampled 16x16) host shading-rate image bound onto the list (`P13B`).
    vrs_bound: Option<ID3D12Resource>,
    /// Dirty fixed-function state bits pending lazy flush before the next graphics draw.
    ff_dirty: u16,
    /// Fixed-function state bits currently synchronized onto the active host command list.
    ff_host_set: u16,
    /// Host-mapped primitive topology currently bound on the active host command list.
    host_topology: u32,
    /// Monotonic per-bind-point counter bumped whenever `set_table` mutates a root table.
    table_gen: [u64; 2],
    /// Monotonic per-bind-point counter bumped whenever `set_constants` mutates root constants.
    constants_gen: [u64; 2],
    /// Monotonic per-bind-point counter bumped whenever `set_view` mutates a root SRV/CBV/UAV.
    view_gen: [u64; 2],
    /// Bitmask of root table slots mutated since the start of the active MDEI run
    /// (cleared at Draw #0 / carry-hit so untouched table slots take the 20-ns
    /// zero-`bind_inner` fast path while mutated tables still allow `from_before` carry-hits!).
    mdei_table_dirty_mask: [u64; 2],
    /// Per-list 2-way CLOCK memo of resolved `DirectConstant` root views (`Mangrove` `DirectMemo`).
    direct: DirectMemo,
    /// Opt-in per-bind-point stage table-list fast-skip cache (allocated lazily
    /// only when `LARP_STAGE_CACHE_WAYS >= 1`, keeping `State` ~10 KiB leaner by default).
    #[cfg_attr(feature = "diagnostics", allow(dead_code))]
    stage_bind_cache: Option<Box<[[[StageBindCache; STAGE_BIND_WAYS]; 4]; 2]>>,
    /// Inline 1-entry cache of `(kind, stride, raw_cmd_signature)` avoiding TLS
    /// `host_signature_raw` lookup on 95%+ of `ExecuteIndirect` calls.
    last_indirect_sig: (u32, u32, usize),
    /// Lock-free 64 KiB bump slab for `t252` descriptor table list uploads.
    table_slab: TableSlab,
    /// The quad sample mask the title set since it last set a pipeline
    /// ([`State::set_quad_mask`]); none: the pipeline's own sample mask on all
    /// four pixels of the quad. A host list that continues this one after a
    /// cut needs nothing of it: every draw picks its pipeline and sets the
    /// mask's dword ([`State::quad_pipeline`]).
    quad_mask: Option<u64>,
    /// What the mask does to a draw with the host pipeline at this address
    /// ([`State::quad_class`]), until the title sets a mask or a pipeline.
    quad_classed: Option<(usize, Quad)>,
    /// The pixels of the quad the draw being bound enables, for its pixel
    /// stage's dword (`larp_shader::emit::USER_QUAD_MASK`).
    quad_bits: u32,
    /// Diagnostics: a quad sample mask not all enabled was set and no draw has
    /// used it yet.
    #[cfg(feature = "diagnostics")]
    quad_unused: bool,
    /// Diagnostics: the unordered access views bound in the host list
    /// ([`State::note_views`]).
    #[cfg(feature = "diagnostics")]
    views: Views,
    /// What the host list has: pipeline, dynamic depth bias, root signature, heaps.
    host_pipeline: usize,
    /// Single-entry cache of `(title_pipeline, Some(&'static HostPipeline))` avoiding
    /// repeated `pipeline::resolve_ready` dereferences across back-to-back draws with
    /// the same bound pipeline. Validated against `pipeline::invalidation_epoch()`.
    resolved_pipeline: (usize, Option<&'static HostPipeline>),
    /// `pipeline::invalidation_epoch()` captured when `resolved_pipeline` /
    /// `pipeline_traces` were populated.
    pipeline_epoch: u64,
    /// Cached `(title_pipeline, traces_structures)` so `with_state` avoids repeated
    /// `host_pipeline()` lookups when checking RT compute queue trace cuts.
    pipeline_traces: (usize, bool),
    host_depth_bias: Option<[f32; 3]>,
    /// `false` on a freshly constructed or just-cleared (`State::clear`) state
    /// so `State::reset` skips redundant clearing on every pooled `spare_state()`.
    dirty: bool,
    /// Graphics, compute.
    host_roots: [usize; 2],
    /// The root arguments the host list has under those root signatures.
    sent: Sent,
    host_heaps: [usize; 2],
    /// Cached `stage::region_in(&host_heap.heap)` for `host_heaps[0]`, updated
    /// once per `SetDescriptorHeaps` instead of queried on every `State::bind`.
    host_heaps_staged: bool,
    /// The host list ([`HostList::id`]) and the view heap's table (its GPU
    /// address) that [`State::heap_buffers`] and [`State::view_shifts`] last
    /// asked the list about: a bind of the same takes no lock of the list's.
    /// Cached `(list_id, heaps, gpu)` for `heap_buffers` ([0]) and `view_shifts` ([1]).
    heap_tables: [(u64, [usize; 2], u64); 2],
    /// The dynamic slots the list holds: title heap, first, count; given
    /// back when the list has run, is reset or released.
    dynamic: Vec<(usize, u32, u32)>,
    /// The host resources of the views made at single slots of the list's
    /// own that its tables' lists name (views not staged, unsigned twins):
    /// held until the list has run.
    held: Vec<HeldResource>,
    /// The state's place in the order of lists
    /// (`crate::descriptor::stage::Live`): live from its first bind of
    /// tables through lists until the list has run or is reset, so the
    /// staged slots its lists name stay what they show meanwhile, with
    /// nothing held for them.
    live: crate::descriptor::stage::Live,
    /// The staged slots the host list's tables named and made readable
    /// ([`Seen`]).
    seen: Seen,
    /// Root UAVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none, 0) → dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    /// Typically 0–4 entries per list, so a flat `Vec` beats a `HashMap` on
    /// lookup, clear, and last-ref `Arc<Shadow>` offload to `DeferredReap`.
    root_uav_slots: Vec<((usize, u64, u64), RootSlot)>,
    /// Graphics, compute: by root parameter, the view table the title bound
    /// there last, what describes it, and the list of a transient one
    /// ([`SlotTable`]).
    table_slots: [Vec<SlotTable>; 2],
    /// Monotonic reset generation stamped on `SlotTable::state_gen` so 15 out of
    /// 16 `State::clear_into` calls skip touching cold `Box<Built>` memory on
    /// `larp-land`, lazily forgetting each slot in L1 on first recording use.
    slot_table_gen: u64,
    /// Counts resets since the last periodic `table_slots` oversized-buffer sweep.
    slot_table_sweep: u8,
    /// Bitmask of dirty `table_slots[c]` indices (`< 64`) accumulated since the
    /// last periodic sweep so oversized `SlotTable` buffers still trim cleanly.
    table_slots_dirty: [u64; 2],
    /// Set when any `table_slots` index `>= 64` became dirty.
    table_slots_dirty_hi: bool,
    /// The lists of the title's persistent tables, direct-indexed by the
    /// table's index in its array (`crate::tablefill`): a persistent table is
    /// bound again at whatever slot with no fill, and its list stands while
    /// nothing wrote into it.
    persistent: PersistentBuilt,
    /// Recycled [`Built`] allocations for [`State::persistent`], capped so
    /// idle lists do not retain per-table scratch buffers indefinitely.
    built_pool: Vec<Box<Built>>,
    /// Cached sum of `size_of::<Built>() + b.retained_bytes()` for entries in `built_pool`,
    /// avoiding up to 64 heap pointer chases on every `State::retained_bytes` call.
    built_pool_bytes: usize,
    /// What stands in a list's place while [`State::stand`] has it: a list
    /// is taken out and put back by its pointer, at every bind of a table.
    lent: Option<Box<Built>>,
    /// Single dynamic slots the list took and has not used yet, and the
    /// title heap they are of.
    singles: (usize, Vec<u32>),
    /// Per-submission memo of single-slot SRVs created by [`State::view_entry`]
    /// for fed-heap `built.bytes` entries (`(heap_key, raw_record) -> (slot, last_list_id)`),
    /// eliminating duplicate `CreateShaderResourceView` calls across draws in the same list.
    byte_views: crate::host::GenMap<(usize, [u64; 4]), (u32, u64)>,
    /// Per-submission memo of single-slot SRVs created for on-card `Constants::Card`
    /// views (`(heap_key, buffer_raw, offset, aligned_size) -> slot`), eliminating
    /// duplicate `CreateShaderResourceView` calls and dynamic slot allocations.
    const_views: crate::host::GenMap<(usize, usize, u64, u64), u32>,
    /// O(1) per-heap cache of the zero-reading dynamic slot for null constant views
    /// (`(heap_key, slot)`), replacing linear `list_views` scans.
    null_const_slot: (usize, u32),
    /// `HostList::id()` on which this state has already held the single fed-heap
    /// `Shadow` via `bytes_word_from` / `table_constants`, avoiding repeat `hold_copy` calls.
    fed_held_list: u64,
    /// The raw view of each scratch chunk that holds lists, as `(heap_key, chunk, ListView)`.
    /// Typically 1-3 entries per list, so a flat `Vec` beats a `HashMap` on lookup and clear.
    list_views: Vec<(usize, usize, ListView)>,
    /// Single-entry hot cache `(heap_key, chunk, ListView)` for `list_views`
    /// (`chunk != 0`), avoiding scanning `list_views` on every stage bind.
    last_list_view: (usize, usize, ListView),
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
    /// The blocks the list handed out to the title (`list.rs`,
    /// `allocate_upload`) since its reset.
    upload_blocks: Vec<UploadBlock>,
    /// The host lists the recording was continued on (cuts at waits).
    part: u64,
    /// Vectors a bind fills and empties again ([`Scratch`]).
    scratch: Scratch,
    /// Host copies the list's draws found by address ([`Memo`]).
    memo: Memo,
    /// What the host list's vertex buffers and its index buffer were recorded
    /// from ([`InputKey`]); none: the next draw that reads them records them.
    input_vertex: Option<InputKey>,
    input_index: Option<InputKey>,
    /// The host copies those recordings named (whether the index buffer's,
    /// the copy, the address and bytes asked): a draw that records nothing
    /// again still notes its use of each ([`crate::shadow::Shadow::used_by`]).
    input_copies: Vec<(bool, std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
    /// Cached zero-GS `TOPO(19)` expanded indirect argument buffers (4-entry MRU)
    /// for `(host_list_id, host_list_indirect_epoch, kind, stride, max, arguments, count)`.
    rect_indirect_cache: [Option<RectIndirectCache>; RECT_INDIRECT_CACHE_SLOTS],
    /// Fast 1-byte guard avoiding a 4-slot loop in `clear_rect_indirect_cache()`
    /// across all `dispatch` and `execute_indirect` calls when no rect cache entry exists.
    has_rect_indirect_cache: bool,
    /// Per-slot resolved root-SRV fast cache for `only_held` buffers on the active list,
    /// guarded by a 1-byte per-bind-point valid bitmask so `State::clear_into` touches
    /// zero cache lines on lists that bound no root SRVs.
    #[cfg(not(feature = "diagnostics"))]
    root_srv_cache_mask: [u8; 2],
    #[cfg(not(feature = "diagnostics"))]
    root_srv_cache: [[RootSrvCache; ROOT_SRV_CACHE_SLOTS]; 2],
    /// 1-entry inline span caches for indirect argument & count buffers (`only_held` shadows).
    #[cfg(not(feature = "diagnostics"))]
    indirect_args_cache: IndirectBufCache,
    #[cfg(not(feature = "diagnostics"))]
    indirect_count_cache: IndirectBufCache,
    /// Monotonic counter bumped by every graphics state mutation so `execute_indirect`
    /// can skip `prepare_with_pipeline` when consecutive draws share identical state.
    #[cfg(not(feature = "diagnostics"))]
    draw_state_gen: u64,
    /// 64-byte inline snapshot of the last eligible clean graphics `execute_indirect`.
    #[cfg(not(feature = "diagnostics"))]
    last_draw: LastDrawClean,
    /// `(list_id, part, pso_raw, draw_state_gen)` of the previous eligible draw miss:
    /// gates `try_record_last_draw_clean` behind `streak >= 2` consecutive identical draws
    /// so mutating draw loops pay zero wasted atomic/stage-walk overhead!
    #[cfg(not(feature = "diagnostics"))]
    last_draw_prev: (u64, u64, usize, u64),
    /// Per-list cast-use tracking (moved off TLS `CAST_USE_DIRTY`/`CAST_USE` to eliminate
    /// TLS lazy-init/RefCell overhead in `bind_inner` and `readable`).
    cast_use_dirty: bool,
    cast_use: CastUse,
    /// Per-list batched draw & dispatch counters flushed every 64 calls and on `clear_into`/`Drop`.
    local_drawn: u32,
    local_dispatched: u32,
    /// Phase 18B: active run of consecutive mergeable `ExecuteIndirect(max=1)` calls
    /// compacted into a single root-argument `ExecuteIndirect(N)` on flush.
    mdei_run: MdeiRun,
    /// Wave D.2: cached `retained_bytes()` refreshed every 16 resets instead of
    /// walking 45+ container fields on all ~200k list resets/capture.
    cached_retained_bytes: usize,
    retained_age: u8,
}

/// Maximum draws buffered into a single MDEI `ExecuteIndirect(N)` batch.
const MDEI_MAX_BATCH: usize = 512;

/// One root-constant parameter snapshot captured during MDEI batching.
#[derive(Clone, Copy)]
struct MdeiConstSnap {
    param: u8,
    len: u8,
    diff_start: u8,
    diff_end: u8,
    words: [u32; SENT_WORDS_INLINE],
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
struct MdeiRootCapture {
    /// `(param, desc_kind /* MDEI_DESC_SRV|CBV|UAV */, gpu_va)`.
    descs: [(u8, u8, u64); crate::indirect::MDEI_MAX_DESCS],
    desc_len: u8,
    desc_mask: u64,
    consts: [MdeiConstSnap; crate::indirect::MDEI_MAX_CONSTS],
    const_len: u8,
    const_mask: u64,
    table_changed: bool,
    incompatible: bool,
}

/// Captures VBV / IBV input-assembler changes for Draws #1..#(N-1) (`V3-4.2`,
/// graphics `DRAW` / `DRAW_INDEXED` only).
#[derive(Clone, Copy)]
struct MdeiInputCapture {
    ibv: Option<D3D12_INDEX_BUFFER_VIEW>,
    vbvs: [(u8, D3D12_VERTEX_BUFFER_VIEW); crate::indirect::MDEI_MAX_VBVS],
    vbv_len: u8,
    vbv_mask: u32,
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
fn unpack_mdei_mask<const N: usize>(mut mask: u64) -> ([u8; N], u8) {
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
fn unpack_mdei_vbv_mask(mut mask: u32) -> ([u8; crate::indirect::MDEI_MAX_VBVS], u8) {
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
fn vbv_eq(a: D3D12_VERTEX_BUFFER_VIEW, b: D3D12_VERTEX_BUFFER_VIEW) -> bool {
    a.BufferLocation == b.BufferLocation
        && a.SizeInBytes == b.SizeInBytes
        && a.StrideInBytes == b.StrideInBytes
}

#[inline(always)]
fn ibv_eq(a: D3D12_INDEX_BUFFER_VIEW, b: D3D12_INDEX_BUFFER_VIEW) -> bool {
    a.BufferLocation == b.BufferLocation && a.SizeInBytes == b.SizeInBytes && a.Format == b.Format
}

/// Compact reference to a captured root-constant snapshot stored inside
/// `MdeiRun::const_words` (8 bytes instead of 100 bytes per entry).
#[derive(Clone, Copy, Default)]
struct MdeiConstRef {
    param: u8,
    len: u8,
    diff_start: u8,
    diff_end: u8,
    words_off: u32,
}

/// Max VBV slot index tracked inline inside `MdeiRun` (`0..8`, 128 B instead of 512 B).
const MDEI_VBV_SLOTS_TRACKED: usize = 8;
const MDEI_VBV_TRACKED_MASK: u32 = (1u32 << MDEI_VBV_SLOTS_TRACKED) - 1;

/// One draw entry stored inside `MdeiRun` (`draws[0]` has empty deltas because
/// `Sent` and `MdeiRun::base_vbvs`/`base_ibv` hold Draw #0's exact baseline until flush!).
struct MdeiDrawEntry {
    src_at: u64,
    desc_addrs: [u64; crate::indirect::MDEI_MAX_DESCS],
    consts: [MdeiConstRef; crate::indirect::MDEI_MAX_CONSTS],
    /// Inline draw arguments for Direct MDEI (`DrawInstanced`: 4 dwords,
    /// `DrawIndexedInstanced`: 5 dwords); unused when `MdeiRun::direct == false`.
    direct_args: [u32; 5],
    /// Index into `MdeiRun::vbv_entries` for this draw's VBV deltas (`V3-4.2`).
    vbv_off: u32,
    src_buf_idx: u16,
    /// Index into `MdeiRun::ibv_entries` (`u16::MAX` = no IBV delta).
    ibv_idx: u16,
    desc_params: [u8; crate::indirect::MDEI_MAX_DESCS],
    desc_len: u8,
    const_len: u8,
    vbv_len: u8,
}

struct MdeiRun {
    active: bool,
    /// True when compacting direct `DrawInstanced`/`DrawIndexedInstanced` calls
    /// straight into the persistently-mapped upload ring (ZERO prelude compute
    /// gather, ZERO UAV->INDIRECT barrier, ZERO `has_prior_indirect_hazard` gate!).
    direct: bool,
    /// `V3-4.2`: True when an earlier producer on THIS `HostList` could have written
    /// a source indirect buffer in this run — emits an in-line mid-list `gather_cs`
    /// + barriers + pipeline restoration right before `ExecuteIndirect(N)` instead
    /// of prelude hoisting (unlocking `skip_prior_write` draws!).
    inline_gather: bool,
    list_id: u64,
    part: u64,
    indirect_epoch: u64,
    pso_raw: usize,
    root_raw: usize,
    kind: u32,
    stride: u32,
    compute: bool,
    writes_uav: bool,
    plain_sig_raw: usize,
    /// Snapshot of `State::table_gen` / `constants_gen` / `view_gen` at Draw #0
    /// so table changes flush BEFORE calling `bind_inner` (killing 2x `bind_inner`),
    /// and pure root-constant/root-SRV appends skip `bind_inner` completely!
    table_gen: u64,
    constants_gen: u64,
    view_gen: u64,
    /// Bitmask of root table slots actually read by `p.stages` (tables + `RootType::Table` user_data).
    used_table_mask: u64,
    fast_append_ok: bool,
    all_srvs_cached: bool,
    #[cfg_attr(feature = "diagnostics", allow(dead_code))]
    live_serial: u64,
    #[cfg_attr(feature = "diagnostics", allow(dead_code))]
    moved_domains: [u64; 3],
    #[cfg_attr(feature = "diagnostics", allow(dead_code))]
    seq: u64,
    #[cfg_attr(feature = "diagnostics", allow(dead_code))]
    opened: u64,
    #[cfg_attr(feature = "diagnostics", allow(dead_code))]
    refresh_epoch: u64,
    #[cfg_attr(feature = "diagnostics", allow(dead_code))]
    tex_writes: u64,
    #[cfg_attr(feature = "diagnostics", allow(dead_code))]
    frame: u64,
    #[cfg_attr(feature = "diagnostics", allow(dead_code))]
    persistent_ids: [u32; 4],
    #[cfg_attr(feature = "diagnostics", allow(dead_code))]
    persistent_writes: [u64; 4],
    #[cfg_attr(feature = "diagnostics", allow(dead_code))]
    persistent_len: u8,
    /// Running 64-bit bitmask of varying root descriptor (`SRV`/`CBV`/`UAV`) params.
    union_desc_mask: u64,
    /// Running 64-bit bitmask of varying root-constant parameter indices.
    union_const_mask: u64,
    /// Running 32-bit bitmask of varying VBV slots (`popcnt <= MDEI_MAX_VBVS`).
    union_vbv_mask: u32,
    /// True if any draw in this run changed the bound index buffer.
    union_has_ibv: bool,
    /// Last VBVs (slots 0..8) / IBV bound via `IASetVertexBuffers` / `IASetIndexBuffer`.
    last_bound_vbvs: [D3D12_VERTEX_BUFFER_VIEW; MDEI_VBV_SLOTS_TRACKED],
    last_bound_ibv: D3D12_INDEX_BUFFER_VIEW,
    /// Draw #0's baseline VBVs (slots 0..8) / IBV snapshotted at run start.
    base_vbvs: [D3D12_VERTEX_BUFFER_VIEW; MDEI_VBV_SLOTS_TRACKED],
    base_ibv: D3D12_INDEX_BUFFER_VIEW,
    /// Raw `ID3D12Resource` pointers for indirect argument buffers (kept alive by
    /// `list.hold_copy` / `rect_indirect_cache` until flush; avoids per-run COM AddRef/Release).
    buf_raws: Vec<usize>,
    draws: Vec<MdeiDrawEntry>,
    /// Flat packed captured root-constant words referenced by `MdeiConstRef`.
    const_words: Vec<u32>,
    /// Flat packed captured VBV deltas `(slot, view)` referenced by `MdeiDrawEntry::vbv_off`.
    vbv_entries: Vec<(u8, D3D12_VERTEX_BUFFER_VIEW)>,
    /// Flat packed captured IBV deltas referenced by `MdeiDrawEntry::ibv_idx`.
    ibv_entries: Vec<D3D12_INDEX_BUFFER_VIEW>,
    /// Reusable scratch buffer for packing prefix/direct command dwords at flush time.
    prefix_scratch: Vec<u32>,
    /// Reusable scratch buffer for `(src_buf_idx, src_at)` pairs at flush time.
    entry_scratch: Vec<(u16, u64)>,
    /// Reusable scratch buffers for in-line mid-list `gather_cs` upload & per-source job spans.
    inline_words: Vec<u32>,
    inline_src_groups: Vec<(usize, u32, u32)>,
}

impl Default for MdeiRun {
    fn default() -> Self {
        Self {
            active: false,
            direct: false,
            inline_gather: false,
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
            buf_raws: Vec::new(),
            draws: Vec::new(),
            const_words: Vec::new(),
            vbv_entries: Vec::new(),
            ibv_entries: Vec::new(),
            prefix_scratch: Vec::new(),
            entry_scratch: Vec::new(),
            inline_words: Vec::new(),
            inline_src_groups: Vec::new(),
        }
    }
}

impl MdeiRun {
    #[inline]
    fn clear_for_reuse(&mut self) {
        self.active = false;
        self.direct = false;
        self.inline_gather = false;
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
    }

    /// Returns true if adding `cap`'s varying root descriptor and constant parameter
    /// indices (and `in_cap`'s VBV slots) stays within `MdeiSigKey` limits.
    #[inline(always)]
    fn can_accept_capture(&self, cap: &MdeiRootCapture, in_cap: &MdeiInputCapture) -> bool {
        (self.union_desc_mask | cap.desc_mask).count_ones() <= crate::indirect::MDEI_MAX_DESCS as u32
            && (self.union_const_mask | cap.const_mask).count_ones() <= crate::indirect::MDEI_MAX_CONSTS as u32
            && (self.union_vbv_mask | in_cap.vbv_mask).count_ones() <= crate::indirect::MDEI_MAX_VBVS as u32
    }

    #[inline(always)]
    fn record_capture_union(&mut self, cap: &MdeiRootCapture, in_cap: &MdeiInputCapture) {
        self.union_desc_mask |= cap.desc_mask;
        self.union_const_mask |= cap.const_mask;
        self.union_vbv_mask |= in_cap.vbv_mask;
        self.union_has_ibv |= in_cap.ibv.is_some();
    }

    #[inline]
    fn push_captured_draw(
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
    fn intern_buf_raw(&mut self, raw: usize) -> Option<u16> {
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

#[cfg(feature = "diagnostics")]
mod mdei_stats {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    pub const BATCHES: usize = 0;
    pub const DRAWS_BATCHED: usize = 1;
    pub const CALLS_SAVED: usize = 2;
    pub const SOLO_RUNS: usize = 3;
    pub const FALLBACK_SIG: usize = 4;
    pub const FALLBACK_TABLE: usize = 5;
    pub const SKIP_PRIOR_WRITE: usize = 6;
    pub const SKIP_OTHER: usize = 7;
    pub const INLINE_BATCHES: usize = 8;
    pub const INLINE_DRAWS: usize = 9;
    pub const VBV_IBV_BATCHES: usize = 10;
    pub const LEN: usize = 11;

    static C: [AtomicU64; LEN] = [const { AtomicU64::new(0) }; LEN];
    static LAST_FRAME: AtomicU64 = AtomicU64::new(0);

    #[inline]
    pub fn add(i: usize, n: u64) {
        C[i].fetch_add(n, Relaxed);
    }

    pub fn maybe_report() {
        let f = crate::frame::current();
        let prev = LAST_FRAME.load(Relaxed);
        if f < prev + 250 {
            return;
        }
        if LAST_FRAME.compare_exchange(prev, f, Relaxed, Relaxed).is_err() {
            return;
        }
        let v: [u64; LEN] = std::array::from_fn(|i| C[i].load(Relaxed));
        if v[BATCHES] == 0 && v[SOLO_RUNS] == 0 && v[SKIP_PRIOR_WRITE] == 0 && v[SKIP_OTHER] == 0 {
            return;
        }
        let avg_batch = if v[BATCHES] > 0 {
            (v[DRAWS_BATCHED] as f64) / (v[BATCHES] as f64)
        } else {
            0.0
        };
        tracing::info!(
            "mdei (LARP_MDEI=1) frame={f}: batches={} draws_batched={} (avg={:.1}/batch) calls_saved={} inline_batches={} inline_draws={} vbv_ibv_batches={} solo={} table_roll_breaks={} sig_fallbacks={} skip_prior_write={} skip_other={}",
            v[BATCHES], v[DRAWS_BATCHED], avg_batch, v[CALLS_SAVED], v[INLINE_BATCHES], v[INLINE_DRAWS], v[VBV_IBV_BATCHES], v[SOLO_RUNS], v[FALLBACK_TABLE], v[FALLBACK_SIG], v[SKIP_PRIOR_WRITE], v[SKIP_OTHER]
        );
    }
}

#[cfg(not(feature = "diagnostics"))]
const ROOT_SRV_CACHE_SLOTS: usize = 8;

#[cfg(not(feature = "diagnostics"))]
#[derive(Clone, Copy, Default)]
struct RootSrvCache {
    list_id: u64,
    seq: u64,
    opened: u64,
    address: u64,
    size: u64,
    gpu: u64,
    biased: bool,
}

#[cfg(not(feature = "diagnostics"))]
#[derive(Clone, Copy, Default)]
struct IndirectBufCache {
    list_id: u64,
    seq: u64,
    opened: u64,
    start: u64,
    end: u64,
    base: u64,
    buf_raw: usize,
    gpu_owned: bool,
}

#[cfg(not(feature = "diagnostics"))]
impl IndirectBufCache {
    #[inline(always)]
    fn hit(&self, list_id: u64, seq: u64, opened: u64, addr: u64, len: u64) -> Option<(*mut std::ffi::c_void, u64, bool, u64)> {
        if self.list_id == list_id
            && self.seq == seq
            && self.opened == opened
            && addr >= self.start
            && addr.checked_add(len).is_some_and(|e| e <= self.end)
        {
            Some((
                self.buf_raw as *mut std::ffi::c_void,
                self.base + (addr - self.start),
                self.gpu_owned,
                self.end - addr,
            ))
        } else {
            None
        }
    }
}

/// Compact 64-byte snapshot of the last eligible graphics `execute_indirect`
/// (`LARP_DRAW_DIRTY_SKIP=1`). Every counter summed into `epoch_sum` and
/// `persistent_writes_sum` is strictly monotonically non-decreasing while
/// `list_id` is fixed, so an unchanged sum proves every constituent counter is
/// unchanged in a single comparison.
#[cfg(not(feature = "diagnostics"))]
#[derive(Clone, Copy, Default)]
struct LastDrawClean {
    list_id: u64,
    draw_state_gen: u64,
    pso_raw: usize,
    epoch_sum: u64,
    persistent_writes_sum: u64,
    persistent_ids: [u32; 4],
    part: u32,
    valid: bool,
    indexed: bool,
    persistent_len: u8,
}

#[cfg(not(feature = "diagnostics"))]
const _: () = assert!(std::mem::size_of::<LastDrawClean>() == 64);

#[cfg(not(feature = "diagnostics"))]
#[inline(always)]
fn draw_epoch_sum(list: &HostList, seq: u64, opened: u64) -> u64 {
    crate::descriptor::stage::moved()
        .wrapping_add(seq)
        .wrapping_add(list.refresh_epoch())
        .wrapping_add(list.texture_writes())
        .wrapping_add(list.uses_key().1)
        .wrapping_add(opened)
        .wrapping_add(crate::frame::current())
}

/// Cached zero-GS expanded indirect argument batch on the current host list.
struct RectIndirectCache {
    list_id: u64,
    epoch: u64,
    kind: u32,
    stride: u32,
    base_arguments: u64,
    records: u32,
    count: Option<u64>,
    buffer: ID3D12Resource,
    offset: u64,
    dst_stride: u32,
}
// SAFETY: D3D12 resources are free-threaded COM objects.
unsafe impl Send for RectIndirectCache {}

/// What a recording of the vertex buffers or the index buffer on a host list
/// rests on, beside the title's own set calls (which empty the note): the
/// list and its refreshes ([`HostList::refresh_key`]: another host list has
/// nothing set, and after the list's refreshes were emptied each copy is
/// asked again), the count of changes and the frame the host copies were
/// found at (as [`Memo`] keeps its answers), and the pipeline's vertex slots
/// (0 for the index buffer).
type InputKey = ((u64, u64), u64, u64, u32);

/// The host resource of a view made at a single slot of a list's own
/// ([`State::held`]).
struct HeldResource(#[allow(dead_code)] ID3D12Resource);
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for HeldResource {}

/// The repeat check found a skipped push of `what` (at `at`, under the
/// note `note`) missing: counted, the first 16 said.
#[cfg(feature = "diagnostics")]
fn repeat_differs(what: &str, at: u64, note: u64) {
    use crate::descriptor::host::drawstat;
    drawstat::add(drawstat::REPEAT_DIFFERENT, 1);
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
        tracing::warn!(
            at = format_args!("{at:#x}"),
            note,
            "bind path check: {what} was skipped as a repeat but its list does not have it (the first 16 are said)"
        );
    }
}

/// Who asks the bind path for a host copy by address, for the counts
/// (`drawstat::FINDS` + this, but for the last).
#[derive(Clone, Copy)]
enum Asker {
    Vertex,
    Index,
    RootCbv,
    ViewBias,
    Constants,
    Indirect,
    /// A buffer view of a table, resolved by `buffer_copy` (one or two
    /// finds).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    TableView,
    /// Counted apart (`drawstat::FIND_ROOT_SRV`).
    RootSrv,
}

impl Asker {
    #[cfg(feature = "diagnostics")]
    fn words(self) -> &'static str {
        match self {
            Asker::Vertex => "a vertex buffer",
            Asker::Index => "an index buffer",
            Asker::RootCbv => "a root constant view",
            Asker::RootSrv => "a root shader resource view",
            Asker::ViewBias => "a root view's bias",
            Asker::Constants => "a table's constant view",
            Asker::Indirect => "indirect arguments or count",
            Asker::TableView => "a table's buffer view",
        }
    }
}

/// Slots of a [`Memo`].
const MEMO_SLOTS: usize = 64;

/// The host copies `crate::shadow::find` gave a list's draws, by (address,
/// length), one per slot by a hash of the two (a later answer takes the
/// slot); bytes of the fed heap are answered ahead of it ([`Memo::find`]). An answer stands while no change was told
/// (`crate::descriptor::stage::seq`: every change of what `find` answers
/// for an address is told, `crate::shadow`), in the frame it was given in.
/// Emptied when the count moves or the frame changes (at the next ask), and
/// when the list's tables are done or its state cleared: it holds copies no
/// longer than the list's own refreshes do, and never keeps a window of
/// memory outside buffers from being let go once its list has run
/// (`crate::shadow::let_go_idle` lets one go only when nothing else holds
/// it).
#[derive(Default)]
struct Memo {
    /// 4-entry inline MRU span cache: hits across differing offsets inside the
    /// same non-fed buffer (e.g., 256+ indirect argument/count reads per frame)
    /// without hitting `shadow::find` or cloning `Arc<Shadow>`.
    recent: [Option<crate::shadow::Bounded>; 4],
    recent_filled: u8,
    slots: Vec<Option<(u64, u64, std::sync::Arc<crate::shadow::Shadow>)>>,
    /// Occupied indices in `slots` so `Memo::clear_into` touches only populated
    /// entries instead of scanning all 64 slots on every list reset.
    dirty_slots: Vec<u16>,
    /// Slots that hold an answer.
    filled: usize,
    /// The count of changes, shadow table generation, and frame the answers were given at.
    seq: u64,
    opened: u64,
    frame: u64,
}

impl Memo {
    fn clear(&mut self) {
        let mut reap = crate::host::DeferredReap::default();
        self.clear_into(&mut reap);
        reap.flush();
    }

    fn clear_into(&mut self, reap: &mut crate::host::DeferredReap) {
        if self.recent_filled > 0 {
            for entry in &mut self.recent {
                if let Some(b) = entry.take()
                    && std::sync::Arc::strong_count(&b.copy) == 1
                {
                    reap.push_shadow(b.copy);
                }
            }
            self.recent_filled = 0;
        }
        if self.filled > 0 {
            for idx in self.dirty_slots.drain(..) {
                if let Some((_, _, shadow)) = self.slots[idx as usize].take()
                    && std::sync::Arc::strong_count(&shadow) == 1
                {
                    reap.push_shadow(shadow);
                }
            }
            self.filled = 0;
        }
    }

    /// Borrows the copy `crate::shadow::find(address, len)` gives now without
    /// cloning/dropping the `Arc<Shadow>` on every draw (eliminating cross-core
    /// atomic refcount ping-pong on the single shared fed-heap `Arc<Shadow>`).
    #[track_caller]
    fn find_ref(&mut self, address: u64, len: u64, asker: Asker) -> Option<&std::sync::Arc<crate::shadow::Shadow>> {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        #[cfg(not(feature = "diagnostics"))]
        let _ = asker;
        if let Some(fed) = crate::heapfeed::copy_holding(address, len) {
            #[cfg(feature = "diagnostics")]
            {
                drawstat::add(drawstat::RESOLVED_FED, 1);
                if crate::perf_flags::diag_checks() {
                    let stamp = crate::descriptor::stage::seq();
                    let fresh = crate::shadow::find(address, len);
                    resolved_check::compare(
                        asker.words(),
                        "the fed heap",
                        address,
                        len,
                        stamp,
                        None,
                        Some((fed, address, len)),
                        fresh.as_ref().map(|f| (f, address, len)),
                    );
                }
            }
            return Some(fed);
        }
        // Lock-free permanent 256 MiB piece buffer: avoids `SHADOWS.read()`,
        // `Arc::clone`/`Arc::drop`, and evicting real buffers out of `Memo`.
        if let Some(piece) = crate::pieces::answer_static(address) {
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::RESOLVED_MEMO, 1);
            return Some(piece);
        }
        let seq = crate::descriptor::stage::seq();
        let opened = crate::shadow::opened();
        let frame = crate::frame::current();
        if seq != self.seq || opened != self.opened || frame != self.frame {
            self.clear();
            self.seq = seq;
            self.opened = opened;
            self.frame = frame;
        }
        let end = address.checked_add(len.max(1))?;
        if self.recent_filled > 0 {
            let hit0 = match &self.recent[0] {
                Some(b) if b.from <= address && address < b.until && end <= b.end => {
                    Some(b.object.as_ref().is_none_or(|o| o.in_class()))
                }
                _ => None,
            };
            match hit0 {
                Some(true) => {
                    let shadow = &self.recent[0].as_ref().unwrap().copy;
                    #[cfg(feature = "diagnostics")]
                    {
                        drawstat::add(drawstat::RESOLVED_MEMO, 1);
                        if crate::perf_flags::diag_checks() {
                            let fresh = crate::shadow::find(address, len);
                            resolved_check::compare(
                                asker.words(),
                                "the draw state's memo",
                                address,
                                len,
                                self.seq,
                                None,
                                Some((shadow, address, len)),
                                fresh.as_ref().map(|f| (f, address, len)),
                            );
                        }
                    }
                    shadow.used_again();
                    return Some(shadow);
                }
                Some(false) => {
                    self.recent[0] = None;
                    self.recent_filled = self.recent_filled.saturating_sub(1);
                }
                None => {
                    for idx in 1..self.recent.len() {
                        let matched = match &self.recent[idx] {
                            Some(b) if b.from <= address && address < b.until && end <= b.end => {
                                Some(b.object.as_ref().is_none_or(|o| o.in_class()))
                            }
                            _ => None,
                        };
                        match matched {
                            Some(true) => {
                                // Keep slot 0/1 alternating buffer pairs in place to avoid
                                // copying 128B on every alternating hit; promote deeper slots.
                                let out_idx = if idx >= 2 {
                                    self.recent.swap(0, idx);
                                    0
                                } else {
                                    idx
                                };
                                let shadow = &self.recent[out_idx].as_ref().unwrap().copy;
                                #[cfg(feature = "diagnostics")]
                                {
                                    drawstat::add(drawstat::RESOLVED_MEMO, 1);
                                    if crate::perf_flags::diag_checks() {
                                        let fresh = crate::shadow::find(address, len);
                                        resolved_check::compare(
                                            asker.words(),
                                            "the draw state's memo",
                                            address,
                                            len,
                                            self.seq,
                                            None,
                                            Some((shadow, address, len)),
                                            fresh.as_ref().map(|f| (f, address, len)),
                                        );
                                    }
                                }
                                shadow.used_again();
                                return Some(shadow);
                            }
                            Some(false) => {
                                self.recent[idx] = None;
                                self.recent_filled = self.recent_filled.saturating_sub(1);
                                break;
                            }
                            None => {}
                        }
                    }
                }
            }
        }
        if self.slots.is_empty() {
            self.slots.resize_with(MEMO_SLOTS, || None);
        }
        let h = (address ^ address >> 17 ^ len.rotate_left(29)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let i = (h >> 58) as usize % MEMO_SLOTS;
        let hit = matches!(&self.slots[i], Some((a, l, _)) if *a == address && *l == len);
        if hit {
            let shadow = &self.slots[i].as_ref().unwrap().2;
            #[cfg(feature = "diagnostics")]
            {
                drawstat::add(drawstat::RESOLVED_MEMO, 1);
                if crate::perf_flags::diag_checks() {
                    let fresh = crate::shadow::find(address, len);
                    resolved_check::compare(
                        asker.words(),
                        "the draw state's memo",
                        address,
                        len,
                        self.seq,
                        None,
                        Some((shadow, address, len)),
                        fresh.as_ref().map(|f| (f, address, len)),
                    );
                }
            }
            shadow.used_again();
            return Some(shadow);
        }
        #[cfg(feature = "diagnostics")]
        drawstat::add(
            match asker {
                Asker::RootSrv => drawstat::FIND_ROOT_SRV,
                asker => drawstat::FINDS + asker as usize,
            },
            1,
        );
        let bounded = crate::shadow::find_bounded(address, len)?;
        // Refresh `self.opened` if `find_bounded` created a new shadow copy so the
        // very next call doesn't immediately invalidate our fresh cache entry.
        if bounded.opened != self.opened {
            self.clear();
            self.seq = crate::descriptor::stage::seq();
            self.opened = bounded.opened;
            self.frame = frame;
        }
        if bounded.until > bounded.from.saturating_add(1) {
            // Insert into MRU slot 0, shifting older entries down (keeps up to 4 active spans).
            let had_tail = self.recent[3].is_some();
            self.recent.rotate_right(1);
            self.recent[0] = Some(bounded);
            if !had_tail {
                self.recent_filled = (self.recent_filled + 1).min(4);
            }
            return self.recent[0].as_ref().map(|b| &b.copy);
        }
        if self.slots[i].is_none() {
            self.filled += 1;
            self.dirty_slots.push(i as u16);
        }
        self.slots[i] = Some((address, len, bounded.copy));
        self.slots[i].as_ref().map(|s| &s.2)
    }
}

/// Diagnostics builds: every kept answer
/// used is compared with the one found now; differences counted, the first
/// few said.
#[cfg(feature = "diagnostics")]
mod resolved_check {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use crate::descriptor::host::drawstat;
    use crate::shadow::Shadow;

    /// A kept answer (`kept`: copy, address, bytes) against the one found
    /// now (`fresh`), for `asker`, kept by `cache` with the count of
    /// changes at `stamp`: a memo's (`range` none: any change since empties
    /// it), or a staged view's, the count up to which no change told met
    /// its `range`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compare(
        asker: &str,
        cache: &str,
        address: u64,
        len: u64,
        stamp: u64,
        range: Option<(u64, u64)>,
        kept: Option<(&Arc<Shadow>, u64, u64)>,
        fresh: Option<(&Arc<Shadow>, u64, u64)>,
    ) {
        drawstat::add(drawstat::CHECK_COMPARED, 1);
        let same = match (kept, fresh) {
            (Some(k), Some(f)) => Arc::ptr_eq(k.0, f.0) && k.1 == f.1 && k.2 == f.2,
            (None, None) => true,
            _ => false,
        };
        if same {
            return;
        }
        // A change told since the stamp that could account for it: the
        // kept answer may be one a change on another thread replaced
        // meanwhile. None: a change of the answer was not told (the
        // premise of the kept answers).
        let now = crate::descriptor::stage::seq();
        let told = match range {
            Some(range) => crate::descriptor::stage::met_since(stamp, range),
            None => now != stamp,
        };
        drawstat::add(if told { drawstat::CHECK_DIFFERENT_TOLD } else { drawstat::CHECK_DIFFERENT }, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            let copy = |c: Option<(&Arc<Shadow>, u64, u64)>| match c {
                Some((s, a, l)) => {
                    let (start, bytes) = s.span();
                    format!("copy {} of {start:#x}+{bytes:#x} ({}), read {a:#x}+{l:#x}", s.id(), s.placement())
                }
                None => "none".into(),
            };
            tracing::warn!(
                address = format_args!("{address:#x}"),
                len,
                stamp,
                now,
                told,
                "bind path check: {cache} kept for {asker} another host copy than a find gives now: kept {}, found {} \
                 (the first 16 are said)",
                copy(kept),
                copy(fresh),
            );
        }
    }
}

/// The temporaries of a bind, kept with the list's state so that a bind
/// allocates none (a run's profile: heap allocation 6% of the recording
/// threads' samples). Each is emptied where it is filled; what one holds
/// between binds is never read.
/// Reusable scratch vectors for [`State::table_lists`] / [`State::stage_lists`],
/// boxed behind a single pointer so each bind swaps 8 bytes instead of 6 `Vec` headers.
#[derive(Default)]
struct ListScratch {
    words: Vec<u32>,
    starts: Vec<Placed>,
    selected: Vec<u32>,
    viewed: Vec<(u32, ResourceType, [u64; 4])>,
    twins: Vec<(u32, View, View)>,
    twin_kinds: Vec<Option<ResourceType>>,
}

impl ListScratch {
    fn clear(&mut self) {
        use crate::host::Reuse;
        let ListScratch { words, starts, selected, viewed, twins, twin_kinds } = self;
        words.reuse();
        starts.reuse();
        selected.reuse();
        viewed.reuse();
        twins.reuse();
        twin_kinds.reuse();
    }

    fn retained_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + retained_vec_bytes(&self.words)
            + retained_vec_bytes(&self.starts)
            + retained_vec_bytes(&self.selected)
            + retained_vec_bytes(&self.viewed)
            + retained_vec_bytes(&self.twins)
            + retained_vec_bytes(&self.twin_kinds)
    }
}

/// Loop-invariant context passed by pointer to [`State::list_entry`] and
/// [`State::stand`] cold helpers to eliminate repeated Win64 stack argument spills.
#[derive(Clone, Copy)]
struct ListEntryCtx<'a> {
    list: &'a HostList,
    host: &'a crate::descriptor::host::HostHeap,
    heap_key: usize,
    staged_here: bool,
    stores: bool,
}

struct ListEntryCold<'a> {
    kind: ResourceType,
    read: bool,
    kept: Option<(Own, u32)>,
    touched_counts: Option<&'a mut bool>,
}

enum ColdEntryView {
    Refused(View),
    View(Option<View>),
}

struct PlaceScratch<'a> {
    words: &'a mut Vec<u32>,
    starts: &'a mut Vec<Placed>,
    viewed: &'a mut Vec<(u32, ResourceType, [u64; 4])>,
    twins: &'a mut Vec<(u32, View, View)>,
    twin_kinds: &'a mut Vec<Option<ResourceType>>,
}

struct StageListsSlowReq<'a> {
    list: &'a HostList,
    bl: BoundLists<'a>,
    table_plan: &'a crate::pipeline::host::TablePlan,
    at: At,
    slot: u8,
    table: u64,
    reads: Reads<'a>,
    reach: u32,
    compute: bool,
    stores: bool,
    needs_slot_views: bool,
    strip_packed: bool,
    probe_target: Option<(usize, u32)>,
}

struct StageListsPackReq<'a> {
    list: &'a HostList,
    host: &'a crate::descriptor::host::HostHeap,
    heap_key: usize,
    compute: bool,
}

struct CarryLoopState<'a> {
    built: &'a mut Built,
    shifts: &'a [std::sync::atomic::AtomicU8],
    stage_ctx_cache: &'a mut Option<crate::descriptor::stage::StageLookupCtx>,
    stage_ctx_local: Option<crate::descriptor::stage::StageLookupCtx>,
    table: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    first: u32,
    in_heap: u32,
    list_id: u64,
    now: Counts,
    reads: Reads<'a>,
    hv_range: Option<(u64, u64)>,
    owing_words: usize,
    owing_lo: usize,
    owing_hi: usize,
    carried_slow: u64,
    lasts_mask: u8,
    all_in_heap: bool,
    counts_clean: bool,
    shifts_clean: bool,
    emptied: bool,
    opened: bool,
    pack_t252: bool,
    unbuilt: bool,
    has_packed_shift: bool,
    changed: bool,
    bytes_dirty: bool,
    touched_counts: bool,
}

struct StandBuildReq<'a> {
    shifts: &'a [std::sync::atomic::AtomicU8],
    stage_ctx_cache: &'a mut Option<crate::descriptor::stage::StageLookupCtx>,
    table: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    first: u32,
    in_heap: u32,
    described: Described,
    writes: u64,
    layout: u64,
    list_id: u64,
    now: Counts,
    now_shift_epoch: u64,
    reads: Reads<'a>,
    is_transient: bool,
    pack_t252: bool,
}

struct StandRetakeReq<'a> {
    shifts: &'a [std::sync::atomic::AtomicU8],
    stage_ctx_cache: &'a mut Option<crate::descriptor::stage::StageLookupCtx>,
    table: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    first: u32,
    in_heap: u32,
    now: Counts,
    now_shift_epoch: u64,
    reads: Reads<'a>,
    pack_t252: bool,
}

#[derive(Default)]
struct Scratch {
    /// Overflow storage for a stage's user-data dwords when `dwords > 64` ([`State::bind`]).
    values: Vec<u32>,
    /// The tables' user-data dwords of a stage that reads its tables
    /// through lists, by root parameter ([`State::table_lists`]).
    made: Vec<(u8, u32)>,
    /// [`State::memory_ready`]: the root views' addresses and the root
    /// constants.
    addresses: Vec<u64>,
    constants: Vec<u32>,
    /// [`State::set_targets`]: the host's render target views.
    rtvs: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
    /// Boxed [`State::table_lists`] scratch vectors.
    lists: Option<Box<ListScratch>>,
}

impl Scratch {
    fn clear(&mut self) {
        use crate::host::Reuse;
        let Scratch { values, made, addresses, constants, rtvs, lists } = self;
        values.reuse();
        made.reuse();
        addresses.reuse();
        constants.reuse();
        rtvs.reuse();
        if let Some(l) = lists.as_mut() {
            l.clear();
        }
    }
}

/// Memory the list handed out for the CPU to write and the GPU to read at
/// the same address, the list's until its reset: ours, from our heap, not
/// title memory. A root view bound inside it shows the block's bytes as
/// they are when the list is submitted, in the host list's upload memory;
/// no copy of title memory is made for it.
struct UploadBlock {
    start: u64,
    len: u64,
    /// The block's bytes in the host list's upload memory: the buffer, the
    /// offset there and the host GPU address. Made at the first bind, and
    /// again after a cut (the part before keeps its own memory).
    copy: Option<(ID3D12Resource, u64, u64)>,
}

/// Root views bound inside a list's upload block, and their bytes, since
/// the last report.
#[cfg(feature = "diagnostics")]
static UPLOAD_VIEWS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

impl Drop for State {
    fn drop(&mut self) {
        self.flush_draw_counts();
        for &(heap, first, n) in &self.dynamic {
            crate::descriptor::release_dynamic(heap, first, n);
        }
    }
}

fn retained_vec_bytes<T>(values: &Vec<T>) -> usize {
    values.capacity().saturating_mul(std::mem::size_of::<T>())
}

#[allow(dead_code)]
fn retained_map_bytes<K, V>(values: &crate::host::FastMap<K, V>) -> usize {
    values
        .capacity()
        .saturating_mul(std::mem::size_of::<(K, V)>())
}

impl State {
    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its lists and root views took, and what those slots
    /// show, are given back, not kept until the title resets the list.
    /// shortcut: a list the title runs a second time without a reset then
    /// reads slots others may have taken (logged once).
    pub(crate) fn tables_done(&mut self) {
        self.bump_draw_state();
        self.memo.clear();
        self.input_vertex = None;
        self.input_index = None;
        self.input_copies.clear();
        self.clear_rect_indirect_cache();
        // The staged slots its lists named may be given back.
        self.live.end();
        if self.tables_gone && self.dynamic.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("descriptor tables: a list ran again after they were given back"));
        }
        for (heap, first, n) in self.dynamic.drain(..) {
            crate::descriptor::release_dynamic(heap, first, n);
        }
        self.held.clear();
        self.root_uav_slots.clear();
        // The lists name the slots given back: built again at their next
        // bind (the tables stay described). Keep built scratch & persistent
        // map warm across mid-list dynamic-slot rollovers.
        let slot_gen = self.slot_table_gen;
        self.table_slots.iter_mut().flatten().for_each(|s| {
            if s.dirty && s.state_gen == slot_gen {
                s.built.made = false;
                s.built.slot_chunk = 0;
                s.built.slot_mask = 0;
                for (i, alt) in s.alts.iter_mut().enumerate() {
                    if let Some(alt) = alt.as_mut() {
                        alt.made = false;
                        alt.slot_chunk = 0;
                        alt.slot_mask = 0;
                        if !alt.prior {
                            s.alt_layouts[i] = 0;
                        }
                    }
                }
            }
        });
        self.persistent.invalidate_all();
        self.singles.1.clear();
        self.byte_views.clear();
        self.list_views.clear();
        self.last_list_view = (0, 0, ListView::default());
        self.tables_gone = true;
    }
}

/// A table slot index. `tablefill::INDEX` is the complete index field in
/// an entry, so the byte-slot lists need no wider integer.
type TableSlot = u16;
const _: () = assert!(crate::tablefill::INDEX <= TableSlot::MAX as u32);

/// A view table's list of host view slots ([`State::table_lists`]): a word
/// per slot of the table, the slot its entry's record names
/// ([`State::list_entry`]) for an entry its layout names and the null slot
/// for one it does not (the title does not write such a slot: it holds the
/// page's earlier bytes). Built once at the first draw or dispatch
/// that reads the table, from its description (`crate::tablefill`): a
/// transient table is not written after its fill, so a later bind finds
/// the list where it lies and reads nothing of the table.
///
/// The list stands in the part of the title's list it was built in
/// ([`State::replay`]), in the host list it was built for (its words lie in
/// that list's scratch memory and name the slots it holds), while the state
/// is live as it was then ([`State::live`]: the staged slots it names stay
/// what they show), for the view heap it names slots
/// of, and for a persistent table while nothing wrote into the table
/// (`crate::tablefill::writes`); otherwise it is built again.
///
/// The list's words are the table's: every stage that reads the table reads
/// them (or its own copy of them with some entries replaced,
/// [`State::stage_lists`]). Making an entry's memory readable is the
/// reading stage's work, done for the entries that stage names or selects
/// and no others (a table holds views its stages do not all read, and a
/// view with no steady answer is made readable at every use); an entry
/// named by its bytes' place has the list's read of the fed heap noted at
/// the build, whoever reads it ([`bytes_word`]). So each entry keeps whether that work is
/// owed ([`OWED`]): not done yet, or done with no steady answer (`readable`:
/// unordered access through a copy whose writes do not stay, a view the
/// title placed, a depth texture, unordered access to a texture), and how
/// long the work done stands ([`Lasts`], at [`LASTS_SHIFT`]). A bind does
/// it for the owed entries its stage reads, through the entry's view with
/// nothing taken ([`State::read_entry`]), and reads nothing else; with no
/// entry owed (`owed`), it reads no entry at all. Which those are it finds
/// without a look at the table's other entries: the owed entries are bits
/// by slot (`owing`), and so are the entries a stage names
/// (`TablePlan::named_bits`).
///
/// What undoes that work is an event of the host list, told by the counts
/// the state keeps: the list's bits of buffer views or of texture views
/// emptied ([`Seen`]), after which the work of the entries that lasts
/// until then ([`Lasts::Counts`]) is owed again; a write lock on a buffer
/// object opened, after which the work of the entries of buffer objects'
/// copies is ([`Lasts::Opening`]); and a staged view's slot that may have
/// moved (`stage::moved`), after which the entries are taken again by the
/// function that built them. An entry whose copy's card buffer is the
/// layer's ([`Lasts::List`]) owes nothing more while the list stands: the
/// host list holds the copy, which is all it needs of it.
///
/// A transient table is filled anew for nearly every draw, and most of a
/// fill's records are those of the fill before at the same root slot (the
/// title's flush fills a table whole when one of its slots was bound). So
/// where the list of the fill before would stand but for the new fill, the
/// new list is built from it ([`State::stand`]): an entry whose record's
/// 32 bytes are the ones its word was found from keeps its word, its owed
/// work and how long that lasts, exactly as in a list that stands. The
/// others are found as a build finds them; so is a constant view whose
/// place holds bytes taken when it was made (a copy on the card, scratch
/// memory): only constants the card reads in place are carried, since a
/// fill is at another point of the list than the fill before. A single
/// slot of the list's own is taken again for the same record, as at a walk
/// again. A list no word of which changed keeps its place too.
/// Sentinel value in [`Built::records`] for an entry past the heap's end
/// (`NO_RECORD[0] as u32 == u32::MAX != VIEW_TAG`), letting `records` store
/// cache-line-aligned 32-byte `[u64; 4]` instead of 40-byte `Option<[u64; 4]>`.
const NO_RECORD: [u64; 4] = [u64::MAX, 0, 0, 0];

#[derive(Default)]
struct Built {
    /// It holds a list.
    made: bool,
    /// True while this persistent entry's index is already recorded in `PersistentBuilt::touched`
    /// for the current reset generation.
    in_touched: bool,
    /// `PersistentBuilt::epoch` at which this persistent copy was last used/built (entries with
    /// `epoch - last_used_gen > IDLE_RESETS` are recycled on sweep).
    last_used_gen: u32,
    /// Cached `size_of::<Built>() + self.retained_bytes()` maintained for
    /// `PersistentBuilt::active_bytes` so `State::retained_bytes` is O(1).
    cached_bytes: usize,
    /// Where it stands: the part of the title's list, the host list
    /// ([`HostList::id`]), the state's serial in the order of lists
    /// ([`State::live`]), the view heap (`heap_key`), the persistent
    /// table's writes (else 0).
    part: u64,
    list: u64,
    live: u64,
    heap: usize,
    writes: u64,
    /// The counts its entries' words and work stand under.
    counts: Counts,
    /// Bitmask of non-`OWED` [`Lasts`] variants currently present in `entries`
    /// (`LASTS_MASK_COUNTS | LASTS_MASK_OPENING`; adapted from `01-vodka` `2d1dc51`),
    /// letting `fast_placed` and `stand()` skip count-change rescans when no entry
    /// depends on the bumped counter.
    lasts_mask: u8,
    /// Bitmask of staging domains referenced by entries in this list
    /// (`DOMAIN_TABLE = 1`, `DOMAIN_PLACED = 2`, `DOMAIN_SHARED_FRAMED = 4`).
    /// `0` means no staged entries (never invalidated by `stage::moved_domains()`).
    stage_domains: u8,
    /// The table's size in slots.
    count: u32,
    /// The entries its layout names, each its index in the table, its class
    /// (`crate::tablefill::CLASS_SHIFT`), how long its work done stands
    /// ([`Lasts`], at [`LASTS_SHIFT`]), whether its work is owed again at
    /// its next use ([`OWED`]) and what its word is ([`Own`], at
    /// [`OWN_SHIFT`]).
    entries: Vec<u32>,
    /// How many of `entries` are [`OWED`], and which, a bit by the entry's
    /// slot of the table. `[owing_lo..owing_hi)` bounds the non-zero words of `owing`.
    owed: u32,
    owing: Vec<u64>,
    owing_lo: usize,
    owing_hi: usize,
    /// By slot of the table, its entry's place in `entries` plus one (0: the
    /// layout names none there). Kept at high-water length (never truncated) so
    /// alternating table sizes avoid repeated `resize`/`extend_with` zeroing.
    at: Vec<u16>,
    /// The list: a word per slot, at least one, kept at high-water length.
    words: Vec<u32>,
    /// Active logical length of `words` (`count.max(1) <= words.len()`).
    word_len: usize,
    /// High-water dirty prefix of `words`/`at` deferred by `Built::reuse()` and
    /// cleaned lazily once at the start of cold build in `State::stand()`.
    dirty_word_len: usize,
    /// True when every index in `words`/`at` NOT present in `entries` (and outside
    /// `0..dirty_word_len`) already holds `filled_null` / `0`.
    filled_valid: bool,
    filled_null: u32,
    /// The slots whose word names bytes of the fed heap by their place
    /// ([`bytes_word`]): a stage whose program takes one as a slot alone
    /// reads a view of them at it, in a list of its own
    /// ([`State::stage_lists`]).
    bytes: Vec<TableSlot>,
    /// Inline bitset of `bytes` slots `< 256` (4 words = 256 slots) + overflow flag
    /// for slots `>= 256`, letting `stage_lists` skip scanning `Built::bytes`.
    bytes_bits: [u64; 4],
    bytes_overflow: bool,
    /// Where its words lie: the scratch chunk (its buffer, as a number) and
    /// the byte offset there.
    chunk: usize,
    offset: u64,
    /// `V3-4.1`: `quad_abs + 1` when `(chunk, offset)` lies inside the unified
    /// 32 MiB ReBAR `SlotTableRing` (`0` when in a per-`HostList` `Scratch` chunk).
    ring_quad_abs: u64,
    /// True iff any entry in `entries` owns a per-list `SINGLES` descriptor slot
    /// (`Own::View`, `Own::Refused`, or single-slot `Own::Place` constant), which
    /// forbids reusing `Built` across `HostList` resets.
    has_list_owned: bool,
    /// True iff any entry in `words` references the permanent fed-heap via
    /// `CONSTANTS_IN_HEAP` or `BYTES_IN_HEAP` (requires one `hold_fed_list` on a new `HostList`).
    has_fed_heap_ref: bool,
    /// Cached materialized copy of `words` with `bytes[0..64]` entries marked in
    /// `slot_mask` replaced by single-slot SRVs for `every_slot`/`slot_bits` binds
    /// and/or packed shift bits `28..30` stripped when `slot_stripped` is true.
    slot_chunk: usize,
    slot_offset: u64,
    slot_mask: u64,
    slot_stripped: bool,
    slot_words: Vec<u32>,
    /// A transient table's, for a build from the list of the fill before
    /// at this root slot ([`State::stand`]): whether a list stood here when
    /// the fill now bound was bound ([`State::set_table`]), the layout the
    /// list was built from, and by entry the 32 bytes of the record its
    /// word was found from (none past the heap's end).
    prior: bool,
    layout: u64,
    layout_hdr: u64,
    records: Vec<[u64; 4]>,
    /// During the bind that built the list from the list before: the
    /// entries the build found anew, a bit by the entry's slot of the table
    /// (their work was done by the build; the carried ones' is owed work).
    found: Vec<u64>,
    /// Phase 20B: true iff any non-heap word in `words[..word_len]` carries a packed
    /// `(shift >> 2)` or `TABLE_STRUCTURE` tag in bits `28..30` (`LARP_PACKED_T252=1`).
    /// Unpacked HLSL replacement shaders (`!t.host.packed_t252`) strip bits `28..30`
    /// only when this flag is true, keeping 97%+ of tables on the zero-copy fast path.
    has_packed_shift: bool,
    /// `HostHeap::table_shift_epoch()` observed before packing `words[..word_len]`.
    /// When the live epoch advances, `sync_built_packed_shifts` re-verifies every
    /// non-heap word against `HostHeap::shift_of` so packed `t252` shift bits can
    /// never go stale (`#6436`).
    shift_epoch: u64,
}

const PACKED_SHIFT_BITS: u32 =
    (3 << larp_shader::emit::TABLE_SHIFT_SHIFT) | larp_shader::emit::TABLE_STRUCTURE;

#[inline(always)]
fn packed_t252_fast() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        let on = larp_shader::emit::packed_t252_enabled();
        STATE.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    init()
}

#[inline(always)]
fn pack_table_word_from(shifts: &[std::sync::atomic::AtomicU8], word: u32, pack_t252: bool) -> u32 {
    if !pack_t252 || (word as i32) < 0 {
        return word;
    }
    let sh = shifts.get(word as usize).map_or(0, |h| u32::from(h.load(Ordering::Acquire)));
    if sh == 0 {
        return word;
    }
    if sh == larp_shader::emit::SHIFT_STRUCTURE {
        word | larp_shader::emit::TABLE_STRUCTURE
    } else {
        word | (((sh >> 2) & 3) << larp_shader::emit::TABLE_SHIFT_SHIFT)
    }
}

#[allow(dead_code)]
#[inline(always)]
fn pack_table_word(host: &crate::descriptor::host::HostHeap, word: u32, pack_t252: bool) -> u32 {
    if !pack_t252 || (word as i32) < 0 {
        return word;
    }
    pack_table_word_from(host.shift_slice(), word, true)
}

#[inline(always)]
fn unpack_table_slot(word: u32) -> u32 {
    if word & larp_shader::emit::CONSTANTS_IN_HEAP != 0 {
        word
    } else {
        word & larp_shader::emit::TABLE_SLOT_MASK
    }
}

#[inline(always)]
fn word_has_packed_shift(word: u32) -> bool {
    (word & larp_shader::emit::CONSTANTS_IN_HEAP) == 0 && (word & PACKED_SHIFT_BITS) != 0
}

/// Re-checks packed raw-view shift bits (`bits 28..30`) on every built, non-heap
/// entry of `built` against the live shift table (`shift_of`), updating `built.words`
/// and `ENTRY_PACKED_SHIFT` in place whenever a referenced slot's shift changed.
/// Returns `true` iff at least one table word changed (requiring a fresh ReBAR /
/// scratch upload of `built.word_slice()`).
#[inline]
fn sync_packed_shifts_with(
    built: &mut Built,
    now_shift_epoch: u64,
    mut shift_of: impl FnMut(u32) -> u32,
) -> bool {
    built.slot_chunk = 0;
    built.slot_mask = 0;
    let mut changed = false;
    let mut has_packed = false;
    let n_words = built.word_len.min(built.words.len());
    for e in &mut built.entries {
        let v = *e;
        if (v & (UNBUILT | ENTRY_BYTES)) != 0 {
            continue;
        }
        let k = (v & crate::tablefill::INDEX) as usize;
        if k >= n_words {
            continue;
        }
        let old_word = built.words[k];
        if (old_word as i32) < 0 {
            continue;
        }
        let slot = old_word & larp_shader::emit::TABLE_SLOT_MASK;
        let sh = shift_of(slot);
        let new_word = if sh == 0 {
            slot
        } else if sh == larp_shader::emit::SHIFT_STRUCTURE {
            slot | larp_shader::emit::TABLE_STRUCTURE
        } else {
            slot | (((sh >> 2) & 3) << larp_shader::emit::TABLE_SHIFT_SHIFT)
        };
        let entry_packed = (new_word & PACKED_SHIFT_BITS) != 0;
        has_packed |= entry_packed;
        if new_word != old_word {
            built.words[k] = new_word;
            changed = true;
        }
        let next_v = if entry_packed {
            v | ENTRY_PACKED_SHIFT
        } else {
            v & !ENTRY_PACKED_SHIFT
        };
        if next_v != v {
            *e = next_v;
        }
    }
    built.has_packed_shift = has_packed;
    built.shift_epoch = now_shift_epoch;
    changed
}

#[cold]
#[inline(never)]
fn sync_built_packed_shifts(
    host: &crate::descriptor::host::HostHeap,
    built: &mut Built,
    now_shift_epoch: u64,
) -> bool {
    let shifts = host.shift_slice();
    sync_packed_shifts_with(built, now_shift_epoch, |slot| {
        shifts.get(slot as usize).map_or(0, |h| u32::from(h.load(Ordering::Acquire)))
    })
}

/// The counts a list's entries were walked under ([`Built`]):
/// domain-split `stage::moved_domains`, and [`Seen`]'s of the bits of buffer
/// views, of texture views and of buffer objects' views emptied.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Counts {
    moved: [u64; 3],
    buffers: u64,
    textures: u64,
    objects: u64,
}

/// The entries of a table a stage reads: those it names (`TablePlan::named`,
/// by entry, and as bits) and those a bind selects beside them (by a root
/// constant, or moved halves through), in order.
#[derive(Clone, Copy)]
struct Reads<'a> {
    bits: &'a [u64],
    picks: &'a [u32],
}

impl Reads<'_> {
    #[inline]
    fn names(&self, k: u32) -> bool {
        let idx = (k >> 6) as usize;
        self.bits.get(idx).is_some_and(|&w| (w >> (k & 63)) & 1 != 0)
    }

    #[inline]
    fn has(&self, k: u32) -> bool {
        self.names(k) || (!self.picks.is_empty() && self.picks.binary_search(&k).is_ok())
    }
}

const SLOT_TABLE_ALTS: usize = 8;

/// The view table a root parameter has, as the title last bound it there:
/// its address, what describes it, and its list if it is a transient table
/// (a persistent table's is the state's, [`State::persistent`]).
struct SlotTable {
    dirty: bool,
    alt_dirty_mask: u8,
    alt_len: u8,
    alt_cursor: u8,
    state_gen: u64,
    table: u64,
    described: Described,
    built: Box<Built>,
    /// Inline layout tag for each slot in `alts` (`0` when empty or not `made|prior`),
    /// fitting all 8 tags in one 64-byte cache line for O(1) lookup in `set_table`.
    alt_layouts: [u64; SLOT_TABLE_ALTS],
    /// Secondary built tables for this root slot so passes that cycle
    /// across up to nine transient layouts hit incremental carry builds
    /// with O(1) pointer swap instead of shifting on every draw.
    alts: [Option<Box<Built>>; SLOT_TABLE_ALTS],
    /// Cached sum of `size_of::<Built>() + a.retained_bytes()` over `alts`,
    /// refreshed only when `alt_dirty_mask != 0`.
    alts_bytes: usize,
    /// Cached `size_of::<Built>() + built.retained_bytes() + alts_bytes` computed
    /// during `SlotTable::forget()` while hot in L1; `usize::MAX` means dirty.
    cached_bytes: usize,
}

impl Default for SlotTable {
    fn default() -> Self {
        Self {
            dirty: false,
            alt_dirty_mask: 0,
            alt_len: 0,
            alt_cursor: 0,
            state_gen: 0,
            table: 0,
            described: Described::None,
            built: Box::default(),
            alt_layouts: [0; SLOT_TABLE_ALTS],
            alts: [None, None, None, None, None, None, None, None],
            alts_bytes: 0,
            cached_bytes: usize::MAX,
        }
    }
}

/// Direct-indexed storage for persistent table [`Built`] lists, avoiding
/// per-bind `FastMap` hashing and using a generation counter so 16 out of 17
/// `State::clear_into` calls do ZERO cross-core `Box<Built>` pointer chases on
/// `larp-land`, lazily resetting/trimming each touched entry in L1 on next use.
#[derive(Default)]
struct PersistentBuilt {
    slots: Vec<Option<Box<Built>>>,
    active: Vec<u32>,
    /// Monotonic reset generation counter.
    epoch: u32,
    /// Earliest `last_used_gen` among entries in `active` (lazy sweep trigger).
    oldest_gen: u32,
    /// Cached sum of `size_of::<Built>() + b.retained_bytes()` across all entries in `active`,
    /// refreshed incrementally on `get_or_insert` (lazy reset/trim) and eviction.
    active_bytes: usize,
}

impl PersistentBuilt {
    #[inline]
    fn get(&self, i: u32) -> Option<&Built> {
        self.slots
            .get(i as usize)
            .and_then(Option::as_deref)
            .filter(|b| b.last_used_gen == self.epoch)
    }

    #[inline]
    fn get_or_insert(&mut self, i: u32, pool: &mut Vec<Box<Built>>, pool_bytes: &mut usize) -> &mut Box<Built> {
        let idx = i as usize;
        if idx >= self.slots.len() {
            self.slots.resize_with(idx + 1, || None);
        }
        if self.slots[idx].is_none() {
            let mut b = match pool.pop() {
                Some(b) => {
                    let sz = std::mem::size_of::<Built>() + b.retained_bytes();
                    *pool_bytes = pool_bytes.saturating_sub(sz);
                    b
                }
                None => Box::default(),
            };
            b.last_used_gen = self.epoch;
            b.in_touched = false;
            let sz = std::mem::size_of::<Built>() + b.retained_bytes();
            b.cached_bytes = sz;
            self.active_bytes += sz;
            if self.active.is_empty() {
                self.oldest_gen = self.epoch;
            }
            self.slots[idx] = Some(b);
            self.active.push(i);
        }
        let b = self.slots[idx].as_mut().unwrap();
        if b.last_used_gen != self.epoch {
            b.last_used_gen = self.epoch;
            let was_made = b.made;
            // `V3-4.1`: preserve cross-reset persistent `Built` lists placed in the
            // unified 32 MiB ReBAR `SlotTableRing` when no entry owns a per-list
            // `SINGLES` slot or per-frame `FrameSet` slot (`DOMAIN_SHARED_FRAMED`);
            // `State::stand()` validates `writes`, `moved_stale`, `shift_epoch`,
            // quadrant safety, and re-owes `readable()` on the new `HostList`.
            let keep_rebar = !cfg!(feature = "diagnostics")
                && was_made
                && !b.has_list_owned
                && (b.stage_domains & crate::descriptor::stage::DOMAIN_SHARED_FRAMED) == 0
                && b.ring_quad_abs != 0
                && b.chunk != 0
                && b.chunk == crate::descriptor::indirection::slot_table_ring_chunk();
            if !keep_rebar {
                b.made = false;
            }
            if was_made {
                b.trim_oversized();
                if keep_rebar && (b.words.is_empty() || b.at.is_empty()) {
                    b.made = false;
                }
                let new_sz = std::mem::size_of::<Built>() + b.retained_bytes();
                self.active_bytes = self.active_bytes.saturating_sub(b.cached_bytes) + new_sz;
                b.cached_bytes = new_sz;
            }
        }
        b
    }

    #[inline]
    fn get_ref(&self, i: u32) -> &Built {
        self.slots[i as usize].as_deref().unwrap()
    }

    fn invalidate_all(&mut self) {
        for &i in &self.active {
            if let Some(b) = self.slots[i as usize].as_mut() {
                b.made = false;
                b.slot_chunk = 0;
                b.slot_mask = 0;
            }
        }
    }

    fn retain_on_clear(&mut self, pool: &mut Vec<Box<Built>>, pool_bytes: &mut usize) {
        if self.active.is_empty() {
            return;
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.epoch = 1;
            self.oldest_gen = 1;
            for &i in &self.active {
                if let Some(b) = self.slots[i as usize].as_mut() {
                    b.made = false;
                    b.last_used_gen = 0;
                }
            }
            return;
        }
        if self.epoch.wrapping_sub(self.oldest_gen) > u32::from(IDLE_RESETS) {
            use crate::host::Reuse;
            let epoch = self.epoch;
            let slots = &mut self.slots;
            let active_bytes = &mut self.active_bytes;
            let mut max_age = 0u32;
            let mut new_oldest = epoch;
            self.active.retain(|&i| {
                let slot = &mut slots[i as usize];
                let Some(b) = slot.as_mut() else {
                    return false;
                };
                let age = epoch.wrapping_sub(b.last_used_gen);
                if age <= u32::from(IDLE_RESETS) {
                    if b.made {
                        let keep_rebar = !cfg!(feature = "diagnostics")
                            && !b.has_list_owned
                            && (b.stage_domains & crate::descriptor::stage::DOMAIN_SHARED_FRAMED) == 0
                            && b.ring_quad_abs != 0
                            && b.chunk != 0
                            && b.chunk == crate::descriptor::indirection::slot_table_ring_chunk();
                        if !keep_rebar {
                            b.made = false;
                        }
                        b.trim_oversized();
                        if keep_rebar && (b.words.is_empty() || b.at.is_empty()) {
                            b.made = false;
                        }
                        let new_sz = std::mem::size_of::<Built>() + b.retained_bytes();
                        *active_bytes = active_bytes.saturating_sub(b.cached_bytes) + new_sz;
                        b.cached_bytes = new_sz;
                    }
                    if age > max_age {
                        max_age = age;
                        new_oldest = b.last_used_gen;
                    }
                    true
                } else {
                    if let Some(mut old) = slot.take() {
                        *active_bytes = active_bytes.saturating_sub(old.cached_bytes);
                        if pool.len() < BUILT_POOL_MOST {
                            old.reuse();
                            *pool_bytes += std::mem::size_of::<Built>() + old.retained_bytes();
                            pool.push(old);
                        }
                    }
                    false
                }
            });
            self.oldest_gen = new_oldest;
            if self.active.is_empty() {
                self.slots.reuse();
                self.active.reuse();
                self.active_bytes = 0;
            }
        }
    }

    fn retained_bytes(&self) -> usize {
        retained_vec_bytes(&self.slots)
            + retained_vec_bytes(&self.active)
            + self.active_bytes
    }
}

/// Resolved view-heap state hoisted once across all stages of a single `State::bind`.
#[derive(Clone, Copy)]
struct BoundLists<'a> {
    heap: &'a crate::descriptor::Heap,
    host: &'a crate::descriptor::host::HostHeap,
    heap_key: usize,
    staged_here: bool,
}

/// Whether `built` has any owed entry read by `reads` (assuming `built.found` is empty).
#[inline(always)]
fn built_owes_reads(built: &Built, reads: Reads<'_>) -> bool {
    let hi = built.owing_hi.min(reads.bits.len());
    let mut at = built.owing_lo;
    while at < hi {
        if built.owing[at] & reads.bits[at] != 0 {
            return true;
        }
        at += 1;
    }
    if !reads.picks.is_empty() {
        for &k in reads.picks {
            // If `k` were named in `reads.bits`, the loop above already tested `built.owes(k)`.
            if built.owes(k) {
                return true;
            }
        }
    }
    false
}

/// Returns `true` when `b.bytes` is guaranteed disjoint from every slot-viewed
/// named entry of `tp` (4 bitwise ANDs over slots `0..256`, skipping the
/// `b.bytes` loop completely in `stage_lists`).
#[inline(always)]
fn bytes_disjoint_from_slot_views(
    b: &Built,
    tp: &crate::pipeline::host::TablePlan,
    reads: Reads<'_>,
) -> bool {
    !b.bytes_overflow
        && !tp.slot_and_named_hi
        && reads.picks.is_empty()
        && ((b.bytes_bits[0] & tp.slot_and_named_inline[0])
            | (b.bytes_bits[1] & tp.slot_and_named_inline[1])
            | (b.bytes_bits[2] & tp.slot_and_named_inline[2])
            | (b.bytes_bits[3] & tp.slot_and_named_inline[3]))
            == 0
}

/// A persistent table's copy in a list that goes this many list resets unused is recycled.
const IDLE_RESETS: u8 = 16;

/// Max capacity kept per vector inside a [`Built`] across list resets.
const BUILT_KEEP_BYTES: usize = 64 << 10;
/// Max recycled [`Built`] boxes kept per idle [`State`].
const BUILT_POOL_MOST: usize = 64;

fn reuse_built_vec<T>(v: &mut Vec<T>) {
    if v.capacity().saturating_mul(std::mem::size_of::<T>()) > BUILT_KEEP_BYTES {
        *v = Vec::new();
    } else {
        v.clear();
    }
}

impl Built {
    #[inline(always)]
    fn word_slice(&self) -> &[u32] {
        &self.words[..self.word_len]
    }

    #[inline(always)]
    fn moved_stale(&self, now_moved: [u64; 3]) -> bool {
        let d = self.stage_domains;
        if d == 0 {
            return false;
        }
        ((d & crate::descriptor::stage::DOMAIN_TABLE) != 0 && self.counts.moved[0] != now_moved[0])
            || ((d & crate::descriptor::stage::DOMAIN_PLACED) != 0 && self.counts.moved[1] != now_moved[1])
            || ((d & crate::descriptor::stage::DOMAIN_SHARED_FRAMED) != 0 && self.counts.moved[2] != now_moved[2])
    }

    #[inline(always)]
    fn clear_bytes(&mut self) {
        self.bytes.clear();
        self.bytes_bits = [0; 4];
        self.bytes_overflow = false;
    }

    #[inline(always)]
    fn push_byte_slot(&mut self, slot: TableSlot) {
        self.bytes.push(slot);
        let k = slot as usize;
        if k < 256 {
            self.bytes_bits[k >> 6] |= 1u64 << (k & 63);
        } else {
            self.bytes_overflow = true;
        }
    }

    /// Lazily resets dirty slots in `words`/`at` back to `filled_null`/`0` once
    /// at the start of cold build (replacing eager cleaning in `Built::reuse()`).
    #[inline]
    fn clean_active_slots(&mut self) {
        if self.filled_valid {
            let null = self.filled_null;
            let n = self.words.len().min(self.at.len());
            let dirty = self.dirty_word_len.min(n);
            if dirty > 0 {
                let wl = dirty.max(self.word_len.min(n));
                fill_u32_inline(&mut self.words[..wl], null);
                // SAFETY: `wl <= self.at.len()` and `u16` is valid as all-zero bytes.
                unsafe { zero_u16_inline(self.at.as_mut_ptr(), wl) };
                self.dirty_word_len = 0;
            } else if !self.entries.is_empty() {
                let wl = self.word_len.min(n);
                if wl <= 8 || self.entries.len().saturating_mul(2) >= wl {
                    fill_u32_inline(&mut self.words[..wl], null);
                    // SAFETY: `wl <= self.at.len()` and `u16` is valid as all-zero bytes.
                    unsafe { zero_u16_inline(self.at.as_mut_ptr(), wl) };
                } else {
                    for &e in &self.entries {
                        let k = (e & crate::tablefill::INDEX) as usize;
                        if k < n {
                            self.words[k] = null;
                            self.at[k] = 0;
                        }
                    }
                }
            }
        } else {
            self.dirty_word_len = 0;
        }
    }

    /// Empties the built list and drops oversized per-vector capacities so
    /// idle command lists do not retain megabytes of descriptor-table scratch.
    /// Defers `words`/`at` cleaning via `dirty_word_len` until cold build.
    fn reuse(&mut self) {
        self.dirty_word_len = self.dirty_word_len.max(self.word_len);
        self.made = false;
        self.in_touched = false;
        self.last_used_gen = 0;
        self.prior = false;
        self.layout_hdr = 0;
        self.slot_chunk = 0;
        self.slot_offset = 0;
        self.slot_mask = 0;
        self.ring_quad_abs = 0;
        self.has_list_owned = false;
        self.has_fed_heap_ref = false;
        self.word_len = 0;
        self.stage_domains = 0;
        if self.owed > 0 {
            let hi = self.owing_hi.min(self.owing.len());
            let lo = self.owing_lo.min(hi);
            zero_u64_inline(&mut self.owing[lo..hi]);
        }
        self.owed = 0;
        self.owing_lo = 0;
        self.owing_hi = 0;
        self.lasts_mask = 0;
        reuse_built_vec(&mut self.entries);
        if self.owing.capacity().saturating_mul(std::mem::size_of::<u64>()) > BUILT_KEEP_BYTES {
            self.owing = Vec::new();
        }
        if self.at.capacity().saturating_mul(std::mem::size_of::<u16>()) > BUILT_KEEP_BYTES {
            self.at = Vec::new();
            self.filled_valid = false;
            self.dirty_word_len = 0;
        }
        if self.words.capacity().saturating_mul(std::mem::size_of::<u32>()) > BUILT_KEEP_BYTES {
            self.words = Vec::new();
            self.filled_valid = false;
            self.dirty_word_len = 0;
        }
        reuse_built_vec(&mut self.bytes);
        self.bytes_bits = [0; 4];
        self.bytes_overflow = false;
        reuse_built_vec(&mut self.records);
        reuse_built_vec(&mut self.found);
        reuse_built_vec(&mut self.slot_words);
        self.has_packed_shift = false;
        self.shift_epoch = 0;
    }

    /// Releases only oversized outlier capacities without clearing active
    /// vectors when a warm persistent table entry is kept across a reset.
    fn trim_oversized(&mut self) {
        #[inline]
        fn trim<T>(v: &mut Vec<T>) {
            if v.capacity().saturating_mul(std::mem::size_of::<T>()) > BUILT_KEEP_BYTES {
                *v = Vec::new();
            }
        }
        self.slot_chunk = 0;
        self.slot_mask = 0;
        if self.words.capacity().saturating_mul(std::mem::size_of::<u32>()) > BUILT_KEEP_BYTES {
            self.words = Vec::new();
            self.filled_valid = false;
            self.dirty_word_len = 0;
        }
        if self.at.capacity().saturating_mul(std::mem::size_of::<u16>()) > BUILT_KEEP_BYTES {
            self.at = Vec::new();
            self.filled_valid = false;
            self.dirty_word_len = 0;
        }
        trim(&mut self.entries);
        trim(&mut self.owing);
        if self.bytes.capacity().saturating_mul(std::mem::size_of::<TableSlot>()) > BUILT_KEEP_BYTES {
            self.bytes = Vec::new();
            self.bytes_bits = [0; 4];
            self.bytes_overflow = false;
        }
        trim(&mut self.records);
        trim(&mut self.found);
        trim(&mut self.slot_words);
    }

    fn retained_bytes(&self) -> usize {
        retained_vec_bytes(&self.entries)
            + retained_vec_bytes(&self.owing)
            + retained_vec_bytes(&self.at)
            + retained_vec_bytes(&self.words)
            + retained_vec_bytes(&self.bytes)
            + retained_vec_bytes(&self.records)
            + retained_vec_bytes(&self.found)
            + retained_vec_bytes(&self.slot_words)
    }
}

impl SlotTable {
    #[inline(always)]
    fn sync_gen(&mut self, epoch: u64) {
        if self.state_gen != epoch {
            if self.dirty {
                self.forget();
            }
            self.state_gen = epoch;
        }
    }

    fn forget(&mut self) {
        if self.dirty {
            self.dirty = false;
            self.table = 0;
            self.described = Described::None;
            self.built.reuse();
            let built_bytes = std::mem::size_of::<Built>() + self.built.retained_bytes();
            if self.alt_dirty_mask != 0 {
                let mut alt_bytes = 0usize;
                for (i, alt) in self.alts.iter_mut().enumerate() {
                    if let Some(a) = alt.as_mut() {
                        if (self.alt_dirty_mask & (1u8 << i)) != 0 {
                            a.reuse();
                        }
                        alt_bytes += std::mem::size_of::<Built>() + a.retained_bytes();
                    }
                }
                self.alt_layouts = [0; SLOT_TABLE_ALTS];
                self.alt_dirty_mask = 0;
                self.alt_cursor = 0;
                self.alts_bytes = alt_bytes;
            }
            self.cached_bytes = built_bytes + self.alts_bytes;
        }
    }
}

/// What an entry's word in a list is, for a walk again of the list
/// ([`State::list_entry`]): a staged view's slot or the null slot, found
/// again at every walk; or the list's own, which stands: a single slot
/// with a view of the entry's record made in it, a single slot with the
/// null view made for a view staging refused, the place of a constant
/// view's constants or of a view's bytes ([`bytes_word`]).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
enum Own {
    None = 0,
    View = 1,
    Refused = 2,
    Place = 3,
}

const OWN_SHIFT: u32 = 30;
/// In an entry of [`Built::entries`]: making its memory readable is owed at
/// its next read by a stage ([`Built`]).
const OWED: u32 = 1 << 29;
/// In an entry of [`Built::entries`]: where its [`Lasts`] is (two bits).
const LASTS_SHIFT: u32 = 27;
/// In an entry of [`Built::entries`]: precomputed `carries` predicate for
/// `from_before` carry builds (`Own::None`, or `Own::Place` with `ENTRY_BYTES`
/// or `CONSTANTS_IN_HEAP`), avoiding `built.words[k]` chases on carry hits.
const ENTRY_CARRIABLE: u32 = 1 << 26;
/// In an entry of [`Built::entries`]: slot word names fed-heap bytes by place
/// (replaces `before_bytes` cursor & `built.bytes.contains()` linear scan).
const ENTRY_BYTES: u32 = 1 << 25;
/// In an entry of [`Built::entries`]: slot word was deferred at table-build
/// time because no stage read it (`17-revive` `d64150f` / `port-gellhorn`
/// `0.8.2`, GPL-3.0). Built lazily on first stage read (`LARP_UNBUILT=0` disables).
const UNBUILT: u32 = 1 << 24;
/// In an entry of [`Built::entries`]: slot word carries a packed raw-view shift
/// or `TABLE_STRUCTURE` tag (eliminates the O(N) `has_packed_shift` second scan
/// on every transient table bind!).
const ENTRY_PACKED_SHIFT: u32 = 1 << 23;
/// In an entry of [`Built::entries`]: slot word references a per-list `SINGLES`
/// slot (`self.null_const_slot`) that is carriable within the same `HostList`
/// (`ENTRY_CARRIABLE`) yet MUST NOT be reused across `HostList` resets
/// (`has_list_owned`, `#6436`).
const ENTRY_LIST_DYNAMIC: u32 = 1 << 22;
const LASTS_MASK_COUNTS: u8 = 1 << 0;
const LASTS_MASK_OPENING: u8 = 1 << 1;

#[inline(always)]
fn entry_is_list_owned(entry: u32) -> bool {
    ((entry & (ENTRY_CARRIABLE | UNBUILT)) == 0) || ((entry & ENTRY_LIST_DYNAMIC) != 0)
}

#[inline(always)]
fn unbuilt_on() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        let on = !matches!(
            std::env::var("LARP_UNBUILT").ok().as_deref().map(str::trim),
            Some("0" | "off" | "OFF" | "false" | "FALSE" | "no" | "NO")
        );
        STATE.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    init()
}

#[inline(always)]
fn mark_unbuilt(entry: u32) -> u32 {
    entry
        & !(3 << OWN_SHIFT
            | 3 << LASTS_SHIFT
            | ENTRY_CARRIABLE
            | ENTRY_BYTES
            | ENTRY_PACKED_SHIFT
            | ENTRY_LIST_DYNAMIC)
        | OWED
        | UNBUILT
}

/// How long the work of making an entry's memory readable stands in its
/// list ([`Built`], [`Seen`]): until the list's bits of the view's kind are
/// emptied (a mirrored copy, a texture); until a write
/// lock on a buffer object opens (a buffer object's copy, whose read under
/// an open lock the list must note, `crate::bufobj::opened`); while the
/// list stands (a copy whose card buffer is the layer's, held by the list;
/// a constant view's place; the null slot).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
enum Lasts {
    Counts = 0,
    Opening = 1,
    List = 2,
}

impl Lasts {
    #[inline(always)]
    fn of(entry: u32) -> Lasts {
        match entry >> LASTS_SHIFT & 3 {
            1 => Lasts::Opening,
            2 => Lasts::List,
            _ => Lasts::Counts,
        }
    }

    #[inline(always)]
    fn mask_bit_of(entry: u32) -> u8 {
        // `Counts=0 -> 1`, `Opening=1 -> 2`, `List=2 -> 0` (branchless).
        (1u8 << ((entry >> LASTS_SHIFT) & 3)) & 3
    }

    #[inline(always)]
    fn mask_bit(self) -> u8 {
        (1u8 << (self as u32)) & 3
    }
}

#[inline(always)]
fn record_eq_32(a: &[u64; 4], b: &[u64; 4]) -> bool {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        use std::arch::x86_64::*;
        // SAFETY: `[u64; 4]` is 32 contiguous readable bytes.
        unsafe {
            let va = _mm256_loadu_si256(a.as_ptr().cast());
            let vb = _mm256_loadu_si256(b.as_ptr().cast());
            let x = _mm256_xor_si256(va, vb);
            _mm256_testz_si256(x, x) != 0
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        ((a[0] ^ b[0]) | (a[1] ^ b[1]) | (a[2] ^ b[2]) | (a[3] ^ b[3])) == 0
    }
}

/// Direct pointer-to-pointer 32-byte record equality without copying `b` to the stack
/// (hot carry path in `State::stand`).
/// # Safety
/// Both `a` and `b` must point to 32 readable bytes.
#[inline(always)]
unsafe fn record_eq_32_ptr(a: *const [u64; 4], b: *const [u64; 4]) -> bool {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        use std::arch::x86_64::*;
        unsafe {
            let va = _mm256_loadu_si256(a.cast());
            let vb = _mm256_loadu_si256(b.cast());
            let x = _mm256_xor_si256(va, vb);
            _mm256_testz_si256(x, x) != 0
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        unsafe { record_eq_32(&*a, &b.read_unaligned()) }
    }
}

impl Own {
    fn of(entry: u32) -> Own {
        match entry >> OWN_SHIFT {
            1 => Own::View,
            2 => Own::Refused,
            3 => Own::Place,
            _ => Own::None,
        }
    }
}

/// An entry of a list ([`State::list_entry`]): its word, whether its
/// memory's work is owed again at its next use, how long the work done
/// stands, what the word is, and its staging invalidation domain (`0` if not
/// staged).
struct Entry {
    word: u32,
    owed: bool,
    lasts: Lasts,
    own: Own,
    domain: u8,
    /// True for per-list `SINGLES` slots that stay `Own::None` for intra-list
    /// `from_before` carry (`self.null_const_slot`) yet are retired at `HostList`
    /// reset and therefore forbid cross-list `reused_persistent`.
    list_dynamic: bool,
}

/// Where a table's list is, for [`State::built_mut`]: in the root slot,
/// or the state's for a persistent table.
#[derive(Clone, Copy)]
enum At {
    Slot(u8),
    Persistent(u32),
}

/// Where a stage's bind reads a table's list ([`State::table_lists`]): the
/// root parameter, the list's words (the table's, or the stage's own: the
/// table's with unsigned twins in place, or longer than the table), and
/// where they lie.
struct Placed {
    slot: u8,
    source: Source,
    len: usize,
    chunk: usize,
    offset: u64,
}

#[derive(Clone, Copy)]
enum Source {
    Table(At),
    /// Materialized `slot_words` copy of a table's list (`Built::slot_chunk`).
    SlotTable(At),
    /// From this word of `Scratch::words` on.
    Own(usize),
}

/// The staged slots (`crate::descriptor::stage::numbered`) a draw state's
/// tables named in its host list, a bit each: named (the state's lists
/// named the slot since it was made live, [`State::live`]), and made
/// readable with nothing left to do at a later use in the list
/// ([`Steady`]). A slot named is the same view, of the same copy, while the
/// state stays live, so the bits are emptied when it is made live again (a
/// new serial); the made-readable bits also at another host list (a
/// reset, a cut). Within the list: the bits of a copy whose card buffer is
/// the layer's (`owned_read`, `owned_write`) stand, as the list holds the
/// copy; those of a buffer object's copy (`object_read`) are emptied when
/// a write lock on an object has opened since (`crate::bufobj::opened`,
/// looked at before a bind's first entry); those of the other buffer
/// views when the list's refreshes are emptied (a title copy,
/// `HostList::refresh_key`); the textures' when a texture of the list goes
/// from another use to one that writes it (`HostList::texture_writes`).
/// Unified 8-byte per-staged-slot generation entry replacing 9 separate `Bits`
/// bitmaps: one 64-bit load answers `named`, `is_texture`, and all readiness
/// states, while all clear/refresh/texture/object invalidations are O(1) epoch
/// bumps with zero bitmap clearing loops.
const SEEN_PAGE_SHIFT: usize = 9;
const SEEN_PAGE_LEN: usize = 1 << SEEN_PAGE_SHIFT; // 512 slots = 4 KiB/page
const SEEN_PAGE_MASK: usize = SEEN_PAGE_LEN - 1;
/// Retain up to 512 pages (2 MiB = 262,144 slots) per idle `State` so sparse
/// steady-state descriptor slot pages stay permanently warm across list resets
/// instead of thrashing `ensure_page_cold` on every reset.
const SEEN_KEEP_PAGES: usize = 512;

const LIVE_EPOCH_MASK: u16 = 0x7FFF;
const LIVE_TEX_BIT: u16 = 0x8000;

const LIST_EPOCH_MASK: u16 = 0x1FFF;
const LIST_OWNED_READ: u16 = 1 << 13;
const LIST_OWNED_WRITE: u16 = 1 << 14;
const LIST_TEX_PERM: u16 = 1 << 15;

const BUF_EPOCH_MASK: u16 = 0x3FFF;
const BUF_READ: u16 = 1 << 14;
const BUF_WRITE: u16 = 1 << 15;

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct SeenSlot {
    /// Low 15 bits: `live_epoch` (`1..=0x7FFF`); bit 15: `is_texture`.
    live_gen: u16,
    /// Low 13 bits: `list_epoch` (`1..=0x1FFF`); bits 13..=15: `OWNED_READ | OWNED_WRITE | TEX_PERM`.
    list_gen: u16,
    /// Low 14 bits: `buf_epoch` (`1..=0x3FFF`); bits 14..=15: `READ | WRITE`.
    buf_gen: u16,
    /// Mutually exclusive per-`live` epoch: `tex_epoch` when `is_texture`, `obj_epoch` otherwise.
    aux_gen: u16,
}

impl SeenSlot {
    const ZERO: Self = Self {
        live_gen: 0,
        list_gen: 0,
        buf_gen: 0,
        aux_gen: 0,
    };
}

struct Seen {
    /// The state's serial in the order of lists the epochs stand under.
    live: u64,
    list: u64,
    refresh: u64,
    textures: u64,
    /// `crate::bufobj::opened` as last looked at.
    opened: u64,
    /// Generation epochs (`>= 1` always; `0` means unset).
    live_epoch: u16,
    list_epoch: u16,
    buf_epoch: u16,
    tex_epoch: u16,
    obj_epoch: u16,
    /// 2-level 4 KiB paged slot table (`n >> 9`, `n & 511`) so sparse high slot
    /// indices never allocate megabytes of empty holes.
    pages: Vec<Option<Box<[SeenSlot; SEEN_PAGE_LEN]>>>,
    alloc_pages: usize,
    /// How often the buffer views' bits (`read`, `write`), the texture
    /// views' (`texture`) and the buffer objects' (`object_read`) were
    /// emptied, each with `named` too: while one stands, every bit of its
    /// kind set since stays set ([`Counts`]).
    buffers_emptied: u64,
    textures_emptied: u64,
    objects_emptied: u64,
}

impl Default for Seen {
    fn default() -> Self {
        Self {
            live: 0,
            list: 0,
            refresh: 0,
            textures: 0,
            opened: 0,
            live_epoch: 1,
            list_epoch: 1,
            buf_epoch: 1,
            tex_epoch: 1,
            obj_epoch: 1,
            pages: Vec::new(),
            alloc_pages: 0,
            buffers_emptied: 0,
            textures_emptied: 0,
            objects_emptied: 0,
        }
    }
}

/// What a later use of a view made readable needs in the same list
/// (`readable`'s answer): nothing until the list's refreshes are emptied, for
/// a read ([`Steady::Read`]) or any use ([`Steady::Any`]: a view of
/// nothing); nothing while the
/// list stands, for a read or (`writes`: the fed heap's) any use
/// ([`Steady::Held`]: a copy whose card buffer is the layer's, which the
/// list holds); nothing until a write lock on a buffer object opens, for a
/// read ([`Steady::Object`]); nothing until a texture of the list is
/// written, for a read ([`Steady::Texture`]).
#[derive(Clone, Copy)]
enum Steady {
    Read,
    Any,
    Held { writes: bool },
    Object,
    Texture,
    /// Staged texture/TLAS view that requires zero per-draw list work for the
    /// lifetime of the list (e.g., streamed mip/registry textures whose
    /// `TextureUse` is immutable while staged).
    ListTexture,
}

impl Steady {
    fn lasts(self) -> Lasts {
        match self {
            Steady::Read | Steady::Any | Steady::Texture => Lasts::Counts,
            Steady::Held { .. } | Steady::ListTexture => Lasts::List,
            Steady::Object => Lasts::Opening,
        }
    }
}

impl Seen {
    #[inline(always)]
    fn slot(&self, n: usize) -> SeenSlot {
        let p = n >> SEEN_PAGE_SHIFT;
        if let Some(Some(page)) = self.pages.get(p) {
            page[n & SEEN_PAGE_MASK]
        } else {
            SeenSlot::ZERO
        }
    }

    #[inline(always)]
    fn slot_mut(&mut self, n: usize) -> &mut SeenSlot {
        let p = n >> SEEN_PAGE_SHIFT;
        if p >= self.pages.len() || self.pages[p].is_none() {
            self.ensure_page_cold(p);
        }
        // SAFETY: `ensure_page_cold(p)` guarantees `p < self.pages.len()` and `self.pages[p]` is `Some`.
        unsafe { &mut self.pages.get_unchecked_mut(p).as_deref_mut().unwrap_unchecked()[n & SEEN_PAGE_MASK] }
    }

    #[cold]
    #[inline(never)]
    fn ensure_page_cold(&mut self, p: usize) {
        if p >= self.pages.len() {
            self.pages.resize_with(p + 1, || None);
        }
        if self.pages[p].is_none() {
            self.alloc_pages += 1;
            // SAFETY: `[SeenSlot; SEEN_PAGE_LEN]` is `#[repr(C)]` of `u16`s, valid as all-zero bytes.
            let layout = std::alloc::Layout::new::<[SeenSlot; SEEN_PAGE_LEN]>();
            let ptr = unsafe { std::alloc::alloc_zeroed(layout) as *mut [SeenSlot; SEEN_PAGE_LEN] };
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            self.pages[p] = Some(unsafe { Box::from_raw(ptr) });
        }
    }

    #[cold]
    #[inline(never)]
    fn zero_all_pages(&mut self) {
        for page in self.pages.iter_mut().flatten() {
            page.fill(SeenSlot::ZERO);
        }
    }

    #[cold]
    #[inline(never)]
    fn zero_list_fields(&mut self) {
        for page in self.pages.iter_mut().flatten() {
            for s in page.iter_mut() {
                s.list_gen = 0;
                s.buf_gen = 0;
                s.aux_gen = 0;
            }
        }
    }

    #[inline]
    fn bump_live_epoch(&mut self) {
        let next = self.live_epoch + 1;
        if next > LIVE_EPOCH_MASK {
            self.zero_all_pages();
            self.live_epoch = 1;
            self.list_epoch = 1;
            self.buf_epoch = 1;
            self.tex_epoch = 1;
            self.obj_epoch = 1;
        } else {
            self.live_epoch = next;
        }
    }

    #[inline]
    fn bump_list_epochs(&mut self) {
        let nl = self.list_epoch + 1;
        let nb = self.buf_epoch + 1;
        let nt = self.tex_epoch.wrapping_add(1);
        let no = self.obj_epoch.wrapping_add(1);
        if nl > LIST_EPOCH_MASK || nb > BUF_EPOCH_MASK || nt == 0 || no == 0 {
            self.zero_list_fields();
            self.list_epoch = 1;
            self.buf_epoch = 1;
            self.tex_epoch = 1;
            self.obj_epoch = 1;
        } else {
            self.list_epoch = nl;
            self.buf_epoch = nb;
            self.tex_epoch = nt;
            self.obj_epoch = no;
        }
    }

    #[cfg(feature = "diagnostics")]
    #[inline(always)]
    fn is_named(&self, n: usize) -> bool {
        (self.slot(n).live_gen & LIVE_EPOCH_MASK) == self.live_epoch
    }

    /// Single-load combined check of `named`, `is_texture`, and `ready_fast`.
    #[inline(always)]
    fn named_and_ready(&self, n: usize, kind: ResourceType) -> (bool, Option<Lasts>) {
        let s = self.slot(n);
        if (s.live_gen & LIVE_EPOCH_MASK) != self.live_epoch {
            return (false, None);
        }
        let texture = (s.live_gen & LIVE_TEX_BIT) != 0;
        (true, self.ready_of_slot(s, kind, texture))
    }

    #[inline(always)]
    fn ready_of_slot(&self, s: SeenSlot, kind: ResourceType, texture: bool) -> Option<Lasts> {
        if texture {
            if kind != ResourceType::Srv {
                return None;
            }
            if (s.list_gen & LIST_EPOCH_MASK) == self.list_epoch && (s.list_gen & LIST_TEX_PERM) != 0 {
                return Some(Lasts::List);
            }
            (s.aux_gen == self.tex_epoch).then_some(Lasts::Counts)
        } else if kind == ResourceType::Uav {
            if (s.list_gen & LIST_EPOCH_MASK) == self.list_epoch && (s.list_gen & LIST_OWNED_WRITE) != 0 {
                return Some(Lasts::List);
            }
            ((s.buf_gen & BUF_EPOCH_MASK) == self.buf_epoch && (s.buf_gen & BUF_WRITE) != 0)
                .then_some(Lasts::Counts)
        } else {
            if (s.list_gen & LIST_EPOCH_MASK) == self.list_epoch && (s.list_gen & LIST_OWNED_READ) != 0 {
                return Some(Lasts::List);
            }
            if s.aux_gen == self.obj_epoch {
                return Some(Lasts::Opening);
            }
            ((s.buf_gen & BUF_EPOCH_MASK) == self.buf_epoch && (s.buf_gen & BUF_READ) != 0)
                .then_some(Lasts::Counts)
        }
    }

    #[inline(always)]
    fn mark_named(&mut self, n: usize, texture: bool) {
        let live_gen = self.live_epoch | if texture { LIVE_TEX_BIT } else { 0 };
        let slot = self.slot_mut(n);
        // Zero all readiness epochs whenever `n` is named in a fresh `live` serial
        // so stale `aux_gen`/`list_gen`/`buf_gen` values from a prior `live` can never alias.
        *slot = SeenSlot {
            live_gen,
            list_gen: 0,
            buf_gen: 0,
            aux_gen: 0,
        };
    }

    fn clear(&mut self) {
        if self.live == 0 {
            return;
        }
        (self.live, self.list, self.refresh, self.textures) = (0, 0, 0, 0);
        if self.alloc_pages > SEEN_KEEP_PAGES {
            self.pages = Vec::new();
            self.alloc_pages = 0;
            self.live_epoch = 1;
            self.list_epoch = 1;
            self.buf_epoch = 1;
            self.tex_epoch = 1;
            self.obj_epoch = 1;
            self.buffers_emptied += 1;
            self.textures_emptied += 1;
            self.objects_emptied += 1;
            return;
        }
        self.bump_live_epoch();
        self.empty_list_bits();
    }

    /// Every made-readable bit, at another host list or serial.
    #[inline]
    fn empty_list_bits(&mut self) {
        self.bump_list_epochs();
        self.buffers_emptied += 1;
        self.textures_emptied += 1;
        self.objects_emptied += 1;
    }

    /// Before a bind of `list`'s tables, the state live with serial `live`.
    #[inline]
    fn begin(&mut self, list: &HostList, live: u64) {
        let id = list.id();
        if self.live != live {
            if self.live != 0 {
                self.clear();
            }
            self.live = live;
            self.list = id;
            self.refresh = list.refresh_epoch();
            self.textures = list.texture_writes();
            return;
        }
        if self.list != id {
            self.list = id;
            self.empty_list_bits();
            self.refresh = list.refresh_epoch();
            self.textures = list.texture_writes();
        }
    }

    #[cfg(feature = "diagnostics")]
    #[inline(always)]
    fn ready_fast(&self, n: usize, kind: ResourceType, texture: bool) -> Option<Lasts> {
        let s = self.slot(n);
        if (s.live_gen & LIVE_EPOCH_MASK) != self.live_epoch {
            return None;
        }
        self.ready_of_slot(s, kind, texture)
    }

    /// Slot `n`'s view was made readable in `list`, `steady` so, assuming
    /// `refreshes_now` and `textures_now` are already synced.
    #[inline(always)]
    fn made_ready_fast(&mut self, n: usize, steady: Steady) {
        let list_epoch = self.list_epoch;
        let buf_epoch = self.buf_epoch;
        let tex_epoch = self.tex_epoch;
        let obj_epoch = self.obj_epoch;
        let s = self.slot_mut(n);
        match steady {
            Steady::Held { writes } => {
                let flags = LIST_OWNED_READ | if writes { LIST_OWNED_WRITE } else { 0 };
                let prev = if (s.list_gen & LIST_EPOCH_MASK) == list_epoch { s.list_gen } else { list_epoch };
                s.list_gen = prev | flags;
            }
            Steady::Object => {
                s.aux_gen = obj_epoch;
            }
            Steady::Read => {
                let prev = if (s.buf_gen & BUF_EPOCH_MASK) == buf_epoch { s.buf_gen } else { buf_epoch };
                s.buf_gen = prev | BUF_READ;
            }
            Steady::Any => {
                // (A view of nothing is a texture view to `quick` too.)
                s.buf_gen = buf_epoch | BUF_READ | BUF_WRITE;
                if (s.live_gen & LIVE_TEX_BIT) != 0 {
                    s.aux_gen = tex_epoch;
                }
            }
            Steady::Texture => {
                s.aux_gen = tex_epoch;
            }
            Steady::ListTexture => {
                let prev = if (s.list_gen & LIST_EPOCH_MASK) == list_epoch { s.list_gen } else { list_epoch };
                s.list_gen = prev | LIST_TEX_PERM;
            }
        }
    }

    #[inline(always)]
    fn refreshes_now(&mut self, list: &HostList) {
        let epoch = list.refresh_epoch();
        if epoch != self.refresh {
            self.refreshes_clear_cold(epoch);
        }
    }

    #[cold]
    #[inline(never)]
    fn refreshes_clear_cold(&mut self, epoch: u64) {
        self.refresh = epoch;
        let next = self.buf_epoch + 1;
        if next > BUF_EPOCH_MASK {
            for page in self.pages.iter_mut().flatten() {
                for s in page.iter_mut() {
                    s.buf_gen = 0;
                }
            }
            self.buf_epoch = 1;
        } else {
            self.buf_epoch = next;
        }
        self.buffers_emptied += 1;
    }

    #[inline(always)]
    fn textures_now(&mut self, list: &HostList) {
        let writes = list.texture_writes();
        if writes != self.textures {
            self.textures_clear_cold(writes);
        }
    }

    #[cold]
    #[inline(never)]
    fn textures_clear_cold(&mut self, writes: u64) {
        self.textures = writes;
        let next = self.tex_epoch.wrapping_add(1);
        if next == 0 {
            for page in self.pages.iter_mut().flatten() {
                for s in page.iter_mut() {
                    if (s.live_gen & LIVE_TEX_BIT) != 0 {
                        s.aux_gen = 0;
                    }
                }
            }
            self.tex_epoch = 1;
        } else {
            self.tex_epoch = next;
        }
        self.textures_emptied += 1;
    }

    /// Before a bind's first entry (and only then: an ask of a buffer
    /// object's copy at that bind saw every lock this count includes).
    #[inline(always)]
    fn objects_now(&mut self) {
        let opened = crate::bufobj::opened();
        if opened != self.opened {
            self.objects_clear_cold(opened);
        }
    }

    #[cold]
    #[inline(never)]
    fn objects_clear_cold(&mut self, opened: u64) {
        self.opened = opened;
        let next = self.obj_epoch.wrapping_add(1);
        if next == 0 {
            for page in self.pages.iter_mut().flatten() {
                for s in page.iter_mut() {
                    if (s.live_gen & LIVE_TEX_BIT) == 0 {
                        s.aux_gen = 0;
                    }
                }
            }
            self.obj_epoch = 1;
        } else {
            self.obj_epoch = next;
        }
        self.objects_emptied += 1;
    }

    fn retained_bytes(&self) -> usize {
        retained_vec_bytes(&self.pages)
            + self.alloc_pages * (SEEN_PAGE_LEN * std::mem::size_of::<SeenSlot>())
    }
}

/// A staged entry of a list, for the report's counts (diagnostics builds):
/// its slot answered by the kept views' table, by the slot its record
/// carried, by the fallback (the binding thread's views of per-frame
/// memory, the views of placed memory kept by address), made now; the
/// list's first sight of the slot, a later one.
#[derive(Clone, Copy)]
enum Sight {
    Table,
    Carried,
    Fallback,
    Made,
    First,
    Repeat,
}

#[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
fn count_view(sight: Sight) {
    #[cfg(feature = "diagnostics")]
    crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::SIGHTS + sight as usize, 1);
}

/// Bits by number, grown as set; emptied by the words set since.
#[cfg(test)]
#[derive(Default)]
struct Bits {
    words: Vec<u64>,
    set: Vec<u32>,
}

#[cfg(test)]
#[allow(dead_code)]
impl Bits {
    #[inline]
    fn test(&self, n: usize) -> bool {
        self.words.get(n / 64).is_some_and(|w| w & 1 << (n % 64) != 0)
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self, at: usize) {
        self.words.resize(at + 1, 0);
    }

    #[inline]
    fn set(&mut self, n: usize) {
        let at = n >> 6;
        if at >= self.words.len() {
            self.grow(at);
        }
        let word = &mut self.words[at];
        let prev = *word;
        if prev == 0 {
            self.set.push(at as u32);
        }
        *word = prev | (1u64 << (n & 63));
    }

    #[inline]
    fn clear(&mut self) {
        const KEEP_WORDS: usize = crate::host::KEEP_BYTES / std::mem::size_of::<u64>();
        const KEEP_SET: usize = crate::host::KEEP_BYTES / std::mem::size_of::<u32>();
        if self.set.is_empty() {
            if self.words.capacity() > KEEP_WORDS {
                self.words = Vec::new();
                self.set = Vec::new();
            } else if self.set.capacity() > KEEP_SET {
                self.set = Vec::new();
            }
            return;
        }
        // Release oversized outlier bitmaps; otherwise zero only the dirty words
        // (or SIMD `fill(0)` when dense) and preserve `words.len()` so the next
        // list avoids `resize(..., 0)` memsets.
        if self.words.capacity() > KEEP_WORDS {
            self.words = Vec::new();
            self.set = Vec::new();
        } else {
            if self.set.len().saturating_mul(4) >= self.words.len() {
                self.words.fill(0);
            } else {
                for &at in &self.set {
                    if let Some(w) = self.words.get_mut(at as usize) {
                        *w = 0;
                    }
                }
            }
            if self.set.capacity() > KEEP_SET {
                self.set = Vec::new();
            } else {
                self.set.clear();
            }
        }
    }
}

#[cfg(test)]
mod bits_tests {
    use super::Bits;
    use crate::host::KEEP_BYTES;

    #[test]
    fn clear_releases_oversized_bitmap_storage() {
        let mut bits = Bits::default();
        bits.words = Vec::with_capacity(KEEP_BYTES / std::mem::size_of::<u64>() + 1);
        bits.set = Vec::with_capacity(KEEP_BYTES / std::mem::size_of::<u32>() + 1);
        bits.words.push(1);
        bits.set.push(0);

        assert!(bits.words.capacity() * std::mem::size_of::<u64>() > KEEP_BYTES);
        assert!(bits.set.capacity() * std::mem::size_of::<u32>() > KEEP_BYTES);

        bits.clear();

        assert_eq!(bits.words.capacity(), 0);
        assert_eq!(bits.set.capacity(), 0);
        assert!(bits.words.is_empty());
        assert!(bits.set.is_empty());
    }

    #[test]
    fn clear_keeps_reasonable_bitmap_capacity_and_zeroes_words() {
        let mut bits = Bits::default();
        bits.words = Vec::with_capacity(8);
        bits.set = Vec::with_capacity(8);
        bits.words.push(0b101);
        bits.set.push(0);
        let words_capacity = bits.words.capacity();
        let set_capacity = bits.set.capacity();

        bits.clear();

        assert!(bits.words.iter().all(|&w| w == 0));
        assert!(bits.set.is_empty());
        assert_eq!(bits.words.capacity(), words_capacity);
        assert_eq!(bits.set.capacity(), set_capacity);
    }
}
/// Single dynamic slots a list takes at a time (`State::single`).
const SINGLES_AT_ONCE: u32 = 16;

/// The most entries a table's list has: a selected entry past it (an index
/// from a root constant) is not written.
const LIST_MOST: u32 = 1 << 14;

/// How many of the entries of `table`, a handle that lies in `heap`
/// ([`crate::descriptor::Heap::index`]), lie in the heap: the first so
/// many. Entry k, at `table` + 32·k, is at or past the heap's start as
/// `table` is, so it lies in the heap exactly when it is below the heap's
/// end ([`crate::descriptor::Heap::end`]): when k < ceil((end − table) / 32).
/// Found once for a table, so that no entry's test divides; past these, an
/// entry has no record (`State::list_entry` names the null slot).
fn entries_in(heap: &crate::descriptor::Heap, table: u64) -> u32 {
    u32::try_from(heap.end().saturating_sub(table).div_ceil(32)).unwrap_or(u32::MAX)
}

/// A table's constant view of `size` bytes at `address` inside a piece
/// (`crate::pieces`), not on 256 bytes of its buffer: where no program was
/// declared to write the piece, its bytes are its system copy's, read into
/// the list's scratch memory now, and the view reads them there. A piece's
/// system copy is final while the piece lives (a placed buffer's from its
/// place to its release; a vertex copy is not filled again after a bind).
/// None where a program was declared to write it (the card's bytes are not
/// the system copy's) or with no scratch memory: the copy on the card is
/// kept.
fn piece_constants(list: &HostList, address: u64, size: u32) -> Option<Constants> {
    let (buffer_raw, offset, gpu_base, width) = copy_piece_constants(address, size, || {
        let (buffer, offset, gpu_base, width, to) = list.scratch_view_meta(u64::from(size))?;
        // SAFETY: the list owns these fresh scratch bytes until reset.
        let into = unsafe { std::slice::from_raw_parts_mut(to, size as usize) };
        Some(((buffer.as_raw(), offset, gpu_base, width), into))
    })?;
    Some(Constants::Scratch(buffer_raw, offset, gpu_base, width))
}

/// Copies `size` bytes of an unwritten piece at `address` into scratch memory
/// while keeping the owner tied across scratch allocation (`W9A-6` / `02-larpcity #101`).
/// Rejects pieces released, reissued, soft-decommitted, GPU-written, or ending
/// in alignment padding after `scratch()` returns.
fn copy_piece_constants<'a, T>(
    address: u64,
    size: u32,
    scratch: impl FnOnce() -> Option<(T, &'a mut [u8])>,
) -> Option<T> {
    if crate::pieces::readable_unwritten(address, u64::from(size), crate::pieces::Reader::Constants).is_none() {
        crate::host::CARD_CONSTANTS[10].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let (from, piece) = crate::pieces::readable_piece(address, u64::from(size), crate::pieces::Reader::Constants);
    let Some(piece) = piece else {
        crate::host::CARD_CONSTANTS[10].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    // Scratch allocation can call D3D12. Recheck owner, bounds, and GPU writes after it returns.
    let Some((view, into)) = scratch() else {
        crate::host::CARD_CONSTANTS[11].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    let from = usize::try_from(from).ok()?;
    let len = size as usize;
    let into = into.get_mut(..len)?;
    let mapped = crate::watch::title_memory_reading_now(from, len)?;
    piece.with_source(from, len, || {
        if crate::pieces::check_unwritten_range(address, u64::from(size)) != crate::pieces::UnwrittenRead::Ok {
            return None;
        }
        crate::safecopy::copy_known(from as *const u8, into.as_mut_ptr(), len).then_some(())
    })?;
    drop(mapped);
    #[cfg(feature = "diagnostics")]
    crate::regions::read_any(from, len);
    Some(view)
}

/// A deferred fill remembers only the system pointer. Never queue one for a
/// piece address, even if the owned shadow or card copy was unavailable (`#101`).
fn constants_or_fill<T>(
    list: &HostList,
    address: u64,
    len: u64,
    from: crate::host::StepFrom,
    card: Option<T>,
    is_piece: Option<bool>,
    scratch: impl FnOnce() -> Option<(T, *mut u8)>,
) -> Option<T> {
    if card.is_some() || is_piece.unwrap_or_else(|| crate::pieces::holds(address, len)) {
        return card;
    }
    let (view, to) = scratch()?;
    list.defer_fill(to, address as *const u8, len as usize, from);
    Some(view)
}

/// Where a draw reads the constants of a table's constant view
/// ([`table_constants`]).
/// `LARP_DIRECT_BUFFERS_HOST` (default ON whenever `LARP_DIRECT_BUFFERS` is active;
/// `0`/`off`/`false` disables): binds live GPU host copies instead of stale CPU title
/// memory for promoted buffer views (`Mangrove` `ROOT-VIEWS-FIX-1`).
fn direct_buffers_host() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_DIRECT_BUFFERS_HOST").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        })
    })
}

/// `LARP_DIRECT_SRV_ALIGN`: `4` relaxes direct root-SRV alignment to 4 bytes; default `16`.
fn direct_srv_align() -> u64 {
    static ALIGN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *ALIGN.get_or_init(|| {
        if std::env::var("LARP_DIRECT_SRV_ALIGN").is_ok_and(|v| v.trim() == "4") {
            4
        } else {
            16
        }
    })
}

const DIRECT_CBV_KEY: u32 = 1 << 30;
const DIRECT_BUFFER_KEY: u32 = 1 << 31;

fn aligned_direct_plan(
    plan: larp_shader::emit::DirectPlan,
    source: larp_shader::emit::DirectSource,
    gpu: u64,
    end: u32,
    cbv: bool,
    heap_cpu: bool,
) -> larp_shader::emit::DirectPlan {
    // Non-`cards_own` `DirectSource::Heap` (`heapfeed`) is strictly CPU-fed before
    // list close (never GPU-written), just like `DirectSource::Cpu` (see
    // `table_constants`). Staging off-256-byte `Heap` CBVs on 256B-aligned CPU
    // scratch avoids mid-pass `card_constants_padded` `CopyBufferRegion` + Enhanced
    // Barrier `go_idle` stalls (`6,702 -> 547`, `WFI 70.03% -> 41.41%`).
    let on_card = match source {
        larp_shader::emit::DirectSource::Cpu => false,
        larp_shader::emit::DirectSource::Heap => !heap_cpu,
        larp_shader::emit::DirectSource::Card | larp_shader::emit::DirectSource::Copied => true,
    };
    if cbv && gpu % 256 != 0 && plan == larp_shader::emit::DirectPlan::InPlace {
        larp_shader::emit::DirectPlan::Padded {
            copy: u64::from(end),
            on_card,
        }
    } else if !on_card && let larp_shader::emit::DirectPlan::Padded { copy, .. } = plan {
        larp_shader::emit::DirectPlan::Padded { copy, on_card: false }
    } else {
        plan
    }
}

fn direct_bytes(view: &View, end: u32) -> Option<(u64, u32)> {
    match *view {
        View::Constant(address, size) => Some((address, size)),
        _ => crate::descriptor::host::buffer_range(view)
            .map(|(address, len)| (address, len.min(u64::from(end)) as u32)),
    }
}

fn direct_buffer_plan(
    left: u64,
    len: u64,
    end: u32,
    gpu: u64,
    cbv: bool,
    srv_align: u64,
) -> Option<larp_shader::emit::DirectPlan> {
    let end = u64::from(end);
    let copy = len.min(end);
    if copy == 0 || left < copy {
        return None;
    }
    let aligned = gpu.is_multiple_of(if cbv { 256 } else { srv_align });
    Some(if len >= end && left >= end && aligned {
        larp_shader::emit::DirectPlan::InPlace
    } else {
        larp_shader::emit::DirectPlan::Padded { copy, on_card: true }
    })
}

#[derive(Default)]
struct DirectMemo {
    list: (u64, u64),
    generation: u64,
    slots: Vec<DirectSlot>,
}

#[derive(Clone, Copy, Default)]
struct DirectSlot {
    tag: u64,
    key: (u64, u32, u32),
    answer: u64,
}

impl DirectSlot {
    const NONE: u64 = u64::MAX;
}

const DIRECT_SLOTS: usize = 1024;

impl DirectMemo {
    fn get(&mut self, list: (u64, u64), key: (u64, u32, u32)) -> Option<Option<u64>> {
        if self.list != list || self.generation == 0 {
            self.list = list;
            self.forget();
        }
        let set = Self::set(key);
        let want = self.generation << 1;
        let ways = self.slots.get_mut(set..set + 2)?;
        let s = ways.iter_mut().find(|s| s.tag & !1 == want && s.key == key)?;
        s.tag |= 1;
        Some((s.answer != DirectSlot::NONE).then_some(s.answer))
    }

    fn put(&mut self, key: (u64, u32, u32), gpu: Option<u64>) {
        if self.slots.is_empty() {
            self.slots.resize(DIRECT_SLOTS, DirectSlot::default());
        }
        if self.generation == 0 {
            self.forget();
        }
        let set = Self::set(key);
        let generation = self.generation;
        let ways = &mut self.slots[set..set + 2];
        let cold = |s: &DirectSlot| (s.tag >> 1) != generation || s.tag & 1 == 0;
        if cold(&ways[1]) {
            ways[1] = ways[0];
        } else if !cold(&ways[0]) {
            ways.iter_mut().for_each(|s| s.tag &= !1);
            return;
        }
        ways[0] = DirectSlot {
            tag: generation << 1,
            key,
            answer: gpu.unwrap_or(DirectSlot::NONE),
        };
    }

    fn forget(&mut self) {
        if !self.slots.is_empty() {
            self.generation += 1;
        }
    }

    fn set((address, size, end): (u64, u32, u32)) -> usize {
        let mut h = address.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (u64::from(size) << 32 | u64::from(end)).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 31;
        ((h >> (64 - (DIRECT_SLOTS / 2).trailing_zeros())) as usize) * 2
    }
}

/// The root views the host list has in place under its root signatures.
enum Constants {
    /// In the heap view (`HostHeap::heap_view`), at this offset in units of
    /// 16 bytes: the card reads the fed heap's bytes where they are.
    InHeap(u32),
    /// In an existing host card buffer held by `list` (`(raw, offset, gpu_base, width)`),
    /// on 256 bytes with room for the view: cached per list in `State::const_views`.
    Card(*mut std::ffi::c_void, u64, u64, u64),
    /// In one-shot scratch upload memory held by `list` (`(raw, offset, gpu_base, width)`),
    /// on 256 bytes: unique per draw, zero `ID3D12Resource` COM refcount churn.
    Scratch(*mut std::ffi::c_void, u64, u64, u64),
    /// Owned resource returned by `list.card_constants_at` (`(buf, offset, gpu_base, width)`).
    Owned(ID3D12Resource, u64, u64, u64),
}

/// Where a table's constant view of `size` bytes at `address` reads its
/// constants for a draw of `list`: in the heap view of `host`, the title's
/// graphics heap fed in the card's memory; the copy on the card where
/// flights write them; the host copy of memory the GPU owns (inside a
/// piece, off 256 bytes: the list's scratch memory, filled now from the
/// piece's system copy); else the list's scratch memory, filled
/// when it is submitted (none without scratch memory).
fn table_constants(
    list: &HostList,
    host: &crate::descriptor::host::HostHeap,
    memo: &mut Memo,
    fed_held_list: &mut u64,
    address: u64,
    size: u32,
) -> Option<Constants> {
    #[cfg(feature = "diagnostics")]
    use crate::descriptor::host::drawstat;
    // Fed in the card's memory (`crate::heapfeed`): read where it is, at its
    // offset in the heap view. Its bytes are complete before the list is
    // closed (announced before, and the list's submission goes behind their
    // copies). The ask for its refresh moves no bytes: the submission reads
    // it as the list's read of that memory.
    #[cfg(not(feature = "diagnostics"))]
    if let Some(shadow) = crate::heapfeed::copy_holding(address, u64::from(size)) {
        if let Some(units) = host.heap_view(address, size) {
            hold_fed_list(list, fed_held_list, shadow, address, u64::from(size), Who::TableCbv);
            return Some(Constants::InHeap(units));
        }
        if shadow.room(address) >= u64::from(size).next_multiple_of(256)
            && let Some(offset) = shadow.offset_in(address).filter(|at| at.is_multiple_of(256))
        {
            hold_fed_list(list, fed_held_list, shadow, address, u64::from(size), Who::TableCbv);
            return Some(Constants::Card(shadow.buffer.as_raw(), offset, shadow.buffer_gpu(), shadow.host_shape().0));
        }
    }
    #[cfg(feature = "diagnostics")]
    if crate::heapfeed::holds(address, u64::from(size))
        && let Some(shadow) = memo.find_ref(address, u64::from(size), Asker::Constants)
        && shadow.fed()
    {
        let _ = fed_held_list;
        if let Some(units) = host.heap_view(address, size) {
            shadow.refresh(list, address, u64::from(size), Ask::sized(Who::TableCbv, u64::from(size)));
            crate::host::CONSTANTS_IN_PLACE.fetch_add(1, Ordering::Relaxed);
            drawstat::add(drawstat::CONSTANTS_OFF_256, u64::from(!address.is_multiple_of(256)));
            return Some(Constants::InHeap(units));
        }
        // No heap view: on 256 bytes with the view's room, bound in the card
        // buffer where it is, as a root view is; else filled from title
        // memory below.
        if shadow.room(address) >= u64::from(size).next_multiple_of(256)
            && let Some(offset) = shadow.offset_in(address).filter(|at| at.is_multiple_of(256))
        {
            shadow.refresh(list, address, u64::from(size), Ask::sized(Who::TableCbv, u64::from(size)));
            return Some(Constants::Card(shadow.buffer.as_raw(), offset, shadow.buffer_gpu(), shadow.host_shape().0));
        }
        drawstat::add(drawstat::CONSTANTS_NOT_VIEWED, 1);
    }
    // Memory whose bytes are in a buffer on the card (what flights' shaders
    // write, or memory the GPU owns): read there. On 256 bytes with the
    // view's room they are read where they are, as the console reads them
    // and as a root view is (`root_view`): the title's barriers order the
    // read behind the write. Elsewhere the bytes are copied on the card
    // into the list's constants buffer, a copy between two transitions
    // behind a wait for every earlier store; or, inside a piece no program
    // writes, read on the CPU from its system copy.
    let on_card = |shadow: &std::sync::Arc<crate::shadow::Shadow>, which: usize| {
        shadow.refresh(list, address, u64::from(size), Ask::sized(Who::TableCbv, u64::from(size)));
        let gpu = shadow.gpu(address);
        let reason = if !gpu.is_multiple_of(256) {
            if address.is_multiple_of(256) {
                crate::host::CARD_CONSTANTS[7].fetch_add(1, Ordering::Relaxed);
            }
            // Inside a piece: its system copy's bytes, read on the CPU with
            // no copy on the card where no program writes the piece
            // ([`piece_constants`]).
            if shadow.pieces_buffer() {
                crate::host::CARD_CONSTANTS[8].fetch_add(1, Ordering::Relaxed);
                if let Some(at) = piece_constants(list, address, size) {
                    crate::host::CARD_CONSTANTS[9].fetch_add(1, Ordering::Relaxed);
                    return Some(at);
                }
            }
            crate::host::CARD_CONSTANTS[which + 1].fetch_add(1, Ordering::Relaxed);
            "not on 256 bytes of the host buffer"
        } else if shadow.room(address) < u64::from(size).next_multiple_of(256) {
            crate::host::CARD_CONSTANTS[which + 2].fetch_add(1, Ordering::Relaxed);
            "no room for the view in the host buffer"
        } else if let Some(offset) = shadow.offset_in(address).filter(|at| at.is_multiple_of(256)) {
            crate::host::CARD_CONSTANTS[which].fetch_add(1, Ordering::Relaxed);
            return Some(Constants::Card(shadow.buffer.as_raw(), offset, shadow.buffer_gpu(), shadow.host_shape().0));
        } else {
            "not on 256 bytes of the host buffer's own bytes"
        };
        // The first copies in each 64 KiB of title memory, named: what the
        // title keeps there says what would let the view be bound.
        static NAMED: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
        let (start, len) = shadow.span();
        let mut named = NAMED.lock().unwrap_or_else(|e| e.into_inner());
        if named.len() < 32 && !named.contains(&(address >> 16)) {
            named.push(address >> 16);
            tracing::debug!(
                "constant view: copied on the card ({reason}): title {address:#x}, {size} bytes, {:#x} bytes into \
                 the copy of {start:#x}+{len:#x}",
                address - start,
            );
        }
        drop(named);
        list.card_constants_at(shadow, address, u64::from(size))
            .map(|(buffer, at, gpu_base, cap)| Constants::Owned(buffer, at, gpu_base, cap))
    };
    if crate::host::late()
        && crate::host::flights_write(address as usize, address as usize + size as usize)
        && let Some(shadow) = memo.find_ref(address, u64::from(size), Asker::Constants)
        && !shadow.writes_stay()
        && crate::host::flights_write_only(shadow, address as usize, address as usize + size as usize)
        && let Some(at) = on_card(shadow, 0)
    {
        return Some(at);
    }
    let len = u64::from(size);
    let (is_owned, touches_owned) = crate::regions::ownership(address as usize, size as usize);
    let is_piece = (!is_owned).then(|| crate::pieces::holds(address, len));
    let card = if (is_owned || is_piece == Some(true))
        && let Some(shadow) = memo.find_ref(address, len, Asker::Constants)
        && shadow.owned()
    {
        on_card(shadow, 3)
    } else if crate::host::fills_after::behind_writes_on()
        && let Some(own_shadow) = list.own_written_source(address, len)
    {
        on_card(&own_shadow, 0)
    } else if crate::host::fills_after::over_takes_on()
        && let Some(taken) = crate::shadow::taken_copy_for(address, len)
    {
        on_card(&taken, 3)
    } else {
        None
    };
    constants_or_fill(list, address, len, crate::host::StepFrom::FillTable, card, is_piece, || {
        if touches_owned {
            crate::regions::refused(crate::regions::Refused::Constants, address as usize, size as usize);
        }
        let (buffer, offset, gpu_base, width, to) = list.scratch_view_meta(len)?;
        #[cfg(feature = "diagnostics")]
        drawstat::add(drawstat::CONSTANTS_FILLED, 1);
        Some((Constants::Scratch(buffer.as_raw(), offset, gpu_base, width), to))
    })
}

/// Hash of the program of `pipeline` translated as `t` (`LARP_PROBE_FRAME_WORD`).
fn program_hash(pipeline: usize, t: &crate::pipeline::Translated) -> Option<String> {
    crate::pipeline::host_pipeline(pipeline as This)
        .and_then(|p| p.stages.iter().find(|s| std::ptr::eq(s.translated(), t)))
        .map(|s| s.shader.hash.to_string())
}

/// Copies a constant view into an isolated per-bind GPU `card_constants` slice
/// so `LARP_PROBE_FRAME_WORD` can patch its frame word without mutating title RAM
/// or affecting any other shader bind.
fn own_constants_for_frameword(
    list: &HostList,
    host: &crate::descriptor::host::HostHeap,
    memo: &mut Memo,
    fed_held_list: &mut u64,
    address: u64,
    size: u32,
) -> Option<(ID3D12Resource, u64)> {
    let len = u64::from(size);
    match table_constants(list, host, memo, fed_held_list, address, size)? {
        Constants::InHeap(_) | Constants::Card(..) => {
            let shadow = memo.find_ref(address, len, Asker::Constants)?;
            let (buf, off, ..) = list.card_constants_at(shadow, address, len)?;
            Some((buf, off))
        }
        Constants::Scratch(raw, offset, ..) => {
            // SAFETY: `raw` is a live scratch `ID3D12Resource` owned by `list`.
            let src = unsafe { ID3D12Resource::from_raw_borrowed(&raw) }?;
            let (buf, off, ..) = list.card_constants_of_raw(src, offset, len)?;
            Some((buf, off))
        }
        Constants::Owned(buf, offset, ..) => Some((buf, offset)),
    }
}

/// Diagnostics: the hash of the program of `pipeline` translated as `t`.
#[cfg(feature = "diagnostics")]
fn program_of(pipeline: usize, t: &crate::pipeline::Translated) -> String {
    crate::pipeline::host_pipeline(pipeline as This)
        .and_then(|p| p.stages.iter().find(|s| std::ptr::eq(s.translated(), t)))
        .map_or_else(|| "?".to_owned(), |s| s.shader.hash.to_string())
}

/// Draws recorded on the host GPU since the last frame line.
static DRAWN: AtomicU64 = AtomicU64::new(0);

const DRAW_COUNT_BATCH: u32 = 64;

impl State {
    #[inline(always)]
    fn note_drawn(&mut self) {
        let next = self.local_drawn + 1;
        if next >= DRAW_COUNT_BATCH {
            self.local_drawn = 0;
            DRAWN.fetch_add(u64::from(next), Ordering::Relaxed);
        } else {
            self.local_drawn = next;
        }
    }

    #[inline(always)]
    fn note_dispatched(&mut self) {
        let next = self.local_dispatched + 1;
        if next >= DRAW_COUNT_BATCH {
            self.local_dispatched = 0;
            DISPATCHED.fetch_add(u64::from(next), Ordering::Relaxed);
        } else {
            self.local_dispatched = next;
        }
    }

    #[inline]
    fn flush_draw_counts(&mut self) {
        let d = std::mem::replace(&mut self.local_drawn, 0);
        if d != 0 {
            DRAWN.fetch_add(u64::from(d), Ordering::Relaxed);
        }
        let c = std::mem::replace(&mut self.local_dispatched, 0);
        if c != 0 {
            DISPATCHED.fetch_add(u64::from(c), Ordering::Relaxed);
        }
    }
}

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
#[cfg(feature = "diagnostics")]
static FRAME_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    FRAME_COUNT.store(0, Ordering::Relaxed);
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::Relaxed)
}

/// Draws and dispatches dropped since the last [`take_dropped`].
pub(crate) fn dropped_now() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}

/// Monotonic session total of draws, mesh dispatches and dispatches not run on the host
/// (`37-legend 4357d25` F9 `drops / misses` integrity row).
pub(crate) fn dropped_total() -> u64 {
    DROPPED_TOTAL.load(Ordering::Relaxed)
}
/// A root SRV's dynamic slot in a list, and the host copy it shows.
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>);

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Draws that recorded their vertex buffers or index buffer on the host
/// list, and draws that found both as recorded ([`State::input_buffers`]).
#[cfg(feature = "diagnostics")]
static INPUT_SETS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// The diagnostics report's line of [`INPUT_SETS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn input_report(frames: f64) {
    let n = |k: usize| INPUT_SETS[k].swap(0, Ordering::Relaxed) as f64 / frames;
    tracing::debug!(
        "vertex and index buffers per frame: draws that recorded them on their host list {:.0}, draws that found them as \
         recorded {:.0}",
        n(0),
        n(1)
    );
}
/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Buffer views the pass looked at, and the host copies it refreshed.
pub(crate) static HEAP_PASS_VIEWS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Of the views looked at, by what named them: the slot was written; a
/// release ended its view; the host copies of its memory changed; a pass
/// over every slot (a heap's first, or after more releases or changes than
/// their logs keep); in a diagnostics build, the sweep's share
/// (`SWEEP_PASSES`).
pub(crate) static HEAP_PASS_WHY: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// What the sweep's looks found that none of the events had named
/// ([`Picks::unheard`]): a view that had ended; a view whose memory has no
/// copy any more; a copy where there was none; another copy; another range
/// of the same copy. While these stay 0 the events name every slot whose
/// answer changes, and the sweep finds nothing.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_SWEEP_FOUND: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Passes in which the sweep comes round to every buffer view of the heap
/// once.
#[cfg(feature = "diagnostics")]
const SWEEP_PASSES: usize = 16;

/// What the pass over the buffer views shaders pick by index
/// ([`State::heap_buffers`]) keeps of a title slot from pass to pass.
struct Picked {
    /// The host copy the slot's view reads and the range `[from, to)` it
    /// reads there; none while its memory has no copy.
    copy: Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
    /// The title memory whose host copies decide `copy`
    /// (`descriptor::host::buffer_copy_watched`).
    watch: (u64, u64),
    /// Loose windows depend on adjacent takes even while no copy is available (`#6873`).
    window: bool,
    /// The view table's entry the slot's record names, if it names one.
    entry: Option<u32>,
}

/// Joined once per pass, separately so ordinary writes only meet exact watches (`#6873`).
struct JoinedChanges {
    ranges: Vec<(u64, u64)>,
    taken: Vec<(u64, u64)>,
}

impl JoinedChanges {
    fn new(changes: crate::descriptor::stage::Changes) -> Self {
        Self { ranges: joined(changes.ranges), taken: joined(changes.taken) }
    }
}

/// Outcome of mirroring one buffer slot in the heap buffer pass (`W8A-14`, `#6873`).
enum SlotMirror {
    /// Slot is a freed buffer slot held back by `slotfree`: keep its existing
    /// `Picked` entry until `buffer_slot_returning` clears the hold.
    KeepHeld,
    /// Slot was mirrored (either valid `Some(Picked)` or empty `None`), plus
    /// whether a contested or transient-alias replacement must be retried.
    Replace {
        picked: Option<Picked>,
        retry: bool,
    },
}

/// Persistent work-stealing worker pool for parallelizing large
/// `State::heap_buffers` mirror bursts (2,000-7,500 changed buffer slots in a
/// single streaming frame) across up to 8 cores.
struct HeapMirrorJob {
    heap: *const crate::descriptor::Heap,
    host: *const crate::descriptor::host::HostHeap,
    slots_ptr: *const u32,
    slots_len: usize,
    out_ptr: *mut SlotMirror,
    next: std::sync::atomic::AtomicUsize,
}

// SAFETY: pointers are valid for the exact duration of `HeapMirrorPool::run`
// while `active_helpers > 0`, and `Heap`/`HostHeap`/`u32`/`Option<Picked>` are
// all safe to access across threads (each `out[k]` is written by one worker).
unsafe impl Send for HeapMirrorJob {}
unsafe impl Sync for HeapMirrorJob {}

struct HeapMirrorDispatch {
    epoch: u64,
    tickets: usize,
}

struct HeapMirrorShared {
    dispatch: std::sync::Mutex<HeapMirrorDispatch>,
    work_cv: std::sync::Condvar,
    done_lock: std::sync::Mutex<()>,
    done_cv: std::sync::Condvar,
    active_helpers: std::sync::atomic::AtomicUsize,
    job: std::cell::UnsafeCell<HeapMirrorJob>,
}

// SAFETY: `job` is written only under `dispatch` while `active_helpers == 0`
// and read only after helpers observe a new `dispatch.epoch` under the same mutex.
unsafe impl Send for HeapMirrorShared {}
unsafe impl Sync for HeapMirrorShared {}

struct HeapMirrorPool {
    run_lock: std::sync::Mutex<()>,
    helpers: usize,
    shared: &'static HeapMirrorShared,
}

fn resolve_buffer_pick(
    host: &crate::descriptor::host::HostHeap,
    index: u32,
    installed: crate::descriptor::host::BufferPick,
) -> (Option<Picked>, bool) {
    let Some(ranges) = installed.watch else {
        return (None, false);
    };
    let watch = ranges.watch;
    let retry = installed.retry;
    // A failed loose lookup has no Shadow to ask. Keep watching the possible
    // loose window until a successful lookup proves it registered (`#6873`).
    let window = installed.shadow.as_ref().is_none_or(|s| s.window());
    let copy = installed.shadow.and_then(|shadow| {
        let (address, len) = ranges.checked_read(|address| crate::shadow::logical_offset(shadow.span(), address))?;
        #[cfg(feature = "diagnostics")]
        if host.shows(index, &shadow.buffer) == Some(false) {
            HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
        }
        Some((shadow, address, address + len))
    });
    let _ = (host, index);
    (Some(Picked { window, copy, watch, entry: installed.entry }), retry)
}

fn mirror_heap_slot(
    heap: &crate::descriptor::Heap,
    host: &crate::descriptor::host::HostHeap,
    index: u32,
) -> SlotMirror {
    if host.buffer_slot_held(index) {
        return SlotMirror::KeepHeld;
    }
    let Some(handle) = heap.handle(index) else {
        return SlotMirror::Replace { picked: None, retry: false };
    };
    let installed = host.pick_buffer_slot_no_view(index, handle);
    if installed.held {
        return SlotMirror::KeepHeld;
    }
    let (picked, retry) = resolve_buffer_pick(host, index, installed);
    SlotMirror::Replace { picked, retry }
}

fn process_heap_mirror_chunks(job: &HeapMirrorJob) {
    const CHUNK: usize = 128;
    let _walk = crate::descriptor::host::HeapPassWalk::enter();
    let _retire_batch = crate::descriptor::host::batch_retire_guard();
    // SAFETY: valid for the duration of the active job.
    let heap = unsafe { &*job.heap };
    let host = unsafe { &*job.host };
    let len = job.slots_len;
    loop {
        let start = job.next.fetch_add(CHUNK, Ordering::Relaxed);
        if start >= len {
            break;
        }
        let end = (start + CHUNK).min(len);
        for k in start..end {
            // SAFETY: `k < len`; every `k` is owned exclusively by this chunk.
            let index = unsafe { *job.slots_ptr.add(k) };
            let picked = mirror_heap_slot(heap, host, index);
            // SAFETY: disjoint write to `out[k]`.
            unsafe { *job.out_ptr.add(k) = picked };
        }
    }
}

impl HeapMirrorPool {
    fn get() -> &'static HeapMirrorPool {
        static POOL: std::sync::OnceLock<HeapMirrorPool> = std::sync::OnceLock::new();
        POOL.get_or_init(|| {
            let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
            // Allow up to 7 helpers (8 total threads with caller) at frame priority so
            // massive 40k+ slot `all=true` world-entry sweeps scale across cores while
            // small normal passes still wake only 0-1 helpers.
            let helpers = (logical / 2).clamp(1, 7);
            let shared: &'static HeapMirrorShared = Box::leak(Box::new(HeapMirrorShared {
                dispatch: std::sync::Mutex::new(HeapMirrorDispatch { epoch: 0, tickets: 0 }),
                work_cv: std::sync::Condvar::new(),
                done_lock: std::sync::Mutex::new(()),
                done_cv: std::sync::Condvar::new(),
                active_helpers: std::sync::atomic::AtomicUsize::new(0),
                job: std::cell::UnsafeCell::new(HeapMirrorJob {
                    heap: std::ptr::null(),
                    host: std::ptr::null(),
                    slots_ptr: std::ptr::null(),
                    slots_len: 0,
                    out_ptr: std::ptr::null_mut(),
                    next: std::sync::atomic::AtomicUsize::new(0),
                }),
            }));
            let mut spawned = 0usize;
            for i in 0..helpers {
                if std::thread::Builder::new()
                    .name(format!("larp-heap-mirror-{i}"))
                    .spawn(move || {
                        crate::host::frame_thread();
                        let mut seen = 0u64;
                        loop {
                            {
                                let mut g = shared.dispatch.lock().unwrap_or_else(|e| e.into_inner());
                                while g.epoch == seen || g.tickets == 0 {
                                    g = shared.work_cv.wait(g).unwrap_or_else(|e| e.into_inner());
                                }
                                seen = g.epoch;
                                g.tickets -= 1;
                            }
                            // SAFETY: `dispatch` acquire established visibility of `job`;
                            // caller will not return until `active_helpers` drops to 0.
                            let job = unsafe { &*shared.job.get() };
                            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                process_heap_mirror_chunks(job);
                            }));
                            if shared.active_helpers.fetch_sub(1, Ordering::AcqRel) == 1 {
                                let _done = shared.done_lock.lock().unwrap_or_else(|e| e.into_inner());
                                shared.done_cv.notify_one();
                            }
                        }
                    })
                    .is_ok()
                {
                    spawned += 1;
                }
            }
            tracing::info!(workers = spawned + 1, "heap_pass: parallel mirror pool ready (LARP_HEAP_PASS_PAR)");
            HeapMirrorPool {
                run_lock: std::sync::Mutex::new(()),
                helpers: spawned,
                shared,
            }
        })
    }

    fn run(
        &self,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        slots: &[u32],
        out: &mut [SlotMirror],
    ) {
        debug_assert_eq!(slots.len(), out.len());
        if self.helpers == 0 {
            for (k, &index) in slots.iter().enumerate() {
                out[k] = mirror_heap_slot(heap, host, index);
            }
            return;
        }
        let _run = self.run_lock.lock().unwrap_or_else(|e| e.into_inner());
        let shared = self.shared;
        // Scale helper wake count (~512 slots per helper) so medium streaming bursts
        // (512-2047 slots) parallelize cleanly while large bursts engage all cores.
        let wake_helpers = if slots.len() >= 3072 {
            self.helpers
        } else {
            (slots.len() / 512).clamp(1, self.helpers)
        };
        if wake_helpers == 0 {
            for (k, &index) in slots.iter().enumerate() {
                out[k] = mirror_heap_slot(heap, host, index);
            }
            return;
        }
        {
            let mut g = shared.dispatch.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: `active_helpers == 0` and we hold `run_lock` + `dispatch`.
            unsafe {
                *shared.job.get() = HeapMirrorJob {
                    heap: std::ptr::from_ref(heap),
                    host: std::ptr::from_ref(host),
                    slots_ptr: slots.as_ptr(),
                    slots_len: slots.len(),
                    out_ptr: out.as_mut_ptr(),
                    next: std::sync::atomic::AtomicUsize::new(0),
                };
            }
            shared.active_helpers.store(wake_helpers, Ordering::Release);
            g.epoch = g.epoch.wrapping_add(1);
            g.tickets = wake_helpers;
            for _ in 0..wake_helpers {
                shared.work_cv.notify_one();
            }
        }
        struct WaitHelpers(&'static HeapMirrorShared);
        impl Drop for WaitHelpers {
            fn drop(&mut self) {
                if self.0.active_helpers.load(Ordering::Acquire) != 0 {
                    let mut done = self.0.done_lock.lock().unwrap_or_else(|e| e.into_inner());
                    while self.0.active_helpers.load(Ordering::Acquire) != 0 {
                        done = self.0.done_cv.wait(done).unwrap_or_else(|e| e.into_inner());
                    }
                }
                // SAFETY: all woken helpers have finished; scrub dangling pointers.
                let mut g = self.0.dispatch.lock().unwrap_or_else(|e| e.into_inner());
                g.tickets = 0;
                unsafe {
                    let job = &mut *self.0.job.get();
                    job.heap = std::ptr::null();
                    job.host = std::ptr::null();
                    job.slots_ptr = std::ptr::null();
                    job.slots_len = 0;
                    job.out_ptr = std::ptr::null_mut();
                }
            }
        }
        let _wait = WaitHelpers(shared);
        // SAFETY: job pointers stay valid until `_wait` drops after all helpers exit.
        let job = unsafe { &*shared.job.get() };
        process_heap_mirror_chunks(job);
    }
}

fn heap_pass_parallel_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(std::env::var("LARP_HEAP_PASS_PAR").ok().as_deref(), Some("0" | "false" | "off"))
    })
}

/// `LARP_HEAP_PASS_ASYNC` (default ON, `=0` disables): runs the once-per-frame
/// descriptor-heap buffer view sweep on a dedicated `larp-heap-pass` background
/// thread instead of convoy-blocking all 8 game recording workers on
/// `WHOLE_PASS.lock()`, synchronizing on `larp-submit` only before a list that
/// uses the heap is submitted to the GPU.
fn heap_pass_async_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !matches!(
            std::env::var("LARP_HEAP_PASS_ASYNC").ok().as_deref(),
            Some("0" | "false" | "off" | "no")
        );
        if !on {
            tracing::info!("LARP_HEAP_PASS_ASYNC=0: running heap_pass inline on recording thread");
        }
        on
    })
}

/// `LARP_HEAP_PASS_PREWARM` (default ON; `0`/`off`/`false`/`no` disables):
/// incrementally mirrors cold buffer descriptors on `larp-heap-pass` during
/// the loading screen (`world_frames_drawn() == 0`) so World Frame 0 runs a
/// small incremental delta (~1–3 ms) instead of an 85k–90k-slot `all=true` cliff.
fn heap_pass_prewarm_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !matches!(
            std::env::var("LARP_HEAP_PASS_PREWARM").ok().as_deref(),
            Some("0" | "false" | "off" | "no")
        );
        if !on {
            tracing::info!("LARP_HEAP_PASS_PREWARM=0: loading-screen heap_pass prewarm disabled");
        }
        on
    })
}

/// `LARP_VIEW_PASS_CATCHUP` (default ON; `0`/`off` disables; `DropItLikeItsHot`
/// `viewpass.rs` adapted onto `LARP_HEAP_PASS_ASYNC`): catches up mid-frame
/// buffer descriptor writes after the frame's async heap pass claimed its stamp,
/// eliminating 1-frame stale bone/vertex views (ped T-pose / missing weapons).
fn view_pass_catchup_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !matches!(
            std::env::var("LARP_VIEW_PASS_CATCHUP").ok().as_deref(),
            Some("0" | "false" | "off" | "no")
        );
        if !on {
            tracing::info!("LARP_VIEW_PASS_CATCHUP=0: mid-frame heap buffer catch-up disabled");
        }
        on
    })
}

/// Persistent per-heap buffer view mirror state shared between `run_heap_pass_core`
/// and `State::heap_catch_up`.
static HEAP_PICKS: std::sync::Mutex<Option<std::collections::HashMap<usize, Picks>>> =
    std::sync::Mutex::new(None);
/// Fast lock-free flag: true only when at least one mixed GPU/CPU gathered
/// shadow (`W9C-6`) currently lives in `HEAP_PICKS`.
static HAS_HEAP_GATHERS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

static ASYNC_HEAP_CLAIMED: AtomicU64 = AtomicU64::new(0);
static ASYNC_HEAP_COMPLETED: AtomicU64 = AtomicU64::new(0);
/// Bitmask of populated `pending_refresh` double-buffer slots (`bit 0` = even stamp, `bit 1` = odd stamp).
static ASYNC_HEAP_PENDING_MASK: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static ASYNC_HEAP_LAST_HEAP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

type PendingHeapRefresh = (u64, u64, std::sync::Arc<crate::host::HeapPassSpans>);

struct AsyncHeapState {
    queue: std::collections::VecDeque<(usize, u64, u64)>,
    busy: bool,
    completed: u64,
    /// Double-buffered pending refreshes indexed by `(stamp as usize) & 1` so kicking off
    /// frame `N+1` at `frame::begin` never clobbers frame `N`'s still-unapplied refresh.
    pending_refresh: [Option<PendingHeapRefresh>; 2],
    /// Last active shader-visible view heap (one owned ref held across frames
    /// for submit-thread `heap_catch_up` and `frame::begin` pre-kick without dangling-pointer hazards).
    last_heap: usize,
}

#[inline]
fn pending_refresh_mask(slots: &[Option<PendingHeapRefresh>; 2]) -> u8 {
    u8::from(slots[0].is_some()) | (u8::from(slots[1].is_some()) << 1)
}

struct AsyncHeapWorker {
    state: std::sync::Mutex<AsyncHeapState>,
    work_cond: std::sync::Condvar,
    done_cond: std::sync::Condvar,
}

static ASYNC_HEAP_WORKER: std::sync::OnceLock<Option<&'static AsyncHeapWorker>> = std::sync::OnceLock::new();

fn async_heap_worker() -> Option<&'static AsyncHeapWorker> {
    *ASYNC_HEAP_WORKER.get_or_init(|| {
        let worker: &'static AsyncHeapWorker = Box::leak(Box::new(AsyncHeapWorker {
            state: std::sync::Mutex::new(AsyncHeapState {
                queue: std::collections::VecDeque::new(),
                busy: false,
                completed: 0,
                pending_refresh: [None, None],
                last_heap: 0,
            }),
            work_cond: std::sync::Condvar::new(),
            done_cond: std::sync::Condvar::new(),
        }));
        let spawned = std::thread::Builder::new().name("larp-heap-pass".into()).spawn(move || {
            // Raise `larp-heap-pass` above NORMAL so title recording workers (HIGHEST)
            // never preempt it and cause priority-inversion stalls when `larp-submit`
            // (MMCSS Games) joins `wait_async_heap_pass_for_submit` (`dsvk/bandaid` a0dd1ec).
            #[cfg(windows)]
            unsafe {
                use windows::Win32::System::Threading::{
                    GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
                };
                let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
            }
            loop {
                let (heap_addr, stamp, frame) = {
                    let mut st = worker.state.lock().unwrap_or_else(|e| e.into_inner());
                    loop {
                        if let Some(job) = st.queue.pop_front() {
                            st.busy = true;
                            break job;
                        }
                        st = worker.work_cond.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                };
                let heap_this = heap_addr as This;
                let heap = crate::descriptor::heap(heap_this);
                let result = heap.host().map(|host| run_heap_pass_core(heap, host, frame));
                {
                    let mut st = worker.state.lock().unwrap_or_else(|e| e.into_inner());
                    // `stamp == 0` is a loading-screen prewarm (`prewarm_heap_pass_tick`):
                    // mirror cold buffer slots into `Picks` and advance `picks.passes`
                    // without touching `pending_refresh` or `ASYNC_HEAP_COMPLETED`.
                    if stamp != 0 {
                        if let Some((spans, ..)) = result.as_ref() {
                            let slot = (stamp as usize) & 1;
                            st.pending_refresh[slot] = Some((stamp, frame, spans.clone()));
                            ASYNC_HEAP_PENDING_MASK.store(
                                pending_refresh_mask(&st.pending_refresh),
                                Ordering::Release,
                            );
                        }
                        if stamp > st.completed {
                            st.completed = stamp;
                            ASYNC_HEAP_COMPLETED.store(stamp, Ordering::Release);
                        }
                    }
                    st.busy = false;
                    worker.done_cond.notify_all();
                }
                crate::descriptor::release_heap(heap_this);
                if let Some((spans, slots_len, started, t_collect, t_pool, t_mirror, all)) = result {
                    if stamp != 0 {
                        record_heap_pass_stats(frame, slots_len, &spans, started, t_collect, t_pool, t_mirror, all);
                    } else if slots_len > 0 {
                        tracing::debug!(
                            frame,
                            all,
                            slots = slots_len,
                            spans = spans.all.len(),
                            ms = started.elapsed().as_millis(),
                            "heap_pass: load-screen prewarm completed"
                        );
                    }
                }
            }
        });
        match spawned {
            Ok(_) => {
                tracing::info!("heap_pass: async off-thread worker started (LARP_HEAP_PASS_ASYNC=1)");
                Some(worker)
            }
            Err(e) => {
                tracing::warn!(error = %e, "heap_pass: failed to start larp-heap-pass worker; falling back to inline");
                None
            }
        }
    })
}

/// Periodic loading-screen tick (called from `Host::present` every ~250 ms
/// while `world_frames_drawn() == 0`) that pre-mirrors cold buffer views on
/// `larp-heap-pass` (`stamp = 0`) so World Frame 0 hits the fast incremental
/// path (`17F-2`). Allocates 0 bytes VRAM (`buffer_srv`/`buffer_uav` call
/// read-only `shadow::found()`).
pub(crate) fn prewarm_heap_pass_tick() {
    if !heap_pass_prewarm_enabled()
        || !heap_pass_async_enabled()
        || crate::hitch::world_frames_drawn() != 0
    {
        return;
    }
    let heaps = crate::descriptor::initialized_view_heaps();
    if heaps.is_empty() {
        return;
    }
    let mut enqueued = false;
    for heap_this in heaps {
        let mut transferred = false;
        if !enqueued {
            let heap = crate::descriptor::heap(heap_this);
            if let Some(host) = heap.host() {
                let mut needs_work = host.has_buffer_changes();
                if !needs_work && host.has_buffers()
                    && let Ok(kept) = HEAP_PICKS.try_lock()
                {
                    let passes = kept
                        .as_ref()
                        .and_then(|m| m.get(&(std::ptr::from_ref(host) as usize)))
                        .map_or(0, |p| p.passes);
                    needs_work = passes == 0;
                }
                if needs_work
                    && let Some(worker) = async_heap_worker()
                {
                    let frame = crate::frame::current();
                    let mut st = worker.state.lock().unwrap_or_else(|e| e.into_inner());
                    if st.queue.is_empty() && !st.busy {
                        st.queue.push_back((heap_this as usize, 0, frame));
                        drop(st);
                        worker.work_cond.notify_one();
                        transferred = true;
                        enqueued = true;
                    }
                }
            }
        }
        if !transferred {
            crate::descriptor::release_heap(heap_this);
        }
    }
}

/// Wave 3 (`V3-3.1`): kicks off frame `frame`'s `larp-heap-pass` immediately at
/// `frame::begin` instead of waiting lazily for the first draw call, giving the
/// background thread the entire subrender window before `larp-submit` needs it.
/// Reads `st.last_heap` and takes `object::add_ref` strictly inside `worker.state.lock()`
/// so the held heap pointer can never race with a concurrent heap swap.
pub(crate) fn kick_async_heap_pass_at_frame_begin(frame: u64) {
    if !heap_pass_async_enabled() || ASYNC_HEAP_LAST_HEAP.load(Ordering::Acquire) == 0 {
        return;
    }
    let Some(worker) = ASYNC_HEAP_WORKER.get().and_then(|w| *w) else {
        return;
    };
    let stamp = frame.saturating_add(1);
    if ASYNC_HEAP_CLAIMED.load(Ordering::Acquire) >= stamp {
        return;
    }
    let queued = {
        let mut st = worker.state.lock().unwrap_or_else(|e| e.into_inner());
        let heap = st.last_heap;
        if heap != 0 && ASYNC_HEAP_CLAIMED.fetch_max(stamp, Ordering::AcqRel) < stamp {
            crate::object::add_ref(heap as This);
            st.queue.push_back((heap, stamp, frame));
            true
        } else {
            false
        }
    };
    if queued {
        worker.work_cond.notify_one();
    }
}

/// Ensures any off-thread `HeapPass` up through `need_stamp` has completed
/// before `Host::submit` plans/executes a submission whose lists bound the
/// view heap, and attaches the pass's buffer-copy refreshes to `target`.
pub(crate) fn wait_async_heap_pass_for_submit(need_stamp: u64, target: &HostList) {
    if need_stamp == 0 {
        return;
    }
    if ASYNC_HEAP_COMPLETED.load(Ordering::Acquire) >= need_stamp
        && ASYNC_HEAP_PENDING_MASK.load(Ordering::Acquire) == 0
        && (!view_pass_catchup_enabled() || !crate::descriptor::host::any_buffer_changes())
    {
        return;
    }
    let Some(worker) = ASYNC_HEAP_WORKER.get().and_then(|w| *w) else {
        return;
    };
    let _zone = larp_tracy::zone_fine!("submit: wait async heap pass");
    let (pending, catchup_heap) = {
        let mut st = worker.state.lock().unwrap_or_else(|e| e.into_inner());
        while st.completed < need_stamp {
            st = worker.done_cond.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        // Drain every pending refresh with `stamp <= need_stamp` while preserving any
        // newer frame's pre-kicked refresh (`stamp > need_stamp`) in its double-buffer slot!
        let mut taken: [Option<PendingHeapRefresh>; 2] = [None, None];
        let mut n = 0usize;
        for slot in &mut st.pending_refresh {
            if slot.as_ref().is_some_and(|(s, _, _)| *s <= need_stamp) {
                taken[n] = slot.take();
                n += 1;
            }
        }
        if n == 2
            && let (Some((s0, ..)), Some((s1, ..))) = (&taken[0], &taken[1])
            && s0 > s1
        {
            taken.swap(0, 1);
        }
        ASYNC_HEAP_PENDING_MASK.store(pending_refresh_mask(&st.pending_refresh), Ordering::Release);
        let heap = if view_pass_catchup_enabled()
            && st.last_heap != 0
            && crate::descriptor::host::any_buffer_changes()
        {
            crate::object::add_ref(st.last_heap as This);
            st.last_heap
        } else {
            0
        };
        (taken, heap)
    };
    for item in pending.into_iter().flatten() {
        let (_, frame, spans) = item;
        apply_heap_pass_refresh(target, &spans, frame);
    }
    if catchup_heap != 0 {
        let heap_this = catchup_heap as This;
        let heap = crate::descriptor::heap(heap_this);
        if let Some(host) = heap.host()
            && host.has_buffer_changes()
        {
            State::heap_catch_up(heap, host, target, true);
        }
        crate::descriptor::release_heap(heap_this);
    }
}

fn apply_heap_pass_refresh(list: &HostList, spans: &std::sync::Arc<crate::host::HeapPassSpans>, frame: u64) {
    list.heap_pass_refresh(spans, frame);
}

#[allow(clippy::too_many_arguments)]
fn record_heap_pass_stats(
    frame: u64,
    slots_len: usize,
    spans: &std::sync::Arc<crate::host::HeapPassSpans>,
    started: std::time::Instant,
    t_collect: std::time::Duration,
    t_pool: std::time::Duration,
    t_mirror: std::time::Duration,
    all: bool,
) {
    HEAP_PASS_VIEWS[0].fetch_add(slots_len as u64, Ordering::Relaxed);
    HEAP_PASS_VIEWS[1].fetch_add(spans.all.len() as u64, Ordering::Relaxed);
    HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
    let pass_us = started.elapsed().as_micros() as u64;
    HEAP_BUFFER_MICROS.fetch_add(pass_us, Ordering::Relaxed);
    crate::hitch::record_extra(crate::hitch::Extra::HeapPass, pass_us, spans.all.len() as u64);
    if pass_us >= 5_000 && crate::hitch::enabled() {
        let collect_ms = t_collect.as_secs_f64() * 1000.0;
        let pool_ms = (t_pool.saturating_sub(t_collect)).as_secs_f64() * 1000.0;
        let replace_ms = (t_mirror.saturating_sub(t_pool)).as_secs_f64() * 1000.0;
        let mirror_ms = (t_mirror.saturating_sub(t_collect)).as_secs_f64() * 1000.0;
        let refresh_ms = (started.elapsed().saturating_sub(t_mirror)).as_secs_f64() * 1000.0;
        tracing::warn!(
            target: "larp_gpu::hitch",
            "heap_pass_detail frame={frame} all={all} slots={slots_len} spans={} total_ms={:.1} collect_ms={collect_ms:.1} mirror_ms={mirror_ms:.1} (pool={pool_ms:.1} replace={replace_ms:.1}) refresh_ms={refresh_ms:.1}",
            spans.all.len(),
            pass_us as f64 / 1000.0,
        );
    }
}

/// Core once-per-frame descriptor-heap buffer sweep (`Picks` update + descriptor
/// mirroring + cached span snapshot). Runs either on `larp-heap-pass` (default)
/// or inline when `LARP_HEAP_PASS_ASYNC=0`.
#[allow(clippy::type_complexity)]
fn run_heap_pass_core(
    heap: &crate::descriptor::Heap,
    host: &crate::descriptor::host::HostHeap,
    frame: u64,
) -> (
    std::sync::Arc<crate::host::HeapPassSpans>,
    usize,
    std::time::Instant,
    std::time::Duration,
    std::time::Duration,
    std::time::Duration,
    bool,
) {
    let _zone = larp_tracy::zone!("heap_pass: core sweep");
    let started = std::time::Instant::now();
    // Diagnostics: the pass is a phase of its own (`crate::vmcalls`).
    let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::HeapPass);
    let mut kept = larp_tracy::lock_mutex(&HEAP_PICKS, larp_tracy::location!("lock wait: HEAP_PICKS"));
    let picks = kept
        .get_or_insert_with(Default::default)
        .entry(std::ptr::from_ref(host) as usize)
        .or_default();
    let seq = crate::descriptor::stage::seq();
    let ended = crate::descriptor::ended_count();
    let changes = crate::descriptor::stage::changes_in(picks.seq, seq);
    let entries = crate::descriptor::ended_in(picks.ended, ended);
    let mut slots = host.buffer_changes();
    let mut written_slots = slots.clone();
    written_slots.sort_unstable();
    written_slots.dedup();
    let written = slots.len();
    slots.append(&mut picks.retry);
    let mut why = [0u64; 5];
    let all = match (picks.passes, changes, entries) {
        (1.., Some(changes), Some(entries)) => {
            let before_releases = slots.len();
            for entry in entries {
                if let Some(at) = picks.by_entry.get(&entry) {
                    at.extend_into(&mut slots);
                }
            }
            let released = slots.len();
            picks.name_changed(&mut slots, changes);
            why[0] = written as u64;
            why[1] = (released - before_releases) as u64;
            why[2] = (slots.len() - released) as u64;
            false
        }
        (passes, changes_opt, entries_opt) => {
            if passes > 0 {
                static LOGGED_FALLBACK: AtomicU64 = AtomicU64::new(0);
                let n = LOGGED_FALLBACK.fetch_add(1, Ordering::Relaxed);
                if n < 16 || n.is_power_of_two() {
                    tracing::warn!(
                        frame,
                        passes,
                        changes_overflow = changes_opt.is_none(),
                        entries_overflow = entries_opt.is_none(),
                        picks_seq = picks.seq,
                        seq,
                        picks_ended = picks.ended,
                        ended,
                        "heap_pass: mid-run all=true fallback triggered (log overflow)"
                    );
                }
            }
            slots.extend(host.buffer_slots());
            for (page_idx, page) in picks.slots.iter().enumerate() {
                if let Some(page) = page.as_deref() {
                    let base = (page_idx << PICKS_PAGE_BITS) as u32;
                    for (off, s) in page.iter().enumerate() {
                        if s.is_some() {
                            slots.push(base + off as u32);
                        }
                    }
                }
            }
            true
        }
    };
    slots.sort_unstable();
    slots.dedup();
    if all {
        why[3] = slots.len() as u64;
        if picks.passes == 0 && slots.len() > 1024 {
            picks.by_entry.reserve(slots.len());
            picks.by_watch_small.reserve((slots.len() / 8).max(2048));
            picks.spans.reserve(8192);
            picks.span_index.reserve(8192);
        }
    }
    picks.seq = seq;
    picks.ended = ended;
    picks.passes += 1;
    // Skip untouched pre-reset slots whose previously watched range overlaps
    // GPU-taken memory with no registered buffer (`#5071`), before both the
    // parallel `HeapMirrorPool` and serial mirroring paths.
    slots.retain(|&index| {
        let was_written = written_slots.binary_search(&index).is_ok();
        !picks.defer_taken(
            index,
            was_written,
            |from, to| crate::regions::touches_taken(from as usize, (to - from) as usize),
            |from, to| crate::shadow::keep_mirror(from, to - from),
            || {
                matches!(
                    heap.handle(index).and_then(crate::descriptor::view),
                    Some(crate::descriptor::View::Placed(_, resource, _)) if resource[0] == 1
                )
            },
        )
    });
    #[cfg(feature = "diagnostics")]
    let named = slots.len();
    #[cfg(feature = "diagnostics")]
    if !all && crate::perf_flags::diag_checks() {
        let share = host.buffer_slot_count().div_ceil(SWEEP_PASSES);
        let swept = host.buffer_slots_from(picks.cursor, share);
        picks.cursor = match swept.last() {
            Some(&last) if swept.len() == share => last.saturating_add(1),
            _ => 0,
        };
        for slot in swept {
            if slots[..named].binary_search(&slot).is_err() {
                slots.push(slot);
            }
        }
        why[4] = (slots.len() - named) as u64;
    }
    for (count, n) in HEAP_PASS_WHY.iter().zip(why) {
        count.fetch_add(n, Ordering::Relaxed);
    }
    let t_collect = started.elapsed();
    static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let mut alive = !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
    #[cfg(feature = "diagnostics")]
    let par_len = if crate::perf_flags::diag_checks() { named } else { slots.len() };
    #[cfg(not(feature = "diagnostics"))]
    let par_len = slots.len();
    let mut t_pool = t_collect;
    let serial_start = if par_len >= 512 && heap_pass_parallel_enabled() {
        let mut results = std::mem::take(&mut picks.results_scratch);
        results.clear();
        results.resize_with(par_len, || SlotMirror::Replace { picked: None, retry: false });
        HeapMirrorPool::get().run(heap, host, &slots[..par_len], &mut results);
        t_pool = started.elapsed();
        if alive && let Some(why) = crate::descriptor::host::device_removed() {
            alive = false;
            GONE.store(true, Ordering::Relaxed);
            tracing::error!(why, slots = par_len, "host device: removed during parallel heap buffer pass");
            crate::host::log_removal_context();
        }
        for (&index, outcome) in slots[..par_len].iter().zip(results.drain(..)) {
            if let SlotMirror::Replace { picked: now, retry } = outcome {
                if retry {
                    picks.retry.push(index);
                }
                if now.is_some() || picks.slot_get(index).is_some() {
                    picks.replace(index, now);
                }
            }
        }
        picks.results_scratch = results;
        par_len
    } else {
        0
    };
    if serial_start < slots.len() {
        let _walk = crate::descriptor::host::HeapPassWalk::enter();
        let _retire_batch = crate::descriptor::host::batch_retire_guard();
        for (n, &index) in slots.iter().enumerate().skip(serial_start) {
            if host.buffer_slot_held(index) {
                continue;
            }
            #[cfg(feature = "diagnostics")]
            let swept = (n >= named).then(|| {
                (host.buffer_changed(index), crate::descriptor::stage::seq(), crate::descriptor::ended_count())
            });
            let handle = heap.handle(index);
            #[cfg(feature = "diagnostics")]
            if n >= named
                && picks.defer_taken(
                    index,
                    written_slots.binary_search(&index).is_ok(),
                    |from, to| crate::regions::touches_taken(from as usize, (to - from) as usize),
                    |from, to| crate::shadow::keep_mirror(from, to - from),
                    || {
                        matches!(
                            handle.and_then(crate::descriptor::view),
                            Some(crate::descriptor::View::Placed(_, resource, _)) if resource[0] == 1
                        )
                    },
                )
            {
                continue;
            }
            let (view, now) = match handle {
                Some(h) => {
                    #[cfg(feature = "diagnostics")]
                    let (view, installed) = host.pick_buffer_slot(index, h);
                    #[cfg(not(feature = "diagnostics"))]
                    let installed = host.pick_buffer_slot_no_view(index, h);
                    #[cfg(not(feature = "diagnostics"))]
                    let view: Option<()> = None;
                    if installed.held {
                        continue;
                    }
                    if alive
                        && n % 64 == 63
                        && let Some(why) = crate::descriptor::host::device_removed()
                    {
                        alive = false;
                        GONE.store(true, Ordering::Relaxed);
                        let last: Vec<String> = slots[n - 63..=n]
                            .iter()
                            .filter_map(|&i| {
                                crate::descriptor::view(heap.handle(i)?).map(|v| format!("{i}: {v:?}"))
                            })
                            .map(|s| s.chars().take(200).collect())
                            .collect();
                        tracing::error!(
                            why,
                            slot = index,
                            "host device: removed while buffer views of the heap were made; one of: {last:#?}"
                        );
                        crate::host::log_removal_context();
                    }
                    let (picked, retry) = resolve_buffer_pick(host, index, installed);
                    if retry {
                        picks.retry.push(index);
                    }
                    (view, picked)
                }
                None => (None, None),
            };
            #[cfg(not(feature = "diagnostics"))]
            let _ = view;
            #[cfg(feature = "diagnostics")]
            if let Some((written, seq_then, ended_then)) = swept
                && let before = picks.slot_get(index)
                && let Some(what) = Picks::unheard(before, view.is_some(), now.as_ref())
                && !written
            {
                let watches = [
                    before.map(|p| (p.watch, p.window)),
                    now.as_ref().map(|p| (p.watch, p.window)),
                ];
                let changed = crate::descriptor::stage::changes_in(seq, seq_then).is_none_or(|told| {
                    let told = JoinedChanges::new(told);
                    watches.iter().flatten().any(|&(watch, window)| {
                        meets(&told.ranges, watch)
                            || (window
                                && !told.taken.is_empty()
                                && meets(&told.taken, crate::shadow::window_watch(watch)))
                    })
                });
                let released = crate::descriptor::ended_in(ended, ended_then).is_none_or(|gone| {
                    before.and_then(|p| p.entry).is_some_and(|entry| gone.contains(&entry))
                });
                if !changed && !released {
                    HEAP_SWEEP_FOUND[what].fetch_add(1, Ordering::Relaxed);
                    static SAID: AtomicU64 = AtomicU64::new(0);
                    if SAID.fetch_add(1, Ordering::Relaxed) < 32 {
                        const WHAT: [&str; 5] = [
                            "its view had ended",
                            "its memory has no copy any more",
                            "its memory has a copy where it had none",
                            "its memory has another copy",
                            "its view reads another range of the same copy",
                        ];
                        let text: String = view
                            .as_ref()
                            .map(|v| format!("{v:?}"))
                            .unwrap_or_default()
                            .chars()
                            .take(200)
                            .collect();
                        tracing::warn!(
                            slot = index,
                            found = WHAT[what],
                            watched = ?before.map(|p| format!("{:#x}..{:#x}", p.watch.0, p.watch.1)),
                            entry = ?before.and_then(|p| p.entry),
                            view = %text,
                            "buffer views picked by index: the sweep found a slot changed that no event had named (the \
                             first 32 are said)"
                        );
                    }
                }
            }
            picks.replace(index, now);
        }
    }
    let t_mirror = started.elapsed();
    let views = picks.views;
    let spans = picks.cached_spans();
    let retired = picks.take_retired();
    drop(kept);
    if let Some(retired) = retired {
        crate::host::reap_now(0, retired);
    }
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    let seen = LOGGED.load(Ordering::Relaxed);
    if u64::from(views) > seen + seen / 2 {
        LOGGED.store(u64::from(views), Ordering::Relaxed);
        let bytes: u64 = if u64::from(views) > 0 { spans.total_bytes } else { 0 };
        tracing::debug!(
            frame,
            slots = slots.len(),
            views,
            copies = spans.all.len(),
            mb = bytes >> 20,
            ms = started.elapsed().as_millis(),
            "buffer views picked by index: those of the heap made ready"
        );
    }
    (spans, slots.len(), started, t_collect, t_pool, t_mirror, all)
}

/// Threshold separating bucket-indexed small watched ranges (`<= 4 MiB`,
/// spanning at most 2 buckets of `SMALL_WATCH_MAX` bytes for O(1) swap-remove)
/// from rare large watched ranges (`> 4 MiB`, linear scan).
const SMALL_WATCH_SHIFT: u32 = 22;
const SMALL_WATCH_MAX: u64 = 1 << SMALL_WATCH_SHIFT;

#[inline]
fn small_watch_buckets(watch: (u64, u64)) -> Option<(u64, Option<u64>)> {
    let (start, end) = watch;
    if end.saturating_sub(start) > SMALL_WATCH_MAX {
        return None;
    }
    let b0 = start >> SMALL_WATCH_SHIFT;
    let b1 = if end > start { (end - 1) >> SMALL_WATCH_SHIFT } else { b0 };
    debug_assert!(b1 == b0 || b1 == b0 + 1);
    Some((b0, (b1 != b0).then_some(b1)))
}

const PICKS_PAGE_BITS: u32 = 9;
const PICKS_PAGE: usize = 1 << PICKS_PAGE_BITS;
const PICKS_PAGE_MASK: usize = PICKS_PAGE - 1;

/// Per-slot record stored inside `Picks::slots` alongside intrusive O(1)
/// swap-remove indices into `by_entry` and `by_watch_small`/`by_watch_large`.
struct PickedSlot {
    picked: Picked,
    entry_pos: u32,
    watch_pos: [u32; 2],
}

/// Compact slot list for `Picks::by_entry`: inline for the 99% single-slot case
/// (zero heap allocations) with O(1) intrusive `swap_remove` for shared entries
/// instead of O(N) linear `Vec` scans.
enum EntrySlots {
    One(u32),
    Many(Vec<u32>),
}

impl EntrySlots {
    #[inline]
    fn push(&mut self, slot: u32) -> u32 {
        match self {
            Self::One(existing) => {
                let first = *existing;
                debug_assert_ne!(first, slot);
                *self = Self::Many(vec![first, slot]);
                1
            }
            Self::Many(list) => {
                let pos = list.len() as u32;
                list.push(slot);
                pos
            }
        }
    }

    #[inline]
    fn extend_into(&self, out: &mut Vec<u32>) {
        match self {
            Self::One(s) => out.push(*s),
            Self::Many(list) => out.extend_from_slice(list),
        }
    }

    #[cfg(test)]
    fn contains(&self, slot: u32) -> bool {
        match self {
            Self::One(s) => *s == slot,
            Self::Many(list) => list.contains(&slot),
        }
    }
}

/// The pass's slots of one host heap, with what names the ones to look at
/// again: a release by the entry of the view it ends, a change of host
/// copies by the memory it is told for.
#[derive(Default)]
struct Picks {
    passes: u64,
    /// The counts of copy changes (`descriptor::stage::seq`) and of ended
    /// views (`descriptor::ended_count`) the last pass began at.
    seq: u64,
    ended: u64,
    /// Where the sweep's next share begins.
    #[cfg(feature = "diagnostics")]
    cursor: u32,
    /// Two-level paged slot table (`512` slots / ~32 KiB per allocated page):
    /// O(1) direct indexing without paying 30+ MB for sparse high descriptor indices.
    slots: Vec<Option<Box<[Option<PickedSlot>]>>>,
    /// View-table entry -> descriptor slots naming that entry (O(1) hash map
    /// with intrusive `swap_remove` indices stored in `PickedSlot::entry_pos`).
    by_entry: crate::host::FastMap<u32, EntrySlots>,
    /// Small watched ranges (`len <= SMALL_WATCH_MAX`) bucketed by
    /// `addr >> SMALL_WATCH_SHIFT` (`4 MiB`), each spanning at most 2 buckets
    /// with intrusive O(1) `swap_remove` (replaces 85k-node `BTreeSet`).
    by_watch_small: crate::host::FastMap<u64, Vec<(u64, u64, u32)>>,
    /// Rare watched ranges larger than `SMALL_WATCH_MAX` with intrusive O(1) `swap_remove`.
    by_watch_large: crate::host::FastMap<(u64, u64), Vec<u32>>,
    /// Loose-window slots (`window == true`) whose backing can move on adjacent
    /// taken-buffer changes outside their exact watch (`#6873`).
    by_window: crate::host::FastMap<u32, (u64, u64)>,
    /// Contested or transient-alias slots to retry on the next pass (`#6873`).
    retry: Vec<u32>,
    /// Mixed GPU/CPU gathered shadows currently referenced by the heap (`W9C-6`).
    gathers: std::sync::Arc<[std::sync::Arc<crate::shadow::Shadow>]>,
    /// Per host copy that slots' views read: dense `Vec<Span>` indexed by
    /// `span_index` (`shadow_ptr -> vec index`) with a 1-entry MRU cache
    /// (`last_span = (shadow_ptr, vec_index)`) so contiguous descriptor slots
    /// referencing the same shadow skip repeated `FastMap` probes (`17F-2`).
    spans: Vec<Span>,
    span_index: crate::host::FastMap<usize, usize>,
    last_span: (usize, usize),
    /// Cached pre-partitioned snapshot of `spans` (rebuilt only when `spans` mutates).
    spans_cache: Option<std::sync::Arc<crate::host::HeapPassSpans>>,
    /// Deferred invalidation flag so multi-slot `picks.replace` batches drop/rebuild
    /// `spans_cache` at most once per `heap_pass` instead of per slot.
    spans_dirty: bool,
    /// Invalidated last-ref `HeapPassSpans` snapshots deferred to `larp-reaper`
    /// at the end of `heap_pass` so dropping ~6,100 `Arc<Shadow>` refs and their
    /// COM resources never stalls the submit thread inside `picks.replace`.
    retired_caches: Vec<std::sync::Arc<crate::host::HeapPassSpans>>,
    /// Last-ref `Arc<Shadow>` instances removed during `picks.replace`, deferred
    /// to `larp-reaper` at the end of `heap_pass`.
    retired_shadows: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    /// Reusable scratch buffer for parallel `HeapMirrorPool` outputs.
    results_scratch: Vec<SlotMirror>,
    /// The slots whose view reads a copy.
    views: u32,
}

/// Monotonic frame gate + mutex serializing `heap_pass` across concurrent
/// recording threads. Publishes the completed stamp (`frame.saturating_add(1)`)
/// with `Release` only after all descriptor mirroring and `heap_pass_refresh`
/// recording complete (`finish`), so concurrent threads never observe a half-done
/// pass or regress the gate on out-of-order frames.
struct HeapPass<'a> {
    completed: &'a AtomicU64,
    stamp: u64,
    _lock: std::sync::MutexGuard<'a, ()>,
}

impl<'a> HeapPass<'a> {
    fn begin(completed: &'a AtomicU64, lock: &'a std::sync::Mutex<()>, frame: u64) -> Option<Self> {
        let stamp = frame.saturating_add(1);
        if completed.load(Ordering::Acquire) >= stamp {
            return None;
        }
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        (completed.load(Ordering::Relaxed) < stamp).then_some(Self { completed, stamp, _lock: guard })
    }

    fn finish(self) {
        self.completed.store(self.stamp, Ordering::Release);
    }
}

thread_local! {
    static DEFER_HEAP_PASS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Marks the current thread as running a critical-path phase (lighting / RT BVH)
/// so synchronous fallback heap sweeps defer to a non-critical worker (`15-larpception`).
pub fn set_defer_heap_pass(defer: bool) {
    DEFER_HEAP_PASS.with(|d| d.set(defer));
}

#[inline]
fn picked_eq(a: &Picked, b: &Picked) -> bool {
    a.window == b.window
        && a.entry == b.entry
        && a.watch == b.watch
        && match (&a.copy, &b.copy) {
            (None, None) => true,
            (Some((sa, fa, ta)), Some((sb, fb, tb))) => {
                fa == fb && ta == tb && std::sync::Arc::ptr_eq(sa, sb)
            }
            _ => false,
        }
}

/// Flat sorted `Vec<(u64, u32)>` threshold before promoting [`SpanEnds::Small`]
/// to dual `BTreeMap`s (`Multi`): keeps almost all multi-view shadow buffers in
/// contiguous L1-friendly memory instead of allocating `BTreeMap` nodes per slot.
const SPAN_SMALL_MAX: usize = 32;

#[inline]
fn span_vec_inc(v: &mut Vec<(u64, u32)>, key: u64) {
    match v.binary_search_by_key(&key, |&(k, _)| k) {
        Ok(i) => v[i].1 += 1,
        Err(i) => v.insert(i, (key, 1)),
    }
}

#[inline]
fn span_vec_dec(v: &mut Vec<(u64, u32)>, key: u64) -> bool {
    if let Ok(i) = v.binary_search_by_key(&key, |&(k, _)| k) {
        v[i].1 -= 1;
        if v[i].1 == 0 {
            v.remove(i);
            return true;
        }
    }
    false
}

/// Start/end range multiset for one [`Span`]:
/// - `CountOnly(u32)` for `shadow.only_held()` copies (fed graphics heap, streamed
///   pieces, uploaded bufobjs, taken wcheap buffers — ~85–95% of all heap slots!)
///   whose per-view `(from, to)` endpoints are never read by `cached_spans()`,
///   eliminating 4 cold 60k-node `BTreeMap` lookups per streaming slot!
/// - `Single` inline for mirrored copies sharing one `(from, to)` range,
/// - `Small` flat sorted `Vec` up to [`SPAN_SMALL_MAX`] endpoints,
/// - `Multi` dual `BTreeMap`s only for high-cardinality mirrored buffers.
enum SpanEnds {
    CountOnly(u32),
    Single {
        from: u64,
        to: u64,
        count: u32,
    },
    Small {
        min_from: u64,
        max_to: u64,
        from: Vec<(u64, u32)>,
        to: Vec<(u64, u32)>,
    },
    Multi {
        min_from: u64,
        max_to: u64,
        from: std::collections::BTreeMap<u64, u32>,
        to: std::collections::BTreeMap<u64, u32>,
    },
}

impl SpanEnds {
    #[cfg(test)]
    #[inline]
    fn new(from: u64, to: u64) -> Self {
        Self::Single { from, to, count: 1 }
    }

    #[inline]
    fn new_for_shadow(shadow: &crate::shadow::Shadow, from: u64, to: u64) -> Self {
        if shadow.only_held() {
            Self::CountOnly(1)
        } else {
            Self::Single { from, to, count: 1 }
        }
    }

    #[inline]
    fn bounds(&self) -> Option<(u64, u64)> {
        match self {
            Self::CountOnly(n) => (*n > 0).then_some((0, 0)),
            Self::Single { from, to, count } => (*count > 0).then_some((*from, *to)),
            Self::Small { min_from, max_to, from, .. } => (!from.is_empty()).then_some((*min_from, *max_to)),
            Self::Multi { min_from, max_to, from, .. } => (!from.is_empty()).then_some((*min_from, *max_to)),
        }
    }

    /// Inserts `(f, t)`. Returns `true` if the overall `(min_from, max_to)` changed.
    fn insert(&mut self, f: u64, t: u64) -> bool {
        match self {
            Self::CountOnly(n) => {
                *n += 1;
                false
            }
            Self::Single { from, to, count } => {
                if f == *from && t == *to {
                    *count += 1;
                    return false;
                }
                let (old_from, old_to, old_count) = (*from, *to, *count);
                let mut from_v = Vec::with_capacity(4);
                from_v.push((old_from, old_count));
                span_vec_inc(&mut from_v, f);
                let mut to_v = Vec::with_capacity(4);
                to_v.push((old_to, old_count));
                span_vec_inc(&mut to_v, t);
                let new_min = old_from.min(f);
                let new_max = old_to.max(t);
                *self = Self::Small {
                    min_from: new_min,
                    max_to: new_max,
                    from: from_v,
                    to: to_v,
                };
                new_min != old_from || new_max != old_to
            }
            Self::Small { min_from, max_to, from, to } => {
                span_vec_inc(from, f);
                span_vec_inc(to, t);
                let mut changed = false;
                if f < *min_from {
                    *min_from = f;
                    changed = true;
                }
                if t > *max_to {
                    *max_to = t;
                    changed = true;
                }
                if from.len() > SPAN_SMALL_MAX || to.len() > SPAN_SMALL_MAX {
                    let from_map: std::collections::BTreeMap<u64, u32> = from.drain(..).collect();
                    let to_map: std::collections::BTreeMap<u64, u32> = to.drain(..).collect();
                    let (mf, mt) = (*min_from, *max_to);
                    *self = Self::Multi {
                        min_from: mf,
                        max_to: mt,
                        from: from_map,
                        to: to_map,
                    };
                }
                changed
            }
            Self::Multi { min_from, max_to, from, to } => {
                *from.entry(f).or_default() += 1;
                *to.entry(t).or_default() += 1;
                let mut changed = false;
                if f < *min_from {
                    *min_from = f;
                    changed = true;
                }
                if t > *max_to {
                    *max_to = t;
                    changed = true;
                }
                changed
            }
        }
    }

    /// Removes one occurrence of `(f, t)`. Returns `(is_empty, bounds_changed)`.
    fn remove(&mut self, f: u64, t: u64) -> (bool, bool) {
        match self {
            Self::CountOnly(n) => {
                *n = n.saturating_sub(1);
                let empty = *n == 0;
                (empty, empty)
            }
            Self::Single { from, to, count } => {
                if f == *from && t == *to && *count > 0 {
                    *count -= 1;
                    if *count == 0 {
                        return (true, true);
                    }
                }
                (false, false)
            }
            Self::Small { min_from, max_to, from, to } => {
                let removed_from = span_vec_dec(from, f);
                let removed_to = span_vec_dec(to, t);
                if from.is_empty() {
                    return (true, true);
                }
                let mut changed = false;
                if removed_from && f == *min_from {
                    *min_from = from[0].0;
                    changed = true;
                }
                if removed_to && t == *max_to {
                    *max_to = to[to.len() - 1].0;
                    changed = true;
                }
                if from.len() == 1 && to.len() == 1 {
                    let (sf, cnt) = from[0];
                    let (st, _) = to[0];
                    *self = Self::Single { from: sf, to: st, count: cnt };
                }
                (false, changed)
            }
            Self::Multi { min_from, max_to, from, to } => {
                let mut removed_from_key = false;
                if let std::collections::btree_map::Entry::Occupied(mut o) = from.entry(f) {
                    let n = o.get_mut();
                    *n -= 1;
                    if *n == 0 {
                        o.remove();
                        removed_from_key = true;
                    }
                }
                let mut removed_to_key = false;
                if let std::collections::btree_map::Entry::Occupied(mut o) = to.entry(t) {
                    let n = o.get_mut();
                    *n -= 1;
                    if *n == 0 {
                        o.remove();
                        removed_to_key = true;
                    }
                }
                if from.is_empty() {
                    return (true, true);
                }
                let mut changed = false;
                if removed_from_key && f == *min_from {
                    if let Some((&k, _)) = from.first_key_value() {
                        *min_from = k;
                        changed = true;
                    }
                }
                if removed_to_key && t == *max_to {
                    if let Some((&k, _)) = to.last_key_value() {
                        *max_to = k;
                        changed = true;
                    }
                }
                if from.len() == 1 && to.len() == 1 {
                    let (&sf, &cnt) = from.first_key_value().unwrap();
                    let (&st, _) = to.first_key_value().unwrap();
                    *self = Self::Single { from: sf, to: st, count: cnt };
                }
                (false, changed)
            }
        }
    }

    /// Replaces one occurrence of `(old_f, old_t)` with `(new_f, new_t)` in place.
    /// Returns `true` if `(min_from, max_to)` changed.
    fn replace_range(&mut self, old_f: u64, old_t: u64, new_f: u64, new_t: u64) -> bool {
        if matches!(self, Self::CountOnly(_)) || (old_f == new_f && old_t == new_t) {
            return false;
        }
        if let Self::Single { from, to, count } = self {
            if *count == 1 && *from == old_f && *to == old_t {
                *from = new_f;
                *to = new_t;
                return true;
            }
        }
        let ins_changed = self.insert(new_f, new_t);
        let (_, rem_changed) = self.remove(old_f, old_t);
        ins_changed || rem_changed
    }
}

/// The views of [`Picks`]' slots that read one host copy: where they begin
/// and end in title memory, each with the number of views there. The span
/// they cover is from the lowest beginning to the highest end.
struct Span {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    ends: SpanEnds,
}

type RetiredPicks = (
    Vec<std::sync::Arc<crate::host::HeapPassSpans>>,
    Vec<std::sync::Arc<crate::shadow::Shadow>>,
);

impl Picks {
    #[inline]
    fn slot_get(&self, slot: u32) -> Option<&Picked> {
        let idx = slot as usize;
        self.slots
            .get(idx >> PICKS_PAGE_BITS)?
            .as_deref()?
            .get(idx & PICKS_PAGE_MASK)?
            .as_ref()
            .map(|s| &s.picked)
    }

    #[inline]
    fn slot_cell_mut(&mut self, slot: u32) -> Option<&mut Option<PickedSlot>> {
        let idx = slot as usize;
        self.slots
            .get_mut(idx >> PICKS_PAGE_BITS)?
            .as_deref_mut()?
            .get_mut(idx & PICKS_PAGE_MASK)
    }

    #[inline]
    fn slot_entry_mut(&mut self, slot: u32) -> Option<&mut PickedSlot> {
        self.slot_cell_mut(slot)?.as_mut()
    }

    #[inline]
    fn slot_cell_or_alloc(&mut self, slot: u32) -> &mut Option<PickedSlot> {
        let idx = slot as usize;
        let page = idx >> PICKS_PAGE_BITS;
        if page >= self.slots.len() {
            self.slots.resize_with(page + 1, || None);
        }
        let slice = self.slots[page].get_or_insert_with(|| {
            std::iter::repeat_with(|| None)
                .take(PICKS_PAGE)
                .collect::<Vec<_>>()
                .into_boxed_slice()
        });
        &mut slice[idx & PICKS_PAGE_MASK]
    }

    #[inline]
    fn invalidate_spans_cache(&mut self) {
        self.spans_dirty = true;
    }

    #[inline]
    fn flush_dirty_spans_cache(&mut self) {
        if self.spans_dirty {
            self.spans_dirty = false;
            if let Some(old) = self.spans_cache.take()
                && std::sync::Arc::strong_count(&old) == 1
            {
                self.retired_caches.push(old);
            }
        }
    }

    #[inline]
    fn retire_shadow(&mut self, shadow: std::sync::Arc<crate::shadow::Shadow>) {
        if std::sync::Arc::strong_count(&shadow) == 1 {
            self.retired_shadows.push(shadow);
        }
    }

    fn take_retired(&mut self) -> Option<RetiredPicks> {
        self.flush_dirty_spans_cache();
        if self.retired_caches.is_empty() && self.retired_shadows.is_empty() {
            return None;
        }
        Some((
            std::mem::take(&mut self.retired_caches),
            std::mem::take(&mut self.retired_shadows),
        ))
    }

    #[inline]
    fn insert_entry(&mut self, entry: u32, slot: u32) -> u32 {
        match self.by_entry.entry(entry) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(EntrySlots::One(slot));
                0
            }
            std::collections::hash_map::Entry::Occupied(mut o) => o.get_mut().push(slot),
        }
    }

    #[inline]
    fn remove_entry(&mut self, entry: u32, slot: u32, pos: u32) {
        let moved = if let std::collections::hash_map::Entry::Occupied(mut o) = self.by_entry.entry(entry) {
            match o.get_mut() {
                EntrySlots::One(existing) => {
                    debug_assert_eq!(*existing, slot);
                    o.remove();
                    None
                }
                EntrySlots::Many(list) => {
                    let idx = pos as usize;
                    debug_assert!(idx < list.len() && list[idx] == slot);
                    list.swap_remove(idx);
                    let moved = list.get(idx).copied();
                    if list.len() == 1 {
                        let only = list[0];
                        *o.get_mut() = EntrySlots::One(only);
                    } else if list.is_empty() {
                        o.remove();
                    }
                    moved
                }
            }
        } else {
            None
        };
        if let Some(moved_slot) = moved
            && let Some(cell) = self.slot_entry_mut(moved_slot)
        {
            cell.entry_pos = pos;
        }
    }

    #[inline]
    fn insert_watch(&mut self, slot: u32, watch: (u64, u64)) -> [u32; 2] {
        if let Some((b0, b1)) = small_watch_buckets(watch) {
            let bucket0 = self.by_watch_small.entry(b0).or_default();
            let pos0 = bucket0.len() as u32;
            bucket0.push((watch.0, watch.1, slot));
            let pos1 = if let Some(b1) = b1 {
                let bucket1 = self.by_watch_small.entry(b1).or_default();
                let pos = bucket1.len() as u32;
                bucket1.push((watch.0, watch.1, slot));
                pos
            } else {
                u32::MAX
            };
            [pos0, pos1]
        } else {
            let list = self.by_watch_large.entry(watch).or_default();
            let pos0 = list.len() as u32;
            list.push(slot);
            [pos0, u32::MAX]
        }
    }

    #[inline]
    fn remove_from_watch_bucket(&mut self, b: u64, pos: u32, slot: u32) {
        let moved = if let std::collections::hash_map::Entry::Occupied(mut o) = self.by_watch_small.entry(b) {
            let bucket = o.get_mut();
            let idx = pos as usize;
            debug_assert!(idx < bucket.len() && bucket[idx].2 == slot);
            bucket.swap_remove(idx);
            let moved = bucket.get(idx).map(|&(_, _, s)| s);
            if bucket.is_empty() {
                o.remove();
            }
            moved
        } else {
            None
        };
        if let Some(moved_slot) = moved
            && let Some(cell) = self.slot_entry_mut(moved_slot)
        {
            let moved_b0 = cell.picked.watch.0 >> SMALL_WATCH_SHIFT;
            if moved_b0 == b {
                cell.watch_pos[0] = pos;
            } else {
                cell.watch_pos[1] = pos;
            }
        }
    }

    #[inline]
    fn remove_watch(&mut self, slot: u32, watch: (u64, u64), watch_pos: [u32; 2]) {
        if let Some((b0, b1)) = small_watch_buckets(watch) {
            self.remove_from_watch_bucket(b0, watch_pos[0], slot);
            if let Some(b1) = b1 {
                self.remove_from_watch_bucket(b1, watch_pos[1], slot);
            }
        } else {
            let pos = watch_pos[0];
            let moved = if let std::collections::hash_map::Entry::Occupied(mut o) = self.by_watch_large.entry(watch) {
                let list = o.get_mut();
                let idx = pos as usize;
                debug_assert!(idx < list.len() && list[idx] == slot);
                list.swap_remove(idx);
                let moved = list.get(idx).copied();
                if list.is_empty() {
                    o.remove();
                }
                moved
            } else {
                None
            };
            if let Some(moved_slot) = moved
                && let Some(cell) = self.slot_entry_mut(moved_slot)
            {
                cell.watch_pos[0] = pos;
            }
        }
    }

    /// Replaces `slot`'s picked record, skipping all index mutations and
    /// `spans_cache` invalidation when the new record is identical to the old,
    /// and avoiding redundant `entry`/`watch` remove+insert when unchanged.
    fn replace(&mut self, slot: u32, next: Option<Picked>) {
        match (self.slot_get(slot), &next) {
            (None, None) => return,
            (Some(old), Some(new)) if picked_eq(old, new) => return,
            (Some(_), Some(_)) => {
                let new = next.unwrap();
                let cell = self.slot_entry_mut(slot).unwrap();
                let was_entry_pos = cell.entry_pos;
                let was_watch_pos = cell.watch_pos;
                let was = std::mem::replace(&mut cell.picked, new);
                let cur = &cell.picked;
                let cur_entry = cur.entry;
                let cur_watch = cur.watch;
                let cur_window = cur.window;
                let same_copy = match (&was.copy, &cur.copy) {
                    (None, None) => true,
                    (Some((sa, fa, ta)), Some((sb, fb, tb))) => {
                        fa == fb && ta == tb && std::sync::Arc::ptr_eq(sa, sb)
                    }
                    _ => false,
                };
                let same_shadow_range = if !same_copy {
                    match (&was.copy, &cur.copy) {
                        (Some((sa, fa, ta)), Some((sb, fb, tb))) if std::sync::Arc::ptr_eq(sa, sb) => {
                            // For `only_held()` shadows (`SpanEnds::CountOnly`), endpoint changes
                            // do not change the span count or cached spans at all.
                            Some((!sa.only_held(), std::sync::Arc::as_ptr(sa) as usize, *fa, *ta, *fb, *tb))
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                let new_copy = if !same_copy && same_shadow_range.is_none() {
                    cur.copy.as_ref().map(|(s, f, t)| (s.clone(), *f, *t))
                } else {
                    None
                };
                if was.entry != cur_entry {
                    if let Some(entry) = was.entry {
                        self.remove_entry(entry, slot, was_entry_pos);
                    }
                    let new_entry_pos = cur_entry.map_or(0, |entry| self.insert_entry(entry, slot));
                    self.slot_entry_mut(slot).unwrap().entry_pos = new_entry_pos;
                }
                if was.watch != cur_watch {
                    // Fast path: when both old and new watches lie in the same single 4 MiB
                    // bucket, update the bucket entry in place (avoids `swap_remove` and the
                    // random DRAM miss chasing `moved_slot`).
                    let updated_in_place = if let (Some((ob0, None)), Some((nb0, None))) =
                        (small_watch_buckets(was.watch), small_watch_buckets(cur_watch))
                        && ob0 == nb0
                        && let Some(bucket) = self.by_watch_small.get_mut(&ob0)
                        && let Some(entry) = bucket.get_mut(was_watch_pos[0] as usize)
                    {
                        debug_assert_eq!(entry.2, slot);
                        entry.0 = cur_watch.0;
                        entry.1 = cur_watch.1;
                        true
                    } else {
                        false
                    };
                    if !updated_in_place {
                        self.remove_watch(slot, was.watch, was_watch_pos);
                        let new_watch_pos = self.insert_watch(slot, cur_watch);
                        self.slot_entry_mut(slot).unwrap().watch_pos = new_watch_pos;
                    }
                }
                if was.window != cur_window || (cur_window && was.watch != cur_watch) {
                    if cur_window {
                        self.by_window.insert(slot, cur_watch);
                    } else {
                        self.by_window.remove(&slot);
                    }
                }
                if let Some((needs_update, key, old_f, old_t, new_f, new_t)) = same_shadow_range {
                    if needs_update {
                        let idx = if self.last_span.0 == key {
                            Some(self.last_span.1)
                        } else {
                            self.span_index.get(&key).copied()
                        };
                        if let Some(idx) = idx {
                            self.last_span = (key, idx);
                            if self.spans[idx].ends.replace_range(old_f, old_t, new_f, new_t) {
                                self.invalidate_spans_cache();
                            }
                        }
                    }
                } else if !same_copy {
                    if let Some((shadow, from, to)) = was.copy {
                        self.remove_span(&shadow, from, to);
                        self.retire_shadow(shadow);
                    }
                    if let Some((shadow, from, to)) = new_copy {
                        self.insert_span(&shadow, from, to);
                    }
                }
                return;
            }
            _ => {}
        }
        if let Some(was) = self.take(slot)
            && let Some((shadow, _, _)) = was.copy
        {
            self.retire_shadow(shadow);
        }
        if let Some(new) = next {
            self.put(slot, new);
        }
    }

    fn remove_span(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, from: u64, to: u64) {
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        let idx = if self.last_span.0 == key {
            Some(self.last_span.1)
        } else {
            self.span_index.get(&key).copied()
        };
        if let Some(idx) = idx {
            let (is_empty, bounds_changed) = self.spans[idx].ends.remove(from, to);
            if is_empty {
                self.span_index.remove(&key);
                let removed = self.spans.swap_remove(idx);
                if idx < self.spans.len() {
                    let moved_key = std::sync::Arc::as_ptr(&self.spans[idx].shadow) as usize;
                    if let Some(entry) = self.span_index.get_mut(&moved_key) {
                        *entry = idx;
                    }
                    if self.last_span.0 == moved_key {
                        self.last_span.1 = idx;
                    }
                }
                if self.last_span.0 == key {
                    self.last_span = (0, 0);
                }
                self.retire_shadow(removed.shadow);
                self.invalidate_spans_cache();
            } else {
                self.last_span = (key, idx);
                if bounds_changed {
                    self.invalidate_spans_cache();
                }
            }
            self.views -= 1;
        }
    }

    fn insert_span(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, from: u64, to: u64) {
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        if self.last_span.0 == key
            && let Some(span) = self.spans.get_mut(self.last_span.1)
        {
            debug_assert_eq!(std::sync::Arc::as_ptr(&span.shadow) as usize, key);
            if span.ends.insert(from, to) {
                self.invalidate_spans_cache();
            }
            self.views += 1;
            return;
        }
        let (idx, bounds_changed) = match self.span_index.entry(key) {
            std::collections::hash_map::Entry::Vacant(v) => {
                let idx = self.spans.len();
                v.insert(idx);
                self.spans.push(Span {
                    shadow: shadow.clone(),
                    ends: SpanEnds::new_for_shadow(shadow, from, to),
                });
                (idx, true)
            }
            std::collections::hash_map::Entry::Occupied(o) => {
                let idx = *o.get();
                let changed = self.spans[idx].ends.insert(from, to);
                (idx, changed)
            }
        };
        self.last_span = (key, idx);
        if bounds_changed {
            self.invalidate_spans_cache();
        }
        self.views += 1;
    }

    fn take(&mut self, slot: u32) -> Option<Picked> {
        let was = self.slot_cell_mut(slot)?.take()?;
        if let Some(entry) = was.picked.entry {
            self.remove_entry(entry, slot, was.entry_pos);
        }
        if let Some((shadow, from, to)) = &was.picked.copy {
            self.remove_span(shadow, *from, *to);
        }
        self.remove_watch(slot, was.picked.watch, was.watch_pos);
        if was.picked.window {
            self.by_window.remove(&slot);
        }
        Some(was.picked)
    }

    fn put(&mut self, slot: u32, picked: Picked) {
        let entry_pos = picked.entry.map_or(0, |entry| self.insert_entry(entry, slot));
        if let Some((shadow, from, to)) = &picked.copy {
            self.insert_span(shadow, *from, *to);
        }
        let watch_pos = self.insert_watch(slot, picked.watch);
        if picked.window {
            self.by_window.insert(slot, picked.watch);
        }
        *self.slot_cell_or_alloc(slot) = Some(PickedSlot { picked, entry_pos, watch_pos });
    }

    /// An untouched placed view over GPU-owned memory keeps its watch for the next
    /// change or release, but no copy for the heap pass to refresh (`#5071`).
    fn defer_taken(
        &mut self,
        slot: u32,
        written: bool,
        touches_taken: impl FnOnce(u64, u64) -> bool,
        has_registered: impl FnOnce(u64, u64) -> bool,
        live_table_placed: impl FnOnce() -> bool,
    ) -> bool {
        let Some(pick) = self.slot_get(slot) else { return false };
        let (watch, window, entry, has_copy) = (pick.watch, pick.window, pick.entry, pick.copy.is_some());
        let (from, to) = watch;
        if !should_skip_stale_taken_slot(written, watch, || touches_taken(from, to), || has_registered(from, to)) {
            return false;
        }
        // Large placed addresses can require a table entry. An ended entry or a
        // resource-backed view must still go through the ordinary mirror path.
        if entry.is_some() && !live_table_placed() {
            return false;
        }
        if has_copy {
            self.replace(slot, Some(Picked { window, copy: None, watch, entry }));
        }
        true
    }

    fn name_changed(&self, slots: &mut Vec<u32>, changes: crate::descriptor::stage::Changes) {
        if changes.ranges.is_empty() && changes.taken.is_empty() {
            return;
        }
        let changes = JoinedChanges::new(changes);
        if !changes.ranges.is_empty() {
            self.extend_matching_watches(&changes.ranges, slots);
        }
        if !changes.taken.is_empty() && !self.by_window.is_empty() {
            for (&slot, &watch) in &self.by_window {
                if meets(&changes.taken, crate::shadow::window_watch(watch)) {
                    slots.push(slot);
                }
            }
        }
    }

    fn extend_matching_watches(&self, changes: &[(u64, u64)], out: &mut Vec<u32>) {
        if changes.is_empty() {
            return;
        }
        // Scan each touched 4 MiB bucket AT MOST ONCE even when `changes`
        // contains hundreds of small sub-ranges inside the same hot heap bucket.
        if !self.by_watch_small.is_empty() {
            let mut spanned_buckets = 0u64;
            for &(c_start, c_end) in changes {
                if c_end > c_start {
                    let b_lo = c_start >> SMALL_WATCH_SHIFT;
                    let b_hi = (c_end - 1) >> SMALL_WATCH_SHIFT;
                    spanned_buckets = spanned_buckets.saturating_add(b_hi - b_lo + 1);
                }
            }
            if spanned_buckets <= self.by_watch_small.len() as u64 {
                let mut last_bucket = u64::MAX;
                for (idx, &(c_start, c_end)) in changes.iter().enumerate() {
                    if c_end <= c_start {
                        continue;
                    }
                    let b_lo = c_start >> SMALL_WATCH_SHIFT;
                    let b_hi = (c_end - 1) >> SMALL_WATCH_SHIFT;
                    let start_b = if last_bucket == u64::MAX {
                        b_lo
                    } else {
                        b_lo.max(last_bucket.saturating_add(1))
                    };
                    if start_b > b_hi {
                        continue;
                    }
                    for b in start_b..=b_hi {
                        last_bucket = b;
                        if let Some(bucket) = self.by_watch_small.get(&b) {
                            let b_start = b << SMALL_WATCH_SHIFT;
                            let b_end = b.saturating_add(1).saturating_mul(SMALL_WATCH_MAX);
                            let mut end_idx = idx + 1;
                            while end_idx < changes.len() && changes[end_idx].0 < b_end {
                                end_idx += 1;
                            }
                            let sub = &changes[idx..end_idx];
                            if sub.len() == 1 {
                                let (cs, ce) = sub[0];
                                for &(w_start, w_end, slot) in bucket {
                                    if w_end > cs
                                        && w_start < ce
                                        && (w_start >= b_start || !meets(changes, (w_start, b_start)))
                                    {
                                        out.push(slot);
                                    }
                                }
                            } else {
                                for &(w_start, w_end, slot) in bucket {
                                    if meets(sub, (w_start, w_end))
                                        && (w_start >= b_start || !meets(changes, (w_start, b_start)))
                                    {
                                        out.push(slot);
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                for (&b, bucket) in &self.by_watch_small {
                    let b_start = b << SMALL_WATCH_SHIFT;
                    let b_end = b.saturating_add(1).saturating_mul(SMALL_WATCH_MAX);
                    if !meets(changes, (b_start, b_end)) {
                        continue;
                    }
                    for &(w_start, w_end, slot) in bucket {
                        if meets(changes, (w_start, w_end))
                            && (w_start >= b_start || !meets(changes, (w_start, b_start)))
                        {
                            out.push(slot);
                        }
                    }
                }
            }
        }
        for (&watch, at) in &self.by_watch_large {
            if meets(changes, watch) {
                out.extend_from_slice(at);
            }
        }
    }

    fn cached_spans(&mut self) -> std::sync::Arc<crate::host::HeapPassSpans> {
        self.flush_dirty_spans_cache();
        if let Some(cached) = &self.spans_cache {
            return cached.clone();
        }
        let n = self.spans.len();
        let mut all = Vec::with_capacity(n);
        let mut uploaded = Vec::new();
        let mut refresh = Vec::new();
        let mut only_held_ptrs = crate::host::FastSet::default();
        only_held_ptrs.reserve(n);
        #[cfg(feature = "diagnostics")]
        let mut all_ptrs = crate::host::FastSet::default();
        #[cfg(feature = "diagnostics")]
        all_ptrs.reserve(n);
        let mut direct_bufobjs = Vec::new();
        let mut slab_buffers = crate::host::FastSet::default();
        let mut total_bytes = 0u64;
        for span in &self.spans {
            let Some((from, to)) = span.ends.bounds() else {
                continue;
            };
            let shadow = &span.shadow;
            if shadow.is_slab() {
                slab_buffers.insert(shadow.buffer.as_raw() as usize);
            }
            total_bytes += if matches!(span.ends, SpanEnds::CountOnly(_)) {
                shadow.span().1
            } else {
                to.saturating_sub(from)
            };
            let ptr = std::sync::Arc::as_ptr(shadow) as usize;
            all.push(shadow.clone());
            #[cfg(feature = "diagnostics")]
            all_ptrs.insert(ptr);
            if shadow.only_held() {
                only_held_ptrs.insert(ptr);
                if shadow.has_direct() {
                    shadow.mark_in_heap_spans();
                    direct_bufobjs.push(shadow.clone());
                }
                if let Some(object) = shadow.uploaded_object() {
                    uploaded.push(object.clone());
                }
            } else {
                refresh.push((shadow.clone(), from, to));
            }
        }
        self.gathers = self
            .spans
            .iter()
            .filter(|s| s.shadow.gathered())
            .map(|s| s.shadow.clone())
            .collect();
        if !self.gathers.is_empty() {
            HAS_HEAP_GATHERS.store(true, Ordering::Relaxed);
        }
        let built = std::sync::Arc::new(crate::host::HeapPassSpans {
            all,
            uploaded,
            direct_bufobjs,
            refresh,
            only_held_ptrs,
            slab_buffers,
            #[cfg(feature = "diagnostics")]
            all_ptrs,
            total_bytes,
        });
        self.spans_cache = Some(built.clone());
        built
    }

    /// What a look at a slot no event named found changed, as an index of
    /// [`HEAP_SWEEP_FOUND`]: `before` and `now` what was kept of the slot
    /// and what is, `alive` whether its record names a view now.
    #[cfg(feature = "diagnostics")]
    fn unheard(before: Option<&Picked>, alive: bool, now: Option<&Picked>) -> Option<usize> {
        let had = before.and_then(|p| p.copy.as_ref());
        let has = now.and_then(|p| p.copy.as_ref());
        match (had, has) {
            (_, None) if before.is_some() && !alive => Some(0),
            (Some(_), None) => Some(1),
            (None, Some(_)) => Some(2),
            (Some(a), Some(b)) if !std::sync::Arc::ptr_eq(&a.0, &b.0) => Some(3),
            (Some(a), Some(b)) if (a.1, a.2) != (b.1, b.2) => Some(4),
            _ => None,
        }
    }
}

/// `ranges` in order, those that meet joined.
fn joined(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for (start, end) in ranges {
        match out.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => out.push((start, end)),
        }
    }
    out
}

/// Whether one of the ranges of [`joined`] meets `[start, end)`.
fn meets(joined: &[(u64, u64)], (start, end): (u64, u64)) -> bool {
    // The first that ends past `start`: they are apart, so in order by
    // their ends too.
    let k = joined.partition_point(|r| r.1 <= start);
    joined.get(k).is_some_and(|r| r.0 < end)
}
static DROPPED: AtomicU64 = AtomicU64::new(0);
/// Every draw, mesh dispatch and dispatch counted in [`DROPPED`] since the start, never
/// reset by [`take_dropped`] (drives the F9 `drops / misses` integrity row).
static DROPPED_TOTAL: AtomicU64 = AtomicU64::new(0);

#[inline]
fn note_dropped() {
    DROPPED.fetch_add(1, Ordering::Relaxed);
    DROPPED_TOTAL.fetch_add(1, Ordering::Relaxed);
}

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

/// Dispatches run on the host so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// The host address of a root constant buffer view: its buffer's host
/// copy, or for a constant buffer not 256-byte aligned there (the console
/// needs 16) a copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end).
///
/// `size`: what the engine's setter stored for the view (0: nothing).
fn root_view(list: &HostList, memo: &mut Memo, address: u64, size: u64) -> Option<u64> {
    // A root view at a null address: a buffer of zeros, what a null view
    // reads, and no copy of the memory from 0 on.
    if crate::shadow::in_null_page(address) {
        return crate::shadow::zeros();
    }
    let shadow = memo.find_ref(address, 1, Asker::RootCbv)?;
    let len = shadow.left(address).min(1 << 16);
    let gpu = shadow.gpu(address);
    // Who asks: with the engine's size, it is what the reader may read.
    let ask = if size != 0 { Ask::sized(Who::RootCbv, size) } else { Ask::sizeless(Who::RootCbv) };
    if gpu % 256 == 0 {
        shadow.refresh(list, address, len, ask);
        return Some(gpu);
    }
    // Memory the GPU owns, own-list written bytes, or taken buffers: from host
    // copy on the card where the list stands (`W9A-5`, `#101`).
    let card = if shadow.owned() {
        shadow.refresh(list, address, len, ask);
        let at = list.card_constants(shadow, address, len);
        if at.is_some() {
            crate::host::CARD_CONSTANTS[6].fetch_add(1, Ordering::Relaxed);
        } else {
            crate::regions::refused(crate::regions::Refused::Constants, address as usize, len as usize);
        }
        at
    } else if crate::host::fills_after::behind_writes_on()
        && let Some(own_shadow) = list.own_written_source(address, len)
    {
        own_shadow.refresh(list, address, len, ask);
        let at = list.card_constants(&own_shadow, address, len);
        if at.is_some() {
            crate::host::CARD_CONSTANTS[6].fetch_add(1, Ordering::Relaxed);
        }
        at
    } else if crate::host::fills_after::over_takes_on()
        && let Some(taken) = crate::shadow::taken_copy_for(address, len)
    {
        taken.refresh(list, address, len, ask);
        let at = list.card_constants(&taken, address, len);
        if at.is_some() {
            crate::host::CARD_CONSTANTS[6].fetch_add(1, Ordering::Relaxed);
        }
        at
    } else {
        None
    };
    constants_or_fill(list, address, len, crate::host::StepFrom::FillRoot, card, None, || list.scratch(len))
}

/// The user-data dword `USER_VIEW_BIAS` of the root view at `slot` of
/// `roots`: the bytes it begins past 16 in the host copy `memo` gives for
/// its address (`State::root_uav`, `State::root_srv`), or in a block
/// of `blocks` the list handed out (on 16 bytes in title memory and in the
/// list's upload memory alike).
/// shortcut: found again here, not taken from the list's slot.
fn view_bias(roots: &[Root], blocks: &[UploadBlock], slot: u8, memo: &mut Memo) -> u32 {
    let Some(&Root::View(address, _)) = roots.get(usize::from(slot)) else {
        return 0;
    };
    if blocks.iter().any(|b| b.start <= address && address - b.start < b.len) {
        return (address & 15) as u32;
    }
    memo.find_ref(address, 1, Asker::ViewBias)
        .map_or(0, |s| (s.offset(address) & 15) as u32)
}

fn view_bias_uncached(roots: &[Root], blocks: &[UploadBlock], slot: u8) -> u32 {
    let Some(&Root::View(address, _)) = roots.get(usize::from(slot)) else {
        return 0;
    };
    if blocks.iter().any(|b| b.start <= address && address - b.start < b.len) {
        return (address & 15) as u32;
    }
    crate::shadow::find(address, 1).map_or(0, |s| (s.offset(address) & 15) as u32)
}

/// Brings a root shader resource view at `address` in `shadow` up to date
/// for a draw: with a `size` from the engine's setter (`crate::rootsize`)
/// that many bytes, copied whole at submission with nothing asked of the
/// guards (`Shadow::refresh_exact`); without one `len` bytes from there,
/// as root views always were. Counted either way (diagnostics).
fn refresh_root_srv(list: &HostList, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: u64, size: u64, len: u64) {
    let left = shadow.left(address);
    if size != 0 {
        let len = size.min(left);
        #[cfg(feature = "diagnostics")]
        {
            crate::rootsize::used(false, address, size, len, left);
            crate::finals::view_bound(address as usize, len as usize);
        }
        shadow.refresh_exact(list, address, len, Ask::sized(Who::RootSrvSized, size));
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::rootsize::used(false, address, size, len, left);
    shadow.refresh(list, address, len, Ask::sizeless(Who::RootSrv));
}

/// The address a root view reads: `resolved` where the title's view came to in
/// a host copy, or with none a buffer of zeros (`02-larpcity #6324`).
#[inline]
fn root_source(resolved: Option<u64>, zeros: impl FnOnce() -> Option<u64>) -> Option<u64> {
    resolved.or_else(zeros)
}

/// Binds host address `gpu` as the root view of `kind` (`Arg::Srv` or
/// `Arg::Cbv`) at `param`, or with none the 64 KiB buffer of zeros
/// (`crate::shadow::zeros`). False if there is nothing to bind.
fn root_at(
    sent: &mut Sent,
    list: &HostList,
    kind: Arg,
    gpu: Option<u64>,
    param: u32,
    compute: bool,
) -> bool {
    let Some(gpu) = root_source(gpu, crate::shadow::zeros) else {
        return false;
    };
    // SAFETY: an open list; the address is in a buffer the list holds, or
    // in the buffer of zeros, which lives as long as the process.
    unsafe { sent.set(list, compute, param, kind, gpu) };
    true
}

/// The bytes of a vertex or index buffer view of `size` bytes that the host
/// copy ending `left` bytes past the view's address can back (`02-larpcity #6324`).
#[inline]
fn backed_view_size(size: u32, left: u64) -> u32 {
    u32::try_from(left).map_or(size, |left| size.min(left))
}

/// The size an index buffer view of `size` bytes is bound with, or `None` when
/// the copy has no bytes at its address (`02-larpcity #6324`).
#[inline]
fn index_view_size(size: u32, left: u64) -> Option<u32> {
    if left == 0 {
        return None;
    }
    Some(backed_view_size(size, left))
}

/// A kind of root argument a bind sends a host list ([`Sent`]).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Arg {
    Srv = 1,
    Cbv,
    Uav,
    Table,
    Constants,
}

/// D3D12 root signatures have at most 64 DWORDs, so root parameter indices are < 64.
const SENT_INLINE: usize = 64;
/// Compact 4-slot keyed inline root-constant history per bind point (idea adapted
/// from `01-vodka` `9ac7af7`), covering any root constant parameter index (`param < 255`,
/// e.g. `GlobalCompute` param 14 and `GlobalMesh`/`GlobalVs` params 7–8) up to 24 dwords
/// in just 800 bytes total inside `State` (zero nested `Vec<Vec<u32>>` pointer chases).
const SENT_CONST_SLOTS: usize = 4;
const SENT_WORDS_INLINE: usize = 24;

#[derive(Clone, Copy)]
struct InlineConst {
    param: u8,
    len: u8,
    words: [u32; SENT_WORDS_INLINE],
}

impl Default for InlineConst {
    fn default() -> Self {
        Self { param: u8::MAX, len: 0, words: [0; SENT_WORDS_INLINE] }
    }
}

/// Cache-dense root argument tracker: 64-byte `kinds` arrays (one cache line
/// per bind point) let `Sent::begin` clear in one SIMD store and `Sent::set`
/// check/update `(kind, value)` without striding over `Vec<u32>` constant blocks.
struct Sent {
    kinds: [[u8; SENT_INLINE]; 2],
    /// Direct O(1) map from inline root param (`p < SENT_INLINE`) to slot in
    /// `inline_consts` (`u8::MAX` = unmapped), eliminating the 4-slot search loop.
    const_slot: [[u8; SENT_INLINE]; 2],
    const_used: [u8; 2],
    root_arg_range: bool,
    values: [[u64; SENT_INLINE]; 2],
    extra: [Vec<(u8, u64)>; 2],
    inline_consts: [[InlineConst; SENT_CONST_SLOTS]; 2],
    words: [Vec<Vec<u32>>; 2],
    /// When `mdei_capture_active` is true, intercepts `set_srv`/`set_table`/
    /// `set`/`constants`/`begin` into the inline `mdei_capture` buffer without
    /// zeroing `words` or mutating `Sent` / `list.list`.
    mdei_capture_active: bool,
    mdei_capture: MdeiRootCapture,
}

impl Default for Sent {
    fn default() -> Self {
        Self {
            kinds: [[0; SENT_INLINE]; 2],
            const_slot: [[u8::MAX; SENT_INLINE]; 2],
            const_used: [0; 2],
            root_arg_range: root_arg_range_enabled(),
            values: [[0; SENT_INLINE]; 2],
            extra: Default::default(),
            inline_consts: [[InlineConst::default(); SENT_CONST_SLOTS]; 2],
            words: Default::default(),
            mdei_capture_active: false,
            mdei_capture: MdeiRootCapture::default(),
        }
    }
}

/// Default ON (`LARP_ROOT_ARG_RANGE=0` disables): writes only the changed
/// `[first..last]` dword span in `Set*Root32BitConstants` instead of
/// re-emitting the entire root-constant block on every draw.
fn root_arg_range_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_ROOT_ARG_RANGE").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        tracing::info!(on, "draw: root-constant delta-range emission (LARP_ROOT_ARG_RANGE)");
        on
    })
}

/// Returns `Some((start, end))` for the minimal differing slice `old[start..end]`
/// vs `new[start..end]` when lengths match, or `None` when identical.
/// For inline lengths (`len <= 24`, covering ~100% of root constants), uses
/// branchless overlapping SIMD diff masks + `tzcnt`/`lzcnt` with zero loops.
#[inline(always)]
fn constant_diff_span(old: &[u32], new: &[u32]) -> Option<(usize, usize)> {
    debug_assert_eq!(old.len(), new.len());
    let len = new.len();
    if len == 0 {
        return None;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        use std::arch::x86_64::*;
        let op = old.as_ptr();
        let np = new.as_ptr();
        if len >= 8 && len <= 24 {
            // SAFETY: `8 <= len <= 24` ensures every load stays within `[0, len)`.
            let mask: u32 = unsafe {
                let d0 = {
                    let a = _mm256_loadu_si256(op.cast());
                    let b = _mm256_loadu_si256(np.cast());
                    (!(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a, b))) as u32)) & 0xFF
                };
                if len == 8 {
                    d0
                } else if len <= 16 {
                    let tail_off = len - 8;
                    let a = _mm256_loadu_si256(op.add(tail_off).cast());
                    let b = _mm256_loadu_si256(np.add(tail_off).cast());
                    let d1 = (!(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a, b))) as u32)) & 0xFF;
                    d0 | (d1 << tail_off)
                } else {
                    let tail_off = len - 8;
                    let a1 = _mm256_loadu_si256(op.add(8).cast());
                    let b1 = _mm256_loadu_si256(np.add(8).cast());
                    let d1 = (!(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a1, b1))) as u32)) & 0xFF;
                    let a2 = _mm256_loadu_si256(op.add(tail_off).cast());
                    let b2 = _mm256_loadu_si256(np.add(tail_off).cast());
                    let d2 = (!(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a2, b2))) as u32)) & 0xFF;
                    d0 | (d1 << 8) | (d2 << tail_off)
                }
            };
            if mask == 0 {
                return None;
            }
            return Some((mask.trailing_zeros() as usize, 32 - mask.leading_zeros() as usize));
        }
        if len >= 4 && len < 8 {
            // SAFETY: `4 <= len < 8` ensures both 16-byte SSE2 loads stay in bounds.
            let mask: u32 = unsafe {
                let d0 = {
                    let a = _mm_loadu_si128(op.cast());
                    let b = _mm_loadu_si128(np.cast());
                    (!(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(a, b))) as u32)) & 0xF
                };
                if len == 4 {
                    d0
                } else {
                    let tail_off = len - 4;
                    let a = _mm_loadu_si128(op.add(tail_off).cast());
                    let b = _mm_loadu_si128(np.add(tail_off).cast());
                    let d1 = (!(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(a, b))) as u32)) & 0xF;
                    d0 | (d1 << tail_off)
                }
            };
            if mask == 0 {
                return None;
            }
            return Some((mask.trailing_zeros() as usize, 32 - mask.leading_zeros() as usize));
        }
        if len < 4 {
            let mut mask = 0u32;
            for i in 0..len {
                // SAFETY: `i < len`.
                if unsafe { *op.add(i) != *np.add(i) } {
                    mask |= 1u32 << i;
                }
            }
            if mask == 0 {
                return None;
            }
            return Some((mask.trailing_zeros() as usize, 32 - mask.leading_zeros() as usize));
        }
    }
    constant_diff_span_long(old, new)
}

#[cold]
#[inline(never)]
fn constant_diff_span_long(old: &[u32], new: &[u32]) -> Option<(usize, usize)> {
    let len = new.len();
    let mut start = 0usize;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        use std::arch::x86_64::*;
        while start + 8 <= len {
            // SAFETY: `start + 8 <= len` guarantees 32 readable bytes in both slices.
            let eq = unsafe {
                let a = _mm256_loadu_si256(old.as_ptr().add(start).cast());
                let b = _mm256_loadu_si256(new.as_ptr().add(start).cast());
                _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a, b))) as u32
            };
            let diff = (!eq) & 0xFF;
            if diff != 0 {
                start += diff.trailing_zeros() as usize;
                break;
            }
            start += 8;
        }
    }
    while start + 2 <= len {
        // SAFETY: `start + 2 <= len` guarantees 8 readable bytes in both slices.
        let (a, b) = unsafe {
            (
                old.as_ptr().add(start).cast::<u64>().read_unaligned(),
                new.as_ptr().add(start).cast::<u64>().read_unaligned(),
            )
        };
        if a != b {
            if old[start] == new[start] {
                start += 1;
            }
            break;
        }
        start += 2;
    }
    if start < len && old[start] == new[start] {
        start += 1;
    }
    if start >= len {
        return None;
    }
    let mut end = len;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        use std::arch::x86_64::*;
        while end >= start + 8 {
            // SAFETY: `end - 8 >= start` and `end <= len` guarantees 32 readable bytes.
            let eq = unsafe {
                let a = _mm256_loadu_si256(old.as_ptr().add(end - 8).cast());
                let b = _mm256_loadu_si256(new.as_ptr().add(end - 8).cast());
                _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a, b))) as u32
            };
            let diff = (!eq) & 0xFF;
            if diff != 0 {
                end -= (diff.leading_zeros() - 24) as usize;
                return Some((start, end));
            }
            end -= 8;
        }
    }
    while end >= start + 2 {
        // SAFETY: `end - 2 >= start` and `end <= len` guarantees 8 readable bytes.
        let (a, b) = unsafe {
            (
                old.as_ptr().add(end - 2).cast::<u64>().read_unaligned(),
                new.as_ptr().add(end - 2).cast::<u64>().read_unaligned(),
            )
        };
        if a != b {
            if old[end - 1] == new[end - 1] {
                end -= 1;
            }
            return Some((start, end));
        }
        end -= 2;
    }
    while end > start + 1 && old[end - 1] == new[end - 1] {
        end -= 1;
    }
    Some((start, end))
}

/// Inline overlapping SIMD copy for small `u32` spans (`n <= SENT_WORDS_INLINE = 24`,
/// i.e. 4..=96 bytes), eliminating IAT calls into `vcruntime140.dll!MoveSmall4`
/// (`1.19%` of whole-process ETW CPU) on every root-constant update.
///
/// # Safety
/// `src` and `dst` must be valid for `n` `u32` elements and must not overlap.
#[inline(always)]
unsafe fn copy_u32_inline(src: *const u32, dst: *mut u32, n: usize) {
    // SAFETY: caller guarantees valid non-overlapping `n`-element ranges.
    unsafe {
        if n == 0 {
            return;
        }
        if n == 1 {
            *dst = *src;
            return;
        }
        if n <= 3 {
            dst.cast::<u64>().write_unaligned(src.cast::<u64>().read_unaligned());
            *dst.add(n - 1) = *src.add(n - 1);
            return;
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            use std::arch::x86_64::*;
            if n <= 7 {
                let a = _mm_loadu_si128(src.cast());
                let b = _mm_loadu_si128(src.add(n - 4).cast());
                _mm_storeu_si128(dst.cast(), a);
                _mm_storeu_si128(dst.add(n - 4).cast(), b);
                return;
            }
            if n <= 16 {
                let a = _mm256_loadu_si256(src.cast());
                let b = _mm256_loadu_si256(src.add(n - 8).cast());
                _mm256_storeu_si256(dst.cast(), a);
                _mm256_storeu_si256(dst.add(n - 8).cast(), b);
                return;
            }
            if n <= SENT_WORDS_INLINE {
                let a = _mm256_loadu_si256(src.cast());
                let b = _mm256_loadu_si256(src.add(8).cast());
                let c = _mm256_loadu_si256(src.add(n - 8).cast());
                _mm256_storeu_si256(dst.cast(), a);
                _mm256_storeu_si256(dst.add(8).cast(), b);
                _mm256_storeu_si256(dst.add(n - 8).cast(), c);
                return;
            }
        }
        std::ptr::copy_nonoverlapping(src, dst, n);
    }
}

/// Strictly ascending, non-overlapping inline copy for `u32` spans (`n < 32`),
/// safe and write-combining friendly for ReBAR / upload-heap destinations
/// (`State::put`, `stage_lists_pack_chunks`), avoiding IAT calls into
/// `vcruntime140.dll!MoveSmall4`.
///
/// # Safety
/// `src` and `dst` must be valid for `n` `u32` elements and must not overlap.
#[allow(unused_mut)]
#[inline(always)]
unsafe fn copy_u32_seq_inline(mut src: *const u32, mut dst: *mut u32, n: usize) {
    // SAFETY: caller guarantees valid non-overlapping `n`-element ranges; every
    // store covers a strictly ascending, disjoint sub-range of `0..n`.
    unsafe {
        if n >= 32 {
            std::ptr::copy_nonoverlapping(src, dst, n);
            return;
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            use std::arch::x86_64::*;
            if (n & 16) != 0 {
                let a = _mm256_loadu_si256(src.cast());
                let b = _mm256_loadu_si256(src.add(8).cast());
                _mm256_storeu_si256(dst.cast(), a);
                _mm256_storeu_si256(dst.add(8).cast(), b);
                src = src.add(16);
                dst = dst.add(16);
            }
            if (n & 8) != 0 {
                _mm256_storeu_si256(dst.cast(), _mm256_loadu_si256(src.cast()));
                src = src.add(8);
                dst = dst.add(8);
            }
            if (n & 4) != 0 {
                _mm_storeu_si128(dst.cast(), _mm_loadu_si128(src.cast()));
                src = src.add(4);
                dst = dst.add(4);
            }
            if (n & 2) != 0 {
                dst.cast::<u64>().write_unaligned(src.cast::<u64>().read_unaligned());
                src = src.add(2);
                dst = dst.add(2);
            }
            if (n & 1) != 0 {
                dst.write(src.read());
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            let mut i = 0;
            while i + 2 <= n {
                dst.add(i).cast::<u64>().write_unaligned(src.add(i).cast::<u64>().read_unaligned());
                i += 2;
            }
            if i < n {
                dst.add(i).write(src.add(i).read());
            }
        }
    }
}

#[inline(always)]
fn zero_u64_inline(slice: &mut [u64]) {
    let n = slice.len();
    let p = slice.as_mut_ptr();
    // SAFETY: `p` is valid for `n` `u64`s.
    unsafe {
        if n <= 4 {
            if n >= 1 { p.write(0); }
            if n >= 2 { p.add(1).write(0); }
            if n >= 3 { p.add(2).write(0); }
            if n == 4 { p.add(3).write(0); }
        } else {
            std::ptr::write_bytes(p, 0, n);
        }
    }
}

/// # Safety
/// `dst` must be valid for `n` `u32` elements.
#[allow(unused_mut)]
#[inline(always)]
unsafe fn zero_u32_inline(mut dst: *mut u32, n: usize) {
    // SAFETY: caller guarantees `dst` is valid for `n` `u32`s.
    unsafe {
        if n >= 32 {
            std::ptr::write_bytes(dst, 0, n);
            return;
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            use std::arch::x86_64::*;
            let z256 = _mm256_setzero_si256();
            if (n & 16) != 0 {
                _mm256_storeu_si256(dst.cast(), z256);
                _mm256_storeu_si256(dst.add(8).cast(), z256);
                dst = dst.add(16);
            }
            if (n & 8) != 0 {
                _mm256_storeu_si256(dst.cast(), z256);
                dst = dst.add(8);
            }
            if (n & 4) != 0 {
                _mm_storeu_si128(dst.cast(), _mm_setzero_si128());
                dst = dst.add(4);
            }
            if (n & 2) != 0 {
                dst.cast::<u64>().write_unaligned(0);
                dst = dst.add(2);
            }
            if (n & 1) != 0 {
                dst.write(0);
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            for i in 0..n {
                dst.add(i).write(0);
            }
        }
    }
}

/// # Safety
/// `dst` must be valid for `n` `u16` elements.
#[inline(always)]
unsafe fn zero_u16_inline(mut dst: *mut u16, n: usize) {
    // SAFETY: caller guarantees `dst` is valid for `n` `u16`s.
    unsafe {
        if n >= 32 {
            std::ptr::write_bytes(dst, 0, n);
            return;
        }
        if (n & 16) != 0 {
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            std::arch::x86_64::_mm256_storeu_si256(dst.cast(), std::arch::x86_64::_mm256_setzero_si256());
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
            for i in 0..4 {
                dst.cast::<u64>().add(i).write_unaligned(0);
            }
            dst = dst.add(16);
        }
        if (n & 8) != 0 {
            dst.cast::<u64>().write_unaligned(0);
            dst.cast::<u64>().add(1).write_unaligned(0);
            dst = dst.add(8);
        }
        if (n & 4) != 0 {
            dst.cast::<u64>().write_unaligned(0);
            dst = dst.add(4);
        }
        if (n & 2) != 0 {
            dst.cast::<u32>().write_unaligned(0);
            dst = dst.add(2);
        }
        if (n & 1) != 0 {
            dst.write(0);
        }
    }
}

#[inline(always)]
fn fill_u32_inline(slice: &mut [u32], val: u32) {
    let n = slice.len();
    let mut dst = slice.as_mut_ptr();
    // SAFETY: `dst` is valid for `n` `u32`s.
    unsafe {
        if n >= 32 {
            slice.fill(val);
            return;
        }
        let pair = (u64::from(val) << 32) | u64::from(val);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            use std::arch::x86_64::*;
            let v256 = _mm256_set1_epi32(val as i32);
            if (n & 16) != 0 {
                _mm256_storeu_si256(dst.cast(), v256);
                _mm256_storeu_si256(dst.add(8).cast(), v256);
                dst = dst.add(16);
            }
            if (n & 8) != 0 {
                _mm256_storeu_si256(dst.cast(), v256);
                dst = dst.add(8);
            }
            if (n & 4) != 0 {
                _mm_storeu_si128(dst.cast(), _mm256_castsi256_si128(v256));
                dst = dst.add(4);
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            let mut i = 0;
            while i + 4 <= n {
                dst.add(i).cast::<u64>().write_unaligned(pair);
                dst.add(i + 2).cast::<u64>().write_unaligned(pair);
                i += 4;
            }
            dst = dst.add(i);
        }
        if (n & 2) != 0 {
            dst.cast::<u64>().write_unaligned(pair);
            dst = dst.add(2);
        }
        if (n & 1) != 0 {
            dst.write(val);
        }
    }
}

#[inline(always)]
fn copy_vbvs_inline(dst: &mut [D3D12_VERTEX_BUFFER_VIEW], src: &[D3D12_VERTEX_BUFFER_VIEW], n: usize) {
    debug_assert!(n <= dst.len() && n <= src.len());
    if n <= 4 {
        // SAFETY: `n <= dst.len()` and `n <= src.len()`; non-overlapping slices.
        unsafe {
            let d = dst.as_mut_ptr();
            let s = src.as_ptr();
            if n >= 1 { d.write(s.read()); }
            if n >= 2 { d.add(1).write(s.add(1).read()); }
            if n >= 3 { d.add(2).write(s.add(2).read()); }
            if n == 4 { d.add(3).write(s.add(3).read()); }
        }
    } else {
        dst[..n].copy_from_slice(&src[..n]);
    }
}

impl Sent {
    /// A root signature was set at the bind point: none of its arguments is
    /// known.
    #[inline]
    fn begin(&mut self, compute: bool) {
        if self.mdei_capture_active {
            self.mdei_capture.incompatible = true;
            return;
        }
        let c = usize::from(compute);
        self.kinds[c].fill(0);
        if self.const_used[c] != 0 {
            self.const_slot[c].fill(u8::MAX);
            self.const_used[c] = 0;
            for ic in &mut self.inline_consts[c] {
                ic.param = u8::MAX;
            }
        }
        if !self.extra[c].is_empty() {
            self.extra[c].iter_mut().for_each(|e| e.0 = 0);
        }
    }

    #[inline]
    fn forget(&mut self, compute: bool, param: u32) {
        let c = usize::from(compute);
        let p = param as usize;
        if p < SENT_INLINE {
            self.kinds[c][p] = 0;
            let s = self.const_slot[c][p];
            if s != u8::MAX {
                self.const_slot[c][p] = u8::MAX;
                self.inline_consts[c][s as usize].param = u8::MAX;
            }
        } else {
            if let Some(e) = self.extra[c].get_mut(p - SENT_INLINE) {
                e.0 = 0;
            }
            if param < u32::from(u8::MAX) {
                let p8 = param as u8;
                for ic in &mut self.inline_consts[c] {
                    if ic.param == p8 {
                        ic.param = u8::MAX;
                        break;
                    }
                }
            }
        }
    }

    #[inline]
    fn words_mut(&mut self, compute: bool, param: u32) -> &mut Vec<u32> {
        let words = &mut self.words[usize::from(compute)];
        let p = param as usize;
        if words.len() <= p {
            words.resize_with(p + 1, Vec::new);
        }
        &mut words[p]
    }

    fn retained_bytes(&self) -> usize {
        let mut bytes = retained_vec_bytes(&self.extra[0])
            + retained_vec_bytes(&self.extra[1])
            + retained_vec_bytes(&self.words[0])
            + retained_vec_bytes(&self.words[1]);
        for v in self.words.iter().flatten() {
            bytes += retained_vec_bytes(v);
        }
        bytes
    }

    #[cold]
    #[inline(never)]
    fn set_extra(&mut self, c: usize, p: usize, k: u8, value: u64, table: bool) -> bool {
        use crate::tablefill::{N, add};
        let idx = p - SENT_INLINE;
        let extra = &mut self.extra[c];
        if extra.len() <= idx {
            extra.resize(idx + 1, (0, 0));
        }
        if extra[idx] == (k, value) {
            add(if table { N::RootTablesSame } else { N::RootViewsSame }, 1);
            return false;
        }
        extra[idx] = (k, value);
        true
    }

    #[inline(always)]
    fn record_arg(&mut self, compute: bool, param: u32, kind: Arg, value: u64) -> bool {
        use crate::tablefill::{N, add};
        let table = kind == Arg::Table;
        let c = usize::from(compute);
        let p = param as usize;
        let k = kind as u8;
        if p < SENT_INLINE {
            if self.kinds[c][p] == k && self.values[c][p] == value {
                add(if table { N::RootTablesSame } else { N::RootViewsSame }, 1);
                return false;
            }
            self.kinds[c][p] = k;
            self.values[c][p] = value;
            add(if table { N::RootTables } else { N::RootViews }, 1);
            return true;
        }
        if self.set_extra(c, p, k, value, table) {
            add(if table { N::RootTables } else { N::RootViews }, 1);
            true
        } else {
            false
        }
    }

    #[inline(always)]
    fn begin_mdei_capture(&mut self) {
        self.mdei_capture_active = true;
        self.mdei_capture.desc_len = 0;
        self.mdei_capture.desc_mask = 0;
        self.mdei_capture.const_len = 0;
        self.mdei_capture.const_mask = 0;
        self.mdei_capture.table_changed = false;
        self.mdei_capture.incompatible = false;
    }

    #[inline(always)]
    fn end_mdei_capture(&mut self) {
        self.mdei_capture_active = false;
    }

    #[inline(always)]
    fn mdei_capture(&self) -> &MdeiRootCapture {
        &self.mdei_capture
    }

    #[cfg(test)]
    #[inline]
    fn take_mdei_capture(&mut self) -> MdeiRootCapture {
        self.mdei_capture_active = false;
        std::mem::take(&mut self.mdei_capture)
    }

    /// Returns `(desc_kind, baseline_gpu_va)` for a root descriptor (`SRV`, `CBV`, or `UAV`).
    #[inline]
    fn baseline_desc(&self, compute: bool, param: u8) -> Option<(u8, u64)> {
        let c = usize::from(compute);
        let p = usize::from(param);
        if p >= SENT_INLINE {
            return None;
        }
        let k = self.kinds[c][p];
        let dk = if k == Arg::Srv as u8 {
            crate::indirect::MDEI_DESC_SRV
        } else if k == Arg::Cbv as u8 {
            crate::indirect::MDEI_DESC_CBV
        } else if k == Arg::Uav as u8 {
            crate::indirect::MDEI_DESC_UAV
        } else {
            return None;
        };
        Some((dk, self.values[c][p]))
    }

    /// Replays all Draw #0 baseline compute root arguments onto `list.list`
    /// after an in-line mid-list `gather_cs` clobbered the compute root signature.
    unsafe fn rebind_all_compute(&self, list: &HostList) {
        let c = 1usize;
        for p in 0..SENT_INLINE {
            let k = self.kinds[c][p];
            if k == 0 {
                continue;
            }
            let param = p as u32;
            let val = self.values[c][p];
            unsafe {
                if k == Arg::Srv as u8 {
                    list.list.SetComputeRootShaderResourceView(param, val);
                } else if k == Arg::Cbv as u8 {
                    list.list.SetComputeRootConstantBufferView(param, val);
                } else if k == Arg::Uav as u8 {
                    list.list.SetComputeRootUnorderedAccessView(param, val);
                } else if k == Arg::Table as u8 {
                    list.list
                        .SetComputeRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: val });
                } else if k == Arg::Constants as u8 {
                    let s = self.const_slot[c][p];
                    if s != u8::MAX {
                        let ic = &self.inline_consts[c][s as usize];
                        if ic.len > 0 {
                            list.list.SetComputeRoot32BitConstants(
                                param,
                                u32::from(ic.len),
                                ic.words.as_ptr().cast(),
                                0,
                            );
                        }
                    } else if let Some(w) = self.words[c].get(p)
                        && !w.is_empty()
                    {
                        list.list
                            .SetComputeRoot32BitConstants(param, w.len() as u32, w.as_ptr().cast(), 0);
                    }
                }
            }
        }
        for (idx, &(k, val)) in self.extra[c].iter().enumerate() {
            if k == 0 {
                continue;
            }
            let param = (SENT_INLINE + idx) as u32;
            unsafe {
                if k == Arg::Srv as u8 {
                    list.list.SetComputeRootShaderResourceView(param, val);
                } else if k == Arg::Cbv as u8 {
                    list.list.SetComputeRootConstantBufferView(param, val);
                } else if k == Arg::Uav as u8 {
                    list.list.SetComputeRootUnorderedAccessView(param, val);
                } else if k == Arg::Table as u8 {
                    list.list
                        .SetComputeRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: val });
                } else if k == Arg::Constants as u8
                    && let Some(w) = self.words[c].get(param as usize)
                    && !w.is_empty()
                {
                    list.list
                        .SetComputeRoot32BitConstants(param, w.len() as u32, w.as_ptr().cast(), 0);
                }
            }
        }
    }

    #[inline]
    fn baseline_const_words(&self, compute: bool, param: u8) -> Option<&[u32]> {
        let c = usize::from(compute);
        let p = usize::from(param);
        if p >= SENT_INLINE || self.kinds[c][p] != Arg::Constants as u8 {
            return None;
        }
        let s = self.const_slot[c][p];
        if s == u8::MAX {
            return None;
        }
        let ic = &self.inline_consts[c][s as usize];
        Some(&ic.words[..usize::from(ic.len)])
    }

    #[inline]
    fn capture_desc(&mut self, compute: bool, param: u32, kind: Arg, value: u64) {
        let c = usize::from(compute);
        let p = param as usize;
        let k = kind as u8;
        let same_as_base = p < SENT_INLINE && self.kinds[c][p] == k && self.values[c][p] == value;
        if same_as_base {
            return;
        }
        let cap = &mut self.mdei_capture;
        // Require exact baseline `Arg` kind match (`Arg::Srv`/`Arg::Cbv`/`Arg::Uav`) —
        // automatically excludes tabled root UAVs (`Arg::Table`)!
        if p >= SENT_INLINE || self.kinds[c][p] != k {
            cap.incompatible = true;
            return;
        }
        let dk = match kind {
            Arg::Srv => crate::indirect::MDEI_DESC_SRV,
            Arg::Cbv => crate::indirect::MDEI_DESC_CBV,
            Arg::Uav => crate::indirect::MDEI_DESC_UAV,
            _ => {
                cap.incompatible = true;
                return;
            }
        };
        let p8 = param as u8;
        for i in 0..usize::from(cap.desc_len) {
            if cap.descs[i].0 == p8 {
                cap.descs[i].2 = value;
                return;
            }
        }
        let len = usize::from(cap.desc_len);
        if len < cap.descs.len() {
            cap.descs[len] = (p8, dk, value);
            cap.desc_len += 1;
            cap.desc_mask |= 1u64 << p8;
        } else {
            cap.incompatible = true;
        }
    }

    #[inline]
    fn capture_srv(&mut self, compute: bool, param: u32, value: u64) {
        self.capture_desc(compute, param, Arg::Srv, value);
    }

    #[inline]
    fn capture_table(&mut self, compute: bool, param: u32, value: u64) {
        let c = usize::from(compute);
        let p = param as usize;
        let same_as_base = if p < SENT_INLINE {
            self.kinds[c][p] == Arg::Table as u8 && self.values[c][p] == value
        } else {
            self.extra[c]
                .get(p - SENT_INLINE)
                .is_some_and(|&(k, v)| k == Arg::Table as u8 && v == value)
        };
        if !same_as_base {
            self.mdei_capture.table_changed = true;
        }
    }

    #[inline]
    fn capture_constants(&mut self, compute: bool, param: u32, values: &[u32]) {
        let c = usize::from(compute);
        let p = param as usize;
        if values.len() > SENT_WORDS_INLINE || p >= SENT_INLINE || self.kinds[c][p] != Arg::Constants as u8 {
            self.mdei_capture.incompatible = true;
            return;
        }
        let slot = self.const_slot[c][p];
        if slot == u8::MAX {
            self.mdei_capture.incompatible = true;
            return;
        }
        let ic = &self.inline_consts[c][slot as usize];
        let base_len = usize::from(ic.len);
        if values.len() != base_len {
            self.mdei_capture.incompatible = true;
            return;
        }
        let Some((s, e)) = constant_diff_span(&ic.words[..base_len], values) else {
            return;
        };
        let cap = &mut self.mdei_capture;
        let p8 = param as u8;
        let target = if let Some(idx) = (0..usize::from(cap.const_len)).find(|&i| cap.consts[i].param == p8) {
            idx
        } else if usize::from(cap.const_len) < cap.consts.len() {
            let idx = usize::from(cap.const_len);
            cap.const_len += 1;
            idx
        } else {
            cap.incompatible = true;
            return;
        };
        let dst = &mut cap.consts[target];
        dst.param = p8;
        dst.len = values.len() as u8;
        dst.diff_start = s as u8;
        dst.diff_end = e as u8;
        // SAFETY: `values.len() <= SENT_WORDS_INLINE`; `values` and `dst.words` do not overlap.
        unsafe { copy_u32_inline(values.as_ptr(), dst.words.as_mut_ptr(), values.len()) };
        cap.const_mask |= 1u64 << p8;
    }

    #[inline(always)]
    unsafe fn set_srv(&mut self, list: &HostList, compute: bool, param: u32, value: u64) {
        if self.mdei_capture_active {
            self.capture_srv(compute, param, value);
            return;
        }
        if self.record_arg(compute, param, Arg::Srv, value) {
            // SAFETY: caller guarantees an open list with `param` in the bound root signature.
            unsafe {
                if compute {
                    list.list.SetComputeRootShaderResourceView(param, value);
                } else {
                    list.list.SetGraphicsRootShaderResourceView(param, value);
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn set_table(&mut self, list: &HostList, compute: bool, param: u32, value: u64) {
        if self.mdei_capture_active {
            self.capture_table(compute, param, value);
            return;
        }
        if self.record_arg(compute, param, Arg::Table, value) {
            // SAFETY: caller guarantees an open list with `param` in the bound root signature.
            unsafe {
                let h = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: value };
                if compute {
                    list.list.SetComputeRootDescriptorTable(param, h);
                } else {
                    list.list.SetGraphicsRootDescriptorTable(param, h);
                }
            }
        }
    }

    /// Sets the view at address `value`, or the table at handle `value`, at
    /// root parameter `param`, unless the list has it there.
    ///
    /// # Safety
    /// An open list with the root signature of `param` set; the address is
    /// in memory that lives until the list has run, the handle in the bound
    /// heap.
    #[inline(always)]
    unsafe fn set(&mut self, list: &HostList, compute: bool, param: u32, kind: Arg, value: u64) {
        if self.mdei_capture_active {
            match kind {
                Arg::Srv | Arg::Cbv | Arg::Uav => self.capture_desc(compute, param, kind, value),
                Arg::Table => self.capture_table(compute, param, value),
                Arg::Constants => {
                    self.mdei_capture.incompatible = true;
                }
            }
            return;
        }
        if !self.record_arg(compute, param, kind, value) {
            return;
        }
        let l = &list.list;
        // SAFETY: the caller's.
        unsafe {
            match (kind, compute) {
                (Arg::Srv, false) => l.SetGraphicsRootShaderResourceView(param, value),
                (Arg::Srv, true) => l.SetComputeRootShaderResourceView(param, value),
                (Arg::Cbv, false) => l.SetGraphicsRootConstantBufferView(param, value),
                (Arg::Cbv, true) => l.SetComputeRootConstantBufferView(param, value),
                (Arg::Uav, false) => l.SetGraphicsRootUnorderedAccessView(param, value),
                (Arg::Uav, true) => l.SetComputeRootUnorderedAccessView(param, value),
                (Arg::Table, false) => l.SetGraphicsRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: value }),
                (Arg::Table, true) => l.SetComputeRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: value }),
                (Arg::Constants, _) => unreachable!("constants are set whole (Sent::constants)"),
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn constants_spill(
        &mut self,
        compute: bool,
        param: u32,
        values: &[u32],
        was_const: bool,
    ) -> Option<(usize, usize)> {
        use crate::tablefill::{N, add};
        let c = usize::from(compute);
        let p = param as usize;
        let range_enabled = self.root_arg_range;
        let prev_slot = if p < SENT_INLINE {
            let s = self.const_slot[c][p];
            if s != u8::MAX {
                self.const_slot[c][p] = u8::MAX;
                Some(s as usize)
            } else {
                None
            }
        } else if param < u32::from(u8::MAX) {
            let p8 = param as u8;
            self.inline_consts[c].iter().position(|ic| ic.param == p8)
        } else {
            None
        };
        if let Some(slot_idx) = prev_slot {
            let ic = &mut self.inline_consts[c][slot_idx];
            let prev_len = if was_const { ic.len as usize } else { 0 };
            let migrated = ic.words;
            ic.param = u8::MAX;
            ic.len = 0;
            let had_words = self.words_mut(compute, param);
            had_words.clear();
            if prev_len > 0 {
                crate::tablefill::extend_u32_fast(had_words, &migrated[..prev_len]);
            }
        }
        let had_words = self.words_mut(compute, param);
        if was_const && !had_words.is_empty() {
            if had_words.len() == values.len() {
                if range_enabled {
                    let Some((s, e)) = constant_diff_span(had_words.as_slice(), values) else {
                        add(N::RootConstantsSame, 1);
                        return None;
                    };
                    // SAFETY: `s <= e <= had_words.len() == values.len()`; disjoint slices.
                    unsafe { copy_u32_inline(values.as_ptr().add(s), had_words.as_mut_ptr().add(s), e - s) };
                    Some((s, e))
                } else {
                    if had_words.as_slice() == values {
                        add(N::RootConstantsSame, 1);
                        return None;
                    }
                    // SAFETY: equal lengths; disjoint slices.
                    unsafe { copy_u32_inline(values.as_ptr(), had_words.as_mut_ptr(), values.len()) };
                    Some((0, values.len()))
                }
            } else if range_enabled {
                let common = had_words.len().min(values.len());
                if values.len() <= had_words.len() {
                    let Some((s, e)) = constant_diff_span(&had_words[..common], values) else {
                        add(N::RootConstantsSame, 1);
                        return None;
                    };
                    // SAFETY: `s <= e <= values.len() <= had_words.len()`; disjoint slices.
                    unsafe { copy_u32_inline(values.as_ptr().add(s), had_words.as_mut_ptr().add(s), e - s) };
                    Some((s, e))
                } else {
                    let s = constant_diff_span(&had_words[..common], &values[..common])
                        .map_or(common, |(s, _)| s);
                    had_words.resize(values.len(), 0);
                    // SAFETY: `s <= values.len() == had_words.len()`; disjoint slices.
                    unsafe { copy_u32_inline(values.as_ptr().add(s), had_words.as_mut_ptr().add(s), values.len() - s) };
                    Some((s, values.len()))
                }
            } else {
                had_words.clear();
                crate::tablefill::extend_u32_fast(had_words, values);
                Some((0, values.len()))
            }
        } else {
            had_words.clear();
            crate::tablefill::extend_u32_fast(had_words, values);
            Some((0, values.len()))
        }
    }

    /// Sets the constants `values`, the whole of root parameter `param`,
    /// unless the list has them there.
    ///
    /// # Safety
    /// An open list with the root signature of `param` set; `values` covers
    /// the parameter.
    unsafe fn constants(&mut self, list: &HostList, compute: bool, param: u32, values: &[u32]) {
        use crate::tablefill::{N, add};
        let c = usize::from(compute);
        let p = param as usize;
        let k = Arg::Constants as u8;
        if !self.mdei_capture_active
            && p < SENT_INLINE
            && values.len() <= SENT_WORDS_INLINE
            && self.root_arg_range
            && self.kinds[c][p] == k
        {
            let s = self.const_slot[c][p];
            if s != u8::MAX {
                let ic = &mut self.inline_consts[c][s as usize];
                let len = values.len();
                if ic.len as usize == len {
                    let Some((start, end)) = constant_diff_span(&ic.words[..len], values) else {
                        add(N::RootConstantsSame, 1);
                        return;
                    };
                    // SAFETY: `start < end <= len <= SENT_WORDS_INLINE`, non-overlapping.
                    unsafe {
                        copy_u32_inline(
                            values.as_ptr().add(start),
                            ic.words.as_mut_ptr().add(start),
                            end - start,
                        );
                    }
                    add(N::RootConstants, 1);
                    let (l, count) = (&list.list, (end - start) as u32);
                    // SAFETY: the caller's; D3D12 preserves untouched words outside [start, end).
                    unsafe {
                        if compute {
                            l.SetComputeRoot32BitConstants(param, count, values.as_ptr().add(start).cast(), start as u32);
                        } else {
                            l.SetGraphicsRoot32BitConstants(param, count, values.as_ptr().add(start).cast(), start as u32);
                        }
                    }
                    return;
                }
            }
        }
        // SAFETY: forwarded from caller.
        unsafe { self.constants_slow(list, compute, param, values) };
    }

    // Intentionally NOT `#[cold]`: runs on every first root-constant bind after
    // `Sent::begin()` (`SetRootSignature`) and on length transitions, so keeping
    // it in hot `.text` avoids `.text.unlikely` iTLB / L1I misses (`0.16%` ETW).
    #[inline(never)]
    unsafe fn constants_slow(&mut self, list: &HostList, compute: bool, param: u32, values: &[u32]) {
        if self.mdei_capture_active {
            self.capture_constants(compute, param, values);
            return;
        }
        use crate::tablefill::{N, add};
        let c = usize::from(compute);
        let p = param as usize;
        let k = Arg::Constants as u8;
        let was_const = if p < SENT_INLINE {
            self.kinds[c][p] == k
        } else {
            self.extra[c].get(p - SENT_INLINE).is_some_and(|e| e.0 == k)
        };
        let use_inline = if values.len() <= SENT_WORDS_INLINE && p < SENT_INLINE {
            let s = self.const_slot[c][p];
            if s != u8::MAX {
                Some((s as usize, true))
            } else if !was_const {
                let next = self.const_used[c] as usize;
                if next < SENT_CONST_SLOTS {
                    self.const_used[c] = (next + 1) as u8;
                    self.const_slot[c][p] = next as u8;
                    Some((next, false))
                } else if let Some(empty) = self.inline_consts[c].iter().position(|ic| ic.param == u8::MAX) {
                    self.const_slot[c][p] = empty as u8;
                    Some((empty, false))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        let range_enabled = self.root_arg_range;
        let (start, end) = if let Some((slot_idx, matched)) = use_inline {
            let ic = &mut self.inline_consts[c][slot_idx];
            let old_len = if was_const && matched { ic.len as usize } else { 0 };
            let buf = &mut ic.words;
            if was_const && old_len > 0 {
                if old_len == values.len() {
                    if range_enabled {
                        let Some((s, e)) = constant_diff_span(&buf[..old_len], values) else {
                            add(N::RootConstantsSame, 1);
                            return;
                        };
                        // SAFETY: `s < e <= values.len() <= SENT_WORDS_INLINE`, non-overlapping.
                        unsafe {
                            copy_u32_inline(values.as_ptr().add(s), buf.as_mut_ptr().add(s), e - s);
                        }
                        (s, e)
                    } else {
                        if &buf[..old_len] == values {
                            add(N::RootConstantsSame, 1);
                            return;
                        }
                        unsafe {
                            copy_u32_inline(values.as_ptr(), buf.as_mut_ptr(), values.len());
                        }
                        (0, values.len())
                    }
                } else if range_enabled {
                    let common = old_len.min(values.len());
                    if values.len() <= old_len {
                        let Some((s, e)) = constant_diff_span(&buf[..common], values) else {
                            add(N::RootConstantsSame, 1);
                            return;
                        };
                        unsafe {
                            copy_u32_inline(values.as_ptr().add(s), buf.as_mut_ptr().add(s), e - s);
                        }
                        (s, e)
                    } else {
                        let s = constant_diff_span(&buf[..common], &values[..common])
                            .map_or(common, |(s, _)| s);
                        unsafe {
                            copy_u32_inline(
                                values.as_ptr().add(s),
                                buf.as_mut_ptr().add(s),
                                values.len() - s,
                            );
                        }
                        ic.len = values.len() as u8;
                        (s, values.len())
                    }
                } else {
                    unsafe {
                        copy_u32_inline(values.as_ptr(), buf.as_mut_ptr(), values.len());
                    }
                    ic.len = values.len() as u8;
                    (0, values.len())
                }
            } else {
                ic.param = param as u8;
                ic.len = values.len() as u8;
                unsafe {
                    copy_u32_inline(values.as_ptr(), buf.as_mut_ptr(), values.len());
                }
                (0, values.len())
            }
        } else {
            let Some(span) = self.constants_spill(compute, param, values, was_const) else {
                return;
            };
            span
        };
        if p < SENT_INLINE {
            self.kinds[c][p] = k;
        } else {
            let idx = p - SENT_INLINE;
            let extra = &mut self.extra[c];
            if extra.len() <= idx {
                extra.resize(idx + 1, (0, 0));
            }
            extra[idx].0 = k;
        }
        add(N::RootConstants, 1);
        let (l, count) = (&list.list, (end - start) as u32);
        // SAFETY: the caller's; D3D12 preserves untouched words outside [start, end).
        unsafe {
            if compute {
                l.SetComputeRoot32BitConstants(param, count, values[start..].as_ptr().cast(), start as u32);
            } else {
                l.SetGraphicsRoot32BitConstants(param, count, values[start..].as_ptr().cast(), start as u32);
            }
        }
    }
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

#[cold]
#[inline(never)]
fn grow_roots(roots: &mut Vec<Root>, slot: usize) {
    roots.resize(slot + 1, Root::None);
}

#[inline(always)]
fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        grow_roots(roots, slot);
    }
    roots[slot] = root;
}

impl State {
    #[inline(always)]
    fn bump_draw_state(&mut self) {
        #[cfg(not(feature = "diagnostics"))]
        {
            self.draw_state_gen = self.draw_state_gen.wrapping_add(1);
            self.last_draw.valid = false;
        }
    }

    #[inline(always)]
    fn invalidate_last_draw(&mut self) {
        #[cfg(not(feature = "diagnostics"))]
        {
            self.last_draw.valid = false;
        }
    }

    #[inline(always)]
    fn resolve_pipeline(&mut self) -> Option<&'static HostPipeline> {
        let p = self.pipeline;
        if p == 0 {
            return None;
        }
        if self.resolved_pipeline.0 == p
            && self.pipeline_epoch == crate::pipeline::invalidation_epoch()
            && let Some(hp) = self.resolved_pipeline.1
        {
            return Some(hp);
        }
        self.resolve_pipeline_slow(p)
    }

    #[cold]
    #[inline(never)]
    fn resolve_pipeline_slow(&mut self, p: usize) -> Option<&'static HostPipeline> {
        let cur_epoch = crate::pipeline::invalidation_epoch();
        if self.pipeline_epoch != cur_epoch {
            self.pipeline_traces = (0, false);
        }
        let hp = crate::pipeline::resolve_ready(p as This);
        if let Some(h) = hp {
            self.resolved_pipeline = (p, Some(h));
            self.pipeline_traces = (p, h.traces_structures);
            self.pipeline_epoch = cur_epoch;
        }
        hp
    }

    pub(crate) fn reset(&mut self, pipeline: This) {
        if self.dirty {
            self.clear();
        }
        self.pipeline = pipeline as usize;
        self.resolved_pipeline = (0, None);
        self.pipeline_epoch = 0;
        self.pipeline_traces = (0, false);
        self.bump_draw_state();
        self.dirty = true;
    }

    /// What dropping it and taking `State::default()` did, keeping the
    /// containers' capacity (`crate::host::Reuse`): the dynamic slots given
    /// back first, as [`Drop`] does, then each field in the order of its
    /// declaration, the order they were dropped in (what the slots showed,
    /// `held`, the state's place in the order of lists and the root slots'
    /// copies, goes after the slots).
    pub(crate) fn clear(&mut self) {
        let mut reap = crate::host::DeferredReap::default();
        self.clear_into(&mut reap);
        reap.flush();
    }

    /// As [`State::clear`], appending release-only COM resources (`held`, `upload_blocks`)
    /// into `reap` so callers recycling many lists (`list::recycle`) hand them to `larp-reaper`
    /// in a single batch instead of locking the global reaper per list.
    pub(crate) fn clear_into(&mut self, reap: &mut crate::host::DeferredReap) {
        use crate::host::Reuse;
        self.flush_draw_counts();
        let State {
            hud_radar_group,
            ui_halved,
            cull_chain_dispatched,
            pipeline,
            heaps,
            graphics,
            compute,
            root_constants: _,
            vertex,
            vertex_mask,
            index,
            targets,
            depth,
            targets_key,
            depth_state,
            targets_noted,
            topology,
            topology_set,
            target_handles,
            depth_handle,
            targets_set,
            target_views,
            depth_view,
            viewports,
            scissors,
            blend,
            stencil,
            depth_bounds,
            shading_rate,
            shading_rate_image,
            vrs_bound,
            ff_dirty,
            ff_host_set,
            host_topology,
            table_gen,
            constants_gen,
            view_gen,
            mdei_table_dirty_mask,
            direct,
            stage_bind_cache,
            last_indirect_sig,
            table_slab,
            quad_mask,
            quad_classed,
            quad_bits,
            #[cfg(feature = "diagnostics")]
            quad_unused,
            #[cfg(feature = "diagnostics")]
            views,
            host_pipeline,
            resolved_pipeline,
            pipeline_epoch,
            pipeline_traces,
            host_depth_bias,
            dirty,
            host_roots,
            sent: _,
            host_heaps,
            host_heaps_staged,
            heap_tables,
            dynamic,
            held,
            live,
            seen,
            root_uav_slots,
            table_slots,
            slot_table_gen,
            slot_table_sweep,
            table_slots_dirty,
            table_slots_dirty_hi,
            persistent,
            built_pool,
            built_pool_bytes,
            lent,
            singles,
            byte_views,
            const_views,
            null_const_slot,
            fed_held_list,
            list_views,
            last_list_view,
            tables_gone,
            upload_blocks,
            part,
            scratch,
            memo,
            input_vertex,
            input_index,
            input_copies,
            rect_indirect_cache,
            has_rect_indirect_cache,
            #[cfg(not(feature = "diagnostics"))]
            root_srv_cache_mask,
            #[cfg(not(feature = "diagnostics"))]
            root_srv_cache: _,
            #[cfg(not(feature = "diagnostics"))]
            indirect_args_cache,
            #[cfg(not(feature = "diagnostics"))]
            indirect_count_cache,
            #[cfg(not(feature = "diagnostics"))]
            draw_state_gen,
            #[cfg(not(feature = "diagnostics"))]
            last_draw,
            #[cfg(not(feature = "diagnostics"))]
            last_draw_prev,
            cast_use_dirty,
            cast_use,
            local_drawn: _,
            local_dispatched: _,
            mdei_run,
            cached_retained_bytes: _,
            retained_age: _,
        } = self;
        if mdei_run.active || !mdei_run.draws.is_empty() || !mdei_run.buf_raws.is_empty() {
            mdei_run.clear_for_reuse();
        }
        if *cast_use_dirty {
            *cast_use_dirty = false;
            cast_use.clear();
        }
        if !dynamic.is_empty() {
            reap.extend_dynamic(dynamic.drain(..));
        }
        *hud_radar_group = 0;
        *ui_halved = false;
        *cull_chain_dispatched = false;
        *pipeline = 0;
        *heaps = [0; 2];
        graphics.reuse();
        compute.reuse();
        let mut vmask = *vertex_mask;
        while vmask != 0 {
            let i = vmask.trailing_zeros() as usize;
            vertex[i] = VertexView::default();
            vmask &= vmask - 1;
        }
        *vertex_mask = 0;
        *index = IndexView::default();
        targets.reuse();
        *depth = 0;
        *targets_key = 0;
        *depth_state = 0;
        *targets_noted = None;
        *topology = 0;
        *topology_set = false;
        target_handles.reuse();
        *depth_handle = 0;
        *targets_set = false;
        target_views.reuse();
        *depth_view = None;
        viewports.reuse();
        scissors.reuse();
        *blend = None;
        *stencil = None;
        *depth_bounds = None;
        *shading_rate = None;
        *shading_rate_image = 0;
        if let Some(res) = vrs_bound.take() {
            reap.push_resource(res);
        }
        *ff_dirty = 0;
        *ff_host_set = 0;
        *host_topology = 0;
        let _had_tables = *table_gen != [0; 2];
        *table_gen = [0; 2];
        *constants_gen = [0; 2];
        *view_gen = [0; 2];
        *mdei_table_dirty_mask = [0; 2];
        // Wave D.2: `StageBindCache` entries validate `c.list_id == list_id && c.part == self.part`.
        // Every `HostList` reset stamps a strictly monotonic `fresh_id()`, so old entries can never
        // match across resets — skip scrubbing 32 dirty cache lines (`2 KiB`) per list reset!
        let _ = stage_bind_cache;
        *last_indirect_sig = (0, 0, 0);
        if table_slab.list_id != 0 {
            table_slab.clear();
        }
        *quad_mask = None;
        *quad_classed = None;
        *quad_bits = 0;
        #[cfg(feature = "diagnostics")]
        {
            *quad_unused = false;
        }
        #[cfg(feature = "diagnostics")]
        views.reuse();
        *host_pipeline = 0;
        *resolved_pipeline = (0, None);
        *pipeline_epoch = 0;
        *pipeline_traces = (0, false);
        *host_depth_bias = None;
        *dirty = false;
        *host_roots = [0; 2];
        *host_heaps = [0; 2];
        *host_heaps_staged = false;
        *heap_tables = [(0, [0; 2], 0); 2];
        dynamic.reuse();
        if !held.is_empty() {
            for h in held.drain(..) {
                reap.push_resource(h.0);
            }
        }
        held.reuse();
        reap.push_live_serial(live.take_serial());
        seen.clear();
        if !root_uav_slots.is_empty() {
            for (_, (_, shadow)) in root_uav_slots.drain(..) {
                if let Some(s) = shadow
                    && std::sync::Arc::strong_count(&s) == 1
                {
                    reap.push_shadow(s);
                }
            }
            root_uav_slots.reuse();
        }
        // Wave 3B (`V3-3.4`): O(1) generation bump invalidates all transient
        // `SlotTable`s without touching cold cross-core `Box<Built>` memory on
        // `larp-land`; recording threads lazily forget each touched slot in L1,
        // and every 16th reset sweeps accumulated dirty slots to trim oversized vecs.
        *slot_table_gen = slot_table_gen.wrapping_add(1);
        let wrapped = *slot_table_gen == 0;
        if wrapped {
            *slot_table_gen = 1;
            for slots in table_slots.iter_mut() {
                for st in slots.iter_mut() {
                    st.forget();
                    st.state_gen = 0;
                }
            }
            *table_slots_dirty = [0; 2];
            *table_slots_dirty_hi = false;
            *slot_table_sweep = 0;
        } else if *slot_table_sweep >= 15 {
            *slot_table_sweep = 0;
            for c in 0..2 {
                let mut mask = table_slots_dirty[c];
                if mask != 0 {
                    let slots = &mut table_slots[c];
                    while mask != 0 {
                        let s = mask.trailing_zeros() as usize;
                        if let Some(st) = slots.get_mut(s) {
                            st.forget();
                        }
                        mask &= mask - 1;
                    }
                    table_slots_dirty[c] = 0;
                }
            }
            if *table_slots_dirty_hi {
                *table_slots_dirty_hi = false;
                for slots in table_slots.iter_mut() {
                    if slots.len() > 64 {
                        slots[64..].iter_mut().for_each(SlotTable::forget);
                    }
                }
            }
        } else {
            *slot_table_sweep += 1;
        }
        // Keep hot persistent table entries in place across list resets for up
        // to `IDLE_RESETS` unused resets, avoiding per-list drain + rehash
        // churn while still recycling stale entries and oversized scratch vecs.
        persistent.retain_on_clear(built_pool, built_pool_bytes);
        if let Some(b) = lent.as_mut() {
            b.reuse();
        }
        singles.0 = 0;
        singles.1.reuse();
        byte_views.reuse();
        const_views.reuse();
        *null_const_slot = (0, 0);
        *fed_held_list = 0;
        direct.forget();
        list_views.reuse();
        *last_list_view = (0, 0, ListView::default());
        *tables_gone = false;
        for b in upload_blocks.iter_mut() {
            if let Some((res, ..)) = b.copy.take() {
                reap.push_resource(res);
            }
        }
        upload_blocks.reuse();
        *part = 0;
        scratch.clear();
        memo.clear_into(reap);
        *input_vertex = None;
        *input_index = None;
        input_copies.reuse();
        if *has_rect_indirect_cache {
            for slot in rect_indirect_cache.iter_mut() {
                *slot = None;
            }
            *has_rect_indirect_cache = false;
        }
        #[cfg(not(feature = "diagnostics"))]
        {
            *root_srv_cache_mask = [0; 2];
            indirect_args_cache.list_id = 0;
            indirect_count_cache.list_id = 0;
            *draw_state_gen = 0;
            last_draw.valid = false;
            *last_draw_prev = (0, 0, 0, 0);
        }
    }

    /// Wave D.2: fast O(1) cached `retained_bytes()` for `list::recycle_batch`,
    /// recomputing the full 45-field capacity walk on the 1st reset and every
    /// 16th reset thereafter.
    #[inline]
    pub(crate) fn retained_bytes_cached(&mut self) -> usize {
        if self.cached_retained_bytes == 0 || self.retained_age >= 15 {
            self.cached_retained_bytes = self.retained_bytes();
            self.retained_age = 0;
        } else {
            self.retained_age += 1;
        }
        self.cached_retained_bytes
    }

    /// Estimated retained allocation bytes after `clear`, including nested
    /// descriptor-table scratch. This is used only when recycling a state.
    pub(crate) fn retained_bytes(&self) -> usize {
        let mut bytes = std::mem::size_of::<Self>()
            + retained_vec_bytes(&self.graphics)
            + retained_vec_bytes(&self.compute)
            + retained_vec_bytes(&self.targets)
            + retained_vec_bytes(&self.target_handles)
            + retained_vec_bytes(&self.target_views)
            + retained_vec_bytes(&self.viewports)
            + retained_vec_bytes(&self.scissors)
            + retained_vec_bytes(&self.dynamic)
            + retained_vec_bytes(&self.held)
            + self.sent.retained_bytes()
            + retained_vec_bytes(&self.root_constants[0])
            + retained_vec_bytes(&self.root_constants[1])
            + self.root_constants.iter().flatten().map(RootConstants::retained_bytes).sum::<usize>()
            + retained_vec_bytes(&self.root_uav_slots)
            + retained_vec_bytes(&self.table_slots[0])
            + retained_vec_bytes(&self.table_slots[1])
            + self.persistent.retained_bytes()
            + retained_vec_bytes(&self.built_pool)
            + retained_vec_bytes(&self.singles.1)
            + self.byte_views.retained_bytes()
            + self.const_views.retained_bytes()
            + retained_vec_bytes(&self.list_views)
            + retained_vec_bytes(&self.upload_blocks)
            + retained_vec_bytes(&self.scratch.values)
            + retained_vec_bytes(&self.scratch.made)
            + retained_vec_bytes(&self.scratch.addresses)
            + retained_vec_bytes(&self.scratch.constants)
            + retained_vec_bytes(&self.scratch.rtvs)
            + self.scratch.lists.as_ref().map_or(0, |l| l.retained_bytes())
            + retained_vec_bytes(&self.memo.slots)
            + retained_vec_bytes(&self.memo.dirty_slots)
            + retained_vec_bytes(&self.input_copies)
            + self.seen.retained_bytes();
        for slot in self.table_slots.iter().flatten() {
            bytes += if slot.cached_bytes != usize::MAX {
                slot.cached_bytes
            } else {
                let mut sz = std::mem::size_of::<Built>() + slot.built.retained_bytes();
                for alt in slot.alts.iter().flatten() {
                    sz += std::mem::size_of::<Built>() + alt.retained_bytes();
                }
                sz
            };
        }
        bytes += self.built_pool_bytes;
        if self.stage_bind_cache.is_some() {
            bytes += std::mem::size_of::<[[[StageBindCache; STAGE_BIND_WAYS]; 4]; 2]>();
        }
        if let Some(built) = &self.lent {
            bytes += std::mem::size_of::<Built>() + built.retained_bytes();
        }
        #[cfg(feature = "diagnostics")]
        {
            bytes += retained_vec_bytes(&self.views.bound) + retained_vec_bytes(&self.views.keys);
        }
        bytes
    }

    /// The list handed `[at, at + len)` out to the title (`list.rs`,
    /// `allocate_upload`).
    pub(crate) fn upload_block(&mut self, at: u64, len: u64) {
        if len > 0 {
            self.upload_blocks.push(UploadBlock { start: at, len, copy: None });
            self.bump_draw_state();
        }
    }

    /// Whether `address` lies in a block the list handed out.
    fn in_upload_block(&self, address: u64) -> bool {
        self.upload_blocks.iter().any(|b| b.start <= address && address - b.start < b.len)
    }

    /// For a root view at `address` inside a block the list handed out:
    /// the buffer of `list`'s upload memory that holds the block's bytes,
    /// the offset of `address` there, its host GPU address and the bytes
    /// of the block from there on. The bytes are filled when the list is
    /// submitted, once per block and host list.
    fn upload_view(&mut self, list: &HostList, address: u64) -> Option<(ID3D12Resource, u64, u64, u64)> {
        let block = self.upload_blocks.iter_mut().find(|b| b.start <= address && address - b.start < b.len)?;
        if block.copy.is_none() {
            let (buffer, offset, gpu, to) = list.scratch_view(block.len)?;
            list.defer_fill(to, block.start as *const u8, block.len as usize, crate::host::StepFrom::FillUpload);
            block.copy = Some((buffer.to_owned(), offset, gpu));
        }
        let (buffer, offset, gpu) = block.copy.as_ref()?;
        let into = address - block.start;
        #[cfg(feature = "diagnostics")]
        {
            UPLOAD_VIEWS[0].fetch_add(1, Ordering::Relaxed);
            UPLOAD_VIEWS[1].fetch_add(block.len - into, Ordering::Relaxed);
        }
        Some((buffer.clone(), offset + into, gpu + into, block.len - into))
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]). Cached via dirty bitmask and flushed lazily
    /// before graphics draws.
    pub(crate) fn set_topology(&mut self, topology: u32) {
        let host = match topology {
            RECTANGLES => 4,
            TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
                once!(topology, "topology: a console topology is drawn as a triangle list");
                4
            }
            t => t,
        };
        if self.topology_set && self.topology == topology && (self.ff_host_set & FF_TOPOLOGY) != 0 && self.host_topology == host {
            return;
        }
        self.topology = topology;
        self.topology_set = true;
        if (self.ff_host_set & FF_TOPOLOGY) == 0 || self.host_topology != host {
            self.ff_dirty |= FF_TOPOLOGY;
        } else {
            self.ff_dirty &= !FF_TOPOLOGY;
        }
        self.bump_draw_state();
    }

    /// `LARP_RT_BUILD_QUEUE=compute`: whether the currently bound pipeline has
    /// any stage that traces or reads host ray-tracing acceleration structures
    /// (cached by title pipeline pointer to avoid repeated `host_pipeline()` lookups).
    #[inline(always)]
    pub(crate) fn traces_structures(&mut self) -> bool {
        let p = self.pipeline;
        if p == 0 {
            return false;
        }
        if self.pipeline_traces.0 == p
            && self.pipeline_epoch == crate::pipeline::invalidation_epoch()
        {
            return self.pipeline_traces.1;
        }
        self.traces_structures_slow(p)
    }

    #[cold]
    #[inline(never)]
    fn traces_structures_slow(&mut self, p: usize) -> bool {
        let cur_epoch = crate::pipeline::invalidation_epoch();
        if self.pipeline_epoch != cur_epoch {
            self.resolved_pipeline = (0, None);
        }
        let traces = crate::pipeline::host_pipeline(p as This).is_some_and(|hp| hp.traces_structures);
        self.pipeline_traces = (p, traces);
        self.pipeline_epoch = cur_epoch;
        traces
    }
}

/// Per-thread 512-set x 2-way associative (1024-entry, 32 B/set) TLS cache of
/// `(title_pipeline, &'static HostPipeline)` self-invalidated on
/// `pipeline::invalidation_epoch()` or 32-frame bucket rollover.
/// Both ways of a set live in the same 32-byte half-cache-line, hits do zero
/// writes, and 1024 entries hold Vice City's full 350–600 PSO frame working set
/// without conflict thrashing into `lookup_pipeline_miss` (`0.18%` ETW on the
/// previous 32-entry direct-mapped table).
const PIPELINE_TLS_SETS: usize = 512;

struct PipelineTlsCache {
    epoch: u64,
    frame: u64,
    entries: [[(usize, Option<&'static HostPipeline>); 2]; PIPELINE_TLS_SETS],
}

impl PipelineTlsCache {
    const fn new() -> Self {
        Self {
            epoch: 0,
            frame: u64::MAX,
            entries: [[(0, None); 2]; PIPELINE_TLS_SETS],
        }
    }

    #[inline(always)]
    fn set_idx(ptr: usize) -> usize {
        // Fibonacci multiplicative hash on 64B-aligned PSO address -> top 9 bits (0..511).
        ((ptr >> 6).wrapping_mul(0x9E37_79B9_7F4A_7C15usize)) >> 55
    }
}

thread_local! {
    static PIPELINE_TLS: std::cell::UnsafeCell<PipelineTlsCache> =
        const { std::cell::UnsafeCell::new(PipelineTlsCache::new()) };
}

/// Bucket `frame` every 32 frames (~0.5 s) so `PipelineTlsCache` avoids wiping
/// its table and bouncing cross-core `p.last_used` cache lines on every frame,
/// while staying far finer than the multi-hundred-frame LRU memory-pressure
/// cutoff in `pipeline::make`.
const PIPELINE_TLS_FRAME_SHIFT: u32 = 5;

#[cold]
#[inline(never)]
fn lookup_pipeline_miss(
    pipeline: This,
    cur_epoch: u64,
    frame_bucket: u64,
) -> Option<&'static HostPipeline> {
    let resolved = crate::pipeline::bind_and_peek(pipeline);
    if let Some(h) = resolved {
        let ptr = pipeline as usize;
        PIPELINE_TLS.with(|cell| {
            // SAFETY: strictly thread-local; single non-reentrant write after `bind_and_peek`.
            unsafe {
                let cache = &mut *cell.get();
                if cache.epoch != cur_epoch || cache.frame != frame_bucket {
                    cache.entries.fill([(0, None); 2]);
                    cache.epoch = cur_epoch;
                    cache.frame = frame_bucket;
                }
                let set = &mut cache.entries[PipelineTlsCache::set_idx(ptr)];
                set[1] = set[0];
                set[0] = (ptr, Some(h));
            }
        });
    }
    resolved
}

#[inline]
fn lookup_pipeline_cached(pipeline: This, cur_epoch: u64) -> Option<&'static HostPipeline> {
    let ptr = pipeline as usize;
    if ptr == 0 {
        return None;
    }
    let frame_bucket = crate::frame::current() >> PIPELINE_TLS_FRAME_SHIFT;
    let hit = PIPELINE_TLS.with(|cell| {
        // SAFETY: strictly thread-local; no reference escapes across `bind_and_peek`.
        unsafe {
            let cache = &*cell.get();
            if cache.epoch == cur_epoch && cache.frame == frame_bucket {
                let set = &cache.entries[PipelineTlsCache::set_idx(ptr)];
                if set[0].0 == ptr {
                    return Some(set[0].1);
                }
                if set[1].0 == ptr {
                    return Some(set[1].1);
                }
            }
        }
        None
    });
    match hit {
        Some(h) => h,
        None => lookup_pipeline_miss(pipeline, cur_epoch, frame_bucket),
    }
}

#[cold]
#[inline(never)]
fn warn_bind_lists_failed_cold() {
    once!(
        "draw: dropped, its tables' lists could not be made (a table nothing described, no scratch memory or \
         no free slot)"
    );
}

#[cold]
#[inline(never)]
fn warn_bind_memory_failed_cold() {
    once!("draw: dropped, its shader reads title memory by address and no view heap holds its views");
}

#[cold]
#[inline(never)]
fn warn_unset_root_arg_cold(slot: u8, root: RootType) {
    once!(
        slot,
        root = ?root,
        "root argument: a shader reads one the title did not set, it reads 0"
    );
}

#[cold]
#[inline(never)]
fn warn_unset_root_view_cold(slot: u8) {
    once!(slot, "root view: a shader reads one the title did not set");
}

#[cold]
#[inline(never)]
fn warn_cbv_no_host_copy_cold(slot: u8) {
    once!(slot, "root view: a constant buffer view reads memory with no host copy");
}

#[cold]
#[inline(never)]
fn warn_unset_root_uav_cold(slot: u8) {
    once!(slot, "root view: a shader writes through one the title did not set");
}

#[cold]
#[inline(never)]
fn stage_lists_undescribed_cold(slot: u8, table: u64) {
    once!(
        slot,
        table = format_args!("{table:#x}"),
        "descriptor table: a draw or dispatch reads one nothing described (not the table of its \
         thread's last fill, not a persistent table), it is dropped"
    );
    crate::tablefill::add(crate::tablefill::N::Dropped, 1);
}

#[cold]
#[inline(never)]
fn stage_lists_no_chunk_cold() {
    once!("draw: dropped, a stage's table lists could not be put in one scratch chunk");
}

#[cold]
#[inline(never)]
fn stage_lists_lone_table(
    fixed_list: Option<crate::pipeline::host::FixedList>,
    host: &crate::descriptor::host::HostHeap,
    words: &mut Vec<u32>,
    starts: &mut Vec<Placed>,
) {
    if let Some(span) = fixed_list {
        let padded = span.padded(&[], host.title_null());
        words.extend_from_slice(&padded);
        starts.push(Placed {
            slot: span.slot,
            source: Source::Own(0),
            len: span.words,
            chunk: 0,
            offset: 0,
        });
    } else {
        words.push(host.title_null());
        starts.push(Placed {
            slot: 0,
            source: Source::Own(0),
            len: 1,
            chunk: 0,
            offset: 0,
        });
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn stage_lists_fast_slot_table(
    b: &Built,
    table_plan: &crate::pipeline::host::TablePlan,
    reads: Reads<'_>,
    at: At,
    slot: u8,
    len: usize,
    needs_strip: bool,
    needs_slot_views: bool,
    no_byte_slots: bool,
) -> Option<Placed> {
    if needs_strip
        && no_byte_slots
        && b.slot_chunk != 0
        && b.slot_mask == 0
        && b.slot_stripped
    {
        return Some(Placed {
            slot,
            source: Source::SlotTable(at),
            len,
            chunk: b.slot_chunk,
            offset: b.slot_offset,
        });
    }
    if needs_slot_views
        && !no_byte_slots
        && b.bytes.len() <= 64
        && b.slot_chunk != 0
        && b.slot_stripped == needs_strip
    {
        let mut need_mask = 0u64;
        for (bi, &k) in b.bytes.iter().enumerate() {
            let hit = if reads.picks.is_empty() {
                table_plan
                    .slot_and_named_bits
                    .get(k as usize / 64)
                    .is_some_and(|w| w & (1u64 << (k & 63)) != 0)
            } else {
                let slot_bit = table_plan
                    .slot_bits
                    .get(k as usize / 64)
                    .is_some_and(|w| w & (1u64 << (k & 63)) != 0);
                (table_plan.every_slot || slot_bit) && reads.has(u32::from(k))
            };
            if hit {
                need_mask |= 1u64 << bi;
            }
        }
        if need_mask == 0 && !needs_strip {
            return Some(Placed {
                slot,
                source: Source::Table(at),
                len,
                chunk: b.chunk,
                offset: b.offset,
            });
        }
        if need_mask == b.slot_mask {
            return Some(Placed {
                slot,
                source: Source::SlotTable(at),
                len,
                chunk: b.slot_chunk,
                offset: b.slot_offset,
            });
        }
    }
    None
}

impl State {
    pub(crate) fn set_pipeline(&mut self, pipeline: This) -> bool {
        let next = pipeline as usize;
        let prev = self.pipeline;
        let cur_epoch = crate::pipeline::invalidation_epoch();
        if next == prev
            && self.pipeline_epoch == cur_epoch
            && self.resolved_pipeline.0 == next
            && self.resolved_pipeline.1.is_some()
        {
            if self.quad_mask.is_some() {
                #[cfg(feature = "diagnostics")]
                if std::mem::take(&mut self.quad_unused) {
                    quad_count(QuadN::ResetUnused, 1);
                }
                self.quad_mask = None;
                self.quad_classed = None;
                self.bump_draw_state();
            }
            return false;
        }
        self.pipeline = next;
        let hp = lookup_pipeline_cached(pipeline, cur_epoch);
        if let Some(h) = hp {
            self.resolved_pipeline = (next, Some(h));
            self.pipeline_traces = (next, h.traces_structures);
        } else {
            self.resolved_pipeline = (0, None);
            self.pipeline_traces = (0, false);
        }
        self.pipeline_epoch = cur_epoch;
        self.bump_draw_state();
        // A pipeline set puts its own sample mask back on the four pixels of
        // the quad.
        #[cfg(feature = "diagnostics")]
        if std::mem::take(&mut self.quad_unused) {
            quad_count(QuadN::ResetUnused, 1);
        }
        self.quad_mask = None;
        self.quad_classed = None;
        next != prev
    }

    /// The title's quad sample mask (slot 142, vt+0x470): sixteen bits of
    /// sample enables for each pixel of a 2 x 2 quad, from the low bits up the
    /// pixels at (x even, y even), (x odd, y even), (x even, y odd) and (x odd,
    /// y odd) of the window. In place of the pipeline's sample mask until the
    /// next pipeline set. (The order of the four is inferred from the
    /// hardware's layout of these masks, not read in code.)
    pub(crate) fn set_quad_mask(&mut self, mask: u64) {
        self.quad_mask = Some(mask);
        self.quad_classed = None;
        self.bump_draw_state();
        if self.pipeline != 0 && crate::pipeline::wants_quad_prewarm(true, false) {
            crate::pipeline::prewarm_quad(self.pipeline as This);
        }
        #[cfg(feature = "diagnostics")]
        {
            quad_count(QuadN::Set, 1);
            if mask != u64::MAX {
                quad_count(QuadN::SetOther, 1);
                self.quad_unused = true;
            }
            quad_value_seen(mask);
        }
    }

    /// What the quad sample mask does to a draw with `p`.
    #[inline(always)]
    fn quad_class(&mut self, p: &HostPipeline) -> Quad {
        let Some(mask) = self.quad_mask else {
            return Quad::Whole;
        };
        // The mask and the pipeline's samples and sample mask say it all: kept
        // until the title sets either.
        let key = std::ptr::from_ref(p) as usize;
        if let Some((k, class)) = self.quad_classed
            && k == key
        {
            return class;
        }
        let class = Self::quad_class_of(mask, p);
        self.quad_classed = Some((key, class));
        class
    }

    fn quad_class_of(mask: u64, p: &HostPipeline) -> Quad {
        // Only the target's samples count: bit 0 alone for one sample.
        let all = if p.samples >= 16 { 0xffff } else { (1u32 << p.samples) - 1 };
        let fields = [0, 1, 2, 3].map(|i| (mask >> (16 * i)) as u32 & all);
        if fields.iter().all(|&f| f == p.sample_mask & all) {
            return Quad::Whole;
        }
        let pixels = fields.iter().enumerate().fold(0, |b, (i, &f)| b | u32::from(f != 0) << i);
        Quad::Pixels(pixels, fields.iter().any(|&f| f != 0 && f != all))
    }
}

/// Outcome of [`State::prepare_for`]: ready with the resolved host pipeline,
/// skipped because its quad sample mask enables no pixel (`MaskedOut` returns
/// without counting a drop or notifying occlusion queries, `#1642`), or dropped.
#[derive(Clone, Copy)]
enum Prepare {
    Ready(&'static HostPipeline),
    MaskedOut,
    Dropped,
}

impl State {
    /// Whether a draw with resolved pipeline `p` has a quad sample mask that
    /// enables no pixel and a first stage that stores nothing.
    fn is_masked_out(&mut self, p: &HostPipeline) -> bool {
        if self.quad_mask.is_none() {
            return false;
        }
        let out = matches!(self.quad_class(p), Quad::Pixels(0, _))
            && !p.stages.first().is_some_and(|s| s.translated().stores || s.translated().stores_images);
        #[cfg(feature = "diagnostics")]
        if out {
            quad_count(QuadN::Skipped, 1);
            self.quad_used();
        }
        out
    }

    /// Warm fast-path check for [`State::is_masked_out`] without blocking or
    /// queuing a cold pipeline (`#1642`). Cold pipelines are re-checked in
    /// `prepare_for` / `execute_indirect` immediately after `resolve_ready`.
    fn masked_out(&mut self) -> bool {
        if self.quad_mask.is_none() {
            return false;
        }
        let Some(p) = crate::pipeline::peek_host_pipeline(self.pipeline as This) else {
            return false;
        };
        self.is_masked_out(p)
    }

    /// The host pipeline a draw with `p`, the bound pipeline's, runs with:
    /// its quad mask variant (`crate::pipeline::quad_pipeline`) when the quad
    /// sample mask leaves out pixels of the quad, with their bits for its
    /// pixel stage; `p` itself otherwise, and while the variant is being made
    /// or when it cannot be (drawn whole, as without the mask).
    fn quad_pipeline<'p>(&mut self, p: &'p HostPipeline) -> &'p HostPipeline {
        #[cfg(feature = "diagnostics")]
        if self.quad_mask.is_some() {
            self.quad_used();
        }
        let Quad::Pixels(pixels, _partial) = self.quad_class(p) else {
            return p;
        };
        #[cfg(feature = "diagnostics")]
        {
            quad_count(QuadN::Pixels0 as usize + pixels.count_ones() as usize, 1);
            if _partial {
                quad_count(QuadN::Partial, 1);
            }
        }
        match crate::pipeline::quad_pipeline(self.pipeline as This) {
            // (the same geometry stage, or none, as the draw was checked for)
            Some(v) if v.rects == p.rects && v.mesh == p.mesh => {
                #[cfg(feature = "diagnostics")]
                quad_count(QuadN::Variant, 1);
                self.quad_bits = pixels;
                v
            }
            _ => {
                #[cfg(feature = "diagnostics")]
                quad_count(QuadN::Whole, 1);
                p
            }
        }
    }

    /// Diagnostics: a draw used the quad sample mask set last.
    #[cfg(feature = "diagnostics")]
    fn quad_used(&mut self) {
        if std::mem::take(&mut self.quad_unused) {
            quad_count(QuadN::UsedSets, 1);
        }
    }

    #[inline]
    fn clear_rect_indirect_cache(&mut self) {
        if !self.has_rect_indirect_cache {
            return;
        }
        for slot in &mut self.rect_indirect_cache {
            *slot = None;
        }
        self.has_rect_indirect_cache = false;
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        let mut next = [0usize; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                next[usize::from(samplers)] = h as usize;
            }
        }
        if next != self.heaps {
            self.heaps = next;
            self.heap_tables = Default::default();
            self.bump_draw_state();
        }
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    /// The title binds the view table at `handle` at root parameter `slot`:
    /// the slot takes what describes it (`crate::tablefill`). A table the
    /// thread has just filled is a new table with that fill's layout,
    /// whatever the slot had. With no fill before it, the address the slot
    /// had last is the table it had (the title binds a table again with no
    /// fill only within the list it filled it in) and nothing changes;
    /// another address is a persistent table's or nothing described it,
    /// and a slot nothing described asks again at its next bind (the
    /// persistent tables are read once the title has made them).
    /// Branchless 8-way AVX2 lookup for non-zero `layout` in `SlotTable::alt_layouts`
    /// (unused/reused slots always hold `0`, so matching a non-zero `layout` needs no mask).
    #[inline(always)]
    fn find_alt_layout(layouts: &[u64; SLOT_TABLE_ALTS], layout: u64) -> Option<usize> {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            use std::arch::x86_64::*;
            // SAFETY: `layouts` is `[u64; 8]` (64 bytes), and AVX2 is enabled at compile time.
            unsafe {
                let needle = _mm256_set1_epi64x(layout as i64);
                let lo = _mm256_loadu_si256(layouts.as_ptr() as *const __m256i);
                let hi = _mm256_loadu_si256(layouts.as_ptr().add(4) as *const __m256i);
                let m_lo = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(lo, needle))) as u32;
                let m_hi = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(hi, needle))) as u32;
                let mask = m_lo | (m_hi << 4);
                if mask != 0 {
                    Some(mask.trailing_zeros() as usize)
                } else {
                    None
                }
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            layouts.iter().position(|&l| l == layout)
        }
    }

    #[cold]
    #[inline(never)]
    fn grow_table_slots(slots: &mut Vec<SlotTable>, min_len: usize) {
        slots.resize_with(min_len, SlotTable::default);
    }

    #[cold]
    #[inline(never)]
    fn swap_table_alt_layout(
        at: &mut SlotTable,
        built_pool: &mut Vec<Box<Built>>,
        built_pool_bytes: &mut usize,
        layout: u64,
    ) {
        let prev_layout = at.built.layout;
        if let Some(hit_idx) = Self::find_alt_layout(&at.alt_layouts, layout) {
            if let Some(hit) = at.alts[hit_idx].as_mut() {
                std::mem::swap(&mut at.built, hit);
                at.alt_layouts[hit_idx] = prev_layout;
                at.alt_dirty_mask |= 1u8 << hit_idx;
            }
        } else if (at.alt_len as usize) < SLOT_TABLE_ALTS {
            let empty_idx = at.alt_len as usize;
            at.alt_len += 1;
            let fresh = built_pool
                .pop()
                .map(|b| {
                    let sz = std::mem::size_of::<Built>() + b.retained_bytes();
                    *built_pool_bytes = built_pool_bytes.saturating_sub(sz);
                    b
                })
                .unwrap_or_default();
            let prev = std::mem::replace(&mut at.built, fresh);
            at.alts[empty_idx] = Some(prev);
            at.alt_layouts[empty_idx] = prev_layout;
            at.alt_dirty_mask |= 1u8 << empty_idx;
        } else {
            let victim_idx = (at.alt_cursor as usize) & (SLOT_TABLE_ALTS - 1);
            at.alt_cursor = at.alt_cursor.wrapping_add(1);
            if let Some(victim) = at.alts[victim_idx].as_mut() {
                victim.made = false;
                victim.prior = false;
                std::mem::swap(&mut at.built, victim);
                at.alt_layouts[victim_idx] = prev_layout;
                at.alt_dirty_mask |= 1u8 << victim_idx;
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn set_root_table_grow(roots: &mut Vec<Root>, slot: u32, handle: u64) {
        set(roots, slot, Root::Table(handle));
    }

    #[inline(always)]
    fn apply_table_binding(&mut self, c: usize, compute: bool, slot: u32, handle: u64, layout: Option<u64>) -> bool {
        let slots = &mut self.table_slots[c];
        let s = slot as usize;
        if slots.len() <= s {
            Self::grow_table_slots(slots, s + 1);
        }
        let at = &mut slots[s];
        at.sync_gen(self.slot_table_gen);
        let mut mutated = false;
        if let Some(layout) = layout {
            mutated = true;
            at.dirty = true;
            at.cached_bytes = usize::MAX;
            if s < 64 {
                self.table_slots_dirty[c] |= 1u64 << s;
            } else {
                self.table_slots_dirty_hi = true;
            }
            let live_built = at.built.made || at.built.prior;
            if live_built && at.built.layout != 0 && layout != 0 && at.built.layout != layout {
                Self::swap_table_alt_layout(at, &mut self.built_pool, &mut self.built_pool_bytes, layout);
            }
            // Preserve `prior` across consecutive fills of the same slot before a draw
            // so double-fills still hit incremental carry builds instead of cold rebuilds.
            at.built.prior = at.built.made || at.built.prior;
            (at.table, at.described, at.built.made) = (handle, Described::Transient(layout), false);
        } else if at.table != handle || at.described == Described::None {
            mutated = true;
            at.dirty = true;
            at.cached_bytes = usize::MAX;
            if s < 64 {
                self.table_slots_dirty[c] |= 1u64 << s;
            } else {
                self.table_slots_dirty_hi = true;
            }
            // Preserve `at.built` (transient carry-build history) across interleaved
            // persistent table binds; `at.built` is only ever read for `Described::Transient`.
            (at.table, at.described) = (handle, crate::tablefill::unfilled(handle));
        }
        let roots = if compute { &mut self.compute } else { &mut self.graphics };
        if let Some(existing) = roots.get_mut(s) {
            if !matches!(*existing, Root::Table(prev) if prev == handle) {
                mutated = true;
                *existing = Root::Table(handle);
            }
        } else {
            mutated = true;
            Self::set_root_table_grow(roots, slot, handle);
        }
        mutated
    }

    pub(crate) fn set_table_with_layout(&mut self, compute: bool, slot: u32, handle: u64, layout: Option<u64>) {
        let c = usize::from(compute);
        if self.apply_table_binding(c, compute, slot, handle, layout) {
            self.mdei_table_dirty_mask[c] |= if slot < 64 { 1u64 << slot } else { u64::MAX };
            self.table_gen[c] = self.table_gen[c].wrapping_add(1);
            if !compute {
                self.bump_draw_state();
            }
        }
    }

    /// Batched table bind for the Phase 16C direct recomp tablefill bridge:
    /// `layout == 0` denotes an unfilled/persistent table (`None`), non-zero
    /// denotes a freshly filled transient table with that layout.
    pub(crate) fn set_tables_batch(&mut self, compute: bool, entries: &[crate::list::DirectTableEntry]) {
        let c = usize::from(compute);
        let mut dirty_mask = 0u64;
        let mut filled = 0u64;
        for entry in entries {
            let layout = if entry.layout != 0 {
                filled += 1;
                Some(entry.layout)
            } else {
                None
            };
            if self.apply_table_binding(c, compute, entry.slot, entry.handle, layout) {
                dirty_mask |= if entry.slot < 64 { 1u64 << entry.slot } else { u64::MAX };
            }
        }
        if filled != 0 {
            crate::tablefill::add(crate::tablefill::N::Fills, filled);
        }
        if dirty_mask != 0 {
            self.mdei_table_dirty_mask[c] |= dirty_mask;
            self.table_gen[c] = self.table_gen[c].wrapping_add(1);
            if !compute {
                self.bump_draw_state();
            }
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        self.set_table_with_layout(compute, slot, handle, crate::tablefill::noted(handle));
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64, size: u64) {
        let s = slot as usize;
        let roots = if compute { &self.compute } else { &self.graphics };
        if matches!(roots.get(s), Some(Root::View(a, sz)) if *a == address && *sz == size) {
            return;
        }
        #[cfg(not(feature = "diagnostics"))]
        if s < ROOT_SRV_CACHE_SLOTS {
            self.root_srv_cache_mask[usize::from(compute)] &= !(1u8 << s);
        }
        self.view_gen[usize::from(compute)] = self.view_gen[usize::from(compute)].wrapping_add(1);
        set(self.roots(compute), slot, Root::View(address, size));
        if !compute {
            self.bump_draw_state();
        }
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let s = slot as usize;
        let idx = usize::from(compute);
        let roots = if compute { &mut self.compute } else { &mut self.graphics };
        let fresh = !matches!(roots.get(s), Some(Root::Constants));
        if fresh {
            set(roots, slot, Root::Constants);
        }
        let store = &mut self.root_constants[idx];
        if store.len() <= s {
            store.resize_with(s + 1, RootConstants::default);
        }
        let c = &mut store[s];
        if fresh {
            c.clear();
        }
        if c.write(offset as usize, values, fresh) {
            self.constants_gen[idx] = self.constants_gen[idx].wrapping_add(1);
            if !compute {
                self.bump_draw_state();
            }
        }
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        let mut changed = false;
        for (i, v) in views.iter().enumerate() {
            let idx = start as usize + i;
            if let Some(slot) = self.vertex.get_mut(idx) {
                if *slot != *v || (self.vertex_mask & (1u32 << idx)) == 0 {
                    *slot = *v;
                    self.vertex_mask |= 1u32 << idx;
                    changed = true;
                }
            }
        }
        if changed {
            self.input_vertex = None;
            self.bump_draw_state();
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        let mut changed = false;
        let default = VertexView::default();
        for i in 0..count as usize {
            let idx = start as usize + i;
            if let Some(slot) = self.vertex.get_mut(idx) {
                if *slot != default || (self.vertex_mask & (1u32 << idx)) != 0 {
                    *slot = default;
                    self.vertex_mask &= !(1u32 << idx);
                    changed = true;
                }
            } else {
                break;
            }
        }
        if changed {
            self.input_vertex = None;
            self.bump_draw_state();
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        let next = view.copied().unwrap_or_default();
        if self.index != next {
            self.index = next;
            self.input_index = None;
            self.bump_draw_state();
        }
    }

    /// Render targets and depth: synchronously snapshots `RtvRecord`/`DsvRecord`
    /// and updates `targets`/`depth`/`targets_key`, deferring host `CreateRTV`/`CreateDSV`
    /// and `OMSetRenderTargets` until the next graphics draw (`flush_fixed_function`).
    pub(crate) fn set_targets(&mut self, handles: &[u64], depth: u64) {
        if crate::host::host().is_none() {
            return;
        }
        let mut new_views = [crate::descriptor::RtvRecord::default_zeroed(); 8];
        let mut new_views_vec: Option<Vec<crate::descriptor::RtvRecord>> = None;
        let mut count = 0usize;
        for &h in handles {
            match crate::descriptor::rtv_record(h) {
                Some(record) => {
                    if let Some(v) = new_views_vec.as_mut() {
                        v.push(record);
                    } else if count < new_views.len() {
                        new_views[count] = record;
                        count += 1;
                    } else {
                        let mut v = Vec::with_capacity(handles.len());
                        v.extend_from_slice(&new_views);
                        v.push(record);
                        new_views_vec = Some(v);
                    }
                }
                None => once!(
                    handle = format_args!("{h:#x}"),
                    "render target: no recorded view"
                ),
            }
        }
        let new_slice: &[crate::descriptor::RtvRecord] = match new_views_vec.as_deref() {
            Some(v) => v,
            None => &new_views[..count],
        };
        let new_depth = crate::descriptor::dsv_record(depth);
        self.set_targets_resolved(handles, depth, new_slice, new_depth);
    }

    /// Phase 19B: same as [`State::set_targets`] using pre-resolved CPU
    /// `RtvRecord`s captured on the title thread before async worker encoding.
    pub(crate) fn set_targets_resolved(
        &mut self,
        handles: &[u64],
        depth: u64,
        new_slice: &[crate::descriptor::RtvRecord],
        new_depth: Option<crate::descriptor::RtvRecord>,
    ) {
        let unchanged = self.targets_set
            && self.target_views.as_slice() == new_slice
            && self.depth_view == new_depth;
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        if unchanged && (self.ff_host_set & FF_TARGETS) != 0 {
            return;
        }
        self.targets_set = true;
        self.target_views.clear();
        self.target_views.extend_from_slice(new_slice);
        self.depth_view = new_depth;
        if self.depth_view.is_some_and(|record| crate::resource::depth_and_unordered(record.resource)) {
            crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
        }
        if crate::host::host().is_some() {
            self.sync_targets_metadata();
        }
        self.ff_dirty |= FF_TARGETS;
        self.bump_draw_state();
    }

    /// Updates CPU-side `self.targets`, `self.depth`, `self.depth_state`,
    /// `self.targets_key`, and `self.targets_noted` from `target_views` / `depth_view`.
    fn sync_targets_metadata(&mut self) {
        self.targets_noted = None;
        self.targets.clear();
        for record in &self.target_views {
            if crate::resource::host_resource(record.resource).is_some() {
                self.targets.push(record.resource as usize);
            }
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        if let Some(record) = self.depth_view
            && let Some(texture) = crate::resource::host_resource(record.resource)
        {
            self.depth = record.resource as usize;
            self.depth_state = depth_state(texture, record.depth_desc().as_ref());
        }
        self.targets_key = self
            .targets
            .iter()
            .fold(self.depth as u64, |key, &t| key.rotate_left(17) ^ t as u64)
            << 2
            | 2;
    }

    /// The targets the title set last, set on `list`: host views of the
    /// views its handles named then.
    fn targets_viewed(&mut self, list: &HostList) {
        let Some(host) = crate::host::host() else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        CELLS_READ.with(|c| c.set((0, 0, 0)));
        self.targets_noted = None;
        self.targets.clear();
        let mut rtvs = std::mem::take(&mut self.scratch.rtvs);
        rtvs.clear();
        // DLSS Ray Reconstruction's G-buffer (`crate::gbuffer`): single AtomicBool::load(Relaxed)
        // when DLSS-RR is off.
        let watch_gbuffer = crate::gbuffer::watching();
        let mut gbuffer = ([0u32; 9], [0usize; 8]);
        let collect_rr = crate::rr::gbuffer::active(self.target_views.len(), self.depth_view.is_some());
        let mut gb_slots = if collect_rr { Vec::with_capacity(self.target_views.len()) } else { Vec::new() };
        let mut gb_complete = true;
        let mut ui_half_counts = [0usize; 2];
        for record in &self.target_views {
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                if collect_rr {
                    gb_slots.push((0, 0));
                    if !record.resource.is_null() {
                        gb_complete = false;
                    }
                }
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets.
                // shortcut: a view without a description or a format has no
                // null view to stand for it and is left out, as before.
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    rtvs.push(host.rtv(rtvs.len() as u32, None, Some(&desc)));
                }
                continue;
            };
            ui_half_counts[usize::from(crate::ui_half::is_halved(texture))] += 1;
            if collect_rr {
                let fmt = record.desc().map_or(0, |d| d.Format.0 as u32);
                gb_slots.push((record.resource as usize, fmt));
            }
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            if watch_gbuffer
                && let Some(slot) = gbuffer.0.get_mut(rtvs.len())
            {
                *slot = record
                    .desc()
                    .map(|d| d.Format)
                    .filter(|f| f.0 != 0)
                    .unwrap_or_else(|| {
                        // SAFETY: a live texture.
                        unsafe { texture.GetDesc() }.Format
                    })
                    .0 as u32;
                gbuffer.1[rtvs.len()] = record.resource as usize;
            }
            rtvs.push(host.rtv(rtvs.len() as u32, Some(texture), record.desc().as_ref()));
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        let mut gb_depth_fmt = 0u32;
        let dsv = self.depth_view.and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            ui_half_counts[usize::from(crate::ui_half::is_halved(texture))] += 1;
            self.depth = record.resource as usize;
            let dd = record.depth_desc();
            gb_depth_fmt = dd.as_ref().map_or(0, |d| d.Format.0 as u32);
            self.depth_state = depth_state(texture, dd.as_ref());
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            Some(host.dsv(texture, dd.as_ref()))
        });
        let next_ui_halved = crate::ui_half::rescales(ui_half_counts);
        if next_ui_halved != self.ui_halved {
            self.ui_halved = next_ui_halved;
            self.ff_host_set &= !(FF_VIEWPORTS | FF_SCISSORS);
            if !self.viewports.is_empty() {
                self.ff_dirty |= FF_VIEWPORTS;
            }
            if !self.scissors.is_empty() {
                self.ff_dirty |= FF_SCISSORS;
            }
            self.bump_draw_state();
        }
        if watch_gbuffer {
            gbuffer.0[8] = u32::from(self.depth != 0);
            crate::gbuffer::targets_bound(&gbuffer.0, &gbuffer.1);
        }
        if collect_rr {
            crate::rr::gbuffer::bound(&gb_slots, self.depth, gb_depth_fmt, gb_complete);
        }
        self.targets_key = self.targets.iter().fold(self.depth as u64, |key, &t| key.rotate_left(17) ^ t as u64) << 2 | 2;
        // SAFETY: an open list; the views were just made.
        unsafe {
            list.list.OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(std::ptr::from_ref),
            )
        };
        self.scratch.rtvs = rtvs;
    }

    /// The bound targets for a zone's name (`crate::cardzones`): the size
    /// of the first one's texture (the depth texture's with none), and how
    /// many there are.
    fn targets_name(&self) -> std::borrow::Cow<'static, str> {
        let first = self.targets.first().copied().or((self.depth != 0).then_some(self.depth));
        let Some(texture) = first.and_then(|t| crate::resource::host_resource(t as crate::object::This)) else {
            return "draws, no target".into();
        };
        // SAFETY: a live host texture.
        let desc = unsafe { texture.GetDesc() };
        let depth = if self.depth != 0 { " and depth" } else { "" };
        match self.targets.len() {
            0 => format!("draws {}x{}, depth only", desc.Width, desc.Height).into(),
            1 => format!("draws {}x{}, 1 target{depth}", desc.Width, desc.Height).into(),
            n => format!("draws {}x{}, {n} targets{depth}", desc.Width, desc.Height).into(),
        }
    }

    /// Viewports, scissors, blend factor, stencil reference, depth bounds, and
    /// VRS state: cached via dirty bitmask and flushed lazily before graphics draws.
    pub(crate) fn set_viewports(&mut self, viewports: &[D3D12_VIEWPORT]) {
        if (self.ff_host_set & FF_VIEWPORTS) != 0 && viewports_eq(&self.viewports, viewports) {
            self.ff_dirty &= !FF_VIEWPORTS;
            return;
        }
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        self.ff_dirty |= FF_VIEWPORTS;
        self.bump_draw_state();
    }

    pub(crate) fn set_scissors(&mut self, rects: &[RECT]) {
        if (self.ff_host_set & FF_SCISSORS) != 0 && rects_eq(&self.scissors, rects) {
            self.ff_dirty &= !FF_SCISSORS;
            return;
        }
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        self.ff_dirty |= FF_SCISSORS;
        self.bump_draw_state();
    }

    pub(crate) fn set_blend_factor(&mut self, factor: Option<&[f32; 4]>) {
        let next = factor.copied();
        let same = match (self.blend, next) {
            (Some(a), Some(b)) => f32_array_eq(&a, &b),
            (None, None) => true,
            _ => false,
        };
        if (self.ff_host_set & FF_BLEND) != 0 && same {
            self.ff_dirty &= !FF_BLEND;
            return;
        }
        self.blend = next;
        self.ff_dirty |= FF_BLEND;
        self.bump_draw_state();
    }

    pub(crate) fn set_stencil_ref(&mut self, reference: u32) {
        if (self.ff_host_set & FF_STENCIL) != 0 && self.stencil == Some(reference) {
            self.ff_dirty &= !FF_STENCIL;
            return;
        }
        self.stencil = Some(reference);
        self.ff_dirty |= FF_STENCIL;
        self.bump_draw_state();
    }

    pub(crate) fn set_depth_bounds(&mut self, min: f32, max: f32) {
        let next = [min, max];
        if (self.ff_host_set & FF_DEPTH_BOUNDS) != 0
            && self.depth_bounds.is_some_and(|prev| f32_array_eq(&prev, &next))
        {
            self.ff_dirty &= !FF_DEPTH_BOUNDS;
            return;
        }
        self.depth_bounds = Some(next);
        self.ff_dirty |= FF_DEPTH_BOUNDS;
        self.bump_draw_state();
    }

    pub(crate) fn set_shading_rate(&mut self, base: u32, combiners: Option<[u32; 2]>) {
        let next = (base, combiners);
        // D3D12 command lists reset to 1x1 (0) + [PASSTHROUGH (0), PASSTHROUGH (0)].
        let is_default = base == 0 && combiners.is_none_or(|c| c == [0, 0]);
        if (self.ff_host_set & FF_SHADING_RATE) == 0 && is_default && self.shading_rate.is_none() {
            return;
        }
        if (self.ff_host_set & FF_SHADING_RATE) != 0 && self.shading_rate == Some(next) {
            self.ff_dirty &= !FF_SHADING_RATE;
            return;
        }
        self.shading_rate = Some(next);
        self.ff_dirty |= FF_SHADING_RATE;
        self.bump_draw_state();
    }

    /// Dimensions of the currently bound render target (or depth target /
    /// viewport fallback), used by `vrs::tile_downsample_factor` to distinguish
    /// console 8x8 tile images from already host-sized rate images.
    fn target_size(&self) -> Option<(u32, u32)> {
        let target = self
            .target_views
            .first()
            .map(|r| r.resource)
            .or_else(|| self.depth_view.map(|r| r.resource));
        if let Some(res) = target
            && let Some(host_res) = crate::resource::host_resource(res)
        {
            // SAFETY: live D3D12 resource.
            let desc = unsafe { host_res.GetDesc() };
            if desc.Width > 0 && desc.Height > 0 {
                return Some((desc.Width as u32, desc.Height));
            }
        }
        self.viewports.first().and_then(|vp| {
            let w = vp.Width.round() as u32;
            let h = vp.Height.round() as u32;
            (w > 0 && h > 0).then_some((w, h))
        })
    }

    pub(crate) fn set_shading_rate_image(&mut self, image: This) {
        let next = image as usize;
        // D3D12 command lists reset to a null shading-rate image; skip redundant null -> null.
        if next == 0 && self.shading_rate_image == 0 && self.vrs_bound.is_none() {
            self.ff_dirty &= !FF_SHADING_RATE_IMG;
            return;
        }
        self.shading_rate_image = next;
        // Clear cached downsampled image so a fresh `RSSetShadingRateImage`
        // call always re-downsamples newly written rate textures; `set_again`
        // preserves `vrs_bound` so post-cut rebinds avoid redundant compute work.
        self.vrs_bound = None;
        self.ff_dirty |= FF_SHADING_RATE_IMG;
        self.bump_draw_state();
    }

    /// Flushes a dirty `RSSetShadingRateImage` before `State::bind` so any
    /// Tier-2 8x8->16x16 compute downsample dispatch runs before the draw's
    /// heaps/root-sig/pipeline are bound.
    fn flush_shading_rate_image(&mut self, list: &HostList) {
        self.ff_dirty &= !FF_SHADING_RATE_IMG;
        if let Some(ref bound) = self.vrs_bound
            && (self.ff_host_set & FF_SHADING_RATE_IMG) == 0
            && self.shading_rate_image != 0
        {
            crate::vrs::rebind_shading_rate_image(list, bound);
            self.ff_host_set |= FF_SHADING_RATE_IMG;
            return;
        }
        let image = self.shading_rate_image as This;
        let copy = if image.is_null() {
            None
        } else {
            if crate::vrs::image_active() {
                const SHADING_RATE_SOURCE: u32 = 0x100_0000;
                crate::list::uses(list, image, SHADING_RATE_SOURCE);
            }
            crate::resource::host_copy(image)
        };
        let (downsampled, kept_heaps, bound) =
            crate::vrs::set_shading_rate_image(list, copy.as_ref(), self.target_size());
        self.vrs_bound = bound;
        self.ff_host_set |= FF_SHADING_RATE_IMG;
        if downsampled {
            if !kept_heaps {
                self.host_heaps_staged = false;
                self.host_heaps = [0; 2];
            }
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
            self.bump_draw_state();
            list.note_compute_stage();
        }
    }

    /// Flushes all remaining dirty fixed-function graphics states onto `list`.
    #[inline]
    fn flush_fixed_function(&mut self, list: &HostList) {
        let dirty = self.ff_dirty & !FF_SHADING_RATE_IMG;
        if dirty == 0 {
            return;
        }
        self.ff_dirty &= FF_SHADING_RATE_IMG;
        if (dirty & FF_TOPOLOGY) != 0 {
            let host = match self.topology {
                RECTANGLES | TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => 4,
                t => t,
            };
            // SAFETY: an open list.
            unsafe {
                list.list
                    .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
            };
            self.host_topology = host;
            self.ff_host_set |= FF_TOPOLOGY;
        }
        if (dirty & FF_TARGETS) != 0 {
            if self.targets_set {
                self.targets_viewed(list);
            } else {
                // SAFETY: an open list.
                unsafe { list.list.OMSetRenderTargets(0, None, false, None) };
            }
            self.ff_host_set |= FF_TARGETS;
        }
        if (dirty & FF_VIEWPORTS) != 0 {
            if !self.viewports.is_empty() {
                self.emit_viewports(list, &self.viewports);
            }
            self.ff_host_set |= FF_VIEWPORTS;
        }
        if (dirty & FF_SCISSORS) != 0 {
            if !self.scissors.is_empty() {
                self.emit_scissors(list, &self.scissors);
            }
            self.ff_host_set |= FF_SCISSORS;
        }
        if (dirty & FF_BLEND) != 0 {
            crate::draw::blend_factor(list, self.blend.as_ref());
            self.ff_host_set |= FF_BLEND;
        }
        if (dirty & FF_STENCIL) != 0 {
            if let Some(reference) = self.stencil {
                crate::draw::stencil_ref(list, reference);
            }
            self.ff_host_set |= FF_STENCIL;
        }
        if (dirty & FF_DEPTH_BOUNDS) != 0 {
            if let Some([min, max]) = self.depth_bounds {
                crate::draw::depth_bounds(list, min, max);
            }
            self.ff_host_set |= FF_DEPTH_BOUNDS;
        }
        if (dirty & FF_SHADING_RATE) != 0 {
            if let Some((base, combiners)) = self.shading_rate {
                crate::draw::shading_rate(list, base, combiners);
            }
            self.ff_host_set |= FF_SHADING_RATE;
        }
    }

    /// Work of the layer's recorded on the host list set its own compute root signature and
    /// pipeline (`crate::rt`): the next dispatch sets the title's again.
    pub(crate) fn host_compute_lost(&mut self) {
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
        self.bump_draw_state();
    }

    /// Work of the layer's recorded on the host list bound its own descriptor
    /// heaps and compute pipeline (`crate::rt::omm::record_prepared_on_host`).
    #[allow(dead_code)]
    pub(crate) fn host_heaps_and_compute_lost(&mut self) {
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
        self.host_heaps = [0; 2];
        self.bump_draw_state();
    }

    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is set again.
    /// The pipeline, the root signatures and the heaps are set by the next
    /// draw or dispatch (`bind`, which is told here that the host list has
    /// none); root arguments, vertex and index buffers are set by every
    /// draw anyway. The dynamic descriptor slots and the lists that name
    /// them stay: the parts before the cut have not run yet, and they are
    /// given back when the title's list has run or is reset.
    pub(crate) fn replay(&mut self, list: &HostList) {
        crate::cardzones::own(list, crate::cardzones::START);
        self.part += 1;
        self.table_slab.clear();
        // `stage_bind_cache` validates `c.part == self.part` (just incremented above),
        // so zeroing `list_id` on every cut/replay is redundant.
        for block in &mut self.upload_blocks {
            block.copy = None;
        }
        self.set_again(list);
    }

    /// Something not of ours recorded into `list` and left it in a state of
    /// its own (NGX, `crate::dlss`): as for a new list ([`Self::replay`]),
    /// the next draw or dispatch sets the heaps, root signatures and
    /// pipeline, and the fixed-function state the title set is set again.
    pub(crate) fn after_foreign(&mut self, list: &HostList) {
        self.flush_mdei(list);
        list.note_prior_indirect_hazard();
        list.set_bound_view_heap(0);
        list.note_all_stages();
        list.bump_indirect_epoch();
        self.clear_rect_indirect_cache();
        self.set_again(list);
    }

    /// After a draw recorded into `list`: where it was one of the title's
    /// final composites, larp's picture pass on its first target
    /// (`crate::postfx`), before the title draws anything more there.
    fn after_composite(&mut self, list: &HostList) {
        if !crate::postfx::on() {
            return;
        }
        let composite = crate::pipeline::host_pipeline(self.pipeline as This)
            .is_some_and(|p| p.stages.iter().any(|s| s.shader.composite));
        let Some(record) = self.target_views.first().copied().filter(|_| composite) else { return };
        let Some(target) = crate::resource::host_resource(record.resource) else { return };
        if let Some(kept_heaps) = crate::postfx::record(list, target, record.desc()) {
            if kept_heaps {
                self.set_again_after_plane_pass();
            } else {
                self.after_foreign(list);
            }
        }
    }

    /// Lighter state restoration after `record_plane_pass` when it reused the
    /// list's already-bound view heap (`PASS_STATE_KEEP_HEAPS`): preserves
    /// `host_heaps` (avoiding BOTH `SetDescriptorHeaps` GPU pipeline flushes!),
    /// compute root signature, vertex/index buffers, blend, stencil, depth
    /// bounds, and shading-rate state.
    fn set_again_after_plane_pass(&mut self) {
        self.clear_rect_indirect_cache();
        self.host_pipeline = 0;
        self.host_depth_bias = None;
        self.host_roots[0] = 0;
        self.ff_host_set &= !(FF_TARGETS | FF_TOPOLOGY | FF_VIEWPORTS | FF_SCISSORS);
        self.host_topology = 0;
        let mut dirty = FF_TARGETS;
        if self.topology_set {
            dirty |= FF_TOPOLOGY;
        }
        if !self.viewports.is_empty() {
            dirty |= FF_VIEWPORTS;
        }
        if !self.scissors.is_empty() {
            dirty |= FF_SCISSORS;
        }
        self.ff_dirty |= dirty;
        self.bump_draw_state();
    }

    /// The host list has none of the state the title set: mark all populated
    /// fixed-function states dirty so the next graphics draw flushes them
    /// lazily (zero eager host D3D12 calls if no further graphics draw runs).
    fn set_again(&mut self, _list: &HostList) {
        self.clear_rect_indirect_cache();
        self.host_pipeline = 0;
        self.host_depth_bias = None;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.host_heaps_staged = false;
        self.input_vertex = None;
        self.input_index = None;
        self.ff_host_set = 0;
        self.host_topology = 0;
        let mut dirty = FF_TARGETS; // Always restore targets (or clear to 0 targets after twin_out/foreign).
        if self.topology_set {
            dirty |= FF_TOPOLOGY;
        }
        if !self.viewports.is_empty() {
            dirty |= FF_VIEWPORTS;
        }
        if !self.scissors.is_empty() {
            dirty |= FF_SCISSORS;
        }
        if self.blend.is_some() {
            dirty |= FF_BLEND;
        }
        if self.stencil.is_some() {
            dirty |= FF_STENCIL;
        }
        if self.depth_bounds.is_some() {
            dirty |= FF_DEPTH_BOUNDS;
        }
        if self.shading_rate.is_some() {
            dirty |= FF_SHADING_RATE;
        }
        if self.vrs_bound.is_some() || self.shading_rate_image != 0 {
            dirty |= FF_SHADING_RATE_IMG;
        }
        self.ff_dirty |= dirty;
        self.bump_draw_state();
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table: outside the bound heaps, read as 0"
                    );
                    0
                }
            },
            (Some(Root::Constants), RootType::Constants) => self.root_constants[usize::from(compute)]
                .get(usize::from(slot))
                .and_then(|c| c.get(dword as usize))
                .unwrap_or(0),
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "root argument: a shader reads one the title did not set, it reads 0"
                );
                0
            }
        }
    }

    /// The title address of the ray-tracing structure the view at dword `dword` of the
    /// descriptor table of root parameter `slot` names (`crate::bvh::structure_view`).
    fn structure_view_address(&self, compute: bool, slot: u8, dword: u32) -> Option<u64> {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return None;
        };
        crate::descriptor::view(table + u64::from(dword) * 4).as_ref().and_then(crate::bvh::structure_view)
    }

    /// A user-data dword the host computes for a translated shader
    /// (`larp_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    #[inline(never)]
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use larp_shader::emit::{
            USER_GROUP_BASE, USER_MEMORY_BASE, USER_QUAD_MASK, USER_REFLECTIONS, USER_VIEW_ADDRESS,
            USER_VIEW_BIAS, USER_ZERO,
        };
        // Set between the parts of a large dispatch (`group_base`).
        if kind == USER_GROUP_BASE {
            return 0;
        }
        // Added to the row of every other user-data read on NVIDIA (`USER_ZERO`).
        if kind == USER_ZERO {
            return 0;
        }
        // The pixels of the quad the draw enables ([`State::quad_pipeline`]).
        if kind == USER_QUAD_MASK {
            return self.quad_bits;
        }
        // W2 (`LARP_REFLECTION_QUALITY`): Ray Reconstruction reflection sampling/resolve data.
        if kind == USER_REFLECTIONS {
            return self.host_word_reflections_cold(compute, dword);
        }
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        if kind == USER_VIEW_BIAS {
            // ([`view_bias`]; a bind takes it with the list's memo,
            // `State::bind`.)
            return view_bias_uncached(self.roots_ref(compute), &self.upload_blocks, slot);
        }
        if kind.wrapping_sub(larp_shader::emit::sites::USER_RTAS) < u32::from(larp_shader::emit::sites::RTAS_VIEWS) {
            // The host structure view a ray query traces (`bind` binds it); the shader
            // does not read the dword.
            return 0;
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "host value: a shader reads one this build does not know, it reads 0");
            return 0;
        }
        // The title address of the buffer view at that dword of the table,
        // or of the ray-tracing structure a view names (the passes that walk
        // structures read the view's address dwords as numbers).
        let view = match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
            _ => None,
        };
        let address = view
            .as_ref()
            .and_then(|view| {
                crate::descriptor::host::buffer_range(view)
                    .map(|range| range.0)
                    .or_else(|| crate::bvh::structure_view(view))
            })
            .unwrap_or(0);
        if address == 0 {
            once!(slot, dword, view = ?view, "buffer view address: a shader takes it of a view that is not there, it reads 0");
        }
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages of the root views the list has set made ready.
    fn memory_ready(
        &mut self,
        list: &HostList,
        compute: bool,
        writes: bool,
    ) -> Option<crate::memory::Ready> {
        let heap = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }?;
        let mut addresses = std::mem::take(&mut self.scratch.addresses);
        let mut constants = std::mem::take(&mut self.scratch.constants);
        addresses.clear();
        constants.clear();
        let root_consts = &self.root_constants[usize::from(compute)];
        for (slot, root) in self.roots_ref(compute).iter().enumerate() {
            match root {
                Root::View(address, _) => addresses.push(*address),
                Root::Constants => {
                    if let Some(values) = root_consts.get(slot) {
                        constants.extend_from_slice(values.as_slice());
                    }
                }
                _ => {}
            }
        }
        let ready = crate::memory::ready(list, heap, &addresses, &constants, writes);
        self.scratch.addresses = addresses;
        self.scratch.constants = constants;
        ready
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// Brings the host list up to date for a draw; returns [`Prepare::Ready`]
    /// with the bound `&HostPipeline` if the draw can run on the host.
    fn prepare(&mut self, list: &HostList, indexed: bool) -> Prepare {
        self.prepare_for(list, indexed, false)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    fn prepare_for(&mut self, list: &HostList, indexed: bool, mesh: bool) -> Prepare {
        let Some(p) = self.resolve_pipeline() else {
            return Prepare::Dropped;
        };
        if self.is_masked_out(p) {
            return Prepare::MaskedOut;
        }
        if p.compute || p.mesh != mesh {
            once!(mesh, "draw: a draw or mesh dispatch with another kind of pipeline is dropped");
            return Prepare::Dropped;
        }
        let mut need_ib = indexed;
        if indexed && !mesh && self.topology == RECTANGLES {
            match p.rects {
                crate::pipeline::host::RectMode::None => {
                    once!("rectangles: indexed ones not drawn");
                    return Prepare::Dropped;
                }
                crate::pipeline::host::RectMode::ExpandTriangles => {
                    need_ib = false;
                }
                crate::pipeline::host::RectMode::GeometryShader => {}
            }
        }
        if self.prepare_with_pipeline(list, p, need_ib) {
            Prepare::Ready(p)
        } else {
            Prepare::Dropped
        }
    }

    /// Runs graphics draw preparation using an already-validated `&HostPipeline`,
    /// avoiding duplicate `is_skipped`/`host_pipeline` lookups in `execute_indirect`.
    fn prepare_with_pipeline(&mut self, list: &HostList, p: &HostPipeline, indexed: bool) -> bool {
        if p.rects != crate::pipeline::host::RectMode::None && self.topology != RECTANGLES {
            // Its geometry stage or zero-GS expansion assumes rectangle lists.
            once!("rectangle pipeline: drawn with another topology");
        }
        if self.pipeline != 0 && crate::pipeline::wants_quad_prewarm(self.quad_mask.is_some(), p.mesh) {
            prewarm_quad_cold(self.pipeline as This);
        }
        let p = if self.quad_mask.is_some() { self.quad_pipeline(p) } else { p };
        match list.take_pass_state() {
            crate::host::PASS_STATE_FULL => self.set_again(list),
            crate::host::PASS_STATE_KEEP_HEAPS => self.set_again_after_plane_pass(),
            _ => {}
        }
        if (self.ff_dirty & FF_SHADING_RATE_IMG) != 0 {
            self.flush_shading_rate_image(list);
        }
        if !self.bind_inner(list, p, false, false) {
            return false;
        }
        if self.ff_dirty != 0 {
            self.flush_fixed_function(list);
        }
        if !self.input_buffers(list, p.slots, indexed) {
            return false;
        }
        self.targets_used(list);
        if crate::rt::omm::is_capture_active() {
            self.capture_omm_source_cold(p);
        }
        #[cfg(feature = "diagnostics")]
        {
            use std::hash::{Hash, Hasher};
            let mut key = std::collections::hash_map::DefaultHasher::new();
            (&self.target_handles, self.depth_handle).hash(&mut key);
            crate::barriers::drawn(list, key.finish());
        }
        true
    }

    /// The vertex buffers the pipeline's input layout reads (`slots`) and,
    /// for an indexed draw, the index buffer, on the host list, each brought
    /// up to date when the list is submitted. Recorded where the title set
    /// them anew or what a recording rests on moved ([`InputKey`]); a draw
    /// that finds both as recorded notes its use of the copies and records
    /// nothing. False if the index buffer has no host copy (the draw is
    /// dropped).
    fn input_buffers(&mut self, list: &HostList, slots: u32, indexed: bool) -> bool {
        // Mesh pipelines & vertexless draws need neither VB nor IB; skip all
        // atomic generation loads and `input_copies` iteration.
        if slots == 0 && !indexed {
            return true;
        }
        let l = &list.list;
        // Before the finds: a change they do not see moves the count after.
        let at = (list.refresh_key(), crate::descriptor::stage::seq(), crate::frame::current());
        let vertex_key = (at.0, at.1, at.2, slots);
        let index_key = (at.0, at.1, at.2, 0);
        let vertex_stands = self.input_vertex == Some(vertex_key);
        let index_stands = !indexed || self.input_index == Some(index_key);
        // What stands: its copies' use noted.
        if !self.input_copies.is_empty() {
            for (index, shadow, address, len) in &self.input_copies {
                let (stands, who) = if *index { (indexed && index_stands, Who::Index) } else { (vertex_stands, Who::Vertex) };
                // `input_vertex`/`input_index` keys include `at.2 = frame::current()`, so the
                // draw that recorded them already stamped `used_again()` this frame; only
                // copies backed by an uploaded buffer object need per-draw open-lock checks.
                if stands && (cfg!(feature = "diagnostics") || shadow.has_uploaded()) {
                    shadow.used_by(list, *address, *len, Ask::sized(who, *len));
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        INPUT_SETS[usize::from(vertex_stands && index_stands)].fetch_add(1, Ordering::Relaxed);
        if !vertex_stands {
            self.input_vertex = None;
            if !self.input_copies.is_empty() {
                self.input_copies.retain(|c| c.0);
            }
            // Whether every slot the layout reads got its host copy (one
            // without is asked again by the next draw).
            let mut whole = true;
            let count = if slots == 0 { 0 } else { (32 - slots.leading_zeros()) as usize };
            if count > 0 {
                let mut views = [std::mem::MaybeUninit::<D3D12_VERTEX_BUFFER_VIEW>::uninit(); 32];
                // SAFETY: zero-initializing only `views[..count]` (`D3D12_VERTEX_BUFFER_VIEW` is POD).
                unsafe {
                    std::ptr::write_bytes(views.as_mut_ptr(), 0, count);
                }
                let mut rem = slots;
                while rem != 0 {
                    let slot = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    let v = self.vertex[slot];
                    if v.address == 0 || v.size == 0 {
                        continue;
                    }
                    let Some(shadow) = self.memo.find_ref(v.address, u64::from(v.size), Asker::Vertex) else {
                        whole = false;
                        continue;
                    };
                    let size = backed_view_size(v.size, shadow.left(v.address));
                    if size == 0 {
                        once!("vertex buffer view: left unbound, its host copy has no bytes at the view's address");
                        whole = false;
                        continue;
                    }
                    if size < v.size {
                        once!("vertex buffer view: cut to the bytes its host copy has");
                    }
                    shadow.refresh(list, v.address, u64::from(size), Ask::sized(Who::Vertex, u64::from(size)));
                    views[slot].write(D3D12_VERTEX_BUFFER_VIEW {
                        BufferLocation: shadow.gpu(v.address),
                        SizeInBytes: size,
                        StrideInBytes: v.stride,
                    });
                    if cfg!(feature = "diagnostics") || shadow.has_uploaded() {
                        self.input_copies.push((false, std::sync::Arc::clone(shadow), v.address, u64::from(size)));
                    }
                }
                // SAFETY: `views[..count]` was zeroed and initialized; an open list with live host buffers.
                unsafe {
                    let slice = std::slice::from_raw_parts(views.as_ptr().cast::<D3D12_VERTEX_BUFFER_VIEW>(), count);
                    l.IASetVertexBuffers(0, Some(slice));
                    let track = count.min(MDEI_VBV_SLOTS_TRACKED);
                    copy_vbvs_inline(&mut self.mdei_run.last_bound_vbvs, slice, track);
                }
            }
            if whole {
                self.input_vertex = Some(vertex_key);
            }
        }
        if !index_stands {
            self.input_index = None;
            if !self.input_copies.is_empty() {
                self.input_copies.retain(|c| !c.0);
            }
            let v = self.index;
            let Some(shadow) = self.memo.find_ref(v.address, u64::from(v.size), Asker::Index) else {
                return false;
            };
            let Some(size) = index_view_size(v.size, shadow.left(v.address)) else {
                once!("index buffer view: dropped the draw, its host copy has no bytes at the view's address");
                return false;
            };
            if size < v.size {
                once!("index buffer view: cut to the bytes its host copy has");
            }
            shadow.refresh(list, v.address, u64::from(size), Ask::sized(Who::Index, u64::from(size)));
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: size,
                Format: DXGI_FORMAT(v.format as i32),
            };
            // SAFETY: an open list; the view names a live host buffer.
            unsafe { l.IASetIndexBuffer(Some(&view)) };
            self.mdei_run.last_bound_ibv = view;
            if cfg!(feature = "diagnostics") || shadow.has_uploaded() {
                self.input_copies.push((true, std::sync::Arc::clone(shadow), v.address, u64::from(size)));
            }
            self.input_index = Some(index_key);
        }
        true
    }

    /// The render targets and the depth texture noted as the draw uses
    /// them (`HostList::uses`: the title's barriers have them in the
    /// layouts it needs), unless the list's last uses are as the last note
    /// of these targets left them.
    fn targets_used(&mut self, list: &HostList) {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        const RENDER_TARGET: u32 = 0x4;
        let depth_state = if self.depth == 0 { 0 } else { self.depth_state };
        if self.targets_noted == Some((list.uses_key(), depth_state)) {
            #[cfg(feature = "diagnostics")]
            {
                drawstat::add(drawstat::TARGETS_SKIPPED, 1);
                self.check_targets(list, RENDER_TARGET, depth_state);
            }
            return;
        }
        for &t in &self.targets {
            crate::list::uses(list, t as This, RENDER_TARGET);
        }
        if self.depth != 0 {
            crate::list::uses(list, self.depth as This, depth_state);
        }
        self.targets_noted = Some((list.uses_key(), depth_state));
        #[cfg(feature = "diagnostics")]
        drawstat::add(drawstat::TARGETS_NOTED, 1);
    }

    /// Diagnostics builds, at skipped notes: each target and the
    /// depth texture looked up in the list's last uses; one whose last use
    /// is another than the draw's counted, the first 16 said.
    #[cfg(feature = "diagnostics")]
    fn check_targets(&self, list: &HostList, target_state: u32, depth_state: u32) {
        if !crate::perf_flags::diag_checks() {
            return;
        }
        use crate::descriptor::host::drawstat;
        let wanted = self
            .targets
            .iter()
            .map(|&t| (t, target_state))
            .chain((self.depth != 0).then_some((self.depth, depth_state)));
        for (t, state) in wanted {
            let Some(copy) = crate::resource::host_copy_made(t as This) else { continue };
            drawstat::add(drawstat::TARGETS_COMPARED, 1);
            let want = crate::host::use_class(crate::host::legal_for(copy.flags(), state));
            let found = list.last_use(&copy);
            if found == Some(want) {
                continue;
            }
            drawstat::add(drawstat::TARGETS_DIFFERENT, 1);
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
                tracing::warn!(
                    texture = format_args!("{t:#x}"),
                    wanted = format_args!("{want:#x}"),
                    found = ?found,
                    key = ?list.uses_key(),
                    "bind path check: a draw skipped the note of its targets with a target last used otherwise (the \
                     first 16 are said)"
                );
            }
        }
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    /// `ROOT-VIEWS-FIX-1`: resolves a `DirectConstant` root view (`t<SLOT_DIRECT_BASE+k>`
    /// or `b<SLOT_DIRECT_BASE+k>`), binding live GPU host copies for buffer views when
    /// `LARP_DIRECT_BUFFERS_HOST` is enabled (default ON) to prevent stale-CPU geometry glitches.
    fn direct_constants(
        &mut self,
        list: &HostList,
        compute: bool,
        d: larp_shader::emit::DirectConstant,
        cbv: bool,
    ) -> Option<u64> {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(d.table_param))
        else {
            return None;
        };
        let heap = match self.heaps[0] {
            0 => return None,
            h => crate::descriptor::heap(h as This),
        };
        let host = heap.host()?;
        heap.index(table)?;
        if d.entry >= entries_in(heap, table) {
            return None;
        }
        let view = crate::descriptor::view(table + u64::from(d.entry) * 32)?;
        if direct_buffers_host()
            && !matches!(view, View::Constant(..))
            && let Some(gpu) = self.direct_buffer_view(list, d, &view, cbv)
        {
            return gpu;
        }
        let (address, size) = direct_bytes(&view, d.end)?;
        if address == 0 || size == 0 {
            return None;
        }
        let key = (address, size, d.end | if cbv { DIRECT_CBV_KEY } else { 0 });
        if let Some(gpu) = self.direct.get(list.refresh_key(), key) {
            return gpu;
        }
        let at = table_constants(list, host, &mut self.memo, &mut self.fed_held_list, address, size);
        let mut keep = !matches!(at, Some(Constants::Owned(..)));
        let gpu = at
            .and_then(|at| self.direct_place(list, d, at, address, size, cbv))
            .map(|(gpu, snapshot)| {
                keep &= !snapshot;
                gpu
            });
        if keep {
            self.direct.put(key, gpu);
        }
        gpu
    }

    fn direct_buffer_view(
        &mut self,
        list: &HostList,
        d: larp_shader::emit::DirectConstant,
        view: &View,
        cbv: bool,
    ) -> Option<Option<u64>> {
        let (address, len) = crate::descriptor::host::buffer_range(view)?;
        if address == 0 || len == 0 {
            return Some(None);
        }
        let end = d.end;
        let size = len.min(u64::from(end)) as u32;
        let key = (address, size, end | DIRECT_BUFFER_KEY | if cbv { DIRECT_CBV_KEY } else { 0 });
        if let Some(gpu) = self.direct.get(list.refresh_key(), key) {
            return Some(gpu);
        }
        let (copy, at, _) = crate::descriptor::host::buffer_copy(view)?;
        readable(
            list,
            ResourceType::Srv,
            view,
            None,
            false,
            &mut self.cast_use_dirty,
            &mut self.cast_use,
            &mut self.fed_held_list,
        );
        let gpu = copy.gpu(at);
        let (gpu, keep) =
            match direct_buffer_plan(copy.left(at), len, end, gpu, cbv, direct_srv_align()) {
                Some(larp_shader::emit::DirectPlan::InPlace) => (Some(gpu), true),
                Some(larp_shader::emit::DirectPlan::Padded { copy: bytes, .. }) => {
                    let copied = list.card_constants_padded(&copy, at, bytes, u64::from(end));
                    (copied, false)
                }
                None => (None, true),
            };
        if keep {
            self.direct.put(key, gpu);
        }
        Some(gpu)
    }

    fn direct_place(
        &mut self,
        list: &HostList,
        d: larp_shader::emit::DirectConstant,
        at: Constants,
        address: u64,
        size: u32,
        cbv: bool,
    ) -> Option<(u64, bool)> {
        use larp_shader::emit::{DirectPlan, DirectSource, direct_plan};
        let (width, gpu, offset, source) = match at {
            Constants::InHeap(units) => {
                let (w, g) = crate::heapfeed::card_buffer_meta()?;
                (w, g, u64::from(units) * 16, DirectSource::Heap)
            }
            Constants::Card(_, offset, g, w) => (w, g, offset, DirectSource::Card),
            Constants::Scratch(_, offset, g, w) => (w, g, offset, DirectSource::Cpu),
            Constants::Owned(_buf, offset, g, w) => (w, g, offset, DirectSource::Copied),
        };
        let end = u64::from(d.end);
        // V3-5.5: Root CBVs require 256-byte hardware bounds alignment for tail reads.
        let alloc = if cbv { end.next_multiple_of(256) } else { end };
        let copy_max = size.min(d.end);
        let heap_cpu = source == DirectSource::Heap
            && !crate::heapfeed::overlaps_card_owned(address, u64::from(copy_max));
        let plan = direct_plan(source, width.saturating_sub(offset), size, d.end);
        match aligned_direct_plan(plan, source, gpu + offset, copy_max, cbv, heap_cpu) {
            DirectPlan::InPlace => Some((gpu + offset, false)),
            DirectPlan::Padded { copy, on_card: false } if source == DirectSource::Heap => {
                let (gpu, to) = list.scratch(alloc)?;
                if copy < alloc {
                    // SAFETY: `alloc` bytes of list scratch memory held until list reset;
                    // `0..copy` is filled from committed `heapfeed` memory at list close.
                    unsafe { std::ptr::write_bytes(to.add(copy as usize), 0, (alloc - copy) as usize) };
                }
                list.defer_heap_fill(to, address as *const u8, copy as usize);
                Some((gpu, false))
            }
            DirectPlan::Padded { copy, on_card: false } => {
                let (gpu, to) = list.scratch(alloc)?;
                // SAFETY: `alloc` bytes of list scratch memory held until list reset.
                unsafe { std::ptr::write_bytes(to, 0, alloc as usize) };
                list.defer_fill(to, address as *const u8, copy as usize, crate::host::StepFrom::FillTable);
                Some((gpu, false))
            }
            DirectPlan::Padded { copy, on_card: true } => {
                let shadow = self.memo.find_ref(address, u64::from(size), Asker::Constants)?;
                list.card_constants_padded(shadow, address, copy, alloc).map(|gpu| (gpu, true))
            }
        }
    }

    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        self.invalidate_last_draw();
        self.bind_inner(list, p, compute, true)
    }

    fn bind_inner(&mut self, list: &HostList, p: &HostPipeline, compute: bool, check_pass_state: bool) -> bool {
        let _zone = larp_tracy::zone_fine!("draw: bind (pipeline, roots, tables)");
        // `V3-4.5`: Batch all nested `ShadowDir` EBR pins inside `bind_inner` into ONE `XCHG`.
        let _dir_pin = crate::shadow::dir_pin();
        // The pass that gave a depth plane what shaders wrote to its twin
        // (`HostList::twin_out`) left the list with state of its own.
        if check_pass_state {
            match list.take_pass_state() {
                crate::host::PASS_STATE_FULL => self.set_again(list),
                crate::host::PASS_STATE_KEEP_HEAPS => self.set_again_after_plane_pass(),
                _ => {}
            }
        }
        if crate::cardzones::active() {
            self.bind_cardzones_mark(list, p, compute);
        }
        if self.cast_use_dirty {
            self.cast_use_dirty = false;
            self.cast_use.clear();
        }
        #[cfg(feature = "diagnostics")]
        self.watch_picks(p, compute);
        let variant = if compute && crate::pipeline::spec::mode() != crate::pipeline::spec::Mode::Off {
            self.bind_spec_choose(p)
        } else {
            None
        };
        let active_pso = variant.map_or(&p.pso, |v| &v.pso);
        let pso_raw = active_pso.as_raw() as usize;
        let root = p.root.as_raw() as usize;
        let bind_idx = usize::from(compute);
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them. Fast-exit when heaps, root signature, and PSO all match.
        {
            let _zp = larp_tracy::zone_fine!("bind: heaps_root_pso");
            if self.host_heaps != self.heaps
                || self.host_roots[bind_idx] != root
                || self.host_pipeline != pso_raw
                || (p.depth_bias.is_some() && self.host_depth_bias != p.depth_bias)
            {
                self.bind_heaps_root_pso_cold(list, p, active_pso, variant, pso_raw, root, compute, bind_idx);
            }
        }
        let mut bound_lists: Option<Option<BoundLists<'_>>> = None;
        let mut stage_counts: Option<Counts> = None;
        let mut stage_ctx_cache: Option<crate::descriptor::stage::StageLookupCtx> = None;
        let list_id = list.id();
        for (_stage_idx, stage) in p.stages.iter().enumerate() {
            let t = stage.translated();
            let plan = &stage.plan;
            // Diagnostics, with the fed heap's check: what the stage's roots
            // and tables ask of the fed heap is this program's.
            #[cfg(feature = "diagnostics")]
            let _fed = crate::heapfeed::Binding::stage(stage.shader.stage, &stage.shader.hash);
            #[cfg(feature = "diagnostics")]
            if plan.memory || plan.structures {
                crate::bvh::walker_bound(&stage.shader.hash);
            }
            if (stage.walks_listed || stage.heap_structures || (plan.memory && !plan.structures))
                && !check_stage_rt_guards_cold(list, stage, plan)
            {
                return false;
            }
            // W4 (`crate::w4::stand_idle_elide`): skip all per-stage binding work when the
            // stage has no user data, root views, or descriptor tables.
            if ((!plan.lists && stage.user_data.is_none_or(|(_, d)| d == 0)) || w4_stats_on_fast())
                && stage_is_idle_elided_cold(stage, plan)
            {
                continue;
            }
            let stage_stores = t.stores;
            #[cfg(feature = "diagnostics")]
            crate::nullviews::begin();
            let mut made_mask = 0u64;
            let mut made_offsets = [0u32; MADE_INLINE_SLOTS];
            let mut lists_failed = false;
            let list_view = if plan.lists {
                let bl = match bound_lists {
                    Some(bl) => bl,
                    None => {
                        let resolved = self.resolve_bound_lists_cold(list);
                        bound_lists = Some(resolved);
                        resolved
                    }
                };
                match bl {
                    None => {
                        lists_failed = true;
                        None
                    }
                    Some(bl) => {
                        #[cfg(not(feature = "diagnostics"))]
                        let stage_idx = _stage_idx;
                        #[cfg(not(feature = "diagnostics"))]
                        let cache_ways = if stage_idx < 4 { stage_cache_ways() } else { 0 };
                        #[cfg(feature = "diagnostics")]
                        let cache_hit: Option<(Arg, u64)> = None;
                        #[cfg(not(feature = "diagnostics"))]
                        let shift_epoch = if cache_ways > 0 && packed_t252_fast() {
                            bl.host.table_shift_epoch()
                        } else {
                            0
                        };
                        #[cfg(not(feature = "diagnostics"))]
                        let cache_hit = if cache_ways > 0 {
                            self.lookup_stage_bind_cache_cold(
                                list,
                                list_id,
                                bl.heap_key,
                                pso_raw,
                                bind_idx,
                                stage_idx,
                                cache_ways,
                                shift_epoch,
                                stage.fixed_list.is_some(),
                                &mut stage_counts,
                                &mut made_mask,
                                &mut made_offsets,
                            )
                        } else {
                            None
                        };
                        if let Some(view) = cache_hit {
                            let _zh = larp_tracy::zone_fine!("bind: tables_cache_hit");
                            Some(view)
                        } else {
                            let _zm = larp_tracy::zone_fine!("bind: tables_miss");
                            if !self.scratch.made.is_empty() {
                                self.scratch.made.clear();
                            }
                            #[cfg(not(feature = "diagnostics"))]
                            let shared_reads: &[crate::pipeline::host::SharedTableRead] =
                                if !compute && _stage_idx == 0 && shared_table_reads_enabled() {
                                    &p.shared_table_reads
                                } else {
                                    &[]
                                };
                            #[cfg(feature = "diagnostics")]
                            let shared_reads: &[crate::pipeline::host::SharedTableRead] = &[];
                            let view = self.table_lists(
                                list,
                                bl,
                                t,
                                plan,
                                stage.fixed_list,
                                compute,
                                stage_stores,
                                shared_reads,
                                &mut made_offsets,
                                &mut made_mask,
                                &mut stage_counts,
                                &mut stage_ctx_cache,
                            );
                            if let Some(_v) = view {
                                #[cfg(not(feature = "diagnostics"))]
                                if cache_ways > 0
                                    && let Some(now) = stage_counts
                                {
                                    self.populate_stage_bind_cache(&StageBindCacheInsert {
                                        bl,
                                        plan,
                                        compute,
                                        bind_idx,
                                        stage_idx,
                                        cache_ways,
                                        list_id,
                                        pso_raw,
                                        now,
                                        shift_epoch,
                                        list_view_ptr: _v.1,
                                        made_mask,
                                        made_offsets: &made_offsets,
                                    });
                                }
                            } else {
                                lists_failed = true;
                            }
                            view
                        }
                    }
                }
            } else {
                #[cfg(feature = "diagnostics")]
                if !plan.table_used.is_empty() {
                    crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::LIST_NONE, 1);
                }
                if !plan.table_used.is_empty() {
                    self.sampler_tables(list, &plan.table_used, compute, stage_stores);
                }
                None
            };
            #[cfg(feature = "diagnostics")]
            crate::nullviews::end(stage.shader.stage, &stage.shader.hash);
            if lists_failed {
                warn_bind_lists_failed_cold();
                return false;
            }
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let writes = t.stores;
            // Title memory by address: what the shader finds it by.
            let memory = if plan.memory {
                let _zmem = larp_tracy::zone_fine!("bind: memory_ready");
                // A shader that stores only through its views declares no copy of title memory
                // by address written (every one was, each list: GBs a frame compared on the
                // CPU).
                let writes = writes && t.stores_by_address;
                let Some(ready) = self.memory_ready(list, compute, writes) else {
                    warn_bind_memory_failed_cold();
                    return false;
                };
                Some(ready)
            } else {
                None
            };
            if let Some((param, dwords)) = stage.user_data {
                self.bind_stage_user_data(
                    list,
                    compute,
                    bind_idx,
                    param,
                    dwords as usize,
                    &t.host.user_data,
                    made_mask,
                    &made_offsets,
                    memory.as_ref(),
                );
            }
            // The layer's constants (`crate::tonemap`, `b13 space50`), where the stage's replacement binds them.
            if let Some(param) = stage.layer_constants {
                self.bind_layer_constants_cold(list, compute, param);
            }
            // Root CBV (`b13 space50`, 128 B / 32 dwords) for `larp_shader::emit::hdr_join` (`W9D-15`).
            if let Some(param) = stage.layer_constants_cbv
                && !self.bind_layer_constants_cbv_cold(list, compute, param)
            {
                return false;
            }
            // The instance arrays of the top levels bound to the structure views (`crate::rt`).
            let mut arrays = [None; larp_shader::emit::sites::RTAS_VIEWS as usize];
            if !stage.root_cbvs.is_empty()
                && !self.bind_stage_root_cbvs(list, plan, compute, &stage.root_cbvs)
            {
                return false;
            }
            // Pre-extracted layer system SRVs (`SLOT_TABLES`, `SLOT_STRIDES`, `SLOT_SHIFTS`),
            // avoiding per-slot branching and `is_rtas_slot` checks on every draw.
            if let Some(param) = stage.tables_param
                && let Some((arg, handle)) = list_view
            {
                // SAFETY: an open list; the slot/GPU address is in the bound view heap/scratch chunk.
                match arg {
                    Arg::Table => unsafe { self.sent.set_table(list, compute, param, handle) },
                    Arg::Srv => unsafe { self.sent.set_srv(list, compute, param, handle) },
                    _ => {}
                }
            }
            if let Some(param) = stage.strides_param {
                let gpu = if self.heap_tables[0].0 == list_id
                    && self.heap_tables[0].1 == self.heaps
                    && self.heap_tables[0].2 != 0
                    && Self::fast_heap_tables()
                {
                    Some(self.heap_tables[0].2)
                } else {
                    self.heap_buffers(list)
                };
                match gpu {
                    // SAFETY: an open list; the table lives as long as the heap the list holds.
                    Some(gpu) => unsafe { self.sent.set_srv(list, compute, param, gpu) },
                    None => {
                        if !self.bind_heap_table_missing_cold(list, param, compute, false) {
                            return false;
                        }
                    }
                }
            }
            if let Some(param) = stage.shifts_param {
                let gpu = if self.heap_tables[1].0 == list_id
                    && self.heap_tables[1].1 == self.heaps
                    && self.heap_tables[1].2 != 0
                    && Self::fast_heap_tables()
                {
                    Some(self.heap_tables[1].2)
                } else {
                    self.view_shifts(list)
                };
                match gpu {
                    // SAFETY: an open list; the list holds the table.
                    Some(gpu) => unsafe { self.sent.set_srv(list, compute, param, gpu) },
                    None => {
                        if !self.bind_heap_table_missing_cold(list, param, compute, true) {
                            return false;
                        }
                    }
                }
            }
            if !stage.root_srvs.is_empty()
                && !self.bind_stage_root_srvs(
                    list,
                    list_id,
                    bind_idx,
                    stage,
                    plan,
                    compute,
                    memory.as_ref(),
                    &mut arrays,
                )
            {
                return false;
            }
            if !stage.root_uavs.is_empty()
                && !self.bind_stage_root_uavs(
                    list,
                    stage,
                    compute,
                    writes,
                    memory.as_ref(),
                    &arrays,
                )
            {
                return false;
            }
        }
        #[cfg(feature = "diagnostics")]
        if self.cast_use_dirty && self.cast_use.both {
            crate::formatviews::both_ways(&p.name);
        }
        true
    }

    #[cold]
    #[inline(never)]
    fn bind_cardzones_mark(&self, list: &HostList, p: &HostPipeline, compute: bool) {
        if compute || crate::cardzones::draws_by_pipeline() {
            crate::cardzones::mark(list, p.pso.as_raw() as u64, || crate::cardzones::pipeline(p));
        } else {
            crate::cardzones::mark(list, self.targets_key | 2, || self.targets_name());
        }
    }

    #[cold]
    #[inline(never)]
    fn bind_spec_choose<'a>(&self, p: &'a HostPipeline) -> Option<&'a crate::pipeline::spec::Variant> {
        crate::pipeline::spec::Spec::choose(p, |slot, dword| {
            self.user_value(true, slot, RootType::Constants, dword)
        })
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn bind_heaps_root_pso_cold(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        active_pso: &ID3D12PipelineState,
        variant: Option<&crate::pipeline::spec::Variant>,
        pso_raw: usize,
        root: usize,
        compute: bool,
        bind_idx: usize,
    ) {
        if self.host_heaps != self.heaps {
            self.bind_descriptor_heaps(list);
        }
        let l = &list.list;
        if self.host_roots[bind_idx] != root {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
            self.host_roots[bind_idx] = root;
            self.sent.begin(compute);
        }
        if self.host_pipeline != pso_raw {
            // W4A (`crate::mesh_rest`): rest Intel Arc before leaving a mesh PSO for
            // non-mesh graphics/compute work, and note when entering a mesh PSO.
            if mesh_rest_on_fast() {
                if !compute && p.mesh {
                    list.note_mesh_pipeline();
                } else {
                    list.leave_mesh_pipeline_before_pso();
                }
            }
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(active_pso) };
            if let Some(v) = variant {
                list.keep(&v.pso);
            }
            self.host_pipeline = pso_raw;
            list.used_pipeline(p.name_id);
            match p.depth_bias {
                Some(bias) if self.host_depth_bias != Some(bias) => {
                    self.bind_depth_bias(list, bias);
                }
                None => {
                    self.host_depth_bias = None;
                }
                _ => {}
            }
        } else if let Some(bias) = p.depth_bias
            && self.host_depth_bias != Some(bias)
        {
            self.bind_depth_bias(list, bias);
        }
    }

    #[inline(always)]
    fn resolve_bound_lists_cold(&mut self, list: &HostList) -> Option<BoundLists<'static>> {
        match self.heaps[0] {
            0 => {
                warn_missing_view_heap_cold();
                None
            }
            h => {
                let heap = crate::descriptor::heap(h as This);
                heap.host().map(|host| {
                    let live = self.live.begin();
                    self.seen.begin(list, live);
                    BoundLists {
                        heap,
                        host,
                        heap_key: heap.key(),
                        staged_here: self.host_heaps_staged,
                    }
                })
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn bind_heap_table_missing_cold(
        &mut self,
        list: &HostList,
        param: u32,
        compute: bool,
        shifts: bool,
    ) -> bool {
        if shifts {
            once!("view heap: a shader reads buffers through one that is not set");
        } else {
            once!("view heap: a shader picks buffers from one that is not set");
        }
        self.bind_heap_table_zeros(list, param, compute)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn bind_stage_user_data(
        &mut self,
        list: &HostList,
        compute: bool,
        idx: usize,
        param: u32,
        dwords_usize: usize,
        user_data: &[larp_shader::emit::UserData],
        made_mask: u64,
        made_offsets: &[u32; MADE_INLINE_SLOTS],
        memory: Option<&crate::memory::Ready>,
    ) {
        let _zu = larp_tracy::zone_fine!("bind: user_data");
        if dwords_usize <= 64 {
            let mut stack_buf = std::mem::MaybeUninit::<[u32; 64]>::uninit();
            let buf_ptr = stack_buf.as_mut_ptr().cast::<u32>();
            // SAFETY: `dwords_usize <= 64`; zero only the active prefix.
            unsafe { zero_u32_inline(buf_ptr, dwords_usize) };
            let roots = if compute { &self.compute } else { &self.graphics };
            let rc = &self.root_constants[idx];
            for u in user_data {
                let val = match u.root {
                    RootType::Constants => match roots.get(usize::from(u.slot)) {
                        Some(Root::Constants) => rc
                            .get(usize::from(u.slot))
                            .and_then(|c| c.get(u.dword as usize))
                            .unwrap_or(0),
                        _ => {
                            warn_unset_root_arg_cold(u.slot, u.root);
                            0
                        }
                    },
                    RootType::Table => {
                        if (u.slot as usize) < 64 && (made_mask & (1u64 << u.slot)) != 0 {
                            if (u.slot as usize) < MADE_INLINE_SLOTS {
                                made_offsets[u.slot as usize]
                            } else {
                                find_made_offset(&self.scratch.made, u.slot)
                                    .unwrap_or_else(|| self.user_value(compute, u.slot, RootType::Table, u.dword))
                            }
                        } else {
                            self.user_value(compute, u.slot, RootType::Table, u.dword)
                        }
                    }
                    RootType::Other(larp_shader::emit::USER_ZERO | larp_shader::emit::USER_GROUP_BASE) => 0,
                    RootType::Other(larp_shader::emit::USER_VIEW_BIAS) => {
                        view_bias(roots, &self.upload_blocks, u.slot, &mut self.memo)
                    }
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, memory),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let dst_idx = u.index as usize;
                if dst_idx < dwords_usize {
                    // SAFETY: `dst_idx < dwords_usize <= 64`.
                    unsafe { buf_ptr.add(dst_idx).write(val) };
                }
            }
            // SAFETY: `buf_ptr[..dwords_usize]` was zero-initialized and updated in-bounds.
            let values = unsafe { std::slice::from_raw_parts(buf_ptr, dwords_usize) };
            // SAFETY: an open list; `values` covers the parameter.
            unsafe { self.sent.constants(list, compute, param, values) };
        } else {
            self.send_large_user_data(
                list,
                compute,
                idx,
                param,
                dwords_usize,
                user_data,
                made_mask,
                made_offsets,
                memory,
            );
        }
    }

    #[inline(never)]
    fn bind_stage_root_cbvs(
        &mut self,
        list: &HostList,
        plan: &crate::pipeline::host::Plan,
        compute: bool,
        root_cbvs: &[(u8, u32)],
    ) -> bool {
        let _zc = larp_tracy::zone_fine!("bind: root_cbvs");
        for &(slot, param) in root_cbvs {
            if larp_shader::emit::is_direct_constant_slot(slot) {
                let gpu = plan
                    .direct
                    .iter()
                    .find(|d| d.root_slot == slot)
                    .and_then(|&d| self.direct_constants(list, compute, d, true))
                    .filter(|gpu| gpu % 256 == 0)
                    .or_else(crate::shadow::zeros);
                let Some(gpu) = gpu else {
                    return false;
                };
                // SAFETY: an open list; live 256-byte aligned buffer or global zeros.
                unsafe { self.sent.set(list, compute, param, Arg::Cbv, gpu) };
                continue;
            }
            let Some(&Root::View(address, size)) = self.roots_ref(compute).get(usize::from(slot)) else {
                warn_unset_root_view_cold(slot);
                if !root_at(&mut self.sent, list, Arg::Cbv, None, param, compute) {
                    return false;
                }
                continue;
            };
            // A constant buffer view inside a block the list handed
            // out: the block's bytes (on 256 bytes of it only).
            let block = self
                .upload_view(list, address)
                .map(|(_, _, gpu, _)| gpu)
                .filter(|gpu| gpu % 256 == 0);
            let gpu = block.or_else(|| root_view(list, &mut self.memo, address, size));
            if gpu.is_none() {
                warn_cbv_no_host_copy_cold(slot);
            }
            if !root_at(&mut self.sent, list, Arg::Cbv, gpu, param, compute) {
                return false;
            }
        }
        true
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn bind_stage_root_srvs(
        &mut self,
        list: &HostList,
        list_id: u64,
        bind_idx: usize,
        stage: &crate::pipeline::host::Stage,
        plan: &crate::pipeline::host::Plan,
        compute: bool,
        memory: Option<&crate::memory::Ready>,
        arrays: &mut [Option<u64>; larp_shader::emit::sites::RTAS_VIEWS as usize],
    ) -> bool {
        const SPECIAL_SRV_MIN: u8 = larp_shader::emit::SLOT_DIRECT_BASE;
        const _: () = assert!(larp_shader::emit::SLOT_MEMORY >= SPECIAL_SRV_MIN);
        const _: () = assert!(larp_shader::emit::sites::SLOT_RTAS >= SPECIAL_SRV_MIN);
        let _zs = larp_tracy::zone_fine!("bind: root_srvs");
        #[cfg(not(feature = "diagnostics"))]
        let mut srv_epochs: Option<(u64, u64)> = None;
        #[cfg(feature = "diagnostics")]
        let _ = (list_id, bind_idx);
        for &(slot, param) in &stage.root_srvs {
            if slot >= SPECIAL_SRV_MIN {
                if !self.bind_special_root_srv(
                    list,
                    plan,
                    &stage.shader.hash,
                    compute,
                    slot,
                    param,
                    memory,
                    arrays,
                ) {
                    return false;
                }
                continue;
            }
            let Some(&Root::View(address, size)) = self.roots_ref(compute).get(usize::from(slot)) else {
                warn_unset_root_view_cold(slot);
                // A root view left unset is undefined: zeros.
                if !root_at(&mut self.sent, list, Arg::Srv, None, param, compute) {
                    return false;
                }
                continue;
            };
            #[cfg(feature = "diagnostics")]
            crate::nullviews::clear();
            // The shader adds the bytes a raw view begins early by.
            #[cfg(feature = "diagnostics")]
            let gpu = self.root_srv(list, address, size, plan.biased(slot));
            #[cfg(not(feature = "diagnostics"))]
            let gpu = self.root_srv_cached(
                list,
                list_id,
                bind_idx,
                slot,
                address,
                size,
                plan.biased(slot),
                &mut srv_epochs,
            );
            if !root_at(&mut self.sent, list, Arg::Srv, gpu, param, compute) {
                return false;
            }
            #[cfg(feature = "diagnostics")]
            crate::nullviews::root_made(stage.shader.stage, &stage.shader.hash);
        }
        true
    }

    #[inline(never)]
    fn bind_stage_root_uavs(
        &mut self,
        list: &HostList,
        stage: &crate::pipeline::host::Stage,
        compute: bool,
        writes: bool,
        memory: Option<&crate::memory::Ready>,
        arrays: &[Option<u64>; larp_shader::emit::sites::RTAS_VIEWS as usize],
    ) -> bool {
        let _zuv = larp_tracy::zone_fine!("bind: root_uavs");
        for &(slot, param) in &stage.root_uavs {
            if crate::rt::is_positions_slot(slot)
                || slot == larp_shader::emit::sites::SLOT_RT_COUNTS
                || slot == larp_shader::emit::SLOT_FAULTS
            {
                if !self.bind_special_root_uav(list, compute, slot, param, memory, arrays) {
                    return false;
                }
                continue;
            }
            let address = match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address, _)) => Some(address),
                _ => {
                    warn_unset_root_uav_cold(slot);
                    None
                }
            };
            #[cfg(feature = "diagnostics")]
            crate::nullviews::clear();
            if !self.root_uav(list, address, param, compute, writes) {
                return false;
            }
            #[cfg(feature = "diagnostics")]
            crate::nullviews::root_made(stage.shader.stage, &stage.shader.hash);
        }
        true
    }

    #[cold]
    #[inline(never)]
    fn host_word_reflections_cold(&self, compute: bool, dword: u32) -> u32 {
        use larp_shader::emit::{
            REFLECTION_FRAME, REFLECTION_LAYER_SIZE, REFLECTION_OPAQUE_SIZE, REFLECTION_RATES,
        };
        match dword {
            REFLECTION_FRAME => crate::frame::current() as u32,
            REFLECTION_RATES => reflection_rates_word(),
            REFLECTION_OPAQUE_SIZE => {
                if reflection_rates_word() == 0 {
                    0
                } else {
                    self.reflection_table_texture_size(compute, &[120, 136])
                }
            }
            REFLECTION_LAYER_SIZE => {
                if reflection_rates_word() == 0 {
                    0
                } else {
                    self.reflection_table_texture_size(compute, &[80, 88])
                }
            }
            _ => 0,
        }
    }

    #[cfg(not(feature = "diagnostics"))]
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn lookup_stage_bind_cache_cold(
        &mut self,
        list: &HostList,
        list_id: u64,
        heap_key: usize,
        pso_raw: usize,
        bind_idx: usize,
        stage_idx: usize,
        cache_ways: usize,
        shift_epoch: u64,
        fixed_list: bool,
        stage_counts: &mut Option<Counts>,
        made_mask: &mut u64,
        made_offsets: &mut [u32; MADE_INLINE_SLOTS],
    ) -> Option<(Arg, u64)> {
        let cache = self.stage_bind_cache.as_deref_mut()?;
        let live_serial = self.live.serial();
        let tgen = self.table_gen[bind_idx];
        let cgen = self.constants_gen[bind_idx];
        for way in 0..cache_ways {
            let c = &cache[bind_idx][stage_idx][way];
            if c.list_id == list_id
                && c.part == self.part
                && c.live == live_serial
                && c.heap_key == heap_key
                && c.pso_raw == pso_raw
                && c.stage_idx == stage_idx as u8
                && c.table_gen == tgen
                && c.shift_epoch == shift_epoch
                && (!c.has_indexed || c.constants_gen == cgen)
            {
                let now = match *stage_counts {
                    Some(now) => now,
                    None => {
                        let moved = crate::descriptor::stage::moved_domains();
                        self.seen.refreshes_now(list);
                        self.seen.textures_now(list);
                        self.seen.objects_now();
                        let now = Counts {
                            moved,
                            buffers: self.seen.buffers_emptied,
                            textures: self.seen.textures_emptied,
                            objects: self.seen.objects_emptied,
                        };
                        *stage_counts = Some(now);
                        now
                    }
                };
                if c.counts == now {
                    let mut p_ok = true;
                    for &(pi, pw) in &c.persistent[..usize::from(c.persistent_len)] {
                        if crate::tablefill::writes(pi) != pw {
                            p_ok = false;
                            break;
                        }
                    }
                    if p_ok {
                        *made_mask = c.made_mask;
                        let made_len = usize::from(c.made_len);
                        if !self.scratch.made.is_empty() {
                            self.scratch.made.clear();
                        }
                        for &(slot, off) in &c.made[..made_len] {
                            if (slot as usize) < MADE_INLINE_SLOTS {
                                made_offsets[slot as usize] = off;
                            } else {
                                self.scratch.made.push((slot, off));
                            }
                        }
                        let arg = if fixed_list { Arg::Srv } else { Arg::Table };
                        let ptr = c.list_view_ptr;
                        if way > 0 {
                            cache[bind_idx][stage_idx].swap(0, way);
                        }
                        return Some((arg, ptr));
                    }
                }
            }
        }
        None
    }

    #[cold]
    #[inline(never)]
    fn bind_layer_constants_cold(&mut self, list: &HostList, compute: bool, param: u32) {
        let values = crate::tonemap::constants();
        crate::tonemap::DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: an open list; `values` covers the parameter.
        unsafe { self.sent.constants(list, compute, param, &values) };
    }

    #[cold]
    #[inline(never)]
    fn bind_layer_constants_cbv_cold(&mut self, list: &HostList, compute: bool, param: u32) -> bool {
        let mut cb = [0u32; 32];
        cb[..16].copy_from_slice(&crate::tonemap::constants());
        if crate::hdr::vignette_off() {
            cb[25] = 1.0f32.to_bits();
        }
        let Some((_, _, gpu, to)) = list.scratch_view_aligned(256, 256) else {
            return false;
        };
        // SAFETY: 256-byte aligned scratch allocation of 256 bytes; `cb` fills the first
        // 128 bytes and the trailing 128-byte pad is zeroed in ascending order.
        unsafe {
            std::ptr::copy_nonoverlapping(cb.as_ptr().cast::<u8>(), to, std::mem::size_of_val(&cb));
            std::ptr::write_bytes(to.add(128), 0, 128);
            self.sent.set(list, compute, param, Arg::Cbv, gpu);
        }
        crate::tonemap::DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }

    /// Outlined cold path for `SetDescriptorHeaps` (1-2 calls per command list;
    /// keeps `[Option<ID3D12DescriptorHeap>; 2]` COM clone/drop glue out of `bind_inner`).
    #[cold]
    #[inline(never)]
    fn bind_descriptor_heaps(&mut self, list: &HostList) {
        let mut heaps: [Option<ID3D12DescriptorHeap>; 2] = [None, None];
        let mut n = 0usize;
        let mut staged0 = false;
        for (hi, &h) in self.heaps.iter().enumerate() {
            if h != 0
                && let Some(host_heap) = crate::descriptor::heap(h as This).host()
            {
                if hi == 0 {
                    staged0 = crate::descriptor::stage::region_in(&host_heap.heap);
                }
                list.keep(&host_heap.heap);
                if n < heaps.len() {
                    heaps[n] = Some(host_heap.heap.clone());
                    n += 1;
                }
            }
        }
        // SAFETY: an open list and shader-visible heaps.
        unsafe { list.list.SetDescriptorHeaps(&heaps[..n]) };
        list.set_bound_view_heap(self.heaps[0]);
        self.host_heaps = self.heaps;
        self.host_heaps_staged = staged0;
        self.host_roots = [0; 2];
    }

    #[cold]
    #[inline(never)]
    fn bind_depth_bias(&mut self, list: &HostList, bias: [f32; 3]) {
        if let Some(list9) = list.list9.as_ref() {
            // SAFETY: an open list and a dynamic-depth-bias pipeline (`D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS`).
            unsafe { list9.RSSetDepthBias(bias[0], bias[1], bias[2]) };
            self.host_depth_bias = Some(bias);
        }
    }

    /// Outlined `StageBindCache` miss insertion path passed via a single
    /// register reference (zero Win64 stack-arg spills; reduces `bind_inner` L1I/iTLB pressure).
    #[cfg(not(feature = "diagnostics"))]
    #[cold]
    #[inline(never)]
    fn populate_stage_bind_cache(&mut self, ins: &StageBindCacheInsert<'_>) {
        let StageBindCacheInsert {
            bl,
            plan,
            compute,
            bind_idx,
            stage_idx,
            cache_ways,
            list_id,
            pso_raw,
            now,
            shift_epoch,
            list_view_ptr,
            made_mask,
            made_offsets,
        } = *ins;
        let mut made_cache_inline: [(u8, u32); STAGE_BIND_MADE_MAX] = [(0, 0); STAGE_BIND_MADE_MAX];
        let mut made_cache_len: usize = 0;
        let mut bits = made_mask;
        while bits != 0 {
            let slot = bits.trailing_zeros() as u8;
            bits &= bits - 1;
            if made_cache_len >= STAGE_BIND_MADE_MAX {
                return;
            }
            let off = if (slot as usize) < MADE_INLINE_SLOTS {
                made_offsets[slot as usize]
            } else {
                match find_made_offset(&self.scratch.made, slot) {
                    Some(off) => off,
                    None => return,
                }
            };
            made_cache_inline[made_cache_len] = (slot, off);
            made_cache_len += 1;
        }
        let mut p_len = 0usize;
        let mut p_arr = [(0u32, 0u64); STAGE_BIND_PERSISTENT_MAX];
        let mut has_indexed = false;
        let slots_ref = &self.table_slots[bind_idx];
        let roots_ref = self.roots_ref(compute);
        for tp in &plan.tables {
            if !tp.indexed.is_empty() {
                has_indexed = true;
            }
            if let Some(&Root::Table(table)) = roots_ref.get(usize::from(tp.slot))
                && bl.heap.index(table).is_some()
                && let Some(s) = slots_ref
                    .get(usize::from(tp.slot))
                    .filter(|s| s.state_gen == self.slot_table_gen && s.table == table)
                && let Described::Persistent(pi) = s.described
            {
                if p_len < STAGE_BIND_PERSISTENT_MAX {
                    p_arr[p_len] = (pi, crate::tablefill::writes(pi));
                    p_len += 1;
                } else {
                    return;
                }
            }
        }
        let cache = self
            .stage_bind_cache
            .get_or_insert_with(|| Box::new([[[StageBindCache::default(); STAGE_BIND_WAYS]; 4]; 2]));
        let set = &mut cache[bind_idx][stage_idx];
        if cache_ways > 1 {
            // Evict an existing slot for the same PSO if present, else shift LRU.
            let slot = (0..cache_ways)
                .find(|&w| set[w].list_id == list_id && set[w].pso_raw == pso_raw)
                .unwrap_or(cache_ways - 1);
            for w in (1..=slot).rev() {
                set[w] = set[w - 1];
            }
        }
        set[0] = StageBindCache {
            list_id,
            part: self.part,
            live: self.live.serial(),
            heap_key: bl.heap_key,
            pso_raw,
            stage_idx: stage_idx as u8,
            table_gen: self.table_gen[bind_idx],
            constants_gen: self.constants_gen[bind_idx],
            has_indexed,
            counts: now,
            shift_epoch,
            persistent_len: p_len as u8,
            persistent: p_arr,
            list_view_ptr,
            made_mask,
            made_len: made_cache_len as u8,
            made: made_cache_inline,
        };
    }

    /// Outlined rare `> 64` dwords `user_data` path (keeps `bind_inner` compact in L1I).
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn send_large_user_data(
        &mut self,
        list: &HostList,
        compute: bool,
        idx: usize,
        param: u32,
        dwords_usize: usize,
        user_data: &[larp_shader::emit::UserData],
        made_mask: u64,
        made_offsets: &[u32; MADE_INLINE_SLOTS],
        memory: Option<&crate::memory::Ready>,
    ) {
        let mut v = std::mem::take(&mut self.scratch.values);
        v.clear();
        v.resize(dwords_usize, 0);
        for u in user_data {
            let val = match u.root {
                RootType::Constants => {
                    let roots = if compute { &self.compute } else { &self.graphics };
                    match roots.get(usize::from(u.slot)) {
                        Some(Root::Constants) => self.root_constants[idx]
                            .get(usize::from(u.slot))
                            .and_then(|c| c.get(u.dword as usize))
                            .unwrap_or(0),
                        _ => {
                            once!(
                                u.slot,
                                root = ?u.root,
                                "root argument: a shader reads one the title did not set, it reads 0"
                            );
                            0
                        }
                    }
                }
                RootType::Table => {
                    if (u.slot as usize) < 64 && (made_mask & (1u64 << u.slot)) != 0 {
                        if (u.slot as usize) < MADE_INLINE_SLOTS {
                            made_offsets[u.slot as usize]
                        } else {
                            find_made_offset(&self.scratch.made, u.slot)
                                .unwrap_or_else(|| self.user_value(compute, u.slot, RootType::Table, u.dword))
                        }
                    } else {
                        self.user_value(compute, u.slot, RootType::Table, u.dword)
                    }
                }
                RootType::Other(larp_shader::emit::USER_VIEW_BIAS) => {
                    let roots = if compute { &self.compute } else { &self.graphics };
                    view_bias(roots, &self.upload_blocks, u.slot, &mut self.memo)
                }
                RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, memory),
                _ => self.user_value(compute, u.slot, u.root, u.dword),
            };
            v[u.index as usize] = val;
        }
        // SAFETY: an open list; `v` covers the parameter.
        unsafe { self.sent.constants(list, compute, param, &v) };
        self.scratch.values = v;
    }

    /// Outlined special system root-SRV binder (`SLOT_DIRECT_BASE`, `SLOT_MEMORY`, `SLOT_RTAS`).
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn bind_special_root_srv(
        &mut self,
        list: &HostList,
        plan: &crate::pipeline::host::Plan,
        shader_hash: &str,
        compute: bool,
        slot: u8,
        param: u32,
        memory: Option<&crate::memory::Ready>,
        arrays: &mut [Option<u64>; larp_shader::emit::sites::RTAS_VIEWS as usize],
    ) -> bool {
        const RTAS_SLOT_END: u8 = larp_shader::emit::sites::SLOT_RTAS + larp_shader::emit::sites::RTAS_VIEWS;
        if larp_shader::emit::is_direct_constant_slot(slot) {
            let gpu = plan
                .direct
                .iter()
                .find(|d| d.root_slot == slot)
                .and_then(|&d| self.direct_constants(list, compute, d, false));
            return root_at(&mut self.sent, list, Arg::Srv, gpu, param, compute);
        }
        if slot == larp_shader::emit::SLOT_MEMORY {
            if let Some(m) = memory {
                // SAFETY: an open list; the directory lives as long as the process and the list holds it.
                unsafe { self.sent.set_srv(list, compute, param, m.directory) };
            }
            return true;
        }
        if slot >= larp_shader::emit::sites::SLOT_RTAS && slot < RTAS_SLOT_END {
            let k = u32::from(slot - larp_shader::emit::sites::SLOT_RTAS);
            let title = plan.structure_user[k as usize]
                .and_then(|(s, dword)| self.structure_view_address(compute, s, dword));
            let Some((gpu, array)) = crate::rt::structure(list, title, shader_hash, k) else {
                return false;
            };
            arrays[k as usize] = Some(array);
            // SAFETY: an open list; the structure lives while the list holds it.
            unsafe { self.sent.set_srv(list, compute, param, gpu) };
        }
        true
    }

    /// Outlined special system root-UAV binder (RT positions, RT counts, page faults).
    #[cold]
    #[inline(never)]
    fn bind_special_root_uav(
        &mut self,
        list: &HostList,
        compute: bool,
        slot: u8,
        param: u32,
        memory: Option<&crate::memory::Ready>,
        arrays: &[Option<u64>; larp_shader::emit::sites::RTAS_VIEWS as usize],
    ) -> bool {
        if crate::rt::is_positions_slot(slot) {
            let gpu = match crate::rt::instances_view(slot) {
                Some(k) => arrays[k],
                None => crate::rt::pool(),
            };
            let Some(gpu) = gpu else {
                once!(slot, "dispatch: dropped, its shader reads positions the host side does not have (or its structure view is not bound)");
                return false;
            };
            list.note_rt_read();
            // SAFETY: an open list; the pool lives as long as the process, the array while the list holds it.
            unsafe { self.sent.set(list, compute, param, Arg::Uav, gpu) };
            return true;
        }
        if slot == larp_shader::emit::sites::SLOT_RT_COUNTS {
            let Some(gpu) = crate::rt::counters() else { return false };
            list.note_rt_read();
            // SAFETY: an open list; the buffer lives as long as the process.
            unsafe { self.sent.set(list, compute, param, Arg::Uav, gpu) };
            return true;
        }
        if slot == larp_shader::emit::SLOT_FAULTS
            && let Some(m) = memory
        {
            // SAFETY: an open list; the buffer lives as long as the process and the list holds it.
            unsafe { self.sent.set(list, compute, param, Arg::Uav, m.faults) };
        }
        true
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer.
    fn root_uav(&mut self, list: &HostList, address: Option<u64>, param: u32, compute: bool, writes: bool) -> bool {
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        let find = |a: u64| {
            // W8A-8 (`03-gimzzy efeb417c`): Leave uploaded class before root-UAV lookup when written.
            if writes {
                crate::bufobj::shader_writable(a as usize, 1);
            }
            let s = crate::shadow::find(a, 1)?;
            let flags = s.host_shape().1;
            if flags.0 & UNORDERED == 0 {
                once!("root UAV: of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a);
            #[cfg(feature = "diagnostics")]
            crate::rootsize::used(true, a, 0, len, s.left(a));
            s.refresh(list, a, len, Ask::sizeless(Who::RootUav));
            if writes {
                s.gpu_writes_held(list, a, len);
                if s.writes_stay() || s.owned() {
                    list.note_gpu_write(s, a, len);
                }
            }
        };
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("draw: dropped, a root UAV without a bound view heap");
            return false;
        };
        let key = (heap.key(), address.unwrap_or(0), 0);
        let (index, shadow) = match self.root_uav_slots.iter().find(|(k, _)| *k == key).map(|(_, v)| v) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
                let Some(index) = self.single(key.0, host) else {
                    return false;
                };
                #[cfg(feature = "diagnostics")]
                crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::SLOTS_ROOT_UAVS, 1);
                if let Some((a, s)) = &shadow {
                    let offset = s.offset(*a);
                    // Raw views start on 16 bytes: from the 16 bytes
                    // below, and the shader adds the rest to its offsets
                    // (`larp_shader::emit::USER_VIEW_BIAS`).
                    let bias = offset & 15;
                    let len = s.left(*a);
                    host.raw_uav_at_held(index, &s.buffer, offset - bias, len + bias);
                }
                if shadow.is_none() {
                    host.null_raw_uav_at(index);
                    #[cfg(feature = "diagnostics")]
                    if let Some(a) = address {
                        use crate::descriptor::host::buffer_null as w;
                        crate::nullviews::path(crate::nullviews::PATH_ROOT);
                        crate::nullviews::made_null(if crate::shadow::find(a, 1).is_some() { w::NOT_WRITABLE } else { w::NO_COPY });
                    }
                }
                self.root_uav_slots
                    .push((key, (index, shadow.as_ref().map(|(_, s)| s.clone()))));
                (index, shadow)
            }
        };
        if let Some((a, s)) = &shadow {
            ready(*a, s);
        }
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe { self.sent.set(list, compute, param, Arg::Table, handle.ptr) };
        true
    }

    /// The host address a root SRV at `address` is bound at
    /// ([`root_srv_at`]): of its bytes in a block the list handed out
    /// (`UploadBlock`: the block's bytes in this host list's upload memory,
    /// no copy of title memory, nothing to bring up to date), or in the
    /// title buffer's host copy, brought up to date and held by the list
    /// ([`refresh_root_srv`]); from the 16 bytes below for a shader that
    /// adds the rest (`larp_shader::emit::USER_VIEW_BIAS`). None, for
    /// zeros: a null address, no host copy, or an address not on 16 bytes
    /// of a shader that adds nothing (its every read would be shifted).
    ///
    /// A root descriptor, not a view: the title binds a root SRV at every
    /// draw by its address alone, and a descriptor is that address in the
    /// host copy, with no slot taken and no view made for a bind. Nothing
    /// bounds the shader's reads; the copy reaches to its buffer's end.
    /// shortcut: a root view has no size; without the engine's
    /// (`crate::rootsize`) all that is left of its buffer is brought up to
    /// date. (Root views were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
    /// streams of a cutscene frame reach further, and what lay past the
    /// first megabyte was never brought up to date - meshes without bodies,
    /// exploded triangles.)
    #[cfg(not(feature = "diagnostics"))]
    #[allow(clippy::too_many_arguments)]
    fn root_srv_cached(
        &mut self,
        list: &HostList,
        list_id: u64,
        bind_idx: usize,
        slot: u8,
        address: u64,
        size: u64,
        biased: bool,
        epochs: &mut Option<(u64, u64)>,
    ) -> Option<u64> {
        let (seq, opened) = *epochs.get_or_insert_with(|| (crate::descriptor::stage::seq(), crate::bufobj::opened()));
        let s_idx = slot as usize;
        if s_idx < ROOT_SRV_CACHE_SLOTS && (self.root_srv_cache_mask[bind_idx] & (1u8 << s_idx)) != 0 {
            let c = self.root_srv_cache[bind_idx][s_idx];
            if c.list_id == list_id
                && c.address == address
                && c.size == size
                && c.biased == biased
                && c.seq == seq
                && c.opened == opened
            {
                return Some(c.gpu);
            }
        }
        if crate::shadow::in_null_page(address) {
            return None;
        }
        let (gpu, offset, cacheable) = if self.in_upload_block(address) {
            let (_, offset, gpu, _) = self.upload_view(list, address)?;
            (gpu, offset, false)
        } else {
            let s = self.memo.find_ref(address, 1, Asker::RootSrv)?;
            let cacheable = s.only_held() && s.uploaded_object().is_none_or(|o| !o.lock_open());
            refresh_root_srv(list, s, address, size, s.left(address));
            (s.gpu(address), s.offset(address), cacheable)
        };
        let resolved = match (biased, offset & 15) {
            (true, bias) => Some(gpu - bias),
            (false, 0) => Some(gpu),
            (false, _) => {
                once!(address = format_args!("{address:#x}"), "root SRV: not on 16 bytes, it reads zeros");
                None
            }
        };
        if cacheable
            && s_idx < ROOT_SRV_CACHE_SLOTS
            && let Some(gpu_val) = resolved
            && crate::descriptor::stage::seq() == seq
            && crate::bufobj::opened() == opened
        {
            self.root_srv_cache[bind_idx][s_idx] = RootSrvCache {
                list_id,
                seq,
                opened,
                address,
                size,
                gpu: gpu_val,
                biased,
            };
            self.root_srv_cache_mask[bind_idx] |= 1u8 << s_idx;
        }
        resolved
    }

    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    fn root_srv(&mut self, list: &HostList, address: u64, size: u64, biased: bool) -> Option<u64> {
        #[cfg(feature = "diagnostics")]
        let null = |why: u8| {
            crate::nullviews::path(crate::nullviews::PATH_ROOT);
            crate::nullviews::made_null(why);
        };
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::buffer_null;
        if crate::shadow::in_null_page(address) {
            return None;
        }
        let (gpu, offset) = if self.in_upload_block(address) {
            let Some((_, offset, gpu, _)) = self.upload_view(list, address) else {
                #[cfg(feature = "diagnostics")]
                null(buffer_null::NO_COPY);
                return None;
            };
            (gpu, offset)
        } else {
            let Some(s) = self.memo.find_ref(address, 1, Asker::RootSrv) else {
                #[cfg(feature = "diagnostics")]
                null(buffer_null::NO_COPY);
                return None;
            };
            refresh_root_srv(list, s, address, size, s.left(address));
            (s.gpu(address), s.offset(address))
        };
        match (biased, offset & 15) {
            (true, bias) => Some(gpu - bias),
            (false, 0) => Some(gpu),
            (false, _) => {
                once!(address = format_args!("{address:#x}"), "root SRV: not on 16 bytes, it reads zeros");
                #[cfg(feature = "diagnostics")]
                null(buffer_null::ROOT_OFF_16);
                None
            }
        }
    }

    /// `LARP_FAST_HEAP_TABLES=0` disables the early `(list.id(), heaps)` cache
    /// check in `heap_buffers` and `view_shifts` (default: on).
    #[inline]
    fn fast_heap_tables() -> bool {
        crate::perf_flags::fast_heap_tables()
    }

    /// For a shader that reads buffers through descriptors from tables or
    /// the view heap: the GPU address of the bound view heap's table of raw
    /// view shifts by host slot (`larp_shader::emit::SLOT_SHIFTS`), held
    /// by `list`.
    /// Binds the buffer of zeros for `SLOT_STRIDES`/`SLOT_SHIFTS` when no view
    /// heap is set (`02-larpcity #6324`).
    fn bind_heap_table_zeros(&mut self, list: &HostList, param: u32, compute: bool) -> bool {
        let Some(gpu) = crate::shadow::heap_table_zeros() else {
            return false;
        };
        // SAFETY: an open list; the buffer of zeros lives as long as the process.
        unsafe { self.sent.set_srv(list, compute, param, gpu) };
        true
    }

    fn view_shifts(&mut self, list: &HostList) -> Option<u64> {
        let id = list.id();
        if Self::fast_heap_tables()
            && self.heap_tables[1].0 == id
            && self.heap_tables[1].1 == self.heaps
            && self.heap_tables[1].2 != 0
        {
            return Some(self.heap_tables[1].2);
        }
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.shifts_gpu()?;
        let asked = (id, self.heaps, gpu);
        if self.heap_tables[1] == asked {
            return Some(gpu);
        }
        self.heap_tables[1] = asked;
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = host.shifts_buffer()
            && list.first_use(buffer.as_raw() as usize)
        {
            list.keep(buffer);
        }
        Some(gpu)
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    fn heap_buffers(&mut self, list: &HostList) -> Option<u64> {
        let id = list.id();
        if Self::fast_heap_tables()
            && self.heap_tables[0].0 == id
            && self.heap_tables[0].1 == self.heaps
            && self.heap_tables[0].2 != 0
        {
            return Some(self.heap_tables[0].2);
        }
        let _zone = larp_tracy::zone_fine!("draw: heap buffer views pass");
        let (heap_this, heap) = self
            .heaps
            .iter()
            .copied()
            .filter(|&h| h != 0)
            .map(|h| (h as This, crate::descriptor::heap(h as This)))
            .find(|(_, h)| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        let asked = (id, self.heaps, gpu);
        if self.heap_tables[0] == asked {
            return Some(gpu);
        }
        self.heap_tables[0] = asked;
        // Record this list's BufferRead generation and retain `host.kept` even
        // when this list skips the once-per-frame pass (`#6873`).
        let _first_buffers = host.hold_buffers(list);
        // The sweep is once per list, but every bound table must live until
        // execution, including a second heap bound after the first sweep.
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        // Replay any mixed GPU/CPU gathered heap shadows onto lists that skip
        // the once-per-frame sweep (`W9C-6`; 0 ns atomic fast-skip when none exist).
        // One key per list, as textures have: no title resource is there.
        const ONCE: usize = usize::MAX - 0x5e;
        if !list.first_use(ONCE) {
            if HAS_HEAP_GATHERS.load(Ordering::Relaxed) { replay_heap_gathers_cold(list, std::ptr::from_ref(host) as usize); }
            return Some(gpu);
        }
        let frame = crate::frame::current();
        if heap_pass_async_enabled()
            && let Some(worker) = async_heap_worker()
        {
            let stamp = frame.saturating_add(1);
            list.note_heap_pass_stamp(stamp);
            if ASYNC_HEAP_CLAIMED.load(Ordering::Acquire) < stamp
                && ASYNC_HEAP_CLAIMED.fetch_max(stamp, Ordering::AcqRel) < stamp
            {
                crate::object::add_ref(heap_this);
                let old_last = {
                    let mut st = worker.state.lock().unwrap_or_else(|e| e.into_inner());
                    st.queue.push_back((heap_this as usize, stamp, frame));
                    if st.last_heap != heap_this as usize {
                        crate::object::add_ref(heap_this);
                        ASYNC_HEAP_LAST_HEAP.store(heap_this as usize, Ordering::Release);
                        std::mem::replace(&mut st.last_heap, heap_this as usize)
                    } else {
                        0
                    }
                };
                if old_last != 0 {
                    crate::descriptor::release_heap(old_last as This);
                }
                worker.work_cond.notify_one();
            } else {
                if HAS_HEAP_GATHERS.load(Ordering::Relaxed) { replay_heap_gathers_cold(list, std::ptr::from_ref(host) as usize); }
                if view_pass_catchup_enabled()
                    && ASYNC_HEAP_LAST_HEAP.load(Ordering::Acquire) != heap_this as usize
                    && host.has_buffer_changes()
                {
                    // When the active view heap matches `st.last_heap` (the 100% common single-heap
                    // case), `wait_async_heap_pass_for_submit` batches `heap_catch_up` right before
                    // `plan_card_order` / `steps` / `ExecuteCommandLists`, eliminating ~21k fragmented
                    // recording-thread catch-up lock acquisitions per 1k frames.
                    Self::heap_catch_up(heap, host, list, false);
                }
            }
            return Some(gpu);
        }
        // Synchronous fallback (`LARP_HEAP_PASS_ASYNC=0` or worker spawn failed):
        static FRAME: AtomicU64 = AtomicU64::new(0);
        static WHOLE_PASS: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let last = FRAME.load(Ordering::Acquire);
        if DEFER_HEAP_PASS.with(|d| d.get()) && last != 0 && frame <= last.saturating_add(1) {
            if HAS_HEAP_GATHERS.load(Ordering::Relaxed) { replay_heap_gathers_cold(list, std::ptr::from_ref(host) as usize); }
            return Some(gpu);
        }
        let Some(pass) = HeapPass::begin(&FRAME, &WHOLE_PASS, frame) else {
            if HAS_HEAP_GATHERS.load(Ordering::Relaxed) { replay_heap_gathers_cold(list, std::ptr::from_ref(host) as usize); }
            if view_pass_catchup_enabled() && host.has_buffer_changes() {
                Self::heap_catch_up(heap, host, list, false);
            }
            return Some(gpu);
        };
        let (spans, slots_len, started, t_collect, t_pool, t_mirror, all) = run_heap_pass_core(heap, host, frame);
        apply_heap_pass_refresh(list, &spans, frame);
        pass.finish();
        record_heap_pass_stats(frame, slots_len, &spans, started, t_collect, t_pool, t_mirror, all);
        Some(gpu)
    }

    /// `LARP_VIEW_PASS_CATCHUP` (`DropItLikeItsHot` `viewpass.rs` adapted onto
    /// `LARP_HEAP_PASS_ASYNC`): mirrors only buffer view slots written since the
    /// last sweep/catch-up, records them in [`HEAP_PICKS`], and requests their
    /// shadow refreshes on `list`. Non-blocking (`wait == false`) on recording
    /// threads so workers never convoy-stall behind `larp-heap-pass`.
    pub(crate) fn heap_catch_up(
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        list: &HostList,
        wait: bool,
    ) -> Option<usize> {
        let _zone = larp_tracy::zone_fine!("draw: heap buffer views catch-up");
        // Check `passes > 0` and drain `buffer_changes` BEFORE mirroring outside
        // `HEAP_PICKS.lock()` so `larp-heap-pass` never stalls behind serial mirroring.
        let slots = {
            let kept = if wait {
                larp_tracy::lock_mutex(&HEAP_PICKS, larp_tracy::location!("lock wait: HEAP_PICKS"))
            } else {
                match HEAP_PICKS.try_lock() {
                    Ok(kept) => kept,
                    Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                    Err(std::sync::TryLockError::WouldBlock) => return None,
                }
            };
            let Some(picks) = kept.as_ref().and_then(|m| m.get(&(std::ptr::from_ref(host) as usize))) else {
                return None;
            };
            if picks.passes == 0 {
                return None;
            }
            host.buffer_changes()
        };
        if slots.is_empty() {
            return Some(0);
        }
        // Mirror slots completely unlocked (using `HeapMirrorPool` if >= 512 slots!).
        let mut results: Vec<SlotMirror> = Vec::with_capacity(slots.len());
        if slots.len() >= 512 && heap_pass_parallel_enabled() {
            results.resize_with(slots.len(), || SlotMirror::Replace { picked: None, retry: false });
            HeapMirrorPool::get().run(heap, host, &slots, &mut results);
        } else {
            let _walk = crate::descriptor::host::HeapPassWalk::enter();
            let _retire_batch = crate::descriptor::host::batch_retire_guard();
            for &index in &slots {
                results.push(mirror_heap_slot(heap, host, index));
            }
        }
        let mut asks = Vec::new();
        let mut seen_only_held = crate::host::FastSet::default();
        {
            let mut kept = larp_tracy::lock_mutex(&HEAP_PICKS, larp_tracy::location!("lock wait: HEAP_PICKS"));
            if let Some(picks) = kept.as_mut().and_then(|m| m.get_mut(&(std::ptr::from_ref(host) as usize))) {
                for (&index, outcome) in slots.iter().zip(results.into_iter()) {
                    let SlotMirror::Replace { picked: now, retry } = outcome else {
                        continue;
                    };
                    if retry {
                        picks.retry.push(index);
                    }
                    if let Some((shadow, from, to)) = now.as_ref().and_then(|p| p.copy.as_ref()) {
                        if shadow.only_held() {
                            if seen_only_held.insert(std::sync::Arc::as_ptr(shadow) as usize) {
                                asks.push((shadow.clone(), *from, *to));
                            }
                        } else {
                            asks.push((shadow.clone(), *from, *to));
                        }
                    }
                    picks.replace(index, now);
                }
            }
        }
        for (shadow, from, to) in asks {
            shadow.refresh(list, from, to - from, Ask::sized(Who::HeapViews, to - from));
        }
        Some(slots.len())
    }

    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written.
    #[cfg(feature = "diagnostics")]
    fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants => {
                        let v: &[u32] = self.root_constants[1].get(slot).map_or(&[], RootConstants::as_slice);
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a, size) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        if *size != 0 {
                            let _ = write!(text, " of {size} bytes");
                        }
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    /// Diagnostics: a draw, dispatch or indirect execution was recorded
    /// into `list` (`compute`: with the compute roots). Its unordered access
    /// views ([`State::view_keys`]) are compared with those bound earlier in
    /// the host list (`crate::barriers` counts):
    /// - `indirect`, an indirect execution of the title's record: `None`
    ///   when clamped, else the record's range. As
    ///   [`crate::barriers::Execution`] has it: the record in a view bound
    ///   earlier in the list, and
    ///   whether a title barrier ordering execute-indirect stands after the
    ///   last such bind; or bound nowhere earlier in it.
    /// - Whether a command that may store bound one of the views earlier in
    ///   the list with no barrier call since: on the host nothing orders the
    ///   two (texture transitions the layer records at binds are not
    ///   counted as barrier calls: an upper bound).
    #[cfg(feature = "diagnostics")]
    fn note_views(&mut self, list: &HostList, compute: bool, indirect: Option<Option<(u64, u64)>>) {
        let (calls, ordering) = crate::barriers::epochs(list);
        let id = list.id();
        let mut views = std::mem::take(&mut self.views);
        if views.list != id {
            views.bound.clear();
            views.indirect = false;
            views.list = id;
        }
        views.keys.clear();
        let stores = self.view_keys(compute, &mut views.keys);
        if let Some(record) = indirect {
            use crate::barriers::Execution;
            let first = !std::mem::replace(&mut views.indirect, true);
            let e = match record {
                None => Execution::Clamped,
                Some((at, len)) => {
                    let r = ViewKey::Range(at, at.saturating_add(len.max(1)));
                    match views.bound.iter().filter(|b| b.key.meets(&r)).map(|b| b.ordering).max() {
                        Some(last) => Execution::Bound(last < ordering),
                        None => Execution::Elsewhere,
                    }
                }
            };
            crate::barriers::execution(e, first);
        }
        if views.keys.iter().any(|k| views.bound.iter().any(|b| b.stored == Some(calls) && b.key.meets(k))) {
            crate::barriers::unordered(indirect.is_some());
        }
        let Views { bound, keys, .. } = &mut views;
        for k in keys.iter() {
            match bound.iter_mut().find(|b| b.key == *k) {
                Some(b) => {
                    b.ordering = ordering;
                    if stores {
                        b.stored = Some(calls);
                    }
                }
                None => bound.push(Bound { key: *k, ordering, stored: stores.then_some(calls) }),
            }
        }
        self.views = views;
    }

    /// Diagnostics: the unordered access views the bound pipeline's stages
    /// name, into `keys`: root views by the title's address and the size
    /// its setter stored (4 bytes when none), the first view of each table
    /// entry the program reads as unordered access (buffers by the range
    /// they view, textures by resource); the layer's own slots and the views
    /// a program picks from the heap by index are not seen. Whether a stage
    /// may store.
    #[cfg(feature = "diagnostics")]
    fn view_keys(&self, compute: bool, keys: &mut Vec<ViewKey>) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let roots = self.roots_ref(compute);
        let mut stores = false;
        for stage in &p.stages {
            let t = stage.translated();
            stores |= t.stores || t.stores_images;
            for &(slot, _) in &stage.root_uavs {
                if slot >= larp_shader::emit::sites::SLOT_RTAS {
                    continue;
                }
                if let Some(&Root::View(address, size)) = roots.get(usize::from(slot)) {
                    keys.push(ViewKey::Range(address, address.saturating_add(size.max(4))));
                }
            }
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind == ResourceType::Uav) {
                let Some(&Root::Table(table)) = roots.get(usize::from(u.slot)) else {
                    continue;
                };
                let Some(view) = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) else {
                    continue;
                };
                let key = match (crate::descriptor::host::buffer_range(&view), &view) {
                    (Some((at, len)), _) => ViewKey::Range(at, at.saturating_add(len.max(1))),
                    (None, View::Unordered(r, _, desc)) => match crate::resource::buffer_bytes(*r as This) {
                        Some((base, size)) if desc.is_none() => {
                            ViewKey::Range(base as u64, (base as u64).saturating_add(size.max(1)))
                        }
                        _ => ViewKey::Texture(*r),
                    },
                    (None, View::Placed(true, _, desc)) => {
                        ViewKey::Texture((u64::from(desc[10]) | u64::from(desc[11]) << 32) as usize)
                    }
                    _ => continue,
                };
                keys.push(key);
            }
        }
        stores
    }

    /// Runs a dispatch on the host. `threads`: x, y and z count threads
    /// (`DispatchX` with the hardware's `USE_THREAD_DIMENSIONS`), else
    /// thread groups.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32, threads: bool) {
        if x == 0 || y == 0 || z == 0 {
            return;
        }
        self.flush_mdei(list);
        list.note_prior_indirect_hazard();
        self.invalidate_last_draw();
        if self.has_rect_indirect_cache {
            self.clear_rect_indirect_cache();
            list.bump_indirect_epoch();
        }
        let Some(p) = self.resolve_pipeline() else {
            note_dropped();
            if crate::pipeline::is_skipped(self.pipeline as This) {
                #[cfg(feature = "diagnostics")]
                crate::pipeline::note_drop(self.pipeline as This);
            } else if crate::pipeline::is_builder(self.pipeline as This) {
                once!("ray-tracing structure builder: a stage of the console's is dispatched (its calls are not hooked), not run");
                #[cfg(feature = "diagnostics")]
                crate::pipeline::note_why_of(
                    self.pipeline as This,
                    "a stage of the console's ray-tracing structure builder, which never runs".to_owned(),
                );
            } else {
                once!(
                    pipeline = format_args!("{:#x}", self.pipeline),
                    "dispatch: dropped, no host pipeline"
                );
                #[cfg(feature = "diagnostics")]
                {
                    crate::pipeline::note_drop(self.pipeline as This);
                    self.list_dropped_roots([x, y, z]);
                }
            }
            return;
        };
        if !p.compute {
            note_dropped();
            once!("dispatch: dropped, with a graphics pipeline");
            return;
        }
        if !crate::rt::active() && self.sky_miss_left_out(p) {
            self.clear_miss_image(list, p);
            return;
        }
        if !self.bind(list, p, true) {
            note_dropped();
            return;
        }
        let rt_synced_before = if p.ser.is_some() {
            crate::barriers::loom_dispatch_raytracing(list)
        } else {
            crate::barriers::loom_dispatch(list);
            false
        };
        self.observe_rr_dispatch(p);
        if let Some(trace) = crate::rrspec::trace_of(p) {
            self.rrspec_traced_cold(trace, p);
        }
        let asked = [x, y, z];
        let [x, y, z] = if threads { groups_of(p, asked) } else { asked };
        if crate::barriers::exposure_wait_active() {
            for stage in &p.stages {
                crate::barriers::exposure_wait(list, &stage.shader.hash);
            }
        }
        let cull_chain = (crate::host::workgraphs::ready() || cull_wait_chain_fast())
            && is_cull_chain_pipeline(p);
        if cull_chain {
            self.cull_chain_dispatched = true;
            if cull_wait_chain_fast() {
                crate::barriers::cull_chain_wait(list, false);
            }
        }
        #[cfg(feature = "diagnostics")]
        if threads {
            let all = |n: [u32; 3]| n.iter().map(|n| u64::from(*n)).product();
            crate::list::note_dispatch_x(all(asked), all([x, y, z]));
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z}"), true));
        #[cfg(feature = "diagnostics")]
        self.draw_bytes(list, None);
        #[cfg(not(feature = "diagnostics"))]
        list.note_program(|| self.program_text("dispatch"));
        #[cfg(feature = "diagnostics")]
        let recorded = self.record_before(list, true, || format!("dispatch {x}x{y}x{z}"));
        list.note_compute_work();
        let (dx, dy, dz) = if infinite_gpu_sim() == InfiniteGpuSim::Tiny {
            (1, 1, 1)
        } else {
            (x, y, z)
        };
        let native = crate::native::any_on() && self.native_dispatch(list, p, dx, dy, dz);
        let ser_dispatched = if !native && let Some(ser) = p.ser.as_ref() {
            self.dispatch_ser_cold(list, p, ser, dx, dy, dz, rt_synced_before)
        } else {
            false
        };
        if !native && !ser_dispatched {
            let max_x = if dy == 1 && dz == 1 {
                crate::hostcaps::max_1d_dispatch_size().max(crate::indirect::PART)
            } else {
                crate::indirect::PART
            };
            match group_base(p) {
                Some((param, dword)) if dx > max_x => {
                    // More than the host runs in one dimension: in parts.
                    // SAFETY: an open list with everything set; the parameter
                    // and dword are the pipeline's.
                    unsafe {
                        let mut base = 0;
                        while base < dx {
                            list.list.SetComputeRoot32BitConstant(param, base, dword);
                            list.list.Dispatch((dx - base).min(crate::indirect::PART), dy, dz);
                            base += crate::indirect::PART;
                        }
                        list.list.SetComputeRoot32BitConstant(param, 0, dword);
                    }
                    self.sent.forget(true, param);
                }
                // SAFETY: an open list with everything set.
                _ => unsafe { list.list.Dispatch(dx, dy, dz) },
            }
        }
        if p.post_temporal_barrier {
            if ser_dispatched {
                crate::barriers::raytracing_uav_sync(list);
            } else {
                crate::barriers::compute_uav_sync(list);
            }
        }
        if cull_chain && crate::cullfirst::cull_wait_chain() {
            crate::barriers::cull_chain_wait(list, true);
        }
        // Upscaler off: frame generation and sharpening from the game's TAA pass.
        if crate::gametaa::follows(p) {
            let views = self.table_views(p, true);
            crate::gametaa::after_resolve(list, self, &views);
        }
        #[cfg(feature = "diagnostics")]
        crate::passrec::after(list, recorded);
        #[cfg(feature = "diagnostics")]
        self.note_views(list, true, None);
        self.note_dispatched();
        if !crate::rt::active() {
            if let Some(role) = p.stages.first().and_then(|s| s.shader.ambient)
                && crate::ambient::on()
                && self.ambient(list, p, role)
            {
                self.host_compute_lost();
            }
            if self.sky_gather_zero(list, p) || self.gloss(list, p).is_some() {
                self.host_compute_lost();
            }
        }
    }

    /// Direct compute dispatch via Mangrove's native compute path (`crate::native`),
    /// returning true when the native (or check-mode) work was recorded into `list`.
    fn native_dispatch(&mut self, list: &HostList, p: &HostPipeline, x: u32, y: u32, z: u32) -> bool {
        use crate::native::{self, Refusal};
        let Some(i) = native::candidate(p) else { return false };
        let refuse = |why: Refusal| {
            native::refused(i, why);
            false
        };
        if let Err(why) = native::static_keys(i, p) {
            return refuse(why);
        }
        let Some((param, dwords)) = p.stages[0].user_data else { return refuse(Refusal::Interface) };
        if dwords < 8 {
            return refuse(Refusal::Interface);
        }
        if z != 1 || x == 0 || y == 0 || x > crate::indirect::PART || y > crate::indirect::PART {
            return refuse(Refusal::Shape);
        }
        let heap = match self.heaps[0] {
            0 => return refuse(Refusal::Table),
            h => crate::descriptor::heap(h as This),
        };
        for &slot in native::NATIVES[i].contract.tables {
            let Some(&Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return refuse(Refusal::Table);
            };
            if heap.index(table).is_none() {
                return refuse(Refusal::Table);
            }
        }
        for &(slot, dword) in native::NATIVES[i].contract.half_places {
            let Some(&Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return refuse(Refusal::Table);
            };
            if heap.index(table).is_none() {
                return refuse(Refusal::Table);
            }
            match half_place_format(heap, &self.live, table, dword) {
                None => return refuse(Refusal::NoView),
                // R16G16B16A16 FLOAT, UINT, SINT: four 16-bit channels, read as raw halves.
                Some(10 | 12 | 14) => {}
                Some(_) => return refuse(Refusal::Format),
            }
        }
        let mode = native::mode(i);
        let Some(pso) = native::pso(i, native::variant(i), p) else { return refuse(Refusal::Pipeline) };
        let konst = match self.native_konst(i, p) {
            Ok(k) => k,
            Err(why) => return refuse(why),
        };
        if p.stages[0].shifts_param.is_none()
            && native::NATIVES[i].contract.root_srvs.contains(&larp_shader::emit::SLOT_SHIFTS)
            && !self.bind_native_shifts(list, p)
        {
            return refuse(Refusal::Table);
        }
        if !mode.checks() {
            if let Some(k) = &konst {
                self.native_konst_record(list, p, param, k);
            }
            unsafe {
                list.list.SetPipelineState(&pso);
                list.list.Dispatch(x, y, 1);
            }
            self.host_pipeline = pso.as_raw() as usize;
            list.keep(&pso);
            native::ran_native(i);
            return true;
        }
        match native::NATIVES[i].contract.check {
            native::CheckKind::Half { .. } => {
                if konst.is_some() {
                    return refuse(Refusal::Konst);
                }
                let Some(compare) = native::compare_variant(i).and_then(|v| native::pso(i, v, p)) else {
                    return refuse(Refusal::Pipeline);
                };
                if !native::fits(x, y) {
                    return refuse(Refusal::TooLarge);
                }
                let Some(scratch) = native::scratch() else { return refuse(Refusal::Scratch) };
                let Some(host) = heap.host() else { return refuse(Refusal::Scratch) };
                let heap_key = heap.key();
                let Some(slot) = self.single(heap_key, host) else { return refuse(Refusal::Scratch) };
                host.raw_uav_at(slot, &scratch, 0, native::SCRATCH_BYTES);
                let number = native::check_number(i);
                let barrier = [D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    ..Default::default()
                }];
                unsafe {
                    list.list.SetComputeRoot32BitConstant(param, slot, 5);
                    list.list.SetComputeRoot32BitConstant(param, x | y << 16, 6);
                    list.list.SetComputeRoot32BitConstant(param, number, 7);
                    list.list.SetPipelineState(&pso);
                    list.list.Dispatch(x, y, 1);
                    list.list.ResourceBarrier(&barrier);
                    list.list.SetPipelineState(&p.pso);
                    list.list.Dispatch(x, y, 1);
                    list.list.ResourceBarrier(&barrier);
                    list.list.SetPipelineState(&compare);
                    list.list.Dispatch(x, y, 1);
                }
                self.host_pipeline = compare.as_raw() as usize;
                self.sent.forget(true, param);
                list.keep(&pso);
                list.keep(&compare);
                list.keep(&scratch);
                native::checked(i, number, x * y);
                true
            }
            native::CheckKind::Texel { dword, .. } => {
                let Some(scratch) = native::scratch() else { return refuse(Refusal::Scratch) };
                let Some(host) = heap.host() else { return refuse(Refusal::Scratch) };
                let heap_key = heap.key();
                let Some(slot) = self.single(heap_key, host) else { return refuse(Refusal::Scratch) };
                host.raw_uav_at(slot, &scratch, 0, native::SCRATCH_BYTES);
                let number = native::check_number(i);
                let barrier = [D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    ..Default::default()
                }];
                if let Some(k) = &konst {
                    self.native_konst_record(list, p, param, k);
                }
                unsafe {
                    list.list.SetComputeRoot32BitConstant(param, slot | number << 21, dword);
                    list.list.SetPipelineState(&p.pso);
                    list.list.Dispatch(x, y, 1);
                    list.list.ResourceBarrier(&barrier);
                    list.list.SetPipelineState(&pso);
                    list.list.Dispatch(x, y, 1);
                }
                self.host_pipeline = pso.as_raw() as usize;
                self.sent.forget(true, param);
                list.keep(&pso);
                list.keep(&scratch);
                native::checked(i, number, x * y);
                true
            }
        }
    }

    /// Indirect compute dispatch candidate check (`crate::native::Indirect`).
    fn native_indirect(&mut self, list: &HostList, p: &HostPipeline) -> crate::native::Indirect {
        use crate::native::{self, Indirect, Refusal};
        let Some(i) = native::candidate(p) else { return Indirect::No };
        let refuse = |why: Refusal| {
            native::refused(i, why);
            Indirect::No
        };
        if let Err(why) = native::static_keys(i, p) {
            return refuse(why);
        }
        let Some((param, _)) = p.stages[0].user_data else { return refuse(Refusal::Interface) };
        let heap = match self.heaps[0] {
            0 => return refuse(Refusal::Table),
            h => crate::descriptor::heap(h as This),
        };
        for &slot in native::NATIVES[i].contract.tables {
            let Some(&Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return refuse(Refusal::Table);
            };
            if heap.index(table).is_none() {
                return refuse(Refusal::Table);
            }
        }
        let mode = native::mode(i);
        let Some(pso) = native::pso(i, native::variant(i), p) else { return refuse(Refusal::Pipeline) };
        let konst = match self.native_konst(i, p) {
            Ok(k) => k,
            Err(why) => return refuse(why),
        };
        if p.stages[0].shifts_param.is_none()
            && native::NATIVES[i].contract.root_srvs.contains(&larp_shader::emit::SLOT_SHIFTS)
            && !self.bind_native_shifts(list, p)
        {
            return refuse(Refusal::Table);
        }
        if !mode.checks() {
            if let Some(k) = &konst {
                self.native_konst_record(list, p, param, k);
            }
            return Indirect::Run { i, pso };
        }
        let native::CheckKind::Texel { dword, .. } = native::NATIVES[i].contract.check else {
            return refuse(Refusal::TooLarge);
        };
        let Some(scratch) = native::scratch() else { return refuse(Refusal::Scratch) };
        let Some(host) = heap.host() else { return refuse(Refusal::Scratch) };
        let heap_key = heap.key();
        let Some(slot) = self.single(heap_key, host) else { return refuse(Refusal::Scratch) };
        host.raw_uav_at(slot, &scratch, 0, native::SCRATCH_BYTES);
        let number = native::check_number(i);
        if let Some(k) = &konst {
            self.native_konst_record(list, p, param, k);
        }
        Indirect::Check {
            i,
            pso,
            param,
            dword,
            word: slot | number << 21,
            number,
            scratch,
        }
    }

    fn native_konst(&mut self, i: usize, p: &HostPipeline) -> Result<Option<crate::native::Konst>, crate::native::Refusal> {
        use crate::native::{self, Refusal};
        let Some(dword) = native::NATIVES[i].contract.konst else { return Ok(None) };
        if !native::mode(i).konst() {
            return Ok(None);
        }
        let Some(prepass) = native::pso(i, "prepass", p) else { return Err(Refusal::Pipeline) };
        let heap = match self.heaps[0] {
            0 => return Err(Refusal::Table),
            h => crate::descriptor::heap(h as This),
        };
        let Some(host) = heap.host() else { return Err(Refusal::Konst) };
        let Some((buffer, offset)) = native::konst_region() else { return Err(Refusal::Konst) };
        let heap_key = heap.key();
        let Some(uav) = self.single(heap_key, host) else { return Err(Refusal::Konst) };
        let Some(cbv) = self.single(heap_key, host) else { return Err(Refusal::Konst) };
        host.raw_uav_at(uav, &buffer, offset, native::KONST_BYTES);
        host.constant_view_at(cbv, &buffer, offset, native::KONST_BYTES as u32);
        Ok(Some(native::Konst {
            prepass,
            buffer,
            uav,
            cbv,
            dword,
        }))
    }

    /// Binds `SLOT_SHIFTS` (`t253`, GlobalCompute root param 0) when a native compute shader
    /// reads `view_shifts` while its translated sibling elided `t253` via `LARP_PACKED_T252=1`.
    fn bind_native_shifts(&mut self, list: &HostList, p: &HostPipeline) -> bool {
        if !crate::pipeline::host::is_global_root_raw(p.root.as_raw() as usize) {
            return false;
        }
        let list_id = list.id();
        let gpu = if self.heap_tables[1].0 == list_id
            && self.heap_tables[1].1 == self.heaps
            && self.heap_tables[1].2 != 0
            && Self::fast_heap_tables()
        {
            Some(self.heap_tables[1].2)
        } else {
            self.view_shifts(list)
        };
        match gpu {
            // SAFETY: open compute list on `GlobalCompute` where param 0 is `SLOT_SHIFTS`.
            Some(gpu) => {
                unsafe { self.sent.set_srv(list, true, 0, gpu) };
                true
            }
            None => self.bind_heap_table_zeros(list, 0, true),
        }
    }

    fn native_konst_record(&mut self, list: &HostList, p: &HostPipeline, param: u32, k: &crate::native::Konst) {
        unsafe {
            list.list.SetComputeRoot32BitConstant(param, k.uav, k.dword);
            list.list.SetPipelineState(&k.prepass);
            list.list.Dispatch(1, 1, 1);
        }
        crate::barriers::written_for_constants(list, &k.buffer);
        unsafe {
            list.list.SetComputeRoot32BitConstant(param, k.cbv, k.dword);
            list.list.SetPipelineState(&p.pso);
        }
        self.host_pipeline = p.pso.as_raw() as usize;
        self.sent.forget(true, param);
        list.keep(&k.prepass);
        list.keep(&k.buffer);
    }

    /// With the pass recorder on (`crate::passrec`), before an execution of
    /// the bound pipeline (`what`: the command as recorded): what it reads
    /// is recorded, and what [`crate::passrec::after`] copies of what it
    /// writes.
    #[cfg(feature = "diagnostics")]
    fn record_before(&self, list: &HostList, compute: bool, what: impl FnOnce() -> String) -> Option<crate::passrec::Token> {
        if !crate::passrec::on() {
            return None;
        }
        let p = crate::pipeline::host_pipeline(self.pipeline as This)?;
        let (targets, depth): (&[usize], _) =
            if compute { (&[], None) } else { (&self.targets, Some((self.depth, self.depth_state != DEPTH_READ))) };
        crate::passrec::before(list, p, what, || self.record_views(p, compute), targets, depth)
    }

    /// Collects the views named by `p`'s root descriptor tables (used on-demand
    /// by `crate::gametaa`, `crate::rrspec`, and diagnostics `crate::passrec`).
    fn table_views(&self, p: &HostPipeline, compute: bool) -> Vec<crate::descriptor::TableView> {
        let roots = self.roots_ref(compute);
        let mut out = Vec::new();
        for stage in &p.stages {
            for table_plan in &stage.plan.tables {
                let Some(&Root::Table(table)) = roots.get(usize::from(table_plan.slot)) else {
                    continue;
                };
                let mut entries: Vec<u32> = table_plan
                    .named
                    .iter()
                    .enumerate()
                    .filter(|(_, n)| n.is_some())
                    .map(|(k, _)| k as u32)
                    .collect();
                for index in &table_plan.indexed {
                    let constant = self.user_value(compute, index.constant_slot, RootType::Constants, index.constant_dword);
                    entries.push(index.byte_offset.wrapping_add(constant << index.shift) / 32);
                }
                entries.sort_unstable();
                entries.dedup();
                for k in entries.into_iter().filter(|&k| k < LIST_MOST) {
                    if let Some(view) = crate::descriptor::view(table + u64::from(k) * 32) {
                        out.push(crate::descriptor::TableView {
                            stage: stage.shader.stage,
                            slot: table_plan.slot,
                            entry: k,
                            view,
                        });
                    }
                }
            }
        }
        out
    }

    /// The views the tables of `p`'s stages name, as the title's records
    /// have them now: each table's entries the stage names and those it
    /// picks by a root constant (a range of several views is named by its
    /// first; a view the program reaches by a heap index it computes is not
    /// here).
    #[cfg(feature = "diagnostics")]
    fn record_views(&self, p: &HostPipeline, compute: bool) -> Vec<crate::passrec::Named> {
        self.table_views(p, compute)
            .into_iter()
            .map(|v| crate::passrec::Named { stage: v.stage, slot: v.slot, entry: v.entry, view: v.view })
            .collect()
    }

    /// Before a draw in a frame whose targets are dumped: the grid of
    /// pixels of its first target (`capture::probe_cells`), read now or as
    /// the draw before it on this list left it. With the draw's line in the
    /// frame's operations, for [`State::cells_after`].
    #[cfg(feature = "diagnostics")]
    fn cells_before(&self, list: &HostList) -> Option<(u64, usize, u64)> {
        let target = *self.targets.first()?;
        let texture = crate::resource::host_made(target as This)?;
        let (on, of, slot) = CELLS_READ.with(std::cell::Cell::get);
        let before = if on == std::ptr::from_ref(list) as usize && of == target {
            slot
        } else {
            crate::capture::probe_cells(&list.list, texture)?
        };
        Some((crate::capture::last_op(), target, before))
    }

    /// After the draw [`State::cells_before`] was called for: reads the
    /// grid again and notes the two for the frame's `frame-<n>-cells.txt`.
    #[cfg(feature = "diagnostics")]
    fn cells_after(&self, list: &HostList, before: Option<(u64, usize, u64)>) {
        CELLS_READ.with(|c| c.set((0, 0, 0)));
        let Some((op, target, before)) = before else { return };
        let Some(texture) = crate::resource::host_made(target as This) else { return };
        let Some(after) = crate::capture::probe_cells(&list.list, texture) else { return };
        crate::capture::cells_of_draw(op, target, before, after);
        CELLS_READ.with(|c| c.set((std::ptr::from_ref(list) as usize, target, after)));
    }

    /// With `LARP_DUMP_DRAW_BYTES`, in a frame whose targets are dumped,
    /// after the draw's line in the frame's operations and before the draw:
    /// for each stage whose hash the switch names, the views its program
    /// reads, with where the host holds each one's bytes, to
    /// `capture::draw_bytes` (`frame-<n>-bytes.txt`).
    ///
    /// `arguments`: an indirect execution's record, read with the first
    /// named stage. Of a dispatch only that is read.
    #[cfg(feature = "diagnostics")]
    fn draw_bytes(&self, list: &HostList, arguments: Option<crate::capture::ByteView>) {
        let Some(wanted) = crate::capture::bytes_wanted() else { return };
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else { return };
        let mut arguments = arguments;
        // (The draw's line: the dump's own wait adds one.)
        let op = crate::capture::last_op();
        for stage in &p.stages {
            let hash = stage.shader.hash.to_ascii_lowercase();
            let mut entries = wanted.iter().filter(|w| hash.starts_with(w.hash.as_str())).peekable();
            if entries.peek().is_none() {
                continue;
            }
            let follows: Vec<&crate::capture::Follow> = entries.flat_map(|w| &w.follows).collect();
            let (notes, mut views) = self.bytes_of(stage, &follows, p.compute);
            if let Some(arguments) = arguments.take() {
                views.insert(0, arguments);
            }
            crate::capture::draw_bytes(list, op, stage.shader.hash.clone(), notes, views);
        }
    }

    /// [`State::draw_bytes`] for one stage of a draw: lines for what is not
    /// read, and the views to read (each with its name in the op record,
    /// its title address, and the host buffer and offset holding its bytes
    /// as the bind found them, or why none is read). Then, per follow, the
    /// source's word and the target's bytes at the offset it gives, or the
    /// bytes of the view its heap pick names.
    #[cfg(feature = "diagnostics")]
    fn bytes_of(
        &self,
        stage: &crate::pipeline::host::Stage,
        follows: &[&crate::capture::Follow],
        compute: bool,
    ) -> (Vec<String>, Vec<crate::capture::ByteView>) {
        use crate::capture::ByteView;
        // The host buffer, the offset in it, what it is, and the bytes of
        // it from there that hold the view's memory; or why none is read.
        type Host = Result<(ID3D12Resource, u64, String, u64), String>;
        let t = stage.translated();
        let mut notes = Vec::new();
        if t.host.root_srvs.contains(&larp_shader::emit::SLOT_MEMORY) {
            notes.push("reads title memory by address too: those reads are not listed".to_owned());
        }
        if t.host.root_srvs.contains(&larp_shader::emit::SLOT_STRIDES) {
            notes.push("picks buffers from the view heap by index too: only those user data names are listed".to_owned());
        }
        // A host copy at a title address: its buffer and the address's
        // offset there.
        let copy_at = |s: &crate::shadow::Shadow, address: u64| -> (ID3D12Resource, u64, String, u64) {
            let off = s.offset_in(address).unwrap_or_else(|| s.gpu(address).wrapping_sub(s.buffer_gpu()));
            let what = format!("copy {} {}", s.id(), s.placement());
            (s.buffer.clone(), off, what, s.left(address))
        };
        // A buffer view's host bytes: the copy the slot's making finds.
        let buffer_view = |view: &View| -> Option<(u64, u64, Host)> {
            let (address, len) = crate::descriptor::host::buffer_range(view)?;
            let host = match crate::descriptor::host::buffer_copy(view) {
                Some((s, a, _)) => Ok(copy_at(&s, a)),
                None if len == 0 => Err("an empty view".to_owned()),
                None => Err("no host copy".to_owned()),
            };
            Some((address, len, host))
        };
        // (name, title address, view bytes if known, host)
        let mut base: Vec<(String, u64, Option<u64>, Host)> = Vec::new();
        for (views, what) in [(&stage.root_cbvs, "cbv"), (&stage.root_srvs, "srv"), (&stage.root_uavs, "uav")] {
            for &(slot, _) in views {
                if slot >= larp_shader::emit::sites::SLOT_RTAS {
                    continue;
                }
                let name = format!("root{slot} {what}");
                let Some(&Root::View(address, size)) = self.roots_ref(compute).get(usize::from(slot)) else {
                    notes.push(format!("{name}: not set"));
                    continue;
                };
                if crate::shadow::in_null_page(address) {
                    notes.push(format!("{name} {address:#x}: a null address (a buffer of zeros)"));
                    continue;
                }
                let block = self
                    .upload_blocks
                    .iter()
                    .find(|b| b.start <= address && address - b.start < b.len);
                let host: Host = match block {
                    // A view inside a block the list handed out: the
                    // block's bytes in the list's upload memory.
                    Some(UploadBlock { start, len, copy: Some((buffer, offset, gpu)) })
                        if what != "uav" && (what == "srv" || (gpu + address - start) % 256 == 0) =>
                    {
                        let into = address - start;
                        Ok((buffer.clone(), offset + into, "list upload block".to_owned(), len - into))
                    }
                    Some(UploadBlock { copy: None, .. }) if what != "uav" => {
                        Err("in a list upload block not yet copied".to_owned())
                    }
                    _ => match crate::shadow::find(address, 1) {
                        None => Err("no host copy".to_owned()),
                        // A root constant view not on 256 bytes of a copy
                        // the GPU does not own: filled in scratch (`root_view`).
                        Some(s) if what == "cbv" && s.gpu(address) % 256 != 0 && !s.owned() => Err(
                            "constants not on 256 bytes of their copy: filled from title memory into list scratch at \
                             submission"
                                .to_owned(),
                        ),
                        Some(s) => Ok(copy_at(&s, address)),
                    },
                };
                base.push((name, address, (size != 0).then_some(size), host));
            }
        }
        for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
            let kind = format!("{:?}", u.kind).to_ascii_lowercase();
            let name = format!("s{}+{} {kind}", u.slot, u.table_offset_dwords);
            let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                notes.push(format!("{name}: table not set"));
                continue;
            };
            match crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) {
                None => notes.push(format!("{name}: no view in the title's slot")),
                Some(View::Constant(address, size)) => {
                    let len = u64::from(size);
                    let on_card = crate::shadow::find(address, len).filter(|s| {
                        let (a, end) = (address as usize, (address + len) as usize);
                        (crate::host::late()
                            && crate::host::flights_write(a, end)
                            && !s.writes_stay()
                            && crate::host::flights_write_only(s, a, end))
                            || ((crate::regions::owned(a, size as usize) || crate::pieces::holds(address, len))
                                && s.owned())
                    });
                    let host = match on_card {
                        // Copied on the card from its host copy, on the list.
                        Some(s) => Ok(copy_at(&s, address)),
                        None => Err("constants: filled from title memory into list scratch at submission".to_owned()),
                    };
                    base.push((name, address, Some(len), host));
                }
                Some(view) => {
                    if let Some((address, len, host)) = buffer_view(&view) {
                        base.push((name, address, Some(len), host));
                    }
                }
            }
        }
        // User data that names a slot of the view heap holding a buffer
        // view (as the op record reads them).
        let heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This));
        for u in &t.host.user_data {
            if let RootType::Other(_) = u.root {
                continue;
            }
            let v = self.user_value(compute, u.slot, u.root, u.dword);
            let index = if u.root == RootType::Table { v / 32 } else { v };
            let Some(view) = heap.and_then(|h| h.handle(index)).and_then(crate::descriptor::view) else {
                continue;
            };
            if let Some((address, len, host)) = buffer_view(&view) {
                base.push((format!("u{} heap slot {index}", u.index), address, Some(len), host));
            }
        }
        // The host side of the bytes `by` past a view's first.
        let shift = |host: &Host, by: u64| -> Host {
            match host.clone()? {
                (_, _, what, left) if by >= left => Err(format!("{what}: {by:#x} is past the bytes it holds ({left:#x})")),
                (buffer, offset, what, left) => Ok((buffer, offset + by, what, left - by)),
            }
        };
        let mut views: Vec<ByteView> = base
            .iter()
            .map(|(name, address, len, host)| ByteView {
                label: name.clone(),
                address: *address,
                // A view of unknown length: its first 128 bytes.
                len: len.unwrap_or(128).min(crate::capture::BYTES_SLOT),
                note: len.map(|l| format!("view {l:#x}")).unwrap_or_default(),
                host: host.clone(),
            })
            .collect();
        let named = |n: &str| base.iter().find(|b| b.0.split(' ').next() == Some(n));
        // `len` bytes of a view from byte `by`, in pieces of what one read
        // holds.
        let pieces = |views: &mut Vec<ByteView>, label: &str, note: String, address: u64, host: &Host, by: u64, len: u64| {
            const PIECE: u64 = 128;
            for at in (0..len).step_by(PIECE as usize) {
                views.push(ByteView {
                    label: if at == 0 { label.to_owned() } else { format!("{label} +{at:#x}") },
                    address: address.wrapping_add(by + at),
                    len: (len - at).min(PIECE),
                    note: if at == 0 { note.clone() } else { String::new() },
                    host: shift(host, by + at),
                });
            }
        };
        for f in follows {
            if let Some(pick) = &f.pick {
                let spec = format!("heap@{}", f.source);
                let Some(u) = t
                    .host
                    .user_data
                    .iter()
                    .find(|u| u.index == pick.user && !matches!(u.root, RootType::Other(_)))
                else {
                    notes.push(format!("{spec}: the program has no such user data"));
                    continue;
                };
                let v = u64::from(self.user_value(false, u.slot, u.root, u.dword));
                let slot = v & pick.slot_mask;
                let picked = heap
                    .and_then(|h| h.handle(slot as u32))
                    .and_then(crate::descriptor::view)
                    .and_then(|view| buffer_view(&view));
                let Some((address, len, host)) = picked else {
                    notes.push(format!("{spec}: value {v:#x}, heap slot {slot} holds no buffer view"));
                    continue;
                };
                let by = ((v >> pick.shift) & pick.element_mask).wrapping_mul(f.scale);
                let note = format!(
                    "value {v:#x}: heap slot {slot}, view {address:#x} of {len:#x} bytes, from byte {by:#x}{}",
                    if by >= len { ", past its end" } else { "" }
                );
                pieces(&mut views, &spec, note, address, &host, by, f.len);
                continue;
            }
            let mut spec = format!("{}@{}.{}", f.target, f.source, f.word);
            if f.shift != 0 {
                spec.push_str(&format!(">>{}", f.shift));
            }
            if f.mask != u64::from(u32::MAX) {
                spec.push_str(&format!("&{}", f.mask));
            }
            spec.push_str(&format!("*{}", f.scale));
            if f.count != 1 {
                spec.push_str(&format!("^{}/{}", f.count, f.stride));
            }
            let Some(source) = named(&f.source) else {
                notes.push(format!("{spec}: the program reads no such view"));
                continue;
            };
            // `None`: the heap slot the value names (`slot@`).
            let target = if f.target == "slot" {
                None
            } else {
                let Some(target) = named(&f.target) else {
                    notes.push(format!("{spec}: the program reads no such view"));
                    continue;
                };
                Some(target)
            };
            // Per heap slot named, the elements that name it.
            let mut slots: std::collections::BTreeMap<u64, Vec<u64>> = std::collections::BTreeMap::new();
            let (mut spent, mut unreadable) = (0u64, 0u64);
            for e in 0..f.count {
                let at = e * f.stride + f.word * 4;
                let past = source.2.is_some_and(|l| at + 4 > l);
                if past && f.count > 1 {
                    notes.push(format!("{spec}: element {e} on is past the source view's end"));
                    break;
                }
                if f.count == 1 && target.is_some() {
                    views.push(ByteView {
                        label: format!("{} word {}", f.source, f.word),
                        address: source.1 + at,
                        len: 4,
                        note: if past { "past the view's end".to_owned() } else { String::new() },
                        host: shift(&source.3, at),
                    });
                }
                let mut word = [0u8; 4];
                if !crate::host::read_title((source.1 + at) as *const u8, &mut word) {
                    unreadable += 1;
                    continue;
                }
                let word = u64::from(u32::from_le_bytes(word));
                let by = ((word >> f.shift) & f.mask).wrapping_mul(f.scale);
                let Some(target) = target else {
                    slots.entry(by).or_default().push(e);
                    continue;
                };
                if spent + f.len > crate::capture::FOLLOW_MOST {
                    notes.push(format!("{spec}: elements from {e} on not read (more than the bytes one follow reads)"));
                    break;
                }
                spent += f.len;
                let note = format!(
                    "word {word:#x} -> {by:#x} into the view{}",
                    if target.2.is_some_and(|l| by >= l) { ", past its end" } else { "" }
                );
                let label = if f.count == 1 {
                    format!("{}@{}.{}", f.target, f.source, f.word)
                } else {
                    format!("{}@{}.{}[{e}]", f.target, f.source, f.word)
                };
                pieces(&mut views, &label, note, target.1, &target.3, by, f.len);
            }
            if unreadable > 0 {
                notes.push(format!("{spec}: the source's word is unreadable in {unreadable} element(s)"));
            }
            let view_heap = self
                .heaps
                .iter()
                .filter(|&&h| h != 0)
                .map(|&h| crate::descriptor::heap(h as This))
                .find(|h| !h.samplers());
            for (index, elements) in &slots {
                let mut named_by: Vec<String> = elements.iter().take(8).map(u64::to_string).collect();
                if elements.len() > 8 {
                    named_by.push(format!("and {} more", elements.len() - 8));
                }
                let what = match (u32::try_from(*index), view_heap) {
                    (Err(_), _) => "past any heap".to_owned(),
                    (_, None) => "no view heap set".to_owned(),
                    (Ok(index), Some(h)) => match h.host() {
                        Some(host) => host.describe_pick(index, h.handle(index)),
                        None => "the view heap has no host heap".to_owned(),
                    },
                };
                notes.push(format!(
                    "{spec}: heap slot {index} (named by {} element(s): {}): {what}",
                    elements.len(),
                    named_by.join(" ")
                ));
            }
        }
        (notes, views)
    }

    /// What a draw or dispatch runs, for the device-removed report of a
    /// build without diagnostics (`HostList::note_program`): its kind and
    /// the pipeline, whose name is its programs'.
    #[cfg(not(feature = "diagnostics"))]
    fn program_text(&self, kind: &str) -> String {
        match crate::pipeline::host_pipeline(self.pipeline as This) {
            Some(p) => format!("{kind} {}", p.name),
            None => kind.to_owned(),
        }
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it draws into (a dispatch writes through its views below).
        if !compute {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{t:#x} {}x{} f{}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(text, " targets {targets:?} depth {:?} state [{}]", described(self.depth), p.state);
            // The title's scissor and viewport at this draw (the first of
            // each): the title draws what it sees through a
            // portal (a window, from inside a room) under the portal's
            // rectangle, and the listing did not say which draws those are.
            if let Some(r) = self.scissors.first() {
                let _ = write!(text, " scissor [{} {} {} {}]", r.left, r.top, r.right, r.bottom);
            }
            if let Some(v) = self.viewports.first() {
                let _ = write!(
                    text,
                    " viewport [{} {} {} {} depth {}..{}]",
                    v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
                );
            }
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                let v = match u.root {
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                if let Some(Root::View(address, _)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = crate::shadow::find(*address, 1)
                        .map(|s| (s.gpu(*address), s.left(*address)));
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        let _ = write!(text, " {{mem {}}}", self.placements(&kind, compute).join(","));
        // The timing run's slowest programs: everything they bind, said in
        // the report (`crate::copystat::where_wanted`).
        if crate::host::timing_run()
            && let Some(key) = crate::copystat::where_wanted(&text)
        {
            crate::copystat::where_note(key, self.where_text(&kind, compute));
        }
        text
    }

    /// `LARP_WATCH_PICKS` (`crate::pickwatch`): for a stage of `p` that
    /// is the watched program, the slots it picks by the indices in its
    /// table, each with what the host heap holds there now, and the four
    /// floats of its constants.
    #[cfg(feature = "diagnostics")]
    fn watch_picks(&self, p: &HostPipeline, compute: bool) {
        use crate::pickwatch;
        let Some(w) = pickwatch::wanted() else { return };
        if self.heaps[0] == 0 {
            return;
        }
        let heap = crate::descriptor::heap(self.heaps[0] as This);
        let Some(host) = heap.host() else { return };
        // The view the listing names `s<slot>+<dword>`.
        let named = |(slot, dword): pickwatch::Named| match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
            _ => None,
        };
        for stage in &p.stages {
            let program = stage.shader.hash.to_string();
            if !program.starts_with(&w.hash) {
                continue;
            }
            let t = stage.translated();
            let Some(u) = t.host.user_data.iter().find(|u| u.index == w.user) else { continue };
            let offset = match u.root {
                RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                _ => self.user_value(compute, u.slot, u.root, u.dword),
            };
            let Some(View::Placed(_, _, desc)) = named(w.heap_view) else { continue };
            let table = (u64::from(desc[10]) | u64::from(desc[11]) << 32) + u64::from(offset);
            for &at in &w.offsets {
                let Some(slot) = pickwatch::peek::<u32>(table + u64::from(at)) else { continue };
                let handle = heap.handle(slot);
                if pickwatch::pick_changed(table, at, slot, host.pick_key(slot, handle)) {
                    pickwatch::say_pick(&program, table, at, slot, &host.describe_pick(slot, handle));
                }
            }
            // The floats' view: constants, or a buffer view (the glass reads
            // them from the first record of a buffer view of its draw).
            let floats_at = w.constants.and_then(|(view, byte)| {
                let address = match named(view)? {
                    View::Constant(address, _) => address,
                    view => crate::descriptor::host::buffer_range(&view)?.0,
                };
                Some(address + u64::from(byte))
            });
            if let Some(at) = floats_at
                && let Some(values) = pickwatch::peek::<[f32; 4]>(at)
            {
                pickwatch::floats(&program, table, values);
            }
        }
    }

    /// The heap of the element stride table of the bound view heap
    /// ([`larp_shader::emit::SLOT_STRIDES`]; diagnostics).
    #[cfg(feature = "diagnostics")]
    fn strides_heap(&self) -> Option<String> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        Some(crate::host::heap_kind(heap.host()?.strides_buffer()?))
    }

    /// Everything a command binds, for the timing run's report on the
    /// slowest programs (diagnostics): the command (group counts of a
    /// dispatch; an indirect one's arguments are the card's, written
    /// before it runs, and are not read here), then per stage its root
    /// views and the views its tables name, each with the title range, the
    /// host copy's range and placement ([`crate::shadow::Shadow::placement`])
    /// and the heap its buffer was made in, whether the program may write
    /// it, textures with their size and heap; our directory of title memory
    /// by address with what it numbers, our fault notes and stride table;
    /// a draw's vertex and index buffers.
    #[cfg(feature = "diagnostics")]
    fn where_text(&self, kind: &str, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return format!("{kind}: no host pipeline");
        };
        let copy = |s: &crate::shadow::Shadow| {
            let (start, len) = s.span();
            format!(
                "copy {start:#x}+{len:#x} {} {}{}",
                s.placement(),
                crate::host::heap_kind(&s.buffer),
                if s.writes_pending() { " (shader writes pending)" } else { "" }
            )
        };
        let texture = |r: This| {
            crate::resource::host_made(r).map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!(
                    "texture dim {} {}x{}x{} mips {} f{} {}",
                    d.Dimension.0,
                    d.Width,
                    d.Height,
                    d.DepthOrArraySize,
                    d.MipLevels,
                    d.Format.0,
                    crate::host::heap_kind(t)
                )
            })
        };
        let mut text = format!("{kind} {}", p.name);
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}: stores {} stores-by-address {}", stage.shader.hash, t.stores, t.stores_by_address);
            if t.host.root_srvs.contains(&larp_shader::emit::SLOT_MEMORY) {
                let _ = write!(text, "; reads title memory by address: {}", crate::memory::where_text());
            }
            if t.host.root_srvs.contains(&larp_shader::emit::SLOT_STRIDES) {
                let _ = write!(
                    text,
                    "; picks buffers from the view heap by index (any buffer view of the heap; not listed), stride table {}",
                    self.strides_heap().unwrap_or_else(|| "none".into())
                );
            }
            for (views, what) in [(&stage.root_cbvs, "cbv"), (&stage.root_srvs, "srv"), (&stage.root_uavs, "uav (written)")] {
                for &(slot, _) in views {
                    if slot >= larp_shader::emit::sites::SLOT_RTAS {
                        continue;
                    }
                    match self.roots_ref(compute).get(usize::from(slot)) {
                        Some(&Root::View(address, size)) => {
                            let host = crate::shadow::find(address, 1).map(|s| copy(&s)).unwrap_or_else(|| "no copy".into());
                            let _ = write!(text, "; root {slot} {what} {address:#x} size {size:#x}: {host}");
                        }
                        _ => {
                            let _ = write!(text, "; root {slot} {what} not set");
                        }
                    }
                }
            }
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
                let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                    let _ = write!(text, "; table {}+{} {:?} not set", u.slot, u.table_offset_dwords, u.kind);
                    continue;
                };
                let view = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4);
                let what = match &view {
                    None => "no view".to_owned(),
                    Some(View::Constant(address, size)) => format!("constants {address:#x} size {size:#x} (scratch: up)"),
                    Some(v) => match crate::descriptor::host::buffer_copy(v) {
                        Some((s, address, len)) => format!("buffer {address:#x} size {len:#x}: {}", copy(&s)),
                        None => match v {
                            View::Shader(r, _) | View::Unordered(r, ..) => {
                                texture(*r as This).unwrap_or_else(|| describe(Some(v)))
                            }
                            _ => describe(Some(v)),
                        },
                    },
                };
                let written = matches!(view, Some(View::Unordered(..)) | Some(View::Placed(true, ..)));
                let _ = write!(
                    text,
                    "; table {}+{} {:?}{}: {what}",
                    u.slot,
                    u.table_offset_dwords,
                    u.kind,
                    if written { " (written)" } else { "" }
                );
            }
        }
        if !compute {
            for (slot, v) in self.vertex.iter().enumerate() {
                if p.slots & 1 << slot != 0 && v.address != 0 {
                    let host = crate::shadow::find(v.address, u64::from(v.size.max(1)))
                        .map(|s| copy(&s))
                        .unwrap_or_else(|| "no copy".into());
                    let _ = write!(text, "; vertex {slot} {:#x} size {:#x}: {host}", v.address, v.size);
                }
            }
            if kind.starts_with("indexed") {
                let host = crate::shadow::find(self.index.address, u64::from(self.index.size.max(1)))
                    .map(|s| copy(&s))
                    .unwrap_or_else(|| "no copy".into());
                let _ = write!(text, "; index {:#x} size {:#x}: {host}", self.index.address, self.index.size);
            }
            for &t in &self.targets {
                if let Some(d) = texture(t as This) {
                    let _ = write!(text, "; target {d}");
                }
            }
            if let Some(d) = texture(self.depth as This) {
                let _ = write!(text, "; depth {d}");
            }
        }
        text
    }

    /// Where the buffer memory a command reads lives (diagnostics, for the
    /// timing run's sums by placement, `crate::copystat`): for its root
    /// views, vertex and index buffers and the buffer views of its tables,
    /// each host copy's [`crate::shadow::Shadow::placement`], and "up" for
    /// constant buffer views of tables (filled in scratch memory, or on the
    /// card behind flights). Views picked by index from the heap are not
    /// looked at.
    #[cfg(feature = "diagnostics")]
    fn placements(&self, kind: &str, compute: bool) -> Vec<&'static str> {
        let mut out: Vec<&'static str> = Vec::new();
        let mut add = |what: &'static str| {
            if !out.contains(&what) {
                out.push(what);
            }
        };
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return Vec::new();
        };
        for stage in &p.stages {
            // Our own buffers of a program that reads title memory by
            // address or picks buffers from the heap by index.
            let host = &stage.translated().host;
            if host.root_srvs.contains(&larp_shader::emit::SLOT_MEMORY) {
                match crate::memory::directory_in_pc() {
                    Some(true) => add("dir-pc"),
                    Some(false) => add("dir-card"),
                    None => {}
                }
            }
            if host.root_uavs.contains(&larp_shader::emit::SLOT_FAULTS) {
                add("faults-pc");
            }
            if host.root_srvs.contains(&larp_shader::emit::SLOT_STRIDES)
                && self.strides_heap().is_some_and(|h| h.contains("PC memory"))
            {
                add("strides-pc");
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                if let Some(Root::View(address, _)) = self.roots_ref(compute).get(usize::from(slot))
                    && let Some(s) = crate::shadow::find(*address, 1)
                {
                    add(s.placement());
                }
            }
            for u in stage.translated().used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
                let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                    continue;
                };
                match crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) {
                    Some(View::Constant(..)) => add("up"),
                    Some(view) => {
                        if let Some((s, _, _)) = crate::descriptor::host::buffer_copy(&view) {
                            add(s.placement());
                        }
                    }
                    None => {}
                }
            }
        }
        if !compute {
            for (slot, v) in self.vertex.iter().enumerate() {
                if p.slots & 1 << slot != 0
                    && v.address != 0
                    && let Some(s) = crate::shadow::find(v.address, u64::from(v.size.max(1)))
                {
                    add(s.placement());
                }
            }
            if kind.starts_with("indexed")
                && let Some(s) = crate::shadow::find(self.index.address, u64::from(self.index.size.max(1)))
            {
                add(s.placement());
            }
        }
        out
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        if x == 0 {
            return;
        }
        self.flush_mdei(list);
        self.invalidate_last_draw();
        if self.has_rect_indirect_cache {
            self.clear_rect_indirect_cache();
            list.bump_indirect_epoch();
        }
        if self.masked_out() {
            return;
        }
        // Honor Agility SDK `D3D12_OPTIONS22.Max1DDispatchMeshSize` (e.g., 4,194,303 on
        // RTX 30/40/50) instead of truncating at legacy 65,535 (`V3-1.1.5`).
        let max_mesh = crate::hostcaps::max_1d_dispatch_mesh_size().max(65_535);
        let x = if x > max_mesh {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    groups = x,
                    limit = max_mesh,
                    "a mesh dispatch over Max1DDispatchMeshSize is cut to limit"
                )
            });
            max_mesh
        } else {
            x
        };
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        let ready = match self.prepare_for(list, false, true) {
            Prepare::MaskedOut => return,
            Prepare::Ready(p) => Some(p),
            Prepare::Dropped => None,
        };
        let ran = ready.is_some();
        if let Some(p) = ready {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("mesh {x}"), false));
            #[cfg(not(feature = "diagnostics"))]
            list.note_program(|| self.program_text("mesh"));
            #[cfg(feature = "diagnostics")]
            self.draw_bytes(list, None);
            #[cfg(feature = "diagnostics")]
            let cells = self.cells_before(list);
            #[cfg(feature = "diagnostics")]
            let recorded = self.record_before(list, false, || format!("mesh {x}"));
            // SAFETY: an open list with everything set; `list7` inherits `List6::DispatchMesh`.
            if p.any_stores {
                list.note_prior_gpu_write();
            }
            list.note_draw_work(if precise_gfx_uav_stage() { p.any_uav_writes } else { true });
            crate::barriers::loom_work(list);
            crate::query::before_draw(list);
            let mx = if infinite_gpu_sim() == InfiniteGpuSim::Tiny { 1 } else { x };
            unsafe { list.list7.DispatchMesh(mx, 1, 1) };
            self.cull_chain_dispatched = false;
            if crate::mesh_rest::rest_direct() {
                list.leave_mesh_pipeline();
                self.host_pipeline = 0;
            }
            #[cfg(feature = "diagnostics")]
            crate::passrec::after(list, recorded);
            #[cfg(feature = "diagnostics")]
            self.cells_after(list, cells);
            #[cfg(feature = "diagnostics")]
            self.note_views(list, false, None);
            self.note_drawn();
        }
        self.queried(list, ran);
        if !ran {
            note_dropped();
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    fn probe_view_words(
        &self,
        compute: bool,
        slot: u8,
        table_offset_dwords: u32,
        byte_offset: u64,
        count: usize,
    ) -> Vec<u32> {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return Vec::new();
        };
        let Some(view) = crate::descriptor::view(table + u64::from(table_offset_dwords) * 4) else {
            return Vec::new();
        };
        let want = (count * 4) as u64;
        let addr = match view {
            View::Constant(addr, size) => {
                if byte_offset + want > u64::from(size) {
                    return Vec::new();
                }
                addr
            }
            View::Placed(_, resource, desc) => {
                const BUFFER: u32 = 1;
                let size = u64::from(resource[4]) | (u64::from(resource[5]) << 32);
                if resource[0] != BUFFER || byte_offset + want > size {
                    return Vec::new();
                }
                u64::from(desc[10]) | (u64::from(desc[11]) << 32)
            }
            _ => match crate::descriptor::host::buffer_range(&view) {
                Some((addr, size)) if byte_offset + want <= size => addr,
                _ => return Vec::new(),
            },
        };
        let mut bytes = vec![0u8; count * 4];
        if !addr.checked_add(byte_offset).is_some_and(|at| crate::host::read_into(at as *const u8, &mut bytes)) {
            return Vec::new();
        }
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn resolve_table_resource(&self, compute: bool, slot: u8, offset_dwords: u32) -> Option<usize> {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return None;
        };
        let view = crate::descriptor::view(table + u64::from(offset_dwords) * 4)?;
        let view = crate::descriptor::host::placed_texture(&view).unwrap_or(view);
        match view {
            View::Shader(r, _) | View::Unordered(r, ..) => Some(r),
            _ => None,
        }
    }

    #[inline]
    fn observe_rr_dispatch(&self, p: &HostPipeline) {
        if !crate::rr::ready() {
            return;
        }
        if p.stages.iter().any(|s| s.shader.hash == "71883e40620a567a") {
            let words = self.probe_view_words(true, 1, 152, 0, 120);
            if !words.is_empty() {
                crate::rr::note_view(&words);
            }
        }
        // W8A-7 (`Mangrove origin/vir`): Read reflection hit distance at `+0x40` (dword 16,
        // `sources::filter_image() / 4`), NOT surface depth `+0xE0` (dword 56)!
        if p.stages.iter().any(|s| s.shader.hash == "63381c3250b287fa")
            && let Some(resource) = self.resolve_table_resource(true, 1, crate::rr::sources::filter_image() / 4)
        {
            crate::rr::note_hit_distance(resource);
        }
        // Fallback camera from screen probes temporal resolve (`34fb51b8`) when title denoisers skip.
        if crate::rr::sources::camera()
            && p.stages.iter().any(|s| s.shader.hash == crate::rr::sources::PROBES)
        {
            let words = self.probe_view_words(true, 1, crate::rr::sources::PROBES_VIEW / 4, 0, 120);
            if !words.is_empty() {
                crate::rr::sources::probes_view(&words);
            }
        }
        // Fallback reflection hit distance + opaque/glass ray buffers from `6d7fe774`.
        if (crate::rr::sources::hits() || crate::rr::sources::far() || crate::rr::sources::glass())
            && p.stages.iter().any(|s| s.shader.hash == crate::rr::sources::TRACE)
            && let Some(hit) = self.resolve_table_resource(true, 1, crate::rr::sources::TRACE_HIT / 4)
        {
            let path = p
                .stages
                .iter()
                .flat_map(|s| s.translated().host.user_data.iter())
                .find(|u| u.root == RootType::Constants && u.dword == crate::rr::sources::TRACE_PATH)
                .and_then(|u| match self.roots_ref(true).get(usize::from(u.slot)) {
                    Some(Root::Constants) => self.root_constants[1]
                        .get(usize::from(u.slot))
                        .and_then(|c| c.get(u.dword as usize)),
                    _ => None,
                });
            let rays = self.resolve_table_resource(true, 1, crate::rr::sources::TRACE_RAYS / 4);
            crate::rr::sources::trace_path(path, hit, rays);
        }
    }

    /// Full-resolution reflection spatial filters (`63381c3250b287fa`, `ff6fdf23ce0b9048`):
    /// shifts to the four-groups-a-tile record (+64 B) when traced reflection width (`s1+64`)
    /// equals written width (`s1+72`). Ported from `GimzzyLarp` (Nerr 5.1 / phys1ks).
    fn sr_filter_shift(&self, p: &HostPipeline) -> u64 {
        const FILTERS: [&str; 2] = ["63381c3250b287fa", "ff6fdf23ce0b9048"];
        let Some(stage) = p.stages.first() else {
            return 0;
        };
        if !FILTERS.iter().any(|h| stage.shader.hash.eq_ignore_ascii_case(h)) {
            return 0;
        }
        let t = stage.translated();
        let width = |offset: u32| -> Option<u64> {
            let u = t.used.iter().find(|u| {
                u.root == larp_shader::RootType::Table
                    && u.slot == 1
                    && u.table_offset_dwords == offset
            })?;
            let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(u.slot)) else {
                return None;
            };
            match crate::descriptor::view(table + u64::from(offset) * 4)? {
                View::Shader(r, _) | View::Unordered(r, ..) => {
                    crate::resource::texture_width(r as This)
                }
                _ => None,
            }
        };
        match (width(64), width(72)) {
            (Some(traced), Some(written)) if traced == written => {
                once!("reflections: traced at full resolution, spatial filters moved to the four-groups-a-tile record");
                64
            }
            _ => 0,
        }
    }

    /// Full-resolution water reflections temporal resolve (`9a33a94e28209a2f`):
    /// shifts 64 B back to the full-resolution record when traced reflection width (`s1+104`)
    /// equals written width (`s1+128`). Ported from `GimzzyLarp` (Nerr 5.2 / phys1ks).
    fn sr_water_resolve_back(&self, p: &HostPipeline) -> u64 {
        const RESOLVE: &str = "9a33a94e28209a2f";
        let Some(stage) = p.stages.first() else {
            return 0;
        };
        if !stage.shader.hash.eq_ignore_ascii_case(RESOLVE) {
            return 0;
        }
        let t = stage.translated();
        let width = |offset: u32| -> Option<u64> {
            let u = t.used.iter().find(|u| {
                u.root == larp_shader::RootType::Table
                    && u.slot == 1
                    && u.table_offset_dwords == offset
            })?;
            let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(u.slot)) else {
                return None;
            };
            match crate::descriptor::view(table + u64::from(offset) * 4)? {
                View::Shader(r, _) | View::Unordered(r, ..) => {
                    crate::resource::texture_width(r as This)
                }
                _ => None,
            }
        };
        match (width(104), width(128)) {
            (Some(traced), Some(written)) if traced == written => {
                once!("water reflections: the temporal resolve at full resolution dispatched from its full-resolution record");
                64
            }
            _ => 0,
        }
    }

    /// The host slot of the title's slot that the table entry `u` names,
    /// made from the title's record, and the memory of its view made
    /// readable for the draw.
    fn table_entry(&mut self, list: &HostList, u: &UsedResource, compute: bool, stores: bool) {
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        crate::nullviews::clear();
        if let Some(view) = host.mirror(index, handle, true) {
            // Why the slot reads nothing: as made now, or as made before.
            #[cfg(feature = "diagnostics")]
            {
                let now = crate::nullviews::last();
                let why = if now != 0 { now } else { host.null_why(index) };
                crate::nullviews::note(why, u.slot, u.table_offset_dwords, &view);
            }
            readable(list, u.kind, &view, None, stores, &mut self.cast_use_dirty, &mut self.cast_use, &mut self.fed_held_list);
            #[cfg(feature = "diagnostics")]
            if crate::descriptor::host::is_texture_view(&view) {
                crate::texlevels::bind(std::ptr::from_ref(list) as usize, handle);
            }
        }
    }

    /// Whether the table entry `u` names lies at or past the host heap's
    /// count: the title's slot there has no host slot of its own.
    fn past_host(&self, u: &UsedResource, compute: bool) -> bool {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return false;
        };
        let end = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(table) else {
            return false;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(end)) else {
            return false;
        };
        index >= host.count()
    }

    /// For a stage that reads no table through lists: the host slots of
    /// the entries `used` names in sampler tables, made from the title's
    /// records. (The translator reads every view descriptor of a table
    /// through the stage's lists; such a stage reads samplers alone through
    /// its tables.)
    fn sampler_tables(&mut self, list: &HostList, used: &[UsedResource], compute: bool, stores: bool) {
        #[cfg(feature = "diagnostics")]
        let _whole = {
            use crate::descriptor::host::drawstat;
            drawstat::span(drawstat::TABLES, drawstat::TABLES_T)
        };
        // (The plan's entries read through tables.)
        for u in used {
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                continue;
            };
            if self.heap_of(table).is_some_and(|h| h.samplers()) && !self.past_host(u, compute) {
                self.table_entry(list, u, compute, stores);
            }
        }
    }

    /// The view tables the stage of `t` reads, as lists of host view slots
    /// in the host list's scratch memory ([`Built`]). Returns the handle of
    /// the raw view of the scratch chunk that holds them (`t<SLOT_TABLES>`)
    /// and writes each table's user-data dword (its list's byte offset in the
    /// chunk times 8) into `made_offsets` / `made_mask` (with `self.scratch.made`
    /// overflow for slots `>= MADE_INLINE_SLOTS`). None if the stage cannot run
    /// (no view heap, a table nothing described, no scratch memory, no single
    /// slot). `plan`: the stage's tables, as its host pipeline laid them out.
    #[allow(clippy::too_many_arguments)]
    fn table_lists(
        &mut self,
        list: &HostList,
        bl: BoundLists<'_>,
        t: &crate::pipeline::Translated,
        plan: &crate::pipeline::host::Plan,
        fixed_list: Option<crate::pipeline::host::FixedList>,
        compute: bool,
        stores: bool,
        shared_reads: &[crate::pipeline::host::SharedTableRead],
        made_offsets: &mut [u32; MADE_INLINE_SLOTS],
        made_mask: &mut u64,
        stage_counts: &mut Option<Counts>,
        stage_ctx_cache: &mut Option<crate::descriptor::stage::StageLookupCtx>,
    ) -> Option<(Arg, u64)> {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        #[cfg(feature = "diagnostics")]
        let _whole = (drawstat::span(drawstat::TABLES, drawstat::TABLES_T), drawstat::span(drawstat::LIST_BINDS, drawstat::LIST_T));
        let mut ls = self.scratch.lists.take().unwrap_or_default();
        ls.words.clear();
        ls.starts.clear();
        let handle = self.stage_lists(
            list,
            bl,
            t,
            plan,
            fixed_list,
            compute,
            stores,
            shared_reads,
            made_offsets,
            made_mask,
            stage_counts,
            stage_ctx_cache,
            &mut ls,
        );
        self.scratch.lists = Some(ls);
        #[cfg(feature = "diagnostics")]
        if handle.is_none() {
            drawstat::add(drawstat::LIST_DROPPED, 1);
        }
        handle
    }

    /// [`State::table_lists`], with the bind's vectors: the words of the
    /// stage's own lists, where it reads each table's list, the entries a
    /// table selects.
    ///
    /// A table's list is built at the first bind that reads it and found at
    /// later ones ([`State::stand`]). The stage reads it as it is, unless it
    /// is shown the unsigned twin of a view at an entry (`crate::halves`),
    /// reads an entry named by its bytes' place that its program does not
    /// take so ([`bytes_word`]), or names or selects an entry at or past the
    /// table's size: then it reads a list of its own, made at this bind, the
    /// table's with the twins and those entries' views in place and the null
    /// slot past the table's end.
    ///
    /// The stage reads its lists through one raw view of a scratch chunk: a
    /// list that lies in another chunk than the bind's is copied into it,
    /// its words only, and lies there from then on.
    #[cold]
    #[inline(never)]
    fn stage_lists_select_picks(
        &self,
        compute: bool,
        table_plan: &crate::pipeline::host::TablePlan,
        selected: &mut Vec<u32>,
    ) {
        selected.clear();
        selected.extend(table_plan.indexed.iter().map(|index| {
            let constant = self.user_value(compute, index.constant_slot, RootType::Constants, index.constant_dword);
            // The shader adds i32 byte offsets and shifts by 5.
            index.byte_offset.wrapping_add(constant << index.shift) / 32
        }));
        selected.extend_from_slice(&table_plan.halves);
        selected.sort_unstable();
        selected.dedup();
        if selected.last().is_some_and(|&k| k >= LIST_MOST) {
            once!(table_plan.slot, "table entry: one selected past the most a list holds is not written");
            selected.retain(|&k| k < LIST_MOST);
        }
    }

    #[inline(never)]
    fn stage_lists_place_slow(
        &mut self,
        req: &StageListsSlowReq<'_>,
        ps: &mut PlaceScratch<'_>,
        chunk_state: &mut (usize, bool),
    ) -> Option<()> {
        let PlaceScratch { words, starts, viewed, twins, twin_kinds } = ps;
        let StageListsSlowReq {
            list,
            bl: BoundLists { heap, host, heap_key, .. },
            table_plan,
            at,
            slot,
            table,
            reads,
            reach,
            compute,
            stores,
            needs_slot_views,
            strip_packed,
            probe_target,
        } = *req;
        // W8C-3 (`LARP_PROBE_FRAME_WORD`): isolate & patch this screen-probe target's
        // constant buffer copy on the GPU without touching title RAM or slot-table caches.
        let frame_word = probe_target.and_then(|(target, entry)| {
            let Some(View::Constant(address, size)) = crate::descriptor::view(table + u64::from(entry) * 32) else {
                return None;
            };
            if address == 0 || size < crate::frameword::AT + 4 {
                return None;
            }
            let change = crate::frameword::next_change(target, crate::queue::presented())?;
            let (buffer, offset) = own_constants_for_frameword(
                list,
                host,
                &mut self.memo,
                &mut self.fed_held_list,
                address,
                size,
            )?;
            let patched = list.card_constants_patch(&buffer, offset, u64::from(size), u64::from(change.at), change.bytes());
            patched.then(|| (entry, buffer, offset, u64::from(size).next_multiple_of(256)))
        });
        // The entries at which the shader is shown the unsigned twin of
        // a 16-bit float or signed view (`crate::halves`).
        twins.clear();
        if !table_plan.half_dwords.is_empty() {
            half_twins_into(heap, &self.live, table, &table_plan.half_dwords, twins);
        }
        let built = self.built_ref(compute, at);
        let len = built.word_len;
        // The entries named by their bytes' place that the stage reads
        // and whose word its program takes as a slot alone
        // (`slot_views`): each with the class the layout names it as.
        viewed.clear();
        let mut viewed_mask = 0u64;
        let bytes_len = built.bytes.len();
        if needs_slot_views
            && bytes_len > 0
            && !bytes_disjoint_from_slot_views(built, table_plan, reads)
        {
            for (bi, &k) in built.bytes.iter().enumerate() {
                let hit = if reads.picks.is_empty() {
                    table_plan
                        .slot_and_named_bits
                        .get(k as usize / 64)
                        .is_some_and(|w| w & (1u64 << (k & 63)) != 0)
                } else {
                    let slot_bit = table_plan
                        .slot_bits
                        .get(k as usize / 64)
                        .is_some_and(|w| w & (1u64 << (k & 63)) != 0);
                    (table_plan.every_slot || slot_bit) && reads.has(u32::from(k))
                };
                if hit {
                    if let Some(entry_idx) = built.at.get(k as usize).and_then(|&v| usize::from(v).checked_sub(1))
                        && let Some(&e) = built.entries.get(entry_idx)
                    {
                        let raw = built.records.get(entry_idx).copied().unwrap_or(NO_RECORD);
                        viewed.push((u32::from(k), entry_kind(e), raw));
                        if bi < 64 {
                            viewed_mask |= 1u64 << bi;
                        }
                    }
                }
            }
        }
        let needs_strip = strip_packed && built.has_packed_shift;
        let pack_t252 = packed_t252_fast();
        if !needs_strip && twins.is_empty() && viewed.is_empty() && reach as usize <= len && frame_word.is_none() {
            let c = built.chunk;
            if chunk_state.0 == 0 {
                chunk_state.0 = c;
            } else if c != chunk_state.0 {
                chunk_state.1 = false;
            }
            starts.push(Placed { slot, source: Source::Table(at), len, chunk: c, offset: built.offset });
        } else if twins.is_empty()
            && frame_word.is_none()
            && reach as usize <= len
            && (viewed.is_empty() || bytes_len <= 64)
            && built.slot_chunk != 0
            && built.slot_stripped == needs_strip
            && viewed_mask == built.slot_mask
        {
            let c = built.slot_chunk;
            if chunk_state.0 == 0 {
                chunk_state.0 = c;
            } else if c != chunk_state.0 {
                chunk_state.1 = false;
            }
            starts.push(Placed { slot, source: Source::SlotTable(at), len, chunk: c, offset: built.slot_offset });
        } else {
            if reach > built.count {
                once!(
                    slot,
                    reach,
                    count = built.count,
                    "table entry: a stage names or selects one at or past the table's size, it reads the null \
                     slot"
                );
            }
            let start = words.len();
            crate::tablefill::extend_u32_fast(words, built.word_slice());
            words.resize(start + len.max(reach as usize), host.title_null());
            if needs_strip {
                for w in &mut words[start..start + len] {
                    if (*w as i32) >= 0 {
                        *w &= larp_shader::emit::TABLE_SLOT_MASK;
                    }
                }
            }
            // Each twin made readable as the kind the layout names its
            // entry as. A place the layout does not name has no twin:
            // the title wrote no record there, and it reads the null
            // slot as in the table's list.
            twin_kinds.clear();
            if !twins.is_empty() {
                for (k, ..) in twins.iter() {
                    twin_kinds.push(
                        built
                            .entries
                            .iter()
                            .find(|&&e| e & crate::tablefill::INDEX == *k)
                            .map(|&e| entry_kind(e)),
                    );
                }
                crate::halves::add(crate::halves::N::Fresh, 1);
                for ((k, view, twin), &kind) in twins.iter().zip(twin_kinds.iter()) {
                    let Some(kind) = kind else {
                        continue;
                    };
                    let word = self.twin_entry(list, host, heap_key, view, twin, kind, stores)?;
                    if let Some(w) = words.get_mut(start + *k as usize) {
                        *w = if strip_packed { word } else { pack_table_word(host, word, pack_t252) };
                    }
                }
            }
            if table_plan.every_slot {
                crate::tablefill::add(crate::tablefill::N::ByteViewsEvery, viewed.len() as u64);
            }
            for &(k, kind, raw) in viewed.iter() {
                let word = self.view_entry(list, host, heap_key, table + u64::from(k) * 32, kind, raw, stores)?;
                if let Some(w) = words.get_mut(start + k as usize) {
                    *w = if strip_packed { word } else { pack_table_word(host, word, pack_t252) };
                }
            }
            let had_frame_word = frame_word.is_some();
            if let Some((entry, buffer, offset, cb_size)) = frame_word {
                let at_idx = start + entry as usize;
                let index = if at_idx < words.len() { self.single(heap_key, host) } else { None };
                if let Some(index) = index {
                    host.raw_at(index, &buffer, offset, cb_size);
                    words[at_idx] = if strip_packed { index } else { pack_table_word(host, index, pack_t252) };
                }
                crate::frameword::WATCH.placed(index.is_some());
            }
            if !had_frame_word && twins.is_empty() && (needs_strip || !viewed.is_empty()) && reach as usize <= len && (viewed.is_empty() || bytes_len <= 64) {
                let (chunk, offset, _) = self.put(list, heap_key, host, &words[start..start + len])?;
                let b = self.built_existing_mut(compute, at);
                b.slot_words.clear();
                crate::tablefill::extend_u32_fast(&mut b.slot_words, &words[start..start + len]);
                b.slot_chunk = chunk;
                b.slot_offset = offset;
                b.slot_mask = viewed_mask;
                b.slot_stripped = needs_strip;
                words.truncate(start);
                if chunk_state.0 == 0 {
                    chunk_state.0 = chunk;
                } else if chunk != chunk_state.0 {
                    chunk_state.1 = false;
                }
                starts.push(Placed { slot, source: Source::SlotTable(at), len, chunk, offset });
            } else {
                chunk_state.1 = false;
                starts.push(Placed { slot, source: Source::Own(start), len: words.len() - start, chunk: 0, offset: 0 });
            }
        }
        Some(())
    }

    #[cold]
    #[inline(never)]
    fn stage_lists_pack_chunks(
        &mut self,
        req: &StageListsPackReq<'_>,
        words: &[u32],
        starts: &mut [Placed],
    ) -> Option<usize> {
        let StageListsPackReq { list, host, heap_key, compute } = *req;
        // The stage's own lists, together.
        if !words.is_empty() {
            let (chunk, offset, _) = self.put(list, heap_key, host, words)?;
            for p in starts.iter_mut() {
                if let Source::Own(start) = p.source {
                    (p.chunk, p.offset) = (chunk, offset + start as u64 * 4);
                }
            }
        }
        // One chunk: that of the stage's own lists, written just now, else
        // that of the first table's list. Lists elsewhere are copied into
        // room taken for them together; if that room is in another chunk
        // (the list's scratch memory has gone on to its next), that chunk
        // is the bind's and the rest follow: three rounds at most, the
        // lists in the first chunk, then those in the second.
        let mut target = starts.iter().find(|p| matches!(p.source, Source::Own(_))).unwrap_or(&starts[0]).chunk;
        for _ in 0..3 {
            let away: usize = starts.iter().filter(|p| p.chunk != target).map(|p| p.len).sum();
            if away == 0 {
                break;
            }
            let (chunk, offset, to, ring_quad) = self.place(list, heap_key, host, away)?;
            let mut at = 0;
            for p in starts.iter_mut().filter(|p| p.chunk != target) {
                {
                    let from: &[u32] = match p.source {
                        Source::Table(table) => self.built_ref(compute, table).word_slice(),
                        Source::SlotTable(table) => &self.built_ref(compute, table).slot_words,
                        Source::Own(start) => &words[start..start + p.len],
                    };
                    // SAFETY: room for `away` words at `to`, of the list's
                    // scratch memory, which nothing else writes; `at` and
                    // the list's length are within it.
                    unsafe { copy_u32_seq_inline(from.as_ptr(), to.add(at), p.len) };
                }
                (p.chunk, p.offset) = (chunk, offset + at as u64 * 4);
                match p.source {
                    Source::Table(table) => {
                        let built = self.built_existing_mut(compute, table);
                        (built.chunk, built.offset, built.ring_quad_abs) = (p.chunk, p.offset, ring_quad);
                        crate::tablefill::add(crate::tablefill::N::Copied, 1);
                    }
                    Source::SlotTable(table) => {
                        let built = self.built_existing_mut(compute, table);
                        (built.slot_chunk, built.slot_offset) = (p.chunk, p.offset);
                        crate::tablefill::add(crate::tablefill::N::Copied, 1);
                    }
                    Source::Own(_) => {}
                }
                at += p.len;
            }
            target = chunk;
        }
        Some(target)
    }

    #[cold]
    #[inline(never)]
    fn stage_lists_fixed_rebase(
        &mut self,
        req: &StageListsPackReq<'_>,
        span: crate::pipeline::host::FixedList,
        p: &Placed,
        words: &[u32],
    ) -> Option<(u64, u32)> {
        let StageListsPackReq { list, host, heap_key, compute } = *req;
        let from: &[u32] = match p.source {
            Source::Table(table) => self.built_ref(compute, table).word_slice(),
            Source::SlotTable(table) => &self.built_ref(compute, table).slot_words,
            Source::Own(start) => &words[start..start + p.len],
        };
        let padded = span.padded(from, host.title_null());
        let (chunk, at, _) = self.put(list, heap_key, host, &padded)?;
        let lv = if self.last_list_view.0 == heap_key && self.last_list_view.1 == chunk {
            self.last_list_view.2
        } else if chunk != 0 && chunk == crate::descriptor::indirection::slot_table_ring_chunk() {
            let (_, slot, base, width) = host.slot_table_ring_view()?;
            let v = ListView { slot, base, width };
            self.last_list_view = (heap_key, chunk, v);
            v
        } else {
            self.list_views.iter().find(|&&(h, c, _)| h == heap_key && c == chunk)?.2
        };
        span.rebased(lv.base, lv.width, at)
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_lists(
        &mut self,
        list: &HostList,
        bl: BoundLists<'_>,
        t: &crate::pipeline::Translated,
        plan: &crate::pipeline::host::Plan,
        fixed_list: Option<crate::pipeline::host::FixedList>,
        compute: bool,
        stores: bool,
        shared_reads: &[crate::pipeline::host::SharedTableRead],
        made_offsets: &mut [u32; MADE_INLINE_SLOTS],
        made_mask: &mut u64,
        stage_counts: &mut Option<Counts>,
        stage_ctx_cache: &mut Option<crate::descriptor::stage::StageLookupCtx>,
        ls: &mut ListScratch,
    ) -> Option<(Arg, u64)> {
        let ListScratch { words, starts, selected, viewed, twins, twin_kinds } = ls;
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        let BoundLists { heap, host, heap_key, staged_here } = bl;
        let list_id = list.id();
        let live_serial = self.live.serial();
        // The counts the lists stand under, before any record's slot is
        // loaded: reused across stages of one `State::bind` unless a stage
        // calls `stand()` (which may refresh buffers/textures).
        let now = match *stage_counts {
            Some(c) => c,
            None => {
                let moved = crate::descriptor::stage::moved_domains();
                self.seen.refreshes_now(list);
                self.seen.textures_now(list);
                self.seen.objects_now();
                let c = Counts {
                    moved,
                    buffers: self.seen.buffers_emptied,
                    textures: self.seen.textures_emptied,
                    objects: self.seen.objects_emptied,
                };
                *stage_counts = Some(c);
                c
            }
        };
        if !t.host.half_views.is_empty() {
            crate::halves::add(crate::halves::N::Binds, 1);
        }
        // W8C-3 (`LARP_PROBE_FRAME_WORD`): zero-cost when off (1 OnceLock load).
        let probe = if compute && crate::frameword::on() {
            crate::frameword::tick_present(crate::queue::presented());
            crate::frameword::target_of(self.pipeline, std::ptr::from_ref(t) as usize, || {
                program_hash(self.pipeline, t)
            })
            .zip(
                t.host
                    .user_data
                    .iter()
                    .find(|u| u.index == crate::frameword::TABLE_DWORD && u.root == RootType::Table)
                    .map(|u| u.slot),
            )
        } else {
            None
        };
        let mut first_chunk: usize = 0;
        let mut all_same_chunk = true;
        let pack_t252 = packed_t252_fast();
        let mut now_shift_epoch = if pack_t252 { host.table_shift_epoch() } else { 0 };
        let mut shift_epoch_dirty = false;
        for table_plan in &plan.tables {
            let slot = table_plan.slot;
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            // A table of another heap (samplers): as without lists, its
            // entries' host slots made from the title's records. (The view
            // heap is the bound heap `heap_of` asks first, and the other
            // is a sampler heap: the table is of the view heap exactly
            // when it lies in it.)
            let Some(first) = heap.index(table) else {
                self.stage_lists_sampler_fallback(list, table_plan, compute, stores);
                continue;
            };
            if shift_epoch_dirty {
                now_shift_epoch = host.table_shift_epoch();
                shift_epoch_dirty = false;
            }
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::LIST_TABLES, 1);
            let slot_idx = usize::from(slot);
            let slot_entry = self.table_slots[usize::from(compute)]
                .get(slot_idx)
                .filter(|s| s.state_gen == self.slot_table_gen && s.table == table);
            let described = slot_entry.map_or(Described::None, |s| s.described);
            let at = match described {
                Described::None => {
                    stage_lists_undescribed_cold(slot, table);
                    return None;
                }
                Described::Transient(_) => At::Slot(slot),
                Described::Persistent(i) => At::Persistent(i),
            };
            // The entries the stage reads beside those it names: those it
            // selects by a root constant, those it moves halves through (a
            // range of several views names only its first).
            let picks: &[u32] = if table_plan.indexed.is_empty() && table_plan.halves.last().is_none_or(|&k| k < LIST_MOST) {
                &table_plan.halves
            } else {
                self.stage_lists_select_picks(compute, table_plan, selected);
                &selected[..]
            };
            let reach = (table_plan.named.len() as u32).max(picks.last().map_or(0, |&k| k + 1));
            let reads = Reads { bits: &table_plan.named_bits, picks };
            let writes = match described {
                Described::Persistent(i) => crate::tablefill::writes(i),
                _ => 0,
            };
            let needs_slot_views = table_plan.every_slot || !table_plan.slot_bits.is_empty();
            let strip_packed = !t.host.packed_t252;
            let probe_target = probe.and_then(|(target, pslot)| (pslot == slot).then_some(target));
            // Fast path: table already stands under `now` and owes no work for `reads`.
            // Keeps the single `&Built` lookup live for the common un-twinned/un-viewed path,
            // avoiding `lent` swap, `stand()`, and a redundant second `built_ref` lookup.
            let fast_placed = {
                let maybe_built = match at {
                    At::Slot(_) => slot_entry.map(|s| &*s.built),
                    At::Persistent(i) => self.persistent.get(i),
                };
                if let Some(b) = maybe_built
                    && b.made
                    && b.part == self.part
                    && b.list == list_id
                    && b.live == live_serial
                    && b.heap == heap_key
                    && b.writes == writes
                    && (!pack_t252 || b.shift_epoch == now_shift_epoch)
                    && !b.moved_stale(now.moved)
                    && ((b.lasts_mask & LASTS_MASK_COUNTS) == 0
                        || (b.counts.buffers == now.buffers && b.counts.textures == now.textures))
                    && ((b.lasts_mask & LASTS_MASK_OPENING) == 0 || b.counts.objects == now.objects)
                    && (b.owed == 0 || !built_owes_reads(b, reads))
                {
                    let owed = b.owed;
                    let len = b.word_len;
                    let needs_strip = strip_packed && b.has_packed_shift;
                    let no_byte_slots = !needs_slot_views
                        || b.bytes.is_empty()
                        || bytes_disjoint_from_slot_views(b, table_plan, reads);
                    let placed_if_simple = if probe_target.is_some()
                        || !table_plan.half_dwords.is_empty()
                        || reach as usize > len
                    {
                        None
                    } else if !needs_strip && no_byte_slots {
                        Some(Placed {
                            slot,
                            source: Source::Table(at),
                            len,
                            chunk: b.chunk,
                            offset: b.offset,
                        })
                    } else {
                        stage_lists_fast_slot_table(
                            b,
                            table_plan,
                            reads,
                            at,
                            slot,
                            len,
                            needs_strip,
                            needs_slot_views,
                            no_byte_slots,
                        )
                    };
                    Some((owed, placed_if_simple))
                } else {
                    None
                }
            };
            if let Some((owed, placed_if_simple)) = fast_placed {
                crate::tablefill::add(crate::tablefill::N::Found, 1);
                if owed == 0 {
                    crate::tablefill::add(crate::tablefill::N::Skipped, 1);
                }
                if let Some(placed) = placed_if_simple {
                    if first_chunk == 0 {
                        first_chunk = placed.chunk;
                    } else if placed.chunk != first_chunk {
                        all_same_chunk = false;
                    }
                    starts.push(placed);
                    #[cfg(feature = "diagnostics")]
                    if !table_plan.constant_reads.is_empty() {
                        let built = self.built_ref(compute, at);
                        for &(dword, end, computed) in &table_plan.constant_reads {
                            let k = (dword / 8) as usize;
                            let word = built.word_slice().get(k).copied();
                            if word.is_some_and(|w| w & larp_shader::emit::CONSTANTS_IN_HEAP != 0)
                                && let Some(View::Constant(address, size)) = crate::descriptor::view(table + k as u64 * 32)
                            {
                                let place = (std::ptr::from_ref(t) as usize, slot, dword);
                                crate::constcheck::read_past(place, address, size, end, computed, || program_of(self.pipeline, t));
                            }
                        }
                    }
                    continue;
                }
            } else {
                let lent = self.lent.take().unwrap_or_default();
                let mut built = std::mem::replace(self.built_mut(compute, at), lent);
                let (stand_reads, stand_stores) = if let Some(shared) = shared_reads.iter().find(|r| r.slot == slot) {
                    (Reads { bits: &shared.named_bits, picks: reads.picks }, stores || shared.any_stores)
                } else {
                    (reads, stores)
                };
                let stood = self.stand(list, host, heap, heap_key, staged_here, (table, first, described, writes), now, (pack_t252, now_shift_epoch), stand_reads, stand_stores, &mut built, stage_ctx_cache);
                let stood_placed = if stood.is_some()
                    && probe_target.is_none()
                    && !(strip_packed && built.has_packed_shift)
                    && (!needs_slot_views
                        || built.bytes.is_empty()
                        || bytes_disjoint_from_slot_views(&built, table_plan, reads))
                    && table_plan.half_dwords.is_empty()
                    && reach as usize <= built.word_len
                {
                    Some(Placed {
                        slot,
                        source: Source::Table(at),
                        len: built.word_len,
                        chunk: built.chunk,
                        offset: built.offset,
                    })
                } else {
                    None
                };
                self.lent = Some(std::mem::replace(self.built_existing_mut(compute, at), built));
                let touched = stood?;
                if pack_t252 {
                    shift_epoch_dirty = true;
                }
                if touched {
                    *stage_counts = None;
                }
                if let Some(placed) = stood_placed {
                    if first_chunk == 0 {
                        first_chunk = placed.chunk;
                    } else if placed.chunk != first_chunk {
                        all_same_chunk = false;
                    }
                    starts.push(placed);
                    #[cfg(feature = "diagnostics")]
                    if !table_plan.constant_reads.is_empty() {
                        let built = self.built_ref(compute, at);
                        for &(dword, end, computed) in &table_plan.constant_reads {
                            let k = (dword / 8) as usize;
                            let word = built.word_slice().get(k).copied();
                            if word.is_some_and(|w| w & larp_shader::emit::CONSTANTS_IN_HEAP != 0)
                                && let Some(View::Constant(address, size)) = crate::descriptor::view(table + k as u64 * 32)
                            {
                                let place = (std::ptr::from_ref(t) as usize, slot, dword);
                                crate::constcheck::read_past(place, address, size, end, computed, || program_of(self.pipeline, t));
                            }
                        }
                    }
                    continue;
                }
            }
            let slow_req = StageListsSlowReq {
                list,
                bl,
                table_plan,
                at,
                slot,
                table,
                reads,
                reach,
                compute,
                stores,
                needs_slot_views,
                strip_packed,
                probe_target,
            };
            let mut place_scratch = PlaceScratch { words, starts, viewed, twins, twin_kinds };
            let mut chunk_state = (first_chunk, all_same_chunk);
            self.stage_lists_place_slow(&slow_req, &mut place_scratch, &mut chunk_state)?;
            (first_chunk, all_same_chunk) = chunk_state;
            // Diagnostics: the constant views in the heap view this stage
            // reads past their size (`crate::constcheck::read_past`).
            #[cfg(feature = "diagnostics")]
            if let Some(placed) = starts.last() {
                for &(dword, end, computed) in &table_plan.constant_reads {
                    let k = (dword / 8) as usize;
                    let word = match placed.source {
                        Source::Table(at) => self.built_ref(compute, at).word_slice().get(k).copied(),
                        Source::SlotTable(at) => self.built_ref(compute, at).slot_words.get(k).copied(),
                        Source::Own(start) => words[start..start + placed.len].get(k).copied(),
                    };
                    if word.is_some_and(|w| w & larp_shader::emit::CONSTANTS_IN_HEAP != 0)
                        && let Some(View::Constant(address, size)) = crate::descriptor::view(table + k as u64 * 32)
                    {
                        let place = (std::ptr::from_ref(t) as usize, slot, dword);
                        crate::constcheck::read_past(place, address, size, end, computed, || program_of(self.pipeline, t));
                    }
                }
            }
        }
        // A stage that reads no view table here still reads its view.
        let lone = starts.is_empty();
        if lone {
            stage_lists_lone_table(fixed_list, host, words, starts);
        }
        let target = if words.is_empty() && all_same_chunk && !lone {
            first_chunk
        } else {
            let pack_req = StageListsPackReq { list, host, heap_key, compute };
            self.stage_lists_pack_chunks(&pack_req, words, starts)?
        };
        // Diagnostics: the lists' slots that show a destroyed object
        // (`crate::shows`).
        #[cfg(feature = "diagnostics")]
        if crate::shows::stale_any() {
            for p in starts.iter() {
                let list_words: &[u32] = match p.source {
                    Source::Table(table) => self.built_ref(compute, table).word_slice(),
                    Source::SlotTable(table) => &self.built_ref(compute, table).slot_words,
                    Source::Own(start) => &words[start..start + p.len],
                };
                crate::shows::listed(list_words, |slot| host.cpu(unpack_table_slot(slot)).ptr, || program_of(self.pipeline, t));
            }
        }
        let view = if target != 0 && self.last_list_view.0 == heap_key && self.last_list_view.1 == target {
            Some(self.last_list_view.2)
        } else if target != 0 && target == crate::descriptor::indirection::slot_table_ring_chunk() {
            host.slot_table_ring_view().map(|(_, slot, base, width)| {
                let v = ListView { slot, base, width };
                self.last_list_view = (heap_key, target, v);
                v
            })
        } else if let Some(&(_, _, view)) = self.list_views.iter().find(|&&(h, c, _)| h == heap_key && c == target) {
            if target != 0 {
                self.last_list_view = (heap_key, target, view);
            }
            Some(view)
        } else {
            None
        };
        let view = match view {
            Some(view) if all_same_chunk || starts.iter().all(|p| p.chunk == target) => view,
            _ => {
                stage_lists_no_chunk_cold();
                return None;
            }
        };
        if let Some(span) = fixed_list {
            let p = starts.first()?;
            let bound = match span.binding(view.base, view.width, p.offset, p.len) {
                Some(b) => b,
                None => {
                    let pack_req = StageListsPackReq { list, host, heap_key, compute };
                    self.stage_lists_fixed_rebase(&pack_req, span, p, words)?
                }
            };
            let (base, off) = bound;
            let s = span.slot as usize;
            if s < MADE_INLINE_SLOTS {
                made_offsets[s] = off;
                *made_mask |= 1u64 << span.slot;
            } else {
                self.scratch.made.push((span.slot, off));
                if s < 64 {
                    *made_mask |= 1u64 << span.slot;
                }
            }
            return Some((Arg::Srv, base));
        }
        if !lone {
            for p in starts.iter() {
                let off = (p.offset * 8) as u32;
                let s = p.slot as usize;
                if s < MADE_INLINE_SLOTS {
                    made_offsets[s] = off;
                    *made_mask |= 1u64 << p.slot;
                } else {
                    self.scratch.made.push((p.slot, off));
                    if s < 64 {
                        *made_mask |= 1u64 << p.slot;
                    }
                }
            }
        }
        Some((Arg::Table, host.gpu_handle(view.slot).ptr))
    }

    #[cold]
    #[inline(never)]
    fn stage_lists_sampler_fallback(
        &mut self,
        list: &HostList,
        table_plan: &crate::pipeline::host::TablePlan,
        compute: bool,
        stores: bool,
    ) {
        for u in &table_plan.used {
            if !self.past_host(u, compute) {
                self.table_entry(list, u, compute, stores);
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn stand_carry_entry_unclean(
        &mut self,
        ctx: &ListEntryCtx<'_>,
        s: &mut CarryLoopState<'_>,
        i: usize,
    ) -> Option<()> {
        let built = &mut *s.built;
        let old = built.entries[i];
        let k = old & crate::tablefill::INDEX;
        let handle_k = s.table + u64::from(k) * 32;
        let (in_range, record) = if s.all_in_heap || k < s.in_heap {
            // SAFETY: an entry of the thread-private transient table in the view heap, 32 bytes.
            (true, unsafe { (handle_k as *const [u64; 4]).read_unaligned() })
        } else {
            (false, NO_RECORD)
        };
        let same_record = in_range && record_eq_32(&built.records[i], &record);
        if same_record && (old & ENTRY_CARRIABLE) != 0 {
            let mut cur_e = old;
            if s.pack_t252 && !s.shifts_clean && (old & ENTRY_BYTES) == 0 {
                let cur_word = built.words[k as usize];
                if (cur_word as i32) >= 0 {
                    let repacked = pack_table_word_from(
                        s.shifts,
                        cur_word & larp_shader::emit::TABLE_SLOT_MASK,
                        true,
                    );
                    let entry_packed = word_has_packed_shift(repacked);
                    if repacked != cur_word {
                        built.words[k as usize] = repacked;
                        s.changed = true;
                    }
                    cur_e = if entry_packed {
                        cur_e | ENTRY_PACKED_SHIFT
                    } else {
                        cur_e & !ENTRY_PACKED_SHIFT
                    };
                    if cur_e != old {
                        built.entries[i] = cur_e;
                    }
                }
            }
            #[cfg(feature = "diagnostics")]
            if crate::perf_flags::diag_checks() {
                let was_bytes = (cur_e & ENTRY_BYTES) != 0;
                self.carry_checked(
                    ctx.list,
                    in_range.then_some(s.first + k),
                    ctx.host,
                    ctx.heap_key,
                    ctx.staged_here,
                    handle_k,
                    cur_e,
                    built.words[k as usize],
                    was_bytes,
                );
            }
            if s.pack_t252 && (cur_e & ENTRY_PACKED_SHIFT) != 0 {
                s.has_packed_shift = true;
            }
            if s.counts_clean && (cur_e & OWED) == 0 {
                s.lasts_mask |= Lasts::mask_bit_of(cur_e);
                s.carried_slow += 1;
                return Some(());
            }
            let next_e = if s.counts_clean {
                cur_e
            } else {
                match Lasts::of(cur_e) {
                    Lasts::Counts if s.emptied => cur_e | OWED,
                    Lasts::Opening if s.opened => cur_e | OWED,
                    _ => cur_e,
                }
            };
            if next_e != cur_e {
                built.entries[i] = next_e;
            }
            if next_e & OWED != 0 {
                let w = k as usize / 64;
                built.owing[w] |= 1 << (k % 64);
                built.owed += 1;
                s.owing_lo = s.owing_lo.min(w);
                s.owing_hi = s.owing_hi.max(w + 1);
            } else {
                s.lasts_mask |= Lasts::mask_bit_of(next_e);
            }
            s.carried_slow += 1;
            return Some(());
        }
        if same_record && (old & UNBUILT) != 0 && !s.reads.has(k) {
            let w = k as usize / 64;
            built.owing[w] |= 1 << (k % 64);
            built.owed += 1;
            s.owing_lo = s.owing_lo.min(w);
            s.owing_hi = s.owing_hi.max(w + 1);
            s.carried_slow += 1;
            return Some(());
        }
        self.stand_carry_entry_miss(ctx, s, i, old, in_range, record, same_record)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn stand_carry_entry_miss(
        &mut self,
        ctx: &ListEntryCtx<'_>,
        s: &mut CarryLoopState<'_>,
        i: usize,
        old: u32,
        in_range: bool,
        record: [u64; 4],
        same_record: bool,
    ) -> Option<()> {
        let built = &mut *s.built;
        let k = old & crate::tablefill::INDEX;
        let handle_k = s.table + u64::from(k) * 32;
        let own = Own::of(old);
        let kept = (same_record && (old & UNBUILT) == 0 && own != Own::Place)
            .then(|| (own, unpack_table_slot(built.words[k as usize])));
        let may_be_bytes = in_range && crate::descriptor::stage::is_carried_bytes_raw(record);
        if !may_be_bytes && kept.is_none() && s.unbuilt && !s.reads.has(k) {
            s.bytes_dirty |= (old & ENTRY_BYTES) != 0;
            let w = (k as usize) >> 6;
            built.owing[w] |= 1u64 << (k & 63);
            built.owed += 1;
            s.owing_lo = s.owing_lo.min(w);
            s.owing_hi = s.owing_hi.max(w + 1);
            built.records[i] = record;
            built.entries[i] = mark_unbuilt(old);
            return Some(());
        }
        let parsed = if in_range {
            crate::descriptor::parse_raw_record(record)
        } else {
            crate::descriptor::ParsedRecord::Empty
        };
        let bytes_word = if may_be_bytes
            && let crate::descriptor::ParsedRecord::Staged(r) = &parsed
        {
            let stage_ctx = *s.stage_ctx_local.get_or_insert_with(|| stage_ctx_for(s.stage_ctx_cache, s.now.moved));
            bytes_word_from_range_ctx(
                ctx.list,
                s.list_id,
                ctx.host,
                s.hv_range,
                stage_ctx.placed_active,
                &mut self.fed_held_list,
                r,
                entry_kind(old),
            )
        } else {
            None
        };
        let read_k = bytes_word.is_none() && s.reads.has(k);
        let is_bytes = bytes_word.is_some();
        let was_bytes = (old & ENTRY_BYTES) != 0;
        if was_bytes != is_bytes {
            s.bytes_dirty = true;
        }
        if !is_bytes && kept.is_none() && !read_k && s.unbuilt {
            let w = (k as usize) >> 6;
            built.owing[w] |= 1u64 << (k & 63);
            built.owed += 1;
            s.owing_lo = s.owing_lo.min(w);
            s.owing_hi = s.owing_hi.max(w + 1);
            built.records[i] = record;
            built.entries[i] = mark_unbuilt(old);
            return Some(());
        }
        let entry = match bytes_word {
            Some(word) => Entry {
                word,
                owed: false,
                lasts: Lasts::List,
                own: Own::Place,
                domain: 0,
                list_dynamic: false,
            },
            None => {
                #[cfg(not(feature = "diagnostics"))]
                let inline_const = match parsed {
                    crate::descriptor::ParsedRecord::Constant(address, size)
                        if (address == 0 || size == 0) && self.null_const_slot.0 == ctx.heap_key =>
                    {
                        Some(Entry {
                            word: self.null_const_slot.1,
                            owed: false,
                            lasts: Lasts::List,
                            own: Own::None,
                            domain: 0,
                            list_dynamic: true,
                        })
                    }
                    crate::descriptor::ParsedRecord::Constant(address, size)
                        if address != 0 && size != 0 && self.fed_held_list == s.list_id =>
                    {
                        s.hv_range.and_then(|(start, end)| {
                            (address >= start
                                && address.saturating_add(u64::from(size)) <= end
                                && (address - start).is_multiple_of(16))
                            .then(|| Entry {
                                word: larp_shader::emit::CONSTANTS_IN_HEAP | (((address - start) / 16) as u32),
                                owed: false,
                                lasts: Lasts::List,
                                own: Own::Place,
                                domain: 0,
                                list_dynamic: false,
                            })
                        })
                    }
                    _ => None,
                };
                #[cfg(feature = "diagnostics")]
                let inline_const: Option<Entry> = None;
                if let Some(e) = inline_const {
                    e
                } else {
                    let stage_ctx = s.stage_ctx_local.get_or_insert_with(|| stage_ctx_for(s.stage_ctx_cache, s.now.moved));
                    let mut entry_touched = false;
                    let e = self.list_entry(
                        ctx,
                        in_range,
                        handle_k,
                        entry_kind(old),
                        read_k,
                        kept,
                        Some(parsed),
                        stage_ctx,
                        Some(&mut entry_touched),
                    )?;
                    s.touched_counts |= entry_touched;
                    e
                }
            }
        };
        built.stage_domains |= entry.domain;
        if entry.owed {
            let w = k as usize / 64;
            built.owing[w] |= 1 << (k % 64);
            built.owed += 1;
            s.owing_lo = s.owing_lo.min(w);
            s.owing_hi = s.owing_hi.max(w + 1);
            // Only entries that `list_entry` already made readable for this bind
            // (`read_k`) and that remain `owed` need `built.found` suppression below.
            if read_k {
                if built.found.is_empty() {
                    built.found.resize(s.owing_words, 0);
                }
                built.found[w] |= 1 << (k % 64);
            }
        } else {
            s.lasts_mask |= entry.lasts.mask_bit();
        }
        let packed = pack_table_word_from(s.shifts, entry.word, s.pack_t252);
        let entry_packed_shift = s.pack_t252 && word_has_packed_shift(packed);
        s.has_packed_shift |= entry_packed_shift;
        s.changed |= packed != built.words[k as usize];
        built.words[k as usize] = packed;
        built.records[i] = record;
        built.entries[i] = walked(old, &entry, is_bytes, entry_packed_shift);
        Some(())
    }

    #[inline(never)]
    fn stand_build_fresh(
        &mut self,
        ctx: &ListEntryCtx<'_>,
        req: &mut StandBuildReq<'_>,
        built: &mut Built,
    ) -> Option<bool> {
        use crate::tablefill::{self, N};
        let mut stage_ctx_local: Option<crate::descriptor::stage::StageLookupCtx> = None;
        let _ = req.first;
        built.clean_active_slots();
        built.slot_chunk = 0;
        built.slot_mask = 0;
        built.stage_domains = 0;
        built.entries.clear();
        built.clear_bytes();
        let count = tablefill::entries(req.described, &mut built.entries)?;
        let n_words = count.max(1) as usize;
        let title_null = ctx.host.title_null();
        if built.filled_valid && built.filled_null == title_null && built.words.len() == built.at.len() {
            if built.words.len() < n_words {
                built.words.resize(n_words, title_null);
                built.at.resize(n_words, 0);
            }
        } else {
            built.words.clear();
            built.words.resize(n_words, title_null);
            built.at.clear();
            built.at.resize(n_words, 0);
            built.filled_valid = true;
            built.filled_null = title_null;
            built.dirty_word_len = 0;
        }
        built.word_len = n_words;
        built.records.clear();
        built.records.reserve(built.entries.len());
        let owing_words = n_words.div_ceil(64);
        if built.owing.len() == owing_words {
            if built.owed > 0 {
                let hi = built.owing_hi.min(owing_words);
                let lo = built.owing_lo.min(hi);
                zero_u64_inline(&mut built.owing[lo..hi]);
            }
        } else {
            built.owing.clear();
            built.owing.resize(owing_words, 0);
        }
        built.owed = 0;
        let mut lasts_mask = 0u8;
        let mut has_packed_shift = false;
        let mut has_list_owned = false;
        let mut words_or = 0u32;
        let mut owing_lo = usize::MAX;
        let mut owing_hi = 0usize;
        let all_in_heap = count <= req.in_heap;
        let hv_range = ctx.host.heap_view_range();
        let unbuilt = unbuilt_on();
        let is_transient = req.is_transient;
        let n_entries = built.entries.len();
        for i in 0..n_entries {
            #[cfg(target_arch = "x86_64")]
            if is_transient && i + 2 < n_entries {
                // SAFETY: `i + 2 < n_entries == built.entries.len()`.
                let next_k = unsafe { (*built.entries.get_unchecked(i + 2)) & tablefill::INDEX };
                if all_in_heap || next_k < req.in_heap {
                    // SAFETY: prefetching thread-private transient descriptor heap entry.
                    unsafe {
                        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                            (req.table + u64::from(next_k) * 32) as *const i8,
                        );
                    }
                }
            }
            // SAFETY: `i < n_entries == built.entries.len()`.
            let e = unsafe { *built.entries.get_unchecked(i) };
            let k = e & tablefill::INDEX;
            let slot = k as TableSlot;
            let in_range = all_in_heap || k < req.in_heap;
            let is_read = req.reads.has(k);
            let handle_k = req.table + u64::from(k) * 32;
            let (record, parsed) = if !in_range {
                if !is_read && unbuilt {
                    let w = (k as usize) >> 6;
                    built.owing[w] |= 1u64 << (k & 63);
                    built.owed += 1;
                    owing_lo = owing_lo.min(w);
                    owing_hi = owing_hi.max(w + 1);
                    built.at[k as usize] = i as u16 + 1;
                    // SAFETY: `built.records` reserved `n_entries` and `i < n_entries`.
                    unsafe { built.records.as_mut_ptr().add(i).write(NO_RECORD) };
                    built.entries[i] = mark_unbuilt(e);
                    continue;
                }
                (NO_RECORD, crate::descriptor::ParsedRecord::Empty)
            } else if is_transient {
                // SAFETY: an entry of the thread-private transient table in the view heap, 32 bytes.
                let raw = unsafe { (handle_k as *const [u64; 4]).read_unaligned() };
                if !is_read && unbuilt && !crate::descriptor::stage::is_carried_bytes_raw(raw) {
                    let w = (k as usize) >> 6;
                    built.owing[w] |= 1u64 << (k & 63);
                    built.owed += 1;
                    owing_lo = owing_lo.min(w);
                    owing_hi = owing_hi.max(w + 1);
                    built.at[k as usize] = i as u16 + 1;
                    // SAFETY: `built.records` reserved `n_entries` and `i < n_entries`.
                    unsafe { built.records.as_mut_ptr().add(i).write(raw) };
                    built.entries[i] = mark_unbuilt(e);
                    continue;
                }
                (raw, crate::descriptor::parse_raw_record(raw))
            } else {
                crate::descriptor::read_parsed_record(handle_k)
            };
            let bytes_word = if crate::descriptor::stage::is_carried_bytes_raw(record)
                && let crate::descriptor::ParsedRecord::Staged(r) = &parsed
            {
                let stage_ctx = *stage_ctx_local.get_or_insert_with(|| stage_ctx_for(req.stage_ctx_cache, req.now.moved));
                bytes_word_from_range_ctx(
                    ctx.list,
                    req.list_id,
                    ctx.host,
                    hv_range,
                    stage_ctx.placed_active,
                    &mut self.fed_held_list,
                    r,
                    entry_kind(e),
                )
            } else {
                None
            };
            let is_bytes = bytes_word.is_some();
            if !is_bytes && !is_read && unbuilt {
                let w = (k as usize) >> 6;
                built.owing[w] |= 1u64 << (k & 63);
                built.owed += 1;
                owing_lo = owing_lo.min(w);
                owing_hi = owing_hi.max(w + 1);
                built.at[k as usize] = i as u16 + 1;
                // SAFETY: `built.records` reserved `n_entries` and `i < n_entries`.
                unsafe { built.records.as_mut_ptr().add(i).write(record) };
                built.entries[i] = mark_unbuilt(e);
                continue;
            }
            let entry = match bytes_word {
                Some(word) => {
                    built.push_byte_slot(slot);
                    Entry {
                        word,
                        owed: false,
                        lasts: Lasts::List,
                        own: Own::Place,
                        domain: 0,
                        list_dynamic: false,
                    }
                }
                None => {
                    #[cfg(not(feature = "diagnostics"))]
                    let inline_const = match parsed {
                        crate::descriptor::ParsedRecord::Constant(address, size)
                            if (address == 0 || size == 0) && self.null_const_slot.0 == ctx.heap_key =>
                        {
                            Some(Entry {
                                word: self.null_const_slot.1,
                                owed: false,
                                lasts: Lasts::List,
                                own: Own::None,
                                domain: 0,
                                list_dynamic: true,
                            })
                        }
                        crate::descriptor::ParsedRecord::Constant(address, size)
                            if address != 0 && size != 0 && self.fed_held_list == req.list_id =>
                        {
                            hv_range.and_then(|(start, end)| {
                                (address >= start
                                    && address.saturating_add(u64::from(size)) <= end
                                    && (address - start).is_multiple_of(16))
                                .then(|| Entry {
                                    word: larp_shader::emit::CONSTANTS_IN_HEAP | (((address - start) / 16) as u32),
                                    owed: false,
                                    lasts: Lasts::List,
                                    own: Own::Place,
                                    domain: 0,
                                    list_dynamic: false,
                                })
                            })
                        }
                        _ => None,
                    };
                    #[cfg(feature = "diagnostics")]
                    let inline_const: Option<Entry> = None;
                    if let Some(e) = inline_const {
                        e
                    } else {
                        let stage_ctx = stage_ctx_local.get_or_insert_with(|| stage_ctx_for(req.stage_ctx_cache, req.now.moved));
                        self.list_entry(
                            ctx,
                            in_range,
                            handle_k,
                            entry_kind(e),
                            is_read,
                            None,
                            Some(parsed),
                            stage_ctx,
                            None,
                        )?
                    }
                }
            };
            built.stage_domains |= entry.domain;
            if entry.owed {
                let w = k as usize / 64;
                built.owing[w] |= 1 << (k % 64);
                built.owed += 1;
                owing_lo = owing_lo.min(w);
                owing_hi = owing_hi.max(w + 1);
            } else {
                lasts_mask |= entry.lasts.mask_bit();
            }
            let packed = pack_table_word_from(req.shifts, entry.word, req.pack_t252);
            let entry_packed_shift = req.pack_t252 && word_has_packed_shift(packed);
            has_packed_shift |= entry_packed_shift;
            words_or |= packed;
            built.words[k as usize] = packed;
            built.at[k as usize] = i as u16 + 1;
            // SAFETY: `built.records` reserved `n_entries` and `i < n_entries`.
            unsafe { built.records.as_mut_ptr().add(i).write(record) };
            let next_e = walked(e, &entry, is_bytes, entry_packed_shift);
            has_list_owned |= entry_is_list_owned(next_e);
            built.entries[i] = next_e;
        }
        // SAFETY: every index in `0..n_entries` was written above before completing the loop.
        unsafe { built.records.set_len(n_entries) };
        built.has_packed_shift = has_packed_shift;
        built.shift_epoch = req.now_shift_epoch;
        built.has_list_owned = has_list_owned;
        built.has_fed_heap_ref = !built.bytes.is_empty()
            || (words_or & larp_shader::emit::CONSTANTS_IN_HEAP) != 0;
        built.lasts_mask = lasts_mask;
        if built.owed == 0 {
            built.owing_lo = 0;
            built.owing_hi = 0;
        } else {
            built.owing_lo = owing_lo;
            built.owing_hi = owing_hi;
        }
        (built.chunk, built.offset, built.ring_quad_abs) =
            self.put(ctx.list, ctx.heap_key, ctx.host, built.word_slice())?;
        (built.part, built.list, built.live, built.heap, built.writes) =
            (self.part, req.list_id, self.live.serial(), ctx.heap_key, req.writes);
        (built.counts, built.count, built.layout, built.layout_hdr, built.made) =
            (req.now, count, req.layout, tablefill::layout_header(req.layout), true);
        tablefill::add(
            if matches!(req.described, Described::Persistent(_)) { N::BuiltPersistent } else { N::BuiltTransient },
            1,
        );
        tablefill::add(N::Entries, built.entries.len() as u64);
        tablefill::add(N::Bytes, built.bytes.len() as u64);
        Some(true)
    }

    #[cold]
    #[inline(never)]
    fn stand_retake_moved(
        &mut self,
        ctx: &ListEntryCtx<'_>,
        req: &mut StandRetakeReq<'_>,
        built: &mut Built,
    ) -> Option<bool> {
        use crate::tablefill::{self, N};
        let _ = req.first;
        // Taken again by the function that built it: a word that changed
        // (a staged view's slot moved) is written with the rest anew, as
        // the draws recorded before read the list where it lies.
        tablefill::add(N::Retaken, 1);
        let stage_ctx = stage_ctx_for(req.stage_ctx_cache, req.now.moved);
        let owing_words = built.word_len.div_ceil(64);
        if built.owing.len() != owing_words {
            built.owing.clear();
            built.owing.resize(owing_words, 0);
        } else if built.owed > 0 {
            let hi = built.owing_hi.min(owing_words);
            let lo = built.owing_lo.min(hi);
            zero_u64_inline(&mut built.owing[lo..hi]);
        }
        built.owed = 0;
        built.found.clear();
        let mut lasts_mask = 0u8;
        let mut owing_lo = usize::MAX;
        let mut owing_hi = 0usize;
        let mut changed = false;
        let mut new_domains = 0u8;
        let mut has_packed_shift = false;
        for (i, e) in built.entries.iter_mut().enumerate() {
            let k = *e & tablefill::INDEX;
            // (Bytes named by their place lie there for the run.)
            if (*e & ENTRY_BYTES) != 0 {
                if *e & OWED != 0 {
                    let w = k as usize / 64;
                    built.owing[w] |= 1 << (k % 64);
                    built.owed += 1;
                    owing_lo = owing_lo.min(w);
                    owing_hi = owing_hi.max(w + 1);
                } else {
                    lasts_mask |= Lasts::mask_bit_of(*e);
                }
                continue;
            }
            let read_k = req.reads.has(k);
            if (*e & UNBUILT) != 0 && !read_k {
                let w = k as usize / 64;
                built.owing[w] |= 1 << (k % 64);
                built.owed += 1;
                owing_lo = owing_lo.min(w);
                owing_hi = owing_hi.max(w + 1);
                continue;
            }
            let word = &mut built.words[k as usize];
            let kept = if (*e & UNBUILT) != 0 {
                None
            } else {
                match Own::of(*e) {
                    Own::None => None,
                    own => Some((own, unpack_table_slot(*word))),
                }
            };
            // Both transient (immutable after fill) and standing persistent tables
            // (`built.writes == writes`) already cached their 32-byte records in `built.records`.
            let pre_parsed = built
                .records
                .get(i)
                .copied()
                .filter(|&r| r != NO_RECORD)
                .map(crate::descriptor::parse_raw_record);
            let entry = self.list_entry(
                ctx,
                k < req.in_heap,
                req.table + u64::from(k) * 32,
                entry_kind(*e),
                read_k,
                kept,
                pre_parsed,
                &stage_ctx,
                None,
            );
            let Some(entry) = entry else {
                built.made = false;
                return None;
            };
            new_domains |= entry.domain;
            let packed = pack_table_word_from(req.shifts, entry.word, req.pack_t252);
            let entry_packed_shift = req.pack_t252 && word_has_packed_shift(packed);
            has_packed_shift |= entry_packed_shift;
            changed |= packed != *word;
            *word = packed;
            let next_e = walked(*e, &entry, false, entry_packed_shift);
            *e = next_e;
            if next_e & OWED != 0 {
                let w = k as usize / 64;
                built.owing[w] |= 1 << (k % 64);
                built.owed += 1;
                owing_lo = owing_lo.min(w);
                owing_hi = owing_hi.max(w + 1);
                if read_k {
                    if built.found.is_empty() {
                        built.found.resize(owing_words, 0);
                    }
                    built.found[w] |= 1 << (k % 64);
                }
            } else {
                lasts_mask |= Lasts::mask_bit_of(next_e);
            }
        }
        built.has_packed_shift = has_packed_shift;
        built.shift_epoch = req.now_shift_epoch;
        built.has_list_owned = built.entries.iter().any(|&e| entry_is_list_owned(e));
        built.has_fed_heap_ref = !built.bytes.is_empty()
            || built.word_slice().iter().any(|&w| (w & larp_shader::emit::CONSTANTS_IN_HEAP) != 0);
        built.stage_domains = new_domains;
        built.lasts_mask = lasts_mask;
        if built.owed == 0 {
            built.owing_lo = 0;
            built.owing_hi = 0;
        } else {
            built.owing_lo = owing_lo;
            built.owing_hi = owing_hi;
        }
        if changed {
            built.slot_chunk = 0;
            built.slot_mask = 0;
            let Some(place) = self.put(ctx.list, ctx.heap_key, ctx.host, built.word_slice()) else {
                built.made = false;
                return None;
            };
            (built.chunk, built.offset, built.ring_quad_abs) = place;
        }
        built.counts = req.now;
        built.found.clear();
        Some(true)
    }

    #[cold]
    #[inline(never)]
    fn stand_reowe_counts(built: &mut Built, now: Counts) {
        use crate::tablefill::{self, N};
        // What lasted until a count that moved is owed again: bits
        // emptied, a write lock on a buffer object opened.
        let emptied = (built.counts.buffers, built.counts.textures) != (now.buffers, now.textures);
        let opened = built.counts.objects != now.objects;
        let need_emptied = emptied && (built.lasts_mask & LASTS_MASK_COUNTS) != 0;
        let need_opened = opened && (built.lasts_mask & LASTS_MASK_OPENING) != 0;
        if need_emptied || need_opened {
            if need_emptied {
                tablefill::add(N::Emptied, 1);
            }
            if need_opened {
                tablefill::add(N::Opened, 1);
            }
            let owing_words = built.word_len.div_ceil(64);
            if built.owing.len() != owing_words {
                built.owing.clear();
                built.owing.resize(owing_words, 0);
                built.owed = 0;
                built.owing_lo = usize::MAX;
                built.owing_hi = 0;
            } else if built.owed == 0 {
                built.owing_lo = usize::MAX;
                built.owing_hi = 0;
            }
            let mut lasts_mask = 0u8;
            let mut owed = 0u32;
            let mut lo = usize::MAX;
            let mut hi = 0usize;
            for e in &mut built.entries {
                let mut v = *e;
                if v & OWED == 0 {
                    match Lasts::of(v) {
                        Lasts::Counts if need_emptied => {
                            v |= OWED;
                            *e = v;
                        }
                        Lasts::Opening if need_opened => {
                            v |= OWED;
                            *e = v;
                        }
                        _ => {
                            lasts_mask |= Lasts::mask_bit_of(v);
                            continue;
                        }
                    }
                }
                let k = (v & tablefill::INDEX) as usize;
                let w = k / 64;
                built.owing[w] |= 1 << (k % 64);
                owed += 1;
                lo = lo.min(w);
                hi = hi.max(w + 1);
            }
            built.owed = owed;
            built.lasts_mask = lasts_mask;
            if owed == 0 {
                built.owing_lo = 0;
                built.owing_hi = 0;
            } else {
                built.owing_lo = lo;
                built.owing_hi = hi;
            }
        }
        built.counts = now;
    }

    /// Marks every entry in a cross-list reused persistent `Built` as `OWED` so
    /// the new `HostList` calls `read_entry -> readable()` (`hold_copy` / `shadow.refresh` /
    /// `list.uses`) on every entry its stages actually read while skipping `list_entry`
    /// and ReBAR upload completely (`V3-4.1`).
    #[cold]
    #[inline(never)]
    fn stand_reowe_all(built: &mut Built, now: Counts) {
        let owing_words = built.word_len.div_ceil(64);
        if built.owing.len() != owing_words {
            built.owing.clear();
            built.owing.resize(owing_words, 0);
        } else if built.owed > 0 {
            let hi = built.owing_hi.min(owing_words);
            let lo = built.owing_lo.min(hi);
            zero_u64_inline(&mut built.owing[lo..hi]);
        }
        let mut owed = 0u32;
        let mut lo = usize::MAX;
        let mut hi = 0usize;
        for e in &mut built.entries {
            *e |= OWED;
            let k = (*e & crate::tablefill::INDEX) as usize;
            let w = k / 64;
            built.owing[w] |= 1u64 << (k & 63);
            owed += 1;
            lo = lo.min(w);
            hi = hi.max(w + 1);
        }
        built.owed = owed;
        built.lasts_mask = 0;
        if owed == 0 {
            built.owing_lo = 0;
            built.owing_hi = 0;
        } else {
            built.owing_lo = lo;
            built.owing_hi = hi;
        }
        built.counts = now;
    }

    /// Makes `built` the list of the view table at `table`, descriptor
    /// `first` of `heap`, as `described` lays it out, for a bind by a stage
    /// that reads the entries `reads`, under the counts `now` ([`Built`]).
    /// Where the list does not stand it is built: every entry's slot taken,
    /// the memory of those the stage reads made readable, but for the
    /// entries carried from the list of the fill before ([`Built`]), whose
    /// owed work is then done as a standing list's (and theirs alone: the
    /// build did the work of the entries it found). Where it
    /// stands, a staged slot that may have moved has every entry taken
    /// again, and a count moved leaves owed the work of the entries whose
    /// work lasted until it ([`Lasts`]); then, if any entry is owed, the
    /// work owed by the entries the stage reads is done, and nothing else
    /// is read. None (and the list not made) if the description gives no
    /// layout, an entry needs a single slot and none is free, or there is no
    /// scratch memory.
    #[cfg(not(feature = "diagnostics"))]
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn stand_try_reuse_persistent(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        list_id: u64,
        writes: u64,
        now: Counts,
        pack_t252: bool,
        now_shift_epoch: u64,
        built: &mut Built,
    ) -> bool {
        use crate::tablefill::{self, N};
        if (built.stage_domains & crate::descriptor::stage::DOMAIN_SHARED_FRAMED) != 0
            || built.heap != heap_key
            || built.writes != writes
            || built.ring_quad_abs == 0
            || built.chunk == 0
            || built.chunk != crate::descriptor::indirection::slot_table_ring_chunk()
            || built.moved_stale(now.moved)
            || !sized_for(built.count, built.word_len, built.word_len)
            || built.word_len > built.words.len()
            || built.word_len > built.at.len()
        {
            return false;
        }
        let fed_ok = if !built.has_fed_heap_ref || self.fed_held_list == list_id {
            true
        } else if let Some((start, _)) = host.heap_view_range()
            && let Some(copy) = crate::heapfeed::copy_holding(start, 16)
        {
            hold_fed_list(list, &mut self.fed_held_list, copy, start, 16, Who::TableCbv);
            true
        } else {
            false
        };
        if !fed_ok {
            return false;
        }
        let shifts_changed = pack_t252
            && built.shift_epoch != now_shift_epoch
            && sync_built_packed_shifts(host, built, now_shift_epoch);
        let quad_ok = if !shifts_changed
            && crate::descriptor::indirection::slot_table_ring_touch_quad(built.ring_quad_abs - 1)
        {
            true
        } else if let Some(place) = self.put(list, heap_key, host, built.word_slice()) {
            (built.chunk, built.offset, built.ring_quad_abs) = place;
            true
        } else {
            false
        };
        if !quad_ok {
            return false;
        }
        built.slot_chunk = 0;
        built.slot_mask = 0;
        built.found.clear();
        Self::stand_reowe_all(built, now);
        (built.part, built.list, built.live) = (self.part, list_id, self.live.serial());
        tablefill::add(N::Found, 1);
        true
    }

    #[cold]
    #[inline(never)]
    fn stand_sync_shifts_cold(
        &mut self,
        list: &HostList,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        built: &mut Built,
        now_shift_epoch: u64,
    ) -> Option<()> {
        if sync_built_packed_shifts(host, built, now_shift_epoch) {
            let Some(place) = self.put(list, heap_key, host, built.word_slice()) else {
                built.made = false;
                return None;
            };
            (built.chunk, built.offset, built.ring_quad_abs) = place;
        }
        Some(())
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn stand_work_picks_cold(
        &mut self,
        ctx: &ListEntryCtx<'_>,
        shifts: &[std::sync::atomic::AtomicU8],
        table: u64,
        first: u32,
        in_heap: u32,
        now: Counts,
        pack_t252: bool,
        reads: Reads<'_>,
        has_found: bool,
        built: &mut Built,
        stage_ctx_cache: &mut Option<crate::descriptor::stage::StageLookupCtx>,
        worked: &mut u64,
        rebuilt: &mut bool,
        touched_counts: &mut bool,
    ) -> Option<()> {
        for &k in reads.picks {
            if !reads.names(k)
                && built.owes(k)
                && (!has_found || !built.found.get(k as usize / 64).is_some_and(|w| w & 1 << (k % 64) != 0))
            {
                let stage_ctx = stage_ctx_for(stage_ctx_cache, now.moved);
                let i = usize::from(built.at[k as usize]) - 1;
                let e = built.entries[i];
                let handle_k = table + u64::from(k) * 32;
                *worked += 1;
                let cached_raw = built.records.get(i);
                if (e & UNBUILT) != 0 {
                    let pre_parsed = cached_raw
                        .copied()
                        .filter(|&r| r != NO_RECORD)
                        .map(crate::descriptor::parse_raw_record);
                    let mut entry_touched = false;
                    let Some(entry) = self.list_entry(
                        ctx,
                        k < in_heap,
                        handle_k,
                        entry_kind(e),
                        true,
                        None,
                        pre_parsed,
                        &stage_ctx,
                        Some(&mut entry_touched),
                    ) else {
                        built.made = false;
                        return None;
                    };
                    *touched_counts |= entry_touched;
                    let packed = pack_table_word_from(shifts, entry.word, pack_t252);
                    let entry_packed_shift = pack_t252 && word_has_packed_shift(packed);
                    *rebuilt |= packed != built.words[k as usize];
                    built.words[k as usize] = packed;
                    built.has_packed_shift |= entry_packed_shift;
                    built.stage_domains |= entry.domain;
                    let next_e = walked(e, &entry, false, entry_packed_shift);
                    built.entries[i] = next_e;
                    if entry_is_list_owned(next_e) {
                        built.has_list_owned = true;
                    }
                    if (packed & larp_shader::emit::CONSTANTS_IN_HEAP) != 0 {
                        built.has_fed_heap_ref = true;
                    }
                    if (next_e & OWED) == 0 {
                        built.lasts_mask |= Lasts::mask_bit_of(next_e);
                        built.owed -= 1;
                        built.owing[k as usize / 64] &= !(1 << (k % 64));
                    }
                } else if let Some(lasts) = self.read_entry(
                    ctx.list,
                    (k < in_heap).then_some(first + k),
                    built.words[k as usize],
                    handle_k,
                    entry_kind(e),
                    ctx.stores,
                    cached_raw,
                    stage_ctx,
                ) {
                    built.entries[i] = e & !(OWED | 3 << LASTS_SHIFT) | (lasts as u32) << LASTS_SHIFT;
                    built.lasts_mask |= lasts.mask_bit();
                    built.owed -= 1;
                    built.owing[k as usize / 64] &= !(1 << (k % 64));
                }
            }
        }
        Some(())
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn stand(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap: &crate::descriptor::Heap,
        heap_key: usize,
        staged_here: bool,
        (table, first, described, writes): (u64, u32, Described, u64),
        now: Counts,
        (pack_t252, now_shift_epoch): (bool, u64),
        reads: Reads<'_>,
        stores: bool,
        built: &mut Built,
        stage_ctx_cache: &mut Option<crate::descriptor::stage::StageLookupCtx>,
    ) -> Option<bool> {
        use crate::tablefill::{self, N};
        let mut touched_counts = false;
        let list_id = list.id();
        // `now_shift_epoch` was captured (Acquire) by `stage_lists` BEFORE reading any
        // `shift_of` / `shift_slice` entry, so any concurrent `write_shift` either appears
        // now or leaves a newer epoch that forces `sync_built_packed_shifts` next (`#6436`).
        let shifts = if pack_t252 { host.shift_slice() } else { &[] };
        let ctx = ListEntryCtx { list, host, heap_key, staged_here, stores };
        let stands = built.made
            && built.part == self.part
            && built.list == list_id
            && built.live == self.live.serial()
            && built.heap == heap_key
            && built.writes == writes;
        // Sync `seen` against `list` once per `stand()` so per-entry `ready_fast` /
        // `made_ready_fast` avoid ~40k/f redundant `refresh_key` / `texture_writes` loads.
        self.seen.refreshes_now(list);
        self.seen.textures_now(list);
        // The entries with a record: those in the heap ([`entries_in`]).
        let is_transient = matches!(described, Described::Transient(_));
        let in_heap = entries_in(heap, table);
        let title = |k: u32| (k < in_heap).then_some(first + k);
        let handle = |k: u32| table + u64::from(k) * 32;
        if !stands {
            #[cfg(not(feature = "diagnostics"))]
            let reused_persistent = matches!(described, Described::Persistent(_))
                && built.made
                && !built.has_list_owned
                && self.stand_try_reuse_persistent(
                    list,
                    host,
                    heap_key,
                    list_id,
                    writes,
                    now,
                    pack_t252,
                    now_shift_epoch,
                    built,
                );
            #[cfg(feature = "diagnostics")]
            let reused_persistent = false;
            if !reused_persistent {
            // Built from the list of the fill before at this root slot
            // ([`Built`]), where that list would stand now but for the new
            // fill: it stood when this fill was bound, in the same part of
            // the title's list, host list, live serial and view heap, with
            // no staged slot moved since its words were taken, and the
            // layout is the same one and, read now, names the same entries.
            let layout = match described {
                Described::Transient(layout) => layout,
                _ => 0,
            };
            let prior_ok = std::mem::take(&mut built.prior)
                && layout != 0
                && built.layout == layout
                && built.part == self.part
                && built.list == list_id
                && built.live == self.live.serial()
                && built.heap == heap_key
                && !built.moved_stale(now.moved)
                && tablefill::matches_transient_fast(layout, built.layout_hdr, built.count, &built.entries);
            let shape_ok = built.records.len() == built.entries.len()
                && sized_for(built.count, built.word_len, built.word_len)
                && built.word_len <= built.words.len()
                && built.word_len <= built.at.len();
            if prior_ok && !shape_ok {
                once!(
                    built.count,
                    "descriptor tables: carried transient table shape mismatched its backing vectors; rebuilding"
                );
            }
            let from_before = prior_ok && shape_ok;
            built.made = false;
            built.found.clear();
            if from_before {
                let count = built.count;
                // What lasted until a count that moved is owed again by a
                // carried entry, as by a standing list's below.
                let emptied = (built.counts.buffers, built.counts.textures) != (now.buffers, now.textures);
                let opened = built.counts.objects != now.objects;
                let all_in_heap = count <= in_heap;
                let counts_clean = !emptied && !opened;
                let shifts_clean = !pack_t252 || built.shift_epoch == now_shift_epoch;
                let owing_words = built.word_len.div_ceil(64);
                if built.owing.len() != owing_words {
                    built.owing.clear();
                    built.owing.resize(owing_words, 0);
                } else if built.owed > 0 {
                    zero_u64_inline(&mut built.owing[built.owing_lo..built.owing_hi]);
                }
                built.owed = 0;
                let n_entries = built.entries.len().min(built.records.len());
                debug_assert_eq!(built.records.len(), built.entries.len());
                let hv_range = host.heap_view_range();
                let unbuilt = unbuilt_on();
                let fast_carry_ok =
                    all_in_heap && counts_clean && shifts_clean && !cfg!(feature = "diagnostics");
                let mut carry = CarryLoopState {
                    built,
                    shifts,
                    stage_ctx_cache,
                    stage_ctx_local: None,
                    table,
                    first,
                    in_heap,
                    list_id,
                    now,
                    reads,
                    hv_range,
                    owing_words,
                    owing_lo: usize::MAX,
                    owing_hi: 0,
                    carried_slow: 0,
                    lasts_mask: 0,
                    all_in_heap,
                    counts_clean,
                    shifts_clean,
                    emptied,
                    opened,
                    pack_t252,
                    unbuilt,
                    has_packed_shift: false,
                    changed: false,
                    bytes_dirty: false,
                    touched_counts: false,
                };
                let carried = if fast_carry_ok {
                    // Tight Zen 4 Op-Cache fast carry loop: read each 32-byte record and
                    // compare against `built.records[i]` once, defer changed unread entries
                    // inline without re-loading or calling `parse_raw_record`, and pass the
                    // pre-loaded `(old, raw, same_record)` directly to `stand_carry_entry_miss`.
                    let mut fast_lasts_mask = 0u8;
                    let mut carried_or = 0u32;
                    let mut non_fast = 0u64;
                    for i in 0..n_entries {
                        #[cfg(target_arch = "x86_64")]
                        if i + 2 < n_entries {
                            // SAFETY: `i + 2 < n_entries <= entries.len()`.
                            unsafe {
                                let next_k = (*carry.built.entries.get_unchecked(i + 2)) & tablefill::INDEX;
                                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                                    (table + u64::from(next_k) * 32) as *const i8,
                                );
                            }
                        }
                        // SAFETY: `i < n_entries <= entries.len() == records.len()`.
                        let old = unsafe { *carry.built.entries.get_unchecked(i) };
                        let k = old & tablefill::INDEX;
                        // SAFETY: `all_in_heap` holds; entry `k` of the transient table is 32 bytes.
                        let raw = unsafe { ((table + u64::from(k) * 32) as *const [u64; 4]).read_unaligned() };
                        // SAFETY: `i < n_entries <= records.len()`.
                        let same_record = unsafe { record_eq_32(carry.built.records.get_unchecked(i), &raw) };
                        let carriable = (old & ENTRY_CARRIABLE) != 0;
                        let fast_unbuilt = !carriable && (old & UNBUILT) != 0 && !carry.reads.has(k);
                        if same_record && (carriable || fast_unbuilt) {
                            if carriable {
                                carried_or |= old;
                                if (old & OWED) == 0 {
                                    fast_lasts_mask |= Lasts::mask_bit_of(old);
                                    continue;
                                }
                            }
                            let w = (k as usize) >> 6;
                            carry.built.owing[w] |= 1u64 << (k & 63);
                            carry.built.owed += 1;
                            carry.owing_lo = carry.owing_lo.min(w);
                            carry.owing_hi = carry.owing_hi.max(w + 1);
                            continue;
                        }
                        non_fast += 1;
                        if !same_record
                            && unbuilt
                            && !crate::descriptor::stage::is_carried_bytes_raw(raw)
                            && !carry.reads.has(k)
                        {
                            carry.bytes_dirty |= (old & ENTRY_BYTES) != 0;
                            let w = (k as usize) >> 6;
                            carry.built.owing[w] |= 1u64 << (k & 63);
                            carry.built.owed += 1;
                            carry.owing_lo = carry.owing_lo.min(w);
                            carry.owing_hi = carry.owing_hi.max(w + 1);
                            // SAFETY: `i < n_entries <= records.len() == entries.len()`.
                            unsafe {
                                *carry.built.records.get_unchecked_mut(i) = raw;
                                *carry.built.entries.get_unchecked_mut(i) = mark_unbuilt(old);
                            }
                            continue;
                        }
                        self.stand_carry_entry_miss(&ctx, &mut carry, i, old, true, raw, same_record)?;
                    }
                    carry.lasts_mask |= fast_lasts_mask;
                    if pack_t252 && (carried_or & ENTRY_PACKED_SHIFT) != 0 {
                        carry.has_packed_shift = true;
                    }
                    (n_entries as u64 - non_fast) + carry.carried_slow
                } else {
                    for i in 0..n_entries {
                        self.stand_carry_entry_unclean(&ctx, &mut carry, i)?;
                    }
                    carry.carried_slow
                };
                touched_counts |= carry.touched_counts;
                let changed = carry.changed;
                let bytes_dirty = carry.bytes_dirty;
                let has_packed_shift = carry.has_packed_shift;
                let lasts_mask = carry.lasts_mask;
                let owing_lo = carry.owing_lo;
                let owing_hi = carry.owing_hi;
                drop(carry);
                built.has_packed_shift = has_packed_shift;
                if bytes_dirty {
                    built.clear_bytes();
                    for idx in 0..built.entries.len() {
                        let e = built.entries[idx];
                        if (e & ENTRY_BYTES) != 0 {
                            built.push_byte_slot((e & tablefill::INDEX) as TableSlot);
                        }
                    }
                }
                built.lasts_mask = lasts_mask;
                if built.owed == 0 {
                    built.owing_lo = 0;
                    built.owing_hi = 0;
                } else {
                    built.owing_lo = owing_lo;
                    built.owing_hi = owing_hi;
                }
                if !shifts_clean {
                    built.slot_chunk = 0;
                    built.slot_mask = 0;
                }
                built.shift_epoch = now_shift_epoch;
                if changed {
                    built.slot_chunk = 0;
                    built.slot_mask = 0;
                    built.has_list_owned = built.entries.iter().any(|&e| entry_is_list_owned(e));
                    built.has_fed_heap_ref = !built.bytes.is_empty()
                        || built.word_slice().iter().any(|&w| (w & larp_shader::emit::CONSTANTS_IN_HEAP) != 0);
                    (built.chunk, built.offset, built.ring_quad_abs) =
                        self.put(list, heap_key, host, built.word_slice())?;
                }
                (built.part, built.list, built.live, built.heap, built.writes) =
                    (self.part, list_id, self.live.serial(), heap_key, writes);
                // `from_before` already verified `built.layout_hdr` matched `layout`.
                (built.counts, built.count, built.layout, built.made) = (now, count, layout, true);
                tablefill::add(N::BuiltTransient, 1);
                tablefill::add(N::Entries, built.entries.len() as u64);
                tablefill::add(N::Bytes, built.bytes.len() as u64);
                tablefill::add(N::Carries, 1);
                tablefill::add(N::Carried, carried);
                tablefill::add(N::CarriesInPlace, u64::from(!changed));
                // (The work owed by the carried entries this stage reads: below,
                // as a standing list's; not that of the entries found anew,
                // whose work this build did.)
            } else {
                let mut req = StandBuildReq {
                    shifts,
                    stage_ctx_cache,
                    table,
                    first,
                    in_heap,
                    described,
                    writes,
                    layout,
                    list_id,
                    now,
                    now_shift_epoch,
                    reads,
                    is_transient,
                    pack_t252,
                };
                return self.stand_build_fresh(&ctx, &mut req, built);
            }
            }
        }
        if built.moved_stale(now.moved) {
            let mut req = StandRetakeReq {
                shifts,
                stage_ctx_cache,
                table,
                first,
                in_heap,
                now,
                now_shift_epoch,
                reads,
                pack_t252,
            };
            return self.stand_retake_moved(&ctx, &mut req, built);
        }
        if pack_t252 && built.shift_epoch != now_shift_epoch {
            self.stand_sync_shifts_cold(list, heap_key, host, built, now_shift_epoch)?;
        }
        if built.counts != now {
            Self::stand_reowe_counts(built, now);
        }
        // Nothing owed by any entry: nothing to read.
        if built.owed == 0 {
            built.found.clear();
            if stands {
                tablefill::add(N::Found, 1);
                tablefill::add(N::Skipped, 1);
            }
            return Some(touched_counts);
        }
        // The work owed by the entries this stage reads: those it names,
        // then those the bind selects beside them.
        let mut worked = 0u64;
        let mut rebuilt = false;
        let hi = built.owing_hi.min(reads.bits.len());
        let has_found = !built.found.is_empty();
        for at in built.owing_lo..hi {
            let mask = if has_found {
                built.owing[at] & reads.bits[at] & !built.found.get(at).copied().unwrap_or(0)
            } else {
                built.owing[at] & reads.bits[at]
            };
            let mut both = mask;
            if both == 0 {
                continue;
            }
            let stage_ctx = stage_ctx_for(stage_ctx_cache, now.moved);
            let base = at as u32 * 64;
            let mut cleared = 0u64;
            while both != 0 {
                let bit = both.trailing_zeros();
                both &= both - 1;
                let k = base + bit;
                let i = usize::from(built.at[k as usize]) - 1;
                let e = built.entries[i];
                worked += 1;
                let cached_raw = built.records.get(i);
                if (e & UNBUILT) != 0 {
                    let pre_parsed = cached_raw
                        .copied()
                        .filter(|&r| r != NO_RECORD)
                        .map(crate::descriptor::parse_raw_record);
                    let mut entry_touched = false;
                    let Some(entry) = self.list_entry(
                        &ctx,
                        k < in_heap,
                        handle(k),
                        entry_kind(e),
                        true,
                        None,
                        pre_parsed,
                        &stage_ctx,
                        Some(&mut entry_touched),
                    ) else {
                        built.made = false;
                        return None;
                    };
                    touched_counts |= entry_touched;
                    let packed = pack_table_word_from(shifts, entry.word, pack_t252);
                    let entry_packed_shift = pack_t252 && word_has_packed_shift(packed);
                    rebuilt |= packed != built.words[k as usize];
                    built.words[k as usize] = packed;
                    built.has_packed_shift |= entry_packed_shift;
                    built.stage_domains |= entry.domain;
                    let next_e = walked(e, &entry, false, entry_packed_shift);
                    built.entries[i] = next_e;
                    if entry_is_list_owned(next_e) {
                        built.has_list_owned = true;
                    }
                    if (packed & larp_shader::emit::CONSTANTS_IN_HEAP) != 0 {
                        built.has_fed_heap_ref = true;
                    }
                    if (next_e & OWED) == 0 {
                        built.lasts_mask |= Lasts::mask_bit_of(next_e);
                        built.owed -= 1;
                        cleared |= 1u64 << bit;
                    }
                } else if let Some(lasts) = self.read_entry(list, title(k), built.words[k as usize], handle(k), entry_kind(e), stores, cached_raw, stage_ctx) {
                    built.entries[i] = e & !(OWED | 3 << LASTS_SHIFT) | (lasts as u32) << LASTS_SHIFT;
                    built.lasts_mask |= lasts.mask_bit();
                    built.owed -= 1;
                    cleared |= 1u64 << bit;
                }
            }
            if cleared != 0 {
                built.owing[at] &= !cleared;
            }
        }
        if !reads.picks.is_empty() && built.owed > 0 {
            self.stand_work_picks_cold(
                &ctx,
                shifts,
                table,
                first,
                in_heap,
                now,
                pack_t252,
                reads,
                has_found,
                built,
                stage_ctx_cache,
                &mut worked,
                &mut rebuilt,
                &mut touched_counts,
            )?;
        }
        if rebuilt {
            built.slot_chunk = 0;
            built.slot_mask = 0;
            let Some(place) = self.put(list, heap_key, host, built.word_slice()) else {
                built.made = false;
                return None;
            };
            (built.chunk, built.offset, built.ring_quad_abs) = place;
        }
        if has_found {
            built.found.clear();
        }
        if built.owed == 0 {
            built.owing_lo = 0;
            built.owing_hi = 0;
        }
        if !stands {
            // (A list just built: not a bind of an untouched standing list.)
        } else if worked == 0 {
            tablefill::add(N::Found, 1);
        } else {
            tablefill::add(N::Worked, 1);
            tablefill::add(N::WorkedEntries, worked);
        }
        Some(touched_counts || worked > 0)
    }

    /// Diagnostics builds: the word a build finds
    /// for the record at `handle`, against `word`, which the list carries
    /// for it from the list before as entry `old`. Found as a build finds it
    /// for a stage that does not read the entry (a view not staged yet is
    /// made, nothing is made readable). The first differences are said.
    #[cfg(feature = "diagnostics")]
    #[allow(clippy::too_many_arguments)]
    fn carry_checked(
        &mut self,
        list: &HostList,
        title: Option<u32>,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        staged_here: bool,
        handle: u64,
        old: u32,
        word: u32,
        was_bytes: bool,
    ) {
        use crate::tablefill::{self, N};
        let found = if was_bytes {
            bytes_word(list, host, handle, entry_kind(old))
        } else {
            let stage_ctx = crate::descriptor::stage::StageLookupCtx::capture(crate::descriptor::stage::moved_domains());
            let ctx = ListEntryCtx { list, host, heap_key, staged_here, stores: true };
            self.list_entry(&ctx, title.is_some(), handle, entry_kind(old), false, None, None, &stage_ctx, None)
                .filter(|e| e.own == Own::of(old))
                .map(|e| pack_table_word(host, e.word, packed_t252_fast()))
        };
        tablefill::add(N::CarryCompared, 1);
        if found == Some(word) {
            return;
        }
        // A slot of a set of views of per-frame memory that ended (a new
        // frame began, or the set was full): a build makes the view again
        // in the thread's new set, and the list's word shows the same view
        // until the list ends (`stage::moved`), as a standing list's does.
        let record = crate::descriptor::staged_record(handle);
        if !was_bytes && Own::of(old) == Own::None && crate::descriptor::stage::of_ended_set(word) {
            tablefill::add(N::CarrySetEnded, 1);
            return;
        }
        tablefill::add(N::CarryDifferent, 1);
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(
                handle = format_args!("{handle:#x}"),
                word = format_args!("{word:#x}"),
                found = ?found.map(|w| format!("{w:#x}")),
                was_bytes,
                own = Own::of(old) as u32,
                record = ?record.map(|r| format!("i {:#x} generation {:#x} carried {:x?}", r.i, r.generation, r.carried)),
                quick = ?record.as_ref().and_then(crate::descriptor::stage::quick).map(|q| format!("{:#x} carried {}", q.index, q.carried)),
                "table lists: a list carries for a record another word than a build finds (the first 8 are said)"
            );
        }
    }

    /// The memory of a list's entry made readable for a stage that reads
    /// it, at a bind after the one that took its slot: `word` is the list's
    /// word for the record at `handle`, an entry its layout names as `kind`,
    /// and stands ([`Built`]). Whether nothing is owed at its next read, and
    /// for how long: the list's bits say its staged slot is ready
    /// ([`Seen`]), or `readable` gave a steady answer. The view is the one
    /// the record names, found with nothing taken or made: a staged view at
    /// the slot the record gives with one load (`stage::quick`), else the
    /// record's own view. `title`: as for [`State::list_entry`].
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn read_entry(
        &mut self,
        list: &HostList,
        title: Option<u32>,
        word: u32,
        handle: u64,
        kind: ResourceType,
        stores: bool,
        cached_raw: Option<&[u64; 4]>,
        stage_ctx: crate::descriptor::stage::StageLookupCtx,
    ) -> Option<Lasts> {
        use crate::descriptor::{ParsedRecord, stage};
        if title.is_none() {
            return Some(Lasts::List);
        }
        // Standing list (`built.live == self.live.serial()`, `built.counts.moved == now.moved`,
        // `built.writes == writes`): a staging slot already named by this live list shows the exact
        // same view (and `is_texture`) until `self.live.end()`, so a ready hit in `self.seen`
        // skips record decoding and `TABLE`/`PLACED_TABLE` lookup completely.
        let word = unpack_table_slot(word);
        let numbered = stage_ctx.numbered(word);
        #[cfg(not(feature = "diagnostics"))]
        let mut pre_named = false;
        #[cfg(not(feature = "diagnostics"))]
        if let Some(n) = numbered {
            let (named, ready) = self.seen.named_and_ready(n, kind);
            pre_named = named;
            if let Some(lasts) = ready {
                return Some(lasts);
            }
        }
        let parsed = match cached_raw {
            Some(&raw) if raw != NO_RECORD => crate::descriptor::parse_raw_record(raw),
            _ => crate::descriptor::read_parsed_record(handle).1,
        };
        match parsed {
            ParsedRecord::Staged(r) => {
                if let Some(n) = numbered {
                    #[cfg(feature = "diagnostics")]
                    let named = self.seen.is_named(n);
                    #[cfg(not(feature = "diagnostics"))]
                    let named = pre_named;
                    match stage::read_staged_ctx(&r, word, &self.live, stage_ctx, |_texture| {
                        #[cfg(feature = "diagnostics")]
                        {
                            named.then(|| self.seen.ready_fast(n, kind, _texture)).flatten()
                        }
                        #[cfg(not(feature = "diagnostics"))]
                        {
                            // Already checked `self.seen.named_and_ready` on the fast path above.
                            None
                        }
                    }) {
                        stage::ReadStaged::Ready(lasts, _texture) => {
                            #[cfg(feature = "diagnostics")]
                            self.repeat_checked(list, &r, !_texture);
                            count_view(Sight::Repeat);
                            return Some(lasts);
                        }
                        stage::ReadStaged::Found(taken) => {
                            let res = readable(
                                list,
                                kind,
                                taken.view(),
                                Some(&taken),
                                stores,
                                &mut self.cast_use_dirty,
                                &mut self.cast_use,
                                &mut self.fed_held_list,
                            );
                            if kind == ResourceType::Uav && taken.has_texture() {
                                self.seen.textures_now(list);
                            }
                            return match res {
                                Some(steady) if named => {
                                    self.seen.made_ready_fast(n, steady);
                                    Some(steady.lasts())
                                }
                                _ => None,
                            };
                        }
                        stage::ReadStaged::Miss => {}
                    }
                }
                self.read_entry_miss(list, &r, kind, stores)
            }
            ParsedRecord::Constant(..) | ParsedRecord::Empty => Some(Lasts::List),
        }
    }

    #[cold]
    #[inline(never)]
    fn read_entry_miss(
        &mut self,
        list: &HostList,
        r: &crate::descriptor::Record,
        kind: ResourceType,
        stores: bool,
    ) -> Option<Lasts> {
        match crate::descriptor::view_from_record(r) {
            Some(View::Constant(..)) | None => Some(Lasts::List),
            Some(view) => {
                let res = readable(list, kind, &view, None, stores, &mut self.cast_use_dirty, &mut self.cast_use, &mut self.fed_held_list).map(Steady::lasts);
                if kind == ResourceType::Uav {
                    self.seen.textures_now(list);
                }
                res
            }
        }
    }

    /// The list at `at` (a root slot's of graphics or of compute, or a
    /// persistent table's), made empty where there is none yet.
    fn built_mut(&mut self, compute: bool, at: At) -> &mut Box<Built> {
        match at {
            At::Slot(slot) => {
                let c = usize::from(compute);
                let idx = usize::from(slot);
                if idx < 64 {
                    self.table_slots_dirty[c] |= 1u64 << idx;
                } else {
                    self.table_slots_dirty_hi = true;
                }
                let s = &mut self.table_slots[c][idx];
                s.sync_gen(self.slot_table_gen);
                s.dirty = true;
                s.cached_bytes = usize::MAX;
                &mut s.built
            }
            At::Persistent(i) => self.persistent.get_or_insert(i, &mut self.built_pool, &mut self.built_pool_bytes),
        }
    }

    /// The list at `at`, which [`State::built_mut`] has already created (avoids
    /// re-entering `get_or_insert` / duplicate `touched` pushes on swap-back).
    #[inline]
    fn built_existing_mut(&mut self, compute: bool, at: At) -> &mut Box<Built> {
        match at {
            At::Slot(slot) => &mut self.table_slots[usize::from(compute)][usize::from(slot)].built,
            At::Persistent(i) => self.persistent.slots[i as usize].as_mut().unwrap(),
        }
    }

    /// The list at `at`, which [`State::built_mut`] has made.
    fn built_ref(&self, compute: bool, at: At) -> &Built {
        match at {
            At::Slot(slot) => &self.table_slots[usize::from(compute)][usize::from(slot)].built,
            At::Persistent(i) => self.persistent.get_ref(i),
        }
    }

    /// Room for `n` words of lists in `list`'s scratch memory: the chunk
    /// they lie in (its buffer, as a number), their byte offset there and
    /// their CPU address. The chunk's raw view, what a stage reads its
    /// lists through (`t<SLOT_TABLES>`), is made at a single slot of the
    /// list's own when a list first lies in the chunk. None without scratch
    /// memory or a free slot.
    #[inline(always)]
    fn place(
        &mut self,
        list: &HostList,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        n: usize,
    ) -> Option<(usize, u64, *mut u32, u64)> {
        let bytes = ((n as u64 * 4).max(1) + 15) & !15;
        let list_id = list.id();
        // Fast path: bump-allocate out of this `State`'s 64 KiB lock-free `TableSlab`.
        // When backed by the unified 32 MiB ReBAR `SlotTableRing`, slabs stay valid
        // within the same active quadrant even across `HostList` resets (`ring_quad_abs != 0`).
        let slab_valid = if self.table_slab.ring_quad_abs != 0 {
            self.table_slab.heap_key == heap_key
                && self.table_slab.chunk != 0
                && self.table_slab.used.saturating_add(bytes) <= self.table_slab.cap
                && crate::descriptor::indirection::slot_table_ring_current_quad()
                    == self.table_slab.ring_quad_abs - 1
        } else {
            self.table_slab.list_id == list_id
                && self.table_slab.heap_key == heap_key
                && self.table_slab.chunk != 0
                && self.table_slab.used.saturating_add(bytes) <= self.table_slab.cap
        };
        if slab_valid {
            let at = self.table_slab.used;
            self.table_slab.used = at + bytes;
            let chunk = self.table_slab.chunk;
            let offset = self.table_slab.base_offset + at;
            let ring_quad = self.table_slab.ring_quad_abs;
            // SAFETY: `at < cap` inside a live ring/scratch slab.
            let to = unsafe { self.table_slab.data.add(at as usize) };
            return Some((chunk, offset, to.cast(), ring_quad));
        }
        self.place_slow(list, list_id, heap_key, host, bytes)
    }

    #[cold]
    #[inline(never)]
    fn place_slow(
        &mut self,
        list: &HostList,
        list_id: u64,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        bytes: u64,
    ) -> Option<(usize, u64, *mut u32, u64)> {
        let ask = bytes.max(TABLE_SLAB_BYTES);
        // `V3-4.1` / `V3-4.2(d)`: primary path — carve a 64 KiB slab from the unified
        // persistent 32 MiB ReBAR `SlotTableRing` (ONE permanent raw SRV slot on `HostHeap`,
        // keeping `all_same_chunk = true` & eliminating `FALLBACK_TABLE` breaks in MDEI!).
        if let Some((_, slot, base, width)) = host.slot_table_ring_view()
            && let Some((chunk, offset, to, quad_abs)) =
                crate::descriptor::indirection::slot_table_ring_alloc(ask, 16)
        {
            let view = ListView { slot, base, width };
            self.last_list_view = (heap_key, chunk, view);
            let ring_quad = quad_abs + 1;
            self.table_slab = TableSlab {
                list_id,
                heap_key,
                chunk,
                base_offset: offset,
                used: bytes,
                cap: ask,
                data: to,
                ring_quad_abs: ring_quad,
            };
            return Some((chunk, offset, to.cast(), ring_quad));
        }
        // Fallback: lease a 64 KiB slab (or exact `bytes`) from per-list `Scratch`.
        let Some((buffer, offset, gpu, to)) = list.scratch_view_aligned(ask, 16) else {
            let Some((buffer, offset, gpu, to)) = list.scratch_view_aligned(bytes, 16) else {
                once!("draw: dropped, no scratch memory for a stage's table lists");
                return None;
            };
            let chunk = buffer.as_raw() as usize;
            if self.last_list_view.0 != heap_key || self.last_list_view.1 != chunk {
                if let Some(&(_, _, view)) = self.list_views.iter().find(|&&(h, c, _)| h == heap_key && c == chunk) {
                    self.last_list_view = (heap_key, chunk, view);
                } else {
                    let slot = self.single(heap_key, host)?;
                    // SAFETY: a live buffer.
                    let width = unsafe { buffer.GetDesc() }.Width;
                    if host.raw_at_held(slot, &buffer, 0, width).is_none() {
                        self.singles.1.push(slot);
                        return None;
                    }
                    let view = ListView { slot, base: gpu.checked_sub(offset).unwrap_or(0), width };
                    self.list_views.push((heap_key, chunk, view));
                    self.last_list_view = (heap_key, chunk, view);
                }
            }
            return Some((chunk, offset, to.cast(), 0));
        };
        let chunk = buffer.as_raw() as usize;
        if self.last_list_view.0 != heap_key || self.last_list_view.1 != chunk {
            if let Some(&(_, _, view)) = self.list_views.iter().find(|&&(h, c, _)| h == heap_key && c == chunk) {
                self.last_list_view = (heap_key, chunk, view);
            } else {
                let slot = self.single(heap_key, host)?;
                // SAFETY: a live buffer.
                let width = unsafe { buffer.GetDesc() }.Width;
                if host.raw_at_held(slot, &buffer, 0, width).is_none() {
                    self.singles.1.push(slot);
                    return None;
                }
                let view = ListView { slot, base: gpu.checked_sub(offset).unwrap_or(0), width };
                self.list_views.push((heap_key, chunk, view));
                self.last_list_view = (heap_key, chunk, view);
            }
        }
        self.table_slab = TableSlab {
            list_id,
            heap_key,
            chunk,
            base_offset: offset,
            used: bytes,
            cap: ask,
            data: to,
            ring_quad_abs: 0,
        };
        Some((chunk, offset, to.cast(), 0))
    }

    /// `words` written into the unified ReBAR ring or `list`'s scratch memory ([`State::place`]):
    /// their chunk, byte offset, and `ring_quad_abs` tag.
    #[inline(never)]
    fn put(
        &mut self,
        list: &HostList,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        words: &[u32],
    ) -> Option<(usize, u64, u64)> {
        let (chunk, offset, to, ring_quad) = self.place(list, heap_key, host, words.len())?;
        // SAFETY: room for these words of the ring/scratch memory, which
        // nothing else writes; strictly ascending stores keep WC combining intact.
        unsafe { copy_u32_seq_inline(words.as_ptr(), to, words.len()) };
        Some((chunk, offset, ring_quad))
    }

    /// The word a table's list holds for the record at `handle`, an entry
    /// its layout names as `kind`: the host view slot of its staged view; a
    /// single slot of the list's own for a view not staged here; the null
    /// slot for no view. For a constant view, where its constants lie: their
    /// offset in the heap view, or a single slot of the list's own made a
    /// raw view of them ([`table_constants`]). `read`: the binding stage
    /// reads the entry, and the view's memory is made readable for `kind`.
    /// The entry says whether that work is owed at its next read by a
    /// stage: unless the list's bits say its staged slot is ready
    /// ([`Seen`]), or `readable` gave a steady answer for a view at a slot
    /// of the list's own; and how long the work done stands ([`Lasts`]). A
    /// constant view's place owes nothing while the list stands: its bytes
    /// were asked for when it was made. None if a single slot is needed and
    /// none is free. `title`: the index of the record's descriptor in its
    /// heap, none past the heap's end (the caller's [`entries_in`]).
    ///
    /// `kept`: at a walk again of a list, the entry's word as built when it
    /// is the list's own ([`Own`]): taken again where the record still asks
    /// for that kind of word, with its view's memory made readable again and
    /// nothing made.
    ///
    /// A staged slot the list named already whose view the list made
    /// readable with nothing left to do ([`Seen`]) is named with no more
    /// work: its record's slot is found with one load
    /// (`crate::descriptor::stage::quick`). Otherwise the view is taken
    /// (found, or made now; nothing is held for it, [`State::live`]) and
    /// made readable.
    #[cold]
    #[inline(never)]
    fn list_entry_cold(
        &mut self,
        ctx: &ListEntryCtx<'_>,
        cold: &mut ListEntryCold<'_>,
        kind_view: ColdEntryView,
    ) -> Option<Entry> {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        let &ListEntryCtx { list, host, heap_key, stores, .. } = ctx;
        let kind = cold.kind;
        let read = cold.read;
        let kept = cold.kept;
        let count = |_what: usize| {
            #[cfg(feature = "diagnostics")]
            drawstat::add(_what, 1);
        };
        #[cfg(feature = "diagnostics")]
        let (constant_kind, single_kind, null_kind) =
            (drawstat::LIST_CONSTANT, drawstat::LIST_SINGLE, drawstat::LIST_NULL);
        #[cfg(not(feature = "diagnostics"))]
        let (constant_kind, single_kind, null_kind) = (0, 0, 0);
        let kept_as = |own: Own| kept.and_then(|(was, word)| (was == own).then_some(word));
        let as_constants = || {
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::CONSTANTS_OTHER_RECORD, u64::from(kind == ResourceType::Cbv));
        };
        let null_read = |_view: &View| {
            #[cfg(feature = "diagnostics")]
            if read {
                crate::nullviews::note(crate::nullviews::buffer_why(crate::nullviews::last()), 0, 0, _view);
            }
        };
        let view = match kind_view {
            ColdEntryView::Refused(view) => {
                if let Some(t) = cold.touched_counts.as_deref_mut() {
                    *t = true;
                }
                null_read(&view);
                let index = match kept_as(Own::Refused) {
                    Some(index) => index,
                    None => {
                        let index = self.single(heap_key, host)?;
                        host.make_null_for(index, &view);
                        index
                    }
                };
                let steady = if read {
                    readable(
                        list,
                        kind,
                        &view,
                        None,
                        stores,
                        &mut self.cast_use_dirty,
                        &mut self.cast_use,
                        &mut self.fed_held_list,
                    )
                } else {
                    None
                };
                count(single_kind);
                as_constants();
                return Some(Entry {
                    word: index,
                    owed: steady.is_none(),
                    lasts: lasts_of(steady),
                    own: Own::Refused,
                    domain: 0,
                    list_dynamic: false,
                });
            }
            ColdEntryView::View(view) => view,
        };
        let constants = |word: u32| {
            Some(Entry {
                word,
                owed: false,
                lasts: Lasts::List,
                own: Own::Place,
                domain: 0,
                list_dynamic: false,
            })
        };
        // A constant view's place, kept: its bytes were asked for when it was
        // made.
        if matches!(view, Some(View::Constant(..)))
            && let Some(word) = kept_as(Own::Place)
        {
            count(constant_kind);
            return constants(word);
        }
        match view {
            // The null constant view (no address, or no bytes): the
            // console's view of no bytes reads zeros, so does the raw view
            // the shader reads it through. (A raw view of its scratch would
            // hold no fewer than four bytes, which no fill writes.)
            Some(View::Constant(address, size)) if address == 0 || size == 0 => {
                let index = self.null_constants(heap_key, host)?;
                count(constant_kind);
                // The null constant slot is list-immutable: mark `Own::None` so `from_before`
                // carries identical null constant records without rebuilding, while
                // `list_dynamic: true` keeps `has_list_owned = true` across `HostList` resets.
                Some(Entry {
                    word: index,
                    owed: false,
                    lasts: Lasts::List,
                    own: Own::None,
                    domain: 0,
                    list_dynamic: true,
                })
            }
            // A constant view: where its constants lie, for the shader's
            // raw loads (`larp_shader::emit::SLOT_TABLES`).
            Some(View::Constant(address, size)) => match table_constants(list, host, &mut self.memo, &mut self.fed_held_list, address, size) {
                Some(Constants::InHeap(units)) => {
                    count(constant_kind);
                    #[cfg(feature = "diagnostics")]
                    {
                        list.heap_constants(address, size, self.pipeline);
                        drawstat::add(drawstat::CONSTANTS_OTHER_KIND, u64::from(kind != ResourceType::Cbv));
                    }
                    constants(larp_shader::emit::CONSTANTS_IN_HEAP | units)
                }
                Some(Constants::Card(raw, offset, _, _)) => {
                    if let Some(t) = cold.touched_counts.as_deref_mut() {
                        *t = true;
                    }
                    let aligned = u64::from(size).next_multiple_of(256);
                    let key = (heap_key, raw as usize, offset, aligned);
                    let index = if let Some(&cached) = self.const_views.get(&key) {
                        cached
                    } else {
                        // SAFETY: `raw` is a `Shadow::buffer` held alive by `list` for the submission.
                        let Some(buffer) = (unsafe { ID3D12Resource::from_raw_borrowed(&raw) }) else {
                            return None;
                        };
                        let (index, live) = self.constant_slot_held(heap_key, host, buffer, offset, aligned)?;
                        if live {
                            self.const_views.insert(key, index);
                        }
                        index
                    };
                    count(constant_kind);
                    constants(index)
                }
                Some(Constants::Scratch(raw, offset, _, _)) => {
                    if let Some(t) = cold.touched_counts.as_deref_mut() {
                        *t = true;
                    }
                    // SAFETY: `raw` is a scratch upload buffer held alive by `list` for the submission.
                    let Some(buffer) = (unsafe { ID3D12Resource::from_raw_borrowed(&raw) }) else {
                        return None;
                    };
                    let (index, _) = self.constant_slot_held(
                        heap_key,
                        host,
                        buffer,
                        offset,
                        u64::from(size).next_multiple_of(256),
                    )?;
                    count(constant_kind);
                    constants(index)
                }
                Some(Constants::Owned(buffer, offset, _, _)) => {
                    if let Some(t) = cold.touched_counts.as_deref_mut() {
                        *t = true;
                    }
                    // (With the room a constant buffer view of them had:
                    // each source holds them on 256 bytes.)
                    let (index, _) = self.constant_slot_held(
                        heap_key,
                        host,
                        &buffer,
                        offset,
                        u64::from(size).next_multiple_of(256),
                    )?;
                    count(constant_kind);
                    constants(index)
                }
                None => {
                    count(null_kind);
                    Some(Entry {
                        word: host.title_null(),
                        owed: false,
                        lasts: Lasts::List,
                        own: Own::None,
                        domain: 0,
                        list_dynamic: false,
                    })
                }
            },
            Some(view) => {
                if let Some(t) = cold.touched_counts.as_deref_mut() {
                    *t = true;
                }
                let index = match kept_as(Own::View) {
                    Some(index) => index,
                    None => {
                        let index = self.single(heap_key, host)?;
                        if let Some(resource) = host.make_held(index, &view) {
                            self.held.push(HeldResource(resource));
                        }
                        index
                    }
                };
                null_read(&view);
                let steady = if read {
                    readable(
                        list,
                        kind,
                        &view,
                        None,
                        stores,
                        &mut self.cast_use_dirty,
                        &mut self.cast_use,
                        &mut self.fed_held_list,
                    )
                } else {
                    None
                };
                count(single_kind);
                as_constants();
                Some(Entry {
                    word: index,
                    owed: steady.is_none(),
                    lasts: lasts_of(steady),
                    own: Own::View,
                    domain: 0,
                    list_dynamic: false,
                })
            }
            None => {
                once!("table entry: one its layout names holds no view, it is given the null slot");
                count(null_kind);
                Some(Entry {
                    word: host.title_null(),
                    owed: false,
                    lasts: Lasts::List,
                    own: Own::None,
                    domain: 0,
                    list_dynamic: false,
                })
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn list_entry(
        &mut self,
        ctx: &ListEntryCtx<'_>,
        in_range: bool,
        handle: u64,
        kind: ResourceType,
        read: bool,
        kept: Option<(Own, u32)>,
        pre_parsed: Option<crate::descriptor::ParsedRecord>,
        stage_ctx: &crate::descriptor::stage::StageLookupCtx,
        touched_counts: Option<&mut bool>,
    ) -> Option<Entry> {
        use crate::descriptor::{ParsedRecord, stage};
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        let &ListEntryCtx { list, host, staged_here, .. } = ctx;
        let count = |_what: usize| {
            #[cfg(feature = "diagnostics")]
            drawstat::add(_what, 1);
        };
        #[cfg(feature = "diagnostics")]
        let (staged_kind, null_kind, elsewhere_kind) =
            (drawstat::LIST_STAGED, drawstat::LIST_NULL, drawstat::LIST_ELSEWHERE);
        #[cfg(not(feature = "diagnostics"))]
        let (staged_kind, null_kind, elsewhere_kind) = (0, 0, 0);
        // Diagnostics: an entry the layout names as constants whose record
        // is another view's (the stage reads that view's slot as a raw view
        // of constants).
        let as_constants = || {
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::CONSTANTS_OTHER_RECORD, u64::from(kind == ResourceType::Cbv));
        };
        if !in_range {
            count(null_kind);
            return Some(Entry {
                word: host.title_null(),
                owed: false,
                lasts: Lasts::List,
                own: Own::None,
                domain: 0,
                list_dynamic: false,
            });
        }
        let parsed = match pre_parsed {
            Some(p) => p,
            None => crate::descriptor::read_parsed_record(handle).1,
        };
        // A buffer view the stage reads left null: counted by why for the
        // stage's program (`crate::nullviews`).
        #[cfg(feature = "diagnostics")]
        crate::nullviews::clear();
        let cold_view = match parsed {
            ParsedRecord::Staged(r) if staged_here => {
                // Direct inline quick lookup (zero closure instantiations):
                // checks fast-skip flags (`OF_NOTHING`, `LIST_STEADY_TEX`,
                // `FED_HELD_READ`) and `Seen` ONCE inline before falling back
                // to `finish_take_ctx`.
                let stage_ctx_val = *stage_ctx;
                let kept_hint = match stage::quick_lookup_ctx(&r, stage_ctx_val) {
                    stage::QuickLookup::Hit(q, hint) => {
                        #[cfg(not(feature = "diagnostics"))]
                        {
                            let list_id = list.id();
                            let fast_skip = q.of_nothing()
                                || (q.list_steady_tex() && kind == ResourceType::Srv)
                                || (q.fed_held_read() && kind != ResourceType::Uav && self.fed_held_list == list_id);
                            if fast_skip {
                                stage_ctx_val.cache_quick_hint(hint);
                                return Some(Entry {
                                    word: q.index,
                                    owed: false,
                                    lasts: Lasts::List,
                                    own: Own::None,
                                    domain: q.domain,
                                    list_dynamic: false,
                                });
                            }
                        }
                        if let Some(n) = stage_ctx_val.numbered(q.index) {
                            let (named, ready) = self.seen.named_and_ready(n, kind);
                            if !named {
                                #[cfg(not(feature = "diagnostics"))]
                                if !read {
                                    // Unread first-sight staged slot: already staged & live, so mark
                                    // `named` directly without chasing cold `Kept` L3 cache lines.
                                    stage_ctx_val.cache_quick_hint(hint);
                                    self.seen.mark_named(n, q.texture);
                                    return Some(Entry {
                                        word: q.index,
                                        owed: true,
                                        lasts: Lasts::Counts,
                                        own: Own::None,
                                        domain: q.domain,
                                        list_dynamic: false,
                                    });
                                }
                            } else if ready.is_some() || !read {
                                stage_ctx_val.cache_quick_hint(hint);
                                #[cfg(feature = "diagnostics")]
                                self.repeat_checked(list, &r, read && !q.texture);
                                count_view(if q.carried { Sight::Carried } else { Sight::Table });
                                count_view(Sight::Repeat);
                                count(staged_kind);
                                as_constants();
                                let lasts = ready.unwrap_or(Lasts::Counts);
                                return Some(Entry {
                                    word: q.index,
                                    owed: ready.is_none(),
                                    lasts,
                                    own: Own::None,
                                    domain: q.domain,
                                    list_dynamic: false,
                                });
                            }
                        }
                        hint
                    }
                    stage::QuickLookup::Miss => stage::QuickHint::None,
                };
                return self.list_entry_finish_take(
                    ctx,
                    &r,
                    kind,
                    read,
                    kept,
                    stage_ctx_val,
                    kept_hint,
                    touched_counts,
                );
            }
            ParsedRecord::Staged(r) => {
                let view = crate::descriptor::view_from_record(&r);
                if view.as_ref().is_some_and(|v| !matches!(v, View::Constant(..))) {
                    count(elsewhere_kind);
                }
                ColdEntryView::View(view)
            }
            ParsedRecord::Constant(address, size) => ColdEntryView::View(Some(View::Constant(address, size))),
            ParsedRecord::Empty => ColdEntryView::View(None),
        };
        let mut cold = ListEntryCold { kind, read, kept, touched_counts };
        self.list_entry_cold(ctx, &mut cold, cold_view)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn list_entry_finish_take(
        &mut self,
        ctx: &ListEntryCtx<'_>,
        r: &crate::descriptor::Record,
        kind: ResourceType,
        read: bool,
        kept: Option<(Own, u32)>,
        stage_ctx_val: crate::descriptor::stage::StageLookupCtx,
        kept_hint: crate::descriptor::stage::QuickHint,
        mut touched_counts: Option<&mut bool>,
    ) -> Option<Entry> {
        use crate::descriptor::stage::{self, Found, Got};
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        let &ListEntryCtx { list, stores, .. } = ctx;
        let cold_view = match stage::finish_take_ctx(r, &self.live, stage_ctx_val, kept_hint) {
            Got::Staged(taken) => {
                if let Some(t) = touched_counts.as_deref_mut() {
                    *t = true;
                }
                #[cfg(feature = "diagnostics")]
                let why = taken.why();
                #[cfg(not(feature = "diagnostics"))]
                let why = 0;
                #[cfg(feature = "diagnostics")]
                if read {
                    crate::nullviews::note(crate::nullviews::buffer_why(why), 0, 0, taken.view());
                }
                let index = taken.index();
                let n = stage_ctx_val.numbered(index);
                count_view(match (taken.made, taken.found) {
                    (true, _) => Sight::Made,
                    (false, Found::Table) => Sight::Table,
                    (false, Found::Carried) => Sight::Carried,
                    (false, Found::Fallback) => Sight::Fallback,
                });
                let texture = taken.is_texture();
                let existing_ready = match n {
                    Some(n) => {
                        let (was_named, ready) = self.seen.named_and_ready(n, kind);
                        if was_named {
                            count_view(Sight::Repeat);
                            ready
                        } else {
                            count_view(Sight::First);
                            self.seen.mark_named(n, texture);
                            None
                        }
                    }
                    None => {
                        count_view(Sight::First);
                        None
                    }
                };
                let ready = match existing_ready {
                    Some(lasts) => Some(lasts),
                    None => {
                        let res = if read {
                            readable(
                                list,
                                kind,
                                taken.view(),
                                Some(&taken),
                                stores,
                                &mut self.cast_use_dirty,
                                &mut self.cast_use,
                                &mut self.fed_held_list,
                            )
                        } else {
                            None
                        };
                        if read && kind == ResourceType::Uav && taken.has_texture() {
                            self.seen.textures_now(list);
                        }
                        if let Some(steady) = res
                            && let Some(n) = n
                            && why == 0
                        {
                            self.seen.made_ready_fast(n, steady);
                            let satisfied = match steady {
                                Steady::Any => !texture || kind == ResourceType::Srv,
                                Steady::Texture | Steady::ListTexture => texture && kind == ResourceType::Srv,
                                Steady::Held { writes } => !texture && (kind != ResourceType::Uav || writes),
                                Steady::Object | Steady::Read => !texture && kind != ResourceType::Uav,
                            };
                            satisfied.then(|| steady.lasts())
                        } else {
                            None
                        }
                    }
                };
                #[cfg(feature = "diagnostics")]
                {
                    drawstat::add(drawstat::LIST_STAGED, 1);
                    drawstat::add(drawstat::CONSTANTS_OTHER_RECORD, u64::from(kind == ResourceType::Cbv));
                }
                let lasts = ready.unwrap_or(Lasts::Counts);
                return Some(Entry {
                    word: index,
                    owed: ready.is_none(),
                    lasts,
                    own: Own::None,
                    domain: taken.domain,
                    list_dynamic: false,
                });
            }
            Got::Direct(view) | Got::Other(view) => ColdEntryView::View(Some(view)),
            Got::Refused(view) => ColdEntryView::Refused(view),
            Got::Gone => ColdEntryView::View(None),
        };
        let mut cold = ListEntryCold { kind, read, kept, touched_counts };
        self.list_entry_cold(ctx, &mut cold, cold_view)
    }

    /// A list's entry for the view whose record is at `handle`, made in a
    /// single slot of the stage's own list, for a stage whose program takes
    /// as a slot alone an entry named by its bytes' place ([`bytes_word`],
    /// `slot_views`); the view's
    /// memory made readable as `kind`, the layout's class of the entry. The
    /// null slot where the record names no view; None if no single slot is
    /// free.
    #[allow(clippy::too_many_arguments)]
    fn view_entry(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        handle: u64,
        kind: ResourceType,
        raw: [u64; 4],
        stores: bool,
    ) -> Option<u32> {
        let list_id = list.id();
        let cacheable = raw != NO_RECORD && kind != ResourceType::Uav;
        if cacheable && let Some(&(index, held_list)) = self.byte_views.get(&(heap_key, raw)) {
            if held_list == list_id {
                return Some(index);
            }
            // Mid-list cut onto a new `HostList`: the single slot & held resource still
            // stand for this submission, so only re-note readability on the new host list.
            let view = match crate::descriptor::parse_raw_record(raw) {
                crate::descriptor::ParsedRecord::Staged(r) => crate::descriptor::view_from_record(&r),
                _ => crate::descriptor::view(handle),
            };
            if let Some(view) = view {
                let steady = readable(list, kind, &view, None, stores, &mut self.cast_use_dirty, &mut self.cast_use, &mut self.fed_held_list);
                if matches!(steady, Some(Steady::Held { .. } | Steady::Any)) {
                    if let Some(entry) = self.byte_views.get_mut(&(heap_key, raw)) {
                        entry.1 = list_id;
                    }
                }
                return Some(index);
            }
        }
        let view = if raw != NO_RECORD {
            match crate::descriptor::parse_raw_record(raw) {
                crate::descriptor::ParsedRecord::Staged(r) => crate::descriptor::view_from_record(&r),
                _ => crate::descriptor::view(handle),
            }
        } else {
            crate::descriptor::view(handle)
        };
        let Some(view) = view else {
            return Some(host.title_null());
        };
        let index = self.single(heap_key, host)?;
        if let Some(resource) = host.make_held(index, &view) {
            self.held.push(HeldResource(resource));
        }
        let steady = readable(list, kind, &view, None, stores, &mut self.cast_use_dirty, &mut self.cast_use, &mut self.fed_held_list);
        if cacheable && matches!(steady, Some(Steady::Held { .. } | Steady::Any)) {
            self.byte_views.insert((heap_key, raw), (index, list_id));
        }
        crate::tablefill::add(crate::tablefill::N::ByteViews, 1);
        Some(index)
    }

    /// A list's entry for `view`, at a place the shader moves halves
    /// through, shown as `twin`, its unsigned twin (`crate::halves`): a
    /// single slot of the stage's own list; the view's memory made readable
    /// as `kind`, the layout's class of the entry. None if no single slot is
    /// free.
    #[allow(clippy::too_many_arguments)]
    fn twin_entry(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        view: &View,
        twin: &View,
        kind: ResourceType,
        stores: bool,
    ) -> Option<u32> {
        let index = self.single(heap_key, host)?;
        if let Some(resource) = host.make_held(index, twin) {
            self.held.push(HeldResource(resource));
        }
        readable(list, kind, view, None, stores, &mut self.cast_use_dirty, &mut self.cast_use, &mut self.fed_held_list);
        crate::halves::add(crate::halves::N::Twins, 1);
        Some(index)
    }

    /// Diagnostics builds, at an entry of
    /// record `r` named with no more work as a staged slot: (`refreshed`: a
    /// buffer view made readable) the list has its refresh, or holds its
    /// copy whose card buffer is the layer's; of a buffer object's copy, if
    /// no write lock on an object opened since the bind's count ([`Seen`])
    /// and one on this object is open, the list noted its use under the open
    /// lock (the lock was open at the ask the slot's bit stands on).
    #[cfg(feature = "diagnostics")]
    fn repeat_checked(&self, list: &HostList, r: &crate::descriptor::Record, refreshed: bool) {
        if !crate::perf_flags::diag_checks() {
            return;
        }
        use crate::descriptor::host::drawstat;
        drawstat::add(drawstat::REPEAT_COMPARED, 1);
        let Some(taken) = crate::descriptor::stage::find(r, &self.live) else {
            return;
        };
        let Some(((shadow, address, len), _, _)) = taken.answer().filter(|_| refreshed) else {
            return;
        };
        if !shadow.refresh_asked(list, address, len) {
            repeat_differs("a staged buffer view's refresh or its copy's hold", address, list.refresh_key().1);
        }
        if let Some(object) = shadow.object()
            && object.in_class()
            && self.seen.opened == crate::bufobj::opened()
            && object.lock_open()
            && !list.noted_open_use(object)
        {
            repeat_differs("a buffer object's use under an open write lock", address, self.seen.opened);
        }
    }

    /// A refused constant view reads zeros for this entry without dropping
    /// the draw (`W8A-13` `#6858`). Returns `(slot, is_live_buffer)`.
    fn constant_slot_held(
        &mut self,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        buffer: &ID3D12Resource,
        offset: u64,
        aligned_len: u64,
    ) -> Option<(u32, bool)> {
        let index = self.single(heap_key, host)?;
        if host.raw_at_held(index, buffer, offset, aligned_len).is_none() {
            // Return the unpublished slot first, even if it was the last one.
            self.singles.1.push(index);
            return self.null_constants(heap_key, host).map(|null| (null, false));
        }
        #[cfg(feature = "diagnostics")]
        crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::CONSTANTS_MADE, 1);
        Some((index, true))
    }

    /// The slot of the list's own, in the view heap `heap_key`, that reads
    /// zeros as a raw view: what a table's null constant view is read
    /// through. Made at the list's first such entry, held with its other
    /// dynamic slots; kept in `list_views` under no chunk.
    fn null_constants(&mut self, heap_key: usize, host: &crate::descriptor::host::HostHeap) -> Option<u32> {
        #[cfg(feature = "diagnostics")]
        crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::CONSTANTS_NULL, 1);
        if self.null_const_slot.0 == heap_key {
            return Some(self.null_const_slot.1);
        }
        let index = self.single(heap_key, host)?;
        host.null_raw_at_held(index);
        self.null_const_slot = (heap_key, index);
        Some(index)
    }

    /// A single dynamic slot of the view heap `heap_key`
    /// for this list, taken [`SINGLES_AT_ONCE`] at a time and held with the
    /// list's other dynamic slots until its submission has run.
    fn single(&mut self, heap_key: usize, host: &crate::descriptor::host::HostHeap) -> Option<u32> {
        if self.singles.0 != heap_key {
            self.singles = (heap_key, Vec::new());
        }
        if let Some(index) = self.singles.1.pop() {
            return Some(index);
        }
        let (first, n) = match host.dynamic(SINGLES_AT_ONCE) {
            Some(first) => (first, SINGLES_AT_ONCE),
            None => (host.dynamic(1)?, 1),
        };
        self.dynamic.push((heap_key, first, n));
        #[cfg(feature = "diagnostics")]
        crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::LIST_SINGLES, u64::from(n));
        self.singles.1.extend((first + 1..first + n).rev());
        Some(first)
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        if !listed && !crate::perf_flags::diag_checks() {
            return;
        }
        let need_frame = FRAME_COUNT.load(Ordering::Relaxed) < 256;
        let logged = listed || TRACED.load(Ordering::Relaxed) < 64 && TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        if !logged && !need_frame {
            return;
        }
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        if need_frame {
            let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
            if frame.len() < 256 {
                frame.push(line);
                FRAME_COUNT.store(frame.len(), Ordering::Relaxed);
            }
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::peek_host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view(handle).as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    /// With frame generation (`crate::hudless`), before a draw into one
    /// colour target without depth: if the target is one the title
    /// presents, the draw is told there, where the colour without the
    /// interface is copied in front of the title's interface composite.
    /// `triangle`: one triangle, one instance (the composite's shape).
    /// Only copies and barriers are recorded; the target is moved back to
    /// a render target by the draw's own preparation.
    fn before_shown_target(&self, list: &HostList, triangle: bool) {
        if self.depth != 0 {
            return;
        }
        let &[target] = self.targets.as_slice() else {
            return;
        };
        let Some(p) = crate::pipeline::peek_host_pipeline(self.pipeline as This) else {
            return;
        };
        if p.compute || p.mesh {
            return;
        }
        crate::hudless::before_target_draw(list, target as This, p, triangle);
    }

    /// W4A (`crate::fsr_reactive`): snapshots the scene target before the first
    /// alpha-blended transparency draw (intentionally NOT gated on `self.depth == 0`,
    /// because transparent draws bind depth for read-only depth testing).
    #[inline(always)]
    fn before_fsr_reactive_target(&self, list: &HostList, p: &HostPipeline) {
        if !p.compute && !p.mesh && fsr_reactive_active() {
            self.before_fsr_reactive_target_cold(list, p);
        }
    }

    #[cold]
    #[inline(never)]
    fn before_fsr_reactive_target_cold(&self, list: &HostList, p: &HostPipeline) {
        let &[target] = self.targets.as_slice() else {
            return;
        };
        crate::fsr_reactive::before_target_draw(list, target as This, p, p.alpha_blend);
    }

    #[inline(always)]
    fn emit_viewports(&self, list: &HostList, vps: &[D3D12_VIEWPORT]) {
        if !self.ui_halved {
            crate::draw::viewports(list, vps);
            return;
        }
        emit_viewports_halved_cold(list, vps);
    }

    #[inline(always)]
    fn emit_scissors(&self, list: &HostList, rects: &[RECT]) {
        if !self.ui_halved {
            crate::draw::scissors(list, rects);
            return;
        }
        emit_scissors_halved_cold(list, rects);
    }

    /// Reads the dimensions (`width | (height << 16)`) of the first live texture
    /// found at any of `entries` (dword offsets) inside root table slot 1 (`USER_REFLECTIONS`).
    #[cold]
    #[inline(never)]
    fn reflection_table_texture_size(&self, compute: bool, entries: &[u32]) -> u32 {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(1) else {
            return 0;
        };
        for &entry in entries {
            let Some(view) = crate::descriptor::view(table + u64::from(entry) * 4) else {
                continue;
            };
            let res = match view {
                View::Unordered(r, _, _) | View::Shader(r, _) => r,
                _ => continue,
            };
            let Some(tex) = crate::resource::host_copy_made(res as This) else {
                continue;
            };
            // SAFETY: live shared host texture copy.
            let desc = unsafe { tex.texture.GetDesc() };
            return pack_reflection_size(desc.Width as u32, desc.Height);
        }
        0
    }

    /// `V4-D1` DXR 1.2 OMM draw-time capture (called ONLY behind
    /// `crate::rt::omm::is_capture_active()`, so RTX 30 / AMD / disabled hosts
    /// pay one predicted-not-taken branch and zero calls, allocs, or locks).
    /// Records observed IA/mesh draw buffers and registers IA position-span ->
    /// UV/alpha-texture mappings keyed by the **title** vertex buffer VA
    /// (`rt.rs` resolves via `omm::source_for_vertex_with_header(title_vb, ...)`).
    #[cold]
    #[inline(never)]
    fn capture_omm_source_cold(&mut self, p: &HostPipeline) {
        use crate::rt::omm;

        if p.compute {
            return;
        }
        if p.mesh {
            let mut noted = 0usize;
            const MAX_MESH_BUFS_PER_DRAW: usize = 16;
            for stage in p.stages.iter().filter(|s| s.shader.stage == "mesh") {
                for &(slot, _) in &stage.root_srvs {
                    if noted >= MAX_MESH_BUFS_PER_DRAW {
                        return;
                    }
                    if let Some(&Root::View(addr, size)) = self.graphics.get(usize::from(slot))
                        && addr != 0
                        && size != 0
                    {
                        omm_note_observed_buf_cached(addr, size, 0, 0, true);
                        noted += 1;
                    }
                }
                for table_plan in &stage.plan.tables {
                    let Some(&Root::Table(table)) = self.graphics.get(usize::from(table_plan.slot)) else {
                        continue;
                    };
                    for (k, named) in table_plan.named.iter().enumerate() {
                        if noted >= MAX_MESH_BUFS_PER_DRAW {
                            return;
                        }
                        let k32 = k as u32;
                        if named.is_none() || k32 >= LIST_MOST {
                            continue;
                        }
                        let Some(view) = crate::descriptor::view(table + u64::from(k32) * 32) else {
                            continue;
                        };
                        if let Some((dxgi_fmt, stride)) = omm_srv_buffer_meta(&view)
                            && let Some((addr, len)) = crate::descriptor::host::buffer_range(&view)
                            && addr != 0
                            && len != 0
                        {
                            omm_note_observed_buf_cached(addr, len, dxgi_fmt, stride, true);
                            noted += 1;
                        }
                    }
                }
            }
            return;
        }
        if p.slots == 0 {
            return;
        }
        let mut rem = p.slots;
        while rem != 0 {
            let slot = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            let v = self.vertex[slot];
            if v.address == 0 || v.size == 0 {
                continue;
            }
            let dxgi_fmt = p
                .inputs
                .iter()
                .find(|e| e.slot as usize == slot && !e.per_instance)
                .map_or(0, |e| e.format);
            omm_note_observed_buf_cached(v.address, u64::from(v.size), dxgi_fmt, v.stride, false);
        }

        let Some(ps) = p.stages.iter().find(|s| s.shader.stage == "pixel") else {
            return;
        };
        let Some((pos_in, uv_in, uv_fmt)) = omm_pick_ia_inputs(&p.inputs) else {
            return;
        };
        let pos_v = self.vertex[pos_in.slot as usize];
        let uv_v = self.vertex[uv_in.slot as usize];
        if pos_v.address == 0 || pos_v.stride == 0 || uv_v.address == 0 || uv_v.stride == 0 {
            return;
        }
        let uv_elem_bytes: u32 = if uv_fmt == omm::bake::UvFormat::F32x2 { 8 } else { 4 };
        let Some(uv_end) = uv_in.offset.checked_add(uv_elem_bytes) else {
            return;
        };
        if uv_end > uv_v.stride || u64::from(uv_end) > u64::from(uv_v.size) {
            return;
        }
        let Some(pos_title_va) = pos_v.address.checked_add(u64::from(pos_in.offset)) else {
            return;
        };
        let Some(pos_span_bytes) = u64::from(pos_v.size).checked_sub(u64::from(pos_in.offset)) else {
            return;
        };
        if pos_title_va == 0 || pos_span_bytes < u64::from(pos_v.stride) {
            return;
        }
        let view_heap_this = self.heaps[0];
        if view_heap_this == 0 {
            return;
        }
        let view_heap = crate::descriptor::heap(view_heap_this as This);
        let Some(host_heap) = view_heap.host() else {
            return;
        };

        let mut picked_alpha: Option<(usize, std::sync::Arc<crate::resource::HostTexture>, u64)> = None;
        let try_handle = |handle: u64| -> Option<(usize, std::sync::Arc<crate::resource::HostTexture>, u64)> {
            let raw_view = crate::descriptor::view(handle)?;
            let view = crate::descriptor::host::placed_texture(&raw_view).unwrap_or(raw_view);
            let View::Shader(res_id, _) = view else {
                return None;
            };
            if self.depth == res_id || self.targets.contains(&res_id) {
                return None;
            }
            let tex = crate::resource::host_copy_made(res_id as This)?;
            const TARGET_DEPTH_UNORDERED: u32 = (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0
                | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0
                | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0) as u32;
            if tex.rest().is_some() || (tex.flags() & TARGET_DEPTH_UNORDERED) != 0 {
                return None;
            }
            // SAFETY: live shared host texture copy retained by `Arc`.
            let desc = unsafe { tex.texture.GetDesc() };
            let srv_fmt = omm::validate_texture2d_srv_desc(&desc)?;
            if !omm_format_has_alpha(srv_fmt) {
                return None;
            }
            Some((res_id, tex, handle))
        };
        'tables: for table_plan in &ps.plan.tables {
            let Some(&Root::Table(table)) = self.graphics.get(usize::from(table_plan.slot)) else {
                continue;
            };
            for (k, named) in table_plan.named.iter().enumerate() {
                let k32 = k as u32;
                if named.is_none() || k32 >= LIST_MOST {
                    continue;
                }
                if let Some(hit) = try_handle(table + u64::from(k32) * 32) {
                    picked_alpha = Some(hit);
                    break 'tables;
                }
            }
            for index in &table_plan.indexed {
                let constant =
                    self.user_value(false, index.constant_slot, RootType::Constants, index.constant_dword);
                let k32 = index.byte_offset.wrapping_add(constant << index.shift) / 32;
                if k32 >= LIST_MOST {
                    continue;
                }
                if let Some(hit) = try_handle(table + u64::from(k32) * 32) {
                    picked_alpha = Some(hit);
                    break 'tables;
                }
            }
        }
        let Some((alpha_res, alpha_tex, alpha_handle)) = picked_alpha else {
            return;
        };

        let Some(uv_shadow) = self.memo.find_ref(uv_v.address, u64::from(uv_v.size), Asker::Vertex).cloned() else {
            return;
        };
        let uv_backed = u64::from(backed_view_size(uv_v.size, uv_shadow.left(uv_v.address)));
        if uv_backed < 4 || uv_backed < u64::from(uv_end) {
            return;
        }
        let uv_gpu_va = uv_shadow.gpu(uv_v.address);
        if uv_gpu_va == 0 {
            return;
        }
        let alpha_srv = view_heap
            .index(alpha_handle)
            .map_or(D3D12_GPU_DESCRIPTOR_HANDLE { ptr: 0 }, |idx| host_heap.gpu_handle(idx));
        let generation = omm_source_generation(
            pos_v.stride,
            uv_v.address,
            uv_gpu_va,
            uv_backed,
            uv_v.stride,
            uv_in.offset,
            uv_fmt as u32,
            alpha_res,
            alpha_tex.texture.as_raw() as usize,
            alpha_srv.ptr,
        );
        if omm_tls_vertex_hit(pos_title_va, generation) {
            return;
        }
        if omm::has_vertex_source(pos_title_va, generation) {
            omm_tls_vertex_store(pos_title_va, generation);
            return;
        }
        let source = omm::AlphaSource {
            uv_gpu_va,
            uv_buf_bytes: uv_backed,
            uv_stride: uv_v.stride,
            uv_offset: uv_in.offset,
            uv_format: uv_fmt as u32,
            srv_heap: host_heap.heap.clone(),
            alpha_srv,
            cutoff: 0.5,
            alpha_channel: 3,
            flags: 0,
            level: omm::bake::configured_level(),
            format: omm::bake::configured_format(),
            generation,
            source_kind: omm::SourceKind::Ia,
            uv_refresh: Some((std::sync::Arc::clone(&uv_shadow), uv_v.address)),
            keep: vec![uv_shadow.buffer.clone(), alpha_tex.texture.clone()],
            alpha_host_tex: Some(alpha_tex),
        };
        omm::register_vertex_span(pos_title_va, pos_span_bytes, pos_v.stride, source);
        omm_tls_vertex_store(pos_title_va, generation);
    }

    /// `V3-6.3` Work Graphs compute -> mesh culling bridge: when a culling compute
    /// pass produced 1D indirect mesh launch args on this list and Work Graphs are
    /// ready, compact/clamp them via `CullMeshBridgeNode` into a scratch slot.
    #[cold]
    #[inline(never)]
    fn try_workgraph_cull_mesh_bridge(
        &mut self,
        list: &HostList,
        args_buf_raw: *mut std::ffi::c_void,
        offset: u64,
        stride: u32,
    ) -> Option<(ID3D12Resource, *mut std::ffi::c_void, u64)> {
        if !self.cull_chain_dispatched
            || stride != 12
            || !crate::host::workgraphs::ready()
            || list.list10.is_none()
        {
            return None;
        }
        // SAFETY: `args_buf_raw` is kept alive on `list` for the whole recording.
        let src = unsafe { ID3D12Resource::from_raw_borrowed(&args_buf_raw) }?;
        let src_gpu = unsafe { src.GetGPUVirtualAddress() }.checked_add(offset)?;
        let (dst, dst_at) = list.indirect_slot(12)?;
        let dst_gpu = unsafe { dst.GetGPUVirtualAddress() }.checked_add(dst_at)?;
        crate::barriers::clamp_before(list, src, None);
        if !crate::host::workgraphs::dispatch_cull_mesh_bridge(list, 0, src_gpu, dst_gpu, 0, 0, true) {
            return None;
        }
        list.note_compute_stage();
        crate::barriers::clamp_after(list, &dst);
        self.cull_chain_dispatched = false;
        let dst_raw = dst.as_raw();
        Some((dst, dst_raw, dst_at))
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        if vertices == 0 || instances == 0 {
            return;
        }
        if self.masked_out() {
            self.flush_mdei(list);
            self.invalidate_last_draw();
            return;
        }
        #[cfg(feature = "diagnostics")]
        let diag_capture = crate::passrec::on() || crate::capture::bytes_wanted().is_some();
        #[cfg(not(feature = "diagnostics"))]
        let diag_capture = false;
        if crate::indirect::mdei_enabled()
            && !diag_capture
            && !crate::hudless::wanted()
            && !fsr_reactive_active()
            && !crate::postfx::on()
            && !list.queries().open()
            && self.quad_mask.is_none()
            && self.upload_blocks.is_empty()
            && let Some(p) = self.resolve_pipeline()
        {
            let rect_mode = p.rects;
            let cpu_rects = self.topology == RECTANGLES && rect_mode == crate::pipeline::host::RectMode::None;
            let expand_rects = self.topology == RECTANGLES && rect_mode == crate::pipeline::host::RectMode::ExpandTriangles;
            if !cpu_rects {
                let (count, from) = if expand_rects {
                    (
                        crate::indirect::expand_rect_vertices(vertices),
                        crate::indirect::expand_rect_vertices(first),
                    )
                } else {
                    (vertices, first)
                };
                if self.hud_viewport().is_none()
                    && !(count == 3 && instances == 1 && self.native_frontend_viewport().is_some())
                    && self.try_direct_mdei(list, p, 0, false, [count, instances, from, first_instance, 0])
                {
                    return;
                }
            }
        }
        self.flush_mdei(list);
        self.invalidate_last_draw();
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        let prepared = match self.prepare(list, false) {
            Prepare::MaskedOut => return,
            Prepare::Ready(p) => Some(p),
            Prepare::Dropped => None,
        };
        let ready = prepared.is_some();
        // Zero-GS rectangle pipelines expand counts `3 -> 6` directly into a
        // triangle list without VB expansion; GS rectangle pipelines draw the
        // title's 3 vertices as they are; others fall back to CPU VB expansion.
        let rect_mode = prepared.map_or(crate::pipeline::host::RectMode::None, |p| p.rects);
        let cpu_rects = ready && self.topology == RECTANGLES && rect_mode == crate::pipeline::host::RectMode::None;
        let expand_rects = self.topology == RECTANGLES && rect_mode == crate::pipeline::host::RectMode::ExpandTriangles;
        let ran = ready && (!cpu_rects || self.rectangles(list, vertices, first));
        if cpu_rects {
            // (the expansion set vertex buffers of its own on the host list)
            self.input_vertex = None;
        }
        if ran {
            crate::barriers::loom_work(list);
            if crate::hudless::wanted() {
                self.before_shown_target(list, vertices == 3 && instances == 1);
            }
            if let Some(p) = prepared {
                self.before_fsr_reactive_target(list, p);
            }
            let writes_uav = !precise_gfx_uav_stage() || prepared.is_none_or(|p| p.any_uav_writes);
            let (count, from) = if cpu_rects {
                (crate::indirect::expand_rect_vertices(vertices), 0)
            } else if expand_rects {
                (
                    crate::indirect::expand_rect_vertices(vertices),
                    crate::indirect::expand_rect_vertices(first),
                )
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            #[cfg(not(feature = "diagnostics"))]
            list.note_program(|| self.program_text("draw"));
            #[cfg(feature = "diagnostics")]
            self.draw_bytes(list, None);
            #[cfg(feature = "diagnostics")]
            let cells = self.cells_before(list);
            #[cfg(feature = "diagnostics")]
            let recorded =
                self.record_before(list, false, || format!("draw {count}x{instances} from {from} instance {first_instance}"));
            let hud = self.hud_viewport();
            let frontend = hud.or_else(|| if count == 3 && instances == 1 { self.native_frontend_viewport() } else { None });
            if let Some(viewport) = hud { self.set_hud_scissors(list, viewport); }
            if let Some(viewport) = frontend {
                viewports(list, &[viewport]);
            }
            // SAFETY: an open list with everything set.
            if prepared.is_some_and(|p| p.any_stores) {
                list.bump_indirect_epoch();
                list.note_prior_gpu_write();
                self.clear_rect_indirect_cache();
            }
            list.note_draw_work(writes_uav);
            crate::query::before_draw(list);
            unsafe {
                list.list
                    .DrawInstanced(count, instances, from, first_instance)
            };
            if hud.is_some() { self.emit_scissors(list, &self.scissors); }
            if frontend.is_some() {
                self.emit_viewports(list, &self.viewports);
            }
            #[cfg(feature = "diagnostics")]
            crate::passrec::after(list, recorded);
            #[cfg(feature = "diagnostics")]
            self.cells_after(list, cells);
            #[cfg(feature = "diagnostics")]
            self.note_views(list, false, None);
            self.note_drawn();
            self.after_composite(list);
        }
        self.queried(list, ran);
        if !ran {
            note_dropped();
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// A title draw on `list`, recorded on the host if `ran`: the title's
    /// occlusion queries open there note it (`crate::query::drawn`), with
    /// the host pipeline's depth, stencil and blend state and the targets
    /// it drew into (diagnostics).
    pub(crate) fn queried(&self, list: &HostList, ran: bool) {
        if !list.queries().open() {
            return;
        }
        crate::query::drawn(list, ran, || match crate::pipeline::peek_host_pipeline(self.pipeline as This) {
            Some(p) if ran => format!(
                "{}; {} colour targets, depth target {}",
                if p.state.is_empty() { "no state" } else { &p.state },
                self.targets.len(),
                self.depth != 0
            ),
            _ => "not drawn".to_owned(),
        });
    }

    /// How the bound pipeline completes `RECTANGLES` (`HostPipeline::rects`).
    #[allow(dead_code)]
    fn rect_mode(&self) -> crate::pipeline::host::RectMode {
        crate::pipeline::peek_host_pipeline(self.pipeline as This)
            .map_or(crate::pipeline::host::RectMode::None, |p| p.rects)
    }

    /// Draw the legacy frontend projection on its authored canvas (Darner / DexNom).
    fn set_hud_scissors(&self, list: &HostList, viewport: D3D12_VIEWPORT) {
        let rects: Vec<RECT> = self.scissors.iter().map(|r| RECT {
            left: (viewport.TopLeftX + r.left as f32 * viewport.Width / 3840.0).floor() as i32,
            right: (viewport.TopLeftX + r.right as f32 * viewport.Width / 3840.0).ceil() as i32,
            top: (viewport.TopLeftY + r.top as f32 * viewport.Height / 2160.0).floor() as i32,
            bottom: (viewport.TopLeftY + r.bottom as f32 * viewport.Height / 2160.0).ceil() as i32,
        }).collect();
        scissors(list, &rects);
    }

    fn hud_viewport(&mut self) -> Option<D3D12_VIEWPORT> {
        if !crate::hud_layout::active() {
            return None;
        }
        let &[target] = self.targets.as_slice() else { return None };
        let resource = crate::resource::host_copy_made(target as This)?;
        // SAFETY: the shared host copy remains live for this query.
        let desc = unsafe { resource.texture.GetDesc() };
        let [viewport] = self.viewports.as_slice() else { return None };
        if (desc.Width, desc.Height, desc.Format.0) != (3840, 2160, 28)
            || (viewport.TopLeftX, viewport.TopLeftY, viewport.Width, viewport.Height) != (0.0, 0.0, 3840.0, 2160.0)
        {
            return None;
        }
        let pipeline = crate::pipeline::host_pipeline(self.pipeline as This)?;
        // A stencil quad begins the radar background group. Identify its
        // geometry as well as its shader, since menus use the same shader.
        if pipeline.stages.iter().any(|s| s.shader.hash == "2372f66e8b65736f") {
            self.hud_radar_group = (|| {
                let Root::Table(table) = self.roots_ref(false).first()? else { return None };
                let View::Constant(address, 768) = crate::descriptor::view(*table)? else { return None };
                let mut bytes = [0u8; 16];
                if !crate::host::read_into(address as *const u8, &mut bytes) { return None; }
                let x = f32::from_le_bytes(bytes[..4].try_into().ok()?);
                let translation = f32::from_le_bytes(bytes[12..].try_into().ok()?);
                Some((x - 0.3229167).abs() < 0.0001 && (translation + 0.97083336).abs() < 0.0001)
            })().is_some_and(|matched| matched) as u8;
        }
        let minimap = (|| {
            if !pipeline.stages.iter().any(|s| s.shader.hash == "67e814f3c3be6dac")
                || !pipeline.stages.iter().any(|s| s.shader.hash == "46447d58f4954cd1")
            {
                return None;
            }
            let Root::Table(table) = self.roots_ref(false).first()? else { return None };
            let View::Shader(source, _) = crate::descriptor::view(*table)? else { return None };
            let source = crate::resource::host_copy_made(source as This)?;
            // SAFETY: the shared host copy remains live for this query.
            let source = unsafe { source.texture.GetDesc() };
            // The isolated radar surface observed in the retail Series X capture.
            Some((source.Width, source.Height, source.Format.0) == (994, 624, 87))
        })().unwrap_or(false);
        // W3 (#6870): Exit the post-minimap radar group (`hud_radar_group == 2`)
        // before drawing the top-left health heart sprite so it keeps normal HUD layout.
        if self.hud_radar_group == 2 && !minimap && self.should_exit_hud_radar_group_cold() {
            self.hud_radar_group = 0;
        }
        let radar_group = self.hud_radar_group != 0;
        if minimap {
            // The adjacent clock and mouse glyph are submitted after the
            // radar texture, until the next stencil group starts.
            self.hud_radar_group = 2;
        }
        crate::hud_layout::viewport(*viewport, minimap || radar_group)
    }

    fn native_frontend_viewport(&self) -> Option<D3D12_VIEWPORT> {
        let &(width, height) = larp_core::NATIVE_OUTPUT.get()?;
        if self.depth != 0 {
            return None;
        }
        let [viewport] = self.viewports.as_slice() else {
            return None;
        };
        if (viewport.TopLeftX, viewport.TopLeftY, viewport.Width, viewport.Height) != (0.0, 0.0, width as f32, height as f32) {
            return None;
        }
        let pipeline = crate::pipeline::host_pipeline(self.pipeline as This)?;
        if !pipeline.stages.iter().any(|stage| stage.shader.hash == "0602c2384acbb3b2")
            || !pipeline.stages.iter().any(|stage| stage.shader.hash == "a78d088fa55aa495")
        {
            return None;
        }
        let Root::Table(table) = self.roots_ref(false).first()? else {
            return None;
        };
        let View::Constant(address, 480) = crate::descriptor::view(table.checked_add(64)?)? else {
            return None;
        };
        let mut matrix = [0u8; 64];
        if !crate::host::read_into(address.checked_add(64)? as *const u8, &mut matrix) {
            return None;
        }
        #[rustfmt::skip]
        let legacy_projection: [f32; 16] = [
            2.0 / 3840.0, 0.0, 0.0, 0.0,
            0.0, -2.0 / 2160.0, 0.0, 0.0,
            0.0, 0.0, -1.0, 0.0,
            -1.0, 1.0, 0.0, 1.0,
        ];
        if !matrix.as_chunks::<4>().0.iter().zip(legacy_projection).all(|(word, expected)| f32::from_le_bytes(*word) == expected)
        {
            return None;
        }
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| tracing::info!("the frontend's legacy 4K projection drawn on the 1440p target"));
        Some(D3D12_VIEWPORT { Width: 3840.0, Height: 2160.0, ..*viewport })
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&self, list: &HostList, count: u32, first: u32) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            if v.address == 0
                || stride == 0
                || !vertices_fit(first, count, stride, u64::from(v.size))
                || crate::shadow::find(from, rects * 3 * stride).is_none()
            {
                once!(slot, "rectangles: vertices outside their buffer, not drawn");
                return false;
            }
            // Vertices in memory the GPU owns: title memory there holds
            // nothing (said once, counted).
            if crate::regions::touches_owned(from as usize, (rects * 3 * stride) as usize) {
                crate::regions::refused(crate::regions::Refused::Rects, from as usize, (rects * 3 * stride) as usize);
                return false;
            }
            let Some((gpu, to)) = list.scratch(rects * 6 * stride) else {
                return false;
            };
            // A piece's address is not memory: its system copy is read
            // (`crate::pieces`), synchronized with piece release via `PieceRead` (`#6285`).
            let (from, piece) = crate::pieces::readable_piece(from, rects * 3 * stride, crate::pieces::Reader::Rects);
            // No live piece behind a piece's address: nothing to read.
            if crate::pieces::holds(from, 1) {
                once!(slot, "rectangles: vertices at a piece's address with no piece, not drawn");
                return false;
            }
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            list.defer_host_read(from as *const u8, n * 3 * stride, move || {
                // The vertices are read in place, at submission: no change
                // of mapping under the read (see
                // `crate::watch::title_memory_reading`).
                let _mapped = crate::watch::title_memory_reading(from, n * 3 * stride);
                // SAFETY: the scratch memory is the list's.
                let dst = unsafe { std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride) };
                if let Some(piece) = piece {
                    // Hold `pieces` read lock across the bounds/identity check and snapshot copy
                    // so a released or reissued piece cleanly zeroes vertices instead of reading
                    // a new owner's memory (`#6285`).
                    let mut src = vec![0u8; n * 3 * stride];
                    let ok = piece.with_source(from, src.len(), || {
                        crate::safecopy::copy_known(from as *const u8, src.as_mut_ptr(), src.len()).then_some(())
                    });
                    if ok.is_some() {
                        crate::primitive::expand_rects(&src, dst, stride, &elements);
                    } else {
                        dst.fill(0);
                        crate::pieces::rects_gone();
                    }
                    return;
                }
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded).
                let src = unsafe { std::slice::from_raw_parts(from as *const u8, n * 3 * stride) };
                crate::primitive::expand_rects(src, dst, stride, &elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: (rects * 6 * stride as u64) as u32,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.IASetVertexBuffers(slot, Some(&[view])) };
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        if indices == 0 || instances == 0 {
            return;
        }
        if self.masked_out() {
            self.flush_mdei(list);
            self.invalidate_last_draw();
            return;
        }
        #[cfg(feature = "diagnostics")]
        let diag_capture = crate::passrec::on() || crate::capture::bytes_wanted().is_some();
        #[cfg(not(feature = "diagnostics"))]
        let diag_capture = false;
        if crate::indirect::mdei_enabled()
            && !diag_capture
            && !crate::hudless::wanted()
            && !fsr_reactive_active()
            && !crate::postfx::on()
            && !list.queries().open()
            && self.quad_mask.is_none()
            && self.upload_blocks.is_empty()
            && let Some(p) = self.resolve_pipeline()
        {
            let expand_rects = self.topology == RECTANGLES && p.rects == crate::pipeline::host::RectMode::ExpandTriangles;
            let (exec_kind, args) = if expand_rects {
                (
                    0u32,
                    [
                        crate::indirect::expand_rect_vertices(indices),
                        instances,
                        crate::indirect::expand_rect_vertices(first),
                        first_instance,
                        0,
                    ],
                )
            } else {
                (1u32, [indices, instances, first, base as u32, first_instance])
            };
            if self.hud_viewport().is_none() && self.try_direct_mdei(list, p, exec_kind, true, args) {
                return;
            }
        }
        self.flush_mdei(list);
        self.invalidate_last_draw();
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        let prepared = match self.prepare(list, true) {
            Prepare::MaskedOut => return,
            Prepare::Ready(p) => Some(p),
            Prepare::Dropped => None,
        };
        let ran = prepared.is_some();
        if let Some(p) = prepared {
            crate::barriers::loom_work(list);
            let expand_rects =
                self.topology == RECTANGLES && p.rects == crate::pipeline::host::RectMode::ExpandTriangles;
            if crate::hudless::wanted() {
                self.before_shown_target(list, false);
            }
            self.before_fsr_reactive_target(list, p);
            let writes_uav = !precise_gfx_uav_stage() || p.any_uav_writes;
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
            #[cfg(not(feature = "diagnostics"))]
            list.note_program(|| self.program_text("indexed"));
            #[cfg(feature = "diagnostics")]
            self.draw_bytes(list, None);
            #[cfg(feature = "diagnostics")]
            let cells = self.cells_before(list);
            #[cfg(feature = "diagnostics")]
            let recorded = self.record_before(list, false, || {
                format!("indexed {indices}x{instances} from {first} base {base} instance {first_instance}")
            });
            let hud = self.hud_viewport();
            if let Some(viewport) = hud {
                self.set_hud_scissors(list, viewport);
                viewports(list, &[viewport]);
            }
            // SAFETY: an open list with everything set.
            if p.any_stores {
                list.bump_indirect_epoch();
                list.note_prior_gpu_write();
                self.clear_rect_indirect_cache();
            }
            list.note_draw_work(writes_uav);
            crate::query::before_draw(list);
            unsafe {
                if expand_rects {
                    list.list.DrawInstanced(
                        crate::indirect::expand_rect_vertices(indices),
                        instances,
                        crate::indirect::expand_rect_vertices(first),
                        first_instance,
                    )
                } else {
                    list.list
                        .DrawIndexedInstanced(indices, instances, first, base, first_instance)
                }
            };
            if hud.is_some() {
                self.emit_scissors(list, &self.scissors);
                self.emit_viewports(list, &self.viewports);
            }
            #[cfg(feature = "diagnostics")]
            crate::passrec::after(list, recorded);
            #[cfg(feature = "diagnostics")]
            self.cells_after(list, cells);
            #[cfg(feature = "diagnostics")]
            self.note_views(list, false, None);
            self.note_drawn();
            self.after_composite(list);
        }
        self.queried(list, ran);
        if !ran {
            note_dropped();
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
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
    fn resolve_indirect_buf_miss(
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
            && crate::descriptor::stage::seq() == seq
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
    fn expand_indirect_rects(
        &mut self,
        list: &HostList,
        req: &(u32, u32, u32, u64, Option<u64>, *mut std::ffi::c_void, u64, bool, u64, Option<(*mut std::ffi::c_void, u64)>),
    ) -> Option<(*mut std::ffi::c_void, u64, u32, bool)> {
        const DRAW: u32 = 0;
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
        let expand_records = if batch_rect_expand_enabled()
            && kind == DRAW
            && stride == 16
            && max == 1
            && count.is_none()
            && args_gpu_owned
            && args_left_bytes >= 32
        {
            (args_left_bytes / 16).min(128) as u32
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

    #[cold]
    #[inline(never)]
    fn split_indirect_dispatch(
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
    fn try_record_last_draw_clean(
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
        let seq_after = crate::descriptor::stage::seq();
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
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return IndirectOutcome::Dropped;
        }
        if kind == DISPATCH && !crate::rt::active() && self.maybe_skip_sky_miss_cold(list, p) {
            return IndirectOutcome::Dropped;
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
            let seq = crate::descriptor::stage::seq();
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
        // Keep owned scratch resource alive only on the rare clamped/split/expanded path;
        // unclamped calls borrow `args.buffer` (already kept by `list.hold_copy`).
        let (owned_bounded, bounded_raw, at, exec_kind, exec_stride, ran_compute) = {
            let mut ran_compute = false;
            let (owned_bounded, bounded_raw, at, exec_kind, exec_stride) = if expand_rects {
                let req = (kind, stride, max, arguments, count, args_buf_raw, offset, args_gpu_owned, args_left_bytes, counter_raw);
                let Some((raw, off, dst_stride, did_compute)) = self.expand_indirect_rects(list, &req) else {
                    why("not bounded (no clamp, or arguments not 4-byte aligned)");
                    return IndirectOutcome::Dropped;
                };
                ran_compute = did_compute;
                (None, raw, off, DRAW, dst_stride)
            } else if parts.is_some() {
                ran_compute = true;
                let Some((buf, raw, at)) = self.split_indirect_dispatch(list, args_buf_raw, offset) else {
                    why("not bounded (no clamp, or arguments not 4-byte aligned)");
                    return IndirectOutcome::Dropped;
                };
                (Some(buf), raw, at, kind, stride)
            } else if kind == MESH
                && self.cull_chain_dispatched
                && max == 1
                && count.is_none()
                && let Some((buf, raw, at)) = self.try_workgraph_cull_mesh_bridge(list, args_buf_raw, offset, stride)
            {
                ran_compute = true;
                (Some(buf), raw, at, kind, stride)
            } else {
                (None, args_buf_raw, offset, kind, stride)
            };
            #[cfg(feature = "diagnostics")]
            note_based(exempt, parts.is_some().then_some(p));
            // Diagnostics: whether a record executed as made by its count's
            // bound asks more than the host runs.
            #[cfg(feature = "diagnostics")]
            let checked = exempt.is_some() && {
                self.flush_mdei(list);
                let tag = p.stages.first().and_then(|s| u32::from_str_radix(s.shader.hash.get(..8)?, 16).ok());
                unsafe { ID3D12Resource::from_raw_borrowed(&bounded_raw) }
                    .is_some_and(|b| crate::indirect::record_check(list, (b, at), tag.unwrap_or(u32::MAX)))
            };
            #[cfg(not(feature = "diagnostics"))]
            let checked = false;
            // (A clamp, rect expansion, or check bound its own compute pipeline and root
            // and wrote ONLY its own scratch `bounded_raw` buffer — never poison other buffers!)
            if ran_compute || checked {
                list.note_written_range(bounded_raw as usize, at, u64::from(exec_stride));
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
                self.bump_draw_state();
            }
            // Where the record is in what the execution reads: in the
            // scratch buffer, or in the host copy itself.
            (owned_bounded, bounded_raw, at, exec_kind, exec_stride, ran_compute)
        };
        #[cfg(feature = "diagnostics")]
        let _ = ran_compute;
        let _keep_owned = owned_bounded;
        let signature_raw = if self.last_indirect_sig.2 != 0
            && self.last_indirect_sig.0 == exec_kind
            && self.last_indirect_sig.1 == exec_stride
        {
            self.last_indirect_sig.2 as *mut std::ffi::c_void
        } else {
            let Some(raw) = matches!(exec_kind, DRAW | INDEXED | DISPATCH | MESH)
                .then(|| host_signature_raw(exec_kind, exec_stride))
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
        let cur_list_id = list.id();
        let cur_ind_epoch = list.indirect_epoch();
        #[cfg(feature = "diagnostics")]
        let diag_capture = crate::passrec::on() || crate::capture::bytes_wanted().is_some();
        #[cfg(not(feature = "diagnostics"))]
        let diag_capture = false;
        let prior_indirect_hazard =
            list.has_indirect_hazard_for(bounded_raw as usize, at, u64::from(exec_stride));
        let allow_inline = crate::indirect::mdei_inline_allowed(is_compute);
        let mdei_eligible = crate::indirect::mdei_enabled()
            && (!is_compute
                || (crate::indirect::mdei_compute_enabled()
                    && !crate::native::is_candidate_enabled(p)
                    && !p.post_temporal_barrier))
            && (is_compute || !fsr_reactive_active())
            && max == 1
            && count.is_none()
            && parts.is_none()
            && !ran_compute
            && (!prior_indirect_hazard || allow_inline)
            && at.is_multiple_of(4)
            && at.saturating_add(u64::from(exec_stride)) <= u64::from(u32::MAX)
            && self.quad_mask.is_none()
            && self.upload_blocks.is_empty()
            && !diag_capture;
        #[cfg(feature = "diagnostics")]
        if !mdei_eligible && max == 1 && count.is_none() && crate::indirect::mdei_enabled() {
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
            ) {
                if matches!(outcome, IndirectOutcome::Dropped) {
                    why("prepare failed");
                }
                return outcome;
            }
        }

        let ran = match exec_kind {
            #[cfg(feature = "diagnostics")]
            DRAW | INDEXED => self.prepare_with_pipeline(list, p, exec_kind == INDEXED),
            #[cfg(not(feature = "diagnostics"))]
            DRAW | INDEXED => self.prepare_indirect_draw(
                list,
                list_id,
                p,
                exec_kind == INDEXED,
                !expand_rects && parts.is_none() && !ran_compute,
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
        if kind == DISPATCH {
            self.observe_rr_dispatch(p);
            if let Some(trace) = crate::rrspec::trace_of(p) {
                self.rrspec_traced_cold(trace, p);
            }
        }

        // Phase 18B / Stage 3.2 / V3-4.2: start a new indirect MDEI run at Draw #0
        // (re-check scoped hazard after `prepare`/`bind`; hazardous buffers use in-line gather).
        let hazard_after_prep =
            list.has_indirect_hazard_for(bounded_raw as usize, at, u64::from(exec_stride));
        if mdei_eligible
            && (!hazard_after_prep || allow_inline)
            && self.host_pipeline == pso_raw_cur
            && self.host_roots[bind_idx] == root_raw_cur
            && !bounded_raw.is_null()
        {
            self.mdei_run.clear_for_reuse();
            if let Some(src_buf_idx) = self.mdei_run.intern_buf_raw(bounded_raw as usize) {
                self.mdei_run.active = true;
                self.mdei_run.direct = false;
                self.mdei_run.inline_gather = hazard_after_prep;
                self.mdei_run.list_id = cur_list_id;
                self.mdei_run.part = self.part;
                self.mdei_run.indirect_epoch = list.indirect_epoch();
                self.mdei_run.pso_raw = pso_raw_cur;
                self.mdei_run.root_raw = root_raw_cur;
                self.mdei_run.kind = exec_kind;
                self.mdei_run.stride = exec_stride;
                self.mdei_run.compute = is_compute;
                self.mdei_run.writes_uav = p.any_uav_writes || p.any_stores;
                self.mdei_run.plain_sig_raw = signature_raw as usize;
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
                return IndirectOutcome::Ran;
            }
        }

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
            && (crate::host::workgraphs::ready() || cull_wait_chain_fast())
            && is_cull_chain_pipeline(p);
        if kind == DISPATCH {
            crate::barriers::loom_dispatch(list);
            list.note_compute_work();
            list.note_prior_indirect_hazard();
            if cull_chain {
                self.cull_chain_dispatched = true;
                if cull_wait_chain_fast() {
                    crate::barriers::cull_chain_wait(list, false);
                }
            }
        } else {
            crate::barriers::loom_work(list);
            self.before_fsr_reactive_target(list, p);
            list.note_draw_work(if precise_gfx_uav_stage() { p.any_uav_writes } else { true });
            if p.any_stores || p.any_uav_writes {
                list.note_prior_gpu_write();
            }
        }
        let nat = if kind == DISPATCH && crate::native::any_on() {
            self.native_indirect(list, p)
        } else {
            crate::native::Indirect::No
        };
        if kind == DISPATCH && p.ser.is_some() {
            note_indirect_ser_fallback_cold(
                p,
                max,
                count.is_some(),
                parts.is_some(),
                !matches!(nat, crate::native::Indirect::No),
            );
        }
        if matches!(nat, crate::native::Indirect::No)
            && parts.is_none()
            && infinite_gpu_sim() != InfiniteGpuSim::Tiny
        {
            if kind != DISPATCH {
                crate::query::before_draw(list);
            }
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
                        list.list.ExecuteIndirect(
                            signature,
                            max,
                            bounded,
                            at,
                            counter_res,
                            counter_raw.map_or(0, |(_, off)| off),
                        );
                        true
                    }
                    _ => false,
                }
            };
            if !ok {
                return IndirectOutcome::Dropped;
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
            nat,
        ) {
            return IndirectOutcome::Dropped;
        }
        if kind == DISPATCH && p.post_temporal_barrier {
            crate::barriers::compute_uav_sync(list);
        }
        if cull_chain && cull_wait_chain_fast() {
            crate::barriers::cull_chain_wait(list, true);
        }
        if kind == MESH {
            self.cull_chain_dispatched = false;
            if mesh_rest_direct_fast() {
                self.leave_mesh_direct_cold(list);
            }
        }
        if self.has_rect_indirect_cache && (matches!(kind, DISPATCH | MESH) || p.any_stores) {
            list.bump_indirect_epoch();
            self.clear_rect_indirect_cache();
        }
        #[cfg(feature = "diagnostics")]
        crate::passrec::after(list, recorded);
        #[cfg(feature = "diagnostics")]
        self.cells_after(list, cells);
        #[cfg(feature = "diagnostics")]
        self.note_views(list, kind == DISPATCH, Some(if parts.is_some() { None } else { Some((arguments, len)) }));
        if kind == DISPATCH {
            self.note_dispatched();
            if !crate::rt::active() {
                self.maybe_run_ambient_cold(list, p);
            }
        } else {
            self.note_drawn();
        }
        IndirectOutcome::Ran
    }

    #[cold]
    #[inline(never)]
    fn rrspec_traced_cold(&self, trace: usize, p: &HostPipeline) {
        crate::rrspec::traced(trace, &self.table_views(p, true));
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn dispatch_ser_cold(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        ser: &crate::shader_replace::SerStateObject,
        dx: u32,
        dy: u32,
        dz: u32,
        rt_synced_before: bool,
    ) -> bool {
        if !rt_synced_before {
            crate::barriers::raytracing_uav_sync(list);
        }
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
    fn should_exit_hud_radar_group_cold(&self) -> bool {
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
    fn maybe_skip_sky_miss_cold(&mut self, list: &HostList, p: &HostPipeline) -> bool {
        if !self.sky_miss_left_out(p) {
            return false;
        }
        once!("reflections' miss program left out for opaque and transparent surfaces (LARP_RAYMISS_SKIP=0 disables)");
        self.clear_miss_image(list, p);
        true
    }

    #[cold]
    #[inline(never)]
    fn resolve_sr_shift_cold(&self, p: &HostPipeline) -> (u64, u64) {
        match p.sr_shift {
            crate::pipeline::host::SrShift::Filter => (self.sr_filter_shift(p), 0),
            crate::pipeline::host::SrShift::WaterResolve => (0, self.sr_water_resolve_back(p)),
            crate::pipeline::host::SrShift::None => (0, 0),
        }
    }

    #[cold]
    #[inline(never)]
    fn leave_mesh_direct_cold(&mut self, list: &HostList) {
        list.leave_mesh_pipeline();
        self.host_pipeline = 0;
    }

    #[cold]
    #[inline(never)]
    fn maybe_run_ambient_cold(&mut self, list: &HostList, p: &HostPipeline) {
        if let Some(role) = p.stages.first().and_then(|s| s.shader.ambient)
            && ambient_indirect_eligible(true, role, crate::ambient::on(), crate::ambient::alpha_on())
            && self.ambient(list, p, role)
        {
            self.host_compute_lost();
        }
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn execute_indirect_slow_cold(
        &mut self,
        list: &HostList,
        kind: u32,
        max: u32,
        bounded_raw: *mut std::ffi::c_void,
        at: u64,
        signature_raw: *mut std::ffi::c_void,
        counter_raw: Option<(*mut std::ffi::c_void, u64)>,
        parts: Option<((u32, u32), *mut std::ffi::c_void, u32)>,
        nat: crate::native::Indirect,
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
                if kind == MESH {
                    unsafe { list.list7.DispatchMesh(1, 1, 1) };
                    return true;
                }
            }
            unsafe {
                let Some(bounded) = ID3D12Resource::from_raw_borrowed(&bounded_raw) else {
                    return false;
                };
                if let Some(((param, dword), part_sig_raw, n_parts)) = parts {
                    let Some(part_sig) = ID3D12CommandSignature::from_raw_borrowed(&part_sig_raw) else {
                        return false;
                    };
                    for part in 0..n_parts {
                        list.list.SetComputeRoot32BitConstant(param, part * crate::indirect::PART, dword);
                        let at = at + u64::from(part) * crate::indirect::PART_BYTES;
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
                    list.list.ExecuteIndirect(
                        signature,
                        max,
                        bounded,
                        at,
                        counter_res,
                        counter_raw.map_or(0, |(_, off)| off),
                    )
                }
                true
            }
        };
        match nat {
            crate::native::Indirect::No => exec(),
            crate::native::Indirect::Run { i, pso } => {
                unsafe { list.list.SetPipelineState(&pso) };
                if !exec() {
                    return false;
                }
                self.host_pipeline = pso.as_raw() as usize;
                list.keep(&pso);
                crate::native::ran_native(i);
                true
            }
            crate::native::Indirect::Check { i, pso, param, dword, word, number, scratch } => {
                if !exec() {
                    return false;
                }
                let barrier = [D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    ..Default::default()
                }];
                unsafe {
                    list.list.ResourceBarrier(&barrier);
                    list.list.SetComputeRoot32BitConstant(param, word, dword);
                    list.list.SetPipelineState(&pso);
                }
                if !exec() {
                    return false;
                }
                self.host_pipeline = pso.as_raw() as usize;
                self.sent.forget(true, param);
                list.keep(&pso);
                list.keep(&scratch);
                crate::native::checked(i, number, 0);
                true
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn try_mdei_append_indirect(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        mdei_eligible: bool,
        allow_inline: bool,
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
    ) -> Option<IndirectOutcome> {
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        let base_ok = mdei_eligible
            && !self.mdei_run.direct
            && self.mdei_run.draws.len() < MDEI_MAX_BATCH
            && self.mdei_run.list_id == cur_list_id
            && self.mdei_run.part == self.part
            && self.mdei_run.indirect_epoch == cur_ind_epoch
            && self.mdei_run.kind == exec_kind
            && self.mdei_run.stride == exec_stride
            && self.mdei_run.pso_raw == pso_raw_cur
            && self.mdei_run.root_raw == root_raw_cur
            && self.host_heaps == self.heaps
            && self.host_pipeline == pso_raw_cur
            && self.host_roots[bind_idx] == root_raw_cur
            && list.peek_pass_state() == crate::host::PASS_STATE_NONE
            && (is_compute || self.ff_dirty == 0);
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
                        && (!hazard_now || allow_inline))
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
                            self.mdei_run.inline_gather |= hazard_now;
                            self.mdei_run.push_captured_draw(src_buf_idx, at, [0; 5], cap, &in_cap);
                            if !used_fast {
                                self.mdei_table_dirty_mask[bind_idx] = 0;
                            }
                            if !is_compute {
                                if inputs_standing {
                                    self.mdei_note_standing_inputs(list, p.slots, exec_kind == INDEXED);
                                } else if crate::rt::omm::is_capture_active() {
                                    self.capture_omm_source_cold(p);
                                }
                                self.targets_used(list);
                            }
                            if is_compute
                                && let Some(trace) = crate::rrspec::trace_of(p)
                            {
                                crate::rrspec::traced(trace, &self.table_views(p, true));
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
        self.flush_mdei(list);
        None
    }

    #[cfg(not(feature = "diagnostics"))]
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn prepare_indirect_draw(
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
            (crate::descriptor::stage::seq(), crate::bufobj::opened())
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
    }

    /// True if vertex & index buffers currently bound on `list` still match
    /// `slots` and `indexed` with no refreshes or `set_vertex_buffers`/`set_index_buffer`
    /// invalidations since Draw #0.
    #[inline]
    fn inputs_still_standing(&self, list: &HostList, slots: u32, indexed: bool) -> bool {
        if slots == 0 && !indexed {
            return true;
        }
        let at = (list.refresh_key(), crate::descriptor::stage::seq(), crate::frame::current());
        let vertex_stands = slots == 0 || self.input_vertex == Some((at.0, at.1, at.2, slots));
        let index_stands = !indexed || self.input_index == Some((at.0, at.1, at.2, 0));
        vertex_stands && index_stands
    }

    #[inline]
    fn mdei_note_standing_inputs(&self, list: &HostList, slots: u32, indexed: bool) {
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
    fn capture_mdei_inputs(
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
    fn snapshot_mdei_fast_append(&mut self, list: &HostList, p: &HostPipeline, compute: bool) {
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
            if crate::cardzones::active()
                || (compute && crate::pipeline::spec::mode() != crate::pipeline::spec::Mode::Off)
            {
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
                        let key = (address, size, d.end | if cbv { DIRECT_CBV_KEY } else { 0 });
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
            self.mdei_run.seq = crate::descriptor::stage::seq();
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
    fn try_mdei_fast_capture(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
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
                || crate::descriptor::stage::seq() != self.mdei_run.seq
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
            self.sent.begin_mdei_capture();
            if !consts_changed && !views_changed && self.mdei_run.all_srvs_cached {
                self.sent.end_mdei_capture();
                return true;
            }
            let list_id = list.id();
            let mut srv_epochs = Some((self.mdei_run.seq, self.mdei_run.opened));
            for stage in &p.stages {
                if (consts_changed || views_changed)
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
                            _ => {}
                        }
                    }
                    // Capture mode is active: diff directly into `mdei_capture` without
                    // bouncing through `Sent::constants` -> `Sent::constants_slow`.
                    self.sent.capture_constants(compute, param, &stack_buf[..dwords_usize]);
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
    fn try_direct_mdei(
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
                && self.ff_dirty == 0;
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
            let writes_uav = !precise_gfx_uav_stage() || p.any_uav_writes;
            if p.any_stores {
                list.bump_indirect_epoch();
                list.note_prior_gpu_write();
                self.clear_rect_indirect_cache();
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
        if !self.mdei_run.active {
            return;
        }
        self.flush_mdei_cold(list);
    }

    #[inline]
    fn finish_mdei_flush(&mut self, list: &HostList, kind: u32, compute: bool, writes_uav: bool) {
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        if compute {
            list.note_prior_indirect_hazard();
        } else if writes_uav {
            list.note_prior_gpu_write();
        }
        if self.has_rect_indirect_cache && (matches!(kind, DISPATCH | MESH) || writes_uav) {
            list.bump_indirect_epoch();
            self.clear_rect_indirect_cache();
        }
        self.mdei_run.clear_for_reuse();
    }

    #[inline(never)]
    fn flush_mdei_cold(&mut self, list: &HostList) {
        self.mdei_run.active = false;
        let n = self.mdei_run.draws.len();
        if n == 0 {
            self.mdei_run.clear_for_reuse();
            return;
        }
        if list.id() != self.mdei_run.list_id {
            once!("mdei: flush called on mismatched HostList; dropping stale run");
            self.mdei_run.clear_for_reuse();
            return;
        }
        let direct = self.mdei_run.direct;
        let inline_gather = self.mdei_run.inline_gather;
        let compute = self.mdei_run.compute;
        let kind = self.mdei_run.kind;
        let writes_uav = self.mdei_run.writes_uav;
        let plain_sig_raw = self.mdei_run.plain_sig_raw as *mut std::ffi::c_void;

        if compute {
            crate::barriers::loom_dispatch(list);
            list.note_compute_work();
        } else {
            crate::barriers::loom_work(list);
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
                let src_raw = self.mdei_run.buf_raws[usize::from(d0.src_buf_idx)] as *mut std::ffi::c_void;
                // SAFETY: open list, immortal plain signature, live source buffer held by `list.hold_copy` / `rect_indirect_cache`.
                unsafe {
                    if infinite_gpu_sim() == InfiniteGpuSim::Tiny && kind == 2 {
                        list.list.Dispatch(1, 1, 1);
                    } else if infinite_gpu_sim() == InfiniteGpuSim::Tiny && kind == 10 {
                        list.list7.DispatchMesh(1, 1, 1);
                    } else if let (Some(sig), Some(src_buf)) = (
                        ID3D12CommandSignature::from_raw_borrowed(&plain_sig_raw),
                        ID3D12Resource::from_raw_borrowed(&src_raw),
                    ) {
                        list.list.ExecuteIndirect(sig, 1, src_buf, d0.src_at, None, 0);
                    }
                }
            }
            self.finish_mdei_flush(list, kind, compute, writes_uav);
            return;
        }

        let min_run = if direct {
            crate::indirect::mdei_direct_min_run()
        } else if inline_gather {
            if compute {
                crate::indirect::mdei_inline_compute_min_run()
            } else {
                crate::indirect::mdei_inline_min_run()
            }
        } else {
            crate::indirect::mdei_min_run()
        };
        if n >= min_run && self.try_emit_mdei_batch(list, kind, compute, direct) {
            self.finish_mdei_flush(list, kind, compute, writes_uav);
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
                            list.list.ExecuteIndirect(sig, 1, src_buf, d.src_at, None, 0);
                        }
                    }
                }
            }
        }
        if union_vbv_len > 0 {
            self.input_vertex = None;
        }
        if union_has_ibv {
            self.input_index = None;
        }
        self.invalidate_last_draw();
        self.finish_mdei_flush(list, kind, compute, writes_uav);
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
    fn try_emit_mdei_batch(&mut self, list: &HostList, kind: u32, compute: bool, direct: bool) -> bool {
        let n = self.mdei_run.draws.len();
        let inline_gather = !direct && self.mdei_run.inline_gather;
        let root_raw_ptr = self.mdei_run.root_raw as *mut std::ffi::c_void;
        // SAFETY: `p.root` stays alive for all in-flight lists via `host::retire`.
        let Some(root_sig) = (unsafe { ID3D12RootSignature::from_raw_borrowed(&root_raw_ptr) }) else {
            return false;
        };
        let pso_raw_ptr = self.mdei_run.pso_raw as *mut std::ffi::c_void;
        // Resolve `orig_pso` up front for `inline_gather` so failure never leaves half-recorded state.
        let orig_pso = if inline_gather {
            let Some(p) = (unsafe { ID3D12PipelineState::from_raw_borrowed(&pso_raw_ptr) }) else {
                return false;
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
            return false;
        }
        let has_ibv = self.mdei_run.union_has_ibv;
        let (vbv_slots, vbv_count) = unpack_mdei_vbv_mask(self.mdei_run.union_vbv_mask);
        if (has_ibv || vbv_count > 0) && !matches!(kind, 0 | 1) {
            return false;
        }
        let (desc_params, desc_count) =
            unpack_mdei_mask::<{ crate::indirect::MDEI_MAX_DESCS }>(self.mdei_run.union_desc_mask);
        let mut desc_kinds = [crate::indirect::MDEI_DESC_SRV; crate::indirect::MDEI_MAX_DESCS];
        let mut base_descs = [0u64; crate::indirect::MDEI_MAX_DESCS];
        for di in 0..usize::from(desc_count) {
            let Some((dk, v)) = self.sent.baseline_desc(compute, desc_params[di]) else {
                return false;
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
                return false;
            }
            let Some(base) = self.sent.baseline_const_words(compute, const_params[ci]) else {
                return false;
            };
            if usize::from(const_max_e[ci]) > base.len() {
                return false;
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
                        return false;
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
            return false;
        };
        // SAFETY: immortal TLS/global cached command signature.
        let Some(mdei_sig) = (unsafe { ID3D12CommandSignature::from_raw_borrowed(&mdei_sig_raw) }) else {
            return false;
        };

        let stride_dw = key.stride_dwords();
        let prefix_dw = key.prefix_dwords();
        let args_dw = key.args_dwords();
        let Some(total_bytes) = u64::from(key.byte_stride()).checked_mul(n as u64) else {
            return false;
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
                return false;
            };
            (upload_buf, upload_off)
        } else if inline_gather {
            let Some((dst_buf, dst_off)) = crate::indirect::mdei_alloc_dst(total_bytes, align) else {
                return false;
            };
            if !dst_off.is_multiple_of(4) || dst_off.saturating_add(total_bytes) > u64::from(u32::MAX) {
                return false;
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
                return false;
            };
            let is_compute_queue = list.alloc_kind() == crate::allocators::COMPUTE;
            if !crate::indirect::record_mdei_gather_inline(
                &list.list,
                &list.list7,
                is_compute_queue,
                &self.mdei_run.buf_raws,
                dst_buf,
                upload_gpu,
                &self.mdei_run.inline_src_groups,
            ) {
                return false;
            }
            // Restore title PSO (and Compute Root Signature + args on compute batches) right before ExecuteIndirect.
            let pso = orig_pso.expect("resolved orig_pso for inline_gather");
            // SAFETY: open list; `root_sig`/`pso` are immortal; `self.sent` holds Draw #0's exact baseline.
            unsafe {
                if compute {
                    list.list.SetComputeRootSignature(root_sig);
                    list.list.SetPipelineState(pso);
                    self.sent.rebind_all_compute(list);
                    self.host_roots[1] = self.mdei_run.root_raw;
                    self.host_pipeline = self.mdei_run.pso_raw;
                } else {
                    list.list.SetPipelineState(pso);
                    self.host_pipeline = self.mdei_run.pso_raw;
                    self.host_roots[1] = 0;
                    self.sent.begin(true);
                }
            }
            list.note_compute_stage();
            list.mark_gpu_clamp_work();
            (dst_buf, dst_off)
        } else {
            let Some((dst_buf, dst_off)) = crate::indirect::mdei_alloc_dst(total_bytes, align) else {
                return false;
            };
            if dst_off.saturating_add(total_bytes) > u64::from(u32::MAX) {
                return false;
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
                return false;
            }
            (dst_buf, dst_off)
        };

        // 4. Emit ONE batched `ExecuteIndirect(N)` on `list.list`.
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
                list.list
                    .ExecuteIndirect(mdei_sig, n as u32, exec_buf, exec_off, None, 0);
            }
        }

        // 5. D3D12 spec: root arguments and IA buffers modified by `ExecuteIndirect` are
        //    UNDEFINED afterwards — invalidate every modified root param & VBV/IBV cache!
        for di in 0..usize::from(desc_count) {
            self.sent.forget(compute, u32::from(desc_params[di]));
        }
        for ci in 0..usize::from(const_count) {
            self.sent.forget(compute, u32::from(const_params[ci]));
        }
        if vbv_count > 0 {
            self.input_vertex = None;
        }
        if has_ibv {
            self.input_index = None;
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
        true
    }
}

/// The thread groups that hold `threads` threads in each dimension of a
/// compute pipeline's program: each count divided by the console program's
/// group size, rounded up. The host starts every lane of the last group.
fn groups_of(p: &HostPipeline, threads: [u32; 3]) -> [u32; 3] {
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
static BASED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
#[cfg(feature = "diagnostics")]
static SPLIT_BY: std::sync::Mutex<Option<std::collections::HashMap<String, u64>>> = std::sync::Mutex::new(None);

/// Diagnostics: an indirect dispatch of a program with a group base,
/// executed as made by its count's bound (`exempt`), or split (`split`,
/// its pipeline).
#[cfg(feature = "diagnostics")]
fn note_based(exempt: Option<crate::indirect::Bound>, split: Option<&crate::pipeline::host::HostPipeline>) {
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
fn split_report(frames: f64) {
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
fn group_base(p: &crate::pipeline::host::HostPipeline) -> Option<(u32, u32)> {
    p.group_base
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once.
/// Returns the raw COM pointer of the cached `ID3D12CommandSignature` for
/// `(kind, stride)` owned by this thread's TLS cache (never removed while the
/// thread lives), avoiding cross-core COM `AddRef`/`Release` atomic traffic on
/// every `ExecuteIndirect`.
fn host_signature_raw(kind: u32, stride: u32) -> Option<*mut std::ffi::c_void> {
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
/// Format of the typed buffer view at a half place (`dword` of table `table`) for `crate::native`.
fn half_place_format(
    heap: &crate::descriptor::Heap,
    live: &crate::descriptor::stage::Live,
    table: u64,
    dword: u32,
) -> Option<u32> {
    let handle = table + u64::from(dword / 8) * 32;
    heap.index(handle)?;
    let view = if let Some(r) = crate::descriptor::staged_record(handle)
        && let Some(taken) = crate::descriptor::stage::find(&r, live)
    {
        Some(taken.view().clone())
    } else {
        crate::descriptor::view(handle)
    };
    crate::halves::buffer_format(view.as_ref()?)
}

fn half_twins_into(
    heap: &crate::descriptor::Heap,
    live: &crate::descriptor::stage::Live,
    table: u64,
    halves: &[u32],
    twins: &mut Vec<(u32, View, View)>,
) {
    for &dword in halves {
        let k = dword / 8;
        let handle = table + u64::from(k) * 32;
        // (An entry past the heap's end has no record: the list names the null slot.)
        let view = if heap.index(handle).is_none() {
            None
        } else if let Some(r) = crate::descriptor::staged_record(handle)
            && let Some(taken) = crate::descriptor::stage::find(&r, live)
        {
            Some(taken.view().clone())
        } else {
            crate::descriptor::view(handle)
        };
        if let Some(twin) = crate::halves::looked(view.as_ref())
            && let Some(view) = view
            && !twins.iter().any(|w: &(u32, View, View)| w.0 == k)
        {
            twins.push((k, view, twin));
        }
    }
}

/// The kind a list's entry is made readable as: its class in the table's
/// layout ([`Built::entries`]).
fn entry_kind(entry: u32) -> ResourceType {
    match entry >> crate::tablefill::CLASS_SHIFT & 3 {
        crate::tablefill::SRV => ResourceType::Srv,
        crate::tablefill::UAV => ResourceType::Uav,
        _ => ResourceType::Cbv,
    }
}

/// The word of the table entry at `handle` if its record carries bytes of
/// the fed heap (`crate::descriptor::stage::carried_bytes`): their place in
/// the heap view (`larp_shader::emit::BYTES_IN_HEAP`), and the list's
/// read of them noted, as for a table's constants ([`table_constants`]):
/// they are complete before the list is closed, and its submission goes
/// behind their copies. No view is made and nothing is held; the word
/// stands while the list does. None for any other record, and for bytes the
/// heap view does not show on 16 bytes (or with no heap view): that entry
/// is a view like any other.
#[inline]
fn hold_fed_list(
    list: &HostList,
    fed_held_list: &mut u64,
    fed: &std::sync::Arc<crate::shadow::Shadow>,
    address: u64,
    len: u64,
    who: Who,
) {
    #[cfg(not(feature = "diagnostics"))]
    {
        let id = list.id();
        if *fed_held_list == id {
            return;
        }
        fed.refresh(list, address, len, Ask::sized(who, len));
        *fed_held_list = id;
    }
    #[cfg(feature = "diagnostics")]
    {
        let _ = fed_held_list;
        fed.refresh(list, address, len, Ask::sized(who, len));
    }
}

#[cfg(feature = "diagnostics")]
fn bytes_word(
    list: &HostList,
    host: &crate::descriptor::host::HostHeap,
    handle: u64,
    kind: ResourceType,
) -> Option<u32> {
    let r = crate::descriptor::staged_record(handle)?;
    let mut dummy = 0u64;
    let ctx = crate::descriptor::stage::StageLookupCtx::capture([0; 3]);
    bytes_word_from_range_ctx(
        list,
        list.id(),
        host,
        None,
        ctx.placed_active,
        &mut dummy,
        &r,
        kind,
    )
}

#[cold]
#[inline(never)]
fn bytes_word_hold_slow(
    list: &HostList,
    fed_held_list: &mut u64,
    at: u64,
    len: u32,
    units: u32,
) -> Option<u32> {
    let copy = crate::heapfeed::copy_holding(at, u64::from(len))?;
    hold_fed_list(list, fed_held_list, copy, at, u64::from(len), Who::TableSrv);
    Some(larp_shader::emit::BYTES_IN_HEAP | units)
}

#[inline(always)]
fn bytes_word_from_range_ctx(
    list: &HostList,
    _list_id: u64,
    host: &crate::descriptor::host::HostHeap,
    hv_range: Option<(u64, u64)>,
    placed_active: bool,
    fed_held_list: &mut u64,
    r: &crate::descriptor::Record,
    kind: ResourceType,
) -> Option<u32> {
    if !crate::descriptor::stage::is_carried_bytes(&r.carried) {
        return None;
    }
    let (at, len) = crate::descriptor::stage::carried_bytes_with_placed(r, placed_active)?;
    let srv = kind == ResourceType::Srv;
    let units = if let Some((start, end)) = hv_range {
        if at >= start && at + u64::from(len) <= end {
            let rel = at - start;
            if srv {
                crate::descriptor::host::HostHeap::placed_units(rel)?
            } else if rel.is_multiple_of(16) {
                (rel / 16) as u32
            } else {
                return None;
            }
        } else {
            return None;
        }
    } else if srv {
        host.heap_bytes(at, len)?
    } else {
        host.heap_view(at, len)?
    };
    #[cfg(not(feature = "diagnostics"))]
    if *fed_held_list == _list_id {
        return Some(larp_shader::emit::BYTES_IN_HEAP | units);
    }
    bytes_word_hold_slow(list, fed_held_list, at, len, units)
}

/// A list's entry (its index and class) with what a walk found: what its
/// word is ([`Own`]), whether its work is owed again ([`OWED`]), how long
/// the work done stands ([`Lasts`]), and precomputed carry/bytes flags.
#[inline(always)]
fn walked(entry: u32, found: &Entry, is_bytes: bool, packed_shift: bool) -> u32 {
    let carries = matches!(found.own, Own::None)
        || (matches!(found.own, Own::Place)
            && (is_bytes || (found.word & larp_shader::emit::CONSTANTS_IN_HEAP) != 0));
    entry
        & !(3 << OWN_SHIFT
            | OWED
            | 3 << LASTS_SHIFT
            | ENTRY_CARRIABLE
            | ENTRY_BYTES
            | UNBUILT
            | ENTRY_PACKED_SHIFT
            | ENTRY_LIST_DYNAMIC)
        | (found.own as u32) << OWN_SHIFT
        | if found.owed { OWED } else { 0 }
        | (found.lasts as u32) << LASTS_SHIFT
        | if carries { ENTRY_CARRIABLE } else { 0 }
        | if is_bytes { ENTRY_BYTES } else { 0 }
        | if packed_shift { ENTRY_PACKED_SHIFT } else { 0 }
        | if found.list_dynamic { ENTRY_LIST_DYNAMIC } else { 0 }
}

impl Built {
    /// Whether the entry at slot `k` of the table is owed.
    fn owes(&self, k: u32) -> bool {
        self.owing.get(k as usize / 64).is_some_and(|w| w & 1 << (k % 64) != 0)
    }
}

/// How long the work of `readable`'s answer stands; with none, it is owed
/// at every read.
fn lasts_of(steady: Option<Steady>) -> Lasts {
    steady.map_or(Lasts::Counts, Steady::lasts)
}

/// What a depth view does with its texture: `DEPTH_READ` if the view
/// writes no plane the format has (the title's read-only flags, with
/// which the host view is made), else `DEPTH_WRITE`
/// (`State::targets_used` notes each).
fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

/// `staged`: the staged view the list took for `view`. What its making
/// resolved is used in place of resolving the view again: a buffer view's
/// copy (`crate::descriptor::stage`'s `Answer`), and what a use of a texture
/// view finds it to be (`crate::descriptor::host::TextureUse`: the view a
/// placed one stands for, the host copy, a cast, an alias). What is left
/// here is the list's and the command's: the note of the use, an alias's
/// copy, the cast's read or write, the twin's hold. Returns what a later use
/// of the view in the same list needs ([`Steady`]); none: all of this again.
///
/// A buffer view's copy whose card buffer is the layer's
/// (`Shadow::only_held`: the fed heap, pieces, memory the GPU owns, a
/// buffer object's copy) needs of the list only that it hold the copy
/// (`Shadow::owned_use`), so the answer stands while the list does; of a
/// buffer object's copy, until a write lock on an object opens (the use
/// under an open lock is noted, `crate::bufobj::opened`). Any other copy
/// gets its refresh step, which stands until the list's refreshes are
/// emptied. Shaders' writes through a copy whose writes do not stay are
/// declared at every use.
#[inline(always)]
fn stage_ctx_for(
    cache: &mut Option<crate::descriptor::stage::StageLookupCtx>,
    moved: [u64; 3],
) -> crate::descriptor::stage::StageLookupCtx {
    if let Some(c) = cache.as_mut() {
        c.refresh_if_moved(moved);
        *c
    } else {
        let c = crate::descriptor::stage::StageLookupCtx::capture(moved);
        *cache = Some(c);
        c
    }
}

#[cold]
#[inline(never)]
fn prewarm_quad_cold(pipeline: This) {
    crate::pipeline::prewarm_quad(pipeline);
}

#[cold]
#[inline(never)]
fn check_stage_rt_guards_cold(
    list: &HostList,
    stage: &crate::pipeline::host::Stage,
    plan: &crate::pipeline::host::Plan,
) -> bool {
    if stage.walks_listed {
        crate::rt::walks_bound(&stage.shader.hash);
    }
    if stage.heap_structures && !crate::rt::heap_structures(list, &stage.shader.hash) {
        return false;
    }
    if plan.memory && !plan.structures {
        crate::rt::walks_unbuilt(&stage.shader.hash);
        if crate::rt::drop_unbuilt_walks() {
            return false;
        }
    }
    true
}

#[cold]
#[inline(never)]
fn stage_is_idle_elided_cold(
    stage: &crate::pipeline::host::Stage,
    plan: &crate::pipeline::host::Plan,
) -> bool {
    let user_data_dwords = stage.user_data.map_or(0, |(_, d)| d as usize);
    let root_views = stage.root_cbvs.len()
        + stage.root_srvs.len()
        + stage.root_uavs.len()
        + usize::from(stage.tables_param.is_some())
        + usize::from(stage.strides_param.is_some())
        + usize::from(stage.shifts_param.is_some())
        + usize::from(plan.memory)
        + usize::from(stage.layer_constants.is_some())
        + usize::from(stage.layer_constants_cbv.is_some());
    let tables = usize::from(plan.lists) + plan.table_used.len();
    crate::w4::stand_idle_elide(user_data_dwords, root_views, tables, 0)
}

#[cold]
#[inline(never)]
fn warn_missing_view_heap_cold() {
    once!("draw: dropped, a stage reads its tables through lists without a bound view heap");
}

#[cold]
#[inline(never)]
fn replay_heap_gathers_cold(list: &HostList, host_ptr: usize) {
    let gathers = {
        let kept = HEAP_PICKS.lock().unwrap_or_else(|e| e.into_inner());
        kept.as_ref().and_then(|m| m.get(&host_ptr)).map(|p| p.gathers.clone())
    };
    if let Some(gathers) = gathers {
        for shadow in gathers.iter() {
            let (at, len) = shadow.span();
            shadow.refresh(list, at, len, Ask::sized(Who::HeapViews, len));
        }
    }
}

#[cold]
#[inline(never)]
fn emit_viewports_halved_cold(list: &HostList, vps: &[D3D12_VIEWPORT]) {
    let mut halved = [D3D12_VIEWPORT::default(); 16];
    let n = vps.len().min(halved.len());
    for (dst, src) in halved[..n].iter_mut().zip(&vps[..n]) {
        *dst = crate::ui_half::viewport(src);
    }
    crate::draw::viewports(list, &halved[..n]);
}

#[cold]
#[inline(never)]
fn emit_scissors_halved_cold(list: &HostList, rects: &[RECT]) {
    let mut halved = [RECT::default(); 16];
    let n = rects.len().min(halved.len());
    for (dst, src) in halved[..n].iter_mut().zip(&rects[..n]) {
        *dst = crate::ui_half::scissor(src);
    }
    crate::draw::scissors(list, &halved[..n]);
}

#[cold]
#[inline(never)]
fn classify_indirect_rects_cold(p: &HostPipeline, kind: u32) -> (bool, bool) {
    const DRAW: u32 = 0;
    const INDEXED: u32 = 1;
    let rect_mode = p.rects;
    let expand_rects =
        rect_mode == crate::pipeline::host::RectMode::ExpandTriangles && matches!(kind, DRAW | INDEXED);
    let made_rects = rect_mode == crate::pipeline::host::RectMode::None
        && kind == DRAW
        && !p.inputs.iter().any(|e| !e.per_instance);
    if made_rects {
        once!("rectangles: indirect ones without vertex inputs drawn as their first triangle");
    }
    (expand_rects, made_rects)
}

#[cold]
#[inline(never)]
fn resolve_indirect_parts_cold(
    p: &HostPipeline,
    based: (u32, u32),
) -> (Option<crate::indirect::Bound>, Option<((u32, u32), *mut std::ffi::c_void, u32)>) {
    const DISPATCH: u32 = 2;
    let (exempt, split_n) = p.indirect_bound.resolve_with_parts();
    let parts = if exempt.is_none() {
        host_signature_raw(DISPATCH, crate::indirect::PART_BYTES as u32).map(|sig| (based, sig, split_n))
    } else {
        None
    };
    (exempt, parts)
}

#[cold]
#[inline(never)]
fn readable_buffer_refresh_cold(
    list: &HostList,
    shadow: &std::sync::Arc<crate::shadow::Shadow>,
    address: u64,
    len: u64,
    who: Who,
    declared: bool,
) -> Option<Steady> {
    shadow.refresh(list, address, len, Ask::sized(who, len));
    #[cfg(feature = "diagnostics")]
    {
        use crate::descriptor::host::drawstat;
        drawstat::add(drawstat::BUFFER_REFRESH, 1);
        drawstat::add(drawstat::REFRESHES, 1);
    }
    if !declared && !shadow.gathered() { Some(Steady::Read) } else { None }
}

#[inline(never)]
fn readable_buffer_uav_write(
    list: &HostList,
    shadow: &std::sync::Arc<crate::shadow::Shadow>,
    address: u64,
    len: u64,
    stores: bool,
) {
    if stores {
        shadow.gpu_writes_held(list, address, len);
        if shadow.writes_stay() || shadow.owned() {
            list.note_gpu_write(shadow, address, len);
        }
    } else {
        #[cfg(feature = "diagnostics")]
        {
            crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
            crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
        }
    }
}

#[cold]
#[inline(never)]
fn readable_texture_alias_cold(list: &HostList, this: This) -> bool {
    crate::resource::alias_of(this).is_some_and(|source| crate::texture::alias(list, this, source))
}

#[cold]
#[inline(never)]
fn readable_texture_twin_wrote_cold(
    list: &HostList,
    copy: &std::sync::Arc<crate::resource::HostTexture>,
    twin: &std::sync::Arc<crate::resource::Twin>,
    desc: Option<&[u32; 10]>,
) {
    list.holds_twin(twin);
    list.twin_wrote(copy, crate::resource::twin_view_planes(twin, desc));
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn readable_buffer(
    list: &HostList,
    kind: ResourceType,
    shadow: &std::sync::Arc<crate::shadow::Shadow>,
    address: u64,
    len: u64,
    stores: bool,
    fed_held_list: &mut u64,
) -> Option<Steady> {
    #[cfg(feature = "diagnostics")]
    use crate::descriptor::host::drawstat;
    #[cfg(feature = "diagnostics")]
    let _ = fed_held_list;
    let who = match kind {
        ResourceType::Srv => Who::TableSrv,
        ResourceType::Uav => Who::TableUav,
        ResourceType::Cbv => Who::TableCbv,
        _ => Who::TableOther,
    };
    let declared = kind == ResourceType::Uav && !shadow.writes_stay();
    let steady = if shadow.only_held() {
        let _first = shadow.owned_use(list, address, len, Ask::sized(who, len));
        #[cfg(not(feature = "diagnostics"))]
        if shadow.fed() {
            let lid = list.id();
            if *fed_held_list != lid {
                *fed_held_list = lid;
            }
        }
        let s = match (shadow.uploaded(), declared) {
            (_, true) => None,
            (true, false) => Some(Steady::Object),
            (false, false) => Some(Steady::Held { writes: shadow.writes_stay() }),
        };
        #[cfg(feature = "diagnostics")]
        {
            drawstat::add(drawstat::BUFFER_OWNED, 1);
            drawstat::add(if _first { drawstat::OWNED_FIRST } else { drawstat::OWNED_AGAIN }, 1);
            drawstat::add(drawstat::OWNED_OBJECT, u64::from(matches!(s, Some(Steady::Object))));
        }
        s
    } else {
        readable_buffer_refresh_cold(list, shadow, address, len, who, declared)
    };
    #[cfg(feature = "diagnostics")]
    drawstat::add(drawstat::UNORDERED_DECLARED, u64::from(declared));
    if kind == ResourceType::Uav {
        readable_buffer_uav_write(list, shadow, address, len, stores);
    }
    steady
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn readable_texture_side(
    list: &HostList,
    kind: ResourceType,
    view: &View,
    cast: bool,
    copy: Option<&std::sync::Arc<crate::resource::HostTexture>>,
    twin: Option<&std::sync::Arc<crate::resource::Twin>>,
    alias: bool,
    placed_is_some: bool,
    kept_is_some: bool,
    cast_dirty: &mut bool,
    cast_use: &mut CastUse,
) -> Option<Steady> {
    #[cfg(feature = "diagnostics")]
    use crate::descriptor::host::drawstat;
    const UNORDERED_ACCESS: u32 = 0x8;
    let mut steady = None;
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::TEXTURE, 1);
            let this = *resource as This;
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::TEXTURE_RESOLVED, u64::from(copy.is_some()));
            // Acquire the live render-target alias owner dynamically under the
            // address index so the command list pins its host resources (`W9C-6`).
            let aliased = alias && readable_texture_alias_cold(list, this);
            #[cfg(feature = "diagnostics")]
            if !aliased
                && let Some(copy) = copy
                && copy.title_written()
            {
                crate::texture::used(this);
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = aliased;
            if let Some(copy) = copy {
                #[cfg(feature = "diagnostics")]
                let written_here = cast && {
                    *cast_dirty = true;
                    cast_use.read(*resource)
                };
                #[cfg(not(feature = "diagnostics"))]
                let written_here = cast && *cast_dirty && cast_use.read(*resource);
                if !written_here {
                    const SHADER_READ: u32 = 0x40 | 0x80;
                    list.uses(this, copy, SHADER_READ);
                }
                const RT_DS_UAV: u32 = 0x1 | 0x2 | 0x8;
                if !alias
                    && !cast
                    && (!placed_is_some || (copy.flags() & RT_DS_UAV == 0 && copy.rest().is_none()))
                {
                    steady = Some(Steady::Texture);
                }
            } else if !alias && kept_is_some {
                steady = Some(Steady::ListTexture);
            }
            #[cfg(feature = "diagnostics")]
            if let Some(copy) = copy {
                // SAFETY: a live resource.
                let d = unsafe { copy.texture.GetDesc() };
                crate::skinstat::read(*resource as usize, &d);
                if d.Flags.0 & 7 == 0 {
                    tracing::trace!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "texture read: a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, desc), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::TEXTURE_UNORDERED, 1);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            #[cfg(feature = "diagnostics")]
            if let Some(copy) = copy {
                drawstat::add(drawstat::TEXTURE_RESOLVED, 1);
                // SAFETY: a live resource.
                let d = unsafe { copy.texture.GetDesc() };
                crate::skinstat::written(*resource as usize, &d);
            }
            if let Some(copy) = copy {
                list.uses(*resource as This, copy, UNORDERED_ACCESS);
                match twin {
                    Some(twin) => readable_texture_twin_wrote_cold(list, copy, twin, desc.as_ref()),
                    None => {
                        *cast_dirty = true;
                        cast_use.wrote(*resource);
                    }
                }
            }
        }
        (View::Placed(false, resource, _), ResourceType::Srv)
            if resource[0] != 1 && !placed_is_some && kept_is_some =>
        {
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::OTHER, 1);
            steady = Some(Steady::ListTexture);
        }
        _ => {
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::OTHER, 1);
        }
    }
    steady
}

#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn readable_unstaged(
    list: &HostList,
    kind: ResourceType,
    view: &View,
    stores: bool,
    cast_dirty: &mut bool,
    cast_use: &mut CastUse,
    fed_held_list: &mut u64,
) -> Option<Steady> {
    #[cfg(feature = "diagnostics")]
    use crate::descriptor::host::drawstat;
    if crate::descriptor::stage::of_nothing(view) {
        #[cfg(feature = "diagnostics")]
        drawstat::add(drawstat::OTHER, 1);
        return Some(Steady::Any);
    }
    let fresh_placed = crate::descriptor::host::placed_texture(view);
    let placed_is_some = fresh_placed.is_some();
    let view = fresh_placed.as_ref().unwrap_or(view);
    #[cfg(feature = "diagnostics")]
    if crate::descriptor::host::buffer_range(view).is_some_and(|r| r.1 > 0) {
        drawstat::add(drawstat::FINDS + Asker::TableView as usize, 1);
    }
    if let Some((copy, address, len)) = crate::descriptor::host::buffer_copy(view) {
        return readable_buffer(list, kind, &copy, address, len, stores, fed_held_list);
    }
    #[cfg(feature = "diagnostics")]
    if view.is_buffer() {
        drawstat::add(drawstat::BUFFER_NONE, 1);
        return None;
    }
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            let this = *resource as This;
            let alias = crate::resource::made_for_views(this);
            let cast = placed_is_some && !alias;
            let copy = crate::resource::host_side_ref(this).map(|(copy, _)| copy);
            return readable_texture_side(
                list,
                kind,
                view,
                cast,
                copy,
                None,
                alias,
                placed_is_some,
                false,
                cast_dirty,
                cast_use,
            );
        }
        (View::Unordered(resource, ..), ResourceType::Uav) => {
            let (copy, twin) = match crate::resource::host_side_ref(*resource as This) {
                Some((copy, twin)) => (Some(copy), twin.as_ref()),
                None => (None, None),
            };
            return readable_texture_side(
                list,
                kind,
                view,
                false,
                copy,
                twin,
                false,
                placed_is_some,
                false,
                cast_dirty,
                cast_use,
            );
        }
        _ => {}
    }
    #[cfg(feature = "diagnostics")]
    drawstat::add(drawstat::OTHER, 1);
    None
}

#[allow(clippy::too_many_arguments)]
fn readable(
    list: &HostList,
    kind: ResourceType,
    view: &View,
    staged: Option<&crate::descriptor::stage::Taken>,
    stores: bool,
    cast_dirty: &mut bool,
    cast_use: &mut CastUse,
    fed_held_list: &mut u64,
) -> Option<Steady> {
    #[cfg(feature = "diagnostics")]
    use crate::descriptor::host::drawstat;
    #[cfg(feature = "diagnostics")]
    let _timed = drawstat::span(drawstat::READABLE, drawstat::READABLE_T);
    #[cfg(feature = "diagnostics")]
    crate::texevents::picked(view);
    #[cfg(feature = "diagnostics")]
    if let View::Shader(resource, _) = view
        && crate::descriptor::host::is_texture_view(view)
    {
        crate::texevents::drawn_object(*resource as crate::object::This);
    }
    // Single-branch fused staged resolution: zero `Option<TextureSide>` /
    // `Option<View>` / `Option<(Found, u64, u64)>` Drop locals on the 99.88%
    // hot path (`StagedResolved::Buffer` and kept `StagedResolved::Texture`).
    if let Some(taken) = staged {
        match taken.resolve() {
            crate::descriptor::stage::StagedResolved::Buffer { view: bview, answer: ((shadow, address, len), _stamp, _range) } => {
                #[cfg(feature = "diagnostics")]
                {
                    drawstat::add(drawstat::RESOLVED_STAGED, 1);
                    if crate::perf_flags::diag_checks() {
                        let now = crate::descriptor::host::buffer_copy(bview);
                        resolved_check::compare(
                            Asker::TableView.words(),
                            "the staged view",
                            address,
                            len,
                            _stamp,
                            Some(_range),
                            Some((shadow, address, len)),
                            now.as_ref().map(|(s, a, l)| (&**s, *a, *l)),
                        );
                    }
                }
                #[cfg(not(feature = "diagnostics"))]
                let _ = bview;
                shadow.used_again();
                return readable_buffer(list, kind, shadow, address, len, stores, fed_held_list);
            }
            crate::descriptor::stage::StagedResolved::Texture { view: tview, texture: Some(kept) } => {
                #[cfg(feature = "diagnostics")]
                {
                    use crate::descriptor::host::texture_check;
                    drawstat::add(drawstat::TEXTURE_KEPT, 1);
                    if crate::perf_flags::diag_checks() {
                        texture_check::compare(tview, kept);
                    }
                }
                let placed_is_some = kept.placed.is_some();
                let resolved_view = kept.placed.as_ref().unwrap_or(tview);
                return readable_texture_side(
                    list,
                    kind,
                    resolved_view,
                    kept.side.cast,
                    kept.side.copy.as_ref(),
                    kept.side.twin.as_ref(),
                    kept.side.alias,
                    placed_is_some,
                    true,
                    cast_dirty,
                    cast_use,
                );
            }
            crate::descriptor::stage::StagedResolved::Texture { view: uview, texture: None }
            | crate::descriptor::stage::StagedResolved::Other { view: uview } => {
                return readable_unstaged(list, kind, uview, stores, cast_dirty, cast_use, fed_held_list);
            }
        }
    }
    readable_unstaged(list, kind, view, stores, cast_dirty, cast_use, fed_held_list)
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        // A ray-tracing structure (dimension 11): its location.
        Some(View::Shader(0, Some(d))) if d[1] == 11 => {
            format!("structure at {:#x}", u64::from(d[4]) | u64::from(d[5]) << 32)
        }
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => format!(
                "uav resource {r:#x} buffer {:?}",
                crate::descriptor::host::buffer_range(v)
            ),
        },
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16
                && !crate::regions::owned(*address as usize, 16)
                && crate::texture::committed(*address as *const u8, 16) =>
        {
            // Read through the kernel, not in place.
            let mut bytes = [0u8; 16];
            crate::host::read_into(*address as *const u8, &mut bytes);
            let v: [f32; 4] = std::array::from_fn(|i| f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap_or_default()));
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// What one draw or dispatch does with textures it may also read through
/// a view in another format (`State::cast_use`).
#[derive(Default)]
struct CastUse {
    written: Vec<usize>,
    /// Diagnostics: those read through such a view, and whether one is
    /// both (counted, `crate::formatviews::both_ways`).
    #[cfg(feature = "diagnostics")]
    read: Vec<usize>,
    #[cfg(feature = "diagnostics")]
    both: bool,
}

impl CastUse {
    fn clear(&mut self) {
        self.written.clear();
        #[cfg(feature = "diagnostics")]
        {
            self.read.clear();
            self.both = false;
        }
    }

    /// The command reads `texture` through a view in another format:
    /// whether it moved it to unordered access already.
    fn read(&mut self, texture: usize) -> bool {
        let written = self.written.contains(&texture);
        #[cfg(feature = "diagnostics")]
        {
            self.read.push(texture);
            self.both |= written;
        }
        written
    }

    /// The command moves `texture` to unordered access.
    fn wrote(&mut self, texture: usize) {
        self.written.push(texture);
        #[cfg(feature = "diagnostics")]
        if !self.read.is_empty() && self.read.contains(&texture) {
            self.both = true;
        }
    }
}

/// Synthetic Infinite-GPU / RTX 5090 simulator mode (`LARP_INFINITE_GPU_SIM`).
/// Test-only CPU/submit ceiling instrument (zero overhead when unset).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InfiniteGpuSim {
    Off,
    /// `tiny`: runs 100% of Guest RAGE, BVH/TLAS CPU assembly, `draw: bind`, barriers,
    /// `D3D12Core` + driver encoding, `ExecuteCommandLists`, and `Present`, while clamping
    /// scissor rects to <=64x64, clamping large screen/RT compute dispatches (>64 groups)
    /// to <=2x2x1, and skipping DLSS/FSR upscaler passes (~1 ms GPU time on a 3080 Ti).
    Tiny,
    /// `null_exec`: records & closes all lists identically but skips `ExecuteCommandLists`
    /// on graphics/compute queues (signaling fences immediately) to isolate pure CPU ceiling.
    NullExec,
}

#[inline(always)]
pub fn infinite_gpu_sim() -> InfiniteGpuSim {
    static MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match MODE.load(Ordering::Relaxed) {
        1 => InfiniteGpuSim::Off,
        2 => InfiniteGpuSim::Tiny,
        3 => InfiniteGpuSim::NullExec,
        _ => {
            #[cold]
            #[inline(never)]
            fn init() -> InfiniteGpuSim {
                static ONCE: std::sync::OnceLock<InfiniteGpuSim> = std::sync::OnceLock::new();
                let mode = *ONCE.get_or_init(|| {
                    let raw = std::env::var("LARP_INFINITE_GPU_SIM").unwrap_or_default();
                    let mode = match raw.trim().to_ascii_lowercase().as_str() {
                        "tiny" | "1" | "on" | "true" => InfiniteGpuSim::Tiny,
                        "null_exec" | "nullexec" | "null" => InfiniteGpuSim::NullExec,
                        _ => InfiniteGpuSim::Off,
                    };
                    if mode != InfiniteGpuSim::Off {
                        tracing::warn!(
                            ?mode,
                            "INFINITE-GPU SIMULATOR ACTIVE (LARP_INFINITE_GPU_SIM) — TEST-ONLY CPU CEILING MODE; visuals intentionally clipped"
                        );
                    }
                    mode
                });
                let code = match mode {
                    InfiniteGpuSim::Off => 1,
                    InfiniteGpuSim::Tiny => 2,
                    InfiniteGpuSim::NullExec => 3,
                };
                MODE.store(code, Ordering::Relaxed);
                mode
            }
            init()
        }
    }
}

/// Fast-path check for `NullExec v2` (`LARP_INFINITE_GPU_SIM=null_exec`).
#[inline(always)]
pub fn is_null_exec() -> bool {
    infinite_gpu_sim() == InfiniteGpuSim::NullExec
}

/// Fixed-function state, straight onto the host list.
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    if infinite_gpu_sim() == InfiniteGpuSim::Tiny && !rects.is_empty() {
        let mut clamped = [RECT::default(); 16];
        let n = rects.len().min(clamped.len());
        for (dst, src) in clamped[..n].iter_mut().zip(&rects[..n]) {
            *dst = RECT {
                left: src.left,
                top: src.top,
                right: src.left + (src.right - src.left).clamp(0, 64),
                bottom: src.top + (src.bottom - src.top).clamp(0, 64),
            };
        }
        // SAFETY: an open list with clamped test-only scissor rects.
        unsafe { list.list.RSSetScissorRects(&clamped[..n]) };
        return;
    }
    // SAFETY: an open list.
    unsafe { list.list.RSSetScissorRects(rects) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || format!("STENCIL REF {reference:#x}"));
    // SAFETY: an open list.
    unsafe { list.list.OMSetStencilRef(reference) };
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if crate::host::host().is_some_and(|h| h.depth_bounds()) {
        // SAFETY: an open list on a device that supports depth bounds; `list7` inherits `List1`.
        unsafe { list.list7.OMSetDepthBounds(min, max) };
    }
}

/// Forwards `RSSetShadingRate` via `crate::vrs` (Tier 1/2 clamping + screen-space combiner gate).
pub(crate) fn shading_rate(list: &HostList, base: u32, combiners: Option<[u32; 2]>) {
    crate::vrs::set_shading_rate(list, base, combiners);
}

#[cfg(test)]
mod retained_capacity_tests {
    use super::*;

    #[test]
    fn retained_bytes_counts_state_and_nested_container_capacities() {
        let mut state = State::default();
        state.scratch.values.reserve_exact(128);
        state.seen.mark_named(0, false);
        state.root_uav_slots.reserve(8);

        let mut built = Built::default();
        built.entries.reserve_exact(128);
        let nested_bytes = std::mem::size_of::<Built>() + built.retained_bytes();
        state.table_slots[0].push(SlotTable {
            built: Box::new(built),
            ..Default::default()
        });

        let expected = std::mem::size_of::<State>()
            + retained_vec_bytes(&state.scratch.values)
            + state.seen.retained_bytes()
            + retained_vec_bytes(&state.root_uav_slots)
            + retained_vec_bytes(&state.table_slots[0])
            + nested_bytes;
        assert!(state.retained_bytes() >= expected);
    }

    #[test]
    fn persistent_built_indexes_invalidates_and_recycles_idle_entries() {
        let mut persistent = PersistentBuilt::default();
        let mut pool = Vec::new();
        let mut pool_bytes = 0usize;
        {
            let b = persistent.get_or_insert(5, &mut pool, &mut pool_bytes);
            b.made = true;
            b.entries.push(1);
        }
        assert!(persistent.get(5).is_some_and(|b| b.made));
        assert!(persistent.get(4).is_none());
        assert!(persistent.retained_bytes() > 0);

        persistent.invalidate_all();
        assert!(persistent.get(5).is_some_and(|b| !b.made));

        for _ in 0..=IDLE_RESETS {
            persistent.retain_on_clear(&mut pool, &mut pool_bytes);
        }
        assert!(persistent.get(5).is_none());
        assert_eq!(pool.len(), 1);
        assert!(pool_bytes >= std::mem::size_of::<Built>());
    }

    #[test]
    fn built_owes_reads_checks_named_bitmask_and_unmentioned_picks() {
        let mut built = Built::default();
        built.owing = vec![0b1010];
        built.owing_lo = 0;
        built.owing_hi = 1;
        let bits_hit = [0b0010u64];
        let bits_miss = [0b0100u64];
        assert!(built_owes_reads(&built, Reads { bits: &bits_hit, picks: &[] }));
        assert!(!built_owes_reads(&built, Reads { bits: &bits_miss, picks: &[] }));
        assert!(built_owes_reads(&built, Reads { bits: &bits_miss, picks: &[3] }));
        assert!(!built_owes_reads(&built, Reads { bits: &bits_miss, picks: &[2] }));

        // High-word owed bit with short `reads.bits` skips scanning lower zero words.
        let mut high = Built::default();
        high.owing = vec![0, 0, 1u64 << 5];
        high.owing_lo = 2;
        high.owing_hi = 3;
        assert!(!built_owes_reads(&high, Reads { bits: &[u64::MAX], picks: &[] }));
        assert!(built_owes_reads(&high, Reads { bits: &[0, 0, 1u64 << 5], picks: &[] }));
        assert!(built_owes_reads(&high, Reads { bits: &[0], picks: &[128 + 5] }));
    }

    #[test]
    fn span_ends_transitions_single_multi_single_and_empty() {
        let mut ends = SpanEnds::new(100, 200);
        assert_eq!(ends.bounds(), Some((100, 200)));
        assert!(matches!(ends, SpanEnds::Single { from: 100, to: 200, count: 1 }));

        // Duplicate identical range stays inline with no bounds change.
        assert!(!ends.insert(100, 200));
        assert!(matches!(ends, SpanEnds::Single { from: 100, to: 200, count: 2 }));

        // Wider range promotes to flat sorted Small and reports bounds_changed = true.
        assert!(ends.insert(50, 200));
        assert!(matches!(ends, SpanEnds::Small { .. }));
        assert_eq!(ends.bounds(), Some((50, 200)));

        // Interior range does not change bounds.
        assert!(!ends.insert(100, 150));
        assert_eq!(ends.bounds(), Some((50, 200)));

        // Exceeding SPAN_SMALL_MAX distinct endpoints promotes cleanly to Multi.
        for i in 1..=(SPAN_SMALL_MAX as u64 + 2) {
            let _ = ends.insert(100 + i, 200 + i);
        }
        assert!(matches!(ends, SpanEnds::Multi { .. }));
        assert_eq!(ends.bounds(), Some((50, 200 + SPAN_SMALL_MAX as u64 + 2)));
        for i in 1..=(SPAN_SMALL_MAX as u64 + 2) {
            let (empty, _) = ends.remove(100 + i, 200 + i);
            assert!(!empty);
        }
        assert_eq!(ends.bounds(), Some((50, 200)));

        // Removing the wider start changes bounds back to 100.
        assert_eq!(ends.remove(50, 200), (false, true));
        assert_eq!(ends.bounds(), Some((100, 200)));

        // Removing the interior range leaves only (100, 200) x 2 -> demotes back to Single.
        assert_eq!(ends.remove(100, 150), (false, false));
        assert!(matches!(ends, SpanEnds::Single { from: 100, to: 200, count: 2 }));
        assert_eq!(ends.bounds(), Some((100, 200)));

        assert_eq!(ends.remove(100, 200), (false, false));
        assert_eq!(ends.remove(100, 200), (true, true));
        assert_eq!(ends.bounds(), None);
    }

    #[test]
    fn picks_dense_slots_replace_and_watch_queries() {
        let mut picks = Picks::default();
        picks.replace(
            12,
            Some(Picked { copy: None, watch: (0x1000, 0x2000), window: false, entry: Some(7) }),
        );
        picks.replace(
            5,
            Some(Picked { copy: None, watch: (0x1000, 0x2000 + SMALL_WATCH_MAX + 64), window: false, entry: Some(9) }),
        );
        assert_eq!(picks.slot_get(12).and_then(|p| p.entry), Some(7));
        assert_eq!(picks.slot_get(5).and_then(|p| p.entry), Some(9));
        assert!(picks.slot_get(100).is_none());

        // Identical replace is a no-op.
        picks.replace(
            12,
            Some(Picked { copy: None, watch: (0x1000, 0x2000), window: false, entry: Some(7) }),
        );
        assert!(picks.by_entry.get(&7).is_some_and(|e| e.contains(12)));

        // Partial update changes entry and watch cleanly.
        picks.replace(
            12,
            Some(Picked { copy: None, watch: (0x3000, 0x4000), window: false, entry: Some(8) }),
        );
        assert!(!picks.by_entry.get(&7).is_some_and(|e| e.contains(12)));
        assert!(picks.by_entry.get(&8).is_some_and(|e| e.contains(12)));

        let mut matched = Vec::new();
        picks.extend_matching_watches(&[(0x3500, 0x3600)], &mut matched);
        assert!(matched.contains(&12));
        assert!(matched.contains(&5));

        // Sparse high descriptor index allocates only its single page, not the gap.
        picks.replace(
            341_782,
            Some(Picked { copy: None, watch: (0x5000, 0x6000), window: false, entry: Some(11) }),
        );
        assert_eq!(picks.slot_get(341_782).and_then(|p| p.entry), Some(11));
        assert_eq!(picks.slots.iter().filter(|p| p.is_some()).count(), 2);

        picks.replace(12, None);
        picks.replace(5, None);
        picks.replace(341_782, None);
        assert!(picks.slot_get(12).is_none());
        assert!(picks.slot_get(5).is_none());
        assert!(picks.slot_get(341_782).is_none());
        assert!(picks.by_entry.is_empty());
        assert!(picks.by_watch_small.is_empty());
        assert!(picks.by_watch_large.is_empty());
    }

    #[test]
    fn picks_intrusive_swap_remove_cross_bucket_and_shared_entries() {
        let mut picks = Picks::default();
        // Cross-bucket watches straddling the 4 MiB boundary (0x40_0000),
        // single-bucket watches, large watches, and shared `entry` slots.
        let b = SMALL_WATCH_MAX;
        picks.replace(1, Some(Picked { copy: None, watch: (b - 0x1000, b + 0x1000), window: false, entry: Some(42) }));
        picks.replace(2, Some(Picked { copy: None, watch: (b - 0x2000, b - 0x0800), window: false, entry: Some(42) }));
        picks.replace(3, Some(Picked { copy: None, watch: (b + 0x0400, b + 0x2000), window: false, entry: Some(42) }));
        picks.replace(4, Some(Picked { copy: None, watch: (b - 0x0500, b + 0x0500), window: false, entry: Some(42) }));
        picks.replace(5, Some(Picked { copy: None, watch: (b, b + SMALL_WATCH_MAX + 0x1000), window: false, entry: Some(99) }));
        picks.replace(6, Some(Picked { copy: None, watch: (b, b + SMALL_WATCH_MAX + 0x1000), window: false, entry: Some(99) }));

        // Cross-bucket change returns cross-bucket slots without duplicates.
        let mut out = Vec::new();
        picks.extend_matching_watches(&[(b - 0x0900, b + 0x0800)], &mut out);
        out.sort_unstable();
        assert_eq!(out, vec![1, 2, 3, 4, 5, 6]);

        // Multiple disjoint changes inside the same bucket scan it once with zero duplicates.
        let mut out_multi = Vec::new();
        picks.extend_matching_watches(
            &[(b - 0x1800, b - 0x1200), (b - 0x0600, b - 0x0400), (b + 0x0600, b + 0x0900)],
            &mut out_multi,
        );
        out_multi.sort_unstable();
        assert_eq!(out_multi, vec![1, 2, 3, 4, 5, 6]);

        // Swap-remove middle elements in both buckets, large watch, and shared entry.
        picks.replace(1, Some(Picked { copy: None, watch: (b * 3, b * 3 + 0x100), window: false, entry: Some(77) }));
        picks.replace(2, None);
        picks.replace(5, None);

        let mut out2 = Vec::new();
        picks.extend_matching_watches(&[(b - 0x0100, b + 0x0100)], &mut out2);
        out2.sort_unstable();
        assert_eq!(out2, vec![4, 6]);

        // Remaining shared entry 42 holds exactly slots 3 and 4.
        let mut by_e = Vec::new();
        picks.by_entry.get(&42).unwrap().extend_into(&mut by_e);
        by_e.sort_unstable();
        assert_eq!(by_e, vec![3, 4]);

        // Remove all remaining slots and confirm zero leaked buckets/entries.
        for s in [1, 3, 4, 6] {
            picks.replace(s, None);
        }
        assert!(picks.by_entry.is_empty());
        assert!(picks.by_watch_small.is_empty());
        assert!(picks.by_watch_large.is_empty());
    }

    #[test]
    fn heap_pass_publishes_only_after_refresh() {
        let completed = AtomicU64::new(0);
        let lock = std::sync::Mutex::new(());
        let pass = HeapPass::begin(&completed, &lock, 0).unwrap();
        assert_eq!(completed.load(Ordering::Acquire), 0);
        pass.finish();
        assert_eq!(completed.load(Ordering::Acquire), 1);
        assert!(HeapPass::begin(&completed, &lock, 0).is_none());
    }

    fn run_heap_pass(gate: &AtomicU64, lock: &std::sync::Mutex<()>, frame: u64) -> bool {
        let Some(pass) = HeapPass::begin(gate, lock, frame) else { return false };
        pass.finish();
        true
    }

    #[test]
    fn heap_pass_frame_gate_rejects_out_of_order_and_duplicate_frames() {
        let gate = AtomicU64::new(0);
        let lock = std::sync::Mutex::new(());
        let frames = [0u64, 0, 11, 10, 11, 12];
        let admitted: Vec<bool> = frames.iter().map(|&f| run_heap_pass(&gate, &lock, f)).collect();
        assert_eq!(admitted, vec![true, false, true, false, false, true]);
        assert_eq!(gate.load(Ordering::Relaxed), 13);

        assert!(run_heap_pass(&gate, &lock, u64::MAX - 2));
        assert_eq!(gate.load(Ordering::Acquire), u64::MAX - 1);
        assert!(run_heap_pass(&gate, &lock, u64::MAX - 1));
        assert_eq!(gate.load(Ordering::Acquire), u64::MAX);
        assert!(!run_heap_pass(&gate, &lock, u64::MAX));
        assert!(!run_heap_pass(&gate, &lock, 0));
    }

    #[test]
    fn heap_pass_fast_path_and_gate_agree_at_saturation() {
        let gate = AtomicU64::new(0);
        let lock = std::sync::Mutex::new(());
        let fast_path = |frame: u64| gate.load(Ordering::Acquire) >= frame.saturating_add(1);

        assert!(!fast_path(u64::MAX - 2));
        assert!(run_heap_pass(&gate, &lock, u64::MAX - 2));
        assert!(fast_path(u64::MAX - 2));

        assert!(!fast_path(u64::MAX - 1));
        assert!(!fast_path(u64::MAX));
        assert!(run_heap_pass(&gate, &lock, u64::MAX));
        assert!(!run_heap_pass(&gate, &lock, u64::MAX - 1));

        assert!(fast_path(u64::MAX - 2));
        assert!(fast_path(u64::MAX - 1));
        assert!(fast_path(u64::MAX));
    }

    #[test]
    fn draw_table_shape_and_vertices_fit_guards() {
        assert!(sized_for(0, 1, 1));
        assert!(sized_for(1, 1, 1));
        assert!(sized_for(8, 8, 8));
        assert!(!sized_for(8, 7, 8));
        assert!(!sized_for(8, 8, 7));
        assert!(vertices_fit(10, 30, 16, 640));
        assert!(!vertices_fit(u32::MAX, 3, 16, u64::from(u32::MAX)));
        assert!(!vertices_fit(1, 1, u64::MAX, u64::MAX));
    }

    #[test]
    fn constant_diff_span_finds_minimal_changed_range() {
        assert_eq!(constant_diff_span(&[1, 2, 3, 4], &[1, 2, 3, 4]), None);
        assert_eq!(constant_diff_span(&[1, 2, 3, 4], &[1, 9, 3, 4]), Some((1, 2)));
        assert_eq!(constant_diff_span(&[1, 2, 3, 4], &[9, 2, 3, 4]), Some((0, 1)));
        assert_eq!(constant_diff_span(&[1, 2, 3, 4], &[1, 2, 3, 9]), Some((3, 4)));
        assert_eq!(constant_diff_span(&[1, 2, 3, 4], &[1, 9, 3, 8]), Some((1, 4)));
        assert_eq!(constant_diff_span(&[], &[]), None);
    }

    #[test]
    fn find_made_offset_resolves_sparse_slots_cleanly() {
        let made = [(0u8, 12u32), (5, 96), (17, 4096)];
        assert_eq!(find_made_offset(&made, 0), Some(12));
        assert_eq!(find_made_offset(&made, 5), Some(96));
        assert_eq!(find_made_offset(&made, 17), Some(4096));
        assert_eq!(find_made_offset(&made, 3), None);
        assert_eq!(find_made_offset(&[], 0), None);
    }

    #[test]
    fn mdei_run_union_accepts_up_to_four_descs_three_consts_and_four_vbvs() {
        let mut run = MdeiRun::default();
        let mut c1 = MdeiRootCapture::default();
        c1.descs[0] = (6, crate::indirect::MDEI_DESC_SRV, 0x1000);
        c1.desc_len = 1;
        c1.desc_mask = 1u64 << 6;
        c1.consts[0] = MdeiConstSnap { param: 7, len: 4, diff_start: 1, diff_end: 3, words: [0; SENT_WORDS_INLINE] };
        c1.const_len = 1;
        c1.const_mask = 1u64 << 7;
        let mut in1 = MdeiInputCapture::default();
        in1.vbv_len = 2;
        in1.vbv_mask = (1u32 << 0) | (1u32 << 3);
        in1.ibv = Some(D3D12_INDEX_BUFFER_VIEW { BufferLocation: 0x5000, SizeInBytes: 256, Format: DXGI_FORMAT(57) });
        assert!(run.can_accept_capture(&c1, &in1));
        run.record_capture_union(&c1, &in1);
        assert_eq!(unpack_mdei_mask::<4>(run.union_desc_mask), ([6, 0, 0, 0], 1));
        assert_eq!(unpack_mdei_mask::<3>(run.union_const_mask), ([7, 0, 0], 1));
        assert_eq!(unpack_mdei_vbv_mask(run.union_vbv_mask), ([0, 3, 0, 0], 2));
        assert!(run.union_has_ibv);

        // Adding 3 more distinct descs (SRV/CBV/UAV), 2 more consts, and 2 more VBV slots succeeds sorted.
        let mut c2 = MdeiRootCapture::default();
        c2.descs[0] = (1, crate::indirect::MDEI_DESC_CBV, 0x2000);
        c2.descs[1] = (2, crate::indirect::MDEI_DESC_SRV, 0x2100);
        c2.descs[2] = (3, crate::indirect::MDEI_DESC_UAV, 0x2200);
        c2.descs[3] = (6, crate::indirect::MDEI_DESC_SRV, 0x3000);
        c2.desc_len = 4;
        c2.desc_mask = (1u64 << 1) | (1u64 << 2) | (1u64 << 3) | (1u64 << 6);
        c2.consts[0] = MdeiConstSnap { param: 8, len: 4, diff_start: 0, diff_end: 2, words: [0; SENT_WORDS_INLINE] };
        c2.consts[1] = MdeiConstSnap { param: 14, len: 4, diff_start: 0, diff_end: 1, words: [0; SENT_WORDS_INLINE] };
        c2.const_len = 2;
        c2.const_mask = (1u64 << 8) | (1u64 << 14);
        let mut in2 = MdeiInputCapture::default();
        in2.vbv_len = 2;
        in2.vbv_mask = (1u32 << 1) | (1u32 << 5);
        assert!(run.can_accept_capture(&c2, &in2));
        run.record_capture_union(&c2, &in2);
        assert_eq!(unpack_mdei_mask::<4>(run.union_desc_mask), ([1, 2, 3, 6], 4));
        assert_eq!(unpack_mdei_mask::<3>(run.union_const_mask), ([7, 8, 14], 3));
        assert_eq!(unpack_mdei_vbv_mask(run.union_vbv_mask), ([0, 1, 3, 5], 4));

        // A 5th distinct desc (p4), 4th distinct const (p15), or 5th VBV slot (s2) is cleanly rejected.
        let mut c3 = MdeiRootCapture::default();
        c3.descs[0] = (4, crate::indirect::MDEI_DESC_SRV, 0x4000);
        c3.desc_len = 1;
        c3.desc_mask = 1u64 << 4;
        assert!(!run.can_accept_capture(&c3, &MdeiInputCapture::default()));

        let mut c4 = MdeiRootCapture::default();
        c4.consts[0] = MdeiConstSnap { param: 15, len: 4, diff_start: 0, diff_end: 1, words: [0; SENT_WORDS_INLINE] };
        c4.const_len = 1;
        c4.const_mask = 1u64 << 15;
        assert!(!run.can_accept_capture(&c4, &MdeiInputCapture::default()));

        let mut in5 = MdeiInputCapture::default();
        in5.vbv_len = 1;
        in5.vbv_mask = 1u32 << 2;
        assert!(!run.can_accept_capture(&MdeiRootCapture::default(), &in5));
    }

    #[test]
    fn sent_mdei_capture_preserves_baseline_and_tracks_deltas() {
        let mut sent = Sent::default();
        // Establish Draw #0 baseline directly in Sent (p0 table, p4 CBV, p5 UAV, p6 SRV, p7 constants).
        sent.kinds[0][0] = Arg::Table as u8;
        sent.values[0][0] = 0xAA00;
        sent.kinds[0][4] = Arg::Cbv as u8;
        sent.values[0][4] = 0x2000_0000;
        sent.kinds[0][5] = Arg::Uav as u8;
        sent.values[0][5] = 0x3000_0000;
        sent.kinds[0][6] = Arg::Srv as u8;
        sent.values[0][6] = 0x1000_0000;
        sent.kinds[0][7] = Arg::Constants as u8;
        sent.const_slot[0][7] = 0;
        sent.const_used[0] = 1;
        sent.inline_consts[0][0].param = 7;
        sent.inline_consts[0][0].len = 4;
        sent.inline_consts[0][0].words[..4].copy_from_slice(&[10, 20, 30, 40]);

        sent.begin_mdei_capture();
        sent.capture_table(false, 0, 0xAA00); // unchanged
        sent.capture_desc(false, 4, Arg::Cbv, 0x2000_0200); // CBV changed
        sent.capture_desc(false, 5, Arg::Uav, 0x3000_0300); // UAV changed
        sent.capture_srv(false, 6, 0x1000_0100); // SRV changed
        sent.capture_constants(false, 7, &[10, 99, 30, 40]); // word 1 changed
        let cap = sent.take_mdei_capture();

        assert!(!cap.table_changed);
        assert!(!cap.incompatible);
        assert_eq!(cap.desc_len, 3);
        assert_eq!(cap.descs[0], (4, crate::indirect::MDEI_DESC_CBV, 0x2000_0200));
        assert_eq!(cap.descs[1], (5, crate::indirect::MDEI_DESC_UAV, 0x3000_0300));
        assert_eq!(cap.descs[2], (6, crate::indirect::MDEI_DESC_SRV, 0x1000_0100));
        assert_eq!(cap.const_len, 1);
        assert_eq!(cap.consts[0].param, 7);
        assert_eq!((cap.consts[0].diff_start, cap.consts[0].diff_end), (1, 2));
        assert_eq!(&cap.consts[0].words[..4], &[10, 99, 30, 40]);

        // Baseline inside Sent must remain 100% untouched.
        assert_eq!(sent.baseline_desc(false, 4), Some((crate::indirect::MDEI_DESC_CBV, 0x2000_0000)));
        assert_eq!(sent.baseline_desc(false, 5), Some((crate::indirect::MDEI_DESC_UAV, 0x3000_0000)));
        assert_eq!(sent.baseline_desc(false, 6), Some((crate::indirect::MDEI_DESC_SRV, 0x1000_0000)));
        assert_eq!(sent.baseline_const_words(false, 7), Some(&[10, 20, 30, 40][..]));

        // Table change flags `table_changed` cleanly without mutating Sent.
        sent.begin_mdei_capture();
        sent.capture_table(false, 0, 0xBB00);
        let cap2 = sent.take_mdei_capture();
        assert!(cap2.table_changed);
        assert_eq!(sent.values[0][0], 0xAA00);
    }

    #[test]
    fn logical_state_roundtrip() {
        let mut s = Box::<State>::default();
        s.heaps = [0x1111_0000, 0x2222_0000];
        s.set_topology(4);
        s.set_viewports(&[D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 2560.0,
            Height: 1440.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        }]);
        s.set_scissors(&[RECT { left: 0, top: 0, right: 2560, bottom: 1440 }]);
        s.set_blend_factor(Some(&[0.25, 0.5, 0.75, 1.0]));
        s.set_stencil_ref(7);
        s.set_depth_bounds(0.1, 0.9);
        s.set_shading_rate(5, Some([1, 2]));
        s.set_shading_rate_image(0x3333_0000 as This);
        s.set_quad_mask(0x0001_0000_0001_0001);
        s.set_table_with_layout(false, 2, 0xABCD_1000, Some(0xDEAD_BEEF));
        s.set_view(false, 4, 0x5555_0000, 1024);
        s.set_constants(false, 5, &[10, 20, 30, 40], 1);
        s.set_constants(true, 1, &[99, 88], 0);
        s.set_vertex_buffers(
            1,
            &[VertexView { address: 0x7777_0000, size: 4096, stride: 32 }],
        );
        s.set_index_buffer(Some(&IndexView { address: 0x8888_0000, size: 2048, format: 57 }));
        let rtv = crate::descriptor::RtvRecord::default_zeroed();
        s.set_targets_resolved(&[0x9000], 0x9100, &[rtv], Some(rtv));

        let mut logical = LogicalState::capture_from(&s);
        // Apply additional mutations on the producer side and verify clone_into + apply_to.
        logical.set_constants(false, 5, &[777], 2);
        logical.set_stencil_ref(42);
        logical.set_table_with_layout(false, 2, 0xABCD_1000, None);

        let mut snap = LogicalState::default();
        logical.clone_into(&mut snap);

        let mut dst = Box::<State>::default();
        snap.apply_to(&mut dst);

        assert_eq!(dst.heaps, [0x1111_0000, 0x2222_0000]);
        assert!(dst.topology_set);
        assert_eq!(dst.topology, 4);
        assert_eq!(dst.viewports.len(), 1);
        assert_eq!(dst.viewports[0].Width, 2560.0);
        assert_eq!(dst.scissors.len(), 1);
        assert_eq!(dst.scissors[0].right, 2560);
        assert_eq!(dst.blend, Some([0.25, 0.5, 0.75, 1.0]));
        assert_eq!(dst.stencil, Some(42));
        assert_eq!(dst.depth_bounds, Some([0.1, 0.9]));
        assert_eq!(dst.shading_rate, Some((5, Some([1, 2]))));
        assert_eq!(dst.shading_rate_image, 0x3333_0000);
        assert_eq!(dst.quad_mask, Some(0x0001_0000_0001_0001));
        assert_eq!(dst.table_slots[0][2].table, 0xABCD_1000);
        assert_eq!(dst.table_slots[0][2].described, Described::Transient(0xDEAD_BEEF));
        assert!(matches!(dst.graphics[2], Root::Table(0xABCD_1000)));
        assert!(matches!(dst.graphics[4], Root::View(0x5555_0000, 1024)));
        assert_eq!(dst.root_constants[0][5].as_slice(), &[0, 10, 777, 30, 40]);
        assert_eq!(dst.root_constants[1][1].as_slice(), &[99, 88]);
        assert_eq!(dst.vertex_mask, 1u32 << 1);
        assert_eq!(dst.vertex[1].address, 0x7777_0000);
        assert_eq!(dst.index.address, 0x8888_0000);
        assert!(dst.targets_set);
        assert_eq!(dst.target_handles, vec![0x9000]);
        assert_eq!(dst.depth_handle, 0x9100);
        assert_eq!(dst.target_views.len(), 1);
        assert!(dst.depth_view.is_some());
        assert_ne!(dst.ff_dirty & (FF_TOPOLOGY | FF_TARGETS | FF_VIEWPORTS | FF_SCISSORS | FF_STENCIL), 0);
    }
}

/// Phase 19B: lightweight snapshot of a title root argument for parallel chunk encoding.
#[derive(Clone, Default)]
enum LogicalRoot {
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
    hud_radar_group: u8,
    ui_halved: bool,
    cull_chain_dispatched: bool,
    pipeline: usize,
    heaps: [usize; 2],
    roots: [Vec<LogicalRoot>; 2],
    table_slots: [Vec<(u64, Described)>; 2],
    vertex: [VertexView; 32],
    vertex_mask: u32,
    index: IndexView,
    targets_set: bool,
    target_handles: Vec<u64>,
    depth_handle: u64,
    target_views: Vec<crate::descriptor::RtvRecord>,
    depth_view: Option<crate::descriptor::RtvRecord>,
    topology: u32,
    topology_set: bool,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    shading_rate: Option<(u32, Option<[u32; 2]>)>,
    shading_rate_image: usize,
    quad_mask: Option<u64>,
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
        self.heaps = s.heaps;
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
        s.heaps = self.heaps;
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

impl State {
    /// Marks all populated host/fixed-function state dirty without needing a `&HostList`.
    fn set_again_pending(&mut self) {
        self.clear_rect_indirect_cache();
        self.host_pipeline = 0;
        self.host_depth_bias = None;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.host_heaps_staged = false;
        self.input_vertex = None;
        self.input_index = None;
        self.ff_host_set = 0;
        self.host_topology = 0;
        let mut dirty = FF_TARGETS;
        if self.topology_set {
            dirty |= FF_TOPOLOGY;
        }
        if !self.viewports.is_empty() {
            dirty |= FF_VIEWPORTS;
        }
        if !self.scissors.is_empty() {
            dirty |= FF_SCISSORS;
        }
        if self.blend.is_some() {
            dirty |= FF_BLEND;
        }
        if self.stencil.is_some() {
            dirty |= FF_STENCIL;
        }
        if self.depth_bounds.is_some() {
            dirty |= FF_DEPTH_BOUNDS;
        }
        if self.shading_rate.is_some() {
            dirty |= FF_SHADING_RATE;
        }
        if self.vrs_bound.is_some() || self.shading_rate_image != 0 {
            dirty |= FF_SHADING_RATE_IMG;
        }
        self.ff_dirty |= dirty;
        self.bump_draw_state();
    }

    /// RT-off gloss stand-in (`Praisser/DarlingLucia`, GPL-3.0-or-later).
    fn gloss(&mut self, list: &HostList, p: &HostPipeline) -> Option<()> {
        use crate::ambient::gloss;
        let stage = p.stages.first()?;
        let layout = stage.shader.gloss?;
        if !gloss::enabled(layout.depth == 688) || self.heaps[0] == 0 {
            return None;
        }
        static SEEN: [std::sync::Once; 2] = [const { std::sync::Once::new() }; 2];
        SEEN[usize::from(layout.depth == 688)].call_once(|| {
            tracing::info!(program = %stage.shader.hash, depth = layout.depth, "RT off gloss program seen");
        });
        let title = crate::descriptor::heap(self.heaps[0] as This);
        let heap = title.host()?;
        let key = std::ptr::from_ref(title) as usize;
        let staged = crate::descriptor::stage::region_in(&heap.heap);
        let t = stage.translated();
        let mut resolve = |slot: u8, offset: u32| {
            let kind = if slot == 1 { ResourceType::Uav } else { ResourceType::Srv };
            t.used.iter().find(|u| {
                u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
            })?;
            let &Root::Table(table) = self.roots_ref(true).get(usize::from(slot))? else { return None };
            let raw = crate::descriptor::view(table + u64::from(offset) * 4)?;
            let view = crate::descriptor::host::placed_texture(&raw).unwrap_or(raw);
            let id = match &view {
                View::Unordered(id, _, d) if slot == 1 && d.as_ref().is_none_or(|v| {
                    v[1] == 4 && crate::resource::pc_format(v[0]) == 42 && v[2] == 0
                }) => *id,
                View::Shader(id, _) if offset == 464 && is_resolve_stencil_view(Some(&view)) => *id,
                View::Shader(id, Some(v)) if slot == 0 && offset != 464 && v[1] == 4
                    && matches!(crate::resource::pc_format(v[0]), 21 | 41) && v[3] == 0 => *id,
                _ => return None,
            };
            let resource = crate::resource::host_resource(id as This)?;
            // SAFETY: resource held for the query.
            let d = unsafe { resource.GetDesc() };
            if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.SampleDesc.Count != 1
                || d.DepthOrArraySize != 1 || (slot == 1 && d.Format.0 != 42)
            {
                return None;
            }
            let h = self.ambient_table_handle(list, key, heap, staged, slot, offset, table, &view)?;
            Some(([d.Width as u32, d.Height], h, offset))
        };
        let (size, depth, _) = resolve(0, layout.depth)?;
        let stencil = if layout.depth == 688 {
            Some(resolve(0, 464).filter(|v| v.0 == size)?.1)
        } else {
            None
        };
        let (_, target, offset) = layout.targets.into_iter().find_map(|at| resolve(1, at).filter(|v| v.0 == size))?;
        static LOG: [std::sync::Once; 2] = [const { std::sync::Once::new() }; 2];
        LOG[usize::from(stencil.is_some())].call_once(|| {
            tracing::info!(program = %stage.shader.hash, ?size, depth = layout.depth, stencil = ?stencil.map(|_| 464),
                uav = offset, "RT off gloss resolved views");
        });
        gloss::record(list, size, depth, stencil, target).then_some(())
    }

    fn sky_gather_zero(&mut self, list: &HostList, p: &HostPipeline) -> bool {
        let Some((slot, offset)) = p.stages.first().and_then(|s| crate::pipeline::sky_gather_slot(&s.shader.hash))
        else {
            return false;
        };
        let Some(share) = crate::pipeline::sky_gather_share_now() else {
            return false;
        };
        let Some(title_heap) = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This)) else {
            return false;
        };
        let Some(host_heap) = title_heap.host() else {
            return false;
        };
        let heap_key = title_heap.key();
        let staged_here = crate::descriptor::stage::region_in(&host_heap.heap);
        let Some(&Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
            return false;
        };
        let Some(raw) = crate::descriptor::view(table + u64::from(offset) * 4) else {
            return false;
        };
        let view = crate::descriptor::host::placed_texture(&raw).unwrap_or(raw);
        let resource = match view {
            View::Shader(r, _) | View::Unordered(r, ..) => r,
            _ => return false,
        };
        let Some(host_res) = crate::resource::host_resource(resource as This) else {
            return false;
        };
        // SAFETY: a live resource.
        let d = unsafe { host_res.GetDesc() };
        if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || !sky_gather_size_ok(d.Width, d.Height) {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::info!(width = d.Width, height = d.Height, "RT off: sky gather distances not at expected dimensions; left as-is");
            });
            return false;
        }
        let Some(handle) = self.ambient_table_handle(list, heap_key, host_heap, staged_here, slot, offset, table, &view)
        else {
            return false;
        };
        crate::ambient::zero_distances(list, handle, [d.Width as u32, d.Height], share)
    }

    fn miss_layer(&self, p: &HostPipeline) -> u32 {
        p.stages
            .first()
            .map(|s| s.translated())
            .and_then(|t| t.used.iter().find(|u| u.root == RootType::Constants))
            .and_then(|u| match self.roots_ref(true).get(usize::from(u.slot)) {
                Some(Root::Constants) => self.root_constants[1]
                    .get(usize::from(u.slot))
                    .and_then(|c| c.get(0)),
                _ => None,
            })
            .unwrap_or(u32::MAX)
    }

    fn sky_miss_left_out(&self, p: &HostPipeline) -> bool {
        static SKIP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let skip_enabled = *SKIP.get_or_init(|| std::env::var_os("LARP_RAYMISS_SKIP").is_none_or(|v| v != "0"));
        sky_miss_should_skip(
            skip_enabled,
            crate::rt::active(),
            crate::ambient::specular_on(),
            p.stages.first().and_then(|s| s.shader.ambient),
            self.miss_layer(p),
        )
    }

    /// A left-out dispatch of the miss program `p` (`LARP_RAYMISS_CLEAR`, on unless `=0`): its
    /// image is cleared to zero so rays that found nothing do not show stale or aliased bytes
    /// (ported from `09-darner`, GPL-3.0-or-later).
    fn clear_miss_image(&mut self, list: &HostList, p: &HostPipeline) {
        static CLEAR_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *CLEAR_ON.get_or_init(|| {
            let v = std::env::var("LARP_RAYMISS_CLEAR")
                .or_else(|_| std::env::var("DARNER_RAYMISS_CLEAR"))
                .ok();
            miss_clear_asked(v.as_deref())
        });
        if !on {
            return;
        }
        let Some(t) = p.stages.first().map(|s| s.translated()) else {
            return;
        };
        let uavs = || {
            t.used
                .iter()
                .filter(|u| u.kind == ResourceType::Uav && u.root == RootType::Table)
        };
        let resource_at = |(slot, offset): (u8, u32)| {
            let Some(&Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return None;
            };
            let view = crate::descriptor::view(table + u64::from(offset) * 4)?;
            match crate::descriptor::host::placed_texture(&view).unwrap_or(view) {
                View::Unordered(r, ..) => Some(r),
                _ => None,
            }
        };
        let is_image = |r: usize| {
            // SAFETY: a live resource.
            crate::resource::host_resource(r as This).is_some_and(|h| {
                let d = unsafe { h.GetDesc() };
                d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.Format.0 == 26
            })
        };
        let usual = uavs()
            .any(|u| (u.slot, u.table_offset_dwords) == crate::ambient::MISS_LIGHT)
            .then(|| resource_at(crate::ambient::MISS_LIGHT))
            .flatten();
        let others = uavs()
            .filter_map(|u| resource_at((u.slot, u.table_offset_dwords)))
            .map(|r| (r, is_image(r)));
        let Some(resource) = rays_image(usual, others) else {
            return;
        };
        let Some(host) = crate::resource::host_resource(resource as This) else {
            return;
        };
        if let Some((copy, _)) = crate::resource::host_side(resource as This)
            && let Some(layout) = list.layout_now(&copy)
        {
            const OK_LAYOUTS: [u32; 4] = [
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32,
                D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS.0 as u32,
                D3D12_BARRIER_LAYOUT_COMMON.0 as u32,
                D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON.0 as u32,
            ];
            if !OK_LAYOUTS.contains(&layout) {
                once!("LARP_RAYMISS_CLEAR: the miss program's image is in another layout here; not cleared");
                return;
            }
        }
        if crate::ambient::clear_to_zero(
            list,
            host,
            windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R11G11B10_FLOAT,
        ) {
            once!("reflections' miss program's image cleared where the program is left out (LARP_RAYMISS_CLEAR=0 disables)");
            self.after_foreign(list);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ambient_table_handle(
        &mut self,
        list: &HostList,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        staged_here: bool,
        slot: u8,
        offset: u32,
        table: u64,
        view: &View,
    ) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        let check = BuiltCheck {
            part: self.part,
            list: list.id(),
            live: self.live.serial(),
            heap: heap_key,
            moved: crate::descriptor::stage::moved_domains(),
            title_null: host.title_null(),
            slot_table_gen: self.slot_table_gen,
        };
        if let Some(word) = ambient_built_word(
            &self.table_slots[1],
            &self.persistent,
            slot,
            offset,
            table,
            check,
            crate::tablefill::writes,
        ) {
            let handle = host.gpu_handle(word);
            if handle.ptr != 0 {
                return Some(handle);
            }
        }
        let slot_handle = table + u64::from(offset) * 4;
        if staged_here {
            let _ = self.live.begin();
            if let Some(rec) = crate::descriptor::staged_record(slot_handle)
                && let crate::descriptor::stage::Got::Staged(taken) =
                    crate::descriptor::stage::take(&rec, &self.live)
            {
                let handle = host.gpu_handle(taken.index());
                if handle.ptr != 0 {
                    return Some(handle);
                }
            }
        }
        let idx = self.single(heap_key, host)?;
        if let Some(res) = host.make_held(idx, view) {
            self.held.push(HeldResource(res));
        }
        let handle = host.gpu_handle(idx);
        (handle.ptr != 0).then_some(handle)
    }

    fn ambient(&mut self, list: &HostList, p: &HostPipeline, role: crate::ambient::Role) -> bool {
        use crate::ambient::{AIR, ALPHA, DEPTH, LIGHT, MISS_DEPTH, MISS_LIGHT, MissNote, RADIANCE, Role, Views};
        let Some(t) = p.stages.first().map(|s| s.translated()) else {
            return false;
        };
        let layer = match role {
            Role::Miss => self.miss_layer(p),
            _ => 0,
        };
        static ALPHA_TOO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let alpha_too = *ALPHA_TOO.get_or_init(|| {
            !std::env::var("LARP_AMBIENT_SPECULAR_ALPHA").is_ok_and(|v| v.trim() == "0")
        });
        if role == Role::Miss
            && !(layer == crate::ambient::MISS_OPAQUE || (alpha_too && layer == crate::ambient::MISS_ALPHA))
        {
            crate::ambient::note_miss(MissNote::Water);
            return false;
        }
        let Some(title_heap) = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This))
        else {
            return false;
        };
        let Some(host_heap) = title_heap.host() else {
            return false;
        };
        let heap_key = title_heap.key();
        let staged_here = crate::descriptor::stage::region_in(&host_heap.heap);
        let inspect_entry = |kind: ResourceType, (slot, offset): (u8, u32)| {
            t.used.iter().find(|u| {
                u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
            })?;
            let Some(&Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return None;
            };
            let view = crate::descriptor::view(table + u64::from(offset) * 4)?;
            let view = crate::descriptor::host::placed_texture(&view).unwrap_or(view);
            let resource = match view {
                View::Shader(r, _) | View::Unordered(r, ..) => r,
                _ => return None,
            };
            let host_res = crate::resource::host_resource(resource as This)?;
            // SAFETY: a live resource.
            let desc = unsafe { host_res.GetDesc() };
            Some((desc, slot, offset, table, resource, view))
        };
        let at = match role {
            Role::Resolve => LIGHT,
            Role::Radiance => RADIANCE,
            Role::Air => AIR,
            Role::Alpha => ALPHA,
            Role::Miss => MISS_LIGHT,
        };
        fn stencil_view(view: Option<View>) -> bool {
            let view = view.map(|v| crate::descriptor::host::placed_texture(&v).unwrap_or(v));
            match view {
                Some(View::Shader(_, Some(d))) => {
                    matches!(crate::resource::pc_format(d[0]), 22 | 47) || (d[1] == 4 && d[6] == 1)
                }
                _ => false,
            }
        }
        let stencil_at = |(slot, offset): (u8, u32)| {
            let Some(&Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return false;
            };
            stencil_view(crate::descriptor::view(table + u64::from(offset) * 4))
        };
        let depth_like = |d: &D3D12_RESOURCE_DESC| {
            use windows::Win32::Graphics::Dxgi::Common::{
                DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
                DXGI_FORMAT_R24G8_TYPELESS, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS,
            };
            d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                && matches!(
                    d.Format,
                    DXGI_FORMAT_R32_TYPELESS
                        | DXGI_FORMAT_D32_FLOAT
                        | DXGI_FORMAT_R32G8X24_TYPELESS
                        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                        | DXGI_FORMAT_R24G8_TYPELESS
                        | DXGI_FORMAT_D24_UNORM_S8_UINT
                )
        };
        let scan = |kind: ResourceType, fits: &dyn Fn(&D3D12_RESOURCE_DESC) -> bool| {
            t.used
                .iter()
                .filter(|u| u.kind == kind && u.root == RootType::Table)
                .filter(|u| kind != ResourceType::Srv || !stencil_at((u.slot, u.table_offset_dwords)))
                .filter_map(|u| inspect_entry(kind, (u.slot, u.table_offset_dwords)))
                .find(|(desc, ..)| fits(desc))
        };
        let image_cand = match role {
            Role::Miss => inspect_entry(ResourceType::Uav, at).or_else(|| {
                scan(ResourceType::Uav, &|d| {
                    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.Format.0 == 26
                })
            }),
            _ => inspect_entry(ResourceType::Uav, at),
        };
        let image_size = image_cand.as_ref().map(|(d, ..)| (d.Width, d.Height));
        let usual_depth = |at: (u8, u32)| {
            if stencil_at(at) {
                None
            } else {
                inspect_entry(ResourceType::Srv, at)
            }
        };
        let depth_cand = match role {
            Role::Resolve => usual_depth(DEPTH).or_else(|| {
                scan(ResourceType::Srv, &|d| depth_like(d) && image_size == Some((d.Width, d.Height)))
            }),
            Role::Miss => {
                let table_depth = || {
                    use windows::Win32::Graphics::Dxgi::Common::{
                        DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32_TYPELESS,
                        DXGI_FORMAT_R32G8X24_TYPELESS,
                    };
                    let (w, h) = image_size?;
                    let &Root::Table(table) = self.roots_ref(true).first()? else { return None };
                    let mut plain = None;
                    for offset in (0..1600u32).step_by(8) {
                        let Some(raw_view) = crate::descriptor::view(table + u64::from(offset) * 4) else { continue };
                        if stencil_view(Some(raw_view.clone())) {
                            continue;
                        }
                        let view = crate::descriptor::host::placed_texture(&raw_view).unwrap_or(raw_view);
                        let View::Shader(resource, _) = view else { continue };
                        let Some(host_res) = crate::resource::host_resource(resource as This) else { continue };
                        // SAFETY: a live resource.
                        let d = unsafe { host_res.GetDesc() };
                        let fits = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                            && d.Width.abs_diff(w * 2) <= 1
                            && u64::from(d.Height).abs_diff(u64::from(h) * 2) <= 1;
                        if !fits {
                            continue;
                        }
                        let cand = (d, 0u8, offset, table, resource, view);
                        match d.Format {
                            DXGI_FORMAT_R32G8X24_TYPELESS | DXGI_FORMAT_D32_FLOAT_S8X24_UINT => return Some(cand),
                            DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_D32_FLOAT if plain.is_none() => plain = Some(cand),
                            _ => {}
                        }
                    }
                    plain
                };
                let usual = || usual_depth(MISS_DEPTH).filter(|(d, ..)| {
                    image_size.is_some_and(|(w, h)| {
                        d.Width.abs_diff(w * 2) <= 1 && u64::from(d.Height).abs_diff(u64::from(h) * 2) <= 1
                    })
                });
                let scanned = || {
                    scan(ResourceType::Srv, &|d| {
                        use windows::Win32::Graphics::Dxgi::Common::{
                            DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32_TYPELESS,
                            DXGI_FORMAT_R32G8X24_TYPELESS,
                        };
                        depth_like(d)
                            && matches!(
                                d.Format,
                                DXGI_FORMAT_R32_TYPELESS
                                    | DXGI_FORMAT_D32_FLOAT
                                    | DXGI_FORMAT_R32G8X24_TYPELESS
                                    | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                            )
                            && image_size.is_some_and(|(w, h)| {
                                d.Width.abs_diff(w * 2) <= 1 && u64::from(d.Height).abs_diff(u64::from(h) * 2) <= 1
                            })
                    })
                };
                static GLASS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let glass = *GLASS.get_or_init(|| std::env::var("LARP_MISS_GLASS_DEPTH").map_or(true, |v| v.trim() != "0"));
                if layer == crate::ambient::MISS_OPAQUE || (glass && layer == crate::ambient::MISS_ALPHA) {
                    table_depth().or_else(usual).or_else(scanned)
                } else {
                    usual().or_else(scanned).or_else(table_depth)
                }
            }
            Role::Radiance | Role::Air | Role::Alpha => None,
        };
        let depth_res = depth_cand.as_ref().map(|(_, _, _, _, resource, _)| *resource);
        let stencil_cand = if role == Role::Resolve
            && let Some((of, ..)) = &image_cand
            && let Some((seen, ..)) = &depth_cand
            && of.Format.0 == 42
            && (seen.Width, seen.Height) == (of.Width, of.Height)
            && of.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D
        {
            let resolve_stencil_at = |(slot, offset): (u8, u32)| {
                let Some(&Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                    return false;
                };
                is_resolve_stencil_view(crate::descriptor::view(table + u64::from(offset) * 4).as_ref())
            };
            let used_matching: Vec<_> = t
                .used
                .iter()
                .filter(|u| u.kind == ResourceType::Srv && u.root == RootType::Table)
                .filter(|u| resolve_stencil_at((u.slot, u.table_offset_dwords)))
                .filter_map(|u| inspect_entry(ResourceType::Srv, (u.slot, u.table_offset_dwords)))
                .filter(|(d, ..)| is_resolve_stencil_resource(d, seen.Width, seen.Height))
                .collect();
            used_matching
                .iter()
                .find(|(_, _, _, _, res, _)| Some(*res) == depth_res)
                .or_else(|| used_matching.first())
                .cloned()
                .or_else(|| {
                    let &Root::Table(table) = self.roots_ref(true).first()? else { return None };
                    let mut fallback = None;
                    for offset in (0..1600u32).step_by(8) {
                        let slot_handle = table + u64::from(offset) * 4;
                        let Some(raw_view) = crate::descriptor::view(slot_handle) else { continue };
                        if !is_resolve_stencil_view(Some(&raw_view)) {
                            continue;
                        }
                        let view = crate::descriptor::host::placed_texture(&raw_view).unwrap_or(raw_view);
                        let View::Shader(resource, _) = view else { continue };
                        let Some(host_res) = crate::resource::host_resource(resource as This) else { continue };
                        // SAFETY: a live resource.
                        let d = unsafe { host_res.GetDesc() };
                        if !is_resolve_stencil_resource(&d, seen.Width, seen.Height) {
                            continue;
                        }
                        let cand = (d, 0u8, offset, table, resource, view);
                        if Some(resource) == depth_res {
                            return Some(cand);
                        }
                        if fallback.is_none() {
                            fallback = Some(cand);
                        }
                    }
                    fallback
                })
        } else {
            None
        };
        let image = image_cand.and_then(|(d, slot, offset, table, _, view)| {
            let h = self.ambient_table_handle(list, heap_key, host_heap, staged_here, slot, offset, table, &view)?;
            Some((d, h, (slot, offset)))
        });
        let depth = match role {
            Role::Radiance | Role::Air | Role::Alpha => image,
            Role::Resolve | Role::Miss => depth_cand.and_then(|(d, slot, offset, table, _, view)| {
                let h = self.ambient_table_handle(list, heap_key, host_heap, staged_here, slot, offset, table, &view)?;
                Some((d, h, (slot, offset)))
            }),
        };
        let without_depth = |of: &D3D12_RESOURCE_DESC, image: D3D12_GPU_DESCRIPTOR_HANDLE| {
            role == Role::Miss
                && of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                && of.Format.0 == 26
                && crate::ambient::without_depth(list, image, [of.Width as u32, of.Height])
        };
        let (Some((of, image, image_at)), Some((seen, depth, depth_at))) = (image, depth) else {
            once!(?role, "no stand-in for the indirect light: other tables");
            let bound = image.is_some_and(|(of, image, _)| without_depth(&of, image));
            if role == Role::Miss {
                crate::ambient::note_miss(if bound { MissNote::Bound } else { MissNote::NotReady });
            }
            return bound;
        };
        let format = if role == Role::Resolve { 42 } else { 26 };
        let volume = of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        let sizes = match role {
            Role::Miss => {
                use windows::Win32::Graphics::Dxgi::Common::{
                    DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32_FLOAT,
                    DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS,
                };
                matches!(
                    seen.Format,
                    DXGI_FORMAT_R32_TYPELESS
                        | DXGI_FORMAT_R32_FLOAT
                        | DXGI_FORMAT_D32_FLOAT
                        | DXGI_FORMAT_R32G8X24_TYPELESS
                        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                ) && seen.Width >= of.Width
                    && seen.Height >= of.Height
                    && seen.Width <= of.Width * 4
            }
            _ => (seen.Width, seen.Height) == (of.Width, of.Height),
        };
        if of.Format.0 != format || !sizes || volume != matches!(role, Role::Air | Role::Alpha) {
            once!(?role, format = of.Format.0, "no stand-in for the indirect light: another image");
            if without_depth(&of, image) {
                crate::ambient::note_miss(MissNote::Bound);
                return true;
            }
            if role == Role::Miss {
                crate::ambient::note_miss(MissNote::NotReady);
            }
            return false;
        }
        let stencil_resolved = stencil_cand.and_then(|(_, slot, offset, table, _, view)| {
            let h = self.ambient_table_handle(list, heap_key, host_heap, staged_here, slot, offset, table, &view)?;
            Some((h, (slot, offset)))
        });
        let stencil = stencil_resolved.map(|(h, _)| h);
        let stencil_at = stencil_resolved.map(|(_, at)| at);
        let ran = crate::ambient::after(list, role, &Views {
            image,
            depth,
            stencil,
            size: [of.Width as u32, of.Height],
            slices: u32::from(of.DepthOrArraySize),
            depth_size: [seen.Width as u32, seen.Height],
            image_at,
            depth_at,
            stencil_at,
        });
        if ran && role == Role::Miss {
            crate::ambient::note_miss(MissNote::Ran(layer));
        }
        ran
    }
}

fn ambient_indirect_eligible(
    is_dispatch: bool,
    role: crate::ambient::Role,
    ambient_on: bool,
    alpha_on: bool,
) -> bool {
    is_dispatch
        && ambient_on
        && match role {
            crate::ambient::Role::Miss => true,
            crate::ambient::Role::Alpha => alpha_on,
            _ => false,
        }
}

fn sky_gather_size_ok(width: u64, height: u32) -> bool {
    width == 2304 && (256..=1152).contains(&height) && height % 16 == 0
}

/// Returns true when a heap-pass slot was NOT written since the last pass,
/// its previously watched range `[watch.0, watch.1)` now overlaps a GPU-owned
/// (`taken`) buffer (e.g. a newly sized UAV buffer after a renderer reset,
/// `#3064`/`#5071`), and no registered buffer covers that range.
fn should_skip_stale_taken_slot(
    was_written: bool,
    watch: (u64, u64),
    touches_taken: impl FnOnce() -> bool,
    has_registered: impl FnOnce() -> bool,
) -> bool {
    if was_written || watch.1 <= watch.0 {
        return false;
    }
    touches_taken() && !has_registered()
}

#[cfg(test)]
mod stale_taken_slot_tests {
    use super::{Picked, Picks, should_skip_stale_taken_slot};

    #[test]
    fn skips_untouched_slot_overlapping_taken_without_registered_buffer() {
        assert!(should_skip_stale_taken_slot(false, (0x1000, 0x2000), || true, || false));
        assert!(!should_skip_stale_taken_slot(true, (0x1000, 0x2000), || panic!("must not check taken"), || panic!("must not check reg")));
        assert!(!should_skip_stale_taken_slot(false, (0x1000, 0x2000), || true, || true));
        assert!(!should_skip_stale_taken_slot(false, (0x1000, 0x2000), || false, || panic!("must not check reg")));
    }

    #[test]
    fn table_backed_placed_slot_defers_only_while_the_record_still_names_a_live_placed_buffer() {
        let watch = (0x3000, 0x4000);
        let mut picks = Picks::default();
        picks.replace(7, Some(Picked { copy: None, watch, window: false, entry: Some(4) }));
        assert!(picks.by_entry.get(&4).is_some_and(|e| e.contains(7)));
        assert!(picks.defer_taken(7, false, |_, _| true, |_, _| false, || true));
        assert!(!picks.defer_taken(7, false, |_, _| true, |_, _| false, || false));
        picks.replace(7, None);
        assert!(picks.by_entry.is_empty());
        assert!(picks.by_watch_small.is_empty());
        assert!(picks.by_watch_large.is_empty());
        assert!(picks.by_window.is_empty());
    }

    #[test]
    fn adjacent_taken_change_names_window_slots_only() {
        use crate::descriptor::stage::Changes;
        let watch = (0x7f_ff00, 0x80_0100);
        let mut picks = Picks::default();
        picks.replace(7, Some(Picked { copy: None, watch, window: true, entry: None }));
        picks.replace(8, Some(Picked { copy: None, watch, window: false, entry: None }));
        let mut slots = Vec::new();
        let grid = crate::shadow::window_watch(watch);
        let adjacent = (grid.0, grid.0 + 1);
        assert!(adjacent.1 <= watch.0);
        picks.name_changed(&mut slots, Changes { ranges: vec![adjacent], taken: vec![] });
        assert!(slots.is_empty());
        picks.name_changed(&mut slots, Changes { ranges: vec![adjacent], taken: vec![adjacent] });
        assert_eq!(slots, [7]);
        picks.replace(7, None);
        slots.clear();
        picks.name_changed(&mut slots, Changes { ranges: vec![adjacent], taken: vec![adjacent] });
        assert!(slots.is_empty());
    }
}

fn miss_clear_asked(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

fn rays_image<T>(usual: Option<T>, mut others: impl Iterator<Item = (T, bool)>) -> Option<T> {
    usual.or_else(|| others.find(|(_, fits)| *fits).map(|(view, _)| view))
}

fn sky_miss_should_skip(
    skip_enabled: bool,
    rt_active: bool,
    specular_on: bool,
    role: Option<crate::ambient::Role>,
    layer: u32,
) -> bool {
    skip_enabled
        && !rt_active
        && !specular_on
        && role == Some(crate::ambient::Role::Miss)
        && matches!(layer, crate::ambient::MISS_OPAQUE | crate::ambient::MISS_ALPHA)
}

fn is_resolve_stencil_view(view: Option<&View>) -> bool {
    let resolved = view.map(|v| crate::descriptor::host::placed_texture(v).unwrap_or_else(|| v.clone()));
    match resolved {
        Some(View::Shader(_, Some(d))) => {
            d[1] == 4 && matches!(crate::resource::pc_format(d[0]), 22 | 47)
        }
        _ => false,
    }
}

fn is_resolve_stencil_resource(d: &D3D12_RESOURCE_DESC, width: u64, height: u32) -> bool {
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
        DXGI_FORMAT_R24G8_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS,
    };
    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && d.SampleDesc.Count == 1
        && d.Width == width
        && d.Height == height
        && matches!(
            d.Format,
            DXGI_FORMAT_R32G8X24_TYPELESS
                | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                | DXGI_FORMAT_R24G8_TYPELESS
                | DXGI_FORMAT_D24_UNORM_S8_UINT
        )
}

#[derive(Clone, Copy)]
struct BuiltCheck {
    part: u64,
    list: u64,
    live: u64,
    heap: usize,
    moved: [u64; 3],
    title_null: u32,
    slot_table_gen: u64,
}

fn ambient_built_word(
    slots: &[SlotTable],
    persistent: &PersistentBuilt,
    slot: u8,
    offset: u32,
    table: u64,
    check: BuiltCheck,
    writes_of: impl FnOnce(u32) -> u64,
) -> Option<u32> {
    if !offset.is_multiple_of(8) {
        return None;
    }
    let s = slots
        .get(usize::from(slot))
        .filter(|s| s.state_gen == check.slot_table_gen && s.table == table)?;
    let (built, writes) = match s.described {
        Described::Transient(_) => (&*s.built, 0),
        Described::Persistent(i) => (persistent.get(i)?, writes_of(i)),
        Described::None => return None,
    };
    let fresh = built.made
        && built.part == check.part
        && built.list == check.list
        && built.live == check.live
        && built.heap == check.heap
        && built.writes == writes
        && built.counts.moved == check.moved;
    if !fresh {
        return None;
    }
    let k = (offset / 8) as usize;
    let &word = built.words.get(k)?;
    if word == check.title_null {
        return None;
    }
    let &at_i = built.at.get(k).filter(|&&i| i > 0)?;
    let entry_idx = usize::from(at_i - 1);
    let &meta = built.entries.get(entry_idx)?;
    if !built.records.get(entry_idx).is_some_and(|r| *r != NO_RECORD) {
        return None;
    }
    ((meta & ENTRY_BYTES) == 0 && matches!(Own::of(meta), Own::None | Own::View)).then_some(word)
}

#[inline]
fn sized_for(count: u32, words: usize, at: usize) -> bool {
    words == count.max(1) as usize && at == words
}

#[inline]
fn vertices_fit(first: u32, count: u32, stride: u64, size: u64) -> bool {
    (u64::from(first) + u64::from(count))
        .checked_mul(stride)
        .is_some_and(|len| len <= size)
}

/// Whether any shader stage in `p` belongs to the visibility culling chain (`crate::cullfirst`).
#[inline]
/// Selects `(position, uv, uv_format)` from per-vertex IA input elements for `V4-D1`
/// OMM capture: prefers lowest `(slot, offset)` 3/4-component position, then lowest
/// distinct `(slot, offset)` 2-component UV (falling back to packed `R16G16B16A16`
/// float/unorm UV pairs only when no 2-component UV is present).
fn omm_pick_ia_inputs(
    inputs: &[crate::pipeline::host::Input],
) -> Option<(crate::pipeline::host::Input, crate::pipeline::host::Input, crate::rt::omm::bake::UvFormat)> {
    use crate::rt::omm::bake::UvFormat;
    use windows::Win32::Graphics::Dxgi::Common::*;

    let is_pos = |fmt: u32| {
        matches!(
            DXGI_FORMAT(fmt as i32),
            DXGI_FORMAT_R32G32B32_FLOAT
                | DXGI_FORMAT_R32G32B32A32_FLOAT
                | DXGI_FORMAT_R16G16B16A16_FLOAT
                | DXGI_FORMAT_R16G16B16A16_UNORM
                | DXGI_FORMAT_R16G16B16A16_SNORM
                | DXGI_FORMAT_R10G10B10A2_UNORM
        )
    };
    let uv2 = |fmt: u32| match DXGI_FORMAT(fmt as i32) {
        DXGI_FORMAT_R32G32_FLOAT => Some(UvFormat::F32x2),
        DXGI_FORMAT_R16G16_FLOAT => Some(UvFormat::F16x2),
        DXGI_FORMAT_R16G16_UNORM => Some(UvFormat::U16Unorm2),
        DXGI_FORMAT_R16G16_SNORM => Some(UvFormat::I16Snorm2),
        _ => None,
    };
    let uv4_fallback = |fmt: u32| match DXGI_FORMAT(fmt as i32) {
        DXGI_FORMAT_R16G16B16A16_FLOAT => Some(UvFormat::F16x2),
        DXGI_FORMAT_R16G16B16A16_UNORM => Some(UvFormat::U16Unorm2),
        _ => None,
    };

    let pos = inputs
        .iter()
        .copied()
        .filter(|e| !e.per_instance && e.slot < 32 && is_pos(e.format))
        .min_by_key(|e| (e.slot, e.offset))?;
    let uv = inputs
        .iter()
        .copied()
        .filter(|e| !e.per_instance && e.slot < 32 && (e.slot, e.offset) != (pos.slot, pos.offset))
        .filter_map(|e| uv2(e.format).map(|f| (e, f)))
        .min_by_key(|(e, _)| (e.slot, e.offset))
        .or_else(|| {
            inputs
                .iter()
                .copied()
                .filter(|e| !e.per_instance && e.slot < 32 && (e.slot, e.offset) != (pos.slot, pos.offset))
                .filter_map(|e| uv4_fallback(e.format).map(|f| (e, f)))
                .min_by_key(|(e, _)| (e.slot, e.offset))
        })?;
    Some((pos, uv.0, uv.1))
}

/// Whether a concrete `Texture2D` SRV format carries an alpha channel suitable for
/// `rt::omm::bake` (`alpha_channel = 3`, excluding normal-map/scalar formats like BC4/BC5/R8G8).
fn omm_format_has_alpha(fmt: DXGI_FORMAT) -> bool {
    use windows::Win32::Graphics::Dxgi::Common::*;
    matches!(
        fmt,
        DXGI_FORMAT_BC1_UNORM
            | DXGI_FORMAT_BC1_UNORM_SRGB
            | DXGI_FORMAT_BC2_UNORM
            | DXGI_FORMAT_BC2_UNORM_SRGB
            | DXGI_FORMAT_BC3_UNORM
            | DXGI_FORMAT_BC3_UNORM_SRGB
            | DXGI_FORMAT_BC7_UNORM
            | DXGI_FORMAT_BC7_UNORM_SRGB
            | DXGI_FORMAT_R8G8B8A8_UNORM
            | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
            | DXGI_FORMAT_R8G8B8A8_SNORM
            | DXGI_FORMAT_B8G8R8A8_UNORM
            | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
            | DXGI_FORMAT_R16G16B16A16_FLOAT
            | DXGI_FORMAT_R16G16B16A16_UNORM
            | DXGI_FORMAT_R16G16B16A16_SNORM
            | DXGI_FORMAT_R32G32B32A32_FLOAT
            | DXGI_FORMAT_R10G10B10A2_UNORM
            | DXGI_FORMAT_B5G5R5A1_UNORM
            | DXGI_FORMAT_B4G4R4A4_UNORM
            | DXGI_FORMAT_A8_UNORM
    )
}

/// Extracts `(dxgi_format, stride)` from a read-only buffer SRV descriptor.
fn omm_srv_buffer_meta(view: &View) -> Option<(u32, u32)> {
    const BUFFER: u32 = 1;
    let words: &[u32; 10] = match view {
        View::Shader(_, Some(desc)) => desc,
        View::Placed(false, resource, desc) if resource[0] == BUFFER => desc[..10].try_into().ok()?,
        _ => return None,
    };
    let mut w = *words;
    w[0] = crate::resource::pc_format(w[0]);
    // SAFETY: 40 bytes in `D3D12_SHADER_RESOURCE_VIEW_DESC`'s layout (matches `descriptor::host::srv_desc`).
    let desc = unsafe {
        std::ptr::from_ref(&w)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    };
    if desc.ViewDimension != D3D12_SRV_DIMENSION_BUFFER {
        return None;
    }
    // SAFETY: `ViewDimension == D3D12_SRV_DIMENSION_BUFFER`.
    let buf = unsafe { desc.Anonymous.Buffer };
    let fmt = desc.Format.0 as u32;
    let stride = if buf.StructureByteStride > 0 {
        buf.StructureByteStride
    } else if (buf.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0) != 0 {
        4
    } else {
        crate::resource::element(fmt).map_or(0, |(b, _)| b as u32)
    };
    Some((fmt, stride))
}

#[allow(clippy::too_many_arguments)]
fn omm_source_generation(
    pos_stride: u32,
    uv_title_va: u64,
    uv_gpu_va: u64,
    uv_buf_bytes: u64,
    uv_stride: u32,
    uv_offset: u32,
    uv_format: u32,
    alpha_res: usize,
    alpha_tex_ptr: usize,
    alpha_srv_ptr: u64,
) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0100_0000_01b3);
    };
    mix(&mut h, u64::from(pos_stride));
    mix(&mut h, uv_title_va);
    mix(&mut h, uv_gpu_va);
    mix(&mut h, uv_buf_bytes);
    mix(&mut h, u64::from(uv_stride) | (u64::from(uv_offset) << 32));
    mix(&mut h, u64::from(uv_format));
    mix(&mut h, alpha_res as u64);
    mix(&mut h, alpha_tex_ptr as u64);
    mix(&mut h, alpha_srv_ptr);
    if h == 0 { 1 } else { h }
}

const OMM_TLS_CACHE_LEN: usize = 128;

thread_local! {
    static OMM_SEEN_BUFS: std::cell::RefCell<[(u64, u64); OMM_TLS_CACHE_LEN]> =
        const { std::cell::RefCell::new([(0, 0); OMM_TLS_CACHE_LEN]) };
    static OMM_SEEN_VERTS: std::cell::RefCell<[(u64, u64); OMM_TLS_CACHE_LEN]> =
        const { std::cell::RefCell::new([(0, 0); OMM_TLS_CACHE_LEN]) };
}

#[inline]
fn omm_tls_slot(key: u64) -> usize {
    (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 57) as usize & (OMM_TLS_CACHE_LEN - 1)
}

fn omm_note_observed_buf_cached(va: u64, len: u64, dxgi_fmt: u32, stride: u32, mesh: bool) {
    let tag = len
        .rotate_left(7)
        ^ u64::from(dxgi_fmt)
        ^ (u64::from(stride) << 32)
        ^ (u64::from(mesh) << 63);
    let already = OMM_SEEN_BUFS.with_borrow_mut(|cache| {
        let slot = &mut cache[omm_tls_slot(va)];
        if *slot == (va, tag) {
            true
        } else {
            *slot = (va, tag);
            false
        }
    });
    if !already {
        crate::rt::omm::note_observed_draw_buffer(va, len, dxgi_fmt, stride, mesh);
    }
}

fn omm_tls_vertex_hit(vertex_va: u64, generation: u64) -> bool {
    OMM_SEEN_VERTS.with_borrow(|cache| cache[omm_tls_slot(vertex_va)] == (vertex_va, generation))
}

fn omm_tls_vertex_store(vertex_va: u64, generation: u64) {
    OMM_SEEN_VERTS.with_borrow_mut(|cache| cache[omm_tls_slot(vertex_va)] = (vertex_va, generation));
}

#[cold]
#[inline(never)]
fn note_indirect_ser_fallback_cold(
    p: &HostPipeline,
    max: u32,
    has_count: bool,
    split_in_parts: bool,
    native_override: bool,
) {
    use crate::shader_replace::{IndirectSerDecision, plan_indirect_ser};
    match plan_indirect_ser(true, max, has_count, split_in_parts, native_override, false) {
        IndirectSerDecision::FallbackToCompute(reason) => {
            tracing::debug_span!("ser_indirect").in_scope(|| {
                once!(
                    p.name_id,
                    ?reason,
                    "DXR 1.2 SER indirect dispatch failed closed to SM 6.6/6.9 compute PSO (guest [gx, gy, gz] args)"
                );
            });
        }
        IndirectSerDecision::DispatchRays => {
            debug_assert!(false, "plan_indirect_ser returned DispatchRays without a GPU arg converter");
        }
    }
}

fn is_cull_chain_pipeline(p: &HostPipeline) -> bool {
    p.stages.iter().any(|s| s.shader.cull)
}

/// Parses `HostPipeline::state` (populated in `diagnostics` builds) to detect
/// depth-write-disabled non-additive alpha blending for `crate::fsr_reactive`.
/// Returns `false` when `state` is empty (release builds rely on `after_title_copy`
/// or `LARP_FSR_REACTIVE_BEFORE=<hash>` until coordinator adds `HostPipeline::alpha_blend`).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn is_fsr_alpha_blend_state(state: &str) -> bool {
    if state.is_empty() {
        return false;
    }
    let no_depth_write = state.contains("write 0 ");
    let Some(blend_idx) = state.find("blend true ") else {
        return false;
    };
    let tail = &state[blend_idx..];
    // D3D12_BLEND_ONE == 2; `src 2 dst 2` is pure additive glow/particles, not alpha blend.
    let additive = tail.contains("src 2 dst 2 ");
    no_depth_write && !additive
}

/// W3 (`#6870`): Detects the top-left health heart sprite in Scaleform's 768-byte CBV
/// so `hud_radar_group == 2` (set after the bottom-left minimap + clock/mouse glyph)
/// exits cleanly before the heart sprite draws.
pub(crate) fn should_exit_hud_radar_group(state: u8, cbv_head: &[u8; 32]) -> bool {
    if state != 2 {
        return false;
    }
    let sx = f32::from_le_bytes([cbv_head[0], cbv_head[1], cbv_head[2], cbv_head[3]]);
    let tx = f32::from_le_bytes([cbv_head[12], cbv_head[13], cbv_head[14], cbv_head[15]]);
    let sy = f32::from_le_bytes([cbv_head[20], cbv_head[21], cbv_head[22], cbv_head[23]]);
    let ty = f32::from_le_bytes([cbv_head[28], cbv_head[29], cbv_head[30], cbv_head[31]]);
    if !sx.is_finite() || !sy.is_finite() || !tx.is_finite() || !ty.is_finite() {
        return false;
    }
    // Top-left quadrant in D3D12 NDC (`tx < -0.1, ty > 0.1`) with small sprite scale (< 0.5).
    tx < -0.1 && ty > 0.1 && sx.abs() < 0.5 && sy.abs() < 0.5
}

/// Packs `(opaque, glass, water)` reflection sampling rates (3 bits each) for `REFLECTION_RATES`.
#[inline]
pub(crate) const fn pack_reflection_rates(opaque: u32, glass: u32, water: u32) -> u32 {
    (opaque & 7) | ((glass & 7) << 4) | ((water & 7) << 8)
}

/// Parses optional `LARP_REFLECTION_RATES=o,g,w` override (default `(7, 7, 7)` adaptive high).
pub(crate) fn parse_reflection_rates(raw: Option<&str>) -> u32 {
    const DEFAULT: u32 = pack_reflection_rates(7, 7, 7);
    let Some(text) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT;
    };
    let mut parts = text.split(',').filter_map(|p| p.trim().parse::<u32>().ok());
    let Some(o) = parts.next() else {
        return DEFAULT;
    };
    let g = parts.next().unwrap_or(o);
    let w = parts.next().unwrap_or(g);
    pack_reflection_rates(o, g, w)
}

/// Live `REFLECTION_RATES` user-data word: `0` unless both `LARP_REFLECTION_QUALITY=1`
/// and DLSS Ray Reconstruction (`crate::dlss::rr_active()`) are active.
#[inline]
fn reflection_rates_word() -> u32 {
    if !larp_shader::emit::reflection_quality() || !crate::dlss::rr_active() {
        return 0;
    }
    static RATES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *RATES.get_or_init(|| parse_reflection_rates(std::env::var("LARP_REFLECTION_RATES").ok().as_deref()))
}

#[inline]
pub(crate) const fn pack_reflection_size(width: u32, height: u32) -> u32 {
    (width & 0xFFFF) | ((height & 0xFFFF) << 16)
}

#[cfg(test)]
mod r2_integration_tests {
    use super::*;

    fn make_cbv(sx: f32, tx: f32, sy: f32, ty: f32) -> [u8; 32] {
        let mut buf = [0u8; 32];
        buf[0..4].copy_from_slice(&sx.to_le_bytes());
        buf[12..16].copy_from_slice(&tx.to_le_bytes());
        buf[20..24].copy_from_slice(&sy.to_le_bytes());
        buf[28..32].copy_from_slice(&ty.to_le_bytes());
        buf
    }

    #[test]
    fn hud_radar_group_exits_on_top_left_heart_sprite_not_bottom_left_clock() {
        // Bottom-left clock/mouse glyph (ty < 0): stays in radar group.
        let clock = make_cbv(0.08, -0.82, 0.12, -0.78);
        assert!(!should_exit_hud_radar_group(2, &clock));
        // Top-left health heart sprite (tx < -0.1, ty > 0.1, small scale): exits radar group!
        let heart = make_cbv(0.06, -0.88, 0.09, 0.84);
        assert!(should_exit_hud_radar_group(2, &heart));
        // State 0 or 1 never exits via this heuristic.
        assert!(!should_exit_hud_radar_group(0, &heart));
        assert!(!should_exit_hud_radar_group(1, &heart));
        // Fullscreen quad covering top-left corner does not trigger exit.
        let fullscreen = make_cbv(1.0, -0.5, 1.0, 0.5);
        assert!(!should_exit_hud_radar_group(2, &fullscreen));
    }

    #[test]
    fn reflection_rates_and_size_packing_match_lower_reflections_abi() {
        assert_eq!(pack_reflection_rates(7, 7, 7), 0x777);
        assert_eq!(pack_reflection_rates(5, 6, 7), 0x765);
        assert_eq!(parse_reflection_rates(None), 0x777);
        assert_eq!(parse_reflection_rates(Some("5,6,7")), 0x765);
        assert_eq!(parse_reflection_rates(Some("6")), 0x666);
        assert_eq!(parse_reflection_rates(Some("bad")), 0x777);
        assert_eq!(pack_reflection_size(2560, 1440), 2560 | (1440 << 16));
    }

    #[test]
    fn fsr_alpha_blend_state_distinguishes_alpha_from_additive_and_opaque() {
        assert!(!is_fsr_alpha_blend_state(""));
        assert!(!is_fsr_alpha_blend_state("depth true write 1 func 4; blend false src 2 dst 1 op 1 mask 0xf"));
        assert!(!is_fsr_alpha_blend_state("depth true write 0 func 4; blend true src 2 dst 2 op 1 mask 0xf"));
        assert!(is_fsr_alpha_blend_state("depth true write 0 func 4; blend true src 5 dst 6 op 1 mask 0xf"));
    }

    #[test]
    fn sync_packed_shifts_repacks_stale_slots_and_preserves_heap_bytes() {
        use larp_shader::emit::{
            BYTES_IN_HEAP, BYTES_PLACE, SHIFT_STRUCTURE, TABLE_SHIFT_SHIFT, TABLE_STRUCTURE,
        };

        let mut built = Built::default();
        built.word_len = 4;
        // slot 0: dynamic slot 100 with initial shift 4
        // slot 1: dynamic slot 101 with initial shift 0
        // slot 2: BYTES_IN_HEAP with off-16 BYTES_PLACE=2 (8 bytes)
        // slot 3: UNBUILT deferred slot
        let w0_init = 100u32 | (1u32 << TABLE_SHIFT_SHIFT);
        let w1_init = 101u32;
        let w2_heap = BYTES_IN_HEAP | (2u32 << BYTES_PLACE.trailing_zeros()) | 0x42;
        built.words = vec![w0_init, w1_init, w2_heap, 0];
        built.entries = vec![
            0 | ENTRY_CARRIABLE | ENTRY_PACKED_SHIFT,
            1 | ENTRY_CARRIABLE,
            2 | ENTRY_CARRIABLE | ENTRY_BYTES,
            3 | UNBUILT | OWED,
        ];
        built.slot_chunk = 0x1234;
        built.slot_mask = 0x1;
        built.has_packed_shift = true;
        built.shift_epoch = 1;

        // Epoch bumped due to unrelated slot: no words changed, `shift_epoch` advances cleanly.
        let changed = sync_packed_shifts_with(&mut built, 2, |slot| match slot {
            100 => 4,
            101 => 0,
            _ => 0,
        });
        assert!(!changed);
        assert_eq!(built.shift_epoch, 2);
        assert_eq!(built.slot_chunk, 0);
        assert_eq!(built.slot_mask, 0);
        assert!(built.has_packed_shift);
        assert_eq!(built.words[0], w0_init);
        assert_eq!(built.words[2], w2_heap);

        // Slot 100 changes shift 4 -> 12 and slot 101 becomes SHIFT_STRUCTURE.
        let changed2 = sync_packed_shifts_with(&mut built, 3, |slot| match slot {
            100 => 12,
            101 => SHIFT_STRUCTURE,
            _ => 0,
        });
        assert!(changed2);
        assert_eq!(built.shift_epoch, 3);
        assert_eq!(built.words[0], 100u32 | (3u32 << TABLE_SHIFT_SHIFT));
        assert_eq!(built.words[1], 101u32 | TABLE_STRUCTURE);
        assert_eq!(built.words[2], w2_heap);
        assert_ne!(built.entries[0] & ENTRY_PACKED_SHIFT, 0);
        assert_ne!(built.entries[1] & ENTRY_PACKED_SHIFT, 0);
        assert!(built.has_packed_shift);

        // Both return to shift 0 -> `has_packed_shift` clears cleanly.
        let changed3 = sync_packed_shifts_with(&mut built, 4, |_| 0);
        assert!(changed3);
        assert_eq!(built.words[0], 100u32);
        assert_eq!(built.words[1], 101u32);
        assert_eq!(built.entries[0] & ENTRY_PACKED_SHIFT, 0);
        assert_eq!(built.entries[1] & ENTRY_PACKED_SHIFT, 0);
        assert!(!built.has_packed_shift);
    }

    #[test]
    fn null_const_slot_entry_is_carriable_yet_list_owned() {
        let entry = Entry {
            word: 42,
            owed: false,
            lasts: Lasts::List,
            own: Own::None,
            domain: 0,
            list_dynamic: true,
        };
        let packed_e = walked(0, &entry, false, false);
        assert_ne!(packed_e & ENTRY_CARRIABLE, 0, "null_const_slot must carry within the same list");
        assert_ne!(packed_e & ENTRY_LIST_DYNAMIC, 0, "null_const_slot must mark ENTRY_LIST_DYNAMIC");
        assert!(entry_is_list_owned(packed_e), "null_const_slot must prevent cross-list persistent reuse");

        let staged_e = walked(
            0,
            &Entry {
                word: 99,
                owed: false,
                lasts: Lasts::List,
                own: Own::None,
                domain: 1,
                list_dynamic: false,
            },
            false,
            false,
        );
        assert!(!entry_is_list_owned(staged_e), "staged entry remains cross-list reusable");
    }

    #[test]
    fn small_inline_copy_and_zero_helpers_match_std() {
        const SENTINEL32: u32 = 0xDEAD_BEEF;
        const SENTINEL16: u16 = 0xBEEF;
        const SENTINEL64: u64 = 0xDEAD_BEEF_CAFE_BABE;
        for n in 0..=40usize {
            let src: Vec<u32> = (0..n).map(|i| 0x1000_0000 ^ (i as u32).wrapping_mul(0x9E37_79B1)).collect();
            let mut dst = vec![SENTINEL32; n + 2];
            unsafe { copy_u32_seq_inline(src.as_ptr(), dst.as_mut_ptr().add(1), n) };
            assert_eq!(dst[0], SENTINEL32);
            assert_eq!(&dst[1..=n], src.as_slice(), "copy_u32_seq_inline n={n}");
            assert_eq!(dst[n + 1], SENTINEL32);

            let mut z32 = vec![SENTINEL32; n + 2];
            unsafe { zero_u32_inline(z32.as_mut_ptr().add(1), n) };
            assert_eq!(z32[0], SENTINEL32);
            assert!(z32[1..=n].iter().all(|&v| v == 0), "zero_u32_inline n={n}");
            assert_eq!(z32[n + 1], SENTINEL32);

            let mut f32v = vec![SENTINEL32; n + 2];
            fill_u32_inline(&mut f32v[1..=n], 0x1234_5678);
            assert_eq!(f32v[0], SENTINEL32);
            assert!(f32v[1..=n].iter().all(|&v| v == 0x1234_5678), "fill_u32_inline n={n}");
            assert_eq!(f32v[n + 1], SENTINEL32);

            let mut z16 = vec![SENTINEL16; n + 2];
            unsafe { zero_u16_inline(z16.as_mut_ptr().add(1), n) };
            assert_eq!(z16[0], SENTINEL16);
            assert!(z16[1..=n].iter().all(|&v| v == 0), "zero_u16_inline n={n}");
            assert_eq!(z16[n + 1], SENTINEL16);

            let mut z64 = vec![SENTINEL64; n + 2];
            zero_u64_inline(&mut z64[1..=n]);
            assert_eq!(z64[0], SENTINEL64);
            assert!(z64[1..=n].iter().all(|&v| v == 0), "zero_u64_inline n={n}");
            assert_eq!(z64[n + 1], SENTINEL64);
        }
    }

    #[test]
    fn fsr_reactive_capture_only_active_when_amd_fsr_can_run() {
        use crate::dlss::{DITTO, DLSS, DLSS_RR, FSR, OWN, XESS};
        assert!(!fsr_reactive_upscaler_needs_capture(DLSS, true, true));
        assert!(!fsr_reactive_upscaler_needs_capture(DLSS_RR, true, true));
        assert!(!fsr_reactive_upscaler_needs_capture(XESS, false, true));
        assert!(!fsr_reactive_upscaler_needs_capture(DITTO, false, true));
        assert!(!fsr_reactive_upscaler_needs_capture(FSR, true, false));
        assert!(fsr_reactive_upscaler_needs_capture(FSR, true, true));
        assert!(fsr_reactive_upscaler_needs_capture(FSR, false, true));
        // `OWN` only falls back to AMD FSR inside `dlss::create_context` when NGX is absent.
        assert!(!fsr_reactive_upscaler_needs_capture(OWN, true, true));
        assert!(fsr_reactive_upscaler_needs_capture(OWN, false, true));
        assert!(!fsr_reactive_upscaler_needs_capture(OWN, false, false));
    }

    #[test]
    fn omm_ia_input_and_alpha_format_selection_matches_bake_contract() {
        use crate::pipeline::host::Input;
        use crate::rt::omm::bake::UvFormat;
        use windows::Win32::Graphics::Dxgi::Common::*;

        let inputs = [
            Input { slot: 1, offset: 0, format: DXGI_FORMAT_R16G16_UNORM.0 as u32, per_instance: false },
            Input { slot: 0, offset: 12, format: DXGI_FORMAT_R16G16B16A16_SNORM.0 as u32, per_instance: false },
            Input { slot: 0, offset: 0, format: DXGI_FORMAT_R32G32B32_FLOAT.0 as u32, per_instance: false },
            Input { slot: 2, offset: 0, format: DXGI_FORMAT_R32G32_FLOAT.0 as u32, per_instance: true },
        ];
        let (pos, uv, fmt) = omm_pick_ia_inputs(&inputs).expect("pos + uv2");
        assert_eq!((pos.slot, pos.offset), (0, 0));
        assert_eq!((uv.slot, uv.offset, fmt), (1, 0, UvFormat::U16Unorm2));

        // Packed UV0+UV1 fallback when no 2-component UV exists (ignores SNORM tangent).
        let packed = [
            Input { slot: 0, offset: 0, format: DXGI_FORMAT_R32G32B32_FLOAT.0 as u32, per_instance: false },
            Input { slot: 0, offset: 12, format: DXGI_FORMAT_R16G16B16A16_SNORM.0 as u32, per_instance: false },
            Input { slot: 0, offset: 20, format: DXGI_FORMAT_R16G16B16A16_FLOAT.0 as u32, per_instance: false },
        ];
        let (_, uv_p, fmt_p) = omm_pick_ia_inputs(&packed).expect("packed uv4 fallback");
        assert_eq!((uv_p.offset, fmt_p), (20, UvFormat::F16x2));

        // Rejects 2D-only UI inputs with no 3D/4D position.
        let ui = [
            Input { slot: 0, offset: 0, format: DXGI_FORMAT_R32G32_FLOAT.0 as u32, per_instance: false },
            Input { slot: 0, offset: 8, format: DXGI_FORMAT_R32G32_FLOAT.0 as u32, per_instance: false },
        ];
        assert!(omm_pick_ia_inputs(&ui).is_none());

        assert!(omm_format_has_alpha(DXGI_FORMAT_BC1_UNORM));
        assert!(omm_format_has_alpha(DXGI_FORMAT_BC3_UNORM_SRGB));
        assert!(omm_format_has_alpha(DXGI_FORMAT_BC7_UNORM));
        assert!(omm_format_has_alpha(DXGI_FORMAT_R8G8B8A8_UNORM));
        assert!(omm_format_has_alpha(DXGI_FORMAT_A8_UNORM));
        assert!(!omm_format_has_alpha(DXGI_FORMAT_BC5_UNORM));
        assert!(!omm_format_has_alpha(DXGI_FORMAT_BC4_UNORM));
        assert!(!omm_format_has_alpha(DXGI_FORMAT_R8G8_UNORM));
        assert!(!omm_format_has_alpha(DXGI_FORMAT_B8G8R8X8_UNORM));

        let g1 = omm_source_generation(16, 0x1000, 0x2000, 512, 8, 0, 1, 10, 20, 30);
        let g2 = omm_source_generation(16, 0x1000, 0x2000, 512, 8, 0, 1, 11, 20, 30);
        assert_ne!(g1, 0);
        assert_ne!(g2, 0);
        assert_ne!(g1, g2);
    }
}
