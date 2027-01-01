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

mod table_reuse;
mod v2_bind;
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

mod heap_mirror;
mod indirect;
mod logical_state;
mod mdei;
pub(crate) mod omm;
mod readable;
mod rt_drop;
mod sent;

use self::heap_mirror::*;
use self::indirect::*;
use self::mdei::*;
#[cfg(test)]
use self::omm::*;
use self::readable::*;
use self::rt_drop::*;
use self::sent::*;

pub(crate) use self::heap_mirror::{
    HEAP_BUFFER_MICROS, HEAP_BUFFER_PASSES, HEAP_PASS_VIEWS, HEAP_PASS_WHY,
    kick_async_heap_pass_at_frame_begin, prewarm_heap_pass_tick, wait_async_heap_pass_for_submit,
};
#[cfg(feature = "diagnostics")]
pub(crate) use self::heap_mirror::HEAP_SWEEP_FOUND;
pub use self::heap_mirror::set_defer_heap_pass;
pub(crate) use self::indirect::IndirectOutcome;
pub(crate) use self::logical_state::LogicalState;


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
const FF_DEFERRABLE_MASK: u16 = FF_BLEND | FF_STENCIL | FF_DEPTH_BOUNDS;

/// Fixed-function OM registers (`FF_BLEND | FF_STENCIL | FF_DEPTH_BOUNDS`) that a
/// bound PSO may observe. Unknown metadata always fails closed to [`Self::ALL`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PsoFfReads(u16);

impl PsoFfReads {
    const NONE: Self = Self(0);
    const ALL: Self = Self(FF_DEFERRABLE_MASK);
}

/// Derives observable OM fixed-function registers directly from the precomputed
/// 3-bit `HostPipeline::ff_reads` mask (PEG-7 Release enablement: O(1), zero
/// string scanning, active in both Release and diagnostics builds).
#[inline]
fn pso_ff_reads_from_bits(bits: u8) -> PsoFfReads {
    let mut reads = 0u16;
    if (bits & crate::pipeline::host::FF_READ_BLEND) != 0 {
        reads |= FF_BLEND;
    }
    if (bits & crate::pipeline::host::FF_READ_STENCIL) != 0 {
        reads |= FF_STENCIL;
    }
    if (bits & crate::pipeline::host::FF_READ_DEPTH_BOUNDS) != 0 {
        reads |= FF_DEPTH_BOUNDS;
    }
    PsoFfReads(reads)
}

#[inline]
fn pso_ff_reads(hp: &HostPipeline) -> PsoFfReads {
    if hp.compute {
        return PsoFfReads::NONE;
    }
    pso_ff_reads_from_bits(hp.ff_reads)
}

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

/// Non-faulting L1D software prefetch hint (`prefetcht0` on x86-64).
#[inline(always)]
fn prefetch_t0<T>(ptr: *const T) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: x86 `prefetcht0` is a non-faulting hint even on unmapped addresses.
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(ptr.cast::<i8>());
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = ptr;
}

/// Prefetches `Built` cache lines 0 (`made..shift_epoch`), 1 (`chunk..has_bytes`),
/// and 2 (`counts`, `owing_lo`, `owing_hi`).
#[cfg(any(not(feature = "diagnostics"), test))]
#[inline(always)]
fn prefetch_built_cl0_cl1(b: &Built) {
    let p: *const Built = b;
    prefetch_t0(p);
    // `Built` is `#[repr(C, align(64))]` with CL1 (`chunk`, `offset`, `word_len`,
    // `mirror_epoch`, `mirror_first`, `mirror_count`, `has_bytes`) at byte offset 64
    // and CL2 (`counts`, `owing_lo`, `owing_hi`) at byte offset 128.
    prefetch_t0(p.cast::<u8>().wrapping_add(64));
    prefetch_t0(p.cast::<u8>().wrapping_add(128));
}

#[inline(never)]
fn ensure_dir_pin_slow(pin: &mut Option<crate::shadow::DirPin>) {
    *pin = crate::shadow::dir_pin();
}

#[inline(always)]
fn ensure_dir_pin(pin: &mut Option<crate::shadow::DirPin>) {
    if pin.is_none() {
        ensure_dir_pin_slow(pin);
    }
}

const MADE_INLINE_SLOTS: usize = 16;

// Stage 0 counters for `NS3-3.3` SM 6.6 direct `RootType::Table` bypass (`LARP_DIRECT_SM66_BINDLESS=1`).
static SM66_DIRECT_TABLE_SKIPS: AtomicU64 = AtomicU64::new(0);
static SM66_DIRECT_DRAWS: AtomicU64 = AtomicU64::new(0);
static SM66_FALLBACK_DRAWS: AtomicU64 = AtomicU64::new(0);

/// Returns `(sm66_direct_table_skips, sm66_direct_draws, sm66_fallback_draws)`.
#[inline(always)]
pub(crate) fn sm66_direct_stats() -> (u64, u64, u64) {
    (
        SM66_DIRECT_TABLE_SKIPS.load(Ordering::Relaxed),
        SM66_DIRECT_DRAWS.load(Ordering::Relaxed),
        SM66_FALLBACK_DRAWS.load(Ordering::Relaxed),
    )
}

#[inline(always)]
const fn direct_sm66_skip_allowed(
    native_enabled: bool,
    bypass_ready: bool,
    indirected_enabled: bool,
    shader_direct: bool,
    indirection_disabled: bool,
    shader_indirection_disabled: bool,
) -> bool {
    if !shader_direct {
        return false;
    }
    let wide_native =
        native_enabled && bypass_ready && indirection_disabled && shader_indirection_disabled;
    let capped_indirected =
        indirected_enabled && !indirection_disabled && !shader_indirection_disabled;
    wide_native || capped_indirected
}

#[inline(always)]
fn direct_sm66_active() -> bool {
    if !larp_shader::emit::direct_sm66_bindless() {
        return false;
    }
    direct_sm66_skip_allowed(
        crate::grc_flush::direct_sm66_native_enabled(),
        crate::descriptor::indirection::direct_bindless_bypass_ready(),
        crate::grc_flush::direct_sm66_indirected_enabled(),
        true,
        !crate::descriptor::indirection::indirection_table_enabled(),
        !larp_shader::emit::indirection_table_enabled(),
    )
}

/// Classifies whether a stage bind may skip `table_lists` / `stage_lists` (`t252` staging)
/// under SM 6.6 direct bindless (`NS3-3.3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sm66TableBindAction {
    Legacy,
    SkipDirect,
    FallbackLegacy,
}

#[inline(always)]
const fn classify_sm66_table_bind(
    direct_sm66_on: bool,
    plan_lists: bool,
    has_tables_param: bool,
    has_table_used: bool,
    has_half_dwords: bool,
    old_shadows: bool,
    is_frameword_target: bool,
) -> Sm66TableBindAction {
    if !direct_sm66_on {
        return Sm66TableBindAction::Legacy;
    }
    if !plan_lists {
        if has_table_used {
            Sm66TableBindAction::SkipDirect
        } else {
            Sm66TableBindAction::Legacy
        }
    } else if has_tables_param || has_half_dwords || old_shadows || is_frameword_target {
        Sm66TableBindAction::FallbackLegacy
    } else {
        Sm66TableBindAction::SkipDirect
    }
}

/// Filters `made_mask` before emitting `RootType::Table` user-data dwords (`BNT-105`):
/// when `direct_sm66_on` is active and the stage has no `SLOT_TABLES` (`t252`) root SRV
/// (`!has_tables_param`), the compiled shader ignores `t252` and indexes `IndirectionTable`
/// (or the uncapped view heap directly) by `user_data[slot] >> 5`. Passing `t252` ring
/// `made_offsets` after `FallbackLegacy` would corrupt every table index for that stage.
#[inline(always)]
const fn made_mask_for_stage(
    direct_sm66_on: bool,
    has_tables_param: bool,
    made_mask: u64,
) -> u64 {
    if direct_sm66_on && !has_tables_param {
        0
    } else {
        made_mask
    }
}

#[cold]
#[inline(never)]
fn note_sm66_draw_cold(direct: bool) {
    let n = if direct {
        SM66_DIRECT_DRAWS.fetch_add(1, Ordering::Relaxed) + 1
    } else {
        SM66_FALLBACK_DRAWS.fetch_add(1, Ordering::Relaxed) + 1
    };
    if n == 1 || (n <= 65_536 && n.is_power_of_two()) || (direct && n % 65_536 == 0) {
        let (skips, draws, fallbacks) = sm66_direct_stats();
        tracing::info!(
            target: "larp_gpu::draw",
            sm66_direct_table_skips = skips,
            sm66_direct_draws = draws,
            sm66_fallback_draws = fallbacks,
            "draw: SM 6.6 direct bindless stage0 progress"
        );
    }
}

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

const BIND_FLAG_PACKED_T252: u8 = 1 << 0;
const BIND_FLAG_W4_STATS: u8 = 1 << 1;
#[cfg(not(feature = "diagnostics"))]
const BIND_FLAG_SHARED_READS: u8 = 1 << 2;
const BIND_FLAG_UNBUILT: u8 = 1 << 3;
const BIND_FLAG_INIT: u8 = 1 << 7;

/// Single-byte coalesced snapshot of immutable process-lifetime draw/bind flags,
/// replacing 5 separate `AtomicU8` loads and init branches across `bind_inner`,
/// `stand`, and `stand_build_fresh`.
#[inline(always)]
fn bind_flags() -> u8 {
    use std::sync::atomic::AtomicU8;
    static FLAGS: AtomicU8 = AtomicU8::new(0);
    let f = FLAGS.load(Ordering::Relaxed);
    if f != 0 {
        return f;
    }
    #[cold]
    #[inline(never)]
    fn init() -> u8 {
        let mut f = BIND_FLAG_INIT;
        if packed_t252_fast() {
            f |= BIND_FLAG_PACKED_T252;
        }
        if w4_stats_on_fast() {
            f |= BIND_FLAG_W4_STATS;
        }
        #[cfg(not(feature = "diagnostics"))]
        if shared_table_reads_enabled() {
            f |= BIND_FLAG_SHARED_READS;
        }
        if unbuilt_on() {
            f |= BIND_FLAG_UNBUILT;
        }
        FLAGS.store(f, Ordering::Relaxed);
        f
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
    if !crate::fsr_reactive::version_allowed() || !dlss_wanted_fast() {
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

/// Computes how many contiguous indirect rect argument records to batch-expand
/// on a `RectIndirectCache` miss (`LARP_BATCH_RECT_EXPAND=1`): expands up to
/// 128 contiguous GPU-owned `DRAW` (`stride` 16..=64, 4B-aligned) or `INDEXED`
/// (`stride == 20`) records in ONE compute dispatch so subsequent draws hit
/// `RectIndirectCache` with zero extra compute switches or clamp barriers.
#[inline]
fn batch_rect_expand_records(
    kind: u32,
    stride: u32,
    max: u32,
    has_count: bool,
    args_gpu_owned: bool,
    args_left_bytes: u64,
) -> u32 {
    const DRAW: u32 = 0;
    const INDEXED: u32 = 1;
    let eligible = max == 1
        && !has_count
        && args_gpu_owned
        && ((kind == DRAW && (16..=64).contains(&stride) && stride.is_multiple_of(4))
            || (kind == INDEXED && stride == 20));
    if eligible && args_left_bytes >= u64::from(stride) * 2 {
        (args_left_bytes / u64::from(stride)).min(128) as u32
    } else {
        max
    }
}

const RECT_INDIRECT_CACHE_SLOTS: usize = 16;
const CORNER_INDIRECT_CACHE_SLOTS: usize = 8;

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

/// The pixel shaders of the title's decoration bake and one-time LUT/blend
/// passes (`PS_BakeDecorations_*`, `PS_DecorationBlend_*`, env BRDF/area light/
/// hair phase LUT integration), by the first 16 hex digits of their hash as the
/// frame listings print it. Sorted ascending and deduplicated (54 entries;
/// expanded from `12 -> 54` after `09-darner` `c979c189`, `GPL-3.0-or-later`).
pub(crate) const BAKE_PIXEL_SHADERS: [&str; 54] = [
    "0007edff6531e906",
    "0ba011716ffeeff1",
    "0d1575a396dfe513",
    "0edaccc882262826",
    "1b86ffadd1d70850",
    "200e5eb0cebbf140",
    "22d21ee7c2852275",
    "24689a09d874e051",
    "280967ad158cee0b",
    "2a0d503ba0532798",
    "2f973dc467bf0cab",
    "3964e455e27fddc9",
    "3d06b40b32f88686",
    "561eb40c32c83e89",
    "59da4aa0a65c6016",
    "5c472b7d17c39392",
    "6af07ef558e10482",
    "6f6a36032a2d216d",
    "73b3a9e731ff74ec",
    "7a82c2fbe6210cac",
    "8074d76d7f0c03e9",
    "819a731eb173f901",
    "8864c47ffa13f837",
    "8919e24c5ce2816a",
    "897b94d801cf1470",
    "8992ac65c3b6b5eb",
    "89d63694dad16a7f",
    "8cc145f51766de80",
    "951789120fafbfc2",
    "994eedc5d4fa1201",
    "9b19067e90874b86",
    "9b6da9769b446f0b",
    "a30d910f4941e4b6",
    "a467d848ace5810d",
    "b7cfd8dda91ebb6b",
    "b948b9d8a45811ee",
    "bcc8d92a0bd59d1c",
    "c0a7fe77b1862e10",
    "cb4ff74d9289b601",
    "d126bcae5d5d8d26",
    "d6e34b82b70b7bb6",
    "e0325f8621199653",
    "e57d240d1baab608",
    "e9c0e0dcbdf8a2c6",
    "ebb46885f9c0677a",
    "ed2c3ec8892c3a1f",
    "eeca340eabccfa6c",
    "f02418839edb2650",
    "f2aacabaff629be6",
    "f4b4190e3c1a1ee8",
    "f657695476238bc5",
    "f9b6e2728e0628b0",
    "fa455c8a3c32577b",
    "fcee612943c008e0",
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

/// Fast-path guard around `crate::tablefill::add` for diagnostics/card-times-only
/// counters (all `N` except `N::Dropped` and `N::OddLayouts`). Keeps
/// `tablefill::add_local` + `cardzones::init_times` out of hot `bind_inner`,
/// `stage_lists_stand_miss`, and `Sent::constants` under Fat-LTO/PGO (`C21-3`).
#[inline(always)]
fn tablefill_add(n: crate::tablefill::N, by: u64) {
    #[cfg(feature = "diagnostics")]
    {
        crate::tablefill::add(n, by);
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
        if STATE.load(Ordering::Relaxed) != 1 {
            tablefill_add_cold(&STATE, n, by);
        }
    }
}

#[cfg(not(feature = "diagnostics"))]
#[cold]
#[inline(never)]
fn tablefill_add_cold(state: &std::sync::atomic::AtomicU8, n: crate::tablefill::N, by: u64) {
    let mut s = state.load(Ordering::Relaxed);
    if s == 0 {
        s = if crate::cardzones::times() { 2 } else { 1 };
        state.store(s, Ordering::Relaxed);
    }
    if s == 2 {
        crate::tablefill::add(n, by);
    }
}

/// 16-byte-aligned `[usize; 2]` pair (`view_heap, sampler_heap`) so `State::heaps`,
/// `State::host_heaps`, and `State::heap_tables[i].1` never straddle a 64-byte
/// cache-line boundary (`+0x38` split in `State::bind_inner`).
#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
#[repr(C, align(16))]
struct HeapPair([usize; 2]);

impl std::ops::Deref for HeapPair {
    type Target = [usize; 2];

    #[inline(always)]
    fn deref(&self) -> &[usize; 2] {
        &self.0
    }
}

impl std::ops::DerefMut for HeapPair {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [usize; 2] {
        &mut self.0
    }
}

impl PartialEq<[usize; 2]> for HeapPair {
    #[inline(always)]
    fn eq(&self, other: &[usize; 2]) -> bool {
        self.0 == *other
    }
}

type RawBinding = (crate::rrraw::state::Token, Option<crate::rrraw::state::BootFrame>);

#[derive(Default)]
pub(crate) struct State {
    hud_radar_group: u8,
    /// True while bound render/depth targets are halved by `crate::ui_half` (W4A).
    ui_halved: bool,
    /// True after a culling compute shader dispatched on this recording until a
    /// downstream mesh pass consumes or clears it (`W22A-12(a)` indirect guard).
    cull_chain_dispatched: bool,
    pipeline: usize,
    /// View heap, sampler heap.
    heaps: HeapPair,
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
    /// Fast per-pass dedup latch for `FN2-MEM.5` (`LARP_DAG_OVERWRITE_ELIDE`): once all
    /// currently bound RTVs + DSV have been tainted on `(list_ptr, discard_acq_epoch)`,
    /// subsequent draws in the same pass skip `taint_bound_targets_for_discard` in 2 loads.
    discard_tainted_list: usize,
    discard_tainted_epoch: u32,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    corona: crate::corona::Override,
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
    /// Subset of `ff_dirty` (`FF_BLEND | FF_STENCIL | FF_DEPTH_BOUNDS`) deferred while an
    /// active `MdeiRun` uses a PSO proven not to read those registers.
    mdei_ff_deferred: u16,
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
    /// The raw reflection frame the bound compute dispatch runs under (`crate::rrraw`).
    raw_binding: Option<Box<RawBinding>>,
    /// What the host list has: pipeline, dynamic depth bias, root signature, heaps.
    host_pipeline: usize,
    /// Single-entry cache of `(title_pipeline, Some(&'static HostPipeline))` avoiding
    /// repeated `pipeline::resolve_ready` dereferences across back-to-back draws with
    /// the same bound pipeline. Validated against `pipeline::invalidation_epoch()`.
    resolved_pipeline: (usize, Option<&'static HostPipeline>),
    /// 4-entry inline MRU (`64 B`, 1 cache line) of `(title_pipeline, &'static HostPipeline)`
    /// checked when `self.pipeline_epoch == cur_epoch` before probing `PIPELINE_TLS`.
    pipeline_mru: [(usize, Option<&'static HostPipeline>); 4],
    /// `pipeline::invalidation_epoch()` captured when `resolved_pipeline` /
    /// `pipeline_mru` / `pipeline_traces` were populated.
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
    host_heaps: HeapPair,
    /// Cached `stage::region_in(&host_heap.heap)` for `host_heaps[0]`, updated
    /// once per `SetDescriptorHeaps` instead of queried on every `State::bind`.
    host_heaps_staged: bool,
    /// The host list ([`HostList::id`]) and the view heap's table (its GPU
    /// address) that [`State::heap_buffers`] and [`State::view_shifts`] last
    /// asked the list about: a bind of the same takes no lock of the list's.
    /// Cached `(list_id, heaps, gpu)` for `heap_buffers` ([0]) and `view_shifts` ([1]).
    heap_tables: [(u64, HeapPair, u64); 2],
    /// The dynamic slots the list holds: title heap, first, count; given
    /// back when the list has run, is reset or released.
    dynamic: Vec<(usize, u32, u32)>,
    /// The host resources of the views made at single slots of the list's
    /// own that its tables' lists name (views not staged, unsigned twins):
    /// held until the list has run.
    held: Vec<HeldResource>,
    /// The state's place in the order of lists
    /// (`crate::descriptor::stage::DeferredSlot`): live from its first bind of
    /// tables through lists until the list has run or is reset, so the
    /// staged slots its lists name stay what they show meanwhile, with
    /// nothing held for them.
    live: crate::descriptor::stage::DeferredSlot,
    /// The staged slots the host list's tables named and made readable
    /// ([`Seen`]).
    seen: Seen,
    /// Tiny per-list L1 cache of staged `Shadow` and immutable sampled
    /// `HostTexture` pointers already confirmed readable on the current `HostList`.
    #[cfg(not(feature = "diagnostics"))]
    readable_cache: ReadableL1Cache,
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
    /// The stage being bound is shown no shadows of the frame before (`crate::oldshadows`).
    no_old_shadows: bool,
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
    /// Per-list cache of the null 256-byte structured UAV slot used for NVIDIA
    /// NVAPI `op98` extension binding (`u127, space99`), keyed by `(heap_key, host_heap_raw)`.
    nvapi_views: Option<Box<crate::host::FastMap<(usize, usize), u32>>>,
    /// `HostList::id()` on which this state has already held the single fed-heap
    /// `Shadow` via `bytes_word_from` / `table_constants`, avoiding repeat `hold_copy` calls.
    fed_held_list: u64,
    /// The raw view of each scratch chunk that holds lists, as `(heap_key, chunk, ListView)`.
    /// Typically 1-3 entries per list, so a flat `Vec` beats a `HashMap` on lookup and clear.
    list_views: Vec<(usize, usize, ListView)>,
    /// Single-entry hot cache `(heap_key, chunk, ListView)` for `list_views`
    /// (`chunk != 0`), avoiding scanning `list_views` on every stage bind.
    last_list_view: (usize, usize, ListView),
    /// Per-`(graphics, compute)` 8-way direct-mapped fast last-hit cache for
    /// `stage_lists` simple-shape standing tables, skipping `table_slots`,
    /// `persistent.get`, and `Box<Built>` CL0/CL1/CL2 when all context/epoch
    /// guards match (persistent slots still verify `tablefill::writes(i)`).
    stage_table_hits: [StageTableHitCache; 2],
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
    /// Per-host-list mirror of the last VBVs/IBV emitted (`20-tequila 64ef212`,
    /// W11C-2; baked ON, `LARP_IA_DEDUP` retired in NS3-4.4) so redundant
    /// `IASetVertexBuffers`/`IASetIndexBuffer` calls are skipped across title
    /// re-binds and `buffer_seq`/frame rollovers.
    /// Boxed lazily so the 560-byte VBV mirror stays off `State`'s hot cache lines
    /// on compute/mesh lists that never bind vertex/index buffers.
    ia_mirror: Option<Box<HostIaMirror>>,
    /// The host copies those recordings named (whether the index buffer's,
    /// the copy, the address and bytes asked): a draw that records nothing
    /// again still notes its use of each ([`crate::shadow::Shadow::used_by`]).
    input_copies: Vec<(bool, std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
    /// Cached zero-GS `TOPO(19)` expanded indirect argument buffers (4-entry MRU)
    /// for `(host_list_id, host_list_indirect_epoch, kind, stride, max, arguments, count)`.
    rect_indirect_cache: [Option<RectIndirectCache>; RECT_INDIRECT_CACHE_SLOTS],
    /// Fast 1-byte guard avoiding a 4-slot loop in `clear_all_indirect_caches()`
    /// across all `dispatch` and `execute_indirect` calls when no rect cache entry exists.
    has_rect_indirect_cache: bool,
    /// Cached Tier-A `CornerVs` expanded indirect draw buffers (lazily allocated
    /// 8-entry MRU so native-mesh GPUs pay zero cache-line footprint).
    corner_indirect_cache: Option<Box<[Option<CornerIndirectCache>; CORNER_INDIRECT_CACHE_SLOTS]>>,
    /// Fast 1-byte guard avoiding touching `corner_indirect_cache` when empty.
    has_corner_indirect_cache: bool,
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
    /// `V5-D3` / `V6-E2`: `false` while the active graphics render pass has had no
    /// emitted Draw #0 yet (in `LARP_MDEI_PASS_HOIST=legacy` and `prepass`, latches
    /// `true` unconditionally once Draw #0 executes on `list.list`).
    pass_has_drawn: bool,
    /// `V5-D3` / `V6-E2`: command-list indirect write epoch recorded at the start
    /// of the active graphics render pass (`u64::MAX` = arm on first draw of pass).
    pass_boundary_epoch: u64,
    /// `V5-D3`: reusable lazily-allocated render-pass-boundary MDEI gather batcher.
    pass_gather_batch: Option<Box<crate::indirect::PassGatherBatch>>,
    /// `V6-E2`: lazily-allocated multi-PSO pre-pass deferred execution queue
    /// (populated only in `LARP_MDEI_PASS_HOIST=prepass` strictly before Draw #0).
    prepass_queue: Option<Box<PrepassMdeiQueue>>,
    /// Tier-B direct `ExpandedCs` run batcher (`K × Dispatch -> 1 barrier -> K × DrawInstanced`).
    expanded_batch: Option<Box<ExpandedDirectBatch>>,
    /// Wave D.2: cached `retained_bytes()` refreshed every 16 resets instead of
    /// walking 45+ container fields on all ~200k list resets/capture.
    cached_retained_bytes: usize,
    retained_age: u8,
    /// `W14C-10` (`83-vividia 98f7ac6` clean-room): intra-list transient table
    /// reuse cache (lazily allocated; NO cross-list `RecordWords`).
    table_reuse: Option<Box<table_reuse::KeptLists>>,
    /// `W14C-10` (`83-vividia bd06895` clean-room): zero-alloc inline tracker
    /// for last emitted OM render-target/DSV and primitive topology state.
    v2_bind: v2_bind::V2BindState,
}


#[cfg(feature = "diagnostics")]
mod mdei_stats;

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

/// Cache key for Tier-A `CornerVs` expanded indirect draws on the active host list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CornerIndirectKey {
    list_id: u64,
    epoch: u64,
    stride: u32,
    records: u32,
    arguments: u64,
    count: Option<u64>,
    vertices_per_group: u32,
}

/// Cached Tier-A `CornerVs` expanded indirect draw buffer on the active host list.
struct CornerIndirectCache {
    key: CornerIndirectKey,
    buffer: ID3D12Resource,
    offset: u64,
}
// SAFETY: D3D12 resources are free-threaded COM objects.
unsafe impl Send for CornerIndirectCache {}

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
        let seq = crate::descriptor::stage::buffer_seq();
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
            self.seq = crate::descriptor::stage::buffer_seq();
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
mod resolved_check;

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
    exposure_entry: Option<(u32, u64)>,
}

struct StageListsPackReq<'a> {
    list: &'a HostList,
    host: &'a crate::descriptor::host::HostHeap,
    heap_key: usize,
    compute: bool,
}

/// Threaded per-`bind_inner` state shared across `table_lists` and `stage_lists`
/// so hot calls pass a single `&mut BindCtx` pointer instead of spilling 12+ args
/// onto the Win64 stack.
struct BindCtx {
    cached_shift_epoch: Option<u64>,
    stage_counts: Option<Counts>,
    stage_ctx_cache: Option<crate::descriptor::stage::StageLookupCtx>,
    dir_pin: Option<crate::shadow::DirPin>,
    made_offsets: [std::mem::MaybeUninit<u32>; MADE_INLINE_SLOTS],
    made_mask: u64,
    pack_t252: bool,
}

impl BindCtx {
    #[inline(always)]
    fn new(pack_t252: bool) -> Self {
        Self {
            cached_shift_epoch: None,
            stage_counts: None,
            stage_ctx_cache: None,
            dir_pin: None,
            made_offsets: [const { std::mem::MaybeUninit::<u32>::uninit() }; MADE_INLINE_SLOTS],
            made_mask: 0,
            pack_t252,
        }
    }
}

/// Per-stage immutable call parameters bundled for `table_lists` -> `stage_lists`
/// (keeps both calls within the 4 Win64 register argument slots).
struct StageListsCall<'a> {
    list: &'a HostList,
    bl: BoundLists<'a>,
    t: &'a crate::pipeline::Translated,
    plan: &'a crate::pipeline::host::Plan,
    fixed_list: Option<crate::pipeline::host::FixedList>,
    shared_reads: &'a [crate::pipeline::host::SharedTableRead],
    compute: bool,
    stores: bool,
    exposure_measure: bool,
}

#[inline(always)]
fn is_exposure_measure_stage(compute: bool, hash: &str) -> bool {
    compute
        && hash.len() == 16
        && hash.eq_ignore_ascii_case("3fe821a8916a4564")
        && u64::from_str_radix(hash, 16)
            .ok()
            .is_some_and(crate::copyback::exposure::is_exposure_measure_shader)
}

/// Returns the virtual address of a 16-byte raw (`R32_TYPELESS + RAW`) or structured
/// (`UNKNOWN + stride | 16`) buffer UAV view matching
/// [`larp_rendergraph::overlap::EXPOSURE_MEASURE_BYTES`].
#[inline]
fn exposure_measure_uav_va(view: &View) -> Option<u64> {
    const DXGI_FORMAT_UNKNOWN: u32 = 0;
    const DXGI_FORMAT_R32_TYPELESS: u32 = 39;
    const D3D12_UAV_DIM_BUFFER: u32 = 1;
    const D3D12_BUF_UAV_FLAG_RAW: u32 = 1;
    let (words, is_placed_buf): (&[u32], bool) = match view {
        View::Unordered(_, _, Some(d)) => (d.as_slice(), false),
        View::Placed(true, resource, d) if resource[0] == 1 => (&d[..10], true),
        _ => return None,
    };
    let dim = if words[1] == 0 && is_placed_buf {
        D3D12_UAV_DIM_BUFFER
    } else {
        words[1]
    };
    let fmt = crate::resource::pc_format(words[0]);
    let stride = words[5];
    let is_raw = (words[8] & D3D12_BUF_UAV_FLAG_RAW) != 0;
    let raw_ok = fmt == DXGI_FORMAT_R32_TYPELESS && stride == 0 && is_raw;
    let structured_ok = fmt == DXGI_FORMAT_UNKNOWN
        && !is_raw
        && stride > 0
        && u64::from(stride) <= larp_rendergraph::overlap::EXPOSURE_MEASURE_BYTES
        && (larp_rendergraph::overlap::EXPOSURE_MEASURE_BYTES % u64::from(stride)) == 0;
    if dim != D3D12_UAV_DIM_BUFFER || (!raw_ok && !structured_ok) {
        return None;
    }
    let (va, bytes) = crate::descriptor::host::buffer_range(view)?;
    (bytes == larp_rendergraph::overlap::EXPOSURE_MEASURE_BYTES).then_some(va)
}

/// Patches a single entry in a `Source::Own` table word copy without touching base words.
#[inline]
fn patch_own_table_word(
    words: &mut [u32],
    entry: usize,
    index: u32,
    strip_packed: bool,
    pack_word: impl FnOnce(u32) -> u32,
) -> bool {
    let Some(slot) = words.get_mut(entry) else {
        return false;
    };
    *slot = if strip_packed { index } else { pack_word(index) };
    true
}

struct StageListsStandReq<'a> {
    list: &'a HostList,
    bl: BoundLists<'a>,
    table_plan: &'a crate::pipeline::host::TablePlan,
    at: At,
    slot: u8,
    table: u64,
    first: u32,
    described: Described,
    writes: u64,
    now: &'a Counts,
    pack_t252: bool,
    now_shift_epoch: u64,
    reads: Reads<'a>,
    shared_reads: &'a [crate::pipeline::host::SharedTableRead],
    reach: u32,
    compute: bool,
    stores: bool,
    needs_slot_views: bool,
    strip_packed: bool,
    has_probe_target: bool,
}

#[inline(always)]
fn get_shifts<'a>(
    cached: &mut Option<&'a [std::sync::atomic::AtomicU8]>,
    host: &'a crate::descriptor::host::HostHeap,
    pack_t252: bool,
) -> &'a [std::sync::atomic::AtomicU8] {
    match *cached {
        Some(s) => s,
        None => {
            let s = if pack_t252 { host.shift_slice() } else { &[] };
            *cached = Some(s);
            s
        }
    }
}

#[inline(always)]
fn get_shift_epoch(cached: &mut Option<u64>, host: &crate::descriptor::host::HostHeap) -> u64 {
    match *cached {
        Some(epoch) => epoch,
        None => {
            let epoch = host.table_shift_epoch();
            *cached = Some(epoch);
            epoch
        }
    }
}

#[inline(always)]
fn get_hv_range(
    cached: &mut Option<Option<(u64, u64)>>,
    host: &crate::descriptor::host::HostHeap,
) -> Option<(u64, u64)> {
    match *cached {
        Some(range) => range,
        None => {
            let range = host.heap_view_range();
            *cached = Some(range);
            range
        }
    }
}

/// Loop-invariant initialization arguments for `init_fast_carry_state`
/// (cuts Win64 call signature from 15 args down to 4 register args).
struct FastCarryInit<'a> {
    table: u64,
    first: u32,
    in_heap: u32,
    list_id: u64,
    now: &'a Counts,
    reads: &'a Reads<'a>,
    reads_single: bool,
    reads_bits0: u64,
    owing_words: usize,
    pack_t252: bool,
    unbuilt: bool,
    init_dynamic_slots: bool,
}

/// Disjoint mutable slices of `Built` passed into `stand_carry_entry_miss` so
/// `entries_ptr`/`records_ptr`/`owing_ptr` stay in registers without reloading
/// heap `Box<Built>` vector headers after every miss.
const CARRY_MISS_IN_RANGE: u8 = 1 << 0;
const CARRY_MISS_PRE_CHECKED: u8 = 1 << 1;
const CARRY_MISS_MAY_BYTES: u8 = 1 << 2;
const CARRY_MISS_READ_TRUE: u8 = 1 << 3;

#[inline(always)]
const fn carry_miss_precheck_flags(may_be_bytes: bool) -> u8 {
    CARRY_MISS_IN_RANGE
        | CARRY_MISS_PRE_CHECKED
        | if may_be_bytes { CARRY_MISS_MAY_BYTES } else { CARRY_MISS_READ_TRUE }
}

struct CarryTarget<'a> {
    words: &'a mut [u32],
    entries: &'a mut [u32],
    records: &'a mut [RawRecord],
    owing: &'a mut [u64],
    found: &'a mut Vec<u64>,
    stage_domains: &'a mut u8,
}

/// Initializes `CarryLoopState` directly inside `slot` on the first miss of
/// `State::stand`'s fast carry loop (`all_in_heap && counts_clean && shifts_clean`),
/// keeping the `Some` path flat inline while staying in hot `.text` (not `#[cold]`,
/// since transient carry builds hit this routinely).
#[inline(never)]
fn init_fast_carry_state<'a, 'b>(
    slot: &'b mut Option<CarryLoopState<'a>>,
    host: &'a crate::descriptor::host::HostHeap,
    shifts_cache: &mut Option<&'a [std::sync::atomic::AtomicU8]>,
    init: &FastCarryInit<'a>,
) -> &'b mut CarryLoopState<'a> {
    let shifts = match *shifts_cache {
        Some(s) => s,
        None => {
            let s = if init.pack_t252 { host.shift_slice() } else { &[] };
            *shifts_cache = Some(s);
            s
        }
    };
    *slot = Some(CarryLoopState {
        shifts,
        table: init.table,
        first: init.first,
        in_heap: init.in_heap,
        list_id: init.list_id,
        now: init.now,
        reads: init.reads,
        reads_single: init.reads_single,
        reads_bits0: init.reads_bits0,
        hv_range: None,
        title_null: host.title_null(),
        owing_words: init.owing_words,
        owed: 0,
        owing_lo: usize::MAX,
        owing_hi: 0,
        carried_slow: 0,
        lasts_mask: 0,
        all_in_heap: true,
        counts_clean: true,
        shifts_clean: true,
        emptied: false,
        opened: false,
        pack_t252: init.pack_t252,
        unbuilt: init.unbuilt,
        has_packed_shift: false,
        has_dynamic_slots: init.init_dynamic_slots,
        changed: false,
        bytes_dirty: false,
        touched_counts: false,
    });
    match slot {
        Some(c) => c,
        None => unreachable!(),
    }
}

struct CarryLoopState<'a> {
    shifts: &'a [std::sync::atomic::AtomicU8],
    table: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    first: u32,
    in_heap: u32,
    list_id: u64,
    now: &'a Counts,
    reads: &'a Reads<'a>,
    reads_single: bool,
    reads_bits0: u64,
    hv_range: Option<Option<(u64, u64)>>,
    title_null: u32,
    owing_words: usize,
    owed: u32,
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
    has_dynamic_slots: bool,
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
    now: &'a Counts,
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
    now: &'a Counts,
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
    /// True only when `lists` was checked out via `ensure_ls` since the last
    /// `Scratch::clear()`, avoiding cold cross-core `Box<ListScratch>` chases on `larp-land`.
    lists_dirty: bool,
}

impl Scratch {
    fn clear(&mut self) {
        use crate::host::Reuse;
        let Scratch { values, made, addresses, constants, rtvs, lists, lists_dirty } = self;
        values.reuse();
        made.reuse();
        addresses.reuse();
        constants.reuse();
        rtvs.reuse();
        if *lists_dirty {
            *lists_dirty = false;
            if let Some(l) = lists.as_mut() {
                l.clear();
            }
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
        self.v2_bind.invalidate_topology();
        if let Some(m) = self.ia_mirror.as_deref_mut() {
            m.forget();
        }
        self.input_copies.clear();
        self.clear_all_indirect_caches();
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
        if let Some(views) = self.nvapi_views.as_deref_mut() {
            views.clear();
        }
        self.last_list_view = (0, 0, ListView::default());
        self.stage_table_hits[0].invalidate_all();
        self.stage_table_hits[1].invalidate_all();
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
/// 32-byte-aligned descriptor record cached in [`Built::records`] so AVX2
/// 32-byte loads/stores never straddle a 64-byte cache-line boundary.
#[repr(C, align(32))]
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct RawRecord([u64; 4]);

const _: () = {
    assert!(std::mem::size_of::<RawRecord>() == 32);
    assert!(std::mem::align_of::<RawRecord>() == 32);
    assert!(!std::mem::needs_drop::<RawRecord>());
};

/// Sentinel words in [`Built::records`] for an entry past the heap's end
/// (`NO_RECORD[0] as u32 == u32::MAX != VIEW_TAG`), typed as `[u64; 4]` (align 8)
/// so callers never materialize a 32-byte-aligned `RawRecord` temporary on the stack
/// while `Built::records: Vec<RawRecord>` keeps 32-byte heap alignment.
const NO_RECORD: [u64; 4] = [u64::MAX, 0, 0, 0];

#[repr(C, align(64))]
#[derive(Default)]
struct Built {
    // --- Cache line 0 (0..64 B): `fast_placed`, `PersistentBuilt::get`, `stands`, `set_table` ---
    /// It holds a list.
    made: bool,
    /// Bitmask of non-`OWED` [`Lasts`] variants currently present in `entries`
    /// (`LASTS_MASK_COUNTS | LASTS_MASK_OPENING`; adapted from `01-vodka` `2d1dc51`),
    /// letting `fast_placed` and `stand()` skip count-change rescans when no entry
    /// depends on the bumped counter.
    lasts_mask: u8,
    /// Bitmask of staging domains referenced by entries in this list
    /// (`DOMAIN_TABLE = 1`, `DOMAIN_PLACED = 2`, `DOMAIN_SHARED_FRAMED = 4`).
    /// `0` means no staged entries (never invalidated by `stage::moved_domains()`).
    stage_domains: u8,
    /// Phase 20B: true iff any non-heap word in `words[..word_len]` carries a packed
    /// `(shift >> 2)` or `TABLE_STRUCTURE` tag in bits `28..30` (`LARP_PACKED_T252=1`).
    /// Unpacked HLSL replacement shaders (`!t.host.packed_t252`) strip bits `28..30`
    /// only when this flag is true, keeping 97%+ of tables on the zero-copy fast path.
    has_packed_shift: bool,
    /// True iff any built non-heap entry names a non-null host slot whose packed
    /// `t252` shift bits could change when `HostHeap::table_shift_epoch()` advances.
    has_dynamic_slots: bool,
    /// Overflow flag for `bytes` slots `>= 256` (pairs with `bytes_bits`).
    bytes_overflow: bool,
    /// A transient table's, for a build from the list of the fill before
    /// at this root slot ([`State::stand`]): whether a list stood here when
    /// the fill now bound was bound ([`State::set_table`]).
    prior: bool,
    /// True iff any entry in `entries` owns a per-list `SINGLES` descriptor slot
    /// (`Own::View`, `Own::Refused`, or single-slot `Own::Place` constant), which
    /// forbids reusing `Built` across `HostList` resets.
    has_list_owned: bool,
    /// `PersistentBuilt::epoch` at which this persistent copy was last used/built (entries with
    /// `epoch - last_used_gen > IDLE_RESETS` are recycled on sweep).
    last_used_gen: u32,
    /// How many of `entries` are [`OWED`].
    owed: u32,
    /// Where it stands: the part of the title's list, the host list
    /// ([`HostList::id`]), the state's serial in the order of lists
    /// ([`State::live`]), the view heap (`heap_key`), the persistent
    /// table's writes (else 0).
    part: u64,
    list: u64,
    live: u64,
    heap: usize,
    writes: u64,
    /// `HostHeap::table_shift_epoch()` observed before packing `words[..word_len]`.
    /// When the live epoch advances, `sync_built_packed_shifts` re-verifies every
    /// non-heap word against `HostHeap::shift_slice` so packed `t252` shift bits can
    /// never go stale (`#6436`).
    shift_epoch: u64,

    // --- Cache line 1 (64..128 B): `fast_placed` output & `bytes` disjointness ---
    /// Where its words lie: the scratch chunk (its buffer, as a number) and
    /// the byte offset there.
    chunk: usize,
    offset: u64,
    /// Active logical length of `words` (`count.max(1) <= words.len()`).
    word_len: usize,
    /// The table's size in slots.
    count: u32,
    /// True iff any entry in `words` references the permanent fed-heap via
    /// `CONSTANTS_IN_HEAP` or `BYTES_IN_HEAP` (requires one `hold_fed_list` on a new `HostList`).
    has_fed_heap_ref: bool,
    /// True while this persistent entry's index is already recorded in `PersistentBuilt::touched`
    /// for the current reset generation.
    in_touched: bool,
    /// True when every index in `words`/`at` NOT present in `entries` (and outside
    /// `0..dirty_word_len`) already holds `filled_null` / `0`.
    filled_valid: bool,
    /// Whether `slot_words` has packed shift bits `28..30` stripped.
    slot_stripped: bool,
    /// `V5-D4`: `HostHeap::dirty_ring().epoch()` snapshotted before building/revalidating
    /// this table, plus the contiguous virtual title-slot span `[mirror_first .. +mirror_count)`
    /// (`mirror_count == 0` when table extends past heap end or is empty). Kept in CL1 so
    /// `stage_lists` validates freshness without touching the cold tail.
    mirror_epoch: std::sync::atomic::AtomicU64,
    mirror_first: u32,
    mirror_count: u32,
    /// True iff `bytes` is non-empty, letting `stage_lists` skip touching CL5+ `bytes` / `bytes_bits`.
    has_bytes: bool,
    _cl1_pad: [u8; 15],

    // --- Cache line 2 (128..192 B): invalidation counts & active owing span ---
    /// The counts its entries' words and work stand under.
    counts: Counts,
    /// `[owing_lo..owing_hi)` bounds the non-zero words of `owing`.
    owing_lo: usize,
    owing_hi: usize,

    // --- Cache line 3 (192..256 B): carry layout & entry/record headers ---
    layout: u64,
    layout_hdr: u64,
    /// The entries its layout names, each its index in the table, its class
    /// (`crate::tablefill::CLASS_SHIFT`), how long its work done stands
    /// ([`Lasts`], at [`LASTS_SHIFT`]), whether its work is owed again at
    /// its next use ([`OWED`]) and what its word is ([`Own`], at
    /// [`OWN_SHIFT`]).
    entries: Vec<u32>,
    /// By entry, the 32 bytes of the record its word was found from (none past the heap's end).
    records: Vec<RawRecord>,

    // --- Cache line 4 (256..320 B): words/at headers & bookkeeping ---
    /// The list: a word per slot, at least one, kept at high-water length.
    words: Vec<u32>,
    /// By slot of the table, its entry's place in `entries` plus one (0: the
    /// layout names none there). Kept at high-water length (never truncated) so
    /// alternating table sizes avoid repeated `resize`/`extend_with` zeroing.
    at: Vec<u16>,
    /// `V3-4.1`: `quad_abs + 1` when `(chunk, offset)` lies inside the unified
    /// 32 MiB ReBAR `SlotTableRing` (`0` when in a per-`HostList` `Scratch` chunk).
    ring_quad_abs: u64,
    /// Cached `size_of::<Built>() + self.retained_bytes()` maintained for
    /// `PersistentBuilt::active_bytes` so `State::retained_bytes` is O(1).
    cached_bytes: usize,

    // --- Cache line 5+ (320+ B): cold/secondary vectors ---
    /// Which of `entries` are [`OWED`], a bit by the entry's slot of the table.
    owing: Vec<u64>,
    /// The slots whose word names bytes of the fed heap by their place
    /// ([`bytes_word`]): a stage whose program takes one as a slot alone
    /// reads a view of them at it, in a list of its own
    /// ([`State::stage_lists`]).
    bytes: Vec<TableSlot>,
    /// High-water dirty prefix of `words`/`at` deferred by `Built::reuse()` and
    /// cleaned lazily once at the start of cold build in `State::stand()`.
    dirty_word_len: usize,
    filled_null: u32,
    /// During the bind that built the list from the list before: the
    /// entries the build found anew, a bit by the entry's slot of the table
    /// (their work was done by the build; the carried ones' is owed work).
    found: Vec<u64>,
    /// Cached materialized copy of `words` with `bytes[0..64]` entries marked in
    /// `slot_mask` replaced by single-slot SRVs for `every_slot`/`slot_bits` binds
    /// and/or packed shift bits `28..30` stripped when `slot_stripped` is true.
    slot_words: Vec<u32>,
    slot_chunk: usize,
    slot_offset: u64,
    slot_mask: u64,
    /// Inline bitset of `bytes` slots `< 256` (4 words = 256 slots), moved to the
    /// cold tail so CL1 holds `mirror_epoch`/`mirror_first`/`mirror_count`/`has_bytes`.
    bytes_bits: [u64; 4],
}

const _: () = {
    assert!(std::mem::offset_of!(Built, chunk) == 64);
    assert!(std::mem::offset_of!(Built, mirror_epoch) == 96);
    assert!(std::mem::offset_of!(Built, has_bytes) == 112);
    assert!(std::mem::offset_of!(Built, counts) == 128);
    assert!(std::mem::offset_of!(Built, layout) == 192);
    assert!(std::mem::offset_of!(Built, words) == 256);
};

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

#[inline(always)]
fn word_is_dynamic_slot(packed: u32, title_null: u32) -> bool {
    (packed as i32) >= 0 && (packed & larp_shader::emit::TABLE_SLOT_MASK) != title_null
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
    let mut has_dynamic = false;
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
        has_dynamic = true;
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
    built.has_dynamic_slots = has_dynamic;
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

/// Copies raw 32-byte-aligned descriptor records into `dst` while preserving
/// each `Vec`'s own stable heap allocation/capacity (avoids `mem::swap`
/// capacity and cache-line ping-ponging between `table_reuse::KeptLists::looked`
/// and `Built::records`).
#[inline(always)]
fn copy_raw_records_into(dst: &mut Vec<RawRecord>, src: &[RawRecord]) {
    let n = src.len();
    dst.clear();
    if n == 0 {
        return;
    }
    if dst.capacity() < n {
        dst.reserve(n);
    }
    // SAFETY: `RawRecord([u64; 4])` is `#[repr(C, align(32))]` with size 32,
    // no padding, and no `Drop`. `reserve()` guarantees capacity for `n`,
    // and `src` cannot alias `&mut Vec` `dst`.
    unsafe {
        copy_raw_records_inline(src.as_ptr(), dst.as_mut_ptr(), n);
        dst.set_len(n);
    }
}

/// Number of direct-mapped slots in [`StageTableHitCache`] (power of two).
const STAGE_TABLE_HIT_WAYS: usize = 8;

/// Cached fast-path descriptor-table placement for `State::stage_lists`.
/// Always validated against the owning [`StageTableHitCache`] header epochs,
/// exact `(slot, table, first)`, and (for `Persistent`) live `tablefill::writes(i)`.
#[derive(Clone, Copy, Default)]
#[cfg_attr(feature = "diagnostics", allow(dead_code))]
struct StageTableHit {
    table: u64,
    writes: u64,
    chunk: usize,
    offset: u64,
    mirror_epoch: u64,
    word_len: u32,
    first: u32,
    persistent_idx: u32,
    mirror_count: u32,
    slot: u8,
    /// `0` = empty, `1` = transient (`At::Slot`), `2` = persistent (`At::Persistent`).
    kind: u8,
}

/// Zero-alloc per-`(graphics, compute)` fast last-hit cache for `stage_lists`.
/// Any change to `(slot_gen, table_gen, persistent_epoch, part, list_id,
/// live_serial, heap_key, pack_t252, shift_epoch, now)` (or a regressed
/// `mirror_epoch`) clears all slots uniformly so mixed-epoch entries can never
/// coexist. Forward `mirror_epoch` deltas preserve entries and validate each
/// hit's `[first .. first + mirror_count)` range against `MirrorDirtyRing`
/// before advancing that entry's `mirror_epoch`.
#[derive(Clone, Copy, Default)]
#[cfg_attr(feature = "diagnostics", allow(dead_code))]
struct StageTableHitCache {
    slot_gen: u64,
    table_gen: u64,
    part: u64,
    list_id: u64,
    live_serial: u64,
    heap_key: usize,
    mirror_epoch: u64,
    shift_epoch: u64,
    now: Counts,
    persistent_epoch: u32,
    pack_t252: bool,
    valid: bool,
    _pad: [u8; 2],
    entries: [StageTableHit; STAGE_TABLE_HIT_WAYS],
}

impl StageTableHitCache {
    #[inline(always)]
    fn invalidate_all(&mut self) {
        if self.valid {
            self.valid = false;
            for e in &mut self.entries {
                e.kind = 0;
            }
        }
    }

    #[inline(always)]
    fn invalidate_slot(&mut self, slot: u8) {
        if self.valid {
            let e = &mut self.entries[usize::from(slot) & (STAGE_TABLE_HIT_WAYS - 1)];
            if e.slot == slot {
                e.kind = 0;
            }
        }
    }

    #[cfg(any(not(feature = "diagnostics"), test))]
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn sync_context(
        &mut self,
        slot_gen: u64,
        table_gen: u64,
        persistent_epoch: u32,
        part: u64,
        list_id: u64,
        live_serial: u64,
        heap_key: usize,
        pack_t252: bool,
        mirror_epoch: u64,
        now_shift_epoch: u64,
        now: &Counts,
    ) -> bool {
        let same = self.valid
            && self.slot_gen == slot_gen
            && self.table_gen == table_gen
            && self.persistent_epoch == persistent_epoch
            && self.part == part
            && self.list_id == list_id
            && self.live_serial == live_serial
            && self.heap_key == heap_key
            && self.pack_t252 == pack_t252
            && (!pack_t252 || self.shift_epoch == now_shift_epoch)
            && self.now == *now
            && mirror_epoch >= self.mirror_epoch;
        if same {
            self.mirror_epoch = mirror_epoch;
            return true;
        }
        if self.valid {
            for e in &mut self.entries {
                e.kind = 0;
            }
        }
        self.slot_gen = slot_gen;
        self.table_gen = table_gen;
        self.persistent_epoch = persistent_epoch;
        self.part = part;
        self.list_id = list_id;
        self.live_serial = live_serial;
        self.heap_key = heap_key;
        self.pack_t252 = pack_t252;
        self.mirror_epoch = mirror_epoch;
        self.shift_epoch = now_shift_epoch;
        self.now = *now;
        self.valid = true;
        false
    }

    #[cfg(any(not(feature = "diagnostics"), test))]
    #[inline(always)]
    fn lookup(
        &mut self,
        slot: u8,
        table: u64,
        first: u32,
        now_mirror_epoch: u64,
        mut mirror_clean: impl FnMut(u32, u32, u64, u64) -> bool,
        mut writes_of: impl FnMut(u32) -> u64,
    ) -> Option<(At, StageTableHit)> {
        let e = &mut self.entries[usize::from(slot) & (STAGE_TABLE_HIT_WAYS - 1)];
        if e.kind == 0 || e.slot != slot || e.table != table || e.first != first {
            return None;
        }
        let at = if e.kind == 1 {
            At::Slot(slot)
        } else if e.kind == 2 && writes_of(e.persistent_idx) == e.writes {
            At::Persistent(e.persistent_idx)
        } else {
            return None;
        };
        if e.mirror_count != 0 && e.mirror_epoch != now_mirror_epoch {
            if !mirror_clean(e.first, e.mirror_count, e.mirror_epoch, now_mirror_epoch) {
                e.kind = 0;
                return None;
            }
            e.mirror_epoch = now_mirror_epoch;
        }
        Some((at, *e))
    }

    #[cfg(any(not(feature = "diagnostics"), test))]
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn record(
        &mut self,
        slot: u8,
        table: u64,
        first: u32,
        at: At,
        writes: u64,
        word_len: u32,
        chunk: usize,
        offset: u64,
        mirror_count: u32,
        mirror_epoch: u64,
    ) {
        let (kind, persistent_idx) = match at {
            At::Slot(_) => (1, 0),
            At::Persistent(i) => (2, i),
        };
        self.entries[usize::from(slot) & (STAGE_TABLE_HIT_WAYS - 1)] = StageTableHit {
            table,
            writes,
            chunk,
            offset,
            mirror_epoch,
            word_len,
            first,
            persistent_idx,
            mirror_count,
            slot,
            kind,
        };
    }
}

#[cfg(any(not(feature = "diagnostics"), test))]
#[inline(always)]
fn table_plan_simple_shape(table_plan: &crate::pipeline::host::TablePlan, word_len: usize) -> bool {
    table_plan.half_dwords.is_empty()
        && table_plan.indexed.is_empty()
        && table_plan.halves.last().is_none_or(|&k| k < LIST_MOST)
        && (table_plan.named.len() as u32)
            .max(table_plan.halves.last().map_or(0, |&k| k + 1)) as usize
            <= word_len
}

/// The counts a list's entries were walked under ([`Built`]):
/// domain-split `stage::moved_domains`, and [`Seen`]'s of the bits of buffer
/// views, of texture views and of buffer objects' views emptied.
#[repr(C)]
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

    #[inline(always)]
    fn fast_keys(&self) -> (bool, u64) {
        (self.bits.len() <= 1 && self.picks.is_empty(), self.bits.first().copied().unwrap_or(0))
    }

    #[inline(always)]
    fn has_fast(&self, single: bool, bits0: u64, k: u32) -> bool {
        if single {
            k < 64 && ((bits0 >> (k & 63)) & 1 != 0)
        } else {
            self.has(k)
        }
    }
}

const SLOT_TABLE_ALTS: usize = 8;

/// The view table a root parameter has, as the title last bound it there:
/// its address, what describes it, and its list if it is a transient table
/// (a persistent table's is the state's, [`State::persistent`]).
#[repr(C)]
struct SlotTable {
    dirty: bool,
    alt_dirty_mask: u8,
    alt_len: u8,
    alt_cursor: u8,
    state_gen: u64,
    table: u64,
    described: Described,
    built: Box<Built>,
    /// Cached `size_of::<Built>() + built.retained_bytes() + alts_bytes` computed
    /// during `SlotTable::forget()` while hot in L1; `usize::MAX` means dirty.
    cached_bytes: usize,
    /// Cached sum of `size_of::<Built>() + a.retained_bytes()` over `alts`,
    /// refreshed only when `alt_dirty_mask != 0`.
    alts_bytes: usize,
    /// Inline layout tag for each slot in `alts` (`0` when empty or not `made|prior`),
    /// fitting all 8 tags in one 64-byte cache line for O(1) lookup in `set_table`.
    alt_layouts: [u64; SLOT_TABLE_ALTS],
    /// Secondary built tables for this root slot so passes that cycle
    /// across up to nine transient layouts hit incremental carry builds
    /// with O(1) pointer swap instead of shifting on every draw.
    alts: [Option<Box<Built>>; SLOT_TABLE_ALTS],
}

const _: () = {
    assert!(std::mem::offset_of!(SlotTable, alt_layouts) == 64);
    assert!(std::mem::offset_of!(SlotTable, alts) == 128);
};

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

    /// Non-faulting prefetch of `Built` CL0+CL1 for persistent slot `i` without
    /// dereferencing `b.last_used_gen` (avoids stalling the caller loop).
    #[cfg(any(not(feature = "diagnostics"), test))]
    #[inline(always)]
    fn prefetch(&self, i: u32) {
        if let Some(Some(b)) = self.slots.get(i as usize) {
            prefetch_built_cl0_cl1(b);
        }
    }

    #[inline]
    fn get_or_insert(&mut self, i: u32, pool: &mut Vec<Box<Built>>, pool_bytes: &mut usize) -> &mut Box<Built> {
        let idx = i as usize;
        if self
            .slots
            .get(idx)
            .and_then(Option::as_deref)
            .is_some_and(|b| b.last_used_gen == self.epoch)
        {
            // SAFETY: `idx` was just verified in-bounds and occupied.
            return unsafe { self.slots.get_unchecked_mut(idx).as_mut().unwrap_unchecked() };
        }
        self.get_or_insert_cold(i, pool, pool_bytes)
    }

    #[cold]
    #[inline(never)]
    fn get_or_insert_cold(&mut self, i: u32, pool: &mut Vec<Box<Built>>, pool_bytes: &mut usize) -> &mut Box<Built> {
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

#[inline(always)]
fn push_byte_slot_parts(
    bytes: &mut Vec<TableSlot>,
    bytes_bits: &mut [u64; 4],
    bytes_overflow: &mut bool,
    has_bytes: &mut bool,
    slot: TableSlot,
) {
    bytes.push(slot);
    *has_bytes = true;
    let k = slot as usize;
    if k < 256 {
        bytes_bits[k >> 6] |= 1u64 << (k & 63);
    } else {
        *bytes_overflow = true;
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
        self.has_bytes = false;
    }

    #[inline(always)]
    fn push_byte_slot(&mut self, slot: TableSlot) {
        push_byte_slot_parts(
            &mut self.bytes,
            &mut self.bytes_bits,
            &mut self.bytes_overflow,
            &mut self.has_bytes,
            slot,
        );
    }

    /// Lazily resets dirty slots in `words`/`at` back to `filled_null`/`0` once
    /// at the start of cold build (replacing eager cleaning in `Built::reuse()`).
    #[inline]
    fn clean_active_slots(&mut self) {
        self.clean_active_slots_for(0, false);
    }

    /// Like [`Self::clean_active_slots`], skipping `[0..n_words)` when
    /// `dense_exact` proves the main build loop overwrites every slot in
    /// `[0..n_words)` (still cleaning any stale `[n_words..dirty_wl)` tail).
    #[inline]
    fn clean_active_slots_for(&mut self, n_words: usize, dense_exact: bool) {
        if self.filled_valid {
            let n = self.words.len().min(self.at.len());
            if dense_exact && self.words.len() == self.at.len() {
                let dirty = self.dirty_word_len.min(n);
                let wl = if dirty > 0 {
                    dirty.max(self.word_len.min(n))
                } else {
                    self.word_len.min(n)
                };
                if wl > n_words {
                    let null = self.filled_null;
                    fill_u32_inline(&mut self.words[n_words..wl], null);
                    // SAFETY: `n_words < wl <= self.at.len()` and `u16` is valid as all-zero bytes.
                    unsafe { zero_u16_inline(self.at.as_mut_ptr().add(n_words), wl - n_words) };
                }
                self.dirty_word_len = 0;
                return;
            }
            let null = self.filled_null;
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
        self.has_bytes = false;
        reuse_built_vec(&mut self.records);
        reuse_built_vec(&mut self.found);
        reuse_built_vec(&mut self.slot_words);
        self.has_packed_shift = false;
        self.has_dynamic_slots = false;
        self.shift_epoch = 0;
        *self.mirror_epoch.get_mut() = 0;
        self.mirror_first = 0;
        self.mirror_count = 0;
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
            self.has_bytes = false;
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

    #[cold]
    #[inline(never)]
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

const REUSE_CARRIABLE_MASK: u32 =
    ENTRY_CARRIABLE | OWED | UNBUILT | ENTRY_BYTES | ENTRY_PACKED_SHIFT | ENTRY_LIST_DYNAMIC;

#[inline(always)]
fn entry_is_list_owned(entry: u32) -> bool {
    ((entry & (ENTRY_CARRIABLE | UNBUILT)) == 0) || ((entry & ENTRY_LIST_DYNAMIC) != 0)
}

#[inline(always)]
fn entry_is_reuse_carriable(entry: u32) -> bool {
    (entry & REUSE_CARRIABLE_MASK) == ENTRY_CARRIABLE
}

/// Returns `true` iff `entries` has length `n_words` (`1..=128`) and visits
/// every slot in `0..n_words` exactly once (no gaps, no duplicates). Because
/// `tablefill::read_layout` does not deduplicate layout slots, callers MUST
/// verify this before skipping `clean_active_slots` over `[0..n_words)`.
#[inline]
fn entries_cover_dense_exact(entries: &[u32], n_words: usize) -> bool {
    if entries.len() != n_words || n_words == 0 || n_words > 128 {
        return false;
    }
    let mut seen = [0u64; 2];
    for &e in entries {
        let k = (e & crate::tablefill::INDEX) as usize;
        if k >= n_words {
            return false;
        }
        let w = k >> 6;
        let bit = 1u64 << (k & 63);
        if (seen[w] & bit) != 0 {
            return false;
        }
        seen[w] |= bit;
    }
    true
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
#[cfg_attr(test, derive(Debug))]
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

/// Direct pointer-to-pointer 32-byte record equality without copying `b` to the stack
/// (hot carry path in `State::stand`). `a` is a 32-byte-aligned [`RawRecord`].
/// # Safety
/// `a` must be 32-byte aligned and readable; `b` must point to 32 readable bytes.
#[inline(always)]
unsafe fn record_eq_32_ptr(a: *const RawRecord, b: *const [u64; 4]) -> bool {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        use std::arch::x86_64::*;
        unsafe {
            let va = _mm256_load_si256(a.cast());
            let vb = _mm256_loadu_si256(b.cast());
            let x = _mm256_xor_si256(va, vb);
            _mm256_testz_si256(x, x) != 0
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        unsafe {
            let aw = &(*a).0;
            let bw = b.read_unaligned();
            ((aw[0] ^ bw[0]) | (aw[1] ^ bw[1]) | (aw[2] ^ bw[2]) | (aw[3] ^ bw[3])) == 0
        }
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
#[derive(Clone, Copy)]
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
/// where they lie. Packed to 32 bytes with 16-byte ABI alignment so stack
/// arrays in `stage_lists` / `stage_lists_stand_miss` avoid dynamic
/// `and rsp, -0x20` stack realignment.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Placed {
    chunk: usize,
    offset: u64,
    source: Source,
    len: u32,
    slot: u8,
}

#[derive(Clone, Copy)]
enum Source {
    TableSlot(u8),
    TablePersistent(u32),
    SlotTableSlot(u8),
    SlotTablePersistent(u32),
    /// From this word of `Scratch::words` on.
    Own(u32),
}

impl Source {
    #[inline(always)]
    fn table(at: At) -> Self {
        match at {
            At::Slot(s) => Self::TableSlot(s),
            At::Persistent(p) => Self::TablePersistent(p),
        }
    }

    #[inline(always)]
    fn slot_table(at: At) -> Self {
        match at {
            At::Slot(s) => Self::SlotTableSlot(s),
            At::Persistent(p) => Self::SlotTablePersistent(p),
        }
    }
}

const _: () = {
    assert!(std::mem::size_of::<Source>() == 8);
    assert!(std::mem::size_of::<Placed>() == 32);
    assert!(std::mem::align_of::<Placed>() == 16);
    assert!(std::mem::align_of::<State>() >= 64);
    assert!(std::mem::offset_of!(State, heaps) % 16 == 0);
    assert!(std::mem::offset_of!(State, host_heaps) % 16 == 0);
    assert!(std::mem::offset_of!(State, heap_tables) % 16 == 0);
};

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

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SeenEpochs {
    live: u16,
    list: u16,
    buf: u16,
    tex: u16,
    obj: u16,
}

impl Seen {
    #[inline(always)]
    fn epochs(&self) -> SeenEpochs {
        SeenEpochs {
            live: self.live_epoch,
            list: self.list_epoch,
            buf: self.buf_epoch,
            tex: self.tex_epoch,
            obj: self.obj_epoch,
        }
    }

    #[inline(always)]
    fn slot(&self, n: usize) -> SeenSlot {
        let p = n >> SEEN_PAGE_SHIFT;
        if let Some(Some(page)) = self.pages.get(p) {
            page[n & SEEN_PAGE_MASK]
        } else {
            SeenSlot::ZERO
        }
    }

    /// Prefetches the `SeenSlot` cache line for `n` without allocating a page.
    #[inline(always)]
    fn prefetch_slot(&self, n: usize) {
        #[cfg(target_arch = "x86_64")]
        if let Some(Some(page)) = self.pages.get(n >> SEEN_PAGE_SHIFT) {
            prefetch_t0(&page[n & SEEN_PAGE_MASK]);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = n;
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
        const {
            assert!(LIST_EPOCH_MASK & (LIST_TEX_PERM | LIST_OWNED_WRITE | LIST_OWNED_READ) == 0);
            assert!(BUF_EPOCH_MASK & (BUF_WRITE | BUF_READ) == 0);
        }
        debug_assert!(self.list_epoch <= LIST_EPOCH_MASK && self.buf_epoch <= BUF_EPOCH_MASK);
        if texture {
            if kind != ResourceType::Srv {
                return None;
            }
            if (s.list_gen & (LIST_EPOCH_MASK | LIST_TEX_PERM)) == (self.list_epoch | LIST_TEX_PERM) {
                return Some(Lasts::List);
            }
            (s.aux_gen == self.tex_epoch).then_some(Lasts::Counts)
        } else if kind == ResourceType::Uav {
            if (s.list_gen & (LIST_EPOCH_MASK | LIST_OWNED_WRITE)) == (self.list_epoch | LIST_OWNED_WRITE) {
                return Some(Lasts::List);
            }
            ((s.buf_gen & (BUF_EPOCH_MASK | BUF_WRITE)) == (self.buf_epoch | BUF_WRITE))
                .then_some(Lasts::Counts)
        } else {
            if (s.list_gen & (LIST_EPOCH_MASK | LIST_OWNED_READ)) == (self.list_epoch | LIST_OWNED_READ) {
                return Some(Lasts::List);
            }
            if s.aux_gen == self.obj_epoch {
                return Some(Lasts::Opening);
            }
            ((s.buf_gen & (BUF_EPOCH_MASK | BUF_READ)) == (self.buf_epoch | BUF_READ))
                .then_some(Lasts::Counts)
        }
    }

    #[cfg_attr(feature = "diagnostics", allow(dead_code))]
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

    /// Fuses [`Self::mark_named`] and [`Self::made_ready_fast`] into a single
    /// two-level `slot_mut(n)` page lookup for first-sight staged entries.
    #[inline(always)]
    fn mark_named_and_ready(&mut self, n: usize, texture: bool, steady: Option<Steady>) {
        let live_gen = self.live_epoch | if texture { LIVE_TEX_BIT } else { 0 };
        let list_epoch = self.list_epoch;
        let buf_epoch = self.buf_epoch;
        let tex_epoch = self.tex_epoch;
        let obj_epoch = self.obj_epoch;
        let (list_gen, buf_gen, aux_gen) = match steady {
            None => (0, 0, 0),
            Some(Steady::Held { writes }) => {
                (list_epoch | LIST_OWNED_READ | if writes { LIST_OWNED_WRITE } else { 0 }, 0, 0)
            }
            Some(Steady::Object) => (0, 0, obj_epoch),
            Some(Steady::Read) => (0, buf_epoch | BUF_READ, 0),
            Some(Steady::Any) => (0, buf_epoch | BUF_READ | BUF_WRITE, if texture { tex_epoch } else { 0 }),
            Some(Steady::Texture) => (0, 0, tex_epoch),
            Some(Steady::ListTexture) => (list_epoch | LIST_TEX_PERM, 0, 0),
        };
        let slot = self.slot_mut(n);
        *slot = SeenSlot { live_gen, list_gen, buf_gen, aux_gen };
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
mod bits_tests;
/// Default single dynamic slots a list takes at a time (`State::single`;
/// baked at `16`, `LARP_SINGLES_AT_ONCE` retired in NS3-4.4).
const DEFAULT_SINGLES_AT_ONCE: u32 = 16;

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
#[inline(always)]
fn direct_buffers_host() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        let on = !std::env::var("LARP_DIRECT_BUFFERS_HOST").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
        on
    }
    init()
}

/// `LARP_DIRECT_SRV_ALIGN`: `4` relaxes direct root-SRV alignment to 4 bytes; default `16`.
#[inline(always)]
fn direct_srv_align() -> u64 {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return u64::from(s);
    }
    #[cold]
    #[inline(never)]
    fn init() -> u64 {
        let align = if std::env::var("LARP_DIRECT_SRV_ALIGN").is_ok_and(|v| v.trim() == "4") {
            4u8
        } else {
            16u8
        };
        STATE.store(align, Ordering::Relaxed);
        u64::from(align)
    }
    init()
}

const DIRECT_CBV_KEY: u32 = 1 << 30;
const DIRECT_BUFFER_KEY: u32 = 1 << 31;

/// Normalizes `DirectMemo` `end_key = 0` for 4-byte `DirectConstant` Root SRVs when
/// the source is a constant buffer and `size >= d_end`, so consecutive PSOs reading
/// different in-bounds static spans of the same frame/camera CBV share one memo slot.
/// Out-of-range spans (`size < d_end`), root CBVs, and non-constant buffers keep their
/// full key so they never alias.
#[inline(always)]
fn direct_memo_end_key(is_constant: bool, cbv: bool, size: u32, d_end: u32) -> u32 {
    if is_constant && !cbv && size >= d_end {
        0
    } else {
        d_end | if cbv { DIRECT_CBV_KEY } else { 0 }
    }
}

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

#[inline(always)]
fn find_direct_constant(
    plan: &crate::pipeline::host::Plan,
    slot: u8,
) -> Option<&larp_shader::emit::DirectConstant> {
    plan.direct
        .get(usize::from(slot.wrapping_sub(larp_shader::emit::SLOT_DIRECT_BASE)))
        .filter(|d| d.root_slot == slot)
        .or_else(|| plan.direct.iter().find(|d| d.root_slot == slot))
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

#[derive(Clone, Copy)]
struct DirectHeapBounds {
    key: usize,
    start: u64,
    span: u64,
    host: *const crate::descriptor::host::HostHeap,
}

#[repr(C, align(64))]
#[derive(Default)]
struct DirectMemo {
    // Hot `get_handle` MRU state grouped into CL0 (64 bytes, no cross-line split).
    handle_list: (u64, u64),
    handle_heap: u64,
    handle_gen: u32,
    _handle_pad: u32,
    handle_mru: DirectHandleSlot,
    // Secondary / cold fields on CL1+.
    handle_slots: Vec<DirectHandleSlotSet>,
    list: (u64, u64),
    generation: u64,
    slots: Vec<DirectSlotSet>,
}

const _: () = {
    assert!(std::mem::align_of::<DirectMemo>() == 64);
    assert!(std::mem::offset_of!(DirectMemo, handle_mru) == 32);
};

#[derive(Clone, Copy, Default)]
struct DirectSlot {
    tag: u64,
    key: (u64, u32, u32),
    answer: u64,
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
struct DirectSlotSet([DirectSlot; 2]);

#[derive(Clone, Copy, Default)]
struct DirectHandleSlot {
    slot_va: u64,
    end_flags: u32,
    tag: u32,
    rec_key: u64,
    answer: u64,
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
struct DirectHandleSlotSet([DirectHandleSlot; 2]);

const _: () = {
    assert!(std::mem::size_of::<DirectSlot>() == 32);
    assert!(std::mem::size_of::<DirectSlotSet>() == 64);
    assert!(std::mem::align_of::<DirectSlotSet>() == 64);
    assert!(std::mem::size_of::<DirectHandleSlot>() == 32);
    assert!(std::mem::size_of::<DirectHandleSlotSet>() == 64);
    assert!(std::mem::align_of::<DirectHandleSlotSet>() == 64);
};

impl DirectSlot {
    const NONE: u64 = u64::MAX;
}

const DIRECT_SLOTS: usize = 512;
const DIRECT_HANDLE_SLOTS: usize = 512;
const DIRECT_SETS: usize = DIRECT_SLOTS / 2;
const DIRECT_HANDLE_SETS: usize = DIRECT_HANDLE_SLOTS / 2;
const DIRECT_HANDLE_GEN_LIMIT: u32 = 1u32 << 30;
/// Bit 31 marks a permanently-null / non-buffer handle entry whose `(rec_i, rec_gen)`
/// cannot yield a GPU VA across `list.id()`, `refresh_epoch`, or `heap_key` transitions.
/// Transient generation tags use `(1..DIRECT_HANDLE_GEN_LIMIT) << 1`, so bit 31 is always 0.
const DIRECT_HANDLE_PERM_NONE_TAG: u32 = 1u32 << 31;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HandleProbe {
    MruMatched,
    SetPrefetched(usize),
    Uninit,
}

impl DirectMemo {
    #[inline]
    fn get(&mut self, list: (u64, u64), key: (u64, u32, u32)) -> Option<Option<u64>> {
        if self.list != list || self.generation == 0 {
            self.list = list;
            self.forget();
        }
        if self.slots.is_empty() {
            return None;
        }
        let set = Self::set(key);
        let want = self.generation << 1;
        let ways = &mut self.slots.get_mut(set)?.0;
        let s = if (ways[0].tag & !1) == want && ways[0].key == key {
            &mut ways[0]
        } else if (ways[1].tag & !1) == want && ways[1].key == key {
            &mut ways[1]
        } else {
            return None;
        };
        if s.tag & 1 == 0 {
            s.tag |= 1;
        }
        Some((s.answer != DirectSlot::NONE).then_some(s.answer))
    }

    fn put(&mut self, key: (u64, u32, u32), gpu: Option<u64>) {
        if self.slots.is_empty() {
            self.slots.resize(DIRECT_SETS, DirectSlotSet::default());
        }
        if self.generation == 0 {
            self.forget();
        }
        let set = Self::set(key);
        let generation = self.generation;
        let ways = &mut self.slots[set].0;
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

    #[inline(always)]
    fn advance_handle_gen(&mut self) {
        let next = self.handle_gen.wrapping_add(1);
        if next >= DIRECT_HANDLE_GEN_LIMIT || next == 0 {
            if !self.handle_slots.is_empty() {
                self.handle_slots.fill(DirectHandleSlotSet::default());
            }
            self.handle_mru = DirectHandleSlot::default();
            self.handle_gen = 1;
        } else {
            self.handle_gen = next;
        }
    }

    #[inline(always)]
    fn prefetch_handle_miss_probe(&self, slot_va: u64, end_flags: u32) -> HandleProbe {
        if self.handle_mru.slot_va == slot_va && self.handle_mru.end_flags == end_flags {
            return HandleProbe::MruMatched;
        }
        if !self.handle_slots.is_empty() {
            let set = Self::handle_set(slot_va, end_flags);
            if let Some(s) = self.handle_slots.get(set) {
                prefetch_t0(s);
            }
            HandleProbe::SetPrefetched(set)
        } else {
            HandleProbe::Uninit
        }
    }

    #[inline(always)]
    fn prefetch_handle_miss(&self, slot_va: u64, end_flags: u32) {
        let _ = self.prefetch_handle_miss_probe(slot_va, end_flags);
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn get_handle_with_probe(
        &mut self,
        list: (u64, u64),
        heap: u64,
        slot_va: u64,
        end_flags: u32,
        rec_i: u32,
        rec_gen: u32,
        probe: HandleProbe,
    ) -> Result<Option<u64>, usize> {
        let list_changed =
            self.handle_list != list || self.handle_heap != heap || self.handle_gen == 0;
        if list_changed {
            self.handle_list = list;
            self.handle_heap = heap;
            if !self.handle_slots.is_empty() || self.handle_gen == 0 {
                self.advance_handle_gen();
            }
            if self.handle_slots.is_empty() {
                let set = match probe {
                    HandleProbe::SetPrefetched(set) => set,
                    HandleProbe::MruMatched | HandleProbe::Uninit => {
                        Self::handle_set(slot_va, end_flags)
                    }
                };
                return Err(set);
            }
        }
        let rec_key = (u64::from(rec_gen) << 32) | u64::from(rec_i);
        let want = self.handle_gen << 1;
        let set = match probe {
            HandleProbe::MruMatched => {
                let mru_tag = self.handle_mru.tag & !1;
                if (mru_tag == want || mru_tag == DIRECT_HANDLE_PERM_NONE_TAG)
                    && self.handle_mru.rec_key == rec_key
                {
                    let ans = self.handle_mru.answer;
                    return Ok((ans != DirectSlot::NONE).then_some(ans));
                }
                Self::handle_set(slot_va, end_flags)
            }
            HandleProbe::SetPrefetched(set) => set,
            HandleProbe::Uninit => return Err(Self::handle_set(slot_va, end_flags)),
        };
        let Some(slot_set) = self.handle_slots.get_mut(set) else {
            return Err(set);
        };
        let ways = &mut slot_set.0;
        let w0_tag = ways[0].tag & !1;
        let w1_tag = ways[1].tag & !1;
        let s = if (w0_tag == want || w0_tag == DIRECT_HANDLE_PERM_NONE_TAG)
            && ways[0].slot_va == slot_va
            && ways[0].end_flags == end_flags
            && ways[0].rec_key == rec_key
        {
            &mut ways[0]
        } else if (w1_tag == want || w1_tag == DIRECT_HANDLE_PERM_NONE_TAG)
            && ways[1].slot_va == slot_va
            && ways[1].end_flags == end_flags
            && ways[1].rec_key == rec_key
        {
            &mut ways[1]
        } else {
            return Err(set);
        };
        if s.tag & 1 == 0 {
            s.tag |= 1;
        }
        let matched = *s;
        if self.handle_mru.slot_va != matched.slot_va
            || self.handle_mru.end_flags != matched.end_flags
            || self.handle_mru.rec_key != matched.rec_key
            || self.handle_mru.tag != matched.tag
            || self.handle_mru.answer != matched.answer
        {
            self.handle_mru = matched;
        }
        Ok((matched.answer != DirectSlot::NONE).then_some(matched.answer))
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn get_handle(
        &mut self,
        list: (u64, u64),
        heap: u64,
        slot_va: u64,
        end_flags: u32,
        rec_i: u32,
        rec_gen: u32,
    ) -> Option<Option<u64>> {
        let probe = if self.handle_mru.slot_va == slot_va && self.handle_mru.end_flags == end_flags {
            HandleProbe::MruMatched
        } else if !self.handle_slots.is_empty() {
            HandleProbe::SetPrefetched(Self::handle_set(slot_va, end_flags))
        } else {
            HandleProbe::Uninit
        };
        self.get_handle_with_probe(list, heap, slot_va, end_flags, rec_i, rec_gen, probe).ok()
    }

    #[cold]
    #[inline(never)]
    fn init_or_wrap_handle(&mut self) {
        if self.handle_slots.is_empty() {
            self.handle_slots.resize(DIRECT_HANDLE_SETS, DirectHandleSlotSet::default());
        }
        if self.handle_gen == 0 || self.handle_gen >= DIRECT_HANDLE_GEN_LIMIT {
            self.advance_handle_gen();
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn put_handle_in_set_raw(
        &mut self,
        slot_va: u64,
        end_flags: u32,
        set: usize,
        rec_i: u32,
        rec_gen: u32,
        gpu: Option<u64>,
        perm_none: bool,
    ) {
        if self.handle_slots.is_empty() {
            self.init_or_wrap_handle();
        }
        debug_assert!(self.handle_gen != 0 && self.handle_gen < DIRECT_HANDLE_GEN_LIMIT);
        let rec_key = (u64::from(rec_gen) << 32) | u64::from(rec_i);
        let want = self.handle_gen << 1;
        let entry_tag = if perm_none { DIRECT_HANDLE_PERM_NONE_TAG } else { want };
        let answer = if perm_none {
            DirectSlot::NONE
        } else {
            gpu.unwrap_or(DirectSlot::NONE)
        };
        let new_slot = DirectHandleSlot {
            slot_va,
            end_flags,
            tag: entry_tag,
            rec_key,
            answer,
        };
        self.handle_mru = new_slot;
        let ways = &mut self.handle_slots[set].0;
        let w0_tag = ways[0].tag & !1;
        let w0_live = w0_tag == want || w0_tag == DIRECT_HANDLE_PERM_NONE_TAG;
        if w0_live && ways[0].slot_va == slot_va && ways[0].end_flags == end_flags {
            ways[0].tag = entry_tag;
            ways[0].rec_key = rec_key;
            ways[0].answer = answer;
            return;
        }
        let w1_tag = ways[1].tag & !1;
        let w1_live = w1_tag == want || w1_tag == DIRECT_HANDLE_PERM_NONE_TAG;
        let way1_hit = w1_live && ways[1].slot_va == slot_va && ways[1].end_flags == end_flags;
        if way1_hit
            && w1_tag == entry_tag
            && ways[1].rec_key == rec_key
            && ways[1].answer == answer
        {
            if ways[1].tag & 1 == 0 {
                ways[1].tag |= 1;
            }
            return;
        }
        if way1_hit || w0_live {
            let mut old0 = ways[0];
            if !way1_hit && (old0.tag & 1) != 0 && (ways[1].tag & 1) != 0 && w1_live {
                old0.tag &= !1;
            }
            ways[1] = old0;
        }
        ways[0] = new_slot;
    }

    /// Inserts into precomputed `set` (returned by `get_handle_with_probe` miss),
    /// skipping redundant `handle_set` hashing and `handle_gen` wrap checks.
    #[inline]
    fn put_handle_in_set(
        &mut self,
        slot_va: u64,
        end_flags: u32,
        set: usize,
        rec_i: u32,
        rec_gen: u32,
        gpu: Option<u64>,
    ) {
        self.put_handle_in_set_raw(slot_va, end_flags, set, rec_i, rec_gen, gpu, false);
    }

    /// Inserts a permanently-null / non-buffer handle resolution whose `(rec_i, rec_gen)`
    /// cannot yield a GPU VA across `list.id()`, `refresh_epoch`, or `heap_key` transitions.
    #[inline]
    fn put_handle_perm_none_in_set(
        &mut self,
        slot_va: u64,
        end_flags: u32,
        set: usize,
        rec_i: u32,
        rec_gen: u32,
    ) {
        self.put_handle_in_set_raw(slot_va, end_flags, set, rec_i, rec_gen, None, true);
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    fn put_handle(
        &mut self,
        slot_va: u64,
        end_flags: u32,
        rec_i: u32,
        rec_gen: u32,
        gpu: Option<u64>,
    ) {
        if self.handle_slots.is_empty()
            || self.handle_gen == 0
            || self.handle_gen >= DIRECT_HANDLE_GEN_LIMIT
        {
            self.init_or_wrap_handle();
        }
        let set = Self::handle_set(slot_va, end_flags);
        self.put_handle_in_set(slot_va, end_flags, set, rec_i, rec_gen, gpu);
    }

    fn forget(&mut self) {
        if !self.slots.is_empty() {
            self.generation += 1;
        }
    }

    #[inline(always)]
    fn handle_set(slot_va: u64, end_flags: u32) -> usize {
        let mut h = slot_va.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ u64::from(end_flags).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (h >> (64 - DIRECT_HANDLE_SETS.trailing_zeros())) as usize
    }

    #[inline(always)]
    fn set((address, size, end): (u64, u32, u32)) -> usize {
        let mut h = address.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (u64::from(size) << 32 | u64::from(end)).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (h >> (64 - DIRECT_SETS.trailing_zeros())) as usize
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
            let total = DRAWN.fetch_add(u64::from(d), Ordering::Relaxed) + u64::from(d);
            note_draw_frame(crate::frame::current(), total);
        }
        let c = std::mem::replace(&mut self.local_dispatched, 0);
        if c != 0 {
            DISPATCHED.fetch_add(u64::from(c), Ordering::Relaxed);
        }
    }
}

/// Frames with at most this many draws are fullscreen movies or loading screens
/// (`W11A++-16`, `L7-slaktarnvi fc59215`; gameplay renders thousands of draws).
const QUIET_FRAME_DRAWS: u64 = 300;
static QUIET_FRAME_SEEN: AtomicU64 = AtomicU64::new(u64::MAX);
static QUIET_DRAWS_AT_START: AtomicU64 = AtomicU64::new(0);
static LAST_FRAME_DRAWS: AtomicU64 = AtomicU64::new(u64::MAX);

fn note_draw_frame(frame: u64, drawn: u64) {
    let seen = QUIET_FRAME_SEEN.load(Ordering::Relaxed);
    if seen != frame
        && QUIET_FRAME_SEEN
            .compare_exchange(seen, frame, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        let start = QUIET_DRAWS_AT_START.swap(drawn, Ordering::Relaxed);
        if seen != u64::MAX {
            LAST_FRAME_DRAWS.store(drawn.saturating_sub(start), Ordering::Relaxed);
        }
    }
}

/// Whether the previous completed frame was a quiet fullscreen movie/loading
/// frame (`<= 300` draws). Used by ultrawide Bink pillarboxing (`W11A++-16`)
/// and F9 `LowGate` loading detection (`W11E+-1-wire`).
pub(crate) fn is_quiet_frame() -> bool {
    LAST_FRAME_DRAWS.load(Ordering::Relaxed) <= QUIET_FRAME_DRAWS
}

/// Opt-out for ultrawide 21:9/32:9 fullscreen Bink pillarboxing (`LARP_BINK_PILLARBOX=0`).
fn bink_pillarbox_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_BINK_PILLARBOX")
            .ok()
            .as_deref()
            .map(str::trim)
            .is_some_and(|v| {
                ["0", "off", "false", "no"]
                    .iter()
                    .any(|w| v.eq_ignore_ascii_case(w))
            })
    })
}

/// Returns `(left, width)` for a centered 16:9 viewport inside a wider ultrawide
/// target (`21:9`, `32:9`), or `None` when the target is 16:9 or narrower.
fn centred_16_9_viewport(target: (f32, f32)) -> Option<(f32, f32)> {
    let (w, h) = target;
    if h <= 0.0 || w / h <= 16.0 / 9.0 + 0.01 {
        return None;
    }
    let width = (h * 16.0 / 9.0).round();
    Some((((w - width) / 2.0).round(), width))
}

/// Detects fullscreen Bink video SRV descriptors: either a 3-plane YUV `R8_UNORM`
/// (`61`) / `R8_TYPELESS` (`60`) trio (1 full-res 16:9 luma plane >= 640x360 plus
/// >= 2 half-resolution chroma planes within 32 px padding) or a 16:9 `NV12`/`YUY2`
/// (`103`/`107`) video surface.
fn srvs_look_like_bink_movie(srvs: &[(u32, u32, i32)]) -> bool {
    let mut luma: Option<(u32, u32)> = None;
    for &(w, h, fmt) in srvs {
        if w < 640 || h < 360 {
            continue;
        }
        let aspect = w as f32 / h as f32;
        if !(1.70..=1.86).contains(&aspect) {
            continue;
        }
        if matches!(fmt, 103 | 107) {
            return true;
        }
        if matches!(fmt, 60 | 61) && luma.is_none_or(|(lw, lh)| w * h > lw * lh) {
            luma = Some((w, h));
        }
    }
    let Some((yw, yh)) = luma else {
        return false;
    };
    let (half_w, half_h) = (yw / 2, yh / 2);
    let chroma_planes = srvs
        .iter()
        .filter(|&&(w, h, fmt)| {
            matches!(fmt, 60 | 61)
                && w.abs_diff(half_w) <= 32
                && h.abs_diff(half_h) <= 32
        })
        .count();
    chroma_planes >= 2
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

/// Draws, mesh dispatches and dispatches intentionally skipped because their
/// pipeline was marked `left_out` by policy since the last call.
pub(crate) fn take_left_out() -> u64 {
    LEFT_OUT.swap(0, Ordering::Relaxed)
}

/// Monotonic session total of intentionally left-out draws, mesh dispatches
/// and dispatches (never reset by [`take_left_out`]).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn left_out_total() -> u64 {
    LEFT_OUT_TOTAL.load(Ordering::Relaxed)
}
/// A root UAV's dynamic slot in a list, the host copy it shows, and whether a
/// shader that stores can reuse it (`W14A-5`, `02-larpcity #370` `b1b80864a`).
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>, bool);

fn resolve_root_uav_slot<S: Clone, K: Eq>(
    cache: &mut Vec<(K, (u32, Option<S>, bool))>,
    key: K,
    address: Option<u64>,
    writes: bool,
    is_uploaded: impl Fn(&S) -> bool,
    build: impl FnOnce() -> Option<(u32, Option<S>)>,
) -> Option<(u32, Option<(u64, S)>)> {
    // A read-only bind may have cached an uploaded copy or a null slot for a
    // copy without UAV support. Rebuild on the first store after eviction.
    if let Some((_, (index, shadow, writable))) = cache.iter().find(|(k, _)| *k == key)
        && (!writes || *writable)
    {
        return Some((*index, address.zip(shadow.clone())));
    }
    if writes && let Some(a) = address {
        // A sizeless root view uses the object containing its first byte.
        crate::bufobj::shader_writes(a, 1);
    }
    let (index, shadow) = build()?;
    let writable = writes || address.is_none() || shadow.as_ref().is_some_and(|s| !is_uploaded(s));
    if let Some((_, entry)) = cache.iter_mut().find(|(k, _)| *k == key) {
        *entry = (index, shadow.clone(), writable);
    } else {
        cache.push((key, (index, shadow.clone(), writable)));
    }
    Some((index, address.zip(shadow)))
}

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
static DROPPED: AtomicU64 = AtomicU64::new(0);
/// Every draw, mesh dispatch and dispatch counted in [`DROPPED`] since the start, never
/// reset by [`take_dropped`] (drives the F9 `drops / misses` integrity row).
static DROPPED_TOTAL: AtomicU64 = AtomicU64::new(0);
/// Intentional `Pending::is_left_out()` skips separated from genuine missing-PSO drops.
static LEFT_OUT: AtomicU64 = AtomicU64::new(0);
static LEFT_OUT_TOTAL: AtomicU64 = AtomicU64::new(0);

/// Exact cause breakdown for graphics/mesh draws dropped after pipeline resolution
/// (`prepare_for`, `bind_inner`, `input_buffers`) so `BNT-170`-style missing-geometry
/// frames never silently report `dropped=0`.
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SilentDropReason {
    KindMismatch = 0,
    RectIndexed = 1,
    QuadPipeline = 2,
    BindHeaps = 3,
    BindRtGuard = 4,
    BindLists = 5,
    BindMemory = 6,
    BindRootCbv = 7,
    BindHeapTable = 8,
    BindRootSrv = 9,
    BindRootUav = 10,
    BindOther = 11,
    IbMissing = 12,
    IbEmpty = 13,
}

impl SilentDropReason {
    const COUNT: usize = 14;
    const NAMES: [&'static str; Self::COUNT] = [
        "kind_mismatch",
        "rect_indexed",
        "quad_pipe",
        "bind_heaps",
        "bind_rt_guard",
        "bind_lists",
        "bind_memory",
        "bind_root_cbv",
        "bind_heap_table",
        "bind_root_srv",
        "bind_root_uav",
        "bind_other",
        "ib_missing",
        "ib_empty",
    ];
}

static SILENT_DROPS: [AtomicU64; SilentDropReason::COUNT] =
    [const { AtomicU64::new(0) }; SilentDropReason::COUNT];

#[cold]
#[inline(never)]
pub(crate) fn note_silent_drop(reason: SilentDropReason) {
    SILENT_DROPS[reason as usize].fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn take_silent_drops() -> [u64; SilentDropReason::COUNT] {
    std::array::from_fn(|i| SILENT_DROPS[i].swap(0, Ordering::Relaxed))
}

pub(crate) fn format_silent_drops(counts: &[u64; SilentDropReason::COUNT]) -> Option<String> {
    let total: u64 = counts.iter().sum();
    if total == 0 {
        return None;
    }
    let mut parts = Vec::new();
    for (i, &n) in counts.iter().enumerate() {
        if n > 0 {
            parts.push(format!("{}={n}", SilentDropReason::NAMES[i]));
        }
    }
    Some(format!("total={total} ({})", parts.join(", ")))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DropClass {
    Dropped,
    LeftOut,
}

#[inline]
const fn classify_missing_pipeline(unresolved: bool, left_out: bool) -> DropClass {
    if unresolved && left_out {
        DropClass::LeftOut
    } else {
        DropClass::Dropped
    }
}

#[inline]
fn note_dropped() {
    DROPPED.fetch_add(1, Ordering::Relaxed);
    DROPPED_TOTAL.fetch_add(1, Ordering::Relaxed);
}

#[inline]
fn note_left_out() {
    LEFT_OUT.fetch_add(1, Ordering::Relaxed);
    LEFT_OUT_TOTAL.fetch_add(1, Ordering::Relaxed);
}

#[inline]
fn record_missing_draw_drop(unresolved: bool, pipeline: usize) {
    let left_out = unresolved && crate::pipeline::is_left_out(pipeline as This);
    match classify_missing_pipeline(unresolved, left_out) {
        DropClass::LeftOut => note_left_out(),
        DropClass::Dropped => {
            note_dropped();
            #[cfg(feature = "diagnostics")]
            dropped(pipeline);
        }
    }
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
/// guards (`Shadow::refresh_exact`); without one `left` bytes from there,
/// as root views always were. Counted either way (diagnostics).
/// Callers pass `left = shadow.left(address)`, avoiding a redundant lookup.
fn refresh_root_srv(list: &HostList, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: u64, size: u64, left: u64) {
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
    crate::rootsize::used(false, address, size, left, left);
    shadow.refresh(list, address, left, Ask::sizeless(Who::RootSrv));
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

#[cold]
#[inline(never)]
fn warn_empty_table_entry_cold() {
    once!("table entry: one its layout names holds no view, it is given the null slot");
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
    pub(crate) fn resolve_pipeline(&mut self) -> Option<&'static HostPipeline> {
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
            self.pipeline_mru = [(0, None); 4];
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
        self.pipeline_mru = [(0, None); 4];
        self.pipeline_epoch = 0;
        self.pipeline_traces = (0, false);
        self.bump_draw_state();
        self.dirty = true;
    }

    /// Clean-room `ID3D12GraphicsCommandList::ClearState(pPipelineState)` state reset:
    /// clears bound pipeline, root signatures/arguments, descriptor heaps, IA/OM/RS
    /// bindings, and shadow mirrors (binding `pipeline` if non-null) WITHOUT
    /// releasing resources, dynamic descriptor slots, upload blocks, or caches
    /// backing commands already recorded on the open command list.
    pub(crate) fn clear_state(&mut self, pipeline: This) {
        use crate::host::Reuse;
        self.pipeline = pipeline as usize;
        self.heaps = HeapPair([0; 2]);
        self.graphics.reuse();
        self.compute.reuse();
        self.root_constants[0].clear();
        self.root_constants[1].clear();
        let mut vmask = self.vertex_mask;
        while vmask != 0 {
            let i = vmask.trailing_zeros() as usize;
            self.vertex[i] = VertexView::default();
            vmask &= vmask - 1;
        }
        self.vertex_mask = 0;
        self.index = IndexView::default();
        self.targets.reuse();
        self.depth = 0;
        self.targets_key = 0;
        self.depth_state = 0;
        self.targets_noted = None;
        self.topology = 0;
        self.topology_set = false;
        self.host_topology = 0;
        self.target_handles.reuse();
        self.depth_handle = 0;
        self.targets_set = false;
        self.target_views.reuse();
        self.depth_view = None;
        self.viewports.reuse();
        self.scissors.reuse();
        self.blend = None;
        self.corona = crate::corona::Override::default();
        self.stencil = None;
        self.depth_bounds = None;
        self.shading_rate = None;
        self.shading_rate_image = 0;
        if let Some(res) = self.vrs_bound.take() {
            // Keep previously bound VRS image alive until the recording finishes.
            self.held.push(HeldResource(res));
        }
        self.ff_dirty = 0;
        self.mdei_ff_deferred = 0;
        self.ff_host_set = 0;
        self.table_gen = [0; 2];
        self.constants_gen = [0; 2];
        self.view_gen = [0; 2];
        self.mdei_table_dirty_mask = [0; 2];
        self.last_indirect_sig = (0, 0, 0);
        self.direct.forget();
        self.stage_table_hits[0].invalidate_all();
        self.stage_table_hits[1].invalidate_all();
        self.quad_mask = None;
        self.quad_classed = None;
        self.quad_bits = 0;
        #[cfg(feature = "diagnostics")]
        {
            self.quad_unused = false;
        }
        self.raw_binding = None;
        self.host_pipeline = 0;
        self.resolved_pipeline = (0, None);
        self.pipeline_mru = [(0, None); 4];
        self.pipeline_epoch = 0;
        self.pipeline_traces = (0, false);
        self.host_depth_bias = None;
        self.host_roots = [0; 2];
        self.host_heaps = HeapPair([0; 2]);
        self.host_heaps_staged = false;
        self.heap_tables = Default::default();
        self.input_vertex = None;
        self.input_index = None;
        if let Some(m) = self.ia_mirror.as_deref_mut() {
            m.forget();
        }
        self.input_copies.reuse();
        if self.has_rect_indirect_cache {
            for slot in self.rect_indirect_cache.iter_mut() {
                *slot = None;
            }
            self.has_rect_indirect_cache = false;
        }
        if self.has_corner_indirect_cache {
            if let Some(cache) = self.corner_indirect_cache.as_deref_mut() {
                for slot in cache.iter_mut() {
                    *slot = None;
                }
            }
            self.has_corner_indirect_cache = false;
        }
        if let Some(tr) = self.table_reuse.as_deref_mut() {
            tr.clear();
        }
        self.v2_bind.clear();
        self.slot_table_gen = self.slot_table_gen.wrapping_add(1);
        if self.slot_table_gen == 0 {
            self.slot_table_gen = 1;
            for slots in self.table_slots.iter_mut() {
                for st in slots.iter_mut() {
                    st.forget();
                    st.state_gen = 0;
                }
            }
            self.table_slots_dirty = [0; 2];
            self.table_slots_dirty_hi = false;
            self.slot_table_sweep = 0;
        }
        #[cfg(not(feature = "diagnostics"))]
        {
            self.root_srv_cache_mask = [0; 2];
            self.indirect_args_cache.list_id = 0;
            self.indirect_count_cache.list_id = 0;
            self.draw_state_gen = 0;
            self.last_draw.valid = false;
            self.last_draw_prev = (0, 0, 0, 0);
        }
        self.bump_draw_state();
        // Stay dirty so subsequent Reset/submit still drains preserved `held`,
        // `dynamic`, `upload_blocks`, and `memo`.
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
            discard_tainted_list,
            discard_tainted_epoch,
            viewports,
            scissors,
            blend,
            corona,
            stencil,
            depth_bounds,
            shading_rate,
            shading_rate_image,
            vrs_bound,
            ff_dirty,
            mdei_ff_deferred,
            ff_host_set,
            host_topology,
            table_gen,
            constants_gen,
            view_gen,
            mdei_table_dirty_mask,
            direct,
            last_indirect_sig,
            table_slab,
            quad_mask,
            quad_classed,
            quad_bits,
            #[cfg(feature = "diagnostics")]
            quad_unused,
            #[cfg(feature = "diagnostics")]
            views,
            raw_binding,
            host_pipeline,
            resolved_pipeline,
            pipeline_mru,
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
            #[cfg(not(feature = "diagnostics"))]
            readable_cache: _,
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
            no_old_shadows,
            singles,
            byte_views,
            const_views,
            null_const_slot,
            nvapi_views,
            fed_held_list,
            list_views,
            last_list_view,
            stage_table_hits,
            tables_gone,
            upload_blocks,
            part,
            scratch,
            memo,
            input_vertex,
            input_index,
            ia_mirror,
            input_copies,
            rect_indirect_cache,
            has_rect_indirect_cache,
            corner_indirect_cache,
            has_corner_indirect_cache,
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
            pass_has_drawn,
            pass_boundary_epoch,
            pass_gather_batch,
            prepass_queue,
            expanded_batch,
            cached_retained_bytes: _,
            retained_age: _,
            table_reuse,
            v2_bind,
        } = self;
        if let Some(tr) = table_reuse.as_deref_mut() {
            tr.clear();
        }
        v2_bind.clear();
        *pass_has_drawn = false;
        *pass_boundary_epoch = u64::MAX;
        if let Some(batch) = pass_gather_batch.as_deref_mut() {
            batch.clear();
        }
        if let Some(queue) = prepass_queue.as_deref_mut() {
            queue.clear();
        }
        mdei_run.prepass_pending = false;
        if let Some(batch) = expanded_batch.as_deref_mut() {
            batch.clear();
        }
        mdei_run.expanded_pending = false;
        if mdei_run.active || !mdei_run.draws.is_empty() || !mdei_run.buf_raws.is_empty() {
            mdei_run.clear_for_reuse();
        }
        mdei_run.window_vis_latch.clear();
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
        *no_old_shadows = false;
        *pipeline = 0;
        *heaps = HeapPair([0; 2]);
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
        *discard_tainted_list = 0;
        *discard_tainted_epoch = 0;
        viewports.reuse();
        scissors.reuse();
        *blend = None;
        *corona = crate::corona::Override::default();
        *stencil = None;
        *depth_bounds = None;
        *shading_rate = None;
        *shading_rate_image = 0;
        if let Some(res) = vrs_bound.take() {
            reap.push_resource(res);
        }
        *ff_dirty = 0;
        *mdei_ff_deferred = 0;
        *ff_host_set = 0;
        *host_topology = 0;
        *table_gen = [0; 2];
        *constants_gen = [0; 2];
        *view_gen = [0; 2];
        *mdei_table_dirty_mask = [0; 2];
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
        *raw_binding = None;
        *host_pipeline = 0;
        *resolved_pipeline = (0, None);
        *pipeline_mru = [(0, None); 4];
        *pipeline_epoch = 0;
        *pipeline_traces = (0, false);
        *host_depth_bias = None;
        *dirty = false;
        *host_roots = [0; 2];
        *host_heaps = HeapPair([0; 2]);
        *host_heaps_staged = false;
        *heap_tables = Default::default();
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
            for (_, (_, shadow, _)) in root_uav_slots.drain(..) {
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
        // `lent` is only ever a default placeholder `Box<Built>` temporarily parked
        // inside a table slot across `State::stand()` (never read or mutated there),
        // so skip dereferencing its cold heap cache lines on every list reset.
        if let Some(b) = lent.as_ref() {
            debug_assert!(!b.made && !b.prior && b.word_len == 0 && b.dirty_word_len == 0 && b.owed == 0);
        }
        singles.0 = 0;
        singles.1.reuse();
        byte_views.reuse();
        const_views.reuse();
        *null_const_slot = (0, 0);
        if let Some(views) = nvapi_views.as_deref_mut() {
            views.clear();
        }
        *fed_held_list = 0;
        direct.forget();
        list_views.reuse();
        *last_list_view = (0, 0, ListView::default());
        stage_table_hits[0].invalidate_all();
        stage_table_hits[1].invalidate_all();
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
        if let Some(m) = ia_mirror.as_deref_mut() {
            m.forget();
        }
        input_copies.reuse();
        if *has_rect_indirect_cache {
            for slot in rect_indirect_cache.iter_mut() {
                *slot = None;
            }
            *has_rect_indirect_cache = false;
        }
        if *has_corner_indirect_cache {
            if let Some(cache) = corner_indirect_cache.as_deref_mut() {
                for slot in cache.iter_mut() {
                    *slot = None;
                }
            }
            *has_corner_indirect_cache = false;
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
        if self.ia_mirror.is_some() {
            bytes += std::mem::size_of::<HostIaMirror>();
        }
        if let Some(tr) = self.table_reuse.as_deref() {
            bytes += tr.retained_bytes();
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
            self.pipeline_mru = [(0, None); 4];
        }
        let traces = crate::pipeline::host_pipeline(p as This).is_some_and(|hp| hp.traces_structures);
        self.pipeline_traces = (p, traces);
        self.pipeline_epoch = cur_epoch;
        traces
    }
}

/// Per-thread 256-set x 2-way associative (512-entry, 32 B/set) TLS cache of
/// `(title_pipeline, &'static HostPipeline)` self-invalidated on
/// `pipeline::invalidation_epoch()` or 32-frame bucket rollover.
/// Both ways of a set live in the same 32-byte half-cache-line, hits do zero
/// writes, and shrinking to 256 sets (16 KiB) keeps the table L1D-resident
/// behind `State::pipeline_mru`.
const PIPELINE_TLS_SETS: usize = 256;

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
        // Fibonacci multiplicative hash on 64B-aligned PSO address -> top 8 bits (0..255).
        ((ptr >> 6).wrapping_mul(0x9E37_79B9_7F4A_7C15usize)) >> (64 - PIPELINE_TLS_SETS.trailing_zeros())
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
            len: span.words as u32,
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

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn stage_lists_fast_slot_table(
    b: &Built,
    table_plan: &crate::pipeline::host::TablePlan,
    reads: Reads<'_>,
    at: At,
    slot: u8,
    len: u32,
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
            source: Source::slot_table(at),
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
                source: Source::table(at),
                len,
                chunk: b.chunk,
                offset: b.offset,
            });
        }
        if need_mask == b.slot_mask {
            return Some(Placed {
                slot,
                source: Source::slot_table(at),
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
        let hp = if next != 0 && self.pipeline_epoch == cur_epoch {
            if let Some(pos) = self.pipeline_mru.iter().position(|e| e.0 == next && e.1.is_some()) {
                let hit = self.pipeline_mru[pos];
                if pos > 0 {
                    self.pipeline_mru.copy_within(0..pos, 1);
                    self.pipeline_mru[0] = hit;
                }
                hit.1
            } else {
                lookup_pipeline_cached(pipeline, cur_epoch)
            }
        } else {
            if self.pipeline_epoch != cur_epoch {
                self.pipeline_mru = [(0, None); 4];
            }
            lookup_pipeline_cached(pipeline, cur_epoch)
        };
        if let Some(h) = hp {
            self.resolved_pipeline = (next, Some(h));
            self.pipeline_traces = (next, h.traces_structures);
            if self.pipeline_mru[0].0 != next {
                if let Some(pos) = self.pipeline_mru.iter().position(|e| e.0 == next) {
                    self.pipeline_mru.copy_within(0..pos, 1);
                } else {
                    self.pipeline_mru.copy_within(0..3, 1);
                }
                self.pipeline_mru[0] = (next, Some(h));
            }
            if !h.stages.is_empty() {
                prefetch_t0(h.stages.as_ptr());
            }
        } else {
            self.resolved_pipeline = (0, None);
            self.pipeline_traces = (0, false);
        }
        self.pipeline_epoch = cur_epoch;
        if next != prev {
            // Un-defer any pending FF updates across a PSO switch so the next draw
            // flushes the MDEI run and emits exact OM state before the new PSO runs.
            self.mdei_ff_deferred = 0;
        }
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

/// Pure policy (`W22A-19(c)`, `117-sacirema c6130aa`): whether a draw whose
/// quad-sample mask enables `<= 1` pixel should be temporarily hidden
/// while its quad-mask pipeline variant is still compiling.
#[inline]
fn hidden_while_made(class: Quad, variant_on_its_way: impl FnOnce() -> bool) -> bool {
    matches!(class, Quad::Pixels(pixels, _) if pixels.count_ones() <= 1) && variant_on_its_way()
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
    /// pixel stage; `None` to hide a `<= 1`-pixel draw while its variant is
    /// compiling (`W22A-19(c)`), else `Some(p)`.
    fn quad_pipeline<'p>(&mut self, p: &'p HostPipeline) -> Option<&'p HostPipeline> {
        #[cfg(feature = "diagnostics")]
        if self.quad_mask.is_some() {
            self.quad_used();
        }
        let Quad::Pixels(pixels, _partial) = self.quad_class(p) else {
            return Some(p);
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
                Some(v)
            }
            _ => {
                if hidden_while_made(Quad::Pixels(pixels, _partial), || {
                    crate::pipeline::quad_variant_on_its_way(self.pipeline as This)
                }) {
                    return None;
                }
                #[cfg(feature = "diagnostics")]
                quad_count(QuadN::Whole, 1);
                Some(p)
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
    fn has_any_indirect_cache(&self) -> bool {
        self.has_rect_indirect_cache || self.has_corner_indirect_cache
    }

    #[inline]
    fn clear_rect_indirect_cache(&mut self) {
        if self.has_rect_indirect_cache {
            for slot in &mut self.rect_indirect_cache {
                *slot = None;
            }
            self.has_rect_indirect_cache = false;
        }
    }

    #[inline]
    fn clear_corner_indirect_cache(&mut self) {
        if self.has_corner_indirect_cache {
            if let Some(cache) = self.corner_indirect_cache.as_deref_mut() {
                for slot in cache.iter_mut() {
                    *slot = None;
                }
            }
            self.has_corner_indirect_cache = false;
        }
    }

    #[inline]
    fn clear_all_indirect_caches(&mut self) {
        self.clear_rect_indirect_cache();
        self.clear_corner_indirect_cache();
    }

    #[inline]
    const fn title_host_topology(topology: u32) -> u32 {
        match topology {
            RECTANGLES | TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => 4,
            t => t,
        }
    }

    /// Updates `v2_bind`, `host_topology`, `ff_host_set`, and `ff_dirty` for a
    /// Tier-A `CornerVs` draw requiring `D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST` (4).
    /// Returns `true` iff the caller must emit `IASetPrimitiveTopology(TRIANGLELIST)`.
    #[inline]
    fn apply_corner_triangle_topology(&mut self) -> bool {
        const TRI: u32 =
            windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST.0 as u32;
        let switched = self.v2_bind.check_and_update_topology(TRI as i32);
        if switched {
            self.bump_draw_state();
        } else {
            crate::indirect::note_corner_topo_elided();
        }
        self.host_topology = TRI;
        self.ff_host_set |= FF_TOPOLOGY;
        if self.topology_set && Self::title_host_topology(self.topology) != TRI {
            self.ff_dirty |= FF_TOPOLOGY;
        } else {
            self.ff_dirty &= !FF_TOPOLOGY;
        }
        switched
    }

    /// Ensures `D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST` is bound on `list` for a
    /// Tier-A `CornerVs` draw without invalidating `v2_bind` on every draw.
    #[inline]
    fn ensure_corner_triangle_topology(&mut self, list: &HostList) {
        if self.apply_corner_triangle_topology() {
            let topo = windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
            // SAFETY: live open graphics command list with Corner VS PSO bound.
            unsafe {
                list.list.IASetPrimitiveTopology(topo);
            }
        }
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        let mut next = [0usize; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                next[usize::from(samplers)] = h as usize;
            }
        }
        let next = HeapPair(next);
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

    #[inline]
    fn apply_table_binding(
        &mut self,
        c: usize,
        compute: bool,
        slot_gen: u64,
        slot: u32,
        handle: u64,
        layout: Option<u64>,
        slot_dirty_lo: &mut u64,
    ) -> bool {
        let slots = &mut self.table_slots[c];
        let s = slot as usize;
        if slots.len() <= s {
            Self::grow_table_slots(slots, s + 1);
        }
        // SAFETY: `grow_table_slots` resized `slots` to at least `s + 1`.
        let at = unsafe { slots.get_unchecked_mut(s) };
        at.sync_gen(slot_gen);
        let mut mutated = false;
        if let Some(layout) = layout {
            mutated = true;
            if !at.dirty {
                at.dirty = true;
            }
            if at.cached_bytes != usize::MAX {
                at.cached_bytes = usize::MAX;
            }
            if s < 64 {
                *slot_dirty_lo |= 1u64 << s;
            } else {
                self.table_slots_dirty_hi = true;
            }
            if at.built.made || at.built.prior {
                if layout != 0 && at.built.layout != 0 && at.built.layout != layout {
                    Self::swap_table_alt_layout(at, &mut self.built_pool, &mut self.built_pool_bytes, layout);
                    // Preserve `prior` across consecutive fills of the same slot before a draw
                    // so double-fills still hit incremental carry builds instead of cold rebuilds.
                    at.built.prior = at.built.made || at.built.prior;
                } else {
                    at.built.prior = true;
                }
                at.built.made = false;
            }
            (at.table, at.described) = (handle, Described::Transient(layout));
        } else if at.table != handle || at.described == Described::None {
            mutated = true;
            if !at.dirty {
                at.dirty = true;
            }
            if at.cached_bytes != usize::MAX {
                at.cached_bytes = usize::MAX;
            }
            if s < 64 {
                *slot_dirty_lo |= 1u64 << s;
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
        let slot_gen = self.slot_table_gen;
        let mut slot_dirty_lo = 0u64;
        if self.apply_table_binding(c, compute, slot_gen, slot, handle, layout, &mut slot_dirty_lo) {
            if slot_dirty_lo != 0 {
                self.table_slots_dirty[c] |= slot_dirty_lo;
            }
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
        if entries.is_empty() {
            return;
        }
        let c = usize::from(compute);
        let slot_gen = self.slot_table_gen;
        let mut dirty_mask = 0u64;
        let mut slot_dirty_lo = 0u64;
        let mut filled = 0u64;
        for (idx, entry) in entries.iter().enumerate() {
            if let Some(next2) = entries.get(idx + 2)
                && let Some(ns2) = self.table_slots[c].get(next2.slot as usize)
            {
                prefetch_t0(ns2 as *const SlotTable);
            }
            if let Some(next) = entries.get(idx + 1)
                && let Some(ns) = self.table_slots[c].get(next.slot as usize)
            {
                if idx == 0 {
                    prefetch_t0(ns as *const SlotTable);
                }
                if next.layout != 0 {
                    let bp = (&*ns.built as *const Built).cast::<u8>();
                    prefetch_t0(bp);
                    // SAFETY: `Built` is >= 256 bytes (CL1 at +64, CL3 `layout` at +192); `prefetcht0` never faults.
                    unsafe {
                        prefetch_t0(bp.add(64));
                        prefetch_t0(bp.add(192));
                    }
                }
            }
            let layout = if entry.layout != 0 {
                filled += 1;
                Some(entry.layout)
            } else {
                None
            };
            if self.apply_table_binding(c, compute, slot_gen, entry.slot, entry.handle, layout, &mut slot_dirty_lo) {
                dirty_mask |= if entry.slot < 64 { 1u64 << entry.slot } else { u64::MAX };
            }
        }
        if slot_dirty_lo != 0 {
            self.table_slots_dirty[c] |= slot_dirty_lo;
        }
        if filled != 0 {
            tablefill_add(crate::tablefill::N::Fills, filled);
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
        self.discard_tainted_list = 0;
        self.discard_tainted_epoch = 0;
        if self.depth_view.is_some_and(|record| crate::resource::depth_and_unordered(record.resource)) {
            crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
        }
        if crate::host::host().is_some() {
            self.sync_targets_metadata();
        }
        self.ff_dirty |= FF_TARGETS;
        self.pass_has_drawn = false;
        self.pass_boundary_epoch = u64::MAX;
        if let Some(batch) = self.pass_gather_batch.as_deref_mut() {
            batch.clear();
        }
        if let Some(queue) = self.prepass_queue.as_deref_mut() {
            queue.clear();
        }
        self.mdei_run.prepass_pending = false;
        if let Some(batch) = self.expanded_batch.as_deref_mut() {
            batch.clear();
        }
        self.mdei_run.expanded_pending = false;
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
        let mut ui_half_rt_counts = [0usize; 2];
        let mut ui_half_depth = crate::ui_half::DepthAttachment::None;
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
            ui_half_rt_counts[usize::from(crate::ui_half::is_halved(texture))] += 1;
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
            let rtv_desc = record.desc();
            rtvs.push(host.rtv(rtvs.len() as u32, Some(texture), rtv_desc.as_ref()));
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        let mut gb_depth_fmt = 0u32;
        let dsv = self.depth_view.and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            ui_half_depth = if crate::ui_half::is_halved(texture) {
                crate::ui_half::DepthAttachment::Halved
            } else {
                crate::ui_half::DepthAttachment::Plain
            };
            self.depth = record.resource as usize;
            let dd = record.depth_desc();
            gb_depth_fmt = dd.as_ref().map_or(0, |d| d.Format.0 as u32);
            self.depth_state = depth_state(texture, dd.as_ref());
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            Some(host.dsv(texture, dd.as_ref()))
        });
        let next_ui_halved = crate::ui_half::rescales_with_depth(ui_half_rt_counts, ui_half_depth);
        if ui_half_rt_counts[1] + usize::from(ui_half_depth == crate::ui_half::DepthAttachment::Halved) > 0
            && ui_half_rt_counts[0] + usize::from(ui_half_depth == crate::ui_half::DepthAttachment::Plain) > 0
        {
            self.log_ui_half_mismatch_cold();
        }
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
        if v2_bind::enabled() {
            let mut rtv_keys = [v2_bind::OmViewKey::default(); v2_bind::MAX_RTVS];
            let mut cacheable = rtvs.len() <= v2_bind::MAX_RTVS;
            let mut key_len = 0usize;
            for record in &self.target_views {
                let texture = crate::resource::host_resource(record.resource);
                let desc = if texture.is_some() {
                    record.desc()
                } else {
                    let null = record.desc().filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                    if null.is_none() {
                        continue;
                    }
                    null
                };
                if key_len < v2_bind::MAX_RTVS {
                    rtv_keys[key_len] = om_rtv_key(
                        texture.map_or(0, |t| t.as_raw() as usize),
                        desc.as_ref(),
                    );
                } else {
                    cacheable = false;
                }
                key_len += 1;
            }
            let dsv_key = self.depth_view.and_then(|record| {
                let texture = crate::resource::host_resource(record.resource)?;
                Some(om_dsv_key(texture.as_raw() as usize, record.depth_desc().as_ref()))
            });
            let slice = &rtv_keys[..key_len.min(v2_bind::MAX_RTVS)];
            if !self.v2_bind.check_and_update_om(slice, dsv_key, cacheable && key_len == rtvs.len()) {
                self.scratch.rtvs = rtvs;
                return;
            }
        }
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

    #[inline]
    fn active_mdei_ff_reads(&mut self) -> PsoFfReads {
        if !self.mdei_run.active {
            return PsoFfReads::ALL;
        }
        if self.mdei_run.compute {
            return PsoFfReads::NONE;
        }
        let pso_raw = self.mdei_run.pso_raw;
        match self.resolve_pipeline() {
            Some(hp) if (hp.pso.as_raw() as usize) == pso_raw => pso_ff_reads(hp),
            _ => PsoFfReads::ALL,
        }
    }

    #[inline]
    fn record_deferrable_ff(&mut self, ff_bit: u16, active_reads: PsoFfReads) {
        self.ff_dirty |= ff_bit;
        if self.mdei_run.active && (active_reads.0 & ff_bit) == 0 {
            self.mdei_ff_deferred |= ff_bit;
        } else {
            self.mdei_ff_deferred &= !ff_bit;
            self.bump_draw_state();
        }
    }

    #[inline]
    fn clear_mdei_ff_deferred(&mut self) {
        if self.mdei_ff_deferred != 0 {
            self.mdei_ff_deferred = 0;
            self.bump_draw_state();
        }
    }

    #[inline]
    fn handle_same_deferrable_ff(&mut self, ff_bit: u16, active_reads: PsoFfReads) {
        if (self.mdei_ff_deferred & ff_bit) != 0
            && (!self.mdei_run.active || (active_reads.0 & ff_bit) != 0)
        {
            self.mdei_ff_deferred &= !ff_bit;
            self.bump_draw_state();
        }
    }

    pub(crate) fn set_blend_factor(&mut self, factor: Option<&[f32; 4]>) {
        let reads = if self.mdei_run.active {
            self.active_mdei_ff_reads()
        } else {
            PsoFfReads::ALL
        };
        self.set_blend_factor_with_reads(factor, reads);
    }

    #[inline]
    fn set_blend_factor_with_reads(&mut self, factor: Option<&[f32; 4]>, active_reads: PsoFfReads) {
        let next = factor.copied();
        let same = match (self.blend, next) {
            (Some(a), Some(b)) => f32_array_eq(&a, &b),
            (None, None) => true,
            _ => false,
        };
        if same && ((self.ff_host_set & FF_BLEND) != 0 || (self.ff_dirty & FF_BLEND) != 0) {
            self.handle_same_deferrable_ff(FF_BLEND, active_reads);
            return;
        }
        self.blend = next;
        self.record_deferrable_ff(FF_BLEND, active_reads);
    }

    pub(crate) fn set_stencil_ref(&mut self, reference: u32) {
        let reads = if self.mdei_run.active {
            self.active_mdei_ff_reads()
        } else {
            PsoFfReads::ALL
        };
        self.set_stencil_ref_with_reads(reference, reads);
    }

    #[inline]
    fn set_stencil_ref_with_reads(&mut self, reference: u32, active_reads: PsoFfReads) {
        if self.stencil == Some(reference)
            && ((self.ff_host_set & FF_STENCIL) != 0 || (self.ff_dirty & FF_STENCIL) != 0)
        {
            self.handle_same_deferrable_ff(FF_STENCIL, active_reads);
            return;
        }
        self.stencil = Some(reference);
        self.record_deferrable_ff(FF_STENCIL, active_reads);
    }

    pub(crate) fn set_depth_bounds(&mut self, min: f32, max: f32) {
        let reads = if self.mdei_run.active {
            self.active_mdei_ff_reads()
        } else {
            PsoFfReads::ALL
        };
        self.set_depth_bounds_with_reads(min, max, reads);
    }

    #[inline]
    fn set_depth_bounds_with_reads(&mut self, min: f32, max: f32, active_reads: PsoFfReads) {
        let next = [min, max];
        if self.depth_bounds.is_some_and(|prev| f32_array_eq(&prev, &next))
            && ((self.ff_host_set & FF_DEPTH_BOUNDS) != 0 || (self.ff_dirty & FF_DEPTH_BOUNDS) != 0)
        {
            self.handle_same_deferrable_ff(FF_DEPTH_BOUNDS, active_reads);
            return;
        }
        self.depth_bounds = Some(next);
        self.record_deferrable_ff(FF_DEPTH_BOUNDS, active_reads);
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

    /// Marks `RSSetShadingRate` as already emitted directly onto the open host
    /// list (clean-room `WL-A15` `grc_flush` forwarding) so `State::bind` skips
    /// a duplicate call while keeping logical state in sync.
    pub(crate) fn record_shading_rate_emitted(&mut self, base: u32, combiners: Option<[u32; 2]>) {
        self.shading_rate = Some((base, combiners));
        self.ff_host_set |= FF_SHADING_RATE;
        self.ff_dirty &= !FF_SHADING_RATE;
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
                self.host_heaps = HeapPair([0; 2]);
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
        self.mdei_ff_deferred &= !dirty;
        if (dirty & FF_TOPOLOGY) != 0 {
            let host = match self.topology {
                RECTANGLES | TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => 4,
                t => t,
            };
            if self.v2_bind.check_and_update_topology(host as i32) {
                // SAFETY: an open list.
                unsafe {
                    list.list
                        .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
                };
            }
            self.host_topology = host;
            self.ff_host_set |= FF_TOPOLOGY;
        }
        if (dirty & FF_TARGETS) != 0 {
            if self.targets_set {
                self.targets_viewed(list);
            } else if self.v2_bind.check_and_update_om_empty() {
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

    /// Flushes any `FF_BLEND | FF_STENCIL | FF_DEPTH_BOUNDS` updates that were
    /// deferred during an active `MdeiRun` onto `list` immediately after the run ends.
    #[inline]
    fn flush_deferred_ff(&mut self, list: &HostList) {
        let mask = self.mdei_ff_deferred;
        if mask == 0 {
            return;
        }
        self.mdei_ff_deferred = 0;
        let dirty = self.ff_dirty & mask;
        if dirty == 0 {
            return;
        }
        self.ff_dirty &= !dirty;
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
        self.bump_draw_state();
    }

    /// Work of the layer's recorded on the host list set its own compute root signature and
    /// pipeline (`crate::rt`): the next dispatch sets the title's again.
    pub(crate) fn host_compute_lost(&mut self) {
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
        self.bump_draw_state();
    }

    /// Rebinds any active `DATA_STATIC_WHILE_SET_AT_EXECUTE` root CBVs/SRVs/tables
    /// after a writable barrier occurred on this thread (`id=1003` safety).
    #[inline(always)]
    pub(crate) fn sync_cbvs(&mut self, list: &HostList, compute: bool) {
        self.sent.sync_cbvs(list, compute);
    }

    /// Work of the layer's recorded on the host list bound its own descriptor
    /// heaps and compute pipeline (`crate::rt::omm::record_prepared_on_host`).
    #[allow(dead_code)]
    pub(crate) fn host_heaps_and_compute_lost(&mut self) {
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
        self.host_heaps = HeapPair([0; 2]);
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
        self.pass_has_drawn = false;
        self.pass_boundary_epoch = list.indirect_epoch();
        if let Some(batch) = self.pass_gather_batch.as_deref_mut() {
            batch.clear();
        }
        if let Some(queue) = self.prepass_queue.as_deref_mut() {
            queue.clear();
        }
        self.mdei_run.prepass_pending = false;
        if let Some(batch) = self.expanded_batch.as_deref_mut() {
            batch.clear();
        }
        self.mdei_run.expanded_pending = false;
        self.mdei_ff_deferred = 0;
        self.mdei_run.window_vis_latch.clear();
        self.table_slab.clear();
        // `W23A-14` (`11-larp-rtx aaf66d5b`): clear buffer-view lookup on list cut
        // so the new host list re-runs `readable` without discarding allocated slots.
        self.byte_views.clear();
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
        self.clear_all_indirect_caches();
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
    #[cold]
    #[inline(never)]
    fn set_again_after_plane_pass(&mut self) {
        self.clear_all_indirect_caches();
        self.v2_bind.invalidate_om_and_topology();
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
    #[cold]
    #[inline(never)]
    fn set_again(&mut self, _list: &HostList) {
        self.clear_all_indirect_caches();
        self.v2_bind.invalidate_om_and_topology();
        self.host_pipeline = 0;
        self.host_depth_bias = None;
        self.host_roots = [0; 2];
        self.host_heaps = HeapPair([0; 2]);
        self.host_heaps_staged = false;
        self.input_vertex = None;
        self.input_index = None;
        if let Some(m) = self.ia_mirror.as_deref_mut() {
            m.forget();
        }
        self.ff_host_set = 0;
        self.mdei_ff_deferred = 0;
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
        // Safe default (1 title group per host group) for indirect dispatches
        // and between direct dispatches (`WL3-D1.1` / `NS3-7.3`).
        if kind == crate::pipeline::host::USER_PACKED_GROUPS_ROOT {
            return crate::pipeline::host::PACKED_ONE;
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
    #[inline(never)]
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
                        crate::tablefill::extend_u32_fast(&mut constants, values.as_slice());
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
            note_silent_drop(SilentDropReason::KindMismatch);
            note_dropped();
            return Prepare::Dropped;
        }
        let mut need_ib = indexed;
        if indexed && !mesh && self.topology == RECTANGLES {
            match p.rects {
                crate::pipeline::host::RectMode::None => {
                    once!("rectangles: indexed ones not drawn");
                    note_silent_drop(SilentDropReason::RectIndexed);
                    note_dropped();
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
            note_dropped();
            Prepare::Dropped
        }
    }

    /// Runs graphics draw preparation using an already-validated `&HostPipeline`,
    /// avoiding duplicate `is_skipped`/`host_pipeline` lookups in `execute_indirect`.
    fn prepare_with_pipeline(&mut self, list: &HostList, p: &HostPipeline, indexed: bool) -> bool {
        self.prepare_with_pipeline_inner(list, p, indexed, true)
    }

    /// Variant of [`Self::prepare_with_pipeline`] that skips re-calling
    /// [`Self::quad_pipeline`] when `execute_indirect` already resolved the
    /// exact quad-masked `&HostPipeline` and `self.quad_bits` (avoids a race
    /// if the background compiler finishes the quad variant mid-draw, and avoids
    /// double-counting diagnostics).
    fn prepare_with_pipeline_inner(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        indexed: bool,
        resolve_quad: bool,
    ) -> bool {
        if p.rects != crate::pipeline::host::RectMode::None && self.topology != RECTANGLES {
            // Its geometry stage or zero-GS expansion assumes rectangle lists.
            once!("rectangle pipeline: drawn with another topology");
        }
        let p = if resolve_quad && self.quad_mask.is_some() {
            match self.quad_pipeline(p) {
                Some(v) => v,
                None => {
                    note_silent_drop(SilentDropReason::QuadPipeline);
                    return false;
                }
            }
        } else {
            p
        };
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
        let at = (list.refresh_key(), crate::descriptor::stage::buffer_seq(), crate::frame::current());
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
                    if self
                        .ia_mirror
                        .get_or_insert_with(HostIaMirror::new_boxed)
                        .need_vb(list.id(), slice)
                    {
                        l.IASetVertexBuffers(0, Some(slice));
                    }
                    let track = count.min(MDEI_VBV_SLOTS_TRACKED);
                    copy_vbvs_inline(&mut self.mdei_run.last_bound_vbvs, slice, track);
                    if track < MDEI_VBV_SLOTS_TRACKED {
                        self.mdei_run.last_bound_vbvs[track..]
                            .fill(D3D12_VERTEX_BUFFER_VIEW::default());
                    }
                }
            } else {
                self.mdei_run
                    .last_bound_vbvs
                    .fill(D3D12_VERTEX_BUFFER_VIEW::default());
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
                note_silent_drop(SilentDropReason::IbMissing);
                once!("index buffer view: dropped the draw, no host copy found");
                return false;
            };
            let Some(size) = index_view_size(v.size, shadow.left(v.address)) else {
                note_silent_drop(SilentDropReason::IbEmpty);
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
            if self
                .ia_mirror
                .get_or_insert_with(HostIaMirror::new_boxed)
                .need_ib(list.id(), &view)
            {
                unsafe { l.IASetIndexBuffer(Some(&view)) };
            }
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
    #[inline(always)]
    fn direct_constants(
        &mut self,
        list: &HostList,
        compute: bool,
        d: larp_shader::emit::DirectConstant,
        cbv: bool,
    ) -> Option<u64> {
        let mut heap_bounds = None;
        self.direct_constants_cached(list, compute, d, cbv, &mut heap_bounds)
    }

    #[inline(always)]
    fn direct_slot_va(
        &self,
        compute: bool,
        d: larp_shader::emit::DirectConstant,
        heap_bounds: &mut Option<DirectHeapBounds>,
    ) -> Option<(usize, u64)> {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(d.table_param))
        else {
            return None;
        };
        let heap_key = self.heaps[0];
        if heap_key == 0 {
            return None;
        }
        let (heap_start, heap_span) = match *heap_bounds {
            Some(b) if b.key == heap_key => (b.start, b.span),
            _ => {
                let heap = crate::descriptor::heap(heap_key as This);
                let (hs, _heap_shift, hspan) = heap.bounds()?;
                *heap_bounds = Some(DirectHeapBounds {
                    key: heap_key,
                    start: hs,
                    span: hspan,
                    host: std::ptr::null(),
                });
                (hs, hspan)
            }
        };
        let at = table.wrapping_sub(heap_start);
        if at >= heap_span || u64::from(d.entry) * 32 >= heap_span - at {
            return None;
        }
        Some((heap_key, table + u64::from(d.entry) * 32))
    }

    #[inline(always)]
    fn resolve_non_constant_direct(
        end: u32,
        host_enabled: bool,
        buffer_range_fn: impl FnOnce() -> Option<(u64, u64)>,
        try_host_fn: impl FnOnce(u64, u64, u32) -> Option<(Option<u64>, bool)>,
    ) -> Option<Result<(u64, u32), (Option<u64>, bool)>> {
        let (address, len) = buffer_range_fn()?;
        let size = len.min(u64::from(end)) as u32;
        if host_enabled
            && let Some(hit) = try_host_fn(address, len, size)
        {
            return Some(Err(hit));
        }
        Some(Ok((address, size)))
    }

    #[inline(always)]
    fn direct_constants_cached(
        &mut self,
        list: &HostList,
        compute: bool,
        d: larp_shader::emit::DirectConstant,
        cbv: bool,
        heap_bounds: &mut Option<DirectHeapBounds>,
    ) -> Option<u64> {
        let mut refresh_key = list.refresh_key();
        self.direct_constants_cached_va(list, compute, d, cbv, heap_bounds, None, &mut refresh_key)
    }

    #[allow(clippy::too_many_arguments)]
    fn direct_constants_cached_va(
        &mut self,
        list: &HostList,
        compute: bool,
        d: larp_shader::emit::DirectConstant,
        cbv: bool,
        heap_bounds: &mut Option<DirectHeapBounds>,
        prefetched_va: Option<(usize, u64)>,
        cached_refresh_key: &mut (u64, u64),
    ) -> Option<u64> {
        let (heap_key, slot_va) = match prefetched_va {
            Some(pair) => pair,
            None => {
                let (heap_key, slot_va) = self.direct_slot_va(compute, d, heap_bounds)?;
                if slot_va != 0 && slot_va != u64::MAX {
                    prefetch_t0(slot_va as *const u8);
                    crate::descriptor::prefetch_stripe(slot_va);
                }
                (heap_key, slot_va)
            }
        };
        let end_flags = d.end | if cbv { DIRECT_CBV_KEY } else { 0 };
        let probe = self.direct.prefetch_handle_miss_probe(slot_va, end_flags);
        let refresh_key = *cached_refresh_key;
        let (rec_i, rec_gen) = crate::descriptor::view_head(slot_va)?;
        let set = match self.direct.get_handle_with_probe(
            refresh_key,
            heap_key as u64,
            slot_va,
            end_flags,
            rec_i,
            rec_gen,
            probe,
        ) {
            Ok(gpu) => return gpu,
            Err(set) => set,
        };
        let mut perm_none = false;
        let (is_constant, (address, size)) =
            if let Some(range) = crate::descriptor::constant_range_opt(rec_i, rec_gen) {
                if range.0 == 0 || range.1 == 0 {
                    // Inline `CONSTANT` record header is immutable forever; never depends on
                    // `list.id()`, `refresh_epoch`, or `heap_key`.
                    self.direct
                        .put_handle_perm_none_in_set(slot_va, end_flags, set, rec_i, rec_gen);
                    return None;
                }
                (true, range)
            } else {
                let view = crate::descriptor::view_from_head(rec_i, rec_gen)?;
                match &view {
                    &View::Constant(address, size) => (true, (address, size)),
                    view => {
                        let permanent = crate::descriptor::key_never_expires(rec_i, rec_gen);
                        let mut maybe_refreshed = false;
                        let non_const_res = Self::resolve_non_constant_direct(
                            d.end,
                            direct_buffers_host(),
                            || {
                                let range = crate::descriptor::host::buffer_range(view);
                                match range {
                                    None if permanent => perm_none = true,
                                    Some((addr, len)) if permanent && (addr == 0 || len == 0) => {
                                        perm_none = true;
                                    }
                                    _ => {}
                                }
                                range
                            },
                            |address, len, size| {
                                maybe_refreshed = true;
                                self.direct_buffer_view_range(
                                    list,
                                    refresh_key,
                                    d.end,
                                    view,
                                    address,
                                    len,
                                    size,
                                    cbv,
                                )
                            },
                        );
                        if maybe_refreshed {
                            *cached_refresh_key = list.refresh_key();
                        }
                        match non_const_res {
                            Some(Ok(range)) => (false, range),
                            Some(Err((gpu, keep))) => {
                                if keep {
                                    if gpu.is_none() && perm_none {
                                        self.direct.put_handle_perm_none_in_set(
                                            slot_va, end_flags, set, rec_i, rec_gen,
                                        );
                                    } else {
                                        self.direct.put_handle_in_set(
                                            slot_va, end_flags, set, rec_i, rec_gen, gpu,
                                        );
                                    }
                                }
                                return gpu;
                            }
                            None => {
                                if perm_none {
                                    self.direct.put_handle_perm_none_in_set(
                                        slot_va, end_flags, set, rec_i, rec_gen,
                                    );
                                }
                                return None;
                            }
                        }
                    }
                }
            };
        if address == 0 || size == 0 {
            if is_constant {
                self.direct
                    .put_handle_in_set(slot_va, end_flags, set, rec_i, rec_gen, None);
            } else if perm_none {
                self.direct
                    .put_handle_perm_none_in_set(slot_va, end_flags, set, rec_i, rec_gen);
            }
            return None;
        }
        let end_key = direct_memo_end_key(is_constant, cbv, size, d.end);
        let key = (address, size, end_key);
        if let Some(gpu) = self.direct.get(refresh_key, key) {
            self.direct
                .put_handle_in_set(slot_va, end_flags, set, rec_i, rec_gen, gpu);
            return gpu;
        }
        let host = match heap_bounds.as_mut() {
            Some(b) if b.key == heap_key && !b.host.is_null() => {
                // SAFETY: `b.host` came from `descriptor::heap(heap_key).host()` inside this
                // root-bind loop where `heap_key` remains bound and `Heap::host` (`OnceLock`)
                // never moves once initialized.
                unsafe { &*b.host }
            }
            slot => {
                let h = crate::descriptor::heap(heap_key as This).host()?;
                if let Some(b) = slot
                    && b.key == heap_key
                {
                    b.host = h;
                }
                h
            }
        };
        let Some(at) =
            table_constants(list, host, &mut self.memo, &mut self.fed_held_list, address, size)
        else {
            *cached_refresh_key = list.refresh_key();
            return None;
        };
        let mut keep = !matches!(at, Constants::Owned(..));
        let gpu = match self.direct_place(list, d, at, address, size, cbv) {
            Some((gpu, snapshot)) => {
                keep &= !snapshot;
                Some(gpu)
            }
            None => None,
        };
        *cached_refresh_key = list.refresh_key();
        if keep {
            let store_key = if gpu.is_some() { key } else { (address, size, end_flags) };
            self.direct.put(store_key, gpu);
            self.direct
                .put_handle_in_set(slot_va, end_flags, set, rec_i, rec_gen, gpu);
        }
        gpu
    }

    #[allow(clippy::too_many_arguments)]
    fn direct_buffer_view_range(
        &mut self,
        list: &HostList,
        refresh_key: (u64, u64),
        end: u32,
        view: &View,
        address: u64,
        len: u64,
        size: u32,
        cbv: bool,
    ) -> Option<(Option<u64>, bool)> {
        if address == 0 || len == 0 {
            return Some((None, true));
        }
        let key = (address, size, end | DIRECT_BUFFER_KEY | if cbv { DIRECT_CBV_KEY } else { 0 });
        if let Some(gpu) = self.direct.get(refresh_key, key) {
            return Some((gpu, true));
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
        Some((gpu, keep))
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
                    unsafe { zero_bytes_inline(to.add(copy as usize), (alloc - copy) as usize) };
                }
                list.defer_heap_fill(to, address as *const u8, copy as usize);
                Some((gpu, false))
            }
            DirectPlan::Padded { copy, on_card: false } => {
                let (gpu, to) = list.scratch(alloc)?;
                // SAFETY: `alloc` bytes of list scratch memory held until list reset.
                unsafe { zero_bytes_inline(to, alloc as usize) };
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

    /// Whether a compute dispatch of `p` traces a title TLAS that has not been
    /// built yet and must be dropped on AMD Windows (`W23A-3(a)`, `02-larpcity #1450`).
    #[cold]
    #[inline(never)]
    fn traces_unbuilt(&self, p: &HostPipeline) -> bool {
        p.stages.iter().any(|s| {
            s.plan.structures
                && crate::rt::leaves_unbuilt_out(&s.shader.hash)
                && s.plan.structure_user.iter().flatten().any(|&(slot, dword)| {
                    self.structure_view_address(true, slot, dword)
                        .is_some_and(|title| crate::rt::unbuilt(title, &s.shader.hash))
                })
        })
    }

    fn bind_inner(&mut self, list: &HostList, p: &HostPipeline, compute: bool, check_pass_state: bool) -> bool {
        let _zone = larp_tracy::zone_fine!("draw: bind (pipeline, roots, tables)");
        if compute && p.traces_structures && self.traces_unbuilt(p) {
            return false;
        }
        if !p.stages.is_empty() {
            prefetch_t0(p.stages.as_ptr());
        }
        if self.heaps[0] != 0 {
            let hp = self.heaps[0] as *const u8;
            prefetch_t0(hp);
            // SAFETY: `Heap::host` `OnceLock` sits on the second cache line; `prefetcht0` never faults.
            unsafe { prefetch_t0(hp.add(64)) };
        }
        let bind_idx = usize::from(compute);
        if let Some(s0) = self.table_slots[bind_idx].first() {
            prefetch_t0(s0 as *const SlotTable);
        }
        // `V3-4.5`: Batch all nested `ShadowDir` EBR pins inside `bind_inner` into ONE `XCHG`,
        // acquired lazily only when a stage enters a path that can query `ShadowDir`.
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
        let raw_token = if compute && crate::rrraw::armed() {
            self.raw_bind_token(p)
        } else {
            crate::rrraw::state::Token::STOCK
        };
        let (active_pso, active_first_bind) = p.bound_pso_and_guard(raw_token);
        if let Some(s0) = p.stages.first() {
            prefetch_t0(s0.translated());
            prefetch_t0(&*s0.plan);
        }
        let pso_raw = active_pso.as_raw() as usize;
        let root = p.root.as_raw() as usize;
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them. Fast-exit when heaps, root signature, and PSO all match.
        {
            let _zp = larp_tracy::zone_fine!("bind: heaps_root_pso");
            if self.host_heaps != self.heaps
                || self.host_roots[bind_idx] != root
                || self.host_pipeline != pso_raw
                || (p.depth_bias.is_some() && self.host_depth_bias != p.depth_bias)
            {
                if !self.bind_heaps_root_pso_cold(
                    list,
                    p,
                    active_pso,
                    active_first_bind,
                    pso_raw,
                    root,
                    compute,
                    bind_idx,
                ) {
                    if !compute {
                        note_silent_drop(SilentDropReason::BindHeaps);
                    }
                    return false;
                }
            }
        }
        let mut bound_lists: Option<Option<BoundLists<'_>>> = None;
        let bflags = bind_flags();
        let mut bctx = BindCtx::new((bflags & BIND_FLAG_PACKED_T252) != 0);
        let w4_stats = (bflags & BIND_FLAG_W4_STATS) != 0;
        let fast_heap_tables = Self::fast_heap_tables();
        let direct_sm66_on = direct_sm66_active();
        let mut sm66_saw_direct = false;
        let mut sm66_saw_fallback = false;
        #[cfg(not(feature = "diagnostics"))]
        let shared_reads_on = (bflags & BIND_FLAG_SHARED_READS) != 0;
        let list_id = list.id();
        // Lazily probe `self.heap_tables[0..2]` inside `stage.strides_param` /
        // `stage.shifts_param` so draws without either system SRV skip both
        // cache-line loads and 16B `HeapPair` compares.
        let mut heap_tbl0 = 0u64;
        let mut heap_tbl1 = 0u64;
        for (_stage_idx, stage) in p.stages.iter().enumerate() {
            // Tier-B `ExpandedCs` stage 0 belongs to `pipe.cs_root`, bound inside
            // `dispatch_expanded_mesh_cold` right before `Dispatch` + pull-VS draw.
            if !compute
                && _stage_idx == 0
                && matches!(p.mesh_exec, crate::legacy::MeshExec::ExpandedCs(_))
            {
                continue;
            }
            if let Some(next) = p.stages.get(_stage_idx + 1) {
                prefetch_t0(next as *const crate::pipeline::host::Stage);
                prefetch_t0(next.translated());
                prefetch_t0(&*next.plan);
            }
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
            if stage.walks_listed || stage.heap_structures || (plan.memory && !plan.structures) {
                match check_stage_rt_guards_cold(list, stage, plan) {
                    RtGuardOutcome::Pass => {}
                    RtGuardOutcome::Drop => {
                        if !compute {
                            note_silent_drop(SilentDropReason::BindRtGuard);
                        }
                        return false;
                    }
                    RtGuardOutcome::DropAndClear => {
                        if compute && check_pass_state {
                            self.rt_drop_clear_cold(list, stage);
                        }
                        if !compute {
                            note_silent_drop(SilentDropReason::BindRtGuard);
                        }
                        return false;
                    }
                }
            }
            // W4 (`crate::w4::stand_idle_elide`): skip all per-stage binding work when the
            // stage has no user data, root views, or descriptor tables.
            if ((!plan.lists && stage.user_data.is_none_or(|(_, d)| d == 0)) || w4_stats)
                && stage_is_idle_elided_cold(stage, plan)
            {
                continue;
            }
            let stage_stores = t.stores;
            #[cfg(feature = "diagnostics")]
            crate::nullviews::begin();
            bctx.made_mask = 0;
            let mut lists_failed = false;
            let check_sm66_plan = direct_sm66_on && plan.lists && stage.tables_param.is_none();
            let has_half_dwords =
                check_sm66_plan && plan.tables.iter().any(|tp| !tp.half_dwords.is_empty());
            let is_frameword_target = check_sm66_plan
                && compute
                && crate::frameword::on()
                && self.stage_lists_probe_cold(t).is_some();
            let sm66_action = classify_sm66_table_bind(
                direct_sm66_on,
                plan.lists,
                stage.tables_param.is_some(),
                !plan.table_used.is_empty(),
                has_half_dwords,
                stage.old_shadows,
                is_frameword_target,
            );
            let list_view = if matches!(sm66_action, Sm66TableBindAction::SkipDirect) {
                SM66_DIRECT_TABLE_SKIPS.fetch_add(1, Ordering::Relaxed);
                sm66_saw_direct = true;
                if !plan.table_used.is_empty() || plan.tables.iter().any(|tp| !tp.indexed.is_empty()) {
                    ensure_dir_pin(&mut bctx.dir_pin);
                    self.direct_tables(list, plan, compute, stage_stores);
                }
                None
            } else if plan.lists {
                if matches!(sm66_action, Sm66TableBindAction::FallbackLegacy) {
                    sm66_saw_fallback = true;
                }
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
                        // NS3-1.3 / NS3-3.2: evaluate `oldshadows::passed_over()` so tracer
                        // `Seen::last` stays current across frames (no false `Why::Gap`) and
                        // camera cuts / post-load gaps substitute null history SRVs.
                        let pass_over_old_shadows =
                            stage.old_shadows && crate::oldshadows::passed_over();
                        if !self.scratch.made.is_empty() {
                            self.scratch.made.clear();
                        }
                        #[cfg(not(feature = "diagnostics"))]
                        let shared_reads: &[crate::pipeline::host::SharedTableRead] =
                            if !compute && _stage_idx == 0 && shared_reads_on {
                                &p.shared_table_reads
                            } else {
                                &[]
                            };
                        #[cfg(feature = "diagnostics")]
                        let shared_reads: &[crate::pipeline::host::SharedTableRead] = &[];
                        let exposure_measure = compute
                            && is_exposure_measure_stage(compute, &stage.shader.hash)
                            && crate::host::presentq::tail_overlap().is_eligible();
                        if exposure_measure {
                            let to = crate::host::presentq::tail_overlap();
                            if to.has_pending_exposure_copy() {
                                let _ = to.flush_pending_exposure_copy(list);
                            }
                        }
                        let call = StageListsCall {
                            list,
                            bl,
                            t,
                            plan,
                            fixed_list: stage.fixed_list,
                            shared_reads,
                            compute,
                            stores: stage_stores,
                            exposure_measure,
                        };
                        if pass_over_old_shadows {
                            self.no_old_shadows = true;
                        }
                        let view = self.table_lists(&call, &mut bctx);
                        if pass_over_old_shadows {
                            self.no_old_shadows = false;
                        }
                        if view.is_none() {
                            lists_failed = true;
                        }
                        view
                    }
                }
            } else {
                #[cfg(feature = "diagnostics")]
                if !plan.table_used.is_empty() {
                    crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::LIST_NONE, 1);
                }
                if !plan.table_used.is_empty() {
                    ensure_dir_pin(&mut bctx.dir_pin);
                    self.sampler_tables(list, &plan.table_used, compute, stage_stores);
                }
                None
            };
            #[cfg(feature = "diagnostics")]
            crate::nullviews::end(stage.shader.stage, &stage.shader.hash);
            if lists_failed {
                warn_bind_lists_failed_cold();
                if !compute {
                    note_silent_drop(SilentDropReason::BindLists);
                }
                return false;
            }
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let writes = t.stores;
            // Title memory by address: what the shader finds it by.
            let memory = if plan.memory {
                let _zmem = larp_tracy::zone_fine!("bind: memory_ready");
                ensure_dir_pin(&mut bctx.dir_pin);
                // A shader that stores only through its views declares no copy of title memory
                // by address written (every one was, each list: GBs a frame compared on the
                // CPU).
                let writes = writes && t.stores_by_address;
                let ready = self.memory_ready(list, compute, writes);
                if ready.is_none() {
                    warn_bind_memory_failed_cold();
                    if !compute {
                        note_silent_drop(SilentDropReason::BindMemory);
                    }
                    return false;
                }
                ready
            } else {
                None
            };
            if let Some((param, dwords)) = stage.user_data {
                let stage_made_mask =
                    made_mask_for_stage(direct_sm66_on, stage.tables_param.is_some(), bctx.made_mask);
                self.bind_stage_user_data(
                    list,
                    compute,
                    bind_idx,
                    param,
                    dwords as usize,
                    &t.host.user_data,
                    stage_made_mask,
                    &bctx.made_offsets,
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
                if !compute {
                    note_silent_drop(SilentDropReason::BindRootCbv);
                }
                return false;
            }
            if !stage.root_cbvs.is_empty() {
                ensure_dir_pin(&mut bctx.dir_pin);
                if !self.bind_stage_root_cbvs(list, plan, compute, &stage.root_cbvs) {
                    if !compute {
                        note_silent_drop(SilentDropReason::BindRootCbv);
                    }
                    return false;
                }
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
            if let Some(param) = stage.heap_views_param {
                match self.view_heap_start() {
                    // SAFETY: an open list; the table starts at slot 0 of the bound view heap.
                    Some(start) => unsafe { self.sent.set_table(list, compute, param, start) },
                    None => {
                        once!("view heap: a shader reads raw buffer views through one that is not set");
                        if !compute {
                            note_silent_drop(SilentDropReason::BindHeapTable);
                        }
                        return false;
                    }
                }
            }
            if let Some(param) = stage.strides_param {
                let gpu = if heap_tbl0 != 0 {
                    Some(heap_tbl0)
                } else if fast_heap_tables
                    && self.heap_tables[0].0 == list_id
                    && self.heap_tables[0].1 == self.heaps
                    && self.heap_tables[0].2 != 0
                {
                    let g = self.heap_tables[0].2;
                    heap_tbl0 = g;
                    Some(g)
                } else {
                    let g = self.heap_buffers(list);
                    if fast_heap_tables {
                        heap_tbl0 = g.unwrap_or(0);
                    }
                    g
                };
                match gpu {
                    // SAFETY: an open list; the table lives as long as the heap the list holds.
                    Some(gpu) => unsafe { self.sent.set_srv(list, compute, param, gpu) },
                    None => {
                        if !self.bind_heap_table_missing_cold(list, param, compute, false) {
                            if !compute {
                                note_silent_drop(SilentDropReason::BindHeapTable);
                            }
                            return false;
                        }
                    }
                }
            }
            if let Some(param) = stage.shifts_param {
                let gpu = if heap_tbl1 != 0 {
                    Some(heap_tbl1)
                } else if fast_heap_tables
                    && self.heap_tables[1].0 == list_id
                    && self.heap_tables[1].1 == self.heaps
                    && self.heap_tables[1].2 != 0
                {
                    let g = self.heap_tables[1].2;
                    heap_tbl1 = g;
                    Some(g)
                } else {
                    let g = self.view_shifts(list);
                    if fast_heap_tables {
                        heap_tbl1 = g.unwrap_or(0);
                    }
                    g
                };
                match gpu {
                    // SAFETY: an open list; the list holds the table.
                    Some(gpu) => unsafe { self.sent.set_srv(list, compute, param, gpu) },
                    None => {
                        if !self.bind_heap_table_missing_cold(list, param, compute, true) {
                            if !compute {
                                note_silent_drop(SilentDropReason::BindHeapTable);
                            }
                            return false;
                        }
                    }
                }
            }
            if let Some(param) = stage.sampler_data_srv
                && !self.bind_sampler_data_srv_cold(list, &p.name, param, compute)
            {
                if !compute {
                    note_silent_drop(SilentDropReason::BindOther);
                }
                return false;
            }
            if let Some(param) = stage.nvapi_extn_param {
                let title_this = self.heaps[0];
                if title_this == 0 {
                    if !compute {
                        note_silent_drop(SilentDropReason::BindOther);
                    }
                    return false;
                }
                let title_heap = crate::descriptor::heap(title_this as This);
                let Some(host_heap) = title_heap.host() else {
                    if !compute {
                        note_silent_drop(SilentDropReason::BindOther);
                    }
                    return false;
                };
                // Store monotonic `Heap::key()` (not raw `This`), matching `descriptor::release_dynamic`.
                let heap_key = title_heap.key();
                let heap_raw = host_heap.heap.as_raw() as usize;
                let Some(index) = self.nvapi_extn_slot((heap_key, heap_raw), |state| {
                    let index = state.single(heap_key, host_heap)?;
                    crate::nvapi::null_extn_view(host_heap, index);
                    Some(index)
                }) else {
                    if !compute {
                        note_silent_drop(SilentDropReason::BindOther);
                    }
                    return false;
                };
                // SAFETY: slot is allocated in `self.dynamic` on the bound view heap for this list.
                unsafe { self.sent.set_table(list, compute, param, host_heap.gpu_handle(index).ptr) };
            }
            if !stage.root_srvs.is_empty() || !stage.root_uavs.is_empty() {
                // The instance arrays of the top levels bound to the structure views (`crate::rt`).
                let mut arrays = [None; larp_shader::emit::sites::RTAS_VIEWS as usize];
                if !stage.root_srvs.is_empty()
                    && !self.bind_stage_root_srvs(
                        list,
                        list_id,
                        bind_idx,
                        stage,
                        plan,
                        compute,
                        check_pass_state,
                        memory.as_ref(),
                        &mut arrays,
                    )
                {
                    if !compute {
                        note_silent_drop(SilentDropReason::BindRootSrv);
                    }
                    return false;
                }
                if !stage.root_uavs.is_empty() {
                    ensure_dir_pin(&mut bctx.dir_pin);
                    if !self.bind_stage_root_uavs(
                        list,
                        stage,
                        compute,
                        writes,
                        memory.as_ref(),
                        &arrays,
                    ) {
                        if !compute {
                            note_silent_drop(SilentDropReason::BindRootUav);
                        }
                        return false;
                    }
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        if self.cast_use_dirty && self.cast_use.both {
            crate::formatviews::both_ways(&p.name);
        }
        // `W12A-18a`: record that an RT dispatch of `p` ran this frame so any later
        // dropped dispatch of the same program in the same frame preserves its writes.
        // Zero-cost on NVIDIA/Intel normal gameplay: single predicted-not-taken atomic load.
        if compute && check_pass_state && rt_drop_clear_track_ran_active() {
            rt_drop_clear_note_ran_cold(p);
        }
        if direct_sm66_on {
            if sm66_saw_direct {
                note_sm66_draw_cold(true);
            } else if sm66_saw_fallback {
                note_sm66_draw_cold(false);
            }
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

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn bind_heaps_root_pso_cold(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        active_pso: &ID3D12PipelineState,
        active_first_bind: &crate::pipeline::host::FirstBind,
        pso_raw: usize,
        root: usize,
        compute: bool,
        bind_idx: usize,
    ) -> bool {
        if self.host_heaps != self.heaps && !self.bind_descriptor_heaps(list) {
            return false;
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
            if !compute
                && let Some(factor) = self.corona.factor(p.corona, self.blend)
            {
                blend_factor(list, Some(&factor));
            }
            // SAFETY: an open list and a live pipeline (`W16A-10 #1` serializes first bind per PSO;
            // `W23A-14` escalates to sorted 256-stripe shared-shader locking on NVIDIA).
            active_first_bind.run_for_stages(pso_raw, &p.stages, || unsafe { l.SetPipelineState(active_pso) });
            if !std::ptr::eq(active_pso, &p.pso) {
                list.keep(active_pso);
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
        true
    }

    #[inline(always)]
    fn view_heap_start(&self) -> Option<u64> {
        let h = self.heaps[0];
        if h == 0 {
            return None;
        }
        crate::descriptor::heap(h as This)
            .host()
            .map(|host| host.gpu_handle(0).ptr)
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
                    list.set_stage_serial(live);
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
    fn bind_sampler_data_srv_cold(&mut self, list: &HostList, name: &str, param: u32, compute: bool) -> bool {
        // `W15D-4`: fail-closed zero-buffer binding for companion `t0, space4`
        // raw SRV if any shader emits numeric reads of a sampler descriptor.
        once!(pipeline = %name, "w15d4: binding fail-closed zero buffer to t0,space4 sampler_data_srv");
        self.bind_heap_table_zeros(list, param, compute)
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

    #[inline]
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
        made_offsets: &[std::mem::MaybeUninit<u32>; MADE_INLINE_SLOTS],
        memory: Option<&crate::memory::Ready>,
    ) {
        let _zu = larp_tracy::zone_fine!("bind: user_data");
        if dwords_usize <= 64 {
            #[repr(C, align(16))]
            struct AlignedU32x64([std::mem::MaybeUninit<u32>; 64]);
            let mut stack_buf = AlignedU32x64([const { std::mem::MaybeUninit::uninit() }; 64]);
            let buf_ptr = stack_buf.0.as_mut_ptr().cast::<u32>();
            // SAFETY: `stack_buf` is 16-byte aligned (matching Win64 ABI without
            // dynamic `and rsp, -0x20`) and holds 64 `u32`s (`256 B`); rounding
            // zeroing up to 16/32/64 dwords stays strictly in bounds.
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            unsafe {
                use std::arch::x86_64::*;
                let z = _mm256_setzero_si256();
                let p = buf_ptr.cast::<__m256i>();
                _mm256_storeu_si256(p, z);
                _mm256_storeu_si256(p.add(1), z);
                if dwords_usize > 16 {
                    _mm256_storeu_si256(p.add(2), z);
                    _mm256_storeu_si256(p.add(3), z);
                    if dwords_usize > 32 {
                        _mm256_storeu_si256(p.add(4), z);
                        _mm256_storeu_si256(p.add(5), z);
                        _mm256_storeu_si256(p.add(6), z);
                        _mm256_storeu_si256(p.add(7), z);
                    }
                }
            }
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
            unsafe {
                zero_u32_inline(buf_ptr, dwords_usize);
            }
            let roots = if compute { &self.compute } else { &self.graphics };
            let rc = &self.root_constants[idx];
            let mut last_const_slot = u32::MAX;
            let mut last_const: &[u32] = &[];
            for u in user_data {
                let val = match u.root {
                    RootType::Constants => {
                        let slot_id = u32::from(u.slot);
                        if slot_id == last_const_slot {
                            last_const.get(u.dword as usize).copied().unwrap_or(0)
                        } else {
                            match roots.get(usize::from(u.slot)) {
                                Some(Root::Constants) => {
                                    let slice = rc.get(usize::from(u.slot)).map_or(&[][..], RootConstants::as_slice);
                                    last_const_slot = slot_id;
                                    last_const = slice;
                                    slice.get(u.dword as usize).copied().unwrap_or(0)
                                }
                                _ => {
                                    warn_unset_root_arg_cold(u.slot, u.root);
                                    0
                                }
                            }
                        }
                    }
                    RootType::Table => {
                        let s = u.slot as usize;
                        if s < MADE_INLINE_SLOTS && (made_mask & (1u64 << s)) != 0 {
                            // SAFETY: bit `s` in `made_mask` is set only after writing `made_offsets[s]`.
                            unsafe { made_offsets[s].assume_init() }
                        } else if s < 64 && (made_mask & (1u64 << s)) != 0 {
                            find_made_offset(&self.scratch.made, u.slot)
                                .unwrap_or_else(|| self.user_value(compute, u.slot, RootType::Table, u.dword))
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
        let mut dc_heap_bounds: Option<DirectHeapBounds> = None;
        let mut refresh_key = list.refresh_key();
        let opt_on = crate::descriptor::draw_cpu_opt_enabled();
        let mut prefetched_va: Option<(usize, u64)> = None;
        for (idx, &(slot, param)) in root_cbvs.iter().enumerate() {
            let cur_prefetched = prefetched_va.take();
            if opt_on
                && let Some(&(next_slot, _)) = root_cbvs.get(idx + 1)
                && larp_shader::emit::is_direct_constant_slot(next_slot)
                && let Some(&nd) = find_direct_constant(plan, next_slot)
                && let Some((next_heap, next_va)) = self.direct_slot_va(compute, nd, &mut dc_heap_bounds)
            {
                prefetch_t0(next_va as *const u8);
                crate::descriptor::prefetch_stripe(next_va);
                self.direct.prefetch_handle_miss(next_va, nd.end | DIRECT_CBV_KEY);
                prefetched_va = Some((next_heap, next_va));
            }
            if larp_shader::emit::is_direct_constant_slot(slot) {
                let gpu = find_direct_constant(plan, slot)
                    .and_then(|&d| {
                        self.direct_constants_cached_va(
                            list,
                            compute,
                            d,
                            true,
                            &mut dc_heap_bounds,
                            cur_prefetched,
                            &mut refresh_key,
                        )
                    })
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
        check_pass_state: bool,
        memory: Option<&crate::memory::Ready>,
        arrays: &mut [Option<u64>; larp_shader::emit::sites::RTAS_VIEWS as usize],
    ) -> bool {
        const SPECIAL_SRV_MIN: u8 = larp_shader::emit::SLOT_DIRECT_BASE;
        const _: () = assert!(larp_shader::emit::SLOT_MEMORY >= SPECIAL_SRV_MIN);
        const _: () = assert!(larp_shader::emit::sites::SLOT_RTAS >= SPECIAL_SRV_MIN);
        let _zs = larp_tracy::zone_fine!("bind: root_srvs");
        let mut dir_pin: Option<crate::shadow::DirPin> = None;
        let mut dc_heap_bounds: Option<DirectHeapBounds> = None;
        #[cfg(not(feature = "diagnostics"))]
        let mut srv_epochs: Option<(u64, u64)> = None;
        #[cfg(feature = "diagnostics")]
        let _ = (list_id, bind_idx);
        for &(slot, param) in &stage.root_srvs {
            if slot >= SPECIAL_SRV_MIN {
                ensure_dir_pin(&mut dir_pin);
                if !self.bind_special_root_srv(
                    list,
                    stage,
                    plan,
                    compute,
                    check_pass_state,
                    slot,
                    param,
                    memory,
                    arrays,
                    &mut dc_heap_bounds,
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
            let gpu = {
                ensure_dir_pin(&mut dir_pin);
                self.root_srv(list, address, size, plan.biased(slot))
            };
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
                &mut dir_pin,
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
            if is_exposure_measure_stage(compute, &stage.shader.hash) {
                let to = crate::host::presentq::tail_overlap();
                if to.has_pending_exposure_copy() {
                    let _ = to.flush_pending_exposure_copy(list);
                }
                if !to.has_pending_exposure_copy()
                    && let Some(slot_va) = address
                    && let Some(host_ctx) = crate::host::host()
                    && matches!(
                        to.plan_exposure_write(slot_va),
                        larp_rendergraph::overlap::ExposureWritePlan::RedirectToOwned { .. }
                    )
                {
                    let mut redirected = false;
                    if let Some(owned) = to.get_or_create_owned_exposure_buffer(&host_ctx.device) {
                        let heap = match self.heaps[0] {
                            0 => None,
                            h => Some(crate::descriptor::heap(h as This)),
                        };
                        if let Some((heap, host_heap)) = heap.and_then(|h| Some((h, h.host()?)))
                            && let Some(index) = self.single(heap.key(), host_heap)
                        {
                            host_heap.set_shift(index, 0);
                            crate::copyback::exposure::write_owned_exposure_uav(
                                &host_ctx.device,
                                owned,
                                host_heap.cpu(index),
                            );
                            let handle = host_heap.gpu_handle(index);
                            // SAFETY: an open list; dynamic slot is in the bound view heap.
                            unsafe { self.sent.set(list, true, param, Arg::Table, handle.ptr) };
                            let prod_q = if list.is_compute_list() {
                                crate::queues::COMPUTE
                            } else {
                                crate::queues::GRAPHICS
                            };
                            to.record_exposure_redirect(list, prod_q, slot_va);
                            #[cfg(feature = "diagnostics")]
                            crate::nullviews::root_made(stage.shader.stage, &stage.shader.hash);
                            redirected = true;
                        }
                    }
                    if redirected {
                        continue;
                    }
                    // Allocation or slot lookup failed after planning redirect: roll back
                    // so no phantom 256 B copy overwrites live exposure on the next tail.
                    to.revert_exposure_redirect(slot_va);
                }
            }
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
        let mut cb = crate::tonemap::extended_constants();
        if crate::hdr::vignette_off() {
            cb[crate::tonemap::Field::VignetteOverride as usize] = 1.0f32.to_bits();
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
    /// Keeps the prior binding intact and returns `false` if any requested heap is
    /// unavailable so draws retry once creation succeeds (`01-vodka 3bf6b12` / #4842).
    #[cold]
    #[inline(never)]
    fn bind_descriptor_heaps(&mut self, list: &HostList) -> bool {
        let view_heap = self.heaps[0];
        let staged0 = std::cell::Cell::new(false);
        let ok = self.bind_heaps_with(
            |hi, h| {
                let host_heap = crate::descriptor::heap(h as This).host()?;
                if hi == 0 {
                    staged0.set(crate::descriptor::stage::region_in(&host_heap.heap));
                }
                Some(host_heap.heap.clone())
            },
            |heaps| {
                for heap in heaps.iter().flatten() {
                    list.keep(heap);
                }
                // SAFETY: an open list and all requested shader-visible heaps.
                unsafe { list.list.SetDescriptorHeaps(heaps) };
                list.set_bound_view_heap(view_heap);
            },
        );
        if ok {
            self.host_heaps_staged = staged0.get();
        } else {
            once!("draw or dispatch dropped: a requested descriptor heap is unavailable");
        }
        ok
    }

    fn bind_heaps_with<T>(
        &mut self,
        mut resolve: impl FnMut(usize, usize) -> Option<T>,
        bind: impl FnOnce(&[Option<T>]),
    ) -> bool {
        if self.host_heaps == self.heaps {
            return true;
        }
        let mut heaps: [Option<T>; 2] = [None, None];
        let mut n = 0usize;
        for (hi, &h) in self.heaps.iter().enumerate() {
            if h == 0 {
                continue;
            }
            let Some(heap) = resolve(hi, h) else {
                return false;
            };
            if n < heaps.len() {
                heaps[n] = Some(heap);
                n += 1;
            }
        }
        bind(&heaps[..n]);
        self.host_heaps = self.heaps;
        self.host_roots = [0; 2];
        true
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
        made_offsets: &[std::mem::MaybeUninit<u32>; MADE_INLINE_SLOTS],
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
                            // SAFETY: bit `u.slot` in `made_mask` is set only after writing `made_offsets[u.slot]`.
                            unsafe { made_offsets[u.slot as usize].assume_init() }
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
        stage: &crate::pipeline::host::Stage,
        plan: &crate::pipeline::host::Plan,
        compute: bool,
        check_pass_state: bool,
        slot: u8,
        param: u32,
        memory: Option<&crate::memory::Ready>,
        arrays: &mut [Option<u64>; larp_shader::emit::sites::RTAS_VIEWS as usize],
        dc_heap_bounds: &mut Option<DirectHeapBounds>,
    ) -> bool {
        const RTAS_SLOT_END: u8 = larp_shader::emit::sites::SLOT_RTAS + larp_shader::emit::sites::RTAS_VIEWS;
        if larp_shader::emit::is_direct_constant_slot(slot) {
            let gpu = find_direct_constant(plan, slot)
                .and_then(|&d| self.direct_constants_cached(list, compute, d, false, dc_heap_bounds));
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
            let Some((gpu, array)) = crate::rt::structure(list, title, &stage.shader.hash, k) else {
                // Clear declared UAV textures when dropped by either the RT hold (host RT ready)
                // or explicit/RDNA2 HW-RT-off without EmptyFallback (so distant shadow traces
                // clear to lit 255 instead of staying 0 = pitch black). Pre-init stays `Drop`.
                if compute
                    && check_pass_state
                    && rt_drop_clear_eligible(crate::rt::pool().is_some(), crate::rt::is_disabled())
                {
                    self.rt_drop_clear_cold(list, stage);
                }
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
        let mut slots = std::mem::take(&mut self.root_uav_slots);
        let resolved = resolve_root_uav_slot(
            &mut slots,
            key,
            address,
            writes,
            |s| s.uploaded(),
            || {
                let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
                let index = self.single(key.0, host)?;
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
                Some((index, shadow.map(|(_, s)| s)))
            },
        );
        self.root_uav_slots = slots;
        let Some((index, shadow)) = resolved else {
            return false;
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
        dir_pin: &mut Option<crate::shadow::DirPin>,
    ) -> Option<u64> {
        let (seq, opened) = match *epochs {
            Some(pair) => pair,
            None => {
                let pair = (crate::descriptor::stage::buffer_seq(), crate::bufobj::opened());
                *epochs = Some(pair);
                pair
            }
        };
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
            ensure_dir_pin(dir_pin);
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
            && crate::descriptor::stage::buffer_seq() == seq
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

    #[inline(never)]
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
    #[inline(never)]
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
        let (spans, slots_len, timings) = run_heap_pass_core(heap, host, frame);
        apply_heap_pass_refresh(list, &spans, frame);
        pass.finish();
        record_heap_pass_stats(frame, slots_len, &spans, &timings);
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
        // Mirror slots completely unlocked (using `HeapMirrorPool` if >= `HEAP_PASS_PAR_MIN_SLOTS`).
        let mut results: Vec<SlotMirror> = Vec::with_capacity(slots.len());
        if slots.len() >= HEAP_PASS_PAR_MIN_SLOTS && heap_pass_parallel_enabled() {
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
        let mut rr_guard = self.arm_rr_resolve_guard();
        self.flush_mdei(list);
        list.note_prior_indirect_hazard();
        self.invalidate_last_draw();
        if self.has_any_indirect_cache() {
            self.clear_all_indirect_caches();
        }
        list.bump_indirect_epoch();
        let Some(p) = self.resolve_pipeline() else {
            self.flush_pending_window_visibility(list);
            let left_out = crate::pipeline::is_left_out(self.pipeline as This);
            match classify_missing_pipeline(true, left_out) {
                DropClass::LeftOut => note_left_out(),
                DropClass::Dropped => {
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
                        crate::indirect::note_missing_compute_dispatch();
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
                }
            }
            return;
        };
        if !p.compute {
            self.flush_pending_window_visibility(list);
            note_dropped();
            once!("dispatch: dropped, with a graphics pipeline");
            return;
        }
        if !p.window_visibility_barrier {
            self.flush_pending_window_visibility(list);
        }
        if !crate::rt::active() && self.sky_miss_left_out(p) {
            self.clear_miss_image(list, p);
            return;
        }
        if !crate::rt::active() && self.rt_off_fog_skip(p) {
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
        self.sent.sync_cbvs(list, true);
        self.observe_rr_dispatch(p);
        self.note_hair_tables_if_resolve(p);
        if crate::rt::omm::is_capture_active() {
            self.capture_hit_record_table_if_present(p);
        }
        if rr_guard.0.is_some() {
            self.snapshot_rr_resolve(list, &mut rr_guard);
        }
        drop(rr_guard);
        if let Some(trace) = crate::rrspec::trace_of(p) {
            self.rrspec_traced_cold(trace, p);
        }
        let asked = [x, y, z];
        let requested = if threads { groups_of(p, asked) } else { asked };
        let base_slot = group_base(p);
        let max_1d_x = crate::hostcaps::max_1d_dispatch_size().max(crate::indirect::PART);
        let capped_viewport_sprite = p
            .stages
            .first()
            .is_some_and(|s| crate::indirect::is_viewport_sprite_capped(&s.shader.hash));
        let sent = if capped_viewport_sprite {
            let capped = crate::indirect::cap_direct(requested);
            if capped == [0; 3] {
                once!(
                    pipeline = %p.name,
                    ?requested,
                    "dispatch: dropped runaway PreRenderViewportSprite (> 2^20 groups, W23A-3(b))"
                );
                return;
            }
            capped
        } else if base_slot.is_some() {
            // Programs with `USER_GROUP_BASE` split cleanly across `(z, y, x)`
            // via nested `parts()` loops below (`V6-A7`, ref `11-larp-rtx fc6d006a`).
            requested
        } else if let Some(pg) = p.packed_groups.filter(|_| p.ser.is_none()) {
            let axis = pg.axis as usize;
            let axis_limit = if axis == 0 && requested[1] == 1 && requested[2] == 1 {
                max_1d_x
            } else {
                crate::indirect::PART
            };
            if requested[axis] <= crate::pipeline::host::PACKED_ONE
                && pg.host_groups(requested[axis]) <= axis_limit
            {
                let mut capped = direct_groups(requested, false, max_1d_x);
                capped[axis] = requested[axis];
                capped
            } else {
                direct_groups(requested, false, max_1d_x)
            }
        } else {
            direct_groups(requested, false, max_1d_x)
        };
        if requested != sent {
            once!(
                pipeline = %p.name,
                ?requested,
                ?sent,
                "dispatch exceeds the D3D12 group limit and was truncated"
            );
        }
        let [x, y, z] = sent;
        if crate::barriers::exposure_wait_active() {
            for stage in &p.stages {
                crate::barriers::exposure_wait(list, &stage.shader.hash);
            }
        }
        if crate::host::presentq::tail_overlap().is_eligible() {
            for stage in &p.stages {
                if stage.shader.hash.len() == 16
                    && stage.shader.hash.eq_ignore_ascii_case("3fe821a8916a4564")
                {
                    once!(
                        root_uavs = stage.root_uavs.len(),
                        has_tables_param = stage.tables_param.is_some(),
                        plan_lists = stage.plan.lists,
                        "exposure measure shader 3fe821a8916a4564 dispatched (BNT-103 probe)"
                    );
                }
            }
        }
        if crate::host::presentq::tail_overlap().has_pending_exposure_copy() {
            let _ = crate::host::presentq::tail_overlap().flush_pending_exposure_copy(list);
        }
        let cull_chain = cull_wait_chain_fast() && is_cull_chain_pipeline(p);
        if cull_chain {
            self.cull_chain_dispatched = true;
            crate::barriers::cull_chain_wait(list, false);
        }
        let rt_order = crate::rtgather::around_flags(p.rt_gather_primary_far, p.rt_gather_irradiance_far);
        if rt_order.before {
            crate::barriers::full(list);
        }
        #[cfg(feature = "diagnostics")]
        if threads {
            let all = |n: [u32; 3]| n.into_iter().map(u64::from).fold(1u64, u64::saturating_mul);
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
        self.sent.sync_cbvs(list, true);
        let (dx, dy, dz) = if infinite_gpu_sim() == InfiniteGpuSim::Tiny {
            (1, 1, 1)
        } else {
            (x, y, z)
        };
        let ser_dispatched = if let Some(ser) = p.ser.as_ref() {
            self.dispatch_ser_cold(list, p, ser, dx, dy, dz, rt_synced_before)
        } else {
            false
        };
        if !ser_dispatched {
            self.sent.sync_cbvs(list, true);
            let max_x = if dy == 1 && dz == 1 {
                max_1d_x
            } else {
                crate::indirect::PART
            };
            match base_slot {
                Some((param, dword))
                    if dx > max_x
                        || dy > crate::indirect::PART
                        || dz > crate::indirect::PART =>
                {
                    // More than the host runs in one or more dimensions: split in
                    // nested `(z, y, x)` order (`x` innermost carries `USER_GROUP_BASE`;
                    // ref `11-larp-rtx fc6d006a`).
                    // SAFETY: an open list with everything set; the parameter
                    // and dword are the pipeline's.
                    unsafe {
                        for (_, nz) in parts(dz) {
                            for (_, ny) in parts(dy) {
                                for (base, nx) in parts(dx) {
                                    list.list.SetComputeRoot32BitConstant(param, base, dword);
                                    list.list.Dispatch(nx, ny, nz);
                                }
                            }
                        }
                        list.list.SetComputeRoot32BitConstant(param, 0, dword);
                    }
                    self.sent.forget(true, param);
                }
                // SAFETY: an open list with everything set.
                _ => {
                    let ([pdx, pdy, pdz], pword) = crate::pipeline::host::scale_packed_dispatch(
                        p.packed_groups,
                        [dx, dy, dz],
                        max_x,
                        crate::indirect::PART,
                    );
                    if let Some(pg) = p.packed_groups
                        && pword != crate::pipeline::host::PACKED_ONE
                    {
                        // SAFETY: an open list with everything set; `pg.param` and `pg.dword`
                        // are the pipeline's `USER_PACKED_GROUPS` root word. Restore `PACKED_ONE`
                        // right after dispatch so subsequent indirect dispatches fail closed.
                        unsafe {
                            list.list.SetComputeRoot32BitConstant(pg.param, pword, pg.dword);
                            list.list.Dispatch(pdx, pdy, pdz);
                            list.list.SetComputeRoot32BitConstant(
                                pg.param,
                                crate::pipeline::host::PACKED_ONE,
                                pg.dword,
                            );
                        }
                        self.sent.forget(true, pg.param);
                    } else {
                        unsafe { list.list.Dispatch(dx, dy, dz) };
                    }
                }
            }
        }
        if rt_order.after {
            crate::barriers::full(list);
        }
        if p.window_visibility_barrier {
            self.arm_window_visibility_cold(list, p);
        }
        if p.post_temporal_barrier {
            post_temporal_sync_cold(list, ser_dispatched);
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
        if crate::rrraw::armed() {
            self.raw_dispatched(list, p);
        } else if crate::rrraw::state::watching() {
            Self::raw_watched(list, p);
        }
        if !crate::rt::active() {
            if let Some(role) = p.stages.first().and_then(|s| s.shader.ambient) {
                if role == crate::ambient::Role::LightRecords {
                    if crate::ambient::light_records_on() && self.after_light_records(list, p) {
                        self.host_compute_lost();
                    }
                } else if crate::ambient::on() && self.ambient(list, p, role) {
                    self.host_compute_lost();
                }
            }
            if self.sky_gather_zero(list, p) || self.gloss(list, p).is_some() {
                self.host_compute_lost();
            }
        }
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

    /// The shader adds byte offsets in 32 bits and selects a 32-byte entry.
    #[inline]
    fn indexed_entry(&self, compute: bool, index: &larp_shader::resource::RootIndexedView) -> u32 {
        let constant = self.user_value(compute, index.constant_slot, RootType::Constants, index.constant_dword);
        index.byte_offset.wrapping_add(constant << index.shift) / 32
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
                    entries.push(self.indexed_entry(compute, index));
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
    /// programs are one-dimensional), delegating to [`Self::dispatch_mesh_3d`].
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        self.dispatch_mesh_3d(list, [x, 1, 1]);
    }

    /// Runs a mesh dispatch of `[x, y, z]` groups on the host honoring D3D12
    /// per-dimension (`65,535`) and total (`2^22`) limits for 2D/3D dispatches
    /// while preserving Agility SDK `Max1DDispatchMeshSize` for 1D `[x, 1, 1]`
    /// dispatches (`V3-1.1.5` + `W14A-15`, `67-moist-larp` `8f421d76`).
    pub(crate) fn dispatch_mesh_3d(&mut self, list: &HostList, groups: [u32; 3]) {
        if groups[0] == 0 || groups[1] == 0 || groups[2] == 0 {
            return;
        }
        if self.mdei_run.active
            || self.mdei_run.prepass_pending
            || self.mdei_run.window_vis_latch.is_pending()
        {
            self.flush_mdei_cold(list);
        }
        self.invalidate_last_draw();
        if self.has_any_indirect_cache() {
            self.clear_all_indirect_caches();
        }
        list.bump_indirect_epoch();
        if self.masked_out() {
            return;
        }
        let max_1d = crate::hostcaps::max_1d_dispatch_mesh_size().max(MESH_GROUPS_PER_DIMENSION);
        let run = mesh_run(groups, max_1d);
        if run.cut_x {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    groups = groups[0],
                    limit = run.groups[0],
                    "a mesh dispatch over D3D12 limit in x is cut to limit"
                )
            });
        }
        if run.cut_yz {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    x = groups[0],
                    y = groups[1],
                    z = groups[2],
                    "mesh dispatches: y/z over D3D12 limits (65,535/dim, 4,194,304 total) cut"
                )
            });
        }
        if crate::legacy::skip_phase_mesh_active() && crate::legacy::should_skip_current_mesh_draw() {
            return;
        }
        let [x, y, z] = run.groups;
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        let ready = match self.prepare_for(list, false, true) {
            Prepare::MaskedOut => {
                if self.mdei_run.expanded_pending {
                    self.flush_expanded_direct_cold(list);
                }
                return;
            }
            Prepare::Ready(p) => {
                let batchable_exp = matches!(p.mesh_exec, crate::legacy::MeshExec::ExpandedCs(_))
                    && !p.any_uav_writes
                    && !p.any_stores
                    && !list.queries().open();
                let coqueue_corner = matches!(
                    p.mesh_exec,
                    crate::legacy::MeshExec::CornerVs { vertices_per_group }
                        if vertices_per_group != 0
                ) && !p.any_uav_writes
                    && !p.any_stores
                    && !list.queries().open()
                    && self.expanded_batch.as_deref().is_some_and(|b| {
                        can_coqueue_corner_direct(
                            self.mdei_run.expanded_pending,
                            !b.indirect_items.is_empty(),
                            b.list_id,
                            list.id(),
                            b.ind_heaps,
                            self.heaps.0,
                            self.heaps == self.host_heaps,
                            b.items.len(),
                            self.prepass_snapshot_state_ok(),
                        )
                    });
                if self.mdei_run.expanded_pending && !batchable_exp && !coqueue_corner {
                    self.flush_expanded_direct_cold(list);
                    match self.prepare_for(list, false, true) {
                        Prepare::MaskedOut => return,
                        Prepare::Ready(p2) => Some(p2),
                        Prepare::Dropped => None,
                    }
                } else {
                    Some(p)
                }
            }
            Prepare::Dropped => {
                if self.mdei_run.expanded_pending {
                    self.flush_expanded_direct_cold(list);
                }
                None
            }
        };
        let ran = ready.is_some();
        if let Some(p) = ready {
            if !matches!(p.mesh_exec, crate::legacy::MeshExec::Native) && self.skip_far_shadow_mesh() {
                self.queried(list, false);
                return;
            }
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("mesh {x}x{y}x{z}"), false));
            #[cfg(not(feature = "diagnostics"))]
            list.note_program(|| self.program_text("mesh"));
            #[cfg(feature = "diagnostics")]
            self.draw_bytes(list, None);
            #[cfg(feature = "diagnostics")]
            let cells = self.cells_before(list);
            #[cfg(feature = "diagnostics")]
            let recorded = self.record_before(list, false, || format!("mesh {x}x{y}x{z}"));
            // SAFETY: an open list with everything set; `list7` inherits `List6::DispatchMesh`.
            if p.any_stores {
                list.note_prior_gpu_write();
            }
            if crate::barriers::discard_zero::dag_overwrite_elide_enabled()
                && self.targets_need_discard_taint(list)
            {
                self.taint_bound_targets_for_discard(list, false);
            }
            list.note_draw_work(if precise_gfx_uav_stage() { p.any_uav_writes } else { true });
            crate::barriers::loom_work(list);
            self.sent.sync_cbvs(list, false);
            crate::query::before_draw(list);
            let (mx, my, mz) = if infinite_gpu_sim() == InfiniteGpuSim::Tiny { (1, 1, 1) } else { (x, y, z) };
            match p.mesh_exec {
                crate::legacy::MeshExec::Native => {
                    unsafe { list.list7.DispatchMesh(mx, my, mz) };
                }
                crate::legacy::MeshExec::CornerVs { vertices_per_group } => {
                    if vertices_per_group != 0 && mx != 0 {
                        let coqueued = self.mdei_run.expanded_pending
                            && !p.any_uav_writes
                            && !p.any_stores
                            && !list.queries().open()
                            && self.enqueue_corner_into_expanded_direct_cold(
                                list,
                                p,
                                vertices_per_group,
                                mx,
                            );
                        if !coqueued {
                            if self.mdei_run.expanded_pending {
                                self.flush_expanded_direct_cold(list);
                                match self.prepare_for(list, false, true) {
                                    Prepare::Ready(p2) => {
                                        self.sent.sync_cbvs(list, false);
                                        crate::query::before_draw(list);
                                        if let crate::legacy::MeshExec::CornerVs {
                                            vertices_per_group: vpg2,
                                        } = p2.mesh_exec
                                            && vpg2 != 0
                                        {
                                            self.ensure_corner_triangle_topology(list);
                                            crate::legacy::mesh_corner::dispatch_corner_mesh(
                                                list, vpg2, mx,
                                            );
                                        }
                                    }
                                    Prepare::MaskedOut | Prepare::Dropped => {
                                        self.queried(list, false);
                                        return;
                                    }
                                }
                            } else {
                                self.ensure_corner_triangle_topology(list);
                                crate::legacy::mesh_corner::dispatch_corner_mesh(
                                    list,
                                    vertices_per_group,
                                    mx,
                                );
                            }
                        }
                    }
                }
                crate::legacy::MeshExec::ExpandedCs(ref pipe) => {
                    if !p.any_uav_writes
                        && !p.any_stores
                        && mx != 0
                        && !list.queries().open()
                    {
                        let _ = self.enqueue_expanded_direct_cold(list, p, pipe, mx);
                    } else {
                        if self.mdei_run.expanded_pending {
                            self.flush_expanded_direct_cold(list);
                        }
                        let _ = self.dispatch_expanded_mesh_cold(list, p, pipe, mx);
                    }
                    self.v2_bind.invalidate_topology();
                }
            }
            if pass_hoist_should_latch_drawn(mdei_pass_hoist_mode(), p.any_stores || p.any_uav_writes) {
                self.pass_has_drawn = true;
            }
            self.cull_chain_dispatched = false;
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
            record_missing_draw_drop(ready.is_none(), self.pipeline);
        }
    }

    /// Cold co-queue of a pure read-only direct Tier-A `CornerVs` draw into an active
    /// `ExpandedDirectBatch` so pending `ExpandedCs` CS dispatches keep batching across
    /// interleaved `CornerVs` draws while preserving 100% exact draw order.
    #[cold]
    #[inline(never)]
    fn enqueue_corner_into_expanded_direct_cold(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        vertices_per_group: u32,
        group_count_x: u32,
    ) -> bool {
        let heaps_now = self.heaps;
        let can_queue = self.expanded_batch.as_deref().is_some_and(|b| {
            can_coqueue_corner_direct(
                self.mdei_run.expanded_pending,
                !b.indirect_items.is_empty(),
                b.list_id,
                list.id(),
                b.ind_heaps,
                heaps_now.0,
                heaps_now == self.host_heaps,
                b.items.len(),
                self.prepass_snapshot_state_ok(),
            )
        });
        if !can_queue {
            return false;
        }
        let Some(mut item) =
            self.snapshot_expanded_gfx_entry(p, CORNER_VS_NO_SRV_PARAM, group_count_x)
        else {
            return false;
        };
        item.verts = vertices_per_group;
        let Some(batch) = self.expanded_batch.as_deref_mut() else {
            return false;
        };
        batch.items.push(item);
        true
    }

    /// Cold batched direct Tier-B `ExpandedCs` enqueue: emits `pipe.cs_pso` expansion
    /// immediately without `cs_to_vs_global_barrier()`, deferring the pull-VS draw until
    /// `flush_expanded_direct_cold` (or ring wrap / batch cap / non-`ExpandedCs` op).
    #[cold]
    #[inline(never)]
    fn enqueue_expanded_direct_cold(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        pipe: &crate::legacy::ExpandedMeshPipe,
        group_count_x: u32,
    ) -> bool {
        let Some(ring) = crate::legacy::mesh_expand::ring() else {
            return false;
        };
        let heaps_now = self.heaps;
        if heaps_now != self.host_heaps {
            if self.mdei_run.expanded_pending {
                self.flush_expanded_direct_cold(list);
                if !matches!(self.prepare_for(list, false, true), Prepare::Ready(_)) {
                    return false;
                }
                self.sent.sync_cbvs(list, false);
            }
            return self.dispatch_expanded_mesh_cold(list, p, pipe, group_count_x);
        }
        // Snapshot graphics root args BEFORE any batch flush (`flush_expanded_direct_cold`
        // calls `self.sent.begin(false)` and clears `self.sent.kinds[0]`).
        let Some(mut item) = self.snapshot_expanded_gfx_entry(p, pipe.vs_srv_param, group_count_x)
        else {
            if self.mdei_run.expanded_pending {
                self.flush_expanded_direct_cold(list);
                if !matches!(self.prepare_for(list, false, true), Prepare::Ready(_)) {
                    return false;
                }
                self.sent.sync_cbvs(list, false);
            }
            return self.dispatch_expanded_mesh_cold(list, p, pipe, group_count_x);
        };
        if self.mdei_run.expanded_pending
            && self.expanded_batch.as_deref().is_some_and(|b| {
                !b.indirect_items.is_empty()
                    || b.list_id != list.id()
                    || b.ind_heaps != heaps_now.0
                    || b.items.len() >= MAX_EXPANDED_BATCH_DRAWS
            })
        {
            self.flush_expanded_direct_cold(list);
        }
        let bytes = u64::from(pipe.record_bytes_per_group).saturating_mul(u64::from(group_count_x));
        if self.mdei_run.expanded_pending {
            let fits = list.with_mesh_epoch(ring.half_bytes, |ep| ep.direct_slot_fits(bytes));
            if !fits {
                // Drain in-flight queued pull-VS reads before wrapping back to offset 0.
                self.flush_expanded_direct_cold(list);
            }
        }
        let queued = list.with_mesh_epoch(ring.half_bytes, |epoch| {
            self.sent.begin(true);
            crate::legacy::mesh_expand::queue_expanded_mesh_cs_with_epoch(
                list,
                pipe,
                epoch,
                group_count_x,
                |list| self.bind_expanded_cs_stage(list, p, pipe),
            )
        });
        self.host_roots[1] = 0;
        self.host_pipeline = 0;
        self.sent.begin(true);
        let Some((records_va, verts)) = queued else {
            if self.mdei_run.expanded_pending {
                self.flush_expanded_direct_cold(list);
            }
            return false;
        };
        item.records_va = records_va;
        item.verts = verts;
        let batch = self
            .expanded_batch
            .get_or_insert_with(|| Box::new(ExpandedDirectBatch::default()));
        batch.list_id = list.id();
        batch.ind_heaps = heaps_now.0;
        batch.items.push(item);
        self.mdei_run.expanded_pending = true;
        true
    }

    /// Cold Tier-B `ExpandedCs` dispatch: allocates disjoint 256 B record/meta slots
    /// from the command list's private `MeshListEpoch` (S37 rule), binds stage 0's
    /// graphics-origin arguments onto `pipe.cs_root`, binds `space2` (`u0`, `u1`, `t0`),
    /// emits stage-scoped CS->VS barrier, and draws the pull-VS (`NM-3`).
    #[cold]
    #[inline(never)]
    fn dispatch_expanded_mesh_cold(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        pipe: &crate::legacy::ExpandedMeshPipe,
        group_count_x: u32,
    ) -> bool {
        let Some(ring) = crate::legacy::mesh_expand::ring() else {
            return false;
        };
        let ran = list.with_mesh_epoch(ring.half_bytes, |epoch| {
            self.sent.begin(true);
            crate::legacy::mesh_expand::dispatch_expanded_mesh_with_epoch(
                list,
                pipe,
                epoch,
                group_count_x,
                |list| self.bind_expanded_cs_stage(list, p, pipe),
            )
        });
        // Compute root state was clobbered by `pipe.cs_root`; force next compute dispatch
        // to re-bind its root signature and root arguments.
        self.host_roots[1] = 0;
        self.sent.begin(true);
        ran
    }

    /// Cold batched indirect Tier-B `ExpandedCs` enqueue: snapshots graphics + compute
    /// stage bindings and defers `clamp_cs` (atomic ring cursor), `ExecuteIndirect(DISPATCH)`,
    /// one shared `cs_to_vs_global_barrier()`, and `ExecuteIndirect(DRAW)` until flush.
    #[cold]
    #[inline(never)]
    fn enqueue_expanded_mesh_indirect_cold(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        pipe: &crate::legacy::ExpandedMeshPipe,
        src_args: (&ID3D12Resource, u64),
        count_arg: Option<(&ID3D12Resource, u64)>,
        stride: u32,
    ) -> bool {
        if pipe.max_primitives == 0 || pipe.record_bytes_per_group == 0 {
            return true;
        }
        let Some(_ring) = crate::legacy::mesh_expand::ring() else {
            return false;
        };
        let aligned_group_bytes = u64::from(pipe.record_bytes_per_group)
            .max(crate::legacy::mesh_expand::INDIRECT_CMD_ALIGN)
            .next_multiple_of(crate::legacy::mesh_expand::INDIRECT_CMD_ALIGN);
        let blocks_per_group = (aligned_group_bytes >> 8) as u32;
        let verts = pipe.max_primitives.saturating_mul(3);
        let batchable = !p.any_uav_writes
            && !p.any_stores
            && !list.queries().open()
            && pipe.cs_records_param < 64
            && pipe.cs_meta_param < 64
            && pipe.vs_srv_param < 64
            && crate::indirect::pack_expanded_mesh_batch_arg(verts, blocks_per_group).is_some()
            && crate::indirect::expanded_mesh_batch_signature_raw(
                &pipe.cs_root,
                pipe.cs_records_param,
                true,
            )
            .is_some()
            && crate::indirect::expanded_mesh_batch_signature_raw(
                &pipe.root,
                pipe.vs_srv_param,
                false,
            )
            .is_some()
            && self.heaps == self.host_heaps
            && self.prepass_snapshot_state_ok();
        if !batchable {
            if self.mdei_run.expanded_pending {
                self.flush_expanded_direct_cold(list);
            }
            return self.dispatch_expanded_mesh_indirect_cold(
                list, p, pipe, src_args, count_arg, stride,
            );
        }
        if self.mdei_run.expanded_pending
            && self.expanded_batch.as_deref().is_some_and(|b| {
                !b.items.is_empty()
                    || (!b.indirect_items.is_empty()
                        && (b.list_id != list.id()
                            || b.ind_heaps != self.heaps.0
                            || b.indirect_items.len() >= MAX_EXPANDED_INDIRECT_BATCH_DRAWS))
            })
        {
            self.flush_expanded_direct_cold(list);
        }
        self.invalidate_last_draw();
        // BNT-080: caller (`draw/indirect.rs`) already resolved `quad_pipeline(p)`.
        // Pass `resolve_quad = false` so `snapshot_expanded_gfx_entry(p, ...)` cannot
        // record `p.pso` alongside a quad variant's `USER_QUAD_MASK` root constants.
        if !self.prepare_with_pipeline_inner(list, p, false, false) {
            return false;
        }
        let Some(gfx_entry) = self.snapshot_expanded_gfx_entry(p, pipe.vs_srv_param, 1) else {
            if self.mdei_run.expanded_pending {
                self.flush_expanded_direct_cold(list);
            }
            return self.dispatch_expanded_mesh_indirect_cold(
                list, p, pipe, src_args, count_arg, stride,
            );
        };
        let heaps_now = self.heaps;
        if self.mdei_run.expanded_pending
            && self
                .expanded_batch
                .as_deref()
                .is_some_and(|b| !b.indirect_items.is_empty() && b.ind_heaps != heaps_now.0)
        {
            self.flush_expanded_direct_cold(list);
            return self.dispatch_expanded_mesh_indirect_cold(
                list, p, pipe, src_args, count_arg, stride,
            );
        }
        // SAFETY: open command list; `pipe.cs_root` matches `bind_expanded_cs_stage`.
        unsafe { list.list.SetComputeRootSignature(&pipe.cs_root) };
        self.sent.begin(true);
        let cs_ok = self.bind_expanded_cs_stage(list, p, pipe);
        let cs_skip = (1u64 << pipe.cs_records_param) | (1u64 << pipe.cs_meta_param);
        let cs_root_args = if cs_ok && self.heaps == heaps_now {
            self.snapshot_sent_root_args(true, cs_skip)
        } else {
            None
        };
        self.host_pipeline = 0;
        self.host_roots = [0, 0];
        self.sent.begin(true);
        self.bump_draw_state();
        self.v2_bind.invalidate_topology();
        if !cs_ok {
            return false;
        }
        let Some(cs_root_args) = cs_root_args else {
            if self.mdei_run.expanded_pending {
                self.flush_expanded_direct_cold(list);
            }
            return self.dispatch_expanded_mesh_indirect_cold(
                list, p, pipe, src_args, count_arg, stride,
            );
        };
        let batch = self
            .expanded_batch
            .get_or_insert_with(|| Box::new(ExpandedDirectBatch::default()));
        batch.list_id = list.id();
        batch.ind_heaps = heaps_now.0;
        batch.indirect_items.push(ExpandedIndirectDraw {
            gfx_entry: gfx_entry.entry,
            vs_srv_param: pipe.vs_srv_param,
            cs_pso: pipe.cs_pso.clone(),
            cs_root: pipe.cs_root.clone(),
            gfx_root: pipe.root.clone(),
            cs_records_param: pipe.cs_records_param,
            cs_meta_param: pipe.cs_meta_param,
            cs_root_args,
            src_buf: src_args.0.clone(),
            src_off: src_args.1,
            count_buf: count_arg.map(|(r, _)| r.clone()),
            count_off: count_arg.map_or(0, |(_, off)| off),
            stride,
            verts,
            blocks_per_group,
        });
        self.mdei_run.expanded_pending = true;
        self.cull_chain_dispatched = false;
        self.note_drawn();
        true
    }

    /// Cold indirect Tier-B `ExpandedCs` dispatch (`GH #36`): clamps a single indirect
    /// `[gx, gy, gz]` mesh record (+ optional `count_buf`) against the active ping-pong
    /// ring half capacity, binds graphics state via `prepare_with_pipeline`, then runs
    /// `ExecuteIndirect(DISPATCH)` -> `cs_to_vs_barrier` -> `ExecuteIndirect(DRAW)`.
    #[cold]
    #[inline(never)]
    fn dispatch_expanded_mesh_indirect_cold(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        pipe: &crate::legacy::ExpandedMeshPipe,
        src_args: (&ID3D12Resource, u64),
        count_arg: Option<(&ID3D12Resource, u64)>,
        stride: u32,
    ) -> bool {
        let Some(ring) = crate::legacy::mesh_expand::ring() else {
            return false;
        };
        self.invalidate_last_draw();
        // BNT-080: caller (`draw/indirect.rs`) already resolved `quad_pipeline(p)`.
        if !self.prepare_with_pipeline_inner(list, p, false, false) {
            return false;
        }
        crate::query::before_draw(list);
        let ran = list.with_mesh_epoch(ring.half_bytes, |epoch| {
            self.sent.begin(true);
            crate::legacy::mesh_expand::dispatch_expanded_mesh_indirect_with_epoch(
                list,
                pipe,
                epoch,
                src_args,
                count_arg,
                stride,
                |list| self.bind_expanded_cs_stage(list, p, pipe),
            )
        });
        self.host_pipeline = 0;
        self.host_roots = [0, 0];
        self.sent.begin(true);
        self.bump_draw_state();
        self.v2_bind.invalidate_topology();
        if ran {
            if pass_hoist_should_latch_drawn(
                mdei_pass_hoist_mode(),
                p.any_stores || p.any_uav_writes,
            ) {
                self.pass_has_drawn = true;
            }
            self.cull_chain_dispatched = false;
            self.note_drawn();
        }
        ran
    }

    fn bind_expanded_cs_stage(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        pipe: &crate::legacy::ExpandedMeshPipe,
    ) -> bool {
        let Some(stage) = p.stages.first() else {
            return false;
        };
        let t = stage.translated();
        let plan = &stage.plan;
        let writes = t.stores;
        let mut bctx = BindCtx::new((bind_flags() & BIND_FLAG_PACKED_T252) != 0);
        let direct_sm66_on = direct_sm66_active();
        let has_half_dwords = direct_sm66_on
            && plan.lists
            && stage.tables_param.is_none()
            && plan.tables.iter().any(|tp| !tp.half_dwords.is_empty());
        let sm66_action = classify_sm66_table_bind(
            direct_sm66_on,
            plan.lists,
            stage.tables_param.is_some(),
            !plan.table_used.is_empty(),
            has_half_dwords,
            stage.old_shadows,
            false,
        );
                    let list_view = if matches!(sm66_action, Sm66TableBindAction::SkipDirect) {
                        SM66_DIRECT_TABLE_SKIPS.fetch_add(1, Ordering::Relaxed);
                        if !plan.table_used.is_empty() || plan.tables.iter().any(|tp| !tp.indexed.is_empty()) {
                            ensure_dir_pin(&mut bctx.dir_pin);
                            self.direct_tables(list, plan, false, writes);
                        }
                        None
                    } else if plan.lists {
                        let Some(bl) = self.resolve_bound_lists_cold(list) else {
                            return false;
                        };
                        if !self.scratch.made.is_empty() {
                            self.scratch.made.clear();
                        }
                        let call = StageListsCall {
                            list,
                            bl,
                            t,
                            plan,
                            fixed_list: stage.fixed_list,
                            shared_reads: &[],
                            compute: false,
                            stores: writes,
                            exposure_measure: false,
                        };
                        let Some(view) = self.table_lists(&call, &mut bctx) else {
                            return false;
                        };
                        Some(view)
                    } else {
                        if !plan.table_used.is_empty() {
                            ensure_dir_pin(&mut bctx.dir_pin);
                            self.sampler_tables(list, &plan.table_used, false, writes);
                        }
                        None
                    };
                    let memory = if plan.memory {
                        ensure_dir_pin(&mut bctx.dir_pin);
                        let Some(ready) = self.memory_ready(list, false, writes && t.stores_by_address) else {
                            return false;
                        };
                        Some(ready)
                    } else {
                        None
                    };
                    if let Some((param, dwords)) = stage.user_data {
                        let dwords_usize = dwords as usize;
                        let mut stack_vals = [0u32; 64];
                        let mut heap_vals: Vec<u32>;
                        let vals: &mut [u32] = if dwords_usize <= stack_vals.len() {
                            &mut stack_vals[..dwords_usize]
                        } else {
                            heap_vals = vec![0u32; dwords_usize];
                            &mut heap_vals
                        };
                        let rc = &self.root_constants[0];
                        let stage_made_mask = made_mask_for_stage(
                            direct_sm66_on,
                            stage.tables_param.is_some(),
                            bctx.made_mask,
                        );
                        // BNT-076: bind ExpandedCs's own RPO `user_data` layout (not CornerVs's
                        // `Pass A -> Pass B` order, which differs under default-ON `LARP_USER_DATA_DENSE`).
                        for u in &pipe.cs_user_data {
                            let val = match u.root {
                                RootType::Constants => match self.graphics.get(usize::from(u.slot)) {
                                    Some(Root::Constants) => rc
                                        .get(usize::from(u.slot))
                                        .and_then(|c| c.as_slice().get(u.dword as usize))
                                        .copied()
                                        .unwrap_or(0),
                                    _ => 0,
                                },
                                RootType::Table => {
                                    let s = u.slot as usize;
                                    if s < MADE_INLINE_SLOTS && (stage_made_mask & (1u64 << s)) != 0 {
                                        // SAFETY: bit set after init of `made_offsets[s]`.
                                        unsafe { bctx.made_offsets[s].assume_init() }
                                    } else if s < 64 && (stage_made_mask & (1u64 << s)) != 0 {
                                        find_made_offset(&self.scratch.made, u.slot).unwrap_or_else(|| {
                                            self.user_value(false, u.slot, RootType::Table, u.dword)
                                        })
                                    } else {
                                        self.user_value(false, u.slot, RootType::Table, u.dword)
                                    }
                                }
                                RootType::Other(
                                    larp_shader::emit::USER_ZERO | larp_shader::emit::USER_GROUP_BASE,
                                ) => 0,
                                RootType::Other(larp_shader::emit::USER_VIEW_BIAS) => {
                                    view_bias(&self.graphics, &self.upload_blocks, u.slot, &mut self.memo)
                                }
                                RootType::Other(kind) => {
                                    self.host_word(false, kind, u.slot, u.dword, memory.as_ref())
                                }
                                _ => self.user_value(false, u.slot, u.root, u.dword),
                            };
                            if let Some(dst) = vals.get_mut(u.index as usize) {
                                *dst = val;
                            }
                        }
                        // SAFETY: open list with `pipe.cs_root` bound (`dispatch_expanded_mesh*_with_epoch`).
                        unsafe { self.sent.constants(list, true, param, &vals) };
                    }
                    for &(slot, param) in &stage.root_cbvs {
                        let gpu = if larp_shader::emit::is_direct_constant_slot(slot) {
                            find_direct_constant(plan, slot)
                                .and_then(|&d| self.direct_constants(list, false, d, true))
                                .filter(|g| g % 256 == 0)
                                .or_else(crate::shadow::zeros)
                        } else if let Some(&Root::View(addr, sz)) =
                            self.graphics.get(usize::from(slot))
                        {
                            self.upload_view(list, addr)
                                .map(|(_, _, g, _)| g)
                                .filter(|g| g % 256 == 0)
                                .or_else(|| root_view(list, &mut self.memo, addr, sz))
                                .or_else(crate::shadow::zeros)
                        } else {
                            crate::shadow::zeros()
                        };
                        let Some(gpu) = gpu else {
                            return false;
                        };
                        // SAFETY: open list with `pipe.cs_root` bound; live 256B-aligned CBV VA.
                        unsafe { self.sent.set(list, true, param, Arg::Cbv, gpu) };
                    }
                    if let Some(param) = stage.tables_param
                        && let Some((arg, handle)) = list_view
                    {
                        // SAFETY: open list with `pipe.cs_root` bound; live descriptor handle / SRV VA.
                        match arg {
                            Arg::Table => unsafe { self.sent.set_table(list, true, param, handle) },
                            Arg::Srv => unsafe { self.sent.set_srv(list, true, param, handle) },
                            _ => {}
                        }
                    }
                    if let Some(param) = stage.heap_views_param {
                        let Some(start) = self.view_heap_start() else {
                            once!("view heap: a shader reads raw buffer views through one that is not set");
                            return false;
                        };
                        // SAFETY: open list with `pipe.cs_root` bound; table starts at slot 0 of the bound view heap.
                        unsafe { self.sent.set_table(list, true, param, start) };
                    }
                    if let Some(param) = stage.strides_param {
                        let Some(gpu) = self
                            .heap_buffers(list)
                            .or_else(crate::shadow::heap_table_zeros)
                        else {
                            return false;
                        };
                        // SAFETY: open list with `pipe.cs_root` bound; live SRV VA.
                        unsafe { self.sent.set_srv(list, true, param, gpu) };
                    }
                    if let Some(param) = stage.shifts_param {
                        let Some(gpu) = self
                            .view_shifts(list)
                            .or_else(crate::shadow::heap_table_zeros)
                        else {
                            return false;
                        };
                        // SAFETY: open list with `pipe.cs_root` bound; live SRV VA.
                        unsafe { self.sent.set_srv(list, true, param, gpu) };
                    }
                    for &(slot, param) in &stage.root_srvs {
                        let gpu = if larp_shader::emit::is_direct_constant_slot(slot) {
                            find_direct_constant(plan, slot)
                                .and_then(|&d| self.direct_constants(list, false, d, false))
                                .or_else(crate::shadow::zeros)
                        } else if slot == larp_shader::emit::SLOT_MEMORY {
                            memory.as_ref().map(|m| m.directory).or_else(crate::shadow::zeros)
                        } else if let Some(&Root::View(addr, sz)) =
                            self.graphics.get(usize::from(slot))
                        {
                            let is_biased =
                                pipe.cs_biased[usize::from(slot / 64)] & (1 << (slot % 64)) != 0;
                            self.root_srv(list, addr, sz, is_biased)
                                .or_else(crate::shadow::zeros)
                        } else {
                            crate::shadow::zeros()
                        };
                        let Some(gpu) = gpu else {
                            return false;
                        };
                        // SAFETY: open list with `pipe.cs_root` bound; live SRV VA.
                        unsafe { self.sent.set_srv(list, true, param, gpu) };
                    }
                    for &(slot, param) in &stage.root_uavs {
                        if slot == larp_shader::emit::SLOT_FAULTS {
                            if let Some(ref m) = memory {
                                // SAFETY: open list with `pipe.cs_root` bound; live faults UAV VA.
                                unsafe { self.sent.set(list, true, param, Arg::Uav, m.faults) };
                            }
                            continue;
                        }
                        let addr = match self.graphics.get(usize::from(slot)) {
                            Some(&Root::View(a, _)) => Some(a),
                            _ => None,
                        };
                        if !self.root_uav(list, addr, param, true, writes) {
                            return false;
                        }
                    }
                    // Rebind any `DATA_STATIC_WHILE_SET_AT_EXECUTE` compute root slots if
                    // `root_uav` / `refresh` / `upload_view` emitted a writable barrier above.
                    self.sent.sync_cbvs(list, true);
                    if direct_sm66_on {
                        if matches!(sm66_action, Sm66TableBindAction::SkipDirect) {
                            note_sm66_draw_cold(true);
                        } else if matches!(sm66_action, Sm66TableBindAction::FallbackLegacy) {
                            note_sm66_draw_cold(false);
                        }
                    }
                    true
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

    /// Captures the two hair colour LUT textures bound by `CS_ResolveToGBufferTiled_0..7` (#4932).
    #[inline]
    fn note_hair_tables_if_resolve(&self, p: &HostPipeline) {
        if let Some(stage) = p.stages.first()
            && crate::hairtables::resolves(&stage.shader.hash)
            && let Some(&Root::Table(first)) = self.roots_ref(true).first()
        {
            crate::hairtables::note_with(|| {
                crate::hairtables::VIEWS_AT.map(|at| {
                    let handle = first.checked_add(at)?;
                    self.heap_of(handle)?;
                    crate::descriptor::view(handle)
                })
            });
        }
    }

    /// After an indirect dispatch of a water ray prepass: forwards its surface & depth to `rr::water`.
    fn keep_rr_water(&mut self, list: &HostList, p: &HostPipeline) {
        if let Some(stage) = p.stages.first()
            && matches!(stage.shader.hash.as_str(), "049459e0c78e0d50" | "11276d0c8bbe180a")
            && crate::rr::wants_water()
            && let Some(bound) = self.rr_water_bound()
            && crate::rr::water::keep(list, bound, crate::queue::presented() + 1)
        {
            self.after_foreign(list);
        }
    }

    /// Reads the water surface (dword 72) and depth (dword 24) SRVs from compute table 1.
    fn rr_water_bound(&self) -> Option<crate::rr::water::Bound> {
        let Some(&Root::Table(table)) = self.roots_ref(true).get(1) else {
            return None;
        };
        let read = |offset: u64| match crate::descriptor::view(table.checked_add(offset.checked_mul(4)?)?)? {
            View::Shader(r, None) => Some(r),
            View::Shader(r, Some(d))
                if d[1] == D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32 && d[4] == 0 && d[6] == 0 =>
            {
                Some(r)
            }
            _ => None,
        };
        Some(crate::rr::water::Bound {
            surface: read(72)?,
            depth: read(24)?,
        })
    }

    #[cold]
    fn raw_watched(list: &HostList, p: &HostPipeline) {
        if let Some(program) = p
            .raw_program()
            .filter(|&program| crate::rrraw::state::watched(program))
        {
            crate::rrraw::state::filter_ran(list, program);
        }
    }

    fn raw_title_views<'a>(
        &'a self,
        compute: bool,
        p: &'a HostPipeline,
    ) -> impl Iterator<Item = View> + 'a {
        p.stages
            .iter()
            .flat_map(|stage| &stage.translated().used)
            .filter(|used| {
                used.root == RootType::Table
                    && matches!(used.kind, ResourceType::Srv | ResourceType::Uav)
            })
            .filter_map(move |used| {
                self.raw_title_view(
                    compute,
                    usize::from(used.slot),
                    u64::from(used.table_offset_dwords),
                )
            })
    }

    fn raw_title_view(&self, compute: bool, slot: usize, dwords: u64) -> Option<View> {
        let &Root::Table(base) = self.roots_ref(compute).get(slot)? else {
            return None;
        };
        let handle = base.checked_add(dwords.checked_mul(4)?)?;
        self.heap_of(handle)?;
        let view = crate::descriptor::view(handle)?;
        Some(crate::descriptor::host::placed_texture(&view).unwrap_or(view))
    }

    #[cold]
    fn raw_bind_token(&mut self, p: &HostPipeline) -> crate::rrraw::state::Token {
        use crate::rrraw::state::{self, Token};
        let Some(program) = p
            .raw_program()
            .filter(|&program| state::role_of(program).is_some())
        else {
            self.raw_binding = None;
            return Token::STOCK;
        };
        let boot = state::boot_frame();
        let token = if state::program_bit(program) == 0 {
            Token::STOCK
        } else {
            boot.map_or_else(
                || {
                    crate::rrraw::bind_token(program, &|slot, dwords| {
                        self.raw_title_view(true, slot, dwords)
                    })
                },
                |frame| frame.token,
            )
        };
        if let Some(raw) = &p.raw
            && program == state::CULL
            && let Some(keep) = state::keep_asked()
        {
            let bytes = p.stages[0].shader.container();
            raw.make(&p.stages[0], &p.root, &bytes, keep);
        }
        self.raw_binding = Some(Box::new((token, boot)));
        token
    }

    #[cold]
    fn raw_dispatched(&mut self, list: &HostList, p: &HostPipeline) {
        let (Some(program), Some(binding)) = (p.raw_program(), self.raw_binding.take()) else {
            return;
        };
        let (token, boot) = *binding;
        if crate::rrraw::state::program_bit(program) != 0 {
            p.raw_executed(list, program, token, boot, self.host_pipeline);
        }
        let foreign = crate::rrraw::behind_program(self.raw_title_views(true, p), || {
            crate::rrraw::dispatched(
                list,
                program,
                &|slot, dwords| self.raw_title_view(true, slot, dwords),
                boot,
            )
        });
        if foreign {
            self.after_foreign(list);
        }
    }

    #[cold]
    fn raw_trace_drawn(&self, list: &HostList) {
        let Some(p) = crate::pipeline::peek_host_pipeline(self.pipeline as This) else {
            return;
        };
        if crate::rrraw::trace_stages(p.raw_programs()) {
            let viewport = self
                .viewports
                .first()
                .map(|v| [v.TopLeftX, v.TopLeftY, v.Width, v.Height]);
            crate::rrraw::behind_program(self.raw_title_views(false, p), || {
                crate::rrraw::trace_drawn(list, viewport, &|slot, dwords| {
                    self.raw_title_view(false, slot, dwords)
                });
            });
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

    /// Pure filter for whether a table entry should run `host.mirror()` +
    /// `readable()` during table prep (`BNT-105` H1).
    #[inline(always)]
    const fn should_prepare_table_entry(
        is_sampler: bool,
        past_host: bool,
        include_views: bool,
    ) -> bool {
        !past_host && (include_views || is_sampler)
    }

    /// Derives the `ResourceType` of a dynamically indexed view record when
    /// `TablePlan::named` does not record a static entry kind.
    #[inline(always)]
    fn resource_type_of_view(view: &View) -> ResourceType {
        match view {
            View::Constant(..) => ResourceType::Cbv,
            View::Unordered(..) | View::Placed(true, ..) => ResourceType::Uav,
            View::Shader(..) | View::Placed(false, ..) => ResourceType::Srv,
            View::Sampler(..) | View::ConsoleSampler(..) => ResourceType::Sampler,
        }
    }

    /// Mirrors a single title descriptor slot (if needed) and runs `readable()`
    /// for barriers, UAV barriers, shadow refresh/upload, and `fed_held_list`
    /// pinning without allocating or populating `SLOT_TABLES` (`t252`).
    #[inline]
    fn direct_table_handle(
        &mut self,
        list: &HostList,
        handle: u64,
        kind: ResourceType,
        stores: bool,
        _slot: u8,
        _table_offset_dwords: u32,
    ) {
        let Some(heap) = self.heap_of(handle) else {
            return;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        if !Self::should_prepare_table_entry(heap.samplers(), index >= host.count(), true) {
            return;
        }
        #[cfg(feature = "diagnostics")]
        crate::nullviews::clear();
        if let Some(view) = host.mirror(index, handle, true) {
            #[cfg(feature = "diagnostics")]
            {
                let now = crate::nullviews::last();
                let why = if now != 0 { now } else { host.null_why(index) };
                crate::nullviews::note(why, _slot, _table_offset_dwords, &view);
            }
            readable(
                list,
                kind,
                &view,
                None,
                stores,
                &mut self.cast_use_dirty,
                &mut self.cast_use,
                &mut self.fed_held_list,
            );
            if kind == ResourceType::Uav {
                self.seen.textures_now(list);
            }
            #[cfg(feature = "diagnostics")]
            if crate::descriptor::host::is_texture_view(&view) {
                crate::texlevels::bind(std::ptr::from_ref(list) as usize, handle);
            }
        }
    }

    /// For a `SkipDirect` SM 6.6 stage bind (`BNT-105` H1): skips `SLOT_TABLES`
    /// (`t252`) list construction while preserving `host.mirror()`, `readable()`
    /// state transitions / UAV barriers, and `fed_held_list` pinning for ALL
    /// referenced sampler and CBV/SRV/UAV table entries (static and root-indexed).
    #[cold]
    #[inline(never)]
    fn direct_tables(
        &mut self,
        list: &HostList,
        plan: &crate::pipeline::host::Plan,
        compute: bool,
        stores: bool,
    ) {
        #[cfg(feature = "diagnostics")]
        let _whole = {
            use crate::descriptor::host::drawstat;
            drawstat::span(drawstat::TABLES, drawstat::TABLES_T)
        };
        {
            let _scope = crate::descriptor::indirection::DirectTableAllocScope::enter(false);
            for u in &plan.table_used {
                let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                    continue;
                };
                let handle = table + u64::from(u.table_offset_dwords) * 4;
                self.direct_table_handle(list, handle, u.kind, stores, u.slot, u.table_offset_dwords);
            }
        }
        {
            let _scope = crate::descriptor::indirection::DirectTableAllocScope::enter(true);
            for table_plan in &plan.tables {
                if table_plan.indexed.is_empty() {
                    continue;
                }
                let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(table_plan.slot)) else {
                    continue;
                };
                for index in &table_plan.indexed {
                    let entry = self.indexed_entry(compute, index);
                    if entry >= LIST_MOST {
                        continue;
                    }
                    if matches!(table_plan.named.get(entry as usize), Some(Some(_))) {
                        continue;
                    }
                    let handle = table + u64::from(entry) * 32;
                    let Some(view) = crate::descriptor::view(handle) else {
                        continue;
                    };
                    let kind = Self::resource_type_of_view(&view);
                    self.direct_table_handle(list, handle, kind, stores, table_plan.slot, entry * 8);
                }
            }
        }
    }

    /// For a stage that reads no table through lists: the host slots of
    /// the entries `used` names in sampler tables, made from the title's
    /// records. (The translator reads every view descriptor of a table
    /// through the stage's lists; such a stage reads samplers alone through
    /// its tables.)
    #[cold]
    #[inline(never)]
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
            let is_sampler = self.heap_of(table).is_some_and(|h| h.samplers());
            if Self::should_prepare_table_entry(is_sampler, self.past_host(u, compute), false) {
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
    ///
    /// Finds the single 16-byte raw `R32_TYPELESS` buffer UAV referenced by exposure
    /// measure shader `3fe821a8916a4564` across its descriptor tables (`BNT-121`).
    /// Fails closed (returns `None`) if 0 or >1 matching UAVs are found.
    #[cold]
    #[inline(never)]
    fn stage_lists_exposure_target_cold(
        &self,
        tables: &[crate::pipeline::host::TablePlan],
        compute: bool,
    ) -> Option<(u8, u32, u64)> {
        let roots = self.roots_ref(compute);
        let mut found: Option<(u8, u32, u64)> = None;
        let mut matches = 0usize;
        let mut seen_entries = Vec::<u32>::new();
        let mut picks = Vec::<u32>::new();
        for table_plan in tables {
            let Some(&Root::Table(table)) = roots.get(usize::from(table_plan.slot)) else {
                continue;
            };
            seen_entries.clear();
            for u in &table_plan.used {
                if u.kind == ResourceType::Uav && u.table_offset_dwords % 8 == 0 {
                    let entry = u.table_offset_dwords / 8;
                    if entry < LIST_MOST && !seen_entries.contains(&entry) {
                        seen_entries.push(entry);
                    }
                }
            }
            if !table_plan.indexed.is_empty() {
                self.stage_lists_select_picks(compute, table_plan, &mut picks);
                for &entry in &picks {
                    let ok_kind = table_plan
                        .named
                        .get(entry as usize)
                        .copied()
                        .flatten()
                        .is_none_or(|k| k == ResourceType::Uav);
                    if ok_kind && entry < LIST_MOST && !seen_entries.contains(&entry) {
                        seen_entries.push(entry);
                    }
                }
            }
            for &entry in &seen_entries {
                if let Some(view) = crate::descriptor::view(table + u64::from(entry) * 32)
                    && let Some(slot_va) = exposure_measure_uav_va(&view)
                {
                    matches += 1;
                    if matches == 1 {
                        found = Some((table_plan.slot, entry, slot_va));
                    } else {
                        once!(
                            matches,
                            tables = tables.len(),
                            "exposure measure 3fe821a8916a4564: >1 raw 16 B UAVs found in descriptor tables; failing closed (BNT-121)"
                        );
                        return None;
                    }
                }
            }
        }
        if matches == 0 {
            static LOGGED_NONE: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !LOGGED_NONE.swap(true, std::sync::atomic::Ordering::Relaxed) {
                let mut diag = String::new();
                for table_plan in tables {
                    if let Some(&Root::Table(table)) = roots.get(usize::from(table_plan.slot)) {
                        for u in &table_plan.used {
                            if u.kind == ResourceType::Uav {
                                let entry = u.table_offset_dwords / 8;
                                let desc = match crate::descriptor::view(table + u64::from(entry) * 32) {
                                    Some(v @ View::Unordered(_, _, Some(d))) => format!(
                                        "Uav(e={entry},fmt={},dim={},st={},fl={},rng={:?})",
                                        crate::resource::pc_format(d[0]),
                                        d[1],
                                        d[5],
                                        d[8],
                                        crate::descriptor::host::buffer_range(&v)
                                    ),
                                    Some(v @ View::Placed(true, r, d)) => format!(
                                        "PlacedUav(e={entry},r0={},fmt={},dim={},st={},fl={},rng={:?})",
                                        r[0],
                                        crate::resource::pc_format(d[0]),
                                        d[1],
                                        d[5],
                                        d[8],
                                        crate::descriptor::host::buffer_range(&v)
                                    ),
                                    Some(other) => format!("Other(e={entry},disc={:?})", std::mem::discriminant(&other)),
                                    None => format!("None(e={entry})"),
                                };
                                if !diag.is_empty() {
                                    diag.push_str("; ");
                                }
                                diag.push_str(&desc);
                            }
                        }
                    }
                }
                tracing::info!(
                    tables = tables.len(),
                    uav_diag = %diag,
                    "exposure measure 3fe821a8916a4564: 0 raw 16 B UAVs found in descriptor tables; failing closed (BNT-121)"
                );
            }
            return None;
        }
        found
    }

    #[cold]
    #[inline(never)]
    fn stage_lists_probe_cold(&self, t: &crate::pipeline::Translated) -> Option<((usize, u32), u8)> {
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
    }

    #[cold]
    #[inline(never)]
    fn new_built_cold() -> Box<Built> {
        Box::default()
    }

    fn table_lists(
        &mut self,
        call: &StageListsCall<'_>,
        bctx: &mut BindCtx,
    ) -> Option<(Arg, u64)> {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        #[cfg(feature = "diagnostics")]
        let _whole = (drawstat::span(drawstat::TABLES, drawstat::TABLES_T), drawstat::span(drawstat::LIST_BINDS, drawstat::LIST_T));
        let mut ls_opt: Option<Box<ListScratch>> = None;
        let handle = self.stage_lists(call, bctx, &mut ls_opt);
        if let Some(ls) = ls_opt {
            self.scratch.lists = Some(ls);
            self.scratch.lists_dirty = true;
        }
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
            exposure_entry,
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
            half_twins_into(heap, self.live.as_live(), table, &table_plan.half_dwords, twins);
        }
        let built = self.built_ref(compute, at);
        let len = built.word_len;
        let exposure_redirect = exposure_entry.and_then(|(entry, slot_va)| {
            if (entry as usize) >= len.max(reach as usize) {
                return None;
            }
            let to = crate::host::presentq::tail_overlap();
            if to.has_pending_exposure_copy() {
                return None;
            }
            matches!(
                to.plan_exposure_write(slot_va),
                larp_rendergraph::overlap::ExposureWritePlan::RedirectToOwned { .. }
            )
            .then_some((entry, slot_va))
        });
        let bytes_len = built.bytes.len();
        // The entries named by their bytes' place that the stage reads
        // and whose word its program takes as a slot alone
        // (`slot_views`): each with the class the layout names it as.
        viewed.clear();
        let mut viewed_mask = 0u64;
        if needs_slot_views
            && built.has_bytes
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
                        let raw = built.records.get(entry_idx).map_or(NO_RECORD, |r| r.0);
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
        let passed_over = self.no_old_shadows && compute && slot == crate::oldshadows::TABLE;
        if !passed_over && !needs_strip && twins.is_empty() && viewed.is_empty() && reach as usize <= len && frame_word.is_none() && exposure_redirect.is_none() {
            let c = built.chunk;
            if chunk_state.0 == 0 {
                chunk_state.0 = c;
            } else if c != chunk_state.0 {
                chunk_state.1 = false;
            }
            starts.push(Placed { slot, source: Source::table(at), len: len as u32, chunk: c, offset: built.offset });
        } else if !passed_over
            && twins.is_empty()
            && frame_word.is_none()
            && exposure_redirect.is_none()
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
            starts.push(Placed { slot, source: Source::slot_table(at), len: len as u32, chunk: c, offset: built.slot_offset });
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
                tablefill_add(crate::tablefill::N::ByteViewsEvery, viewed.len() as u64);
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
            let had_exposure_redirect = exposure_redirect.is_some();
            if let Some((entry, slot_va)) = exposure_redirect {
                let to = crate::host::presentq::tail_overlap();
                let mut redirected = false;
                if (entry as usize) < words.len() - start
                    && let Some(host_ctx) = crate::host::host()
                    && let Some(owned) = to.get_or_create_owned_exposure_buffer(&host_ctx.device)
                    && let Some(index) = self.single(heap_key, host)
                {
                    host.set_shift(index, 0);
                    crate::copyback::exposure::write_owned_exposure_uav(
                        &host_ctx.device,
                        owned,
                        host.cpu(index),
                    );
                    let _ = patch_own_table_word(
                        &mut words[start..],
                        entry as usize,
                        index,
                        strip_packed,
                        |idx| pack_table_word(host, idx, pack_t252),
                    );
                    let prod_q = if list.is_compute_list() {
                        crate::queues::COMPUTE
                    } else {
                        crate::queues::GRAPHICS
                    };
                    to.record_exposure_redirect(list, prod_q, slot_va);
                    redirected = true;
                }
                if !redirected {
                    to.revert_exposure_redirect(slot_va);
                }
            }
            if passed_over {
                apply_old_shadows_null_srvs(&mut words[start..], host.title_null());
            }
            if !passed_over && !had_frame_word && !had_exposure_redirect && twins.is_empty() && (needs_strip || !viewed.is_empty()) && reach as usize <= len && (viewed.is_empty() || bytes_len <= 64) {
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
                starts.push(Placed { slot, source: Source::slot_table(at), len: len as u32, chunk, offset });
            } else {
                chunk_state.1 = false;
                starts.push(Placed {
                    slot,
                    source: Source::Own(start as u32),
                    len: (words.len() - start) as u32,
                    chunk: 0,
                    offset: 0,
                });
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
                    (p.chunk, p.offset) = (chunk, offset + u64::from(start) * 4);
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
            let away: usize = starts.iter().filter(|p| p.chunk != target).map(|p| p.len as usize).sum();
            if away == 0 {
                break;
            }
            let (chunk, offset, to, ring_quad) = self.place(list, heap_key, host, away)?;
            let mut at = 0;
            for p in starts.iter_mut().filter(|p| p.chunk != target) {
                let p_len = p.len as usize;
                {
                    let from: &[u32] = match p.source {
                        Source::TableSlot(s) => self.built_ref(compute, At::Slot(s)).word_slice(),
                        Source::TablePersistent(id) => self.built_ref(compute, At::Persistent(id)).word_slice(),
                        Source::SlotTableSlot(s) => &self.built_ref(compute, At::Slot(s)).slot_words,
                        Source::SlotTablePersistent(id) => &self.built_ref(compute, At::Persistent(id)).slot_words,
                        Source::Own(start) => &words[start as usize..start as usize + p_len],
                    };
                    // SAFETY: room for `away` words at `to`, of the list's
                    // scratch memory, which nothing else writes; `at` and
                    // the list's length are within it.
                    unsafe { copy_u32_seq_inline(from.as_ptr(), to.add(at), p_len) };
                }
                (p.chunk, p.offset) = (chunk, offset + at as u64 * 4);
                match p.source {
                    Source::TableSlot(s) => {
                        let built = self.built_existing_mut(compute, At::Slot(s));
                        (built.chunk, built.offset, built.ring_quad_abs) = (p.chunk, p.offset, ring_quad);
                        tablefill_add(crate::tablefill::N::Copied, 1);
                    }
                    Source::TablePersistent(id) => {
                        let built = self.built_existing_mut(compute, At::Persistent(id));
                        (built.chunk, built.offset, built.ring_quad_abs) = (p.chunk, p.offset, ring_quad);
                        tablefill_add(crate::tablefill::N::Copied, 1);
                    }
                    Source::SlotTableSlot(s) => {
                        let built = self.built_existing_mut(compute, At::Slot(s));
                        (built.slot_chunk, built.slot_offset) = (p.chunk, p.offset);
                        tablefill_add(crate::tablefill::N::Copied, 1);
                    }
                    Source::SlotTablePersistent(id) => {
                        let built = self.built_existing_mut(compute, At::Persistent(id));
                        (built.slot_chunk, built.slot_offset) = (p.chunk, p.offset);
                        tablefill_add(crate::tablefill::N::Copied, 1);
                    }
                    Source::Own(_) => {}
                }
                at += p_len;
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
            Source::TableSlot(s) => self.built_ref(compute, At::Slot(s)).word_slice(),
            Source::TablePersistent(id) => self.built_ref(compute, At::Persistent(id)).word_slice(),
            Source::SlotTableSlot(s) => &self.built_ref(compute, At::Slot(s)).slot_words,
            Source::SlotTablePersistent(id) => &self.built_ref(compute, At::Persistent(id)).slot_words,
            Source::Own(start) => &words[start as usize..start as usize + p.len as usize],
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

    #[cold]
    #[inline(never)]
    fn resolve_list_view_cold(
        &mut self,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        target: usize,
    ) -> Option<ListView> {
        if target != 0 && target == crate::descriptor::indirection::slot_table_ring_chunk() {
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
        }
    }

    #[inline(never)]
    fn stage_lists_stand_miss(
        &mut self,
        req: &StageListsStandReq<'_>,
        stage_ctx_cache: &mut Option<crate::descriptor::stage::StageLookupCtx>,
        dir_pin: &mut Option<crate::shadow::DirPin>,
    ) -> Option<(bool, Option<Placed>)> {
        match req.at {
            At::Slot(s) => self.stage_table_hits[usize::from(req.compute)].invalidate_slot(s),
            At::Persistent(_) => {
                self.stage_table_hits[0].invalidate_all();
                self.stage_table_hits[1].invalidate_all();
            }
        }
        ensure_dir_pin(dir_pin);
        let BoundLists { heap, host, heap_key, staged_here } = req.bl;
        let lent = self.lent.take().unwrap_or_else(Self::new_built_cold);
        let built_slot: *mut Box<Built> = self.built_mut(req.compute, req.at);
        // SAFETY: `self.stand` never resizes or mutates `self.table_slots` or
        // `self.persistent.slots`, and never accesses `built_slot` while `lent`
        // stands in its place until swap-back below.
        let mut built = unsafe { std::mem::replace(&mut *built_slot, lent) };
        let (stand_reads, stand_stores) = if let Some(shared) = req.shared_reads.iter().find(|r| r.slot == req.slot) {
            (Reads { bits: &shared.named_bits, picks: req.reads.picks }, req.stores || shared.any_stores)
        } else {
            (req.reads, req.stores)
        };
        let stood = self.stand(
            req.list,
            host,
            heap,
            heap_key,
            staged_here,
            (req.table, req.first, req.described, req.writes),
            req.now,
            (req.pack_t252, req.now_shift_epoch),
            stand_reads,
            stand_stores,
            &mut built,
            stage_ctx_cache,
        );
        let stood_placed = if stood.is_some()
            && !req.has_probe_target
            && !(req.strip_packed && built.has_packed_shift)
            && (!req.needs_slot_views
                || !built.has_bytes
                || bytes_disjoint_from_slot_views(&built, req.table_plan, req.reads))
            && req.table_plan.half_dwords.is_empty()
            && req.reach as usize <= built.word_len
        {
            Some(Placed {
                slot: req.slot,
                source: Source::table(req.at),
                len: built.word_len as u32,
                chunk: built.chunk,
                offset: built.offset,
            })
        } else {
            None
        };
        // SAFETY: `built_slot` still uniquely points to the `lent` placeholder.
        self.lent = Some(unsafe { std::mem::replace(&mut *built_slot, built) });
        Some((stood?, stood_placed))
    }

    /// Checks staging-domain and count-based invalidation for a standing `Built`.
    /// When both `lasts_mask` and `stage_domains` are `0` (all entries are
    /// `Lasts::List` with no staged domain), skips touching CL2 `b.counts` and
    /// `now` completely.
    #[cfg(any(not(feature = "diagnostics"), test))]
    #[inline(always)]
    fn standing_invalidation_fresh(b: &Built, now: &Counts) -> bool {
        let lm = b.lasts_mask;
        let sd = b.stage_domains;
        if (lm | sd) == 0 {
            return true;
        }
        if sd != 0 && b.moved_stale(now.moved) {
            return false;
        }
        if lm == 0 {
            return true;
        }
        ((lm & LASTS_MASK_COUNTS) == 0
            || (b.counts.buffers == now.buffers && b.counts.textures == now.textures))
            && ((lm & LASTS_MASK_OPENING) == 0 || b.counts.objects == now.objects)
    }

    /// Returns whether `StageTableHitCache` remains live after
    /// `stage_lists_stand_miss` resolves a `StandMiss`.
    /// Transient slot misses only clear that slot when `stand()` did not touch
    /// counts/epochs; persistent misses or `touched == true` require disabling
    /// further hit-cache lookups for the remainder of the draw.
    #[cfg(any(not(feature = "diagnostics"), test))]
    #[inline(always)]
    fn stage_lists_post_stand_miss_cache_live(at: At, touched: bool) -> bool {
        matches!(at, At::Slot(_)) && !touched
    }

    #[inline(never)]
    fn stage_lists(
        &mut self,
        call: &StageListsCall<'_>,
        bctx: &mut BindCtx,
        ls_opt: &mut Option<Box<ListScratch>>,
    ) -> Option<(Arg, u64)> {
        const INLINE_STARTS_MAX: usize = 8;
        #[cold]
        #[inline(never)]
        fn ensure_ls<'a>(
            slot: &mut Option<Box<ListScratch>>,
            ls_opt: &'a mut Option<Box<ListScratch>>,
            inline_buf: &[std::mem::MaybeUninit<Placed>; INLINE_STARTS_MAX],
            inline_len: &mut usize,
        ) -> &'a mut ListScratch {
            let ls = ls_opt.get_or_insert_with(|| {
                let mut ls = slot.take().unwrap_or_default();
                ls.words.clear();
                ls.starts.clear();
                ls
            });
            let n = *inline_len;
            if n != 0 {
                // SAFETY: `inline_buf[..n]` was initialized before incrementing `*inline_len`
                // and `n <= INLINE_STARTS_MAX`.
                let src = inline_buf.as_ptr().cast::<Placed>();
                let old = ls.starts.len();
                if ls.starts.capacity() < old + n {
                    ls.starts.reserve(n);
                }
                unsafe {
                    let dst = ls.starts.as_mut_ptr().add(old);
                    for i in 0..n {
                        dst.add(i).write(src.add(i).read());
                    }
                    ls.starts.set_len(old + n);
                }
                *inline_len = 0;
            }
            ls
        }
        #[inline(always)]
        fn push_start(
            slot: &mut Option<Box<ListScratch>>,
            ls_opt: &mut Option<Box<ListScratch>>,
            inline_buf: &mut [std::mem::MaybeUninit<Placed>; INLINE_STARTS_MAX],
            inline_len: &mut usize,
            placed: Placed,
        ) {
            if let Some(ls) = ls_opt.as_deref_mut() {
                ls.starts.push(placed);
            } else if *inline_len < INLINE_STARTS_MAX {
                inline_buf[*inline_len].write(placed);
                *inline_len += 1;
            } else {
                ensure_ls(slot, ls_opt, inline_buf, inline_len).starts.push(placed);
            }
        }
        #[inline(always)]
        fn write_made_inline(
            made_offsets: &mut [std::mem::MaybeUninit<u32>; MADE_INLINE_SLOTS],
            made_mask: &mut u64,
            scratch_made: &mut Vec<(u8, u32)>,
            slot: u8,
            off: u32,
        ) {
            let s = slot as usize;
            if s < MADE_INLINE_SLOTS {
                made_offsets[s].write(off);
                *made_mask |= 1u64 << slot;
            } else {
                scratch_made.push((slot, off));
                if s < 64 {
                    *made_mask |= 1u64 << slot;
                }
            }
        }
        let mut starts_buf = [const { std::mem::MaybeUninit::<Placed>::uninit() }; INLINE_STARTS_MAX];
        let mut starts_len = 0usize;
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        let &StageListsCall { list, bl, t, plan, fixed_list, shared_reads, compute, stores, exposure_measure } = call;
        let BoundLists { heap, host, heap_key, staged_here: _ } = bl;
        let c = usize::from(compute);
        let slot_gen = self.slot_table_gen;
        let strip_packed = !t.host.packed_t252;
        let dirty_ring = host.dirty_ring();
        let pack_t252 = bctx.pack_t252;
        let tables = &plan.tables;
        if let Some(tp0) = tables.first() {
            prefetch_t0(tp0 as *const crate::pipeline::host::TablePlan);
            if let Some(s0) = self.table_slots[c].get(usize::from(tp0.slot)) {
                prefetch_t0(s0 as *const SlotTable);
            }
        }
        if let Some(tp1) = tables.get(1) {
            prefetch_t0(tp1 as *const crate::pipeline::host::TablePlan);
            if let Some(s1) = self.table_slots[c].get(usize::from(tp1.slot)) {
                prefetch_t0(s1 as *const SlotTable);
            }
        }
        let list_id = list.id();
        let live_serial = self.live.serial();
        // The counts the lists stand under, before any record's slot is
        // loaded: reused across stages of one `State::bind` unless a stage
        // calls `stand()` (which may refresh buffers/textures).
        if bctx.stage_counts.is_none() {
            let moved = crate::descriptor::stage::moved_domains();
            self.seen.refreshes_now(list);
            self.seen.textures_now(list);
            self.seen.objects_now();
            bctx.stage_counts = Some(Counts {
                moved,
                buffers: self.seen.buffers_emptied,
                textures: self.seen.textures_emptied,
                objects: self.seen.objects_emptied,
            });
        }
        // Borrow `&Counts` directly from `bctx.stage_counts` across the table loop
        // instead of copying 48B `Counts` onto the stack with cache-line-splitting loads.
        let now: &Counts = bctx.stage_counts.as_ref().unwrap();
        let mut stage_touched = false;
        if !t.host.half_views.is_empty() {
            crate::halves::add(crate::halves::N::Binds, 1);
        }
        // W8C-3 (`LARP_PROBE_FRAME_WORD`): zero-cost when off (1 OnceLock load).
        let probe = if compute && crate::frameword::on() {
            self.stage_lists_probe_cold(t)
        } else {
            None
        };
        // BNT-121: locate the single 16 B raw exposure measure UAV once per eligible dispatch.
        let exposure_target = if exposure_measure {
            self.stage_lists_exposure_target_cold(tables, compute)
        } else {
            None
        };
        let mut first_chunk: usize = 0;
        let mut all_same_chunk = true;
        let mut now_shift_epoch = if pack_t252 {
            get_shift_epoch(&mut bctx.cached_shift_epoch, host)
        } else {
            0
        };
        let mut shift_epoch_dirty = false;
        let mirror_epoch = dirty_ring.epoch();
        let mut made_inline_all = fixed_list.is_none();
        let mut made_dirty = false;
        #[cfg_attr(feature = "diagnostics", allow(unused_mut))]
        let mut tp_idx = 0usize;
        #[cfg_attr(feature = "diagnostics", allow(unused_mut))]
        let mut fast_hits = 0u64;
        let (heap_start, heap_shift, heap_span) = heap.bounds().unwrap_or((0, 0, 0));
        #[cfg(not(feature = "diagnostics"))]
        enum FastBreak {
            None,
            Sampler,
            Undescribed { slot: u8, table: u64 },
            NeedFullCheck { at: At, described: Described, first: u32, table: u64, writes: u64 },
            AlreadyStood {
                at: At,
                table: u64,
                has_selected: bool,
                reach: u32,
                needs_slot_views: bool,
            },
        }
        #[cfg(not(feature = "diagnostics"))]
        let mut fast_break = FastBreak::None;
        // Hoist `roots`, `table_slots`, `persistent`, `strip_packed`, `dirty_ring`,
        // `mirror_epoch`, and `heap.bounds()` across the common all-standing fast loop
        // (100% safe Rust via disjoint field borrows). When a table hits `StandMiss`,
        // resolve it via `stage_lists_stand_miss` and resume scanning `tables[tp_idx + 1..]`
        // in the hoisted fast loop instead of dropping the rest of the draw onto the slow
        // loop. Non-simple shapes, sampler fallbacks, and undescribed slots exit to the
        // slow loop at `tp_idx`.
        #[cfg(not(feature = "diagnostics"))]
        if probe.is_none() && exposure_target.is_none() {
            let table_gen = self.table_gen[c];
            let part = self.part;
            let mut cache_live = {
                let now: &Counts = bctx.stage_counts.as_ref().unwrap();
                self.stage_table_hits[c].sync_context(
                    slot_gen,
                    table_gen,
                    self.persistent.epoch,
                    part,
                    list_id,
                    live_serial,
                    heap_key,
                    pack_t252,
                    mirror_epoch,
                    now_shift_epoch,
                    now,
                )
            };
            loop {
                let mut stand_miss: Option<(At, Described, u32, u64, u64)> = None;
                {
                    let roots: &[Root] = if compute { &self.compute } else { &self.graphics };
                    let table_slots: &[SlotTable] = &self.table_slots[c];
                    let persistent = &self.persistent;
                    let hit_cache = &mut self.stage_table_hits[c];
                    let now: &Counts = bctx.stage_counts.as_ref().unwrap();
                    let scratch_lists = &mut self.scratch.lists;
                    let scratch_made = &mut self.scratch.made;
                    // Pull `Built` CL0+CL1+CL2 ahead of the current entry even when `hit_cache`
                    // is live so direct-mapped misses (and post-`StandMiss` resumes) do not stall
                    // on cold `Box<Built>` cache lines.
                    if let Some(tp0) = tables.get(tp_idx)
                        && let Some(s0) = table_slots.get(usize::from(tp0.slot))
                        && s0.state_gen == slot_gen
                    {
                        match s0.described {
                            Described::Transient(_) => prefetch_built_cl0_cl1(&s0.built),
                            Described::Persistent(i) => persistent.prefetch(i),
                            Described::None => {}
                        }
                    }
                    while tp_idx < tables.len() {
                        let table_plan = &tables[tp_idx];
                        // 2-stage lookahead: bring `TablePlan`+`SlotTable` at +2, and
                        // `Box<Built>` CL0+CL1+CL2 at +1 (whose `SlotTable` was warmed
                        // by the previous step or function entry).
                        if let Some(tp2) = tables.get(tp_idx + 2) {
                            prefetch_t0(tp2 as *const crate::pipeline::host::TablePlan);
                            if let Some(s2) = table_slots.get(usize::from(tp2.slot)) {
                                prefetch_t0(s2 as *const SlotTable);
                            }
                        }
                        if let Some(next_tp) = tables.get(tp_idx + 1)
                            && let Some(ns) = table_slots.get(usize::from(next_tp.slot))
                            && ns.state_gen == slot_gen
                        {
                            match ns.described {
                                Described::Transient(_) => prefetch_built_cl0_cl1(&ns.built),
                                Described::Persistent(i) => persistent.prefetch(i),
                                Described::None => {}
                            }
                        }
                        let slot = table_plan.slot;
                        let Some(&Root::Table(table)) = roots.get(usize::from(slot)) else {
                            tp_idx += 1;
                            continue;
                        };
                        let at_byte = table.wrapping_sub(heap_start);
                        if at_byte >= heap_span {
                            fast_break = FastBreak::Sampler;
                            break;
                        }
                        let first = (at_byte >> heap_shift) as u32;
                        if cache_live
                            && let Some((hit_at, hit)) = hit_cache.lookup(
                                slot,
                                table,
                                first,
                                mirror_epoch,
                                |base, cnt, since, now_ep| {
                                    dirty_ring.is_range_clean_at(base, cnt, since, now_ep)
                                },
                                crate::tablefill::writes,
                            )
                            && table_plan_simple_shape(table_plan, hit.word_len as usize)
                        {
                            fast_hits += 1;
                            let placed = Placed {
                                slot,
                                source: Source::table(hit_at),
                                len: hit.word_len,
                                chunk: hit.chunk,
                                offset: hit.offset,
                            };
                            if first_chunk == 0 {
                                first_chunk = placed.chunk;
                            } else if placed.chunk != first_chunk {
                                all_same_chunk = false;
                            }
                            if made_inline_all {
                                write_made_inline(
                                    &mut bctx.made_offsets,
                                    &mut bctx.made_mask,
                                    scratch_made,
                                    placed.slot,
                                    (placed.offset * 8) as u32,
                                );
                            }
                            push_start(scratch_lists, ls_opt, &mut starts_buf, &mut starts_len, placed);
                            tp_idx += 1;
                            continue;
                        }
                        let Some(slot_entry) = table_slots
                            .get(usize::from(slot))
                            .filter(|s| s.state_gen == slot_gen && s.table == table)
                        else {
                            fast_break = FastBreak::Undescribed { slot, table };
                            break;
                        };
                        let described = slot_entry.described;
                        let (at, b, writes) = match described {
                            Described::Transient(_) => (At::Slot(slot), &*slot_entry.built, 0),
                            Described::Persistent(i) => {
                                let Some(b) = persistent.get(i) else {
                                    let writes = crate::tablefill::writes(i);
                                    stand_miss = Some((At::Persistent(i), described, first, table, writes));
                                    break;
                                };
                                (At::Persistent(i), b, crate::tablefill::writes(i))
                            }
                            Described::None => {
                                fast_break = FastBreak::Undescribed { slot, table };
                                break;
                            }
                        };
                        let base_standing = b.made
                            && b.part == part
                            && b.list == list_id
                            && b.live == live_serial
                            && b.heap == heap_key
                            && b.writes == writes
                            && (!pack_t252 || !b.has_dynamic_slots || b.shift_epoch == now_shift_epoch);
                        if !base_standing {
                            stand_miss = Some((at, described, first, table, writes));
                            break;
                        }
                        // Check CL0/CL1 shape gates before touching CL2 `b.counts` in
                        // `standing_invalidation_fresh` so `NeedFullCheck` exits skip CL2.
                        let simple_shape = b.owed == 0
                            && !b.has_packed_shift
                            && !b.has_bytes
                            && table_plan_simple_shape(table_plan, b.word_len);
                        if !simple_shape {
                            fast_break = FastBreak::NeedFullCheck { at, described, first, table, writes };
                            break;
                        }
                        if !Self::standing_invalidation_fresh(b, now) {
                            stand_miss = Some((at, described, first, table, writes));
                            break;
                        }
                        let mirror_ok = match b.mirror_fresh_fast(first, mirror_epoch) {
                            Some(ok) => ok,
                            None => b.mirror_fresh_advance_slow(dirty_ring, first, mirror_epoch),
                        };
                        if !mirror_ok {
                            stand_miss = Some((at, described, first, table, writes));
                            break;
                        }
                        if hit_cache.valid {
                            hit_cache.record(
                                slot,
                                table,
                                first,
                                at,
                                writes,
                                b.word_len as u32,
                                b.chunk,
                                b.offset,
                                b.mirror_count,
                                mirror_epoch,
                            );
                        }
                        fast_hits += 1;
                        let placed = Placed {
                            slot,
                            source: Source::table(at),
                            len: b.word_len as u32,
                            chunk: b.chunk,
                            offset: b.offset,
                        };
                        if first_chunk == 0 {
                            first_chunk = placed.chunk;
                        } else if placed.chunk != first_chunk {
                            all_same_chunk = false;
                        }
                        if made_inline_all {
                            write_made_inline(
                                &mut bctx.made_offsets,
                                &mut bctx.made_mask,
                                scratch_made,
                                placed.slot,
                                (placed.offset * 8) as u32,
                            );
                        }
                        push_start(scratch_lists, ls_opt, &mut starts_buf, &mut starts_len, placed);
                        tp_idx += 1;
                    }
                }
                let Some((at, described, first, table, writes)) = stand_miss else {
                    break;
                };
                let table_plan = &tables[tp_idx];
                let slot = table_plan.slot;
                let has_selected = !(table_plan.indexed.is_empty()
                    && table_plan.halves.last().is_none_or(|&k| k < LIST_MOST));
                if has_selected {
                    let ls = ensure_ls(&mut self.scratch.lists, ls_opt, &starts_buf, &mut starts_len);
                    self.stage_lists_select_picks(compute, table_plan, &mut ls.selected);
                }
                let picks: &[u32] = if has_selected {
                    &ls_opt.as_deref().unwrap().selected[..]
                } else {
                    &table_plan.halves
                };
                let reach = (table_plan.named.len() as u32).max(picks.last().map_or(0, |&k| k + 1));
                let needs_slot_views = table_plan.every_slot || !table_plan.slot_bits.is_empty();
                let (touched, stood_placed) = {
                    let now: &Counts = bctx.stage_counts.as_ref().unwrap();
                    let stand_req = StageListsStandReq {
                        list,
                        bl,
                        table_plan,
                        at,
                        slot,
                        table,
                        first,
                        described,
                        writes,
                        now,
                        pack_t252,
                        now_shift_epoch,
                        reads: Reads { bits: &table_plan.named_bits, picks },
                        shared_reads,
                        reach,
                        compute,
                        stores,
                        needs_slot_views,
                        strip_packed,
                        has_probe_target: false,
                    };
                    self.stage_lists_stand_miss(&stand_req, &mut bctx.stage_ctx_cache, &mut bctx.dir_pin)?
                };
                if touched {
                    stage_touched = true;
                    if pack_t252 {
                        now_shift_epoch = host.table_shift_epoch();
                        bctx.cached_shift_epoch = Some(now_shift_epoch);
                        shift_epoch_dirty = false;
                    }
                    self.stage_table_hits[c].invalidate_all();
                }
                cache_live &= Self::stage_lists_post_stand_miss_cache_live(at, touched);
                if let Some(placed) = stood_placed {
                    if first_chunk == 0 {
                        first_chunk = placed.chunk;
                    } else if placed.chunk != first_chunk {
                        all_same_chunk = false;
                    }
                    if made_inline_all {
                        write_made_inline(
                            &mut bctx.made_offsets,
                            &mut bctx.made_mask,
                            &mut self.scratch.made,
                            placed.slot,
                            (placed.offset * 8) as u32,
                        );
                        made_dirty = true;
                    }
                    push_start(&mut self.scratch.lists, ls_opt, &mut starts_buf, &mut starts_len, placed);
                    tp_idx += 1;
                    continue;
                }
                fast_break = FastBreak::AlreadyStood {
                    at,
                    table,
                    has_selected,
                    reach,
                    needs_slot_views,
                };
                break;
            }
            if made_inline_all && fast_hits != 0 {
                made_dirty = true;
            }
        }
        let mut found_hits = fast_hits;
        let mut skipped_hits = fast_hits;
        for (tp_idx, table_plan) in tables.iter().enumerate().skip(tp_idx) {
            if let Some(next_tp) = tables.get(tp_idx + 1) {
                prefetch_t0(next_tp as *const crate::pipeline::host::TablePlan);
                if let Some(ns) = self.table_slots[c].get(usize::from(next_tp.slot)) {
                    prefetch_t0(ns as *const SlotTable);
                }
            }
            let slot = table_plan.slot;
            #[cfg(not(feature = "diagnostics"))]
            let (table, first, described, at, writes, already_stood) =
                match std::mem::replace(&mut fast_break, FastBreak::None) {
                    FastBreak::Sampler => {
                        self.stage_lists_sampler_fallback(list, table_plan, compute, stores);
                        continue;
                    }
                    FastBreak::Undescribed { slot: u_slot, table } => {
                        if found_hits != 0 {
                            tablefill_add(crate::tablefill::N::Found, found_hits);
                        }
                        if skipped_hits != 0 {
                            tablefill_add(crate::tablefill::N::Skipped, skipped_hits);
                        }
                        stage_lists_undescribed_cold(u_slot, table);
                        return None;
                    }
                    FastBreak::NeedFullCheck { at, described, first, table, writes } => {
                        (table, first, described, at, writes, None)
                    }
                    FastBreak::AlreadyStood {
                        at,
                        table,
                        has_selected,
                        reach,
                        needs_slot_views,
                    } => (table, 0, Described::None, at, 0, Some((has_selected, reach, needs_slot_views))),
                    FastBreak::None => {
                        let Some(&Root::Table(table)) =
                            self.roots_ref(compute).get(usize::from(slot))
                        else {
                            continue;
                        };
                        let at_byte = table.wrapping_sub(heap_start);
                        if at_byte >= heap_span {
                            self.stage_lists_sampler_fallback(list, table_plan, compute, stores);
                            continue;
                        }
                        let first = (at_byte >> heap_shift) as u32;
                        let slot_entry = self.table_slots[c]
                            .get(usize::from(slot))
                            .filter(|s| s.state_gen == slot_gen && s.table == table);
                        let described = slot_entry.map_or(Described::None, |s| s.described);
                        let at = match described {
                            Described::None => {
                                if found_hits != 0 {
                                    tablefill_add(crate::tablefill::N::Found, found_hits);
                                }
                                if skipped_hits != 0 {
                                    tablefill_add(crate::tablefill::N::Skipped, skipped_hits);
                                }
                                stage_lists_undescribed_cold(slot, table);
                                return None;
                            }
                            Described::Transient(_) => At::Slot(slot),
                            Described::Persistent(i) => At::Persistent(i),
                        };
                        let writes = match described {
                            Described::Persistent(i) => crate::tablefill::writes(i),
                            _ => 0,
                        };
                        (table, first, described, at, writes, None)
                    }
                };
            #[cfg(feature = "diagnostics")]
            let (table, first, described, at, writes, already_stood) = {
                let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                    continue;
                };
                let at_byte = table.wrapping_sub(heap_start);
                if at_byte >= heap_span {
                    self.stage_lists_sampler_fallback(list, table_plan, compute, stores);
                    continue;
                }
                let first = (at_byte >> heap_shift) as u32;
                drawstat::add(drawstat::LIST_TABLES, 1);
                let slot_entry = self.table_slots[c]
                    .get(usize::from(slot))
                    .filter(|s| s.state_gen == slot_gen && s.table == table);
                let described = slot_entry.map_or(Described::None, |s| s.described);
                let at = match described {
                    Described::None => {
                        if found_hits != 0 {
                            tablefill_add(crate::tablefill::N::Found, found_hits);
                        }
                        if skipped_hits != 0 {
                            tablefill_add(crate::tablefill::N::Skipped, skipped_hits);
                        }
                        stage_lists_undescribed_cold(slot, table);
                        return None;
                    }
                    Described::Transient(_) => At::Slot(slot),
                    Described::Persistent(i) => At::Persistent(i),
                };
                let writes = match described {
                    Described::Persistent(i) => crate::tablefill::writes(i),
                    _ => 0,
                };
                (table, first, described, at, writes, None::<(bool, u32, bool)>)
            };
            if shift_epoch_dirty {
                now_shift_epoch = host.table_shift_epoch();
                bctx.cached_shift_epoch = Some(now_shift_epoch);
                shift_epoch_dirty = false;
            }
            let probe_target = probe.and_then(|(target, pslot)| (pslot == slot).then_some(target));
            let exposure_entry = exposure_target
                .and_then(|(eslot, entry, slot_va)| (eslot == slot).then_some((entry, slot_va)));
            let has_selected;
            let needs_slot_views;
            let reach;
            let placed_opt = if let Some((hs, r, nsv)) = already_stood {
                has_selected = hs;
                reach = r;
                needs_slot_views = nsv;
                None
            } else {
                let maybe_built = match at {
                    At::Slot(s) => self.table_slots[c].get(usize::from(s)).map(|st| &*st.built),
                    At::Persistent(i) => self.persistent.get(i),
                };
                let fast_placed = {
                    // The entries the stage reads beside those it names: those it
                    // selects by a root constant, those it moves halves through (a
                    // range of several views names only its first).
                    has_selected = !(table_plan.indexed.is_empty() && table_plan.halves.last().is_none_or(|&k| k < LIST_MOST));
                    if has_selected {
                        let ls = ensure_ls(&mut self.scratch.lists, ls_opt, &starts_buf, &mut starts_len);
                        self.stage_lists_select_picks(compute, table_plan, &mut ls.selected);
                    }
                    let picks: &[u32] = if has_selected {
                        &ls_opt.as_deref().unwrap().selected[..]
                    } else {
                        &table_plan.halves
                    };
                    reach = (table_plan.named.len() as u32).max(picks.last().map_or(0, |&k| k + 1));
                    needs_slot_views = table_plan.every_slot || !table_plan.slot_bits.is_empty();
                    // Fast path: table already stands under `now` and owes no work for `reads`.
                    // Defers constructing `Reads` (`&table_plan.named_bits`, which straddles CL0/CL1)
                    // until `b.owed != 0`, `needs_slot_views && b.has_bytes`, or a miss.
                    if let Some(b) = maybe_built
                        && b.made
                        && b.part == self.part
                        && b.list == list_id
                        && b.live == live_serial
                        && b.heap == heap_key
                        && b.writes == writes
                        && (!pack_t252 || !b.has_dynamic_slots || b.shift_epoch == now_shift_epoch)
                        && !b.moved_stale(now.moved)
                        && ((b.lasts_mask & LASTS_MASK_COUNTS) == 0
                            || (b.counts.buffers == now.buffers && b.counts.textures == now.textures))
                        && ((b.lasts_mask & LASTS_MASK_OPENING) == 0 || b.counts.objects == now.objects)
                        && (b.owed == 0 || !built_owes_reads(b, Reads { bits: &table_plan.named_bits, picks }))
                        && b.mirror_fresh_advance(dirty_ring, first, mirror_epoch)
                    {
                        let owed = b.owed;
                        let len = b.word_len;
                        let needs_strip = strip_packed && b.has_packed_shift;
                        let no_byte_slots = !needs_slot_views
                            || !b.has_bytes
                            || bytes_disjoint_from_slot_views(b, table_plan, Reads { bits: &table_plan.named_bits, picks });
                        let placed_if_simple = if probe_target.is_some()
                            || exposure_entry.is_some()
                            || !table_plan.half_dwords.is_empty()
                            || reach as usize > len
                        {
                            None
                        } else if !needs_strip && no_byte_slots {
                            Some(Placed {
                                slot,
                                source: Source::table(at),
                                len: len as u32,
                                chunk: b.chunk,
                                offset: b.offset,
                            })
                        } else {
                            stage_lists_fast_slot_table(
                                b,
                                table_plan,
                                Reads { bits: &table_plan.named_bits, picks },
                                at,
                                slot,
                                len as u32,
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
                    found_hits += 1;
                    if owed == 0 {
                        skipped_hits += 1;
                    }
                    placed_if_simple
                } else {
                    let picks: &[u32] = if has_selected {
                        &ls_opt.as_deref().unwrap().selected[..]
                    } else {
                        &table_plan.halves
                    };
                    let stand_req = StageListsStandReq {
                        list,
                        bl,
                        table_plan,
                        at,
                        slot,
                        table,
                        first,
                        described,
                        writes,
                        now,
                        pack_t252,
                        now_shift_epoch,
                        reads: Reads { bits: &table_plan.named_bits, picks },
                        shared_reads,
                        reach,
                        compute,
                        stores,
                        needs_slot_views,
                        strip_packed,
                        has_probe_target: probe_target.is_some() || exposure_entry.is_some(),
                    };
                    let (touched, stood_placed) =
                        self.stage_lists_stand_miss(&stand_req, &mut bctx.stage_ctx_cache, &mut bctx.dir_pin)?;
                    if touched {
                        stage_touched = true;
                        if pack_t252 {
                            bctx.cached_shift_epoch = None;
                            shift_epoch_dirty = true;
                        }
                    }
                    stood_placed
                }
            };
            if let Some(placed) = placed_opt {
                if first_chunk == 0 {
                    first_chunk = placed.chunk;
                } else if placed.chunk != first_chunk {
                    all_same_chunk = false;
                }
                if made_inline_all {
                    write_made_inline(
                        &mut bctx.made_offsets,
                        &mut bctx.made_mask,
                        &mut self.scratch.made,
                        placed.slot,
                        (placed.offset * 8) as u32,
                    );
                    made_dirty = true;
                }
                push_start(&mut self.scratch.lists, ls_opt, &mut starts_buf, &mut starts_len, placed);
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
            made_inline_all = false;
            let ls = ensure_ls(&mut self.scratch.lists, ls_opt, &starts_buf, &mut starts_len);
            let ListScratch { words, starts, selected, viewed, twins, twin_kinds } = &mut *ls;
            let slow_picks: &[u32] = if has_selected { &selected[..] } else { &table_plan.halves };
            let slow_reads = Reads { bits: &table_plan.named_bits, picks: slow_picks };
            let slow_req = StageListsSlowReq {
                list,
                bl,
                table_plan,
                at,
                slot,
                table,
                reads: slow_reads,
                reach,
                compute,
                stores,
                needs_slot_views,
                strip_packed,
                probe_target,
                exposure_entry,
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
                        Source::TableSlot(s) => self.built_ref(compute, At::Slot(s)).word_slice().get(k).copied(),
                        Source::TablePersistent(id) => self.built_ref(compute, At::Persistent(id)).word_slice().get(k).copied(),
                        Source::SlotTableSlot(s) => self.built_ref(compute, At::Slot(s)).slot_words.get(k).copied(),
                        Source::SlotTablePersistent(id) => self.built_ref(compute, At::Persistent(id)).slot_words.get(k).copied(),
                        Source::Own(start) => words[start as usize..start as usize + placed.len as usize].get(k).copied(),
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
        if found_hits != 0 {
            tablefill_add(crate::tablefill::N::Found, found_hits);
        }
        if skipped_hits != 0 {
            tablefill_add(crate::tablefill::N::Skipped, skipped_hits);
        }
        if stage_touched {
            bctx.stage_counts = None;
        }
        // A stage that reads no view table here still reads its view.
        let lone = match ls_opt.as_deref() {
            Some(ls) => ls.starts.is_empty(),
            None => starts_len == 0,
        };
        if lone {
            let ls = ensure_ls(&mut self.scratch.lists, ls_opt, &starts_buf, &mut starts_len);
            stage_lists_lone_table(fixed_list, host, &mut ls.words, &mut ls.starts);
        }
        let words_empty = ls_opt.as_deref().is_none_or(|ls| ls.words.is_empty());
        let direct_same_chunk = words_empty && all_same_chunk && !lone;
        let target = if direct_same_chunk {
            first_chunk
        } else {
            let ls = ensure_ls(&mut self.scratch.lists, ls_opt, &starts_buf, &mut starts_len);
            let pack_req = StageListsPackReq { list, host, heap_key, compute };
            self.stage_lists_pack_chunks(&pack_req, &ls.words, &mut ls.starts)?
        };
        let (words_slice, starts_slice): (&[u32], &[Placed]) = match ls_opt.as_deref() {
            Some(ls) => (&ls.words, &ls.starts),
            // SAFETY: `starts_buf[..starts_len]` was initialized by `push_start`.
            None => (&[], unsafe { std::slice::from_raw_parts(starts_buf.as_ptr().cast::<Placed>(), starts_len) }),
        };
        // Diagnostics: the lists' slots that show a destroyed object
        // (`crate::shows`).
        #[cfg(feature = "diagnostics")]
        if crate::shows::stale_any() {
            for p in starts_slice.iter() {
                let list_words: &[u32] = match p.source {
                    Source::TableSlot(s) => self.built_ref(compute, At::Slot(s)).word_slice(),
                    Source::TablePersistent(id) => self.built_ref(compute, At::Persistent(id)).word_slice(),
                    Source::SlotTableSlot(s) => &self.built_ref(compute, At::Slot(s)).slot_words,
                    Source::SlotTablePersistent(id) => &self.built_ref(compute, At::Persistent(id)).slot_words,
                    Source::Own(start) => &words_slice[start as usize..start as usize + p.len as usize],
                };
                crate::shows::listed(list_words, |slot| host.cpu(unpack_table_slot(slot)).ptr, || program_of(self.pipeline, t));
            }
        }
        let view = if target != 0 && self.last_list_view.0 == heap_key && self.last_list_view.1 == target {
            Some(self.last_list_view.2)
        } else {
            self.resolve_list_view_cold(host, heap_key, target)
        };
        let view = match view {
            Some(view) if all_same_chunk || starts_slice.iter().all(|p| p.chunk == target) => view,
            _ => {
                stage_lists_no_chunk_cold();
                return None;
            }
        };
        if let Some(span) = fixed_list {
            let p = starts_slice.first()?;
            let bound = match span.binding(view.base, view.width, p.offset, p.len as usize) {
                Some(b) => b,
                None => {
                    let pack_req = StageListsPackReq { list, host, heap_key, compute };
                    self.stage_lists_fixed_rebase(&pack_req, span, p, words_slice)?
                }
            };
            let (base, off) = bound;
            write_made_inline(
                &mut bctx.made_offsets,
                &mut bctx.made_mask,
                &mut self.scratch.made,
                span.slot,
                off,
            );
            return Some((Arg::Srv, base));
        }
        if !lone && !(made_inline_all && direct_same_chunk) {
            if made_dirty {
                bctx.made_mask = 0;
                if !self.scratch.made.is_empty() {
                    self.scratch.made.clear();
                }
            }
            for p in starts_slice.iter() {
                write_made_inline(
                    &mut bctx.made_offsets,
                    &mut bctx.made_mask,
                    &mut self.scratch.made,
                    p.slot,
                    (p.offset * 8) as u32,
                );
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
        target: &mut CarryTarget<'_>,
        stage_ctx_cache: &mut Option<crate::descriptor::stage::StageLookupCtx>,
        s: &mut CarryLoopState<'_>,
        i: usize,
    ) -> Option<()> {
        let old = target.entries[i];
        let k = old & crate::tablefill::INDEX;
        let handle_k = s.table + u64::from(k) * 32;
        let (in_range, record): (bool, [u64; 4]) = if s.all_in_heap || k < s.in_heap {
            // SAFETY: an entry of the thread-private transient table in the view heap, 32 bytes.
            (true, unsafe { (handle_k as *const [u64; 4]).read_unaligned() })
        } else {
            (false, NO_RECORD)
        };
        // SAFETY: `target.records[i]` is 32B-aligned and `record` is 32 readable bytes.
        let same_record = in_range && unsafe { record_eq_32_ptr(&target.records[i], &record) };
        if same_record && (old & ENTRY_CARRIABLE) != 0 {
            let mut cur_e = old;
            if s.pack_t252 && !s.shifts_clean && (old & ENTRY_BYTES) == 0 {
                let cur_word = target.words[k as usize];
                if (cur_word as i32) >= 0 {
                    let repacked = pack_table_word_from(
                        s.shifts,
                        cur_word & larp_shader::emit::TABLE_SLOT_MASK,
                        true,
                    );
                    let entry_packed = word_has_packed_shift(repacked);
                    if repacked != cur_word {
                        target.words[k as usize] = repacked;
                        s.changed = true;
                    }
                    cur_e = if entry_packed {
                        cur_e | ENTRY_PACKED_SHIFT
                    } else {
                        cur_e & !ENTRY_PACKED_SHIFT
                    };
                    if cur_e != old {
                        target.entries[i] = cur_e;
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
                    target.words[k as usize],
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
                target.entries[i] = next_e;
            }
            if next_e & OWED != 0 {
                let w = k as usize / 64;
                target.owing[w] |= 1 << (k % 64);
                s.owed += 1;
                s.owing_lo = s.owing_lo.min(w);
                s.owing_hi = s.owing_hi.max(w + 1);
            } else {
                s.lasts_mask |= Lasts::mask_bit_of(next_e);
            }
            s.carried_slow += 1;
            return Some(());
        }
        if same_record && (old & UNBUILT) != 0 && !s.reads.has_fast(s.reads_single, s.reads_bits0, k) {
            let w = k as usize / 64;
            target.owing[w] |= 1 << (k % 64);
            s.owed += 1;
            s.owing_lo = s.owing_lo.min(w);
            s.owing_hi = s.owing_hi.max(w + 1);
            s.carried_slow += 1;
            return Some(());
        }
        let record_opt = (!same_record).then_some(&record);
        let flags = if in_range { CARRY_MISS_IN_RANGE } else { 0 };
        self.stand_carry_entry_miss(ctx, target, stage_ctx_cache, s, i, old, flags, record_opt)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn stand_carry_entry_miss(
        &mut self,
        ctx: &ListEntryCtx<'_>,
        target: &mut CarryTarget<'_>,
        stage_ctx_cache: &mut Option<crate::descriptor::stage::StageLookupCtx>,
        s: &mut CarryLoopState<'_>,
        i: usize,
        old: u32,
        flags: u8,
        record_opt: Option<&[u64; 4]>,
    ) -> Option<()> {
        let in_range = (flags & CARRY_MISS_IN_RANGE) != 0;
        let pre_checked = (flags & CARRY_MISS_PRE_CHECKED) != 0;
        let pre_read_true = (flags & CARRY_MISS_READ_TRUE) != 0;
        let same_record = record_opt.is_none();
        let k = old & crate::tablefill::INDEX;
        let handle_k = s.table + u64::from(k) * 32;
        let kept = if same_record && (old & UNBUILT) == 0 {
            let own = Own::of(old);
            (own != Own::Place).then(|| (own, unpack_table_slot(target.words[k as usize])))
        } else {
            None
        };
        let raw = record_opt.unwrap_or(&target.records[i].0);
        let mut read_k_opt: Option<bool> = pre_read_true.then_some(true);
        let may_be_bytes = if pre_checked {
            (flags & CARRY_MISS_MAY_BYTES) != 0
        } else if s.unbuilt && kept.is_none() && !pre_read_true {
            let rk = s.reads.has_fast(s.reads_single, s.reads_bits0, k);
            read_k_opt = Some(rk);
            let mb = in_range && crate::descriptor::stage::is_carried_bytes_raw(raw);
            if !mb && !rk {
                s.bytes_dirty |= (old & ENTRY_BYTES) != 0;
                let w = (k as usize) >> 6;
                target.owing[w] |= 1u64 << (k & 63);
                s.owed += 1;
                s.owing_lo = s.owing_lo.min(w);
                s.owing_hi = s.owing_hi.max(w + 1);
                if let Some(r) = record_opt {
                    target.records[i].0 = *r;
                }
                target.entries[i] = mark_unbuilt(old);
                return Some(());
            }
            mb
        } else {
            in_range && crate::descriptor::stage::is_carried_bytes_raw(raw)
        };
        let parsed = if in_range {
            crate::descriptor::parse_raw_record(raw)
        } else {
            crate::descriptor::ParsedRecord::Empty
        };
        let bytes_word = if may_be_bytes
            && let crate::descriptor::ParsedRecord::Staged(r) = &parsed
        {
            let placed_active = cached_placed_active(stage_ctx_cache);
            let hv_range = get_hv_range(&mut s.hv_range, ctx.host);
            bytes_word_from_range_ctx(
                ctx.list,
                s.list_id,
                ctx.host,
                hv_range,
                placed_active,
                &mut self.fed_held_list,
                r,
                entry_kind(old),
            )
        } else {
            None
        };
        let read_k = bytes_word.is_none()
            && read_k_opt.unwrap_or_else(|| s.reads.has_fast(s.reads_single, s.reads_bits0, k));
        let is_bytes = bytes_word.is_some();
        let was_bytes = (old & ENTRY_BYTES) != 0;
        if was_bytes != is_bytes {
            s.bytes_dirty = true;
        }
        if may_be_bytes && !is_bytes && kept.is_none() && !read_k && s.unbuilt {
            let w = (k as usize) >> 6;
            target.owing[w] |= 1u64 << (k & 63);
            s.owed += 1;
            s.owing_lo = s.owing_lo.min(w);
            s.owing_hi = s.owing_hi.max(w + 1);
            if let Some(r) = record_opt {
                target.records[i].0 = *r;
            }
            target.entries[i] = mark_unbuilt(old);
            return Some(());
        }
        if let Some(word) = bytes_word {
            const {
                assert!((larp_shader::emit::BYTES_IN_HEAP as i32) < 0);
                assert!((larp_shader::emit::BYTES_IN_HEAP & larp_shader::emit::CONSTANTS_IN_HEAP) != 0);
            }
            let slot_word = &mut target.words[k as usize];
            s.changed |= word != *slot_word;
            *slot_word = word;
            if let Some(r) = record_opt {
                target.records[i].0 = *r;
            }
            target.entries[i] = walked_bytes(old);
            return Some(());
        }
        let entry = {
            #[cfg(not(feature = "diagnostics"))]
            let inline_const = match parsed {
                    crate::descriptor::ParsedRecord::Empty => {
                        if in_range {
                            warn_empty_table_entry_cold();
                        }
                        Some(Entry {
                            word: s.title_null,
                            owed: false,
                            lasts: Lasts::List,
                            own: Own::None,
                            domain: 0,
                            list_dynamic: false,
                        })
                    }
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
                        let hv_range = get_hv_range(&mut s.hv_range, ctx.host);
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
                    let stage_ctx = stage_ctx_ref(stage_ctx_cache, s.now.moved);
                    let mut entry_touched = false;
                    let e = self.list_entry(
                        ctx,
                        in_range,
                        handle_k,
                        entry_kind(old),
                        read_k,
                        kept,
                        Some(&parsed),
                        stage_ctx,
                        Some(&mut entry_touched),
                        None,
                    )?;
                    s.touched_counts |= entry_touched;
                    e
                }
        };
        *target.stage_domains |= entry.domain;
        if entry.owed {
            let w = k as usize / 64;
            target.owing[w] |= 1 << (k % 64);
            s.owed += 1;
            s.owing_lo = s.owing_lo.min(w);
            s.owing_hi = s.owing_hi.max(w + 1);
            // Only entries that `list_entry` already made readable for this bind
            // (`read_k`) and that remain `owed` need `built.found` suppression below.
            if read_k {
                if target.found.is_empty() {
                    replace_zero_u64_inline(&mut target.found, s.owing_words);
                }
                target.found[w] |= 1 << (k % 64);
            }
        } else {
            s.lasts_mask |= entry.lasts.mask_bit();
        }
        let packed = pack_table_word_from(s.shifts, entry.word, s.pack_t252);
        let entry_packed_shift = s.pack_t252 && word_has_packed_shift(packed);
        s.has_packed_shift |= entry_packed_shift;
        s.has_dynamic_slots |= word_is_dynamic_slot(packed, s.title_null);
        let slot_word = &mut target.words[k as usize];
        s.changed |= packed != *slot_word;
        *slot_word = packed;
        if let Some(r) = record_opt {
            target.records[i].0 = *r;
        }
        target.entries[i] = walked(old, &entry, false, entry_packed_shift);
        Some(())
    }

    /// Computes `(dense_exact, reads_mask)` over `entries` in a single pass.
    /// Uses a single-`u64` register fast path for `n_words <= 8` (and `<= 64`)
    /// with a pigeonhole end check instead of a loop-carried duplicate dependency.
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    fn scan_entries_reads_dense(
        entries: &[u32],
        n_words: usize,
        reads_single: bool,
        reads_bits0: u64,
        has_read: impl FnMut(u32) -> bool,
    ) -> (bool, [u64; 2]) {
        let (dense_ok, reads_mask, _) =
            Self::scan_entries_reads_dense_full(entries, n_words, reads_single, reads_bits0, has_read);
        (dense_ok, reads_mask)
    }

    /// Like [`Self::scan_entries_reads_dense`], also returning `any_unread` so
    /// `stand_build_fresh` can skip `table_reuse` hashing/lookup when `unbuilt`
    /// is active and any entry slot is not read by the stage.
    #[inline]
    fn scan_entries_reads_dense_full(
        entries: &[u32],
        n_words: usize,
        reads_single: bool,
        reads_bits0: u64,
        mut has_read: impl FnMut(u32) -> bool,
    ) -> (bool, [u64; 2], bool) {
        if n_words == 0 || n_words > table_reuse::MAX_REUSE_COUNT as usize {
            return (false, [0; 2], false);
        }
        if n_words <= 8 {
            let mut seen0 = 0u64;
            if reads_single {
                for &e in entries {
                    let ku = (e & crate::tablefill::INDEX) as usize;
                    if ku < n_words {
                        seen0 |= 1u64 << ku;
                    }
                }
                let dense_ok = entries.len() == n_words && seen0 == ((1u64 << n_words) - 1);
                let reads0 = seen0 & reads_bits0;
                return (dense_ok, [reads0, 0], reads0 != seen0);
            }
            let mut reads0 = 0u64;
            let mut any_unread = false;
            for &e in entries {
                let k = e & crate::tablefill::INDEX;
                let ku = k as usize;
                if ku < n_words {
                    let bit = 1u64 << ku;
                    seen0 |= bit;
                    if has_read(k) {
                        reads0 |= bit;
                    } else {
                        any_unread = true;
                    }
                }
            }
            let dense_ok = entries.len() == n_words && seen0 == ((1u64 << n_words) - 1);
            return (dense_ok, [reads0, 0], any_unread);
        }
        if n_words <= 64 {
            let mut seen0 = 0u64;
            let target = u64::MAX >> (64 - n_words);
            if reads_single {
                for &e in entries {
                    let ku = (e & crate::tablefill::INDEX) as usize;
                    if ku < n_words {
                        seen0 |= 1u64 << ku;
                    }
                }
                let dense_ok = entries.len() == n_words && seen0 == target;
                let reads0 = seen0 & reads_bits0;
                return (dense_ok, [reads0, 0], reads0 != seen0);
            }
            let mut reads0 = 0u64;
            let mut any_unread = false;
            for &e in entries {
                let k = e & crate::tablefill::INDEX;
                let ku = k as usize;
                if ku < n_words {
                    let bit = 1u64 << ku;
                    seen0 |= bit;
                    if has_read(k) {
                        reads0 |= bit;
                    } else {
                        any_unread = true;
                    }
                }
            }
            let dense_ok = entries.len() == n_words && seen0 == target;
            return (dense_ok, [reads0, 0], any_unread);
        }
        let mut seen = [0u64; 2];
        let mut reads_mask = [0u64; 2];
        let mut any_unread = false;
        if reads_single {
            for &e in entries {
                let ku = (e & crate::tablefill::INDEX) as usize;
                if ku < n_words {
                    seen[ku >> 6] |= 1u64 << (ku & 63);
                }
            }
            reads_mask[0] = seen[0] & reads_bits0;
            any_unread = reads_mask[0] != seen[0] || seen[1] != 0;
        } else {
            for &e in entries {
                let k = e & crate::tablefill::INDEX;
                let ku = k as usize;
                if ku < n_words {
                    let w = ku >> 6;
                    let bit = 1u64 << (ku & 63);
                    seen[w] |= bit;
                    if has_read(k) {
                        reads_mask[w] |= bit;
                    } else {
                        any_unread = true;
                    }
                }
            }
        }
        let dense_ok = entries.len() == n_words
            && seen[0] == u64::MAX
            && seen[1] == (u64::MAX >> (128 - n_words));
        (dense_ok, reads_mask, any_unread)
    }

    #[inline(never)]
    fn stand_build_fresh(
        &mut self,
        ctx: &ListEntryCtx<'_>,
        req: &mut StandBuildReq<'_>,
        built: &mut Built,
    ) -> Option<bool> {
        use crate::tablefill::{self, N};
        let _ = req.first;
        built.slot_chunk = 0;
        built.slot_mask = 0;
        built.stage_domains = 0;
        built.entries.clear();
        if built.has_bytes {
            built.clear_bytes();
        }
        let count = tablefill::entries(req.described, &mut built.entries)?;
        let n_words = count.max(1) as usize;
        let title_null = ctx.host.title_null();
        let mirror_epoch = ctx.host.dirty_ring().epoch();
        let all_in_heap = count <= req.in_heap;
        let (reads_single, reads_bits0) = req.reads.fast_keys();
        let reuse_eligible = table_reuse::enabled()
            && req.is_transient
            && all_in_heap
            && count > 0
            && count <= table_reuse::MAX_REUSE_COUNT;
        let unbuilt = (bind_flags() & BIND_FLAG_UNBUILT) != 0;
        let opt_on = crate::descriptor::draw_cpu_opt_enabled();
        let mut reuse_dense_exact: Option<bool> = None;
        let reuse_key = if reuse_eligible {
            // Fold `entries_cover_dense_exact` and `any_unread` into the `reads_mask` scan
            // (0 extra passes on miss) with a single-`u64` fast path for `count <= 8` / `<= 64`.
            let (dense_ok, reads_mask, any_unread) = Self::scan_entries_reads_dense_full(
                &built.entries,
                n_words,
                reads_single,
                reads_bits0,
                |k| req.reads.has(k),
            );
            reuse_dense_exact = Some(dense_ok);
            if unbuilt && any_unread {
                // Skip `table_reuse` hashing/lookup when `unbuilt` is active and any entry slot
                // is unread: unread slots under `unbuilt` almost always yield `has_bytes` or
                // `owed > 0` (unstorable), and skipping both lookup and insert guarantees zero
                // stale hits (duplicate `prev_rec` unread slots still build cleanly on miss).
                table_reuse::record_skip_unread();
                None
            } else {
                let ground = table_reuse::Ground {
                    part: self.part,
                    list_id: req.list_id,
                    live_serial: self.live.serial(),
                    heap_key: ctx.heap_key,
                    moved: req.now.moved,
                    buffers: req.now.buffers,
                    textures: req.now.textures,
                    objects: req.now.objects,
                    shift_epoch: req.now_shift_epoch,
                    pack_t252: req.pack_t252,
                };
                let cache = self.table_reuse.get_or_insert_with(Default::default);
                cache.set_ground(ground);
                let key = cache.prepare_with_prefetch(
                    &built.entries,
                    req.layout,
                    count,
                    reads_mask,
                    opt_on,
                    |k| prefetch_t0((req.table + u64::from(k) * 32) as *const u8),
                    |k| {
                        // SAFETY: `all_in_heap` guarantees `k < count <= req.in_heap` inside
                        // the thread-private transient table.
                        unsafe { ((req.table + u64::from(k) * 32) as *const [u64; 4]).read_unaligned() }
                    },
                );
                // When the cache is empty there is nothing to hit, so skip `find` and the
                // ring-quad load while keeping `key` + `looked` populated for insertion.
                let hit = if !cache.lists_empty() {
                    let ring_quad_now = crate::descriptor::indirection::slot_table_ring_current_quad();
                    cache.find(key, req.layout, count, reads_mask, &built.entries, ring_quad_now)
                } else {
                    None
                };
                if let Some(kept) = hit {
                    let (words_blocks, at_blocks, entries_blocks, records) = cache.slices(kept);
                    let wl = kept.word_len as usize;
                    let kept_stage_domains = kept.stage_domains;
                    let kept_has_dynamic_slots = kept.has_dynamic_slots;
                    let kept_has_fed_heap_ref = kept.has_fed_heap_ref;
                    let kept_lasts_mask = kept.lasts_mask;
                    let (kept_chunk, kept_offset, kept_ring_quad_abs) =
                        (kept.chunk, kept.offset, kept.ring_quad_abs);
                    let kept_layout_hdr = kept.layout_hdr;
                    let records_len = records.len();
                    let src_align_bits = words_blocks.as_ptr() as usize
                        | at_blocks.as_ptr() as usize
                        | entries_blocks.as_ptr() as usize
                        | records.as_ptr() as usize;
                    replace_copy_u32_blocks_inline(&mut built.words, words_blocks, wl);
                    replace_copy_u16_blocks_inline(&mut built.at, at_blocks, wl);
                    replace_copy_u32_blocks_inline(&mut built.entries, entries_blocks, records_len);
                    // `cache.find` just proved `self.records[rf..rf + records_len] == self.looked[..]`:
                    // copy into `built.records` preserving each `Vec`'s stable heap allocation/capacity
                    // instead of `mem::swap` ping-ponging buffers on every hit.
                    debug_assert_eq!(cache.looked_len(), records_len);
                    copy_raw_records_into(&mut built.records, records);
                    let all_aligned32 = ((src_align_bits | built.records.as_ptr() as usize) & 31) == 0;
                    debug_assert!(all_aligned32);
                    table_reuse::record_copy_alignment(all_aligned32);
                    built.word_len = wl;
                    built.filled_valid = true;
                    built.filled_null = title_null;
                    built.dirty_word_len = 0;
                    let owing_words = wl.div_ceil(64);
                    if built.owing.len() != owing_words {
                        replace_zero_u64_inline(&mut built.owing, owing_words);
                    } else if built.owed > 0 {
                        let hi = built.owing_hi.min(owing_words);
                        let lo = built.owing_lo.min(hi);
                        zero_u64_inline(&mut built.owing[lo..hi]);
                    }
                    built.owed = 0;
                    built.owing_lo = 0;
                    built.owing_hi = 0;
                    built.stage_domains = kept_stage_domains;
                    built.has_packed_shift = false;
                    built.has_dynamic_slots = kept_has_dynamic_slots;
                    built.shift_epoch = req.now_shift_epoch;
                    built.has_list_owned = false;
                    built.has_fed_heap_ref = kept_has_fed_heap_ref;
                    built.lasts_mask = kept_lasts_mask;
                    (built.chunk, built.offset, built.ring_quad_abs) =
                        (kept_chunk, kept_offset, kept_ring_quad_abs);
                    (built.part, built.list, built.live, built.heap, built.writes) =
                        (self.part, req.list_id, self.live.serial(), ctx.heap_key, req.writes);
                    (built.counts, built.count, built.layout, built.layout_hdr, built.made) =
                        (*req.now, count, req.layout, kept_layout_hdr, true);
                    built.set_mirror_fresh(mirror_epoch, req.first, count);
                    tablefill_add(N::Found, 1);
                    tablefill_add(N::Skipped, 1);
                    return Some(true);
                }
                Some((key, reads_mask))
            }
        } else {
            None
        };
        // `tablefill::entries` populates `built.entries` before `table_reuse` because
        // `reads_mask`, `prepare_with_prefetch`, and `find` all inspect its `(index, class)`
        // words and `tablefill.rs` has no separate slice-borrow API.
        let dense_exact = !unbuilt
            && built.filled_valid
            && built.filled_null == title_null
            && reuse_dense_exact.unwrap_or_else(|| entries_cover_dense_exact(&built.entries, n_words));
        built.clean_active_slots_for(n_words, dense_exact);
        if built.filled_valid && built.filled_null == title_null && built.words.len() == built.at.len() {
            if built.words.len() < n_words {
                grow_fill_u32_inline(&mut built.words, n_words, title_null);
                grow_zero_u16_inline(&mut built.at, n_words);
            }
        } else {
            built.words.clear();
            grow_fill_u32_inline(&mut built.words, n_words, title_null);
            built.at.clear();
            grow_zero_u16_inline(&mut built.at, n_words);
            built.filled_valid = true;
            built.filled_null = title_null;
            built.dirty_word_len = 0;
        }
        built.word_len = n_words;
        let looked_reused = if reuse_key.is_some() && opt_on {
            if let Some(cache) = self.table_reuse.as_deref_mut()
                && cache.looked_len() == built.entries.len()
            {
                copy_raw_records_into(&mut built.records, cache.looked_mut().as_slice());
                crate::descriptor::count_draw_cpu_opt(crate::descriptor::DrawCpuOpt::LookedReused);
                true
            } else {
                built.records.clear();
                built.records.reserve(built.entries.len());
                false
            }
        } else {
            built.records.clear();
            built.records.reserve(built.entries.len());
            false
        };
        let owing_words = n_words.div_ceil(64);
        if built.owing.len() == owing_words {
            if built.owed > 0 {
                let hi = built.owing_hi.min(owing_words);
                let lo = built.owing_lo.min(hi);
                zero_u64_inline(&mut built.owing[lo..hi]);
            }
        } else {
            replace_zero_u64_inline(&mut built.owing, owing_words);
        }
        built.owed = 0;
        let mut owed = 0u32;
        let mut stage_domains = 0u8;
        let mut lasts_mask = 0u8;
        let mut has_packed_shift = false;
        let mut has_dynamic_slots = false;
        let mut has_list_owned = false;
        let mut all_carriable = true;
        let mut words_or = 0u32;
        let mut owing_lo = usize::MAX;
        let mut owing_hi = 0usize;
        let hv_range = ctx.host.heap_view_range();
        let is_transient = req.is_transient;
        #[cfg(not(feature = "diagnostics"))]
        let packed_null = pack_table_word_from(req.shifts, title_null, req.pack_t252);
        #[cfg(not(feature = "diagnostics"))]
        let mut prev_rec: Option<(usize, ResourceType, bool, Entry, u32)> = None;
        let n_entries = built.entries.len();
        assert!(
            built.words.len() >= n_words
                && built.at.len() >= n_words
                && built.owing.len() == owing_words
                && built.records.capacity() >= n_entries
        );
        let entries_ptr = built.entries.as_mut_ptr();
        let records_ptr = built.records.as_mut_ptr();
        let words_ptr = built.words.as_mut_ptr();
        let at_ptr = built.at.as_mut_ptr();
        let owing_ptr = built.owing.as_mut_ptr();
        // Hoist loop-invariant `StageLookupCtx` capture/check and TLS prefetch guard.
        let stage_ctx = (n_entries > 0).then(|| stage_ctx_ref(req.stage_ctx_cache, req.now.moved));
        #[cfg(not(feature = "diagnostics"))]
        let prefetch_next_tls = ctx.staged_here && is_transient && all_in_heap;
        let prefetch_req_table = !looked_reused && req.in_heap > 0 && req.table != 0;
        let prefetch_all_in_heap = prefetch_req_table && all_in_heap;
        let prefetch_stripe = !is_transient;
        #[cfg(not(feature = "diagnostics"))]
        let mut prefetched_idx: usize = usize::MAX;
        #[cfg(not(feature = "diagnostics"))]
        let mut prefetched_rec = std::mem::MaybeUninit::<[u64; 4]>::uninit();
        #[cfg(not(feature = "diagnostics"))]
        let mut prefetched_tls: Option<(crate::descriptor::stage::Quick, *const crate::descriptor::stage::Kept)> = None;
        if prefetch_all_in_heap && !prefetch_stripe {
            let prime = n_entries.min(4);
            for j in 0..prime {
                // SAFETY: `j < prime <= n_entries == built.entries.len()`.
                let next_k = unsafe { (*entries_ptr.add(j)) & tablefill::INDEX };
                prefetch_t0((req.table + u64::from(next_k) * 32) as *const u8);
            }
        } else if prefetch_req_table {
            let prime = n_entries.min(4);
            for j in 0..prime {
                // SAFETY: `j < prime <= n_entries == built.entries.len()`.
                let next_k = unsafe { (*entries_ptr.add(j)) & tablefill::INDEX };
                if all_in_heap || next_k < req.in_heap {
                    let next_h = req.table + u64::from(next_k) * 32;
                    prefetch_t0(next_h as *const u8);
                    if prefetch_stripe {
                        crate::descriptor::prefetch_stripe(next_h);
                    }
                }
            }
        }
        // Hold one re-entrant `TableGuard` across the entry loop so inner
        // `list_entry` / `quick_lookup_ctx` misses reuse `depth > 0` without
        // repeating epoch loads, slot stores, or `SeqCst` compiler fences.
        // Dropped strictly after the loop (before `self.put` / `cache.insert*`).
        let _table_guard = (opt_on && n_entries > 0 && ctx.staged_here)
            .then(crate::descriptor::stage::TableGuard::enter_hoisted);
        #[cfg(not(feature = "diagnostics"))]
        if prefetch_next_tls && n_entries > 0 {
            // SAFETY: `0 < n_entries == built.entries.len()`.
            let k0 = unsafe { (*entries_ptr) & tablefill::INDEX };
            if req.reads.has_fast(reads_single, reads_bits0, k0) {
                // SAFETY: `stage_ctx` is `Some` because `n_entries > 0`; `looked_reused`
                // guarantees `built.records[0]` is initialized, else `all_in_heap` guarantees
                // `req.table + k0 * 32` is readable in the thread-private transient table.
                let (w0, w1, w3_lo) = if looked_reused {
                    unsafe {
                        let rp = std::ptr::addr_of!((*records_ptr).0).cast::<u64>();
                        (rp.read(), rp.add(1).read(), rp.add(3).read() as u32)
                    }
                } else {
                    let p0 = (req.table + u64::from(k0) * 32) as *const [u64; 4];
                    let rec0 = unsafe { p0.read_unaligned() };
                    prefetched_rec.write(rec0);
                    (rec0[0], rec0[1], rec0[3] as u32)
                };
                let stage_ctx0 = unsafe { stage_ctx.unwrap_unchecked() };
                let tls0 = if let Some((n0, q0, kept0)) = stage_ctx0.tls_peek_kept_for_raw(w0, w1, w3_lo) {
                    self.seen.prefetch_slot(n0);
                    crate::descriptor::stage::prefetch_kept(kept0);
                    Some((q0, kept0))
                } else {
                    None
                };
                prefetched_idx = 0;
                prefetched_tls = tls0;
            }
        }
        let prefetch_fast_loop = prefetch_all_in_heap && !prefetch_stripe;
        for i in 0..n_entries {
            if prefetch_fast_loop {
                if i + 4 < n_entries {
                    // SAFETY: `i + 4 < n_entries == built.entries.len()`.
                    let next_k = unsafe { (*entries_ptr.add(i + 4)) & tablefill::INDEX };
                    prefetch_t0((req.table + u64::from(next_k) * 32) as *const u8);
                }
            } else if prefetch_req_table && i + 4 < n_entries {
                // SAFETY: `i + 4 < n_entries == built.entries.len()`.
                let next_k = unsafe { (*entries_ptr.add(i + 4)) & tablefill::INDEX };
                if all_in_heap || next_k < req.in_heap {
                    let next_h = req.table + u64::from(next_k) * 32;
                    prefetch_t0(next_h as *const u8);
                    if prefetch_stripe {
                        crate::descriptor::prefetch_stripe(next_h);
                    }
                }
            }
            // SAFETY: `i < n_entries == built.entries.len()`.
            let e = unsafe { *entries_ptr.add(i) };
            let k = e & tablefill::INDEX;
            debug_assert!((k as usize) < n_words);
            let slot = k as TableSlot;
            let in_range = all_in_heap || k < req.in_heap;
            let is_read = req.reads.has_fast(reads_single, reads_bits0, k);
            let handle_k = req.table + u64::from(k) * 32;
            #[cfg(not(feature = "diagnostics"))]
            let (record, pre_tls): ([u64; 4], Option<(crate::descriptor::stage::Quick, *const crate::descriptor::stage::Kept)>) =
                if prefetched_idx == i {
                    prefetched_idx = usize::MAX;
                    let rec = if looked_reused {
                        // SAFETY: `i < n_entries == built.records.len()`.
                        unsafe { (*records_ptr.add(i)).0 }
                    } else {
                        // SAFETY: `prefetched_idx == i` is only reached after `prefetched_rec.write`.
                        unsafe { prefetched_rec.assume_init() }
                    };
                    (rec, prefetched_tls)
                } else if looked_reused {
                    // SAFETY: `i < n_entries == built.records.len()` and `built.records`
                    // holds the exact snapshot read by `table_reuse::prepare_with_prefetch`.
                    (unsafe { (*records_ptr.add(i)).0 }, None)
                } else {
                    let rec = if !in_range {
                        NO_RECORD
                    } else if is_transient {
                        // SAFETY: an entry of the thread-private transient table in the view heap, 32 bytes.
                        unsafe { (handle_k as *const [u64; 4]).read_unaligned() }
                    } else {
                        crate::descriptor::read_raw_record(handle_k)
                    };
                    (rec, None)
                };
            #[cfg(feature = "diagnostics")]
            let (record, pre_tls): ([u64; 4], Option<(crate::descriptor::stage::Quick, *const crate::descriptor::stage::Kept)>) = (
                if looked_reused {
                    // SAFETY: `i < n_entries == built.records.len()`.
                    unsafe { (*records_ptr.add(i)).0 }
                } else if !in_range {
                    NO_RECORD
                } else if is_transient {
                    // SAFETY: an entry of the thread-private transient table in the view heap, 32 bytes.
                    unsafe { (handle_k as *const [u64; 4]).read_unaligned() }
                } else {
                    crate::descriptor::read_raw_record(handle_k)
                },
                None,
            );
            // Check duplicate-record fast hit before `is_carried_bytes_raw`, `parse_raw_record`,
            // or `inline_entry` (`prev_rec` only stores resolved non-owed, non-bytes, non-UAV entries).
            #[cfg(not(feature = "diagnostics"))]
            if in_range
                && let Some(prev) = prev_rec.as_ref()
                && prev.1 == entry_kind(e)
                && (!is_read || prev.2)
                // SAFETY: `prev.0 < i < n_entries`; `built.records[prev.0]` holds the
                // 32B-aligned raw record written on iteration `prev.0` (or pre-populated
                // when `looked_reused`), and `record` is 32 readable bytes on the stack.
                && unsafe { record_eq_32_ptr(records_ptr.add(prev.0), &record) }
            {
                let pe = prev.3;
                let ppacked = prev.4;
                stage_domains |= pe.domain;
                lasts_mask |= pe.lasts.mask_bit();
                let entry_packed_shift = req.pack_t252 && word_has_packed_shift(ppacked);
                has_packed_shift |= entry_packed_shift;
                has_dynamic_slots |= word_is_dynamic_slot(ppacked, title_null);
                words_or |= ppacked;
                let next_e = walked(e, &pe, false, entry_packed_shift);
                has_list_owned |= entry_is_list_owned(next_e);
                all_carriable &= entry_is_reuse_carriable(next_e);
                // SAFETY: `k < count <= n_words` and `i < n_entries`; all backing buffers checked before loop.
                unsafe {
                    *words_ptr.add(k as usize) = ppacked;
                    *at_ptr.add(k as usize) = i as u16 + 1;
                    if !looked_reused {
                        std::ptr::addr_of_mut!((*records_ptr.add(i)).0).write(record);
                    }
                    *entries_ptr.add(i) = next_e;
                }
                continue;
            }
            let may_be_bytes = in_range && crate::descriptor::stage::is_carried_bytes_raw(&record);
            let mut defer_unbuilt = !may_be_bytes && !is_read && unbuilt;
            let parsed = if in_range && !defer_unbuilt {
                crate::descriptor::parse_raw_record(&record)
            } else {
                crate::descriptor::ParsedRecord::Empty
            };
            if !defer_unbuilt {
                let bytes_word = if may_be_bytes
                    && let crate::descriptor::ParsedRecord::Staged(r) = &parsed
                {
                    // SAFETY: `i < n_entries` guarantees `n_entries > 0` so `stage_ctx` is `Some`.
                    let placed_active = unsafe { stage_ctx.unwrap_unchecked() }.placed_active;
                    bytes_word_from_range_ctx(
                        ctx.list,
                        req.list_id,
                        ctx.host,
                        hv_range,
                        placed_active,
                        &mut self.fed_held_list,
                        r,
                        entry_kind(e),
                    )
                } else {
                    None
                };
                if let Some(word) = bytes_word {
                    const {
                        assert!((larp_shader::emit::BYTES_IN_HEAP as i32) < 0);
                        assert!((larp_shader::emit::BYTES_IN_HEAP & larp_shader::emit::CONSTANTS_IN_HEAP) != 0);
                    }
                    // Mutate only disjoint `bytes` fields so `entries_ptr`..`owing_ptr` remain valid without reloading.
                    push_byte_slot_parts(
                        &mut built.bytes,
                        &mut built.bytes_bits,
                        &mut built.bytes_overflow,
                        &mut built.has_bytes,
                        slot,
                    );
                    #[cfg(not(feature = "diagnostics"))]
                    {
                        prev_rec = None;
                    }
                    all_carriable = false;
                    // SAFETY: `k < count <= n_words` and `i < n_entries`; all backing buffers checked before loop.
                    unsafe {
                        *words_ptr.add(k as usize) = word;
                        *at_ptr.add(k as usize) = i as u16 + 1;
                        if !looked_reused {
                            std::ptr::addr_of_mut!((*records_ptr.add(i)).0).write(record);
                        }
                        *entries_ptr.add(i) = walked_bytes(e);
                    }
                    continue;
                }
                defer_unbuilt = !is_read && unbuilt;
            }
            if defer_unbuilt {
                all_carriable = false;
                let w = (k as usize) >> 6;
                // SAFETY: `tablefill::entries` guarantees `k < count <= n_words`; checked before loop.
                unsafe {
                    *owing_ptr.add(w) |= 1u64 << (k & 63);
                    *at_ptr.add(k as usize) = i as u16 + 1;
                    if !looked_reused {
                        std::ptr::addr_of_mut!((*records_ptr.add(i)).0).write(record);
                    }
                    *entries_ptr.add(i) = mark_unbuilt(e);
                }
                owed += 1;
                owing_lo = owing_lo.min(w);
                owing_hi = owing_hi.max(w + 1);
                continue;
            }
            let is_bytes = false;
            let (entry, packed_opt) = {
                    #[cfg(not(feature = "diagnostics"))]
                    let inline_entry: Option<(Entry, Option<u32>)> = match parsed {
                        crate::descriptor::ParsedRecord::Empty => {
                            if in_range {
                                warn_empty_table_entry_cold();
                            }
                            Some((
                                Entry {
                                    word: title_null,
                                    owed: false,
                                    lasts: Lasts::List,
                                    own: Own::None,
                                    domain: 0,
                                    list_dynamic: false,
                                },
                                Some(packed_null),
                            ))
                        }
                        crate::descriptor::ParsedRecord::Constant(address, size)
                            if (address == 0 || size == 0) && self.null_const_slot.0 == ctx.heap_key =>
                        {
                            Some((
                                Entry {
                                    word: self.null_const_slot.1,
                                    owed: false,
                                    lasts: Lasts::List,
                                    own: Own::None,
                                    domain: 0,
                                    list_dynamic: true,
                                },
                                None,
                            ))
                        }
                        crate::descriptor::ParsedRecord::Constant(address, size)
                            if address != 0 && size != 0 && self.fed_held_list == req.list_id =>
                        {
                            hv_range.and_then(|(start, end)| {
                                (address >= start
                                    && address.saturating_add(u64::from(size)) <= end
                                    && (address - start).is_multiple_of(16))
                                .then(|| {
                                    const { assert!((larp_shader::emit::CONSTANTS_IN_HEAP as i32) < 0); }
                                    let word = larp_shader::emit::CONSTANTS_IN_HEAP | (((address - start) / 16) as u32);
                                    (
                                        Entry {
                                            word,
                                            owed: false,
                                            lasts: Lasts::List,
                                            own: Own::Place,
                                            domain: 0,
                                            list_dynamic: false,
                                        },
                                        Some(word),
                                    )
                                })
                            })
                        }
                        _ => None,
                    };
                    #[cfg(feature = "diagnostics")]
                    let inline_entry: Option<(Entry, Option<u32>)> = None;
                    if let Some(pair) = inline_entry {
                        pair
                    } else {
                        let kind = entry_kind(e);
                        // SAFETY: `i < n_entries` guarantees `n_entries > 0` so `stage_ctx` is `Some`.
                        let stage_ctx = unsafe { stage_ctx.unwrap_unchecked() };
                        let entry = {
                            #[cfg(not(feature = "diagnostics"))]
                            if prefetch_next_tls && i + 1 < n_entries {
                                // SAFETY: `i + 1 < n_entries == built.entries.len()`.
                                let next_k = unsafe { (*entries_ptr.add(i + 1)) & tablefill::INDEX };
                                if req.reads.has_fast(reads_single, reads_bits0, next_k) {
                                    // SAFETY: when `looked_reused`, `built.records[i + 1]` holds the exact
                                    // 32B-aligned `prepare_with_prefetch` snapshot in L1D — read only the
                                    // 3 scalars needed for TLS peek instead of copying all 32 bytes.
                                    // Otherwise `all_in_heap` guarantees 32 readable bytes in the immutable
                                    // transient table (prefetched at `i + 4`).
                                    let (w0, w1, w3_lo) = if looked_reused {
                                        unsafe {
                                            let rp = std::ptr::addr_of!((*records_ptr.add(i + 1)).0).cast::<u64>();
                                            (rp.read(), rp.add(1).read(), rp.add(3).read() as u32)
                                        }
                                    } else {
                                        let next_ptr = (req.table + u64::from(next_k) * 32) as *const [u64; 4];
                                        let next_rec = unsafe { next_ptr.read_unaligned() };
                                        prefetched_rec.write(next_rec);
                                        (next_rec[0], next_rec[1], next_rec[3] as u32)
                                    };
                                    let next_tls = if let Some((next_n, next_q, next_kept)) =
                                        stage_ctx.tls_peek_kept_for_raw(w0, w1, w3_lo)
                                    {
                                        self.seen.prefetch_slot(next_n);
                                        crate::descriptor::stage::prefetch_kept(next_kept);
                                        Some((next_q, next_kept))
                                    } else {
                                        None
                                    };
                                    prefetched_idx = i + 1;
                                    prefetched_tls = next_tls;
                                }
                            }
                            self.list_entry(
                                ctx,
                                in_range,
                                handle_k,
                                kind,
                                is_read,
                                None,
                                Some(&parsed),
                                stage_ctx,
                                None,
                                pre_tls,
                            )?
                        };
                        #[cfg(not(feature = "diagnostics"))]
                        let packed_for_cache = if in_range
                            && kind != ResourceType::Uav
                            && !entry.owed
                            && !entry.list_dynamic
                            && (entry.own == Own::None
                                || (entry.own == Own::Place
                                    && (entry.word & larp_shader::emit::CONSTANTS_IN_HEAP) != 0))
                        {
                            let p = pack_table_word_from(req.shifts, entry.word, req.pack_t252);
                            if i + 1 < n_entries {
                                prev_rec = Some((i, kind, is_read, entry, p));
                            }
                            Some(p)
                        } else {
                            prev_rec = None;
                            None
                        };
                        #[cfg(feature = "diagnostics")]
                        let packed_for_cache: Option<u32> = None;
                        (entry, packed_for_cache)
                    }
            };
            stage_domains |= entry.domain;
            if entry.owed {
                let w = (k as usize) >> 6;
                // SAFETY: `tablefill::entries` guarantees `k < count <= n_words`; checked before loop.
                unsafe { *owing_ptr.add(w) |= 1u64 << (k & 63) };
                owed += 1;
                owing_lo = owing_lo.min(w);
                owing_hi = owing_hi.max(w + 1);
            } else {
                lasts_mask |= entry.lasts.mask_bit();
            }
            let packed = packed_opt.unwrap_or_else(|| pack_table_word_from(req.shifts, entry.word, req.pack_t252));
            let entry_packed_shift = req.pack_t252 && word_has_packed_shift(packed);
            has_packed_shift |= entry_packed_shift;
            has_dynamic_slots |= !is_bytes && word_is_dynamic_slot(packed, title_null);
            words_or |= packed;
            let next_e = walked(e, &entry, is_bytes, entry_packed_shift);
            has_list_owned |= entry_is_list_owned(next_e);
            all_carriable &= entry_is_reuse_carriable(next_e);
            // SAFETY: `k < count <= n_words` and `i < n_entries`; all backing buffers checked before loop.
            unsafe {
                *words_ptr.add(k as usize) = packed;
                *at_ptr.add(k as usize) = i as u16 + 1;
                if !looked_reused {
                    std::ptr::addr_of_mut!((*records_ptr.add(i)).0).write(record);
                }
                *entries_ptr.add(i) = next_e;
            }
        }
        drop(_table_guard);
        if !looked_reused {
            // SAFETY: every index in `0..n_entries` was written above before completing the loop.
            unsafe { built.records.set_len(n_entries) };
        }
        built.owed = owed;
        built.stage_domains = stage_domains;
        built.has_packed_shift = has_packed_shift;
        built.has_dynamic_slots = has_dynamic_slots;
        built.shift_epoch = req.now_shift_epoch;
        built.has_list_owned = has_list_owned;
        built.has_fed_heap_ref = built.has_bytes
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
            (*req.now, count, req.layout, tablefill::layout_header(req.layout), true);
        built.set_mirror_fresh(mirror_epoch, req.first, if all_in_heap { count } else { 0 });
        if let Some((key, reads_mask)) = reuse_key
            && built.owed == 0
            && !built.has_bytes
            && !built.has_packed_shift
            && !built.has_list_owned
            && all_carriable
            && let Some(cache) = self.table_reuse.as_deref_mut()
        {
            let ins = table_reuse::KeptInsert {
                key,
                layout: req.layout,
                layout_hdr: built.layout_hdr,
                count,
                reads_mask,
                entries: &built.entries,
                words: built.word_slice(),
                at_slots: &built.at,
                chunk: built.chunk,
                offset: built.offset,
                ring_quad_abs: built.ring_quad_abs,
                lasts_mask: built.lasts_mask,
                stage_domains: built.stage_domains,
                has_dynamic_slots: built.has_dynamic_slots,
                has_fed_heap_ref: built.has_fed_heap_ref,
            };
            if looked_reused {
                cache.insert_with_records(ins, &built.records);
            } else {
                cache.insert(ins);
            }
        }
        tablefill_add(
            if matches!(req.described, Described::Persistent(_)) { N::BuiltPersistent } else { N::BuiltTransient },
            1,
        );
        tablefill_add(N::Entries, built.entries.len() as u64);
        tablefill_add(N::Bytes, built.bytes.len() as u64);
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
        tablefill_add(N::Retaken, 1);
        let stage_ctx = stage_ctx_ref(req.stage_ctx_cache, req.now.moved);
        let owing_words = built.word_len.div_ceil(64);
        if built.owing.len() != owing_words {
            replace_zero_u64_inline(&mut built.owing, owing_words);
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
        let mut has_dynamic_slots = false;
        let title_null = ctx.host.title_null();
        let mirror_epoch = ctx.host.dirty_ring().epoch();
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
                .filter(|r| r.0 != NO_RECORD)
                .map(|r| crate::descriptor::parse_raw_record(&r.0));
            let entry = self.list_entry(
                ctx,
                k < req.in_heap,
                req.table + u64::from(k) * 32,
                entry_kind(*e),
                read_k,
                kept,
                pre_parsed.as_ref(),
                stage_ctx,
                None,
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
            has_dynamic_slots |= word_is_dynamic_slot(packed, title_null);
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
                        replace_zero_u64_inline(&mut built.found, owing_words);
                    }
                    built.found[w] |= 1 << (k % 64);
                }
            } else {
                lasts_mask |= Lasts::mask_bit_of(next_e);
            }
        }
        built.has_packed_shift = has_packed_shift;
        built.has_dynamic_slots = has_dynamic_slots;
        built.shift_epoch = req.now_shift_epoch;
        built.has_list_owned = built.entries.iter().any(|&e| entry_is_list_owned(e));
        built.has_fed_heap_ref = built.has_bytes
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
        built.counts = *req.now;
        built.found.clear();
        built.set_mirror_fresh(mirror_epoch, req.first, if built.count <= req.in_heap { built.count } else { 0 });
        Some(true)
    }

    #[cold]
    #[inline(never)]
    fn stand_reowe_counts(built: &mut Built, now: &Counts) {
        use crate::tablefill::{self, N};
        // What lasted until a count that moved is owed again: bits
        // emptied, a write lock on a buffer object opened.
        let emptied = (built.counts.buffers, built.counts.textures) != (now.buffers, now.textures);
        let opened = built.counts.objects != now.objects;
        let need_emptied = emptied && (built.lasts_mask & LASTS_MASK_COUNTS) != 0;
        let need_opened = opened && (built.lasts_mask & LASTS_MASK_OPENING) != 0;
        if need_emptied || need_opened {
            if need_emptied {
                tablefill_add(N::Emptied, 1);
            }
            if need_opened {
                tablefill_add(N::Opened, 1);
            }
            let owing_words = built.word_len.div_ceil(64);
            if built.owing.len() != owing_words {
                replace_zero_u64_inline(&mut built.owing, owing_words);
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
        built.counts = *now;
    }

    /// Marks every entry in a cross-list reused persistent `Built` as `OWED` so
    /// the new `HostList` calls `read_entry -> readable()` (`hold_copy` / `shadow.refresh` /
    /// `list.uses`) on every entry its stages actually read while skipping `list_entry`
    /// and ReBAR upload completely (`V3-4.1`).
    #[cfg(not(feature = "diagnostics"))]
    #[cold]
    #[inline(never)]
    fn stand_reowe_all(built: &mut Built, now: &Counts) {
        let owing_words = built.word_len.div_ceil(64);
        if built.owing.len() != owing_words {
            replace_zero_u64_inline(&mut built.owing, owing_words);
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
        built.counts = *now;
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
        first: u32,
        writes: u64,
        now: &Counts,
        pack_t252: bool,
        now_shift_epoch: u64,
        built: &mut Built,
    ) -> bool {
        use crate::tablefill::N;
        let now_mirror_epoch = host.dirty_ring().epoch();
        let saved_mirror_epoch = *built.mirror_epoch.get_mut();
        if (built.stage_domains & crate::descriptor::stage::DOMAIN_SHARED_FRAMED) != 0
            || built.heap != heap_key
            || built.writes != writes
            || built.ring_quad_abs == 0
            || built.chunk == 0
            || built.chunk != crate::descriptor::indirection::slot_table_ring_chunk()
            || built.moved_stale(now.moved)
            || built.mirror_count == 0
            || !mirror_range_fresh_at(
                host.dirty_ring(),
                first,
                built.mirror_first,
                built.mirror_count,
                saved_mirror_epoch,
                now_mirror_epoch,
            )
            || !before_sized_for(
                built.count,
                built.entries.len(),
                built.records.len(),
                built.word_len,
                built.word_len,
            )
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
        let shifts_changed = if pack_t252 && built.shift_epoch != now_shift_epoch {
            if built.has_dynamic_slots {
                sync_built_packed_shifts(host, built, now_shift_epoch)
            } else {
                built.shift_epoch = now_shift_epoch;
                false
            }
        } else {
            false
        };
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
        *built.mirror_epoch.get_mut() = now_mirror_epoch;
        tablefill_add(N::Found, 1);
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
        now: &Counts,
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
                let stage_ctx = stage_ctx_ref(stage_ctx_cache, now.moved);
                let i = usize::from(built.at[k as usize]) - 1;
                let e = built.entries[i];
                let handle_k = table + u64::from(k) * 32;
                *worked += 1;
                let cached_raw = built.records.get(i);
                if (e & UNBUILT) != 0 {
                    let pre_parsed = cached_raw
                        .filter(|r| r.0 != NO_RECORD)
                        .map(|r| crate::descriptor::parse_raw_record(&r.0));
                    let mut entry_touched = false;
                    let Some(entry) = self.list_entry(
                        ctx,
                        k < in_heap,
                        handle_k,
                        entry_kind(e),
                        true,
                        None,
                        pre_parsed.as_ref(),
                        stage_ctx,
                        Some(&mut entry_touched),
                        None,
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
                    built.has_dynamic_slots |= word_is_dynamic_slot(packed, ctx.host.title_null());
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

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn stand_carry_unclean_loop<'a>(
        &mut self,
        ctx: &ListEntryCtx<'_>,
        host: &'a crate::descriptor::host::HostHeap,
        shifts_cache: &mut Option<&'a [std::sync::atomic::AtomicU8]>,
        built: &mut Built,
        stage_ctx_cache: &mut Option<crate::descriptor::stage::StageLookupCtx>,
        n_entries: usize,
        table: u64,
        first: u32,
        in_heap: u32,
        list_id: u64,
        now: &'a Counts,
        reads: &'a Reads<'a>,
        reads_single: bool,
        reads_bits0: u64,
        owing_words: usize,
        all_in_heap: bool,
        counts_clean: bool,
        shifts_clean: bool,
        emptied: bool,
        opened: bool,
        pack_t252: bool,
        unbuilt: bool,
        init_dynamic_slots: bool,
        touched_counts: &mut bool,
    ) -> Option<(u64, bool, bool, bool, bool, u8, usize, usize)> {
        let mut carry = CarryLoopState {
            shifts: get_shifts(shifts_cache, host, pack_t252),
            table,
            first,
            in_heap,
            list_id,
            now,
            reads,
            reads_single,
            reads_bits0,
            hv_range: None,
            title_null: host.title_null(),
            owing_words,
            owed: 0,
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
            has_dynamic_slots: init_dynamic_slots,
            changed: false,
            bytes_dirty: false,
            touched_counts: false,
        };
        let mut target = CarryTarget {
            words: &mut built.words,
            entries: &mut built.entries[..n_entries],
            records: &mut built.records[..n_entries],
            owing: &mut built.owing[..owing_words],
            found: &mut built.found,
            stage_domains: &mut built.stage_domains,
        };
        for i in 0..n_entries {
            self.stand_carry_entry_unclean(ctx, &mut target, stage_ctx_cache, &mut carry, i)?;
        }
        built.owed = carry.owed;
        *touched_counts |= carry.touched_counts;
        Some((
            carry.carried_slow,
            carry.changed,
            carry.bytes_dirty,
            carry.has_packed_shift,
            carry.has_dynamic_slots,
            carry.lasts_mask,
            carry.owing_lo,
            carry.owing_hi,
        ))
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
        now: &Counts,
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
        // `shift_slice` entry, so any concurrent `write_shift` either appears
        // now or leaves a newer epoch that forces `sync_built_packed_shifts` next (`#6436`).
        // Lazily resolve `host.shift_slice()` so standing hits and 100% carry hits
        // skip chasing the `Shifts` `Arc` cache line.
        let mut shifts_cache: Option<&[std::sync::atomic::AtomicU8]> = None;
        macro_rules! get_shifts {
            () => {
                get_shifts(&mut shifts_cache, host, pack_t252)
            };
        }
        let ctx = ListEntryCtx { list, host, heap_key, staged_here, stores };
        let stands_base = built.made
            && built.part == self.part
            && built.list == list_id
            && built.live == self.live.serial()
            && built.heap == heap_key
            && built.writes == writes;
        let now_mirror_epoch = if stands_base && built.mirror_count != 0 {
            host.dirty_ring().epoch()
        } else {
            0
        };
        let saved_mirror_epoch = *built.mirror_epoch.get_mut();
        let mirror_clean = stands_base
            && (built.mirror_count == 0
                || mirror_range_fresh_at(
                    host.dirty_ring(),
                    first,
                    built.mirror_first,
                    built.mirror_count,
                    saved_mirror_epoch,
                    now_mirror_epoch,
                ));
        let stands = stands_base && mirror_clean;
        // `V7-E3`: advance `mirror_epoch` when `[first .. first + count)` was
        // just proven clean against `now_mirror_epoch` so subsequent draws stay
        // on `stage_lists`'s O(1) `b.mirror_epoch == mirror_epoch` fast path and
        // never suffer spurious ring-wrap invalidation from unrelated mutations.
        if stands && built.mirror_count != 0 && saved_mirror_epoch != now_mirror_epoch {
            *built.mirror_epoch.get_mut() = now_mirror_epoch;
        }
        // Fast-return before syncing `self.seen` when the table already stands,
        // owes zero work, and passes `standing_invalidation_fresh` / `shift_epoch`.
        // Updating `built.counts = *now` when only ignored counts moved keeps
        // subsequent transient carries on the fast carry path.
        #[cfg(not(feature = "diagnostics"))]
        let inv_fresh = Self::standing_invalidation_fresh(built, now);
        #[cfg(feature = "diagnostics")]
        let inv_fresh = !built.moved_stale(now.moved) && built.counts == *now;
        if stands
            && built.owed == 0
            && inv_fresh
            && (!pack_t252 || !built.has_dynamic_slots || built.shift_epoch == now_shift_epoch)
        {
            if built.counts != *now {
                built.counts = *now;
            }
            if !built.found.is_empty() {
                built.found.clear();
            }
            tablefill_add(N::Found, 1);
            tablefill_add(N::Skipped, 1);
            return Some(touched_counts);
        }
        // Sync `seen` against `list` once per `stand()` so per-entry `ready_fast` /
        // `made_ready_fast` avoid ~40k/f redundant `refresh_key` / `texture_writes` loads.
        self.seen.refreshes_now(list);
        self.seen.textures_now(list);
        // The entries with a record: those in the heap ([`entries_in`]).
        let is_transient = matches!(described, Described::Transient(_));
        let in_heap = entries_in(heap, table);
        let title = |k: u32| (k < in_heap).then_some(first + k);
        let handle = |k: u32| table + u64::from(k) * 32;
        if stands_base && !mirror_clean {
            Self::stand_reowe_mirror_dirty_cold(host.dirty_ring().epoch(), built, first, in_heap, now);
        } else if !stands {
            #[cfg(not(feature = "diagnostics"))]
            let reused_persistent = matches!(described, Described::Persistent(_))
                && built.made
                && !built.has_list_owned
                && self.stand_try_reuse_persistent(
                    list,
                    host,
                    heap_key,
                    list_id,
                    first,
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
            let from_before = prior_ok && {
                let shape_ok = built.records.len() == built.entries.len()
                    && sized_for(built.count, built.word_len, built.word_len)
                    && built.word_len <= built.words.len()
                    && built.word_len <= built.at.len();
                if !shape_ok {
                    #[cold]
                    #[inline(never)]
                    fn warn_carried_shape_mismatch_cold(count: u32) {
                        once!(
                            count,
                            "descriptor tables: carried transient table shape mismatched its backing vectors; rebuilding"
                        );
                    }
                    warn_carried_shape_mismatch_cold(built.count);
                }
                shape_ok
            };
            built.made = false;
            built.found.clear();
            if from_before {
                let count = built.count;
                let mirror_epoch = host.dirty_ring().epoch();
                // What lasted until a count that moved is owed again by a
                // carried entry, as by a standing list's below.
                let emptied = (built.counts.buffers, built.counts.textures) != (now.buffers, now.textures);
                let opened = built.counts.objects != now.objects;
                let all_in_heap = count <= in_heap;
                let counts_clean = !emptied && !opened;
                let shifts_clean = !pack_t252 || !built.has_dynamic_slots || built.shift_epoch == now_shift_epoch;
                let owing_words = built.word_len.div_ceil(64);
                if built.owing.len() != owing_words {
                    replace_zero_u64_inline(&mut built.owing, owing_words);
                } else if built.owed > 0 {
                    zero_u64_inline(&mut built.owing[built.owing_lo..built.owing_hi]);
                }
                built.owed = 0;
                let n_entries = built.entries.len().min(built.records.len());
                debug_assert_eq!(built.records.len(), built.entries.len());
                let unbuilt = (bind_flags() & BIND_FLAG_UNBUILT) != 0;
                let fast_carry_ok =
                    all_in_heap && counts_clean && shifts_clean && !cfg!(feature = "diagnostics");
                let (reads_single, reads_bits0) = reads.fast_keys();
                let init_dynamic_slots = built.has_dynamic_slots;
                let (carried, changed, bytes_dirty, has_packed_shift, has_dynamic_slots, lasts_mask, owing_lo, owing_hi) = if fast_carry_ok {
                    // Tight Zen 4 Op-Cache fast carry loop: compare each 32-byte record
                    // directly via `record_eq_32_ptr` without copying `raw` on hits,
                    // defer changed unread entries inline, and lazily construct
                    // `CarryLoopState` only on the first miss.
                    assert!(
                        built.entries.len() >= n_entries
                            && built.records.len() >= n_entries
                            && built.owing.len() == owing_words
                    );
                    let mut carry_opt: Option<CarryLoopState<'_>> = None;
                    let mut fast_lasts_mask = 0u8;
                    let mut carried_or = 0u32;
                    let mut non_fast = 0u64;
                    let mut owed = 0u32;
                    let mut owing_lo = usize::MAX;
                    let mut owing_hi = 0usize;
                    let mut bytes_dirty = false;
                    let mut target = CarryTarget {
                        words: &mut built.words,
                        entries: &mut built.entries[..n_entries],
                        records: &mut built.records[..n_entries],
                        owing: &mut built.owing[..owing_words],
                        found: &mut built.found,
                        stage_domains: &mut built.stage_domains,
                    };
                    let mut entries_ptr = target.entries.as_mut_ptr();
                    let mut records_ptr = target.records.as_mut_ptr();
                    let mut owing_ptr = target.owing.as_mut_ptr();
                    for j in 0..n_entries.min(4) {
                        // SAFETY: `j < n_entries <= entries.len()`; `all_in_heap` holds inside `fast_carry_ok`.
                        let next_k = unsafe { (*entries_ptr.add(j)) & tablefill::INDEX };
                        prefetch_t0((table + u64::from(next_k) * 32) as *const u8);
                    }
                    for i in 0..n_entries {
                        if i + 4 < n_entries {
                            // SAFETY: `i + 4 < n_entries <= entries.len()`.
                            let next_k = unsafe { (*entries_ptr.add(i + 4)) & tablefill::INDEX };
                            prefetch_t0((table + u64::from(next_k) * 32) as *const u8);
                        }
                        // SAFETY: `i < n_entries <= entries.len() == records.len()`.
                        let old = unsafe { *entries_ptr.add(i) };
                        let k = old & tablefill::INDEX;
                        debug_assert!((k as usize) < built.word_len);
                        let src_ptr = (table + u64::from(k) * 32) as *const [u64; 4];
                        // SAFETY: `i < n_entries <= records.len()`.
                        let rec_ptr = unsafe { records_ptr.add(i) };
                        // SAFETY: `rec_ptr` is in-bounds and `all_in_heap` guarantees 32 readable bytes at `src_ptr`.
                        let same_record = unsafe { record_eq_32_ptr(rec_ptr, src_ptr) };
                        if same_record {
                            if (old & (ENTRY_CARRIABLE | OWED)) == ENTRY_CARRIABLE {
                                carried_or |= old;
                                fast_lasts_mask |= Lasts::mask_bit_of(old);
                                continue;
                            }
                            let carriable = (old & ENTRY_CARRIABLE) != 0;
                            if carriable || ((old & UNBUILT) != 0 && !reads.has_fast(reads_single, reads_bits0, k)) {
                                if carriable {
                                    carried_or |= old;
                                }
                                let w = (k as usize) >> 6;
                                // SAFETY: `matches_transient_fast` guarantees `k < count <= word_len`; `owing.len() == owing_words`.
                                unsafe { *owing_ptr.add(w) |= 1u64 << (k & 63) };
                                owed += 1;
                                owing_lo = owing_lo.min(w);
                                owing_hi = owing_hi.max(w + 1);
                                continue;
                            }
                        }
                        non_fast += 1;
                        // Hold stack-local `raw_buf` as `[u64; 4]` (align 8, not 32B `RawRecord`)
                        // only when `!same_record`; on `same_record == true`, pass `None` so
                        // `(*rec_ptr).0` is never copied onto the stack.
                        let raw_buf: [u64; 4];
                        let record_opt: Option<&[u64; 4]> = if same_record {
                            None
                        } else {
                            // SAFETY: `all_in_heap` guarantees 32 readable bytes at `src_ptr`.
                            raw_buf = unsafe { src_ptr.read_unaligned() };
                            Some(&raw_buf)
                        };
                        let miss_flags = if let Some(raw) = record_opt {
                            if unbuilt {
                                let mb = crate::descriptor::stage::is_carried_bytes_raw(raw);
                                if !mb && !reads.has_fast(reads_single, reads_bits0, k) {
                                    bytes_dirty |= (old & ENTRY_BYTES) != 0;
                                    let w = (k as usize) >> 6;
                                    // SAFETY: `k < count <= word_len` and `i < n_entries`.
                                    unsafe {
                                        *owing_ptr.add(w) |= 1u64 << (k & 63);
                                        (*rec_ptr).0 = *raw;
                                        *entries_ptr.add(i) = mark_unbuilt(old);
                                    }
                                    owed += 1;
                                    owing_lo = owing_lo.min(w);
                                    owing_hi = owing_hi.max(w + 1);
                                    continue;
                                }
                                carry_miss_precheck_flags(mb)
                            } else {
                                CARRY_MISS_IN_RANGE
                            }
                        } else if (old & UNBUILT) != 0 {
                            CARRY_MISS_IN_RANGE | CARRY_MISS_READ_TRUE
                        } else {
                            CARRY_MISS_IN_RANGE
                        };
                        let c = match carry_opt {
                            Some(ref mut c) => c,
                            ref mut slot @ None => init_fast_carry_state(
                                slot,
                                host,
                                &mut shifts_cache,
                                &FastCarryInit {
                                    table,
                                    first,
                                    in_heap,
                                    list_id,
                                    now,
                                    reads: &reads,
                                    reads_single,
                                    reads_bits0,
                                    owing_words,
                                    pack_t252,
                                    unbuilt,
                                    init_dynamic_slots,
                                },
                            ),
                        };
                        c.owed = owed;
                        c.owing_lo = owing_lo;
                        c.owing_hi = owing_hi;
                        c.bytes_dirty = bytes_dirty;
                        self.stand_carry_entry_miss(&ctx, &mut target, stage_ctx_cache, c, i, old, miss_flags, record_opt)?;
                        owed = c.owed;
                        owing_lo = c.owing_lo;
                        owing_hi = c.owing_hi;
                        bytes_dirty = c.bytes_dirty;
                        // Re-read slice pointers from local `target` (never from heap `Box<Built>`).
                        entries_ptr = target.entries.as_mut_ptr();
                        records_ptr = target.records.as_mut_ptr();
                        owing_ptr = target.owing.as_mut_ptr();
                    }
                    built.owed = owed;
                    let carried_packed = pack_t252 && (carried_or & ENTRY_PACKED_SHIFT) != 0;
                    if let Some(c) = carry_opt {
                        touched_counts |= c.touched_counts;
                        (
                            (n_entries as u64 - non_fast) + c.carried_slow,
                            c.changed,
                            bytes_dirty,
                            c.has_packed_shift || carried_packed,
                            c.has_dynamic_slots,
                            c.lasts_mask | fast_lasts_mask,
                            owing_lo,
                            owing_hi,
                        )
                    } else {
                        (
                            n_entries as u64 - non_fast,
                            false,
                            bytes_dirty,
                            carried_packed,
                            init_dynamic_slots,
                            fast_lasts_mask,
                            owing_lo,
                            owing_hi,
                        )
                    }
                } else {
                    self.stand_carry_unclean_loop(
                        &ctx,
                        host,
                        &mut shifts_cache,
                        built,
                        stage_ctx_cache,
                        n_entries,
                        table,
                        first,
                        in_heap,
                        list_id,
                        now,
                        &reads,
                        reads_single,
                        reads_bits0,
                        owing_words,
                        all_in_heap,
                        counts_clean,
                        shifts_clean,
                        emptied,
                        opened,
                        pack_t252,
                        unbuilt,
                        init_dynamic_slots,
                        &mut touched_counts,
                    )?
                };
                built.has_packed_shift = has_packed_shift;
                built.has_dynamic_slots = has_dynamic_slots;
                if bytes_dirty {
                    #[cold]
                    #[inline(never)]
                    fn rebuild_built_bytes_cold(built: &mut Built) {
                        built.clear_bytes();
                        for idx in 0..built.entries.len() {
                            let e = built.entries[idx];
                            if (e & ENTRY_BYTES) != 0 {
                                built.push_byte_slot((e & crate::tablefill::INDEX) as TableSlot);
                            }
                        }
                    }
                    rebuild_built_bytes_cold(built);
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
                    // `from_before` only runs for `Described::Transient` (`layout != 0`);
                    // `has_list_owned` and `has_fed_heap_ref` are only consulted for
                    // `Described::Persistent` tables.
                    debug_assert!(is_transient);
                    built.slot_chunk = 0;
                    built.slot_mask = 0;
                    (built.chunk, built.offset, built.ring_quad_abs) =
                        self.put(list, heap_key, host, built.word_slice())?;
                }
                (built.part, built.list, built.live, built.heap, built.writes) =
                    (self.part, list_id, self.live.serial(), heap_key, writes);
                // `from_before` already verified `built.layout_hdr` matched `layout`.
                (built.counts, built.count, built.layout, built.made) = (*now, count, layout, true);
                built.set_mirror_fresh(mirror_epoch, first, if all_in_heap { count } else { 0 });
                tablefill_add(N::BuiltTransient, 1);
                tablefill_add(N::Entries, built.entries.len() as u64);
                tablefill_add(N::Bytes, built.bytes.len() as u64);
                tablefill_add(N::Carries, 1);
                tablefill_add(N::Carried, carried);
                tablefill_add(N::CarriesInPlace, u64::from(!changed));
                // (The work owed by the carried entries this stage reads: below,
                // as a standing list's; not that of the entries found anew,
                // whose work this build did.)
            } else {
                let mut req = StandBuildReq {
                    shifts: get_shifts!(),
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
                shifts: get_shifts!(),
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
            if built.has_dynamic_slots {
                self.stand_sync_shifts_cold(list, heap_key, host, built, now_shift_epoch)?;
            } else {
                built.shift_epoch = now_shift_epoch;
            }
        }
        if built.counts != *now {
            Self::stand_reowe_counts(built, now);
        }
        // Nothing owed by any entry: nothing to read.
        if built.owed == 0 {
            if !built.found.is_empty() {
                built.found.clear();
            }
            if stands {
                tablefill_add(N::Found, 1);
                tablefill_add(N::Skipped, 1);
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
            let stage_ctx = stage_ctx_ref(stage_ctx_cache, now.moved);
            let base = at as u32 * 64;
            let mut cleared = 0u64;
            while both != 0 {
                let bit = both.trailing_zeros();
                both &= both - 1;
                if both != 0 {
                    let next_k = (base + both.trailing_zeros()) as usize;
                    if let Some(p) = built.at.get(next_k) {
                        prefetch_t0(std::ptr::from_ref(p));
                    }
                    if let Some(w) = built.words.get(next_k) {
                        prefetch_t0(std::ptr::from_ref(w));
                    }
                }
                let k = base + bit;
                let i = usize::from(built.at[k as usize]) - 1;
                let e = built.entries[i];
                worked += 1;
                let cached_raw = built.records.get(i);
                if (e & UNBUILT) != 0 {
                    let pre_parsed = cached_raw
                        .filter(|r| r.0 != NO_RECORD)
                        .map(|r| crate::descriptor::parse_raw_record(&r.0));
                    let mut entry_touched = false;
                    let Some(entry) = self.list_entry(
                        &ctx,
                        k < in_heap,
                        handle(k),
                        entry_kind(e),
                        true,
                        None,
                        pre_parsed.as_ref(),
                        stage_ctx,
                        Some(&mut entry_touched),
                        None,
                    ) else {
                        built.made = false;
                        return None;
                    };
                    touched_counts |= entry_touched;
                    let packed = pack_table_word_from(get_shifts!(), entry.word, pack_t252);
                    let entry_packed_shift = pack_t252 && word_has_packed_shift(packed);
                    rebuilt |= packed != built.words[k as usize];
                    built.words[k as usize] = packed;
                    built.has_packed_shift |= entry_packed_shift;
                    built.has_dynamic_slots |= word_is_dynamic_slot(packed, ctx.host.title_null());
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
                get_shifts!(),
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
            tablefill_add(N::Found, 1);
        } else {
            tablefill_add(N::Worked, 1);
            tablefill_add(N::WorkedEntries, worked);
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
        use crate::tablefill::N;
        let found = if was_bytes {
            bytes_word(list, host, handle, entry_kind(old))
        } else {
            let stage_ctx = crate::descriptor::stage::StageLookupCtx::capture(crate::descriptor::stage::moved_domains());
            let ctx = ListEntryCtx { list, host, heap_key, staged_here, stores: true };
            self.list_entry(&ctx, title.is_some(), handle, entry_kind(old), false, None, None, &stage_ctx, None, None)
                .filter(|e| e.own == Own::of(old))
                .map(|e| pack_table_word(host, e.word, packed_t252_fast()))
        };
        tablefill_add(N::CarryCompared, 1);
        if found == Some(word) {
            return;
        }
        // A slot of a set of views of per-frame memory that ended (a new
        // frame began, or the set was full): a build makes the view again
        // in the thread's new set, and the list's word shows the same view
        // until the list ends (`stage::moved`), as a standing list's does.
        if !was_bytes && Own::of(old) == Own::None && crate::descriptor::stage::of_ended_set(word) {
            tablefill_add(N::CarrySetEnded, 1);
            return;
        }
        tablefill_add(N::CarryDifferent, 1);
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
            let record = match crate::descriptor::read_parsed_record(handle).1 {
                crate::descriptor::ParsedRecord::Staged(r) => Some(r),
                _ => None,
            };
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
        cached_raw: Option<&RawRecord>,
        stage_ctx: &crate::descriptor::stage::StageLookupCtx,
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
            Some(raw) if raw.0 != NO_RECORD => crate::descriptor::parse_raw_record(&raw.0),
            _ => crate::descriptor::read_parsed_record(handle).1,
        };
        match parsed {
            ParsedRecord::Staged(r) => {
                if let Some(n) = numbered {
                    #[cfg(feature = "diagnostics")]
                    let named = self.seen.is_named(n);
                    #[cfg(not(feature = "diagnostics"))]
                    let named = pre_named;
                    match stage::read_staged_ctx(&r, word, self.live.as_live(), stage_ctx, |_texture| {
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
                            let res = readable_staged(
                                list,
                                kind,
                                &taken,
                                stores,
                                &mut self.cast_use_dirty,
                                &mut self.cast_use,
                                &mut self.fed_held_list,
                                #[cfg(not(feature = "diagnostics"))]
                                &mut self.readable_cache,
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
                warn_empty_table_entry_cold();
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

    #[inline(always)]
    fn seen_ready_of_slot(
        s: SeenSlot,
        kind: ResourceType,
        texture: bool,
        list_epoch: u16,
        buf_epoch: u16,
        tex_epoch: u16,
        obj_epoch: u16,
    ) -> Option<Lasts> {
        if texture {
            if kind != ResourceType::Srv {
                return None;
            }
            if (s.list_gen & (LIST_EPOCH_MASK | LIST_TEX_PERM)) == (list_epoch | LIST_TEX_PERM) {
                return Some(Lasts::List);
            }
            (s.aux_gen == tex_epoch).then_some(Lasts::Counts)
        } else if kind == ResourceType::Uav {
            if (s.list_gen & (LIST_EPOCH_MASK | LIST_OWNED_WRITE)) == (list_epoch | LIST_OWNED_WRITE) {
                return Some(Lasts::List);
            }
            ((s.buf_gen & (BUF_EPOCH_MASK | BUF_WRITE)) == (buf_epoch | BUF_WRITE))
                .then_some(Lasts::Counts)
        } else {
            if (s.list_gen & (LIST_EPOCH_MASK | LIST_OWNED_READ)) == (list_epoch | LIST_OWNED_READ) {
                return Some(Lasts::List);
            }
            if s.aux_gen == obj_epoch {
                return Some(Lasts::Opening);
            }
            ((s.buf_gen & (BUF_EPOCH_MASK | BUF_READ)) == (buf_epoch | BUF_READ))
                .then_some(Lasts::Counts)
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn write_seen_named_and_ready(
        slot: &mut SeenSlot,
        live_epoch: u16,
        list_epoch: u16,
        buf_epoch: u16,
        tex_epoch: u16,
        obj_epoch: u16,
        texture: bool,
        steady: Option<Steady>,
    ) {
        let live_gen = live_epoch | if texture { LIVE_TEX_BIT } else { 0 };
        // Zero all readiness epochs whenever `n` is named in a fresh `live` serial
        // so stale `aux_gen`/`list_gen`/`buf_gen` values from a prior `live` can never alias.
        let (list_gen, buf_gen, aux_gen) = match steady {
            None => (0, 0, 0),
            Some(Steady::Held { writes }) => {
                (list_epoch | LIST_OWNED_READ | if writes { LIST_OWNED_WRITE } else { 0 }, 0, 0)
            }
            Some(Steady::Object) => (0, 0, obj_epoch),
            Some(Steady::Read) => (0, buf_epoch | BUF_READ, 0),
            Some(Steady::Any) => (0, buf_epoch | BUF_READ | BUF_WRITE, if texture { tex_epoch } else { 0 }),
            Some(Steady::Texture) => (0, 0, tex_epoch),
            Some(Steady::ListTexture) => (list_epoch | LIST_TEX_PERM, 0, 0),
        };
        *slot = SeenSlot { live_gen, list_gen, buf_gen, aux_gen };
    }

    #[inline(always)]
    fn write_seen_made_ready(
        slot: &mut SeenSlot,
        list_epoch: u16,
        buf_epoch: u16,
        tex_epoch: u16,
        obj_epoch: u16,
        steady: Steady,
    ) {
        match steady {
            Steady::Held { writes } => {
                let flags = LIST_OWNED_READ | if writes { LIST_OWNED_WRITE } else { 0 };
                let prev = if (slot.list_gen & LIST_EPOCH_MASK) == list_epoch { slot.list_gen } else { list_epoch };
                slot.list_gen = prev | flags;
            }
            Steady::Object => {
                slot.aux_gen = obj_epoch;
            }
            Steady::Read => {
                let prev = if (slot.buf_gen & BUF_EPOCH_MASK) == buf_epoch { slot.buf_gen } else { buf_epoch };
                slot.buf_gen = prev | BUF_READ;
            }
            Steady::Any => {
                slot.buf_gen = buf_epoch | BUF_READ | BUF_WRITE;
                if (slot.live_gen & LIVE_TEX_BIT) != 0 {
                    slot.aux_gen = tex_epoch;
                }
            }
            Steady::Texture => {
                slot.aux_gen = tex_epoch;
            }
            Steady::ListTexture => {
                let prev = if (slot.list_gen & LIST_EPOCH_MASK) == list_epoch { slot.list_gen } else { list_epoch };
                slot.list_gen = prev | LIST_TEX_PERM;
            }
        }
    }

    #[inline(always)]
    fn steady_allows_ready(steady: Steady, texture: bool, kind: ResourceType) -> Option<Lasts> {
        // Branchless 4-bit mask:
        //   bit 0: !texture && kind != Uav
        //   bit 1: !texture && kind == Uav
        //   bit 2:  texture && kind == Srv
        //   bit 3:  texture && kind != Srv
        let tex = u8::from(texture);
        let sub = (tex & u8::from(kind != ResourceType::Srv))
            | ((tex ^ 1) & u8::from(kind == ResourceType::Uav));
        let case_bit = 1u8 << ((tex << 1) | sub);
        let allow_mask = match steady {
            Steady::Any => 0b0111u8,
            Steady::Texture | Steady::ListTexture => 0b0100u8,
            Steady::Held { writes } => 0b0001u8 | (u8::from(writes) << 1),
            Steady::Object | Steady::Read => 0b0001u8,
        };
        ((allow_mask & case_bit) != 0).then(|| steady.lasts())
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn finish_staged_body(
        list: &HostList,
        stores: bool,
        kind: ResourceType,
        read: bool,
        taken: &crate::descriptor::stage::Taken,
        was_named: bool,
        is_numbered: bool,
        cast_use_dirty: &mut bool,
        cast_use: &mut CastUse,
        fed_held_list: &mut u64,
        #[cfg(not(feature = "diagnostics"))] readable_cache: &mut ReadableL1Cache,
        touched_counts: Option<&mut bool>,
    ) -> (Entry, bool, bool, Option<Steady>) {
        use crate::descriptor::stage::Found;
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        if let Some(t) = touched_counts {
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
        count_view(match (taken.made, taken.found) {
            (true, _) => Sight::Made,
            (false, Found::Table) => Sight::Table,
            (false, Found::Carried) => Sight::Carried,
            (false, Found::Fallback) => Sight::Fallback,
        });
        count_view(if was_named { Sight::Repeat } else { Sight::First });
        let res = if read {
            readable_staged(
                list,
                kind,
                taken,
                stores,
                cast_use_dirty,
                cast_use,
                fed_held_list,
                #[cfg(not(feature = "diagnostics"))]
                readable_cache,
            )
        } else {
            None
        };
        let uav_tex = read && kind == ResourceType::Uav && taken.has_texture();
        let steady_to_store = if why == 0 { res } else { None };
        let texture = taken.is_texture();
        let ready = if is_numbered {
            steady_to_store.and_then(|steady| Self::steady_allows_ready(steady, texture, kind))
        } else {
            None
        };
        #[cfg(feature = "diagnostics")]
        {
            drawstat::add(drawstat::LIST_STAGED, 1);
            drawstat::add(drawstat::CONSTANTS_OTHER_RECORD, u64::from(kind == ResourceType::Cbv));
        }
        let entry = Entry {
            word: taken.logical_index(),
            owed: ready.is_none(),
            lasts: ready.unwrap_or(Lasts::Counts),
            own: Own::None,
            domain: taken.domain,
            list_dynamic: false,
        };
        (entry, uav_tex, texture, steady_to_store)
    }

    #[cold]
    #[inline(never)]
    fn stand_reowe_mirror_dirty_cold(
        mirror_epoch: u64,
        built: &mut Built,
        first: u32,
        in_heap: u32,
        now: &Counts,
    ) {
        use crate::tablefill;
        // `V5-D4` safe fallback: either a slot inside `[first .. first + count)` was
        // mutated in `HostHeap` or `MirrorDirtyRing` overflowed/wrapped. Re-owe all
        // entries so every read slot re-verifies against live host views and advance
        // `mirror_epoch` so subsequent binds return to the O(1) fast path.
        let owing_words = built.word_len.div_ceil(64);
        if built.owing.len() != owing_words {
            replace_zero_u64_inline(&mut built.owing, owing_words);
        }
        built.owed = 0;
        built.owing_lo = usize::MAX;
        built.owing_hi = 0;
        built.lasts_mask = 0;
        for e in &mut built.entries {
            *e |= OWED | UNBUILT;
            let k = (*e & tablefill::INDEX) as usize;
            let w = k / 64;
            built.owing[w] |= 1 << (k % 64);
            built.owed += 1;
            built.owing_lo = built.owing_lo.min(w);
            built.owing_hi = built.owing_hi.max(w + 1);
        }
        if built.owed == 0 {
            built.owing_lo = 0;
            built.owing_hi = 0;
        }
        built.counts = *now;
        built.set_mirror_fresh(mirror_epoch, first, if built.count <= in_heap { built.count } else { 0 });
    }

    #[cfg_attr(feature = "diagnostics", allow(dead_code))]
    #[inline(always)]
    fn seen_entry_unread(seen: &Seen, word: u32, domain: u8, kind: ResourceType, n: usize) -> Entry {
        let s = seen.slot(n);
        let ready = if (s.live_gen & LIVE_EPOCH_MASK) == seen.live_epoch {
            Self::seen_ready_of_slot(
                s,
                kind,
                (s.live_gen & LIVE_TEX_BIT) != 0,
                seen.list_epoch,
                seen.buf_epoch,
                seen.tex_epoch,
                seen.obj_epoch,
            )
        } else {
            None
        };
        Entry {
            word,
            owed: ready.is_none(),
            lasts: ready.unwrap_or(Lasts::Counts),
            own: Own::None,
            domain,
            list_dynamic: false,
        }
    }

    #[cold]
    #[inline(never)]
    fn finish_uav_tex_seen_cold(
        &mut self,
        list: &HostList,
        n: usize,
        named: bool,
        texture: bool,
        steady_to_store: Option<Steady>,
    ) {
        self.seen.textures_now(list);
        if !named {
            self.seen.mark_named_and_ready(n, texture, steady_to_store);
        } else if let Some(steady) = steady_to_store {
            self.seen.made_ready_fast(n, steady);
        }
    }

    #[cold]
    #[inline(never)]
    fn list_entry_read_parsed_cold(handle: u64) -> crate::descriptor::ParsedRecord {
        crate::descriptor::read_parsed_record(handle).1
    }

    #[cold]
    #[inline(never)]
    fn list_entry_unstaged_cold(
        &mut self,
        ctx: &ListEntryCtx<'_>,
        parsed: &crate::descriptor::ParsedRecord,
        kind: ResourceType,
        read: bool,
        kept: Option<(Own, u32)>,
        touched_counts: Option<&mut bool>,
    ) -> Option<Entry> {
        use crate::descriptor::ParsedRecord;
        let cold_view = match parsed {
            ParsedRecord::Staged(r) => {
                let view = crate::descriptor::view_from_record(r);
                #[cfg(feature = "diagnostics")]
                if view.as_ref().is_some_and(|v| !matches!(v, View::Constant(..))) {
                    crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::LIST_ELSEWHERE, 1);
                }
                ColdEntryView::View(view)
            }
            ParsedRecord::Constant(address, size) => ColdEntryView::View(Some(View::Constant(*address, *size))),
            ParsedRecord::Empty => ColdEntryView::View(None),
        };
        let mut cold = ListEntryCold { kind, read, kept, touched_counts };
        self.list_entry_cold(ctx, &mut cold, cold_view)
    }

    #[cfg(any(not(feature = "diagnostics"), test))]
    #[inline(always)]
    fn list_entry_fast_skip(
        q: crate::descriptor::stage::Quick,
        kind: ResourceType,
        fed_held_list: u64,
        list_id: u64,
    ) -> bool {
        q.has_fast_skip()
            && (q.of_nothing()
                || (q.list_steady_tex() && kind == ResourceType::Srv)
                || (q.fed_held_read() && kind != ResourceType::Uav && fed_held_list == list_id))
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn list_entry(
        &mut self,
        ctx: &ListEntryCtx<'_>,
        in_range: bool,
        handle: u64,
        kind: ResourceType,
        read: bool,
        kept: Option<(Own, u32)>,
        pre_parsed: Option<&crate::descriptor::ParsedRecord>,
        stage_ctx: &crate::descriptor::stage::StageLookupCtx,
        touched_counts: Option<&mut bool>,
        pre_tls: Option<(crate::descriptor::stage::Quick, *const crate::descriptor::stage::Kept)>,
    ) -> Option<Entry> {
        use crate::descriptor::{ParsedRecord, stage};
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        let &ListEntryCtx { list, host, staged_here, stores, .. } = ctx;
        if !in_range {
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::LIST_NULL, 1);
            return Some(Entry {
                word: host.title_null(),
                owed: false,
                lasts: Lasts::List,
                own: Own::None,
                domain: 0,
                list_dynamic: false,
            });
        }
        let owned_parsed;
        let parsed = match pre_parsed {
            Some(p) => p,
            None => {
                owned_parsed = Self::list_entry_read_parsed_cold(handle);
                &owned_parsed
            }
        };
        // A buffer view the stage reads left null: counted by why for the
        // stage's program (`crate::nullviews`).
        #[cfg(feature = "diagnostics")]
        crate::nullviews::clear();
        let ParsedRecord::Staged(r) = parsed else {
            return self.list_entry_unstaged_cold(ctx, parsed, kind, read, kept, touched_counts);
        };
        if !staged_here {
            return self.list_entry_unstaged_cold(ctx, parsed, kind, read, kept, touched_counts);
        }
        // Converge Path 1 (`pre_tls`) and Path 2 (`quick_lookup_ctx`) onto a single
        // `finish_staged_body` + `Seen` write tail so `list_entry` expands it once
        // instead of three times (Zen 4 Op-Cache / L1I density).
        let (taken, deferred_tls, seen_target): (
            stage::Taken,
            Option<stage::DeferredTlsPut>,
            Option<(usize, *mut SeenSlot, bool, SeenEpochs)>,
        );
        if let Some((q, kept_ptr)) = pre_tls {
            let n = q.pre_n as usize;
            debug_assert_eq!(stage_ctx.numbered(q.index), Some(n));
            #[cfg(not(feature = "diagnostics"))]
            if Self::list_entry_fast_skip(q, kind, self.fed_held_list, list.id()) {
                return Some(Entry {
                    word: q.index,
                    owed: false,
                    lasts: Lasts::List,
                    own: Own::None,
                    domain: q.domain,
                    list_dynamic: false,
                });
            }
            #[cfg(not(feature = "diagnostics"))]
            if !read {
                return Some(Self::seen_entry_unread(&self.seen, q.index, q.domain, kind, n));
            }
            let epochs = self.seen.epochs();
            let slot = self.seen.slot_mut(n);
            let s = *slot;
            let named = (s.live_gen & LIVE_EPOCH_MASK) == epochs.live;
            if named {
                let ready = Self::seen_ready_of_slot(
                    s,
                    kind,
                    (s.live_gen & LIVE_TEX_BIT) != 0,
                    epochs.list,
                    epochs.buf,
                    epochs.tex,
                    epochs.obj,
                );
                #[cfg(not(feature = "diagnostics"))]
                let hit = ready.is_some();
                #[cfg(feature = "diagnostics")]
                let hit = ready.is_some() || !read;
                if hit {
                    #[cfg(feature = "diagnostics")]
                    {
                        self.repeat_checked(list, r, read && !q.texture);
                        drawstat::add(drawstat::LIST_STAGED, 1);
                        drawstat::add(drawstat::CONSTANTS_OTHER_RECORD, u64::from(kind == ResourceType::Cbv));
                    }
                    count_view(Sight::Table);
                    count_view(Sight::Repeat);
                    return Some(Entry {
                        word: q.index,
                        owed: ready.is_none(),
                        lasts: ready.unwrap_or(Lasts::Counts),
                        own: Own::None,
                        domain: q.domain,
                        list_dynamic: false,
                    });
                }
            }
            #[cfg(feature = "diagnostics")]
            if !named && !read {
                // Keep exact diagnostics first-sight `Seen` marking when `!read`.
                *slot = SeenSlot {
                    live_gen: epochs.live | if q.texture { LIVE_TEX_BIT } else { 0 },
                    list_gen: 0,
                    buf_gen: 0,
                    aux_gen: 0,
                };
                count_view(Sight::Table);
                count_view(Sight::First);
                drawstat::add(drawstat::LIST_STAGED, 1);
                drawstat::add(drawstat::CONSTANTS_OTHER_RECORD, u64::from(kind == ResourceType::Cbv));
                return Some(Entry {
                    word: q.index,
                    owed: true,
                    lasts: Lasts::Counts,
                    own: Own::None,
                    domain: q.domain,
                    list_dynamic: false,
                });
            }
            let slot_ptr: *mut SeenSlot = slot;
            taken = stage::take_kept_hint_fast(kept_ptr, q.domain, stage_ctx);
            debug_assert_eq!(taken.index(), q.index);
            deferred_tls = None;
            seen_target = Some((n, slot_ptr, named, epochs));
        } else {
            // Path 2: inline `quick_lookup_ctx` + inline `finish_take_hint_fast` for
            // `Kept` / verified `TableEntry` / `PlacedEntry`; only the `None` miss
            // falls into `#[cold] #[inline(never)] list_entry_take_cold`.
            let stage::QuickLookup::Hit(q, hint) = stage::quick_lookup_ctx(r, stage_ctx) else {
                return self.list_entry_take_cold(
                    ctx,
                    r,
                    kind,
                    read,
                    kept,
                    stage_ctx,
                    (0, 0, 0),
                    touched_counts,
                );
            };
            #[cfg(not(feature = "diagnostics"))]
            {
                if Self::list_entry_fast_skip(q, kind, self.fed_held_list, list.id()) {
                    if !matches!(hint, stage::QuickHint::None | stage::QuickHint::Kept(_)) {
                        stage_ctx.cache_quick_hint(&hint);
                    }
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
            match stage_ctx.numbered(q.index) {
                Some(n) => {
                    self.seen.prefetch_slot(n);
                    // Hoist `!read` fast exit before `prefetch_kept`, `slot_mut`, and
                    // `finish_take_hint_fast`: reads `Seen` without allocating a page or
                    // dirtying cache lines when `!named`.
                    #[cfg(not(feature = "diagnostics"))]
                    if !read {
                        if !matches!(hint, stage::QuickHint::None | stage::QuickHint::Kept(_)) {
                            stage_ctx.cache_quick_hint(&hint);
                        }
                        return Some(Self::seen_entry_unread(&self.seen, q.index, q.domain, kind, n));
                    }
                    // `quick_lookup_ctx` already prefetched `kept` for `TableEntry`/`PlacedEntry`;
                    // only `QuickHint::Kept` (from `tls_get`) still needs `prefetch_kept`.
                    // `self.seen.prefetch_slot(n)` was already fired above so both misses overlap.
                    if let stage::QuickHint::Kept(k) = hint {
                        #[cfg(feature = "diagnostics")]
                        if read {
                            stage::prefetch_kept(k);
                        }
                        #[cfg(not(feature = "diagnostics"))]
                        stage::prefetch_kept(k);
                    }
                    let epochs = self.seen.epochs();
                    let slot = self.seen.slot_mut(n);
                    let s = *slot;
                    let named = (s.live_gen & LIVE_EPOCH_MASK) == epochs.live;
                    if named {
                        let ready = Self::seen_ready_of_slot(
                            s,
                            kind,
                            (s.live_gen & LIVE_TEX_BIT) != 0,
                            epochs.list,
                            epochs.buf,
                            epochs.tex,
                            epochs.obj,
                        );
                        #[cfg(not(feature = "diagnostics"))]
                        let hit = ready.is_some();
                        #[cfg(feature = "diagnostics")]
                        let hit = ready.is_some() || !read;
                        if hit {
                            if !matches!(hint, stage::QuickHint::None | stage::QuickHint::Kept(_)) {
                                stage_ctx.cache_quick_hint(&hint);
                            }
                            #[cfg(feature = "diagnostics")]
                            {
                                self.repeat_checked(list, r, read && !q.texture);
                                drawstat::add(drawstat::LIST_STAGED, 1);
                                drawstat::add(drawstat::CONSTANTS_OTHER_RECORD, u64::from(kind == ResourceType::Cbv));
                            }
                            count_view(if q.carried { Sight::Carried } else { Sight::Table });
                            count_view(Sight::Repeat);
                            return Some(Entry {
                                word: q.index,
                                owed: ready.is_none(),
                                lasts: ready.unwrap_or(Lasts::Counts),
                                own: Own::None,
                                domain: q.domain,
                                list_dynamic: false,
                            });
                        }
                    }
                    let slot_ptr: *mut SeenSlot = slot;
                    let Some((t, d)) = stage::finish_take_hint_fast(r, stage_ctx, &hint) else {
                        return self.list_entry_take_cold(
                            ctx,
                            r,
                            kind,
                            read,
                            kept,
                            stage_ctx,
                            (q.index, n, if named { 2 } else { 1 }),
                            touched_counts,
                        );
                    };
                    debug_assert_eq!(t.index(), q.index);
                    taken = t;
                    deferred_tls = d;
                    seen_target = Some((n, slot_ptr, named, epochs));
                }
                None => {
                    #[cfg(not(feature = "diagnostics"))]
                    if !read {
                        if !matches!(hint, stage::QuickHint::None) {
                            if !matches!(hint, stage::QuickHint::Kept(_)) {
                                stage_ctx.cache_quick_hint(&hint);
                            }
                            return Some(Entry {
                                word: q.index,
                                owed: true,
                                lasts: Lasts::Counts,
                                own: Own::None,
                                domain: q.domain,
                                list_dynamic: false,
                            });
                        }
                        return self.list_entry_take_cold(
                            ctx,
                            r,
                            kind,
                            false,
                            kept,
                            stage_ctx,
                            (0, 0, 0),
                            touched_counts,
                        );
                    }
                    if let stage::QuickHint::Kept(k) = hint {
                        #[cfg(feature = "diagnostics")]
                        if read {
                            stage::prefetch_kept(k);
                        }
                        #[cfg(not(feature = "diagnostics"))]
                        stage::prefetch_kept(k);
                    }
                    let Some((t, d)) = stage::finish_take_hint_fast(r, stage_ctx, &hint) else {
                        return self.list_entry_take_cold(
                            ctx,
                            r,
                            kind,
                            read,
                            kept,
                            stage_ctx,
                            (0, 0, 0),
                            touched_counts,
                        );
                    };
                    taken = t;
                    deferred_tls = d;
                    seen_target = None;
                }
            }
        }
        let (is_numbered, was_named) = match seen_target {
            Some((_, _, named, ..)) => (true, named),
            None => (false, false),
        };
        #[cfg(not(feature = "diagnostics"))]
        let finish_read = true;
        #[cfg(feature = "diagnostics")]
        let finish_read = read;
        let (entry, uav_tex, texture, steady_to_store) = Self::finish_staged_body(
            list,
            stores,
            kind,
            finish_read,
            &taken,
            was_named,
            is_numbered,
            &mut self.cast_use_dirty,
            &mut self.cast_use,
            &mut self.fed_held_list,
            #[cfg(not(feature = "diagnostics"))]
            &mut self.readable_cache,
            touched_counts,
        );
        if let Some((n, slot_ptr, named, epochs)) = seen_target {
            if uav_tex {
                self.finish_uav_tex_seen_cold(list, n, named, texture, steady_to_store);
            } else {
                // SAFETY: `slot_ptr` came from `self.seen.slot_mut(n)` earlier in this call;
                // neither `finish_take_hint_fast` nor `finish_staged_body` touches `self.seen`,
                // and `Box<[SeenSlot; SEEN_PAGE_LEN]>` heap storage never moves.
                let slot = unsafe { &mut *slot_ptr };
                if !named {
                    Self::write_seen_named_and_ready(
                        slot,
                        epochs.live,
                        epochs.list,
                        epochs.buf,
                        epochs.tex,
                        epochs.obj,
                        texture,
                        steady_to_store,
                    );
                } else if let Some(steady) = steady_to_store {
                    Self::write_seen_made_ready(slot, epochs.list, epochs.buf, epochs.tex, epochs.obj, steady);
                }
            }
        } else if uav_tex {
            self.seen.textures_now(list);
        }
        if let Some(d) = deferred_tls {
            stage_ctx.commit_deferred_tls(d);
        }
        Some(entry)
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn list_entry_take_cold(
        &mut self,
        ctx: &ListEntryCtx<'_>,
        r: &crate::descriptor::Record,
        kind: ResourceType,
        read: bool,
        kept: Option<(Own, u32)>,
        stage_ctx: &crate::descriptor::stage::StageLookupCtx,
        known_seen: (u32, usize, u8),
        touched_counts: Option<&mut bool>,
    ) -> Option<Entry> {
        use crate::descriptor::stage::{self, Got};
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        let &ListEntryCtx { list, stores, .. } = ctx;
        let mut taken_out = std::mem::MaybeUninit::<stage::Taken>::uninit();
        let mut cold_got = std::mem::MaybeUninit::<Got>::uninit();
        if stage::finish_take_ctx_slow(r, self.live.as_live(), stage_ctx, &mut taken_out, &mut cold_got) {
            // SAFETY: `finish_take_ctx_slow` initializes `taken_out` whenever it returns `true`.
            let taken = unsafe { taken_out.assume_init() };
            #[cfg(not(feature = "diagnostics"))]
            if read {
                taken.prefetch_target();
            }
            let index = taken.logical_index();
            let (n, was_named) = if known_seen.2 != 0 && index == known_seen.0 {
                (Some(known_seen.1), known_seen.2 == 2)
            } else if let Some(n) = stage_ctx.numbered(index) {
                let (named, ready) = self.seen.named_and_ready(n, kind);
                if named && let Some(lasts) = ready {
                    count_view(match (taken.made, taken.found) {
                        (true, _) => Sight::Made,
                        (false, stage::Found::Table) => Sight::Table,
                        (false, stage::Found::Carried) => Sight::Carried,
                        (false, stage::Found::Fallback) => Sight::Fallback,
                    });
                    count_view(Sight::Repeat);
                    if let Some(t) = touched_counts {
                        *t = true;
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        drawstat::add(drawstat::LIST_STAGED, 1);
                        drawstat::add(drawstat::CONSTANTS_OTHER_RECORD, u64::from(kind == ResourceType::Cbv));
                    }
                    return Some(Entry {
                        word: index,
                        owed: false,
                        lasts,
                        own: Own::None,
                        domain: taken.domain,
                        list_dynamic: false,
                    });
                }
                (Some(n), named)
            } else {
                (None, false)
            };
            let (entry, uav_tex, texture, steady_to_store) = Self::finish_staged_body(
                list,
                stores,
                kind,
                read,
                &taken,
                was_named,
                n.is_some(),
                &mut self.cast_use_dirty,
                &mut self.cast_use,
                &mut self.fed_held_list,
                #[cfg(not(feature = "diagnostics"))]
                &mut self.readable_cache,
                touched_counts,
            );
            if uav_tex {
                self.seen.textures_now(list);
            }
            if let Some(n) = n {
                if !was_named {
                    self.seen.mark_named_and_ready(n, texture, steady_to_store);
                } else if let Some(steady) = steady_to_store {
                    self.seen.made_ready_fast(n, steady);
                }
            }
            return Some(entry);
        }
        // SAFETY: `finish_take_ctx_slow` initializes `cold_got` with a
        // non-`Staged` `Got` variant whenever it returns `false`.
        let cold_view = match unsafe { cold_got.assume_init() } {
            Got::Direct(view) | Got::Other(view) => ColdEntryView::View(Some(view)),
            Got::Refused(view) => ColdEntryView::Refused(view),
            Got::Gone => ColdEntryView::View(None),
            Got::Staged(_) => unreachable!("cold_got only holds non-Staged variants"),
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
        let mut parsed_view: Option<Option<View>> = None;
        if cacheable && let Some(&(index, held_list)) = self.byte_views.get(&(heap_key, raw)) {
            if held_list == list_id {
                return Some(index);
            }
            // Mid-list cut onto a new `HostList`: the single slot & held resource still
            // stand for this submission, so only re-note readability on the new host list.
            let view = view_from_parsed(crate::descriptor::parse_raw_record(&raw));
            if let Some(view) = view {
                let steady = readable(list, kind, &view, None, stores, &mut self.cast_use_dirty, &mut self.cast_use, &mut self.fed_held_list);
                if matches!(steady, Some(Steady::Held { .. } | Steady::Any)) {
                    if let Some(entry) = self.byte_views.get_mut(&(heap_key, raw)) {
                        entry.1 = list_id;
                    }
                }
                return Some(index);
            }
            parsed_view = Some(None);
        }
        let view = if let Some(cached) = parsed_view {
            cached
        } else if raw != NO_RECORD {
            view_from_parsed(crate::descriptor::parse_raw_record(&raw))
        } else {
            view_from_parsed(crate::descriptor::read_parsed_record(handle).1)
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
        tablefill_add(crate::tablefill::N::ByteViews, 1);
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
        let Some(taken) = crate::descriptor::stage::find(r, self.live.as_live()) else {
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

    /// Per-list lookup/allocation for the null 256-byte structured UAV slot used by
    /// NVIDIA NVAPI `op98` extension shaders (`u127, space99`).
    fn nvapi_extn_slot(
        &mut self,
        key: (usize, usize),
        make: impl FnOnce(&mut Self) -> Option<u32>,
    ) -> Option<u32> {
        if let Some(&index) = self.nvapi_views.as_deref().and_then(|views| views.get(&key)) {
            return Some(index);
        }
        let index = make(self)?;
        let views = self.nvapi_views.get_or_insert_with(Box::default);
        views.retain(|&(addr, _), _| addr != key.0);
        views.insert(key, index);
        Some(index)
    }

    /// A single dynamic slot of the view heap `heap_key`
    /// for this list, taken [`DEFAULT_SINGLES_AT_ONCE`] at a time and held with the
    /// list's other dynamic slots until its submission has run.
    fn single(&mut self, heap_key: usize, host: &crate::descriptor::host::HostHeap) -> Option<u32> {
        if self.singles.0 != heap_key {
            self.singles = (heap_key, Vec::new());
        }
        if let Some(index) = self.singles.1.pop() {
            return Some(index);
        }
        let batch = DEFAULT_SINGLES_AT_ONCE;
        let (first, n) = match host.dynamic(batch) {
            Some(first) => (first, batch),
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

    #[cold]
    #[inline(never)]
    fn log_ui_half_mismatch_cold(&self) {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            for (slot, record) in self.target_views.iter().enumerate() {
                if let Some(tex) = crate::resource::host_resource(record.resource) {
                    // SAFETY: live D3D12 resource.
                    let d = unsafe { tex.GetDesc() };
                    tracing::warn!(
                        slot,
                        res = format_args!("{:#x}", record.resource as usize),
                        halved = crate::ui_half::is_halved(tex),
                        w = d.Width,
                        h = d.Height,
                        fmt = d.Format.0,
                        flags = d.Flags.0,
                        mips = d.MipLevels,
                        view_fmt = record.desc().map_or(0, |vd| vd.Format.0),
                        "interface targets mismatch: RTV"
                    );
                }
            }
            if let Some(record) = self.depth_view
                && let Some(tex) = crate::resource::host_resource(record.resource)
            {
                // SAFETY: live D3D12 resource.
                let d = unsafe { tex.GetDesc() };
                tracing::warn!(
                    res = format_args!("{:#x}", record.resource as usize),
                    halved = crate::ui_half::is_halved(tex),
                    w = d.Width,
                    h = d.Height,
                    fmt = d.Format.0,
                    flags = d.Flags.0,
                    mips = d.MipLevels,
                    view_fmt = record.depth_desc().map_or(0, |vd| vd.Format.0),
                    "interface targets mismatch: DSV"
                );
            }
        });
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
                    && !(is_quiet_frame() && larp_core::NATIVE_OUTPUT.get().is_some())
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
            if let Some(m) = self.ia_mirror.as_deref_mut() {
                m.forget_vb();
            }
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
            let movie = if hud.is_none() && frontend.is_none() {
                self.movie_in_shape(list)
            } else {
                None
            };
            // SAFETY: an open list with everything set.
            if prepared.is_some_and(|p| p.any_stores) {
                list.bump_indirect_epoch();
                list.note_prior_gpu_write();
                self.clear_all_indirect_caches();
            }
            // Evaluate full-RT overwrite proof BEFORE tainting bound targets (`FN2-MEM.5`).
            // Fast-skips in 2 loads once the bound RT/DSV set was already tainted on this list epoch.
            if crate::barriers::discard_zero::dag_overwrite_elide_enabled()
                && self.targets_need_discard_taint(list)
            {
                let mut proven_rt0 = false;
                if hud.is_none()
                    && frontend.is_none()
                    && movie.is_none()
                    && let Some(p) = prepared
                    && is_fullscreen_draw(
                        count,
                        instances,
                        self.topology == RECTANGLES,
                        rect_mode,
                        vertices,
                    )
                {
                    proven_rt0 = self.try_record_full_overwrite_draw(list, p, true);
                }
                self.taint_bound_targets_for_discard(list, proven_rt0);
            }
            list.note_draw_work(writes_uav);
            self.sent.sync_cbvs(list, false);
            crate::query::before_draw(list);
            unsafe {
                list.list
                    .DrawInstanced(count, instances, from, first_instance)
            };
            if pass_hoist_should_latch_drawn(
                mdei_pass_hoist_mode(),
                prepared.is_some_and(|p| p.any_stores || p.any_uav_writes),
            ) {
                self.pass_has_drawn = true;
            }
            if hud.is_some() { self.emit_scissors(list, &self.scissors); }
            if frontend.is_some() || movie.is_some() {
                self.emit_viewports(list, &self.viewports);
            }
            #[cfg(feature = "diagnostics")]
            crate::passrec::after(list, recorded);
            #[cfg(feature = "diagnostics")]
            self.cells_after(list, cells);
            #[cfg(feature = "diagnostics")]
            self.note_views(list, false, None);
            self.note_drawn();
            if crate::rrraw::armed() && count == 3 && instances == 1 {
                self.raw_trace_drawn(list);
            }
            self.after_composite(list);
        }
        self.queried(list, ran);
        if !ran {
            record_missing_draw_drop(prepared.is_none(), self.pipeline);
        }
    }

    #[inline(always)]
    pub(super) fn targets_need_discard_taint(&self, list: &HostList) -> bool {
        let list_ptr = list as *const HostList as usize;
        let epoch = list.discard_acq_epoch();
        self.discard_tainted_list != list_ptr || self.discard_tainted_epoch != epoch
    }

    /// Records resource-targeted fail-closed discard taints for every currently bound
    /// RTV (optionally skipping RT0 when just proven by a fullscreen opaque draw) and
    /// DSV, leaving unrelated pending `RENDER_TARGET`/`DEPTH_STENCIL_WRITE` discards
    /// untouched (`FN2-MEM.5` cross-list overwrite elision).
    #[cold]
    #[inline(never)]
    pub(super) fn taint_bound_targets_for_discard(&mut self, list: &HostList, skip_rt0: bool) {
        let start = usize::from(skip_rt0);
        let mut resources = [0usize; 9];
        let mut n = 0usize;
        for record in self.target_views.iter().skip(start) {
            if n < 8
                && let Some(tex) = crate::resource::host_resource(record.resource)
            {
                resources[n] = tex.as_raw() as usize;
                n += 1;
            }
        }
        if let Some(record) = self.depth_view
            && let Some(tex) = crate::resource::host_resource(record.resource)
        {
            resources[n] = tex.as_raw() as usize;
            n += 1;
        }
        if n > 0 {
            crate::barriers::graph::taint_pending_discards_for_resources_on(list, &resources[..n]);
        }
        if !skip_rt0 {
            self.discard_tainted_list = list as *const HostList as usize;
            self.discard_tainted_epoch = list.discard_acq_epoch();
        }
    }

    /// V7-E2 / FN2-MEM.5 (`LARP_DAG_OVERWRITE_ELIDE=1`, strictly default OFF & fail-closed):
    /// invokes `barriers::graph::record_full_overwrite_draw_on` only when a single
    /// non-MSAA RT with full viewport/scissor receives a fullscreen opaque unmasked draw
    /// backed by immutable `HostPipeline` proof fields (`rt0_color_write_mask == 0xF`,
    /// `!rt0_blend_enabled`, `!logic_op_enabled`, `no_depth_stencil_reject`, `no_shader_discard`).
    #[cold]
    #[inline(never)]
    fn try_record_full_overwrite_draw(
        &self,
        list: &HostList,
        p: &HostPipeline,
        is_fullscreen: bool,
    ) -> bool {
        if !full_overwrite_draw_eligible(
            is_fullscreen,
            p.samples,
            p.alpha_blend,
            p.rt0_blend_enabled,
            p.logic_op_enabled,
            p.rt0_color_write_mask,
            p.no_depth_stencil_reject,
            p.no_shader_discard,
            self.target_views.len(),
            self.viewports.len(),
            self.scissors.len(),
        ) {
            return false;
        }
        let record = self.target_views[0];
        let Some(texture) = crate::resource::host_resource(record.resource) else {
            return false;
        };
        // SAFETY: live host texture.
        let tex_desc = unsafe { texture.GetDesc() };
        if tex_desc.MipLevels != 1 || tex_desc.DepthOrArraySize != 1 || tex_desc.SampleDesc.Count != 1 {
            return false;
        }
        let vp = self.viewports[0];
        let sc = self.scissors[0];
        let w = tex_desc.Width as f32;
        let h = tex_desc.Height as f32;
        let full_vp_sc = vp.TopLeftX <= 0.0
            && vp.TopLeftY <= 0.0
            && vp.Width >= w
            && vp.Height >= h
            && sc.left <= 0
            && sc.top <= 0
            && sc.right >= tex_desc.Width as i32
            && sc.bottom >= tex_desc.Height as i32;
        let full_rtv_desc = match record.desc() {
            None => true,
            Some(d) => match d.ViewDimension {
                D3D12_RTV_DIMENSION_TEXTURE2D => {
                    let t2 = unsafe { d.Anonymous.Texture2D };
                    t2.MipSlice == 0 && t2.PlaneSlice == 0
                }
                _ => false,
            },
        };
        if !full_vp_sc || !full_rtv_desc {
            return false;
        }
        crate::barriers::graph::record_full_overwrite_draw_on(
            list,
            texture.as_raw() as usize,
            tex_desc.Format.0 as u32,
            crate::barriers::WHOLE,
            (tex_desc.Width as u32, tex_desc.Height),
            tex_desc.SampleDesc.Count,
            full_vp_sc,
            p.alpha_blend || p.rt0_blend_enabled || p.logic_op_enabled,
            p.rt0_color_write_mask,
            p.no_depth_stencil_reject,
            p.no_shader_discard,
            is_fullscreen,
            true,
        ) > 0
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

    /// `W11A++-16` (`L7-slaktarnvi fc59215`): pillar-boxes fullscreen Bink movies
    /// to a centered 16:9 viewport with black sidebars on native ultrawide outputs
    /// (`21:9` / `32:9`) during quiet frames (`<= 300` draws), leaving in-world TV
    /// movies untouched.
    fn movie_in_shape(&self, list: &HostList) -> Option<D3D12_VIEWPORT> {
        if !bink_pillarbox_enabled() {
            return None;
        }
        larp_core::NATIVE_OUTPUT.get()?;
        note_draw_frame(crate::frame::current(), DRAWN.load(Ordering::Relaxed));
        if !is_quiet_frame() || self.depth != 0 {
            return None;
        }
        let &[target] = self.targets.as_slice() else {
            return None;
        };
        let resource = crate::resource::host_copy_made(target as This)?;
        // SAFETY: shared host copy remains live for this query.
        let desc = unsafe { resource.texture.GetDesc() };
        let (width, height) = (desc.Width as f32, desc.Height as f32);
        let [viewport] = self.viewports.as_slice() else {
            return None;
        };
        if (viewport.TopLeftX, viewport.TopLeftY, viewport.Width, viewport.Height)
            != (0.0, 0.0, width, height)
        {
            return None;
        }
        let (left, inner) = centred_16_9_viewport((width, height))?;
        let mut srvs: [(u32, u32, i32); 16] = [(0, 0, 0); 16];
        let mut srv_n = 0usize;
        for root in self.roots_ref(false) {
            let Root::Table(table) = *root else { continue };
            for k in 0..8u64 {
                if srv_n >= srvs.len() {
                    break;
                }
                let Some(View::Shader(source, _)) =
                    table.checked_add(32 * k).and_then(crate::descriptor::view)
                else {
                    continue;
                };
                if let Some(copy) = crate::resource::host_copy_made(source as This) {
                    // SAFETY: shared host copy remains live for this query.
                    let d = unsafe { copy.texture.GetDesc() };
                    srvs[srv_n] = (d.Width as u32, d.Height, d.Format.0);
                    srv_n += 1;
                }
            }
        }
        if !srvs_look_like_bink_movie(&srvs[..srv_n]) {
            return None;
        }
        let rtv = *self.scratch.rtvs.first()?;
        let right = left + inner;
        let sides = [
            RECT { left: 0, top: 0, right: left as i32, bottom: height as i32 },
            RECT { left: right as i32, top: 0, right: width as i32, bottom: height as i32 },
        ];
        // SAFETY: open list; target RTV handle was bound on this pass.
        unsafe { list.list.ClearRenderTargetView(rtv, &[0.0, 0.0, 0.0, 1.0], Some(&sides)) };
        let shown = D3D12_VIEWPORT { TopLeftX: left, Width: inner, ..*viewport };
        viewports(list, &[shown]);
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| {
            tracing::info!(
                target = format_args!("{width}x{height}"),
                inner = format_args!("{inner}x{height}"),
                "ultrawide: fullscreen Bink movie pillar-boxed to centered 16:9 with black sidebars"
            );
        });
        Some(shown)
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
                    thread_local! {
                        static RECT_SRC: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
                    }
                    let len = n * 3 * stride;
                    let ok = RECT_SRC.with_borrow_mut(|src| {
                        src.clear();
                        src.reserve(len);
                        let copied = piece.with_source(from, len, || {
                            crate::safecopy::copy_known(from as *const u8, src.as_mut_ptr(), len).then_some(())
                        });
                        if copied.is_some() {
                            // SAFETY: `copy_known` returned `true` after writing all `len` bytes
                            // into capacity reserved by `src.clear(); src.reserve(len)`.
                            unsafe { src.set_len(len) };
                            crate::primitive::expand_rects(src.as_slice(), dst, stride, &elements);
                            true
                        } else {
                            false
                        }
                    });
                    if !ok {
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
            if self.hud_viewport().is_none()
                && !(is_quiet_frame() && larp_core::NATIVE_OUTPUT.get().is_some())
                && self.try_direct_mdei(list, p, exec_kind, true, args)
            {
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
            let movie = if hud.is_none() {
                self.movie_in_shape(list)
            } else {
                None
            };
            // SAFETY: an open list with everything set.
            if p.any_stores {
                list.bump_indirect_epoch();
                list.note_prior_gpu_write();
                self.clear_all_indirect_caches();
            }
            // Evaluate full-RT overwrite proof BEFORE tainting bound targets (`FN2-MEM.5`).
            // Fast-skips in 2 loads once the bound RT/DSV set was already tainted on this list epoch.
            if crate::barriers::discard_zero::dag_overwrite_elide_enabled()
                && self.targets_need_discard_taint(list)
            {
                let mut proven_rt0 = false;
                if hud.is_none()
                    && movie.is_none()
                    && is_fullscreen_draw(
                        indices,
                        instances,
                        self.topology == RECTANGLES,
                        p.rects,
                        indices,
                    )
                {
                    proven_rt0 = self.try_record_full_overwrite_draw(list, p, true);
                }
                self.taint_bound_targets_for_discard(list, proven_rt0);
            }
            list.note_draw_work(writes_uav);
            self.sent.sync_cbvs(list, false);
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
            if pass_hoist_should_latch_drawn(mdei_pass_hoist_mode(), p.any_stores || p.any_uav_writes) {
                self.pass_has_drawn = true;
            }
            if hud.is_some() {
                self.emit_scissors(list, &self.scissors);
            }
            if hud.is_some() || movie.is_some() {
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
            record_missing_draw_drop(prepared.is_none(), self.pipeline);
        }
    }
}


/// Native Windows NVIDIA Blackwell receives `Wait::BlackwellDofAfter` (`UAV -> SRV` /
/// `ALL_SHADING`, `47-clancy-larp dc046a0`, W11A-6); Wine and non-Blackwell keep
/// `compute_uav_sync`.
#[inline]
fn blackwell_dof_barrier_for(is_blackwell: bool, on_wine: bool) -> bool {
    is_blackwell && !on_wine
}

#[cold]
#[inline(never)]
fn post_temporal_sync_cold(list: &HostList, ser_dispatched: bool) {
    if ser_dispatched {
        crate::barriers::raytracing_uav_sync(list);
        return;
    }
    let is_blackwell = crate::host::host().is_some_and(|h| h.is_nvidia_blackwell());
    if blackwell_dof_barrier_for(is_blackwell, crate::host::on_wine()) {
        crate::barriers::wait(list, crate::barriers::Wait::BlackwellDofAfter);
    } else {
        crate::barriers::compute_uav_sync(list);
    }
}

/// Orders `CS_DistanceWindowEmissivesCulling` (`a1f6cdf8874960a9`) UAV writes before
/// later queue work (`02-larpcity e06dad52`, W11A-5; `V5-A2` scoped buffer barriers
/// when exact output buffers are captured, fail-closed to global `Wait::WindowVisibility`).
#[cold]
#[inline(never)]
fn order_window_visibility_cold(list: &HostList, bufs: &[*mut std::ffi::c_void]) {
    if bufs.is_empty() {
        crate::barriers::wait(list, crate::barriers::Wait::WindowVisibility);
    } else {
        crate::barriers::window_visibility_buffers(list, bufs);
    }
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| tracing::info!("window visibility: ordered culling dispatch writes on the GPU"));
}

/// Invalidates any published `rr::hit` snapshot for `frame` if a `RESOLVE` dispatch
/// returns early before `rr::hit::snapshot` takes ownership (`57-larp-more-better af6892c`).
struct RrResolveGuard(Option<u64>);

#[cold]
#[inline(never)]
fn invalidate_rr_resolve_cold(frame: u64) {
    crate::rr::hit::invalidate_for_frame(frame);
}

impl Drop for RrResolveGuard {
    #[inline(always)]
    fn drop(&mut self) {
        if let Some(frame) = self.0 {
            invalidate_rr_resolve_cold(frame);
        }
    }
}

#[inline]
fn view_from_parsed(parsed: crate::descriptor::ParsedRecord) -> Option<View> {
    match parsed {
        crate::descriptor::ParsedRecord::Staged(r) => crate::descriptor::view_from_record(&r),
        crate::descriptor::ParsedRecord::Constant(a, s) => Some(View::Constant(a, s)),
        crate::descriptor::ParsedRecord::Empty => None,
    }
}

#[inline]
fn read_staged_or_view(live: &crate::descriptor::stage::Live, handle: u64) -> Option<View> {
    match crate::descriptor::read_parsed_record(handle).1 {
        crate::descriptor::ParsedRecord::Staged(r) => crate::descriptor::stage::find(&r, live)
            .map(|taken| taken.view().clone())
            .or_else(|| crate::descriptor::view_from_record(&r)),
        crate::descriptor::ParsedRecord::Constant(a, s) => Some(View::Constant(a, s)),
        crate::descriptor::ParsedRecord::Empty => None,
    }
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
        let view = heap.index(handle).and_then(|_| read_staged_or_view(live, handle));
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

/// Maximum byte length of a raw/structured SRV forced off unbounded `BYTES_IN_HEAP`
/// onto a bounded placed SRV (one 64 B RT instance row; `W37-A12`, ref `20-tequila 849b966e`).
const MAX_BOUNDED_RAW_SRV_BYTES: u32 = 64;

#[inline(always)]
const fn force_bounded_raw_srv(srv: bool, len: u32) -> bool {
    srv && len >= 1 && len <= MAX_BOUNDED_RAW_SRV_BYTES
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
    let srv = kind == ResourceType::Srv;
    // Small raw/structured SRVs (1..=64 B, e.g. a single 64 B RT hit-shading instance row)
    // must bind a bounded placed SRV instead of unbounded `BYTES_IN_HEAP`, preventing
    // neighbor-heap reads on dispatches and shared persistent tables (`W37-A12`).
    if force_bounded_raw_srv(srv, r.carried[0]) {
        return None;
    }
    let (at, len) = crate::descriptor::stage::carried_bytes_with_placed(r, placed_active)?;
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

/// Specialized [`walked`] for `BYTES_IN_HEAP` entries (`Own::Place`, `owed = false`,
/// `Lasts::List`, `is_bytes = true`, `packed_shift = false`, `list_dynamic = false`).
#[inline(always)]
const fn walked_bytes(entry: u32) -> u32 {
    entry
        & !(3 << OWN_SHIFT
            | OWED
            | 3 << LASTS_SHIFT
            | ENTRY_CARRIABLE
            | ENTRY_BYTES
            | UNBUILT
            | ENTRY_PACKED_SHIFT
            | ENTRY_LIST_DYNAMIC)
        | (Own::Place as u32) << OWN_SHIFT
        | (Lasts::List as u32) << LASTS_SHIFT
        | ENTRY_CARRIABLE
        | ENTRY_BYTES
}

impl Built {
    /// Whether the entry at slot `k` of the table is owed.
    fn owes(&self, k: u32) -> bool {
        self.owing.get(k as usize / 64).is_some_and(|w| w & 1 << (k % 64) != 0)
    }

    /// Records the `HostHeap::dirty_ring()` epoch and contiguous title-slot range
    /// `[first .. first + count)` verified for this table (`V5-D4`).
    #[inline]
    fn set_mirror_fresh(&mut self, epoch: u64, first: u32, count: u32) {
        *self.mirror_epoch.get_mut() = epoch;
        self.mirror_first = first;
        self.mirror_count = count;
    }

    /// O(1) CL1-only mirror freshness fast check for the `stage_lists` fast loop:
    /// returns `Some(true)` when empty or already verified at `now_mirror_epoch`,
    /// `Some(false)` when `mirror_first != first`, and `None` when the caller must
    /// fall back to [`Self::mirror_fresh_advance_slow`] to scan `dirty_ring`.
    #[cfg(any(not(feature = "diagnostics"), test))]
    #[inline(always)]
    fn mirror_fresh_fast(&self, first: u32, now_mirror_epoch: u64) -> Option<bool> {
        if self.mirror_count == 0 {
            return Some(true);
        }
        if self.mirror_first != first {
            return Some(false);
        }
        (self.mirror_epoch.load(std::sync::atomic::Ordering::Relaxed) == now_mirror_epoch)
            .then_some(true)
    }

    #[cfg(any(not(feature = "diagnostics"), test))]
    #[cold]
    #[inline(never)]
    fn mirror_fresh_advance_slow(
        &self,
        dirty_ring: &crate::descriptor::mirror::MirrorDirtyRing,
        first: u32,
        now_mirror_epoch: u64,
    ) -> bool {
        self.mirror_fresh_advance(dirty_ring, first, now_mirror_epoch)
    }

    /// Checks `[first .. first + mirror_count)` freshness against a caller-captured
    /// `now_mirror_epoch` (captured **before** calling this method!) and advances
    /// `self.mirror_epoch` in-place via `Relaxed` store when proven clean so
    /// subsequent `stage_lists` calls hit the O(1) equality fast path without
    /// silently skipping mutations that occur during the ring check.
    #[inline]
    fn mirror_fresh_advance(
        &self,
        dirty_ring: &crate::descriptor::mirror::MirrorDirtyRing,
        first: u32,
        now_mirror_epoch: u64,
    ) -> bool {
        if self.mirror_count == 0 {
            return true;
        }
        if self.mirror_first != first {
            return false;
        }
        let saved_epoch = self.mirror_epoch.load(std::sync::atomic::Ordering::Relaxed);
        if saved_epoch == now_mirror_epoch {
            return true;
        }
        if mirror_range_fresh_at(
            dirty_ring,
            first,
            self.mirror_first,
            self.mirror_count,
            saved_epoch,
            now_mirror_epoch,
        ) {
            self.mirror_epoch
                .store(now_mirror_epoch, std::sync::atomic::Ordering::Relaxed);
            true
        } else {
            false
        }
    }
}

/// Pure `V5-D4`/`V7-E3` freshness predicate backed by [`crate::descriptor::mirror::MirrorDirtyRing`],
/// reusing a caller-captured `now_epoch` (`Acquire`) to avoid redundant atomic loads.
#[inline]
fn mirror_range_fresh_at(
    ring: &crate::descriptor::mirror::MirrorDirtyRing,
    first: u32,
    saved_first: u32,
    saved_count: u32,
    saved_epoch: u64,
    now_epoch: u64,
) -> bool {
    if saved_count == 0 {
        return true;
    }
    if saved_first != first {
        return false;
    }
    saved_epoch == now_epoch || ring.is_range_clean_at(first, saved_count, saved_epoch, now_epoch)
}

/// Pure `V5-D4` freshness predicate backed by [`crate::descriptor::mirror::MirrorDirtyRing`].
#[cfg(test)]
#[inline]
fn mirror_range_fresh(
    ring: &crate::descriptor::mirror::MirrorDirtyRing,
    first: u32,
    saved_first: u32,
    saved_count: u32,
    saved_epoch: u64,
) -> bool {
    if saved_count == 0 {
        return true;
    }
    if saved_first != first {
        return false;
    }
    ring.is_range_clean(first, saved_count, saved_epoch)
}

/// Pure `FN2-MEM.5` fullscreen draw classifier covering fullscreen triangles
/// (`count == 3`) and single fullscreen `RECTANGLES` (`orig_count == 3`).
/// Rejects arbitrary 4- or 6-vertex opaque quads/billboards/decals that may
/// cover only a sub-rectangle of the RT even with depth/blend off.
#[inline]
fn is_fullscreen_draw(
    count: u32,
    instances: u32,
    is_rect_topo: bool,
    rect_mode: crate::pipeline::host::RectMode,
    orig_count: u32,
) -> bool {
    instances == 1
        && (count == 3
            || (is_rect_topo
                && rect_mode != crate::pipeline::host::RectMode::None
                && orig_count == 3))
}

/// Pure `FN2-MEM.5` draw-level gate for `State::try_record_full_overwrite_draw`.
/// Does NOT reject a bound DSV (`depth != 0`) because `no_depth_stencil_reject`
/// already proves depth/stencil testing cannot reject any pixel; allows multiple
/// bound viewports/scissors as long as slot 0 exists (coverage checked separately).
#[inline]
#[allow(clippy::too_many_arguments)]
fn full_overwrite_draw_eligible(
    is_fullscreen: bool,
    samples: u32,
    alpha_blend: bool,
    rt0_blend_enabled: bool,
    logic_op_enabled: bool,
    rt0_color_write_mask: u8,
    no_depth_stencil_reject: bool,
    no_shader_discard: bool,
    num_rts: usize,
    num_viewports: usize,
    num_scissors: usize,
) -> bool {
    is_fullscreen
        && samples == 1
        && full_overwrite_pso_eligible(
            alpha_blend,
            rt0_blend_enabled,
            logic_op_enabled,
            rt0_color_write_mask,
            no_depth_stencil_reject,
            no_shader_discard,
        )
        && num_rts == 1
        && num_viewports >= 1
        && num_scissors >= 1
}

/// Pure `FN2-MEM.5` PSO gate for `State::try_record_full_overwrite_draw`.
#[inline]
fn full_overwrite_pso_eligible(
    alpha_blend: bool,
    rt0_blend_enabled: bool,
    logic_op_enabled: bool,
    rt0_color_write_mask: u8,
    no_depth_stencil_reject: bool,
    no_shader_discard: bool,
) -> bool {
    !alpha_blend
        && !rt0_blend_enabled
        && !logic_op_enabled
        && rt0_color_write_mask == 0xF
        && no_depth_stencil_reject
        && no_shader_discard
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
fn cached_placed_active(cache: &Option<crate::descriptor::stage::StageLookupCtx>) -> bool {
    if let Some(c) = cache {
        c.placed_active
    } else {
        crate::descriptor::stage::placed_active()
    }
}

#[inline(never)]
fn stage_ctx_miss_ref<'a>(
    cache: &'a mut Option<crate::descriptor::stage::StageLookupCtx>,
    moved: [u64; 3],
) -> &'a crate::descriptor::stage::StageLookupCtx {
    if let Some(c) = cache.as_mut() {
        c.refresh_if_moved(moved);
    } else {
        *cache = Some(crate::descriptor::stage::StageLookupCtx::capture(moved));
    }
    // SAFETY: `cache` is guaranteed `Some` on both branches above.
    unsafe { cache.as_ref().unwrap_unchecked() }
}

#[inline(always)]
fn stage_ctx_ref<'a>(
    cache: &'a mut Option<crate::descriptor::stage::StageLookupCtx>,
    moved: [u64; 3],
) -> &'a crate::descriptor::stage::StageLookupCtx {
    if cache.as_ref().is_some_and(|c| c.moved == moved) {
        // SAFETY: checked `is_some_and` above.
        return unsafe { cache.as_ref().unwrap_unchecked() };
    }
    stage_ctx_miss_ref(cache, moved)
}

/// Indirect `ExecuteIndirect` kind for console X-only `DispatchMeshX` records,
/// GPU-converted to `(x, 1, 1)` via `crate::indirect::bound_mesh_x` (`W14A-15`, `67-moist-larp` `8f421d76`).
#[allow(dead_code)]
pub(crate) const MESH_X: u32 = 0x8000_000A;

const MESH_GROUPS_PER_DIMENSION: u32 = 65_535;
const MESH_GROUPS_TOTAL: u32 = 1 << 22;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MeshRun {
    groups: [u32; 3],
    cut_x: bool,
    cut_yz: bool,
}

/// Clamps direct mesh dispatch groups `[x, y, z]`:
/// - For 1D `[x, 1, 1]`, honors `max_1d` (`hostcaps::max_1d_dispatch_mesh_size().max(65_535)`, `V3-1.1.5`).
/// - For 2D/3D, enforces D3D12 `65,535`/dim and `2^22` total groups (trimming `z` then `y`, `67-moist-larp` `8f421d76`).
fn mesh_run([x, y, z]: [u32; 3], max_1d: u32) -> MeshRun {
    if y == 1 && z == 1 {
        let cap = max_1d.max(MESH_GROUPS_PER_DIMENSION);
        let x_run = x.min(cap);
        return MeshRun { groups: [x_run, 1, 1], cut_x: x != x_run, cut_yz: false };
    }
    let (wanted_y, wanted_z) = (y, z);
    let x_run = x.min(MESH_GROUPS_PER_DIMENSION);
    let mut y = y.min(MESH_GROUPS_PER_DIMENSION);
    let mut z = z.min(MESH_GROUPS_PER_DIMENSION);
    let total = |y: u32, z: u32| u64::from(x_run) * u64::from(y) * u64::from(z);
    if total(y, z) > u64::from(MESH_GROUPS_TOTAL) {
        let xy = x_run * y;
        z = (MESH_GROUPS_TOTAL / xy).clamp(1, z);
        if total(y, z) > u64::from(MESH_GROUPS_TOTAL) {
            y = MESH_GROUPS_TOTAL / x_run;
        }
    }
    MeshRun { groups: [x_run, y, z], cut_x: x != x_run, cut_yz: (y, z) != (wanted_y, wanted_z) }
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
        + usize::from(stage.heap_views_param.is_some())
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
mod retained_capacity_tests;

impl State {
    /// Resolves `(source_resource_id, Option<[refl_w, refl_h]>)` for `rr::hit::RESOLVE`
    /// (`71883e40620a567a`) from the bound shader-visible view heap and compute root tables
    /// (`57-larp-more-better af6892c`, W11C+-4).
    fn rr_resolve_lookup(&self) -> Option<(usize, Option<[f32; 2]>)> {
        let heap = match self.heaps[0] {
            0 => return None,
            h => crate::descriptor::heap(h as This),
        };
        if heap.samplers() || heap.host().is_none() {
            return None;
        }
        let heap_start = heap.start;
        let heap_end = heap.end();
        let (slot, dwords) = crate::rr::hit::VIEW;
        let Root::Table(base) = self.roots_ref(true).get(slot)? else {
            return None;
        };
        let view_handle = crate::rr::hit::checked_descriptor_handle(*base, dwords, heap_start, heap_end)?;
        heap.index(view_handle)?;
        let View::Shader(source, _) = crate::descriptor::view(view_handle)? else {
            return None;
        };
        let cbv_refl_size = (|| {
            let (cb_slot, cb_dwords) = crate::rr::hit::REFL_CBV;
            let Root::Table(cb_base) = self.roots_ref(true).get(cb_slot)? else {
                return None;
            };
            let cb_handle =
                crate::rr::hit::checked_descriptor_handle(*cb_base, cb_dwords, heap_start, heap_end)?;
            heap.index(cb_handle)?;
            let View::Constant(addr, size) = crate::descriptor::view(cb_handle)? else {
                return None;
            };
            crate::rr::hit::read_cbv_refl_size(addr, size)
        })();
        Some((source, cbv_refl_size))
    }

    #[inline(always)]
    fn arm_rr_resolve_guard(&self) -> RrResolveGuard {
        if crate::dlss::rr_active() {
            self.arm_rr_resolve_guard_cold()
        } else {
            RrResolveGuard(None)
        }
    }

    #[cold]
    #[inline(never)]
    fn arm_rr_resolve_guard_cold(&self) -> RrResolveGuard {
        RrResolveGuard(
            (crate::rr::hit::wanted()
                && crate::pipeline::first_program_is(self.pipeline as This, crate::rr::hit::RESOLVE))
            .then(crate::frame::current),
        )
    }

    #[cold]
    #[inline(never)]
    fn snapshot_rr_resolve(&self, list: &HostList, rr_guard: &mut RrResolveGuard) {
        if let Some(frame) = rr_guard.0
            && let Some((source, cbv_refl_size)) = self.rr_resolve_lookup()
        {
            // Disarm: `rr::hit::snapshot` owns invalidation on any failure path from here.
            rr_guard.0 = None;
            crate::rr::hit::snapshot(list, source, cbv_refl_size, frame);
        }
    }

    /// Marks all populated host/fixed-function state dirty without needing a `&HostList`.
    fn set_again_pending(&mut self) {
        self.clear_all_indirect_caches();
        self.v2_bind.invalidate_om_and_topology();
        self.host_pipeline = 0;
        self.host_depth_bias = None;
        self.host_roots = [0; 2];
        self.host_heaps = HeapPair([0; 2]);
        self.host_heaps_staged = false;
        self.input_vertex = None;
        self.input_index = None;
        if let Some(m) = self.ia_mirror.as_deref_mut() {
            m.forget();
        }
        self.ff_host_set = 0;
        self.mdei_ff_deferred = 0;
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
        let is_rough = layout.depth == 688;
        let (run_cache, run_clamp) = gloss::pass_actions(is_rough);
        if (!run_cache && !run_clamp) || self.heaps[0] == 0 {
            return None;
        }
        static SEEN: [std::sync::Once; 2] = [const { std::sync::Once::new() }; 2];
        SEEN[usize::from(is_rough)].call_once(|| {
            tracing::info!(program = %stage.shader.hash, depth = layout.depth, run_cache, run_clamp, "RT off gloss program seen");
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
        let stencil = if is_rough {
            Some(resolve(0, 464).filter(|v| v.0 == size)?.1)
        } else {
            None
        };
        let (target, offset) = if run_clamp {
            let (_, target, offset) =
                layout.targets.into_iter().find_map(|at| resolve(1, at).filter(|v| v.0 == size))?;
            (Some(target), Some(offset))
        } else {
            (None, None)
        };
        static LOG: [std::sync::Once; 2] = [const { std::sync::Once::new() }; 2];
        LOG[usize::from(stencil.is_some())].call_once(|| {
            tracing::info!(program = %stage.shader.hash, ?size, depth = layout.depth, stencil = ?stencil.map(|_| 464),
                uav = ?offset, run_cache, run_clamp, "RT off gloss resolved views");
        });
        let ran = gloss::record(list, size, depth, stencil, target, run_clamp);
        ran.then_some(())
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
        let ran = crate::ambient::zero_distances(list, handle, [d.Width as u32, d.Height], share);
        ran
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

    #[inline]
    fn rt_off_fog_skip(&self, p: &HostPipeline) -> bool {
        p.stages
            .first()
            .is_some_and(|s| crate::pipeline::rt_off_fog_skip_dispatch(&s.shader.hash))
    }

    fn sky_miss_left_out(&self, p: &HostPipeline) -> bool {
        sky_miss_should_skip(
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
        static CLEAR_ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
        let on = match CLEAR_ON.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => {
                #[cold]
                #[inline(never)]
                fn init(slot: &std::sync::atomic::AtomicU8) -> bool {
                    let v = std::env::var("LARP_RAYMISS_CLEAR")
                        .or_else(|_| std::env::var("DARNER_RAYMISS_CLEAR"))
                        .ok();
                    let on = miss_clear_asked(v.as_deref());
                    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
                    on
                }
                init(&CLEAR_ON)
            }
        };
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
            let live = self.live.begin();
            list.set_stage_serial(live);
            if let Some(rec) = crate::descriptor::staged_record(slot_handle)
                && let crate::descriptor::stage::Got::Staged(taken) =
                    crate::descriptor::stage::take(&rec, self.live.as_live())
            {
                let handle = host.gpu_handle(taken.logical_index());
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

    /// `V7-L1 / NM-4 #1` (`LARP_SKIP_SHADOW_MESH=far`, clean-room after
    /// `64-vice-pascal` S28): on legacy non-mesh-shader GPUs only, skips
    /// far shadow cascades (`cascade_idx >= 2`) for emulated mesh draws.
    /// Zero overhead on modern GPUs (`legacy::is_active()` is false).
    #[inline]
    fn skip_far_shadow_mesh(&self) -> bool {
        if !crate::legacy::is_active() || !crate::legacy::skip_shadow_mesh_far() {
            return false;
        }
        self.skip_far_shadow_mesh_cold()
    }

    #[cold]
    #[inline(never)]
    fn skip_far_shadow_mesh_cold(&self) -> bool {
        let Some(vp) = self.viewports.first() else {
            return false;
        };
        let Some(record) = self.depth_view else {
            return false;
        };
        let Some(texture) = crate::resource::host_resource(record.resource) else {
            return false;
        };
        // SAFETY: live D3D12 resource referenced by bound depth view.
        let desc = unsafe { texture.GetDesc() };
        let first_slice = record
            .depth_desc()
            .filter(|dd| dd.ViewDimension == D3D12_DSV_DIMENSION_TEXTURE2DARRAY)
            // SAFETY: active union variant verified by `ViewDimension`.
            .map_or(0, |dd| unsafe { dd.Anonymous.Texture2DArray.FirstArraySlice });
        classify_shadow_cascade(
            self.targets.iter().all(|&t| t == 0),
            true,
            vp.TopLeftX,
            vp.TopLeftY,
            vp.Width,
            vp.Height,
            desc.Width as u32,
            desc.Height,
            first_slice,
        )
        .is_some_and(|(cascade_idx, _)| cascade_idx >= 2)
    }

    /// Post-dispatch floor for the title's light-record compute program
    /// (`0xEC79_1F01_6123_7010`, `09-darner 8177e888` #1160) so phone screens
    /// remain readable indoors when RT is off.
    fn after_light_records(&mut self, list: &HostList, p: &HostPipeline) -> bool {
        let _ = p;
        let (table_slot, dword) = crate::ambient::LIGHT_RECORDS_BIND;
        let (table, has_count) = {
            let roots = self.roots_ref(true);
            (
                match roots.get(usize::from(table_slot)) {
                    Some(&Root::Table(table)) => Some(table),
                    _ => None,
                },
                matches!(roots.get(crate::ambient::LIGHT_RECORDS_COUNT_ROOT), Some(Root::Constants)),
            )
        };
        let (Some(table), true) = (table, has_count) else {
            once!("light records: not raised, unexpected root parameters");
            return false;
        };
        let filled = self.user_value(
            true,
            crate::ambient::LIGHT_RECORDS_COUNT_ROOT as u8,
            RootType::Constants,
            0,
        );
        let Some(view) = crate::descriptor::view(table + u64::from(dword) * 4) else {
            once!("light records: not raised, no view");
            return false;
        };
        let ran = crate::ambient::after_light_records(list, &view, filled);
        ran
    }

    /// Lightweight hot-path gate for capturing RAGE's 116-byte `grcRtHitRecord`
    /// table SRV from ray-hit lookup compute pipelines (`6d7fe7745ab9c6d8` and
    /// `RTShadowTrace32*`) behind `crate::rt::omm::is_capture_active()`.
    #[inline]
    fn capture_hit_record_table_if_present(&self, p: &HostPipeline) {
        if let Some((table_slot, table_offset_dwords)) = p.hit_record_table {
            if self.heaps[0] != 0 {
                self.capture_hit_record_table_cold(table_slot, table_offset_dwords);
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn capture_hit_record_table_cold(&self, table_slot: u8, table_offset_dwords: u32) {
        static MISS_LOG: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let log_miss = |reason: &'static str, root_kind: &'static str, has_view: bool, addr: u64, len: u64| {
            if MISS_LOG.load(Ordering::Relaxed) < 4 && MISS_LOG.fetch_add(1, Ordering::Relaxed) < 4 {
                tracing::info!(
                    table_slot,
                    table_offset_dwords,
                    root_kind,
                    has_view,
                    addr = format_args!("{addr:#x}"),
                    len,
                    reason,
                    "omm: hit-record table capture skipped"
                );
            }
        };
        let table_va = match self.roots_ref(true).get(usize::from(table_slot)).copied() {
            Some(Root::Table(va)) => va,
            Some(Root::View(_, _)) => {
                log_miss("root_not_table", "view", false, 0, 0);
                return;
            }
            Some(Root::Constants) => {
                log_miss("root_not_table", "constants", false, 0, 0);
                return;
            }
            Some(Root::None) => {
                log_miss("root_not_table", "none", false, 0, 0);
                return;
            }
            None => {
                log_miss("root_not_table", "oob", false, 0, 0);
                return;
            }
        };
        let Some(view) = crate::descriptor::view(table_va + u64::from(table_offset_dwords) * 4) else {
            log_miss("no_view", "table", false, 0, 0);
            return;
        };
        let Some((addr, len)) = crate::descriptor::host::buffer_range(&view) else {
            log_miss("no_buffer_range", "table", true, 0, 0);
            return;
        };
        if addr == 0 || len < crate::rt::omm::HIT_RECORD_BYTES as u64 {
            log_miss("bad_range", "table", true, addr, len);
            return;
        }
        let view_heap = crate::descriptor::heap(self.heaps[0] as This);
        let Some((heap_start, heap_shift, heap_span)) = view_heap.bounds() else {
            log_miss("no_heap_bounds", "table", true, addr, len);
            return;
        };
        let Some(host_heap) = view_heap.host() else {
            log_miss("no_host_heap", "table", true, addr, len);
            return;
        };
        let _ = crate::rt::omm::capture_hit_record_table(
            addr,
            len,
            heap_start,
            heap_shift,
            heap_span,
            host_heap.heap.clone(),
        );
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
        static ALPHA_TOO: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
        let alpha_too = match ALPHA_TOO.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => {
                #[cold]
                #[inline(never)]
                fn init(slot: &std::sync::atomic::AtomicU8) -> bool {
                    let on = !std::env::var("LARP_AMBIENT_SPECULAR_ALPHA").is_ok_and(|v| v.trim() == "0");
                    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
                    on
                }
                init(&ALPHA_TOO)
            }
        };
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
            Role::LightRecords => return false,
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
                if matches!(layer, crate::ambient::MISS_OPAQUE | crate::ambient::MISS_ALPHA) {
                    table_depth().or_else(usual).or_else(scanned)
                } else {
                    usual().or_else(scanned).or_else(table_depth)
                }
            }
            Role::Radiance | Role::Air | Role::Alpha | Role::LightRecords => None,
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
            Role::Radiance | Role::Air | Role::Alpha | Role::LightRecords => image,
            Role::Resolve | Role::Miss => depth_cand.and_then(|(d, slot, offset, table, _, view)| {
                let h = self.ambient_table_handle(list, heap_key, host_heap, staged_here, slot, offset, table, &view)?;
                Some((d, h, (slot, offset)))
            }),
        };
        let without_depth = |of: &D3D12_RESOURCE_DESC, image: D3D12_GPU_DESCRIPTOR_HANDLE| {
            let eligible = role == Role::Miss
                && of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                && of.Format.0 == 26;
            if eligible {
                crate::ambient::without_depth(list, image, [of.Width as u32, of.Height])
            } else {
                false
            }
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
mod stale_taken_slot_tests;

fn miss_clear_asked(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

fn rays_image<T>(usual: Option<T>, mut others: impl Iterator<Item = (T, bool)>) -> Option<T> {
    usual.or_else(|| others.find(|(_, fits)| *fits).map(|(view, _)| view))
}

fn sky_miss_should_skip(
    rt_active: bool,
    specular_on: bool,
    role: Option<crate::ambient::Role>,
    layer: u32,
) -> bool {
    !rt_active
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
    if !built.records.get(entry_idx).is_some_and(|r| r.0 != NO_RECORD) {
        return None;
    }
    ((meta & ENTRY_BYTES) == 0 && matches!(Own::of(meta), Own::None | Own::View)).then_some(word)
}

#[inline]
fn sized_for(count: u32, words: usize, at: usize) -> bool {
    words == count.max(1) as usize && at == words
}

/// Validates carried descriptor table backing lengths before reusing a prior
/// fill (`01-vodka 6a66951` / #4761).
#[cfg(any(not(feature = "diagnostics"), test))]
#[inline]
fn before_sized_for(count: u32, entries: usize, records: usize, words: usize, at: usize) -> bool {
    records == entries && sized_for(count, words, at)
}

/// Clean-room cascade classification for `LARP_SKIP_SHADOW_MESH=far`
/// (`64-vice-pascal` S28, GPL-3.0-or-later): returns `(cascade_idx, sun_atlas)`
/// for depth-only square-viewport shadow passes, or `None` otherwise.
fn classify_shadow_cascade(
    targets_empty: bool,
    has_depth: bool,
    vp_x: f32,
    vp_y: f32,
    vp_w: f32,
    vp_h: f32,
    tex_w: u32,
    tex_h: u32,
    first_slice: u32,
) -> Option<(u32, bool)> {
    if !targets_empty || !has_depth || !(vp_w > 0.0 && vp_w == vp_h) {
        return None;
    }
    let is_atlas = first_slice == 0
        && tex_w > 0
        && tex_h > 0
        && (tex_w as f32 > vp_w + 0.5 || tex_h as f32 > vp_h + 0.5);
    let cascade_idx = if first_slice > 0 {
        first_slice
    } else if is_atlas {
        let cols = ((tex_w as f32 / vp_w).round() as u32).max(1);
        let col = (vp_x / vp_w).round().max(0.0) as u32;
        let row = (vp_y / vp_h).round().max(0.0) as u32;
        row.saturating_mul(cols).saturating_add(col)
    } else {
        0
    };
    Some((cascade_idx, is_atlas))
}

#[inline]
fn vertices_fit(first: u32, count: u32, stride: u64, size: u64) -> bool {
    (u64::from(first) + u64::from(count))
        .checked_mul(stride)
        .is_some_and(|len| len <= size)
}

/// Whether any shader stage in `p` belongs to the visibility culling chain (`crate::cullfirst`).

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
    let converter_ready = crate::rt::indirect_rays::IndirectRaysConverter::is_ready();
    match plan_indirect_ser(true, max, has_count, split_in_parts, native_override, converter_ready) {
        IndirectSerDecision::FallbackToCompute(reason) => {
            tracing::debug_span!("ser_indirect").in_scope(|| {
                once!(
                    p.name_id,
                    ?reason,
                    converter_ready,
                    "DXR 1.2 SER indirect dispatch failed closed to SM 6.6/6.9 compute PSO (guest [gx, gy, gz] args)"
                );
            });
        }
        IndirectSerDecision::DispatchRays => {
            once!(
                p.name_id,
                converter_ready,
                "DXR 1.2 SER indirect dispatch declined GPU arg conversion at runtime; staying on compute fallback"
            );
        }
    }
}

/// Replaces `crate::oldshadows::HISTORY` (`[10, 11]`) entries in `table_words`
/// with `null_slot` so local-light RT shadow tracers drop stale history frames.
#[inline]
fn apply_old_shadows_null_srvs(table_words: &mut [u32], null_slot: u32) {
    for k in crate::oldshadows::HISTORY {
        if let Some(w) = table_words.get_mut(k as usize) {
            *w = null_slot;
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
    static RATES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);
    let v = RATES.load(Ordering::Relaxed);
    if v != u32::MAX {
        return v;
    }
    #[cold]
    #[inline(never)]
    fn init(slot: &std::sync::atomic::AtomicU32) -> u32 {
        let v = parse_reflection_rates(std::env::var("LARP_REFLECTION_RATES").ok().as_deref());
        slot.store(v, Ordering::Relaxed);
        v
    }
    init(&RATES)
}

#[inline]
pub(crate) const fn pack_reflection_size(width: u32, height: u32) -> u32 {
    (width & 0xFFFF) | ((height & 0xFFFF) << 16)
}

#[cfg(test)]
mod r2_integration_tests;

/// Builds a canonical initialized `v2_bind::OmViewKey` for an RTV without
/// reading uninitialized padding bytes in the D3D12 union.
#[inline]
fn om_rtv_key(host_resource: usize, desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>) -> v2_bind::OmViewKey {
    let mut out = [0u32; 7];
    if let Some(d) = desc {
        out[0] = 1;
        out[1] = d.Format.0 as u32;
        out[2] = d.ViewDimension.0 as u32;
        // SAFETY: active union field is selected strictly by `d.ViewDimension`.
        unsafe {
            match d.ViewDimension {
                D3D12_RTV_DIMENSION_BUFFER => {
                    out[3] = d.Anonymous.Buffer.FirstElement as u32;
                    out[4] = (d.Anonymous.Buffer.FirstElement >> 32) as u32;
                    out[5] = d.Anonymous.Buffer.NumElements;
                }
                D3D12_RTV_DIMENSION_TEXTURE1D => {
                    out[3] = d.Anonymous.Texture1D.MipSlice;
                }
                D3D12_RTV_DIMENSION_TEXTURE1DARRAY => {
                    out[3] = d.Anonymous.Texture1DArray.MipSlice;
                    out[4] = d.Anonymous.Texture1DArray.FirstArraySlice;
                    out[5] = d.Anonymous.Texture1DArray.ArraySize;
                }
                D3D12_RTV_DIMENSION_TEXTURE2D => {
                    out[3] = d.Anonymous.Texture2D.MipSlice;
                    out[4] = d.Anonymous.Texture2D.PlaneSlice;
                }
                D3D12_RTV_DIMENSION_TEXTURE2DARRAY => {
                    out[3] = d.Anonymous.Texture2DArray.MipSlice;
                    out[4] = d.Anonymous.Texture2DArray.FirstArraySlice;
                    out[5] = d.Anonymous.Texture2DArray.ArraySize;
                    out[6] = d.Anonymous.Texture2DArray.PlaneSlice;
                }
                D3D12_RTV_DIMENSION_TEXTURE2DMS => {}
                D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY => {
                    out[3] = d.Anonymous.Texture2DMSArray.FirstArraySlice;
                    out[4] = d.Anonymous.Texture2DMSArray.ArraySize;
                }
                D3D12_RTV_DIMENSION_TEXTURE3D => {
                    out[3] = d.Anonymous.Texture3D.MipSlice;
                    out[4] = d.Anonymous.Texture3D.FirstWSlice;
                    out[5] = d.Anonymous.Texture3D.WSize;
                }
                _ => out[0] = 2,
            }
        }
    }
    v2_bind::OmViewKey { host_resource, desc: out }
}

/// Builds a canonical initialized `v2_bind::OmViewKey` for a DSV without
/// reading uninitialized padding bytes in the D3D12 union.
#[inline]
fn om_dsv_key(host_resource: usize, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> v2_bind::OmViewKey {
    let mut out = [0u32; 7];
    if let Some(d) = desc {
        out[0] = 1;
        out[1] = d.Format.0 as u32;
        out[2] = d.ViewDimension.0 as u32;
        out[3] = d.Flags.0 as u32;
        // SAFETY: active union field is selected strictly by `d.ViewDimension`.
        unsafe {
            match d.ViewDimension {
                D3D12_DSV_DIMENSION_TEXTURE1D => {
                    out[4] = d.Anonymous.Texture1D.MipSlice;
                }
                D3D12_DSV_DIMENSION_TEXTURE1DARRAY => {
                    out[4] = d.Anonymous.Texture1DArray.MipSlice;
                    out[5] = d.Anonymous.Texture1DArray.FirstArraySlice;
                    out[6] = d.Anonymous.Texture1DArray.ArraySize;
                }
                D3D12_DSV_DIMENSION_TEXTURE2D => {
                    out[4] = d.Anonymous.Texture2D.MipSlice;
                }
                D3D12_DSV_DIMENSION_TEXTURE2DARRAY => {
                    out[4] = d.Anonymous.Texture2DArray.MipSlice;
                    out[5] = d.Anonymous.Texture2DArray.FirstArraySlice;
                    out[6] = d.Anonymous.Texture2DArray.ArraySize;
                }
                D3D12_DSV_DIMENSION_TEXTURE2DMS => {}
                D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY => {
                    out[4] = d.Anonymous.Texture2DMSArray.FirstArraySlice;
                    out[5] = d.Anonymous.Texture2DMSArray.ArraySize;
                }
                _ => out[0] = 2,
            }
        }
    }
    v2_bind::OmViewKey { host_resource, desc: out }
}

#[cfg(test)]
mod bake_pixel_shader_tests;

#[cfg(test)]
mod old_shadows_tests {
    use super::*;

    #[test]
    fn old_shadows_substitutes_history_null_srvs() {
        let mut words = [0x1111u32; 16];
        let null_slot = 0xDEAD_0000u32;
        apply_old_shadows_null_srvs(&mut words, null_slot);
        for (i, &w) in words.iter().enumerate() {
            if crate::oldshadows::HISTORY.contains(&(i as u32)) {
                assert_eq!(w, null_slot, "HISTORY slot {i} must become null SRV");
            } else {
                assert_eq!(w, 0x1111u32, "non-HISTORY slot {i} must stay untouched");
            }
        }
    }

    #[test]
    fn replay_clears_byte_views_and_keeps_allocated_slots() {
        let mut state = State::default();
        state.list_views.push((
            7,
            0,
            ListView {
                slot: 3,
                base: 0,
                width: 64,
            },
        ));
        state.byte_views.insert((7, [9; 4]), (12, 1));
        state.part += 1;
        state.byte_views.clear();
        assert_eq!(state.byte_views.get(&(7, [9; 4])), None);
        assert_eq!(state.list_views.len(), 1);
        assert_eq!(state.list_views[0].2.slot, 3);
    }

    #[test]
    fn hidden_while_made_only_hides_at_most_one_pixel_while_compiling() {
        assert!(hidden_while_made(Quad::Pixels(0, true), || true));
        assert!(hidden_while_made(Quad::Pixels(0b0010, true), || true));
        assert!(!hidden_while_made(Quad::Pixels(0b0010, true), || false));
        assert!(!hidden_while_made(Quad::Pixels(0b0011, true), || true));
        assert!(!hidden_while_made(Quad::Whole, || true));
    }
}

#[cfg(test)]
mod w83_bind_cpu_tests {
    use super::*;

    #[test]
    fn direct_memo_get_empty_and_put_handle_mru_eviction() {
        let mut memo = DirectMemo::default();
        // Empty `get` returns `None` without allocating `slots`, while tracking `list`
        // so a subsequent `put` in the same list hits immediately.
        assert_eq!(memo.get((1, 2), (0x1000, 256, 256)), None);
        assert!(memo.slots.is_empty());
        memo.put((0x1000, 256, 256), Some(0xABC0));
        assert_eq!(memo.get((1, 2), (0x1000, 256, 256)), Some(Some(0xABC0)));

        // First `put_handle` initializes the 512-slot (256-set) table and MRU slot.
        let list = (3, 4);
        let heap = 99;
        assert_eq!(memo.get_handle(list, heap, 0x2000, 0x10, 1, 1), None);
        memo.put_handle(0x2000, 0x10, 1, 1, Some(0xD000));
        assert_eq!(memo.handle_slots.len(), DIRECT_HANDLE_SETS);
        assert_eq!(memo.get_handle(list, heap, 0x2000, 0x10, 1, 1), Some(Some(0xD000)));

        // Find two colliding keys in the same set as `k0 = (0x2000, 0x10)`.
        let target_set = DirectMemo::handle_set(0x2000, 0x10);
        let mut collisions = Vec::new();
        for n in 1u64..100_000 {
            let va = 0x2000 + n * 32;
            if DirectMemo::handle_set(va, 0x10) == target_set {
                collisions.push(va);
                if collisions.len() == 2 {
                    break;
                }
            }
        }
        assert_eq!(collisions.len(), 2);
        let (va1, va2) = (collisions[0], collisions[1]);

        // Way-0 update preserves way 1 and updates `rec_key`/`answer` in-place.
        memo.put_handle(0x2000, 0x10, 2, 1, Some(0xD002));
        assert_eq!(memo.get_handle(list, heap, 0x2000, 0x10, 1, 1), None);
        assert_eq!(memo.get_handle(list, heap, 0x2000, 0x10, 2, 1), Some(Some(0xD002)));

        // Insert colliding `va1` (moves `0x2000` to way 1). Touching `0x2000` marks way 1 hot.
        memo.put_handle(va1, 0x10, 3, 1, Some(0xD100));
        assert_eq!(memo.get_handle(list, heap, 0x2000, 0x10, 2, 1), Some(Some(0xD002)));
        assert_eq!(memo.get_handle(list, heap, va1, 0x10, 3, 1), Some(Some(0xD100)));

        // Both ways are hot; inserting `va2` clears hot bit on old way 0 (`va1`), moves it to
        // way 1, and places `va2` in way 0 (evicting `0x2000`).
        memo.put_handle(va2, 0x10, 4, 1, Some(0xD200));
        let set_ways = &memo.handle_slots[target_set].0;
        assert_eq!(set_ways[0].slot_va, va2);
        assert_eq!(set_ways[1].slot_va, va1);
        assert_eq!(set_ways[1].tag & 1, 0);
        assert_eq!(memo.get_handle(list, heap, 0x2000, 0x10, 2, 1), None);
        assert_eq!(memo.get_handle(list, heap, va1, 0x10, 3, 1), Some(Some(0xD100)));
        assert_eq!(memo.get_handle(list, heap, va2, 0x10, 4, 1), Some(Some(0xD200)));

        // Way-1 hit update promotes `va1` back to way 0 while keeping `va2` in way 1.
        memo.put_handle(va1, 0x10, 5, 1, None);
        assert_eq!(memo.handle_slots[target_set].0[0].slot_va, va1);
        assert_eq!(memo.handle_slots[target_set].0[1].slot_va, va2);
        assert_eq!(memo.get_handle(list, heap, va1, 0x10, 5, 1), Some(None));

        // Generation wrap cleanly clears handle cache and resets `handle_gen` to 1.
        memo.handle_gen = DIRECT_HANDLE_GEN_LIMIT;
        memo.put_handle(0x9000, 0x10, 6, 1, Some(0xD900));
        assert_eq!(memo.handle_gen, 1);
        assert_eq!(memo.get_handle(list, heap, va2, 0x10, 4, 1), None);
        assert_eq!(memo.get_handle(list, heap, 0x9000, 0x10, 6, 1), Some(Some(0xD900)));
    }

    #[test]
    fn all_carriable_and_clean_active_slots_dense_vs_sparse() {
        // Exact equivalence of `entry_is_reuse_carriable` across all 6 flag bits.
        let flags = [
            ENTRY_CARRIABLE,
            OWED,
            UNBUILT,
            ENTRY_BYTES,
            ENTRY_PACKED_SHIFT,
            ENTRY_LIST_DYNAMIC,
        ];
        for mask in 0u32..(1 << flags.len()) {
            let mut e = 7u32;
            for (bit, &flag) in flags.iter().enumerate() {
                if (mask & (1 << bit)) != 0 {
                    e |= flag;
                }
            }
            let expected = (e & ENTRY_CARRIABLE) != 0
                && (e & (OWED | UNBUILT | ENTRY_BYTES | ENTRY_PACKED_SHIFT | ENTRY_LIST_DYNAMIC)) == 0;
            assert_eq!(entry_is_reuse_carriable(e), expected, "mask={mask:#x}");
        }

        // Dense-exact predicate rejects gaps, duplicates, out-of-range, 0, and >128.
        assert!(!entries_cover_dense_exact(&[], 0));
        assert!(!entries_cover_dense_exact(&[0, 1, 2], 4));
        assert!(!entries_cover_dense_exact(&[0, 0, 1, 2], 4)); // duplicate slot 0!
        assert!(!entries_cover_dense_exact(&[0, 1, 2, 4], 4)); // out-of-range slot 4!
        assert!(entries_cover_dense_exact(&[0, 1, 2, 3], 4));
        assert!(entries_cover_dense_exact(&[3, 1 | (1 << 16), 0, 2 | (2 << 16)], 4));
        let dense_128: Vec<u32> = (0..128u32).rev().collect();
        assert!(entries_cover_dense_exact(&dense_128, 128));
        let dense_129: Vec<u32> = (0..129u32).collect();
        assert!(!entries_cover_dense_exact(&dense_129, 129));

        // When `dense_exact` is true, `[0..n_words)` is NOT reset while stale `[n_words..dirty)` IS reset.
        let mut built = Built {
            filled_valid: true,
            filled_null: 0x5555,
            words: vec![0x1111; 8],
            at: vec![9; 8],
            word_len: 8,
            dirty_word_len: 8,
            ..Built::default()
        };
        built.clean_active_slots_for(4, true);
        assert_eq!(&built.words[..4], &[0x1111; 4]);
        assert_eq!(&built.at[..4], &[9; 4]);
        assert_eq!(&built.words[4..8], &[0x5555; 4]);
        assert_eq!(&built.at[4..8], &[0; 4]);
        assert_eq!(built.dirty_word_len, 0);

        // When `!dense_exact` (e.g., duplicates/gaps/unbuilt), full active prefix is reset.
        built.words.fill(0x2222);
        built.at.fill(7);
        built.dirty_word_len = 8;
        built.clean_active_slots_for(4, false);
        assert_eq!(&built.words[..8], &[0x5555; 8]);
        assert_eq!(&built.at[..8], &[0; 8]);
        assert_eq!(built.dirty_word_len, 0);
    }

    #[test]
    fn built_mirror_epoch_atomic_advance_invariant() {
        let ring = crate::descriptor::mirror::MirrorDirtyRing::new();
        let mut built = Built::default();
        built.set_mirror_fresh(ring.epoch(), 100, 4);

        // Unrelated mutation advances ring epoch; checking against `now_epoch`
        // captured BEFORE verification advances `built.mirror_epoch` to `now_epoch`.
        ring.record_dirty(500);
        let now_epoch = ring.epoch();
        assert_eq!(now_epoch, 1);
        assert!(built.mirror_fresh_advance(&ring, 100, now_epoch));
        assert_eq!(built.mirror_epoch.load(std::sync::atomic::Ordering::Relaxed), now_epoch);

        // Simulate a concurrent in-range mutation AFTER `now_epoch` (1) was captured:
        // checking against `now_epoch` advances strictly to `1` (NOT `2`), so the next
        // check at epoch `2` MUST detect dirty slot `102` and return `false`.
        built.set_mirror_fresh(0, 100, 4);
        ring.record_dirty(102);
        assert!(built.mirror_fresh_advance(&ring, 100, now_epoch));
        assert_eq!(built.mirror_epoch.load(std::sync::atomic::Ordering::Relaxed), 1);
        let after_epoch = ring.epoch();
        assert_eq!(after_epoch, 2);
        assert!(!built.mirror_fresh_advance(&ring, 100, after_epoch));
        assert_eq!(built.mirror_epoch.load(std::sync::atomic::Ordering::Relaxed), 1);

        // Ring overflow returns `false` and must NOT advance `built.mirror_epoch`.
        for i in 0..(crate::descriptor::mirror::RING_LEN + 8) {
            ring.record_dirty(2000 + (i as u32 & 0xFF));
        }
        let overflow_epoch = ring.epoch();
        assert!(!built.mirror_fresh_advance(&ring, 100, overflow_epoch));
        assert_eq!(built.mirror_epoch.load(std::sync::atomic::Ordering::Relaxed), 1);

        // Mismatched `first` returns `false` without mutating `mirror_epoch`.
        assert!(!built.mirror_fresh_advance(&ring, 104, overflow_epoch));
        assert_eq!(built.mirror_epoch.load(std::sync::atomic::Ordering::Relaxed), 1);
    }

    #[test]
    fn direct_memo_handle_probe_and_non_constant_single_lookup() {
        let mut memo = DirectMemo::default();
        let list = (10, 1);
        let heap = 77;
        // Uninit probe does not touch `handle_slots`, initializes list/heap/gen, and returns `Err`.
        assert_eq!(memo.prefetch_handle_miss_probe(0x3000, 0x40), HandleProbe::Uninit);
        assert!(memo.get_handle_with_probe(list, heap, 0x3000, 0x40, 1, 1, HandleProbe::Uninit).is_err());
        assert!(memo.handle_slots.is_empty());

        memo.put_handle(0x3000, 0x40, 1, 1, Some(0xAA00));
        // Exact MRU match skips CL1 `handle_slots` and hits on matching `(list, heap, gen, rec_key)`.
        assert_eq!(memo.prefetch_handle_miss_probe(0x3000, 0x40), HandleProbe::MruMatched);
        assert_eq!(
            memo.get_handle_with_probe(list, heap, 0x3000, 0x40, 1, 1, HandleProbe::MruMatched),
            Ok(Some(0xAA00))
        );
        // Changed `rec_gen` invalidates MRU hit cleanly.
        assert!(memo.get_handle_with_probe(list, heap, 0x3000, 0x40, 1, 2, HandleProbe::MruMatched).is_err());
        // Different slot returns `SetPrefetched(set)` and hits/misses via the set table.
        memo.put_handle(0x3020, 0x40, 2, 1, Some(0xBB00));
        let p0 = memo.prefetch_handle_miss_probe(0x3000, 0x40);
        assert!(matches!(p0, HandleProbe::SetPrefetched(_)));
        assert_eq!(memo.get_handle_with_probe(list, heap, 0x3000, 0x40, 1, 1, p0), Ok(Some(0xAA00)));
        // Stale list invalidates even an `MruMatched` probe.
        assert_eq!(memo.prefetch_handle_miss_probe(0x3000, 0x40), HandleProbe::MruMatched);
        assert!(memo.get_handle_with_probe((11, 1), heap, 0x3000, 0x40, 1, 1, HandleProbe::MruMatched).is_err());
        // Stale heap invalidates even an `MruMatched` probe.
        memo.put_handle(0x3000, 0x40, 1, 1, Some(0xAA00));
        assert!(memo.get_handle_with_probe((11, 1), heap + 1, 0x3000, 0x40, 1, 1, HandleProbe::MruMatched).is_err());

        // Non-constant direct view invokes `buffer_range` exactly once across all outcomes.
        for host_on in [false, true] {
            let mut range_calls = 0usize;
            let res = State::resolve_non_constant_direct(
                64,
                host_on,
                || {
                    range_calls += 1;
                    Some((0x5000, 128))
                },
                |_addr, _len, _size| None,
            );
            assert_eq!(range_calls, 1);
            assert_eq!(res, Some(Ok((0x5000, 64))));
        }
        let mut range_calls = 0usize;
        let hit = State::resolve_non_constant_direct(
            64,
            true,
            || {
                range_calls += 1;
                Some((0x6000, 32))
            },
            |addr, len, size| {
                assert_eq!((addr, len, size), (0x6000, 32, 32));
                Some((Some(0xCC00), true))
            },
        );
        assert_eq!(range_calls, 1);
        assert_eq!(hit, Some(Err((Some(0xCC00), true))));

        let mut range_calls = 0usize;
        assert_eq!(
            State::resolve_non_constant_direct(
                64,
                true,
                || {
                    range_calls += 1;
                    None
                },
                |_, _, _| unreachable!("host path must not run when buffer_range is None"),
            ),
            None
        );
        assert_eq!(range_calls, 1);
    }

    #[test]
    fn stage_lists_standing_invalidation_fresh_lasts_mask_and_domains() {
        let now = Counts {
            moved: [10, 20, 30],
            buffers: 100,
            textures: 200,
            objects: 300,
        };
        let stale_counts = Counts {
            moved: [999, 999, 999],
            buffers: 999,
            textures: 999,
            objects: 999,
        };
        // `lasts_mask == 0 && stage_domains == 0`: always fresh even if all counts differ.
        let b_clean = Built {
            lasts_mask: 0,
            stage_domains: 0,
            counts: stale_counts,
            ..Built::default()
        };
        assert!(State::standing_invalidation_fresh(&b_clean, &now));

        // `lasts_mask == 0 && stage_domains != 0`: MUST still check `moved_stale`!
        let b_staged_list = Built {
            lasts_mask: 0,
            stage_domains: crate::descriptor::stage::DOMAIN_TABLE,
            counts: stale_counts,
            ..Built::default()
        };
        assert!(!State::standing_invalidation_fresh(&b_staged_list, &now));
        let b_staged_fresh = Built {
            lasts_mask: 0,
            stage_domains: crate::descriptor::stage::DOMAIN_TABLE,
            counts: Counts { moved: [10, 999, 999], ..stale_counts },
            ..Built::default()
        };
        assert!(State::standing_invalidation_fresh(&b_staged_fresh, &now));

        // Non-zero `lasts_mask` checks only the requested count class(es).
        let b_counts = Built {
            lasts_mask: LASTS_MASK_COUNTS,
            stage_domains: 0,
            counts: Counts { buffers: 100, textures: 200, objects: 999, moved: [999; 3] },
            ..Built::default()
        };
        assert!(State::standing_invalidation_fresh(&b_counts, &now));
        let b_counts_stale = Built {
            counts: Counts { buffers: 100, textures: 201, ..b_counts.counts },
            ..b_counts
        };
        assert!(!State::standing_invalidation_fresh(&b_counts_stale, &now));

        let b_open = Built {
            lasts_mask: LASTS_MASK_OPENING,
            stage_domains: 0,
            counts: Counts { buffers: 999, textures: 999, objects: 300, moved: [999; 3] },
            ..Built::default()
        };
        assert!(State::standing_invalidation_fresh(&b_open, &now));
        let b_open_stale = Built {
            counts: Counts { objects: 301, ..b_open.counts },
            ..b_open
        };
        assert!(!State::standing_invalidation_fresh(&b_open_stale, &now));
    }

    #[test]
    fn stand_build_scan_entries_reads_dense_small_mid_large() {
        fn ref_scan(
            entries: &[u32],
            n_words: usize,
            reads_single: bool,
            reads_bits0: u64,
            mut has_read: impl FnMut(u32) -> bool,
        ) -> (bool, [u64; 2]) {
            let mut reads_mask = [0u64; 2];
            let mut seen = [0u64; 2];
            let mut dense_ok = entries.len() == n_words;
            if reads_single {
                let mut present0 = 0u64;
                for &e in entries {
                    let ku = (e & crate::tablefill::INDEX) as usize;
                    if ku < n_words {
                        let w = ku >> 6;
                        let bit = 1u64 << (ku & 63);
                        dense_ok &= (seen[w] & bit) == 0;
                        seen[w] |= bit;
                        if w == 0 {
                            present0 |= bit;
                        }
                    } else {
                        dense_ok = false;
                    }
                }
                reads_mask[0] = present0 & reads_bits0;
            } else {
                for &e in entries {
                    let k = e & crate::tablefill::INDEX;
                    let ku = k as usize;
                    if ku < n_words {
                        let w = ku >> 6;
                        let bit = 1u64 << (ku & 63);
                        dense_ok &= (seen[w] & bit) == 0;
                        seen[w] |= bit;
                        if has_read(k) {
                            reads_mask[w] |= bit;
                        }
                    } else {
                        dense_ok = false;
                    }
                }
            }
            (dense_ok, reads_mask)
        }

        let cases: &[(usize, Vec<u32>)] = &[
            (1, vec![0]),
            (4, vec![3, 1 | (1 << 16), 0, 2 | (2 << 16)]),
            (4, vec![0, 0, 1, 2]),         // duplicate
            (4, vec![0, 1, 2]),            // gap / short
            (4, vec![0, 1, 2, 4]),         // out-of-range
            (4, vec![0, 1, 2, 3, 4]),      // longer than n_words
            (8, vec![7, 6, 5, 4, 3, 2, 1, 0]),
            (9, (0..9u32).collect()),
            (64, (0..64u32).rev().collect()),
            (65, (0..65u32).collect()),
            (128, (0..128u32).collect()),
            (128, {
                let mut v: Vec<u32> = (0..128u32).collect();
                v[127] = 64; // duplicate in upper u64
                v
            }),
        ];
        for (n_words, entries) in cases {
            for reads_single in [false, true] {
                let bits0 = 0xA5A5_5A5A_00FF_0F0Fu64;
                let got = State::scan_entries_reads_dense(
                    entries,
                    *n_words,
                    reads_single,
                    bits0,
                    |k| (k % 3) == 0 || k == 64 || k == 127,
                );
                let exp = ref_scan(
                    entries,
                    *n_words,
                    reads_single,
                    bits0,
                    |k| (k % 3) == 0 || k == 64 || k == 127,
                );
                assert_eq!(got, exp, "n_words={n_words} reads_single={reads_single} entries={entries:?}");
            }
        }
        assert_eq!(State::scan_entries_reads_dense(&[], 0, true, u64::MAX, |_| true), (false, [0; 2]));
        assert_eq!(State::scan_entries_reads_dense(&[0], 129, true, u64::MAX, |_| true), (false, [0; 2]));

        // `has_bytes == false` skips `clear_bytes()` cleanly (no stale `bytes_bits` mutation),
        // while `has_bytes == true` clears `bytes`, `bytes_bits`, `bytes_overflow`, and `has_bytes`.
        let mut b = Built::default();
        b.push_byte_slot(5);
        assert!(b.has_bytes);
        if b.has_bytes {
            b.clear_bytes();
        }
        assert!(!b.has_bytes);
        assert!(b.bytes.is_empty());
        assert_eq!(b.bytes_bits, [0; 4]);
        assert!(!b.bytes_overflow);
    }

    #[test]
    fn w87g_seen_entry_unread_and_carry_miss_flags_parity() {
        // Unallocated `Seen` page: `seen_entry_unread` must report `owed=true` without
        // allocating a page or mutating `alloc_pages`.
        let mut seen = Seen::default();
        seen.live_epoch = 3;
        seen.list_epoch = 5;
        seen.buf_epoch = 7;
        seen.tex_epoch = 9;
        seen.obj_epoch = 11;
        let e_unalloc = State::seen_entry_unread(&seen, 42, 0b01, ResourceType::Srv, 1024);
        assert_eq!(e_unalloc.word, 42);
        assert!(e_unalloc.owed);
        assert_eq!(e_unalloc.lasts, Lasts::Counts);
        assert_eq!(e_unalloc.domain, 0b01);
        assert_eq!(seen.alloc_pages, 0);

        // Named and ready buffer SRV: `seen_entry_unread` must preserve `owed=false` + `Lasts`.
        seen.mark_named_and_ready(10, false, Some(Steady::Held { writes: false }));
        let e_ready = State::seen_entry_unread(&seen, 77, 0b10, ResourceType::Srv, 10);
        assert_eq!(e_ready.word, 77);
        assert!(!e_ready.owed);
        assert_eq!(e_ready.lasts, Lasts::List);
        assert_eq!(e_ready.domain, 0b10);

        // Named texture SRV vs UAV: SRV is ready (`Lasts::Counts`), UAV stays owed.
        seen.mark_named_and_ready(11, true, Some(Steady::Texture));
        let e_tex_srv = State::seen_entry_unread(&seen, 88, 0b01, ResourceType::Srv, 11);
        assert!(!e_tex_srv.owed);
        assert_eq!(e_tex_srv.lasts, Lasts::Counts);
        let e_tex_uav = State::seen_entry_unread(&seen, 88, 0b01, ResourceType::Uav, 11);
        assert!(e_tex_uav.owed);

        // Stale live epoch: `seen_entry_unread` treats slot as unnamed (`owed=true`).
        seen.live_epoch = 4;
        let e_stale = State::seen_entry_unread(&seen, 77, 0b10, ResourceType::Srv, 10);
        assert!(e_stale.owed);

        // `carry_miss_precheck_flags`: non-bytes guarantees `READ_TRUE` (since `!mb && !rk`
        // deferred inline); bytes keeps `MAY_BYTES` without falsely setting `READ_TRUE`.
        let f_no_bytes = carry_miss_precheck_flags(false);
        assert_eq!(
            f_no_bytes,
            CARRY_MISS_IN_RANGE | CARRY_MISS_PRE_CHECKED | CARRY_MISS_READ_TRUE
        );
        let f_bytes = carry_miss_precheck_flags(true);
        assert_eq!(
            f_bytes,
            CARRY_MISS_IN_RANGE | CARRY_MISS_PRE_CHECKED | CARRY_MISS_MAY_BYTES
        );

        // `stand_reowe_mirror_dirty_cold` re-owes every entry with `OWED | UNBUILT`,
        // sets `owing` bitmask/bounds, updates `counts`, and refreshes mirror range.
        let ring = crate::descriptor::mirror::MirrorDirtyRing::new();
        ring.record_dirty(10);
        let epoch = ring.epoch();
        let mut built = Built {
            count: 68,
            word_len: 68,
            entries: vec![0, 2, 65 | (1 << 16)],
            owing: vec![0; 1],
            lasts_mask: LASTS_MASK_COUNTS | LASTS_MASK_OPENING,
            ..Built::default()
        };
        let now = Counts { moved: [1, 2, 3], buffers: 4, textures: 5, objects: 6 };
        State::stand_reowe_mirror_dirty_cold(epoch, &mut built, 10, 68, &now);
        assert_eq!(built.owed, 3);
        assert_eq!(built.owing_lo, 0);
        assert_eq!(built.owing_hi, 2);
        assert_eq!(built.lasts_mask, 0);
        assert!(built.counts == now);
        assert_eq!(built.mirror_first, 10);
        assert_eq!(built.mirror_count, 68);
        assert_eq!(*built.mirror_epoch.get_mut(), epoch);
        assert_eq!(built.owing.len(), 2);
        assert_eq!(built.owing[0], (1u64 << 0) | (1u64 << 2));
        assert_eq!(built.owing[1], 1u64 << 1);
        for &e in &built.entries {
            assert_ne!(e & OWED, 0);
            assert_ne!(e & UNBUILT, 0);
        }
    }

    #[test]
    fn w87g_stand_fast_return_ignores_unrelated_counts() {
        let now = Counts { moved: [10, 20, 30], buffers: 50, textures: 60, objects: 70 };
        let b = Built {
            lasts_mask: 0,
            stage_domains: 0,
            counts: Counts { moved: [10, 20, 30], buffers: 49, textures: 59, objects: 69 },
            ..Built::default()
        };
        assert!(State::standing_invalidation_fresh(&b, &now));
        let b_counts = Built {
            lasts_mask: LASTS_MASK_COUNTS,
            stage_domains: 0,
            counts: Counts { moved: [10, 20, 30], buffers: 49, textures: 60, objects: 69 },
            ..Built::default()
        };
        assert!(!State::standing_invalidation_fresh(&b_counts, &now));
        let b_open_only = Built {
            lasts_mask: LASTS_MASK_OPENING,
            stage_domains: 0,
            counts: Counts { moved: [10, 20, 30], buffers: 49, textures: 59, objects: 70 },
            ..Built::default()
        };
        assert!(State::standing_invalidation_fresh(&b_open_only, &now));
    }

    #[test]
    fn w88b_direct_memo_perm_none_persists_while_transient_invalidates() {
        let mut memo = DirectMemo::default();
        let list_a = (1u64, 1u64);
        let list_b_epoch = (1u64, 2u64);
        let list_c = (2u64, 1u64);
        let heap_a = 10u64;
        let heap_b = 20u64;

        let va_perm = 0x4000u64;
        let set_p = DirectMemo::handle_set(va_perm, 16);
        let mut peers = Vec::new();
        for n in 1u64..100_000 {
            let va = va_perm + n * 32;
            if DirectMemo::handle_set(va, 16) == set_p {
                peers.push(va);
                if peers.len() == 2 {
                    break;
                }
            }
        }
        assert_eq!(peers.len(), 2);
        let (va_tran, va_third) = (peers[0], peers[1]);

        // Seed `list_a`/`heap_a` via `get_handle_with_probe`, insert permanent `None` and transient `Some(gpu)`.
        assert!(memo.get_handle_with_probe(list_a, heap_a, va_perm, 16, 1, 7, HandleProbe::Uninit).is_err());
        memo.put_handle_perm_none_in_set(va_perm, 16, set_p, 1, 7);
        memo.put_handle_in_set(va_tran, 16, set_p, 2, 7, Some(0xBEE0));
        assert_eq!(memo.get_handle(list_a, heap_a, va_perm, 16, 1, 7), Some(None));
        assert_eq!(memo.get_handle(list_a, heap_a, va_tran, 16, 2, 7), Some(Some(0xBEE0)));

        // Re-inserting an identical `PERM_NONE` in way 1 must NOT shift `ways[1] = old0`.
        assert_eq!(memo.handle_slots[set_p].0[0].slot_va, va_tran);
        assert_eq!(memo.handle_slots[set_p].0[1].slot_va, va_perm);
        memo.put_handle_perm_none_in_set(va_perm, 16, set_p, 1, 7);
        assert_eq!(memo.handle_slots[set_p].0[0].slot_va, va_tran);
        assert_eq!(memo.handle_slots[set_p].0[1].slot_va, va_perm);
        assert_eq!(memo.handle_slots[set_p].0[1].tag, DIRECT_HANDLE_PERM_NONE_TAG | 1);

        // `refresh_epoch` change invalidates transient `Some(gpu)` AND transient `None`,
        // while `PERM_NONE` survives via both `MruMatched` and `SetPrefetched`.
        assert_eq!(memo.prefetch_handle_miss_probe(va_perm, 16), HandleProbe::MruMatched);
        assert_eq!(
            memo.get_handle_with_probe(list_b_epoch, heap_a, va_perm, 16, 1, 7, HandleProbe::MruMatched),
            Ok(None)
        );
        assert_eq!(memo.get_handle(list_b_epoch, heap_a, va_tran, 16, 2, 7), None);

        // Transient `None` inserted in `list_b_epoch` MUST invalidate on `list_c` AND `heap_b`.
        memo.put_handle_in_set(va_tran, 16, set_p, 3, 7, None);
        assert_eq!(memo.get_handle(list_b_epoch, heap_a, va_tran, 16, 3, 7), Some(None));
        assert_eq!(memo.get_handle(list_c, heap_b, va_tran, 16, 3, 7), None);
        // `PERM_NONE` still survives across `list.id()` AND `heap_key` via `SetPrefetched`.
        let p_perm = memo.prefetch_handle_miss_probe(va_perm, 16);
        assert!(matches!(p_perm, HandleProbe::SetPrefetched(s) if s == set_p));
        assert_eq!(
            memo.get_handle_with_probe(list_c, heap_b, va_perm, 16, 1, 7, p_perm),
            Ok(None)
        );

        // Changed `rec_gen` misses `PERM_NONE` and updates in place without evicting peer.
        memo.put_handle_in_set(va_third, 16, set_p, 9, 1, Some(0xCAFE));
        assert_eq!(memo.handle_slots[set_p].0[0].slot_va, va_third);
        assert_eq!(memo.handle_slots[set_p].0[1].slot_va, va_perm);
        assert_eq!(memo.get_handle(list_c, heap_b, va_perm, 16, 1, 8), None);
        memo.put_handle_in_set(va_perm, 16, set_p, 1, 8, Some(0xD00D));
        assert_eq!(memo.get_handle(list_c, heap_b, va_perm, 16, 1, 8), Some(Some(0xD00D)));
        assert_eq!(memo.get_handle(list_c, heap_b, va_third, 16, 9, 1), Some(Some(0xCAFE)));

        // Both ways hot (`PERM_NONE` in way 0 + transient in way 1): CLOCK demotion clears
        // only bit 0, preserving `DIRECT_HANDLE_PERM_NONE_TAG`.
        memo.put_handle_perm_none_in_set(va_perm, 16, set_p, 1, 9);
        assert_eq!(memo.get_handle(list_c, heap_b, va_perm, 16, 1, 9), Some(None));
        assert_eq!(memo.get_handle(list_c, heap_b, va_third, 16, 9, 1), Some(Some(0xCAFE)));
        memo.put_handle_in_set(va_tran, 16, set_p, 4, 1, Some(0xF00D));
        assert_eq!(memo.handle_slots[set_p].0[1].slot_va, va_perm);
        assert_eq!(memo.handle_slots[set_p].0[1].tag, DIRECT_HANDLE_PERM_NONE_TAG);

        // Generation wrap clears both transient and `PERM_NONE` cleanly.
        memo.handle_gen = DIRECT_HANDLE_GEN_LIMIT - 1;
        memo.advance_handle_gen();
        assert_eq!(memo.handle_gen, 1);
        assert_eq!(memo.get_handle(list_c, heap_b, va_perm, 16, 1, 9), None);
        assert_eq!(memo.get_handle(list_c, heap_b, va_tran, 16, 4, 1), None);
    }

    #[test]
    fn w88b_stage_lists_mirror_fresh_fast_and_prefetch() {
        let ring = crate::descriptor::mirror::MirrorDirtyRing::new();
        let mut built = Built::default();

        // `mirror_count == 0` short-circuits to `Some(true)` regardless of `first`/`epoch`.
        built.set_mirror_fresh(0, 10, 0);
        assert_eq!(built.mirror_fresh_fast(999, 42), Some(true));

        // `mirror_first != first` short-circuits to `Some(false)` even if epochs match.
        built.set_mirror_fresh(5, 100, 4);
        assert_eq!(built.mirror_fresh_fast(104, 5), Some(false));
        assert_eq!(built.mirror_fresh_fast(100, 5), Some(true));

        // Stale epoch returns `None`, delegating strictly to `mirror_fresh_advance_slow`.
        ring.record_dirty(500);
        let e1 = ring.epoch();
        built.set_mirror_fresh(0, 100, 4);
        assert_eq!(built.mirror_fresh_fast(100, e1), None);
        assert!(built.mirror_fresh_advance_slow(&ring, 100, e1));
        assert_eq!(built.mirror_fresh_fast(100, e1), Some(true));

        // In-range dirty slot fails slow check without advancing `mirror_epoch`.
        ring.record_dirty(102);
        let e2 = ring.epoch();
        assert_eq!(built.mirror_fresh_fast(100, e2), None);
        assert!(!built.mirror_fresh_advance_slow(&ring, 100, e2));
        assert_eq!(built.mirror_epoch.load(std::sync::atomic::Ordering::Relaxed), e1);

        // Ring overflow fails slow check without advancing `mirror_epoch`.
        for i in 0..(crate::descriptor::mirror::RING_LEN + 4) {
            ring.record_dirty(2000 + (i as u32 & 0xFF));
        }
        let e3 = ring.epoch();
        assert_eq!(built.mirror_fresh_fast(100, e3), None);
        assert!(!built.mirror_fresh_advance_slow(&ring, 100, e3));
        assert_eq!(built.mirror_epoch.load(std::sync::atomic::Ordering::Relaxed), e1);

        // Prefetch helpers execute safely on live and out-of-bounds slots.
        prefetch_built_cl0_cl1(&built);
        let persistent = PersistentBuilt {
            slots: vec![Some(Box::new(built))],
            active: vec![0],
            epoch: 1,
            oldest_gen: 1,
            active_bytes: 0,
        };
        persistent.prefetch(0);
        persistent.prefetch(99);
    }

    #[test]
    fn w17_stage_table_hit_cache_guards_and_invalidation() {
        let now = Counts {
            moved: [1, 2, 3],
            buffers: 10,
            textures: 20,
            objects: 30,
        };
        let mut cache = StageTableHitCache::default();
        assert!(!cache.sync_context(1, 2, 3, 4, 5, 6, 7, true, 8, 9, &now));
        cache.record(0, 0x1000, 10, At::Slot(0), 0, 8, 0xAA, 64, 4, 8);
        cache.record(1, 0x2000, 20, At::Persistent(42), 77, 16, 0xBB, 128, 4, 8);

        // Repeat sync with identical context stays live.
        assert!(cache.sync_context(1, 2, 3, 4, 5, 6, 7, true, 8, 9, &now));

        // Transient hit does not invoke `writes_of` or `mirror_clean` at matching epoch.
        let mut writes_calls = 0usize;
        let mut mirror_calls = 0usize;
        let (at0, h0) = cache
            .lookup(
                0,
                0x1000,
                10,
                8,
                |_, _, _, _| {
                    mirror_calls += 1;
                    true
                },
                |_| {
                    writes_calls += 1;
                    0
                },
            )
            .expect("transient hit");
        assert!(matches!(at0, At::Slot(0)));
        assert_eq!((h0.word_len, h0.chunk, h0.offset), (8, 0xAA, 64));
        assert_eq!(writes_calls, 0);
        assert_eq!(mirror_calls, 0);

        // Persistent hit checks live `writes(42)` and rejects any mismatch before `mirror_clean`.
        let (at1, h1) = cache
            .lookup(
                1,
                0x2000,
                20,
                8,
                |_, _, _, _| {
                    mirror_calls += 1;
                    true
                },
                |i| {
                    assert_eq!(i, 42);
                    writes_calls += 1;
                    77
                },
            )
            .expect("persistent hit");
        assert!(matches!(at1, At::Persistent(42)));
        assert_eq!((h1.word_len, h1.chunk, h1.offset), (16, 0xBB, 128));
        assert_eq!(writes_calls, 1);
        assert_eq!(mirror_calls, 0);
        assert!(cache.lookup(1, 0x2000, 20, 9, |_, _, _, _| unreachable!(), |_| 78).is_none());

        // Direct-mapped tag collisions and address/first mismatches reject cleanly.
        assert!(cache.lookup(8, 0x1000, 10, 8, |_, _, _, _| true, |_| 0).is_none());
        assert!(cache.lookup(0, 0x1020, 10, 8, |_, _, _, _| true, |_| 0).is_none());
        assert!(cache.lookup(0, 0x1000, 11, 8, |_, _, _, _| true, |_| 0).is_none());

        // Forward `mirror_epoch` delta preserves entries and validates per-entry range.
        let ring = crate::descriptor::mirror::MirrorDirtyRing::new();
        cache.invalidate_all();
        assert!(!cache.sync_context(1, 2, 3, 4, 5, 6, 7, true, ring.epoch(), 9, &now));
        cache.record(0, 0x1000, 10, At::Slot(0), 0, 8, 0xAA, 64, 4, ring.epoch());
        cache.record(1, 0x2000, 20, At::Slot(1), 0, 8, 0xBB, 128, 0, ring.epoch());
        ring.record_dirty(500);
        let ep1 = ring.epoch();
        assert!(cache.sync_context(1, 2, 3, 4, 5, 6, 7, true, ep1, 9, &now));
        assert!(cache
            .lookup(
                0,
                0x1000,
                10,
                ep1,
                |b, c, s, n| ring.is_range_clean_at(b, c, s, n),
                |_| 0,
            )
            .is_some());
        assert_eq!(cache.entries[0].mirror_epoch, ep1);
        ring.record_dirty(12);
        let ep2 = ring.epoch();
        assert!(cache.sync_context(1, 2, 3, 4, 5, 6, 7, true, ep2, 9, &now));
        assert!(cache
            .lookup(
                0,
                0x1000,
                10,
                ep2,
                |b, c, s, n| ring.is_range_clean_at(b, c, s, n),
                |_| 0,
            )
            .is_none());
        assert_eq!(cache.entries[0].kind, 0);
        // `mirror_count == 0` stays fresh across `mirror_epoch` bumps.
        assert!(cache
            .lookup(1, 0x2000, 20, ep2, |_, _, _, _| unreachable!(), |_| 0)
            .is_some());

        // Every hard context/epoch guard change (including regressed `mirror_epoch`) clears all entries.
        let cases: &[(u64, u64, u32, u64, u64, u64, usize, bool, u64, u64, Counts)] = &[
            (2, 2, 3, 4, 5, 6, 7, true, 8, 9, now),
            (1, 3, 3, 4, 5, 6, 7, true, 8, 9, now),
            (1, 2, 4, 4, 5, 6, 7, true, 8, 9, now),
            (1, 2, 3, 5, 5, 6, 7, true, 8, 9, now),
            (1, 2, 3, 4, 6, 6, 7, true, 8, 9, now),
            (1, 2, 3, 4, 5, 7, 7, true, 8, 9, now),
            (1, 2, 3, 4, 5, 6, 8, true, 8, 9, now),
            (1, 2, 3, 4, 5, 6, 7, false, 8, 9, now),
            (1, 2, 3, 4, 5, 6, 7, true, 7, 9, now),
            (1, 2, 3, 4, 5, 6, 7, true, 8, 10, now),
            (1, 2, 3, 4, 5, 6, 7, true, 8, 9, Counts { moved: [9, 2, 3], ..now }),
            (1, 2, 3, 4, 5, 6, 7, true, 8, 9, Counts { buffers: 11, ..now }),
            (1, 2, 3, 4, 5, 6, 7, true, 8, 9, Counts { textures: 21, ..now }),
            (1, 2, 3, 4, 5, 6, 7, true, 8, 9, Counts { objects: 31, ..now }),
        ];
        cache.invalidate_all();
        for (i, &(sg, tg, pe, p, lid, ls, hk, pk, me, se, ref nw)) in cases.iter().enumerate() {
            assert!(!cache.sync_context(1, 2, 3, 4, 5, 6, 7, true, 8, 9, &now));
            cache.record(0, 0x1000, 10, At::Slot(0), 0, 8, 0xAA, 64, 4, 8);
            assert!(!cache.sync_context(sg, tg, pe, p, lid, ls, hk, pk, me, se, nw), "case {i}");
            assert!(cache.lookup(0, 0x1000, 10, me, |_, _, _, _| true, |_| 0).is_none(), "case {i} kept stale entry");
            cache.invalidate_all();
        }

        // `invalidate_slot` clears only matching slot tag; `pack_t252 == false` ignores `shift_epoch`.
        assert!(!cache.sync_context(1, 2, 3, 4, 5, 6, 7, false, 8, 100, &now));
        cache.record(0, 0x1000, 10, At::Slot(0), 0, 8, 0xAA, 64, 4, 8);
        cache.record(1, 0x2000, 20, At::Slot(1), 0, 8, 0xBB, 128, 4, 8);
        assert!(cache.sync_context(1, 2, 3, 4, 5, 6, 7, false, 8, 999, &now));
        cache.invalidate_slot(8);
        assert!(cache.lookup(0, 0x1000, 10, 8, |_, _, _, _| true, |_| 0).is_some());
        cache.invalidate_slot(0);
        assert!(cache.lookup(0, 0x1000, 10, 8, |_, _, _, _| true, |_| 0).is_none());
        assert!(cache.lookup(1, 0x2000, 20, 8, |_, _, _, _| true, |_| 0).is_some());
        cache.invalidate_all();
        assert!(cache.lookup(1, 0x2000, 20, 8, |_, _, _, _| true, |_| 0).is_none());
    }

    #[test]
    fn w17_seen_epochs_and_unread_no_alloc() {
        let seen = Seen {
            live_epoch: 11,
            list_epoch: 12,
            buf_epoch: 13,
            tex_epoch: 14,
            obj_epoch: 15,
            ..Seen::default()
        };
        assert_eq!(
            seen.epochs(),
            SeenEpochs { live: 11, list: 12, buf: 13, tex: 14, obj: 15 }
        );
        let entry = State::seen_entry_unread(&seen, 7, 1, ResourceType::Srv, 2048);
        assert_eq!(entry.word, 7);
        assert!(entry.owed);
        assert_eq!(entry.lasts, Lasts::Counts);
        assert!(seen.pages.is_empty());
    }

    #[test]
    fn bnt041_copy_raw_records_into_preserves_stable_capacities() {
        let mut built_records: Vec<RawRecord> = Vec::with_capacity(64);
        let mut looked: Vec<RawRecord> = Vec::with_capacity(16);
        for k in 0..10u64 {
            looked.push(RawRecord([k + 1, k + 2, k + 3, k + 4]));
        }
        let built_ptr = built_records.as_ptr();
        let built_cap = built_records.capacity();
        let looked_ptr = looked.as_ptr();
        let looked_cap = looked.capacity();

        // Repeated copies never swap/ping-pong backing pointers or capacities.
        for _ in 0..4 {
            copy_raw_records_into(&mut built_records, &looked);
            assert_eq!(built_records.as_ptr(), built_ptr);
            assert_eq!(built_records.capacity(), built_cap);
            assert_eq!(looked.as_ptr(), looked_ptr);
            assert_eq!(looked.capacity(), looked_cap);
            assert_eq!(built_records.len(), looked.len());
            for (a, b) in built_records.iter().zip(&looked) {
                assert_eq!(a.0, b.0);
            }
        }

        // Larger source grows `dst` once and keeps that capacity on empty clear.
        let big: Vec<RawRecord> = (0..80u64)
            .map(|k| RawRecord([k, k ^ 1, k ^ 2, k ^ 3]))
            .collect();
        copy_raw_records_into(&mut built_records, &big);
        assert_eq!(built_records.len(), big.len());
        assert!(built_records.capacity() >= big.len());
        for (a, b) in built_records.iter().zip(&big) {
            assert_eq!(a.0, b.0);
        }
        let grown_cap = built_records.capacity();
        copy_raw_records_into(&mut built_records, &[]);
        assert!(built_records.is_empty());
        assert_eq!(built_records.capacity(), grown_cap);
    }

    #[test]
    fn w25_list_entry_fast_skip_post_stand_miss_and_any_unread() {
        use crate::descriptor::stage::Quick;
        // Mirror private flag bits from `descriptor::stage` (asserted below via accessors).
        const LIST_STEADY_TEX: u32 = 1 << 30;
        const FED_HELD_READ: u32 = 1 << 29;
        const OF_NOTHING: u32 = 1 << 28;
        let mk = |flags: u32| Quick {
            index: 3,
            flags,
            pre_n: 0,
            texture: false,
            carried: false,
            domain: 0,
        };
        assert!(mk(LIST_STEADY_TEX).list_steady_tex());
        assert!(mk(FED_HELD_READ).fed_held_read());
        assert!(mk(OF_NOTHING).of_nothing());
        assert!(!State::list_entry_fast_skip(mk(0), ResourceType::Srv, 7, 7));
        assert!(State::list_entry_fast_skip(mk(OF_NOTHING), ResourceType::Srv, 0, 7));
        assert!(State::list_entry_fast_skip(mk(OF_NOTHING), ResourceType::Uav, 0, 7));
        assert!(State::list_entry_fast_skip(mk(LIST_STEADY_TEX), ResourceType::Srv, 0, 7));
        assert!(!State::list_entry_fast_skip(mk(LIST_STEADY_TEX), ResourceType::Cbv, 0, 7));
        assert!(!State::list_entry_fast_skip(mk(LIST_STEADY_TEX), ResourceType::Uav, 0, 7));
        assert!(State::list_entry_fast_skip(mk(FED_HELD_READ), ResourceType::Srv, 7, 7));
        assert!(State::list_entry_fast_skip(mk(FED_HELD_READ), ResourceType::Cbv, 7, 7));
        assert!(!State::list_entry_fast_skip(mk(FED_HELD_READ), ResourceType::Uav, 7, 7));
        assert!(!State::list_entry_fast_skip(mk(FED_HELD_READ), ResourceType::Srv, 6, 7));

        // Post-`StandMiss` fast-loop resume keeps hit cache live only for untouched transient slots.
        assert!(State::stage_lists_post_stand_miss_cache_live(At::Slot(2), false));
        assert!(!State::stage_lists_post_stand_miss_cache_live(At::Slot(2), true));
        assert!(!State::stage_lists_post_stand_miss_cache_live(At::Persistent(0), false));
        assert!(!State::stage_lists_post_stand_miss_cache_live(At::Persistent(0), true));

        // `scan_entries_reads_dense_full` tracks `any_unread` across small/mid/large + single/multi.
        let e8: Vec<u32> = (0..8u32).collect();
        assert_eq!(State::scan_entries_reads_dense_full(&e8, 8, true, 0xFF, |_| true), (true, [0xFF, 0], false));
        assert_eq!(State::scan_entries_reads_dense_full(&e8, 8, true, 0xFE, |_| true), (true, [0xFE, 0], true));
        assert_eq!(State::scan_entries_reads_dense_full(&e8, 8, false, 0, |k| k < 8), (true, [0xFF, 0], false));
        assert_eq!(State::scan_entries_reads_dense_full(&e8, 8, false, 0, |k| k != 7), (true, [0x7F, 0], true));

        let e64: Vec<u32> = (0..64u32).collect();
        assert_eq!(
            State::scan_entries_reads_dense_full(&e64, 64, true, u64::MAX, |_| true),
            (true, [u64::MAX, 0], false)
        );
        assert_eq!(
            State::scan_entries_reads_dense_full(&e64, 64, true, u64::MAX & !(1u64 << 63), |_| true),
            (true, [u64::MAX & !(1u64 << 63), 0], true)
        );
        assert_eq!(
            State::scan_entries_reads_dense_full(&e64, 64, false, 0, |k| k != 32),
            (true, [u64::MAX & !(1u64 << 32), 0], true)
        );

        let e65: Vec<u32> = (0..65u32).collect();
        assert_eq!(
            State::scan_entries_reads_dense_full(&e65, 65, true, u64::MAX, |_| true),
            (true, [u64::MAX, 0], true)
        );
        assert_eq!(
            State::scan_entries_reads_dense_full(&e65, 65, false, 0, |k| k < 65),
            (true, [u64::MAX, 1], false)
        );
        assert_eq!(
            State::scan_entries_reads_dense_full(&e65, 65, false, 0, |k| k != 64),
            (true, [u64::MAX, 0], true)
        );
        assert_eq!(State::scan_entries_reads_dense_full(&[], 0, true, u64::MAX, |_| true), (false, [0; 2], false));
    }

    #[test]
    fn ns3_33_classify_sm66_table_bind_skips_only_when_safe() {
        // Default OFF (`direct_sm66_on = false`): always Legacy.
        for plan_lists in [false, true] {
            for has_tables in [false, true] {
                for has_used in [false, true] {
                    for has_half in [false, true] {
                        for old_shadows in [false, true] {
                            for is_fw in [false, true] {
                                assert_eq!(
                                    classify_sm66_table_bind(
                                        false,
                                        plan_lists,
                                        has_tables,
                                        has_used,
                                        has_half,
                                        old_shadows,
                                        is_fw,
                                    ),
                                    Sm66TableBindAction::Legacy
                                );
                            }
                        }
                    }
                }
            }
        }
        // Active SM 6.6 with no `SLOT_TABLES` (`!plan.lists`) skips when tables were used.
        assert_eq!(
            classify_sm66_table_bind(true, false, false, true, false, false, false),
            Sm66TableBindAction::SkipDirect
        );
        assert_eq!(
            classify_sm66_table_bind(true, false, false, false, false, false, false),
            Sm66TableBindAction::Legacy
        );
        // `plan.lists == true` without `tables_param` skips only when no `half_dwords`,
        // `old_shadows`, or `frameword` rewrite is required.
        assert_eq!(
            classify_sm66_table_bind(true, true, false, true, false, false, false),
            Sm66TableBindAction::SkipDirect
        );
        assert_eq!(
            classify_sm66_table_bind(true, true, false, false, false, false, false),
            Sm66TableBindAction::SkipDirect
        );
        // `tables_param`, `half_dwords`, `old_shadows`, and `frameword` MUST fall back.
        assert_eq!(
            classify_sm66_table_bind(true, true, true, true, false, false, false),
            Sm66TableBindAction::FallbackLegacy
        );
        assert_eq!(
            classify_sm66_table_bind(true, true, false, true, true, false, false),
            Sm66TableBindAction::FallbackLegacy
        );
        assert_eq!(
            classify_sm66_table_bind(true, true, false, true, false, true, false),
            Sm66TableBindAction::FallbackLegacy
        );
        assert_eq!(
            classify_sm66_table_bind(true, true, false, true, false, false, true),
            Sm66TableBindAction::FallbackLegacy
        );
        // `BNT-105` Bug B: `direct_sm66` shaders without a `SLOT_TABLES` (`t252`) root SRV
        // ignore `t252` and index by raw title descriptor-table offset, so `made_offsets`
        // must be masked out after `FallbackLegacy`.
        assert_eq!(made_mask_for_stage(false, false, 0b1011), 0b1011);
        assert_eq!(made_mask_for_stage(false, true, 0b1011), 0b1011);
        assert_eq!(made_mask_for_stage(true, true, 0b1011), 0b1011);
        assert_eq!(made_mask_for_stage(true, false, 0b1011), 0);
    }

    #[test]
    fn bnt105_capped_heap_fail_closes_skip_direct() {
        // Default (`shader_direct = false`): ALWAYS disabled regardless of other flags.
        assert!(!direct_sm66_skip_allowed(false, false, false, false, false, false));
        assert!(!direct_sm66_skip_allowed(true, true, true, false, true, true));
        assert!(!direct_sm66_skip_allowed(false, false, true, false, false, false));

        // (a) Uncapped wide heap (`native_on = true`, `bypass_ready = true`,
        // `shader_direct = true`, host & shader `IndirectionTable` both OFF):
        // allows `SkipDirect` on clean table binds; legacy rewrites stay `FallbackLegacy`.
        let wide_skip = direct_sm66_skip_allowed(true, true, false, true, true, true);
        assert!(wide_skip);
        assert!(!direct_sm66_skip_allowed(false, true, false, true, true, true));
        assert!(!direct_sm66_skip_allowed(true, false, false, true, true, true));
        assert!(!direct_sm66_skip_allowed(true, true, false, true, false, true));
        assert!(!direct_sm66_skip_allowed(true, true, false, true, true, false));
        assert!(!direct_sm66_skip_allowed(true, true, false, true, false, false));
        assert_eq!(
            classify_sm66_table_bind(wide_skip, true, false, true, false, false, false),
            Sm66TableBindAction::SkipDirect
        );
        assert_eq!(
            classify_sm66_table_bind(wide_skip, true, false, true, true, false, false),
            Sm66TableBindAction::FallbackLegacy
        );

        // (b) Capped 1M heap (`BNT-105` fail-close): `direct_sm66_indirected_predicate`
        // MUST stay `false` until a non-aliasing `Cache: CORE` design exists so
        // `direct_tables` cannot saturate `phys_cap=770,622`.
        let capped_indirected_ok =
            crate::grc_flush::direct_sm66_indirected_predicate(true, true, true, true, true, true, true);
        assert!(!capped_indirected_ok);
        let capped_skip =
            direct_sm66_skip_allowed(false, false, capped_indirected_ok, true, false, false);
        assert!(!capped_skip);
        assert_eq!(
            classify_sm66_table_bind(capped_skip, true, false, true, false, false, false),
            Sm66TableBindAction::Legacy
        );

        // (c) Capped 1M heap + `LARP_INDIRECTION_TABLE=0` mismatch (`indirection = true`,
        // `shader_indirection = false`): BOTH predicate AND `SkipDirect` fail closed (`Legacy`).
        let mismatch_ok = crate::grc_flush::direct_sm66_indirected_predicate(
            true, true, true, true, true, false, true,
        );
        assert!(!mismatch_ok);
        let mismatch_skip =
            direct_sm66_skip_allowed(false, false, mismatch_ok, mismatch_ok, false, true);
        assert!(!mismatch_skip);
        assert!(!direct_sm66_skip_allowed(false, false, true, true, false, true));
        assert!(!direct_sm66_skip_allowed(false, false, true, true, true, false));
        for plan_lists in [false, true] {
            for has_tables in [false, true] {
                for has_used in [false, true] {
                    assert_eq!(
                        classify_sm66_table_bind(
                            mismatch_skip,
                            plan_lists,
                            has_tables,
                            has_used,
                            false,
                            false,
                            false
                        ),
                        Sm66TableBindAction::Legacy
                    );
                }
            }
        }
    }

    #[test]
    fn bnt121_patch_own_table_word_preserves_base_and_respects_strip_packed() {
        let base = [10u32, 20, 30, 40];
        let mut own_packed = base.to_vec();
        let mut pack_called = false;
        assert!(patch_own_table_word(&mut own_packed, 2, 7, false, |idx| {
            pack_called = true;
            idx | (1 << 28)
        }));
        assert!(pack_called);
        assert_eq!(own_packed, vec![10, 20, 7 | (1 << 28), 40]);
        assert_eq!(base, [10, 20, 30, 40]);

        let mut own_stripped = base.to_vec();
        let mut pack_called_stripped = false;
        assert!(patch_own_table_word(&mut own_stripped, 1, 9, true, |idx| {
            pack_called_stripped = true;
            idx | (1 << 28)
        }));
        assert!(!pack_called_stripped);
        assert_eq!(own_stripped, vec![10, 9, 30, 40]);
        assert_eq!(base, [10, 20, 30, 40]);

        assert!(!patch_own_table_word(&mut own_stripped, 4, 99, true, |idx| idx));
        assert_eq!(own_stripped, vec![10, 9, 30, 40]);
    }

    #[test]
    fn bnt121_exposure_measure_stage_and_uav_matcher() {
        assert!(is_exposure_measure_stage(true, "3fe821a8916a4564"));
        assert!(is_exposure_measure_stage(true, "3FE821A8916A4564"));
        assert!(!is_exposure_measure_stage(false, "3fe821a8916a4564"));
        assert!(!is_exposure_measure_stage(true, "3fe821a8916a4565"));
        assert!(!is_exposure_measure_stage(true, "3fe821a8916a456"));

        let make_placed = |unordered: bool, res_kind: u32, fmt: u32, dim: u32, first: u32, num: u32, stride: u32, flags: u32| {
            let mut resource = [0u32; 14];
            resource[0] = res_kind;
            let mut desc = [0u32; 16];
            desc[0] = fmt;
            desc[1] = dim;
            desc[2] = first;
            desc[4] = num;
            desc[5] = stride;
            desc[8] = flags;
            desc[10] = 0x1000;
            desc[11] = 0x2;
            View::Placed(unordered, resource, desc)
        };

        // 16 B raw R32_TYPELESS buffer UAV at base 0x2_0000_1000 + first(4)*4 = 0x2_0000_1010.
        assert_eq!(
            exposure_measure_uav_va(&make_placed(true, 1, 39, 1, 4, 4, 0, 1)),
            Some(0x2_0000_1010)
        );
        // Placed buffer with omitted ViewDimension (0) defaults to BUFFER (1).
        assert_eq!(
            exposure_measure_uav_va(&make_placed(true, 1, 39, 0, 0, 4, 0, 1)),
            Some(0x2_0000_1000)
        );
        // 16 B structured buffer UAV (fmt=0, dim=1, stride=16, num=1, flags=0) — retail 3fe821a8916a4564 shape.
        assert_eq!(
            exposure_measure_uav_va(&make_placed(true, 1, 0, 1, 0, 1, 16, 0)),
            Some(0x2_0000_1000)
        );
        assert_eq!(
            exposure_measure_uav_va(&make_placed(true, 1, 0, 1, 2, 1, 16, 0)),
            Some(0x2_0000_1020)
        );
        assert_eq!(
            exposure_measure_uav_va(&make_placed(true, 1, 0, 1, 0, 4, 4, 0)),
            Some(0x2_0000_1000)
        );
        // Reject SRV, non-buffer, wrong format, non-raw R32_TYPELESS, invalid raw+stride, and wrong byte count.
        assert_eq!(exposure_measure_uav_va(&make_placed(false, 1, 39, 1, 0, 4, 0, 1)), None);
        assert_eq!(exposure_measure_uav_va(&make_placed(true, 3, 39, 1, 0, 4, 0, 1)), None);
        assert_eq!(exposure_measure_uav_va(&make_placed(true, 1, 42, 1, 0, 4, 0, 1)), None);
        assert_eq!(exposure_measure_uav_va(&make_placed(true, 1, 39, 1, 0, 4, 0, 0)), None);
        assert_eq!(exposure_measure_uav_va(&make_placed(true, 1, 39, 1, 0, 4, 16, 1)), None);
        assert_eq!(exposure_measure_uav_va(&make_placed(true, 1, 0, 1, 0, 1, 16, 1)), None);
        assert_eq!(exposure_measure_uav_va(&make_placed(true, 1, 0, 1, 0, 2, 16, 0)), None);
        assert_eq!(exposure_measure_uav_va(&make_placed(true, 1, 0, 1, 0, 4, 0, 0)), None);
        assert_eq!(exposure_measure_uav_va(&make_placed(true, 1, 39, 1, 0, 8, 0, 1)), None);
        assert_eq!(exposure_measure_uav_va(&make_placed(true, 1, 39, 1, 0, 2, 0, 1)), None);
    }

    #[test]
    fn w37_a12_small_raw_srv_uses_bounded_placed_view() {
        use super::force_bounded_raw_srv;

        for len in [1, 4, 16, 63, 64] {
            assert!(force_bounded_raw_srv(true, len), "len={len} SRV must bind bounded view");
            assert!(!force_bounded_raw_srv(false, len), "len={len} non-SRV keeps short word");
        }
        for len in [0, 65, 68, 128, 4096, u32::MAX] {
            assert!(!force_bounded_raw_srv(true, len), "len={len} SRV keeps short word");
            assert!(!force_bounded_raw_srv(false, len), "len={len} non-SRV keeps short word");
        }
    }

    #[test]
    fn bnt105_h1_skip_direct_prepares_views_and_samplers() {
        // Legacy `sampler_tables` (`include_views = false`) skips non-sampler views.
        assert!(State::should_prepare_table_entry(true, false, false));
        assert!(!State::should_prepare_table_entry(false, false, false));
        assert!(!State::should_prepare_table_entry(true, true, false));
        assert!(!State::should_prepare_table_entry(false, true, false));

        // SM 6.6 `direct_tables` (`include_views = true`) MUST prepare both in-bounds
        // sampler and CBV/SRV/UAV view entries while still skipping past-host indices.
        assert!(State::should_prepare_table_entry(true, false, true));
        assert!(State::should_prepare_table_entry(false, false, true));
        assert!(!State::should_prepare_table_entry(true, true, true));
        assert!(!State::should_prepare_table_entry(false, true, true));

        // Dynamic root-indexed view classification covers every `View` variant.
        assert_eq!(
            State::resource_type_of_view(&View::Constant(0x1000, 256)),
            ResourceType::Cbv
        );
        assert_eq!(
            State::resource_type_of_view(&View::Shader(0x1000, None)),
            ResourceType::Srv
        );
        assert_eq!(
            State::resource_type_of_view(&View::Unordered(0x1000, 0, None)),
            ResourceType::Uav
        );
        assert_eq!(
            State::resource_type_of_view(&View::Placed(false, [0; 14], [0; 16])),
            ResourceType::Srv
        );
        assert_eq!(
            State::resource_type_of_view(&View::Placed(true, [0; 14], [0; 16])),
            ResourceType::Uav
        );
        assert_eq!(
            State::resource_type_of_view(&View::Sampler([0; 13])),
            ResourceType::Sampler
        );
        assert_eq!(
            State::resource_type_of_view(&View::ConsoleSampler([0; 27])),
            ResourceType::Sampler
        );
    }

    #[test]
    fn silent_drop_counters_format_and_reset_cleanly() {
        let _ = take_silent_drops();
        assert_eq!(format_silent_drops(&take_silent_drops()), None);
        note_silent_drop(SilentDropReason::IbMissing);
        note_silent_drop(SilentDropReason::BindMemory);
        note_silent_drop(SilentDropReason::BindMemory);
        let snap = take_silent_drops();
        assert_eq!(snap[SilentDropReason::IbMissing as usize], 1);
        assert_eq!(snap[SilentDropReason::BindMemory as usize], 2);
        let msg = format_silent_drops(&snap).expect("non-zero counts should format");
        assert!(msg.contains("total=3"), "{msg}");
        assert!(msg.contains("bind_memory=2"), "{msg}");
        assert!(msg.contains("ib_missing=1"), "{msg}");
        assert_eq!(format_silent_drops(&take_silent_drops()), None);
    }

    #[test]
    fn clear_state_resets_bindings_and_preserves_recorded_lifetimes() {
        let mut s = State::default();
        s.pipeline = 0x1111;
        s.heaps = HeapPair([0x2222, 0x3333]);
        s.graphics.push(Root::Table(0x4444));
        s.compute.push(Root::Table(0x5555));
        s.vertex[0] = VertexView { address: 0x6000, size: 64, stride: 16 };
        s.vertex_mask = 1;
        s.index = IndexView { address: 0x7000, size: 32, format: 57 };
        s.targets.push(0x8000);
        s.target_handles.push(0x8100);
        s.depth = 0x8200;
        s.depth_handle = 0x8300;
        s.targets_set = true;
        s.topology = 4;
        s.topology_set = true;
        s.host_topology = 4;
        s.viewports.push(D3D12_VIEWPORT::default());
        s.scissors.push(RECT::default());
        s.blend = Some([1.0, 0.5, 0.25, 1.0]);
        s.stencil = Some(7);
        s.depth_bounds = Some([0.1, 0.9]);
        s.shading_rate = Some((5, Some([1, 2])));
        s.shading_rate_image = 0x9000;
        s.host_pipeline = 0x9100;
        s.host_roots = [0x9200, 0x9300];
        s.host_heaps = HeapPair([0x9400, 0x9500]);
        s.quad_mask = Some(0xFF);
        s.quad_bits = 0xF;
        // Recorded-work lifetimes that must survive ClearState.
        s.dynamic.push((0xAAA, 1, 4));
        s.upload_blocks.push(UploadBlock { start: 0xBBB, len: 64, copy: None });
        s.discard_tainted_list = 42;
        s.discard_tainted_epoch = 99;
        s.pass_has_drawn = true;
        let gen_before = s.slot_table_gen;

        s.clear_state(0xDEAD as This);

        assert_eq!(s.pipeline, 0xDEAD);
        assert_eq!(s.heaps, HeapPair([0; 2]));
        assert!(s.graphics.is_empty());
        assert!(s.compute.is_empty());
        assert_eq!(s.vertex_mask, 0);
        assert_eq!(s.vertex[0].address, 0);
        assert_eq!(s.index.address, 0);
        assert!(s.targets.is_empty());
        assert!(s.target_handles.is_empty());
        assert_eq!((s.depth, s.depth_handle, s.targets_set), (0, 0, false));
        assert_eq!((s.topology, s.topology_set, s.host_topology), (0, false, 0));
        assert!(s.viewports.is_empty());
        assert!(s.scissors.is_empty());
        assert_eq!(s.blend, None);
        assert_eq!(s.stencil, None);
        assert_eq!(s.depth_bounds, None);
        assert_eq!((s.shading_rate, s.shading_rate_image), (None, 0));
        assert_eq!(s.host_pipeline, 0);
        assert_eq!(s.host_roots, [0; 2]);
        assert_eq!(s.host_heaps, HeapPair([0; 2]));
        assert_eq!((s.quad_mask, s.quad_bits), (None, 0));
        assert_ne!(s.slot_table_gen, gen_before);
        // Preserved lifetimes & open-list recording state.
        assert_eq!(s.dynamic, vec![(0xAAA, 1, 4)]);
        assert_eq!(s.upload_blocks.len(), 1);
        assert_eq!((s.discard_tainted_list, s.discard_tainted_epoch), (42, 99));
        assert!(s.pass_has_drawn);
        assert!(s.dirty);
    }
}
