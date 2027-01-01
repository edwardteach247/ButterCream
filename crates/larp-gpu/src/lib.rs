// Contains work from Larp-Lite (oplite/Larp-Lite), GPL-3.0-or-later.
//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

#[allow(unused_macros)]
macro_rules! println {
    () => { ::larp_core::out::stdout(format_args!("")) };
    ($($arg:tt)*) => { ::larp_core::out::stdout(format_args!($($arg)*)) };
}
#[allow(unused_macros)]
macro_rules! eprintln {
    () => { ::larp_core::out::stderr(format_args!("")) };
    ($($arg:tt)*) => { ::larp_core::out::stderr(format_args!($($arg)*)) };
}

mod submitzones;
mod fgcar;
mod frameword;
pub mod bench_ipc;
pub mod antilag;
mod display_awake;
pub mod xess;
mod xefg;
pub mod hitch;
pub mod framewaits;
mod pacing;
pub(crate) mod outputrate;
pub(crate) mod hags;
pub(crate) mod ui_half;
#[cfg(feature = "aftermath")]
mod aftermath;
mod allocators;
mod amdgen;
mod affinity;
mod askwhy;
pub mod background;
mod bgidle;
mod cacheprune;
mod fgresume;
mod texheap;
mod barriers;
mod byteviews;
mod pix;
pub(crate) mod makeahead;
mod made;
mod heaps;
mod compact;
mod refill;
mod sparse;
pub mod cardmem;
pub mod cardmem_observed;
mod movedoff;
pub mod commit_pressure;
pub mod gpu_details;
mod copyheaps;
mod corona;
pub use corona::set_flare_percent;
mod hostmem;
mod ownedslab;
pub mod onewriter;
mod placedrt;
mod listgate;
mod poolheap;
mod residency;
pub mod heapfeed;
/// What ends the host's render passes, counted.
#[cfg(feature = "diagnostics")]
mod passes;
pub mod pager;
pub mod pieces;
pub mod ram;
pub mod ramcut;
/// Streamed mip levels on the card, under handles (in the title's memory's place).
pub mod mips;
pub mod rampkeep;
pub mod viewkeep;
mod bufobj;
pub(crate) mod bufahead;
pub(crate) mod memman;
pub use memman::register_zlib_release as register_memman_zlib_release;
/// The title's freed view slots, held back from its pool while lists in flight can name them.
pub mod slotfree;
/// Diagnostics: what each host descriptor shows, and those that show a destroyed object.
mod shows;
/// Diagnostics: the slots a material's texture-index table names, by what each names.
#[cfg(feature = "diagnostics")]
pub mod tableslots;
pub mod bvh;
pub mod dlss;
pub mod dlssfg;
pub mod dlssnr;
pub mod framewarp;
pub mod skodar;
pub mod slfg;
pub mod mfg_unlock;
pub mod mfg_unlocker;
mod gbuffer;
mod gametaa;
mod gpu_detile;
pub mod gpu_decomp;
mod karma_awake;
mod oldshadows;
mod rrdecode;
mod rrfixes;
mod rrhold;
mod rrspec;
/// Full barriers around the far-structure ray-tracing gathers on AMD RDNA 2/3/4 and Intel Arc
/// (`LARP_RT_GATHER_BARRIER`, `LARP_RT_PRIMARY_ISOLATE`), after Kelvaroq (`45-larp-frontier 44bb4db`).
mod rtgather;
mod upscale_fallback;
pub mod color_filter;
pub mod postfx;
pub mod ffx;
pub mod fsr;
pub(crate) mod fsr_reactive;
mod fsrfg;
mod mvfg;
pub mod rr;
pub mod rrraw;
pub mod capture;
pub mod screenshot;
pub mod console;
pub mod copyback;
pub mod cpus;
mod cullfirst;
mod drivercache;
pub mod driver_store;
#[cfg(feature = "diagnostics")]
mod constcheck;
#[cfg(feature = "diagnostics")]
pub mod passrec;
#[cfg(feature = "diagnostics")]
mod copystat;
pub mod descriptor;
pub mod grc_flush;
pub mod device;
mod draw;
mod encode;
mod perf_flags;
pub mod dxgi;
pub mod fence;
pub mod frame;
pub mod framecap;
mod gpustats;
pub mod monitor;
mod finals;
pub mod cardzones;
mod fillclose;
mod formatviews;
mod halves;
pub mod hdr;
pub mod hdrauto;
pub mod tonemap;
pub(crate) mod igdext;
pub(crate) mod mesh_rest;
pub(crate) mod posfetch;
pub(crate) mod hudless;
#[path = "host/fedscatter.rs"]
pub mod fedscatter;
mod host;
pub use host::{register_display_mode_sync_hook, register_drag_cancel_hook, register_menu_input_hook};
#[path = "host/ending.rs"]
pub mod host_ending;
mod hostcaps;
pub mod vendor;
mod vrs;
pub(crate) mod ambient;
pub mod mip_bias;
pub mod nvapi;
mod indirect;
pub mod legacy;
pub mod list;
#[cfg(feature = "diagnostics")]
mod loopreport;
pub mod object;
pub mod overlay;
mod output_mode;
pub mod pipeline;
pub mod profile;
mod primitive;
pub mod query;
pub mod queue;
mod queues;
pub mod reflex;
pub mod regions;
pub mod resource;
pub mod root;
pub mod rootsize;
mod rt;
mod sampler;
pub use sampler::{ask_texture_sharpness, parse_texture_sharpness};
pub mod shader_cache;
pub mod shader_replace;
pub mod sharpen;
pub mod stabilise;
pub mod shortcuts;
mod memory;
mod shadow;
mod safecopy;
mod staging;
#[cfg(feature = "diagnostics")]
mod nullviews;
#[cfg(feature = "diagnostics")]
mod skinstat;
pub mod signature;
pub mod texevents;
#[cfg(feature = "diagnostics")]
mod pickwatch;
#[cfg(feature = "diagnostics")]
mod texlevels;
pub mod tdr;
mod texture;
mod titleviews;
pub mod planes;
mod stall;
pub mod streamed;
pub mod tablefill;
pub mod t2_depth_upscale;
mod vmcalls;
mod watch;
pub mod watchdog;
mod work_queue;
pub mod wcheap;
pub mod wcdemand;
#[cfg(feature = "diagnostics")]
mod writers;

pub use host::{
    NvHeapTarget, alt_enter, apply_window_icon, ask_heat_haze, dred_mark_folder, erase_background,
    forget_title_window, heat_haze_stripped, is_noted_title_window, is_title_window,
    note_nv_shader_heap, note_title_window, on_bulk_thread, on_every_report, on_failure,
    on_frame_thread, on_report, presentation_hwnd, set_borderless, set_card_lost_marker,
    window_destroyed,
};
pub use stall::{notices_from, our_wait_open};
pub use output_mode::set_present_size;
pub use hostmem::title_wc_heap;
pub use titleviews::title_memory_view;

/// A switch that is on unless its variable is `0` (`LARP_*` switches, on by default).
pub(crate) fn switch_on(name: &str) -> bool {
    std::env::var(name).map_or(true, |v| v.trim() != "0")
}
/// For the runtime's changes of mapping (`larp-hle` xmem): `f`, a call
/// that maps (`unmap` false) or takes away (true) a view of title memory,
/// timed with our own memory-map calls in diagnostics builds.
pub fn mapping_call<T>(unmap: bool, f: impl FnOnce() -> T) -> T {
    let _zone = if unmap {
        larp_tracy::zone!("title memory: unmap a view")
    } else {
        larp_tracy::zone!("title memory: map a view")
    };
    let t0 = hitch::enabled().then(std::time::Instant::now);
    let out = vmcalls::timed(f, |_| if unmap { vmcalls::Vm::Unmap } else { vmcalls::Vm::Map });
    if let Some(t0) = t0 {
        hitch::record_extra(
            if unmap { hitch::Extra::VmUnmap } else { hitch::Extra::VmMap },
            t0.elapsed().as_micros() as u64,
            0,
        );
    }
    out
}
/// The runtime's memory-map calls other than mapping a view into a
/// placeholder and taking one away ([`mapping_call`]).
#[derive(Clone, Copy)]
pub enum MappingCall {
    /// Splitting a placeholder around a range before mapping a view there,
    /// or joining the placeholders a range lies over.
    Split,
}
/// For the runtime's other memory-map calls: `f`, a call of kind `kind`,
/// timed with our own memory-map calls in diagnostics builds; `ok` says
/// whether it did what it was asked (a split that failed is counted apart).
pub fn mapping_call_of<T>(kind: MappingCall, f: impl FnOnce() -> T, ok: impl FnOnce(&T) -> bool) -> T {
    let _zone = match kind {
        MappingCall::Split => larp_tracy::zone!("title memory: split a placeholder"),
    };
    let t0 = hitch::enabled().then(std::time::Instant::now);
    let out = vmcalls::timed(f, |r| match kind {
        MappingCall::Split if ok(r) => vmcalls::Vm::Split,
        MappingCall::Split => vmcalls::Vm::SplitFailed,
    });
    if let Some(t0) = t0 {
        hitch::record_extra(hitch::Extra::VmSplit, t0.elapsed().as_micros() as u64, 0);
    }
    out
}
/// Diagnostics, for the runtime's changes of mapping: counts `n` under
/// `what` (0 scattered mappings, 1 their pages, 2 their runs of addresses
/// that follow one another, 3 pages mapped where they are shown already,
/// 4 placeholder splits not made as the range was known to be one
/// placeholder, 5 of those mappings failing all the same).
pub fn mapping_note(what: usize, n: u64) {
    #[cfg(feature = "diagnostics")]
    vmcalls::mapping_note(what, n);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (what, n);
}
/// Where a change of title memory's mapping comes from ([`mapping_change`]).
#[derive(Clone, Copy)]
pub enum MappingOrigin {
    /// `XMemMapPhysicalPages` called by `XMemMapPhysicalPagesScatter`, page
    /// by page.
    Scatter,
    /// `XMemMapPhysicalPages` called by the title, returning to `at`; the
    /// title's image is at `image` (0 unknown).
    Title { at: usize, image: usize },
}
/// Diagnostics: one change of title memory's mapping from `origin`, mapping
/// (`map`) or clearing `pages` pages.
pub fn mapping_change(origin: MappingOrigin, map: bool, pages: u64) {
    #[cfg(feature = "diagnostics")]
    vmcalls::mapping_change(origin, map, pages);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (origin, map, pages);
}
pub use watch::{
    ViewShort, kernel_write_begins, kernel_wrote, title_memory_mapped, title_memory_reading,
    title_memory_refreshed, title_memory_remapped, title_memory_remapping, title_memory_unmapped,
    title_memory_view_again, title_memory_view_call, title_memory_view_cut, title_memory_view_short,
    title_memory_view_stays,
};

pub mod bug_bundle;
pub mod cache_gc;
pub mod hairtables;
pub mod xray;
pub mod card_waits;
pub mod hud_layout;
pub mod memwatch;
pub mod offline;
pub mod relaywatch;
pub mod texture_override;
pub mod w4;

/// Marks the current thread as running a critical-path phase (lighting / RT BVH)
/// so synchronous fallback heap sweeps defer to a non-critical worker (`15-larpception`).
pub use draw::set_defer_heap_pass;

pub use cpus::storage_threads_for_vram;

/// Whether the active D3D12 adapter is unified-memory (APU) once `Host` is ready.
#[inline]
pub fn is_uma_if_ready() -> bool {
    host::is_uma_if_ready() || host::uma_opt()
}

/// Whether host ray tracing init determined hardware ray tracing is disabled
/// (`LARP_HW_RT=0`, RDNA 2 default-off, or below DXR 1.1), distinct from pre-init.
#[inline]
pub fn hw_rt_disabled() -> bool {
    rt::is_disabled()
}

/// Whether hardware ray tracing is disabled or expected to be disabled based on
/// `LARP_HW_RT` and (if the host device already exists) RDNA 2 default-off.
/// Never triggers lazy D3D12 device creation.
#[inline]
pub fn hw_rt_expected_off() -> bool {
    rt::hw_rt_expected_off()
}
/// Records asymmetric dual-CCD L3 physical-core masks for NVIDIA preload workers (`02-larpcity #6307`).
pub use affinity::set_preload_cores;
/// Resumable, bounded-duration `LARP_WARM_DRIVER_BLOBS` helpers (`pipeline::blobs`).
pub use pipeline::blobs::{
    WARM_DRIVER_BLOBS_BUDGET, WarmDriverBlobsReport, WarmDriverBlobsStatus,
    spawn_warm_driver_blobs, warm_driver_blobs,
};

/// Build-time `warm-manifest-v2.bin` source-closure digest (`LARP_PIPELINE_SOURCES`).
#[inline]
pub fn pipeline_sources_digest() -> &'static str {
    env!("LARP_PIPELINE_SOURCES")
}

/// Build-time `Cargo.lock` dependency-closure digest for pipeline/shader crates.
#[inline]
pub fn pipeline_lock_digest() -> &'static str {
    env!("LARP_PIPELINE_LOCK_DIGEST")
}

/// On-disk `VSH1` shader cache encoding format version.
#[inline]
pub fn shader_cache_format_version() -> u32 {
    shader_cache::FORMAT_VERSION
}

/// Enables or disables Q3-gated indirect dispatch splitting for full-res SR / 8 px ScreenProbes.
/// Minimum dedicated VRAM (`7 GiB`) required for VRAM-heavy auto-enabled
/// features (`BNT-187` Beer raw reflections, `BNT-189` DLSS Ray Reconstruction)
/// without an explicit env override. Separates `6 GiB` cards (e.g., RTX 2060
/// 6GB, `5186 MiB` budget) from `8 GiB+` laptops (`~7.7+ GiB` reported).
pub const LOW_VRAM_GUARD_BYTES: u64 = 7 << 30;

/// Returns whether a VRAM-guarded feature fits `vram_bytes` (allowing
/// unknown/`0` values), or when `env_override` is explicitly truthy
/// (`1|on|true|yes`).
pub fn low_vram_guard_ok(vram_bytes: Option<u64>, env_override: Option<&str>) -> bool {
    let forced_on = env_override
        .map(str::trim)
        .is_some_and(|raw| matches!(raw.to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"));
    if forced_on {
        return true;
    }
    !matches!(vram_bytes, Some(b) if b > 0 && b < LOW_VRAM_GUARD_BYTES)
}

/// Lightweight DXGI adapter probe returning the maximum dedicated hardware VRAM
/// in bytes across available GPUs (used before D3D12 device init to auto-scale
/// `RtBvhHeap` on >= 24 GB VRAM GPUs without overhead on <= 16 GB cards).
pub fn probe_max_vram_bytes() -> Option<u64> {
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1};
    // SAFETY: standard read-only DXGI adapter enumeration.
    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }.ok()?;
    let mut best: u64 = 0;
    for i in 0u32..16 {
        let Ok(adapter) = (unsafe { factory.EnumAdapters1(i) }) else {
            break;
        };
        if let Ok(desc) = unsafe { adapter.GetDesc1() } {
            if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
                continue;
            }
            best = best.max(desc.DedicatedVideoMemory as u64);
        }
    }
    (best > 0).then_some(best)
}

/// Returns `true` when the selected hardware adapter (`LARP_ADAPTER` or highest
/// dedicated VRAM non-software DXGI adapter) is AMD (`VendorId == 0x1002`).
/// Does not create a D3D12 device.
pub fn primary_adapter_is_amd() -> bool {
    static IS_AMD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *IS_AMD.get_or_init(|| {
        use windows::Win32::Graphics::Dxgi::{
            CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1,
        };
        const AMD_VENDOR_ID: u32 = 0x1002;
        // SAFETY: standard read-only DXGI adapter enumeration.
        let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }) else {
            return false;
        };
        let wanted = std::env::var("LARP_ADAPTER")
            .ok()
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty());
        let wanted_index = wanted.as_deref().and_then(|s| s.parse::<u32>().ok());
        let wanted_sub = wanted
            .as_deref()
            .filter(|s| s.parse::<u32>().is_err())
            .map(str::to_ascii_lowercase);
        let mut best: Option<(u64, bool)> = None;
        for index in 0..32u32 {
            // SAFETY: valid `IDXGIFactory1`.
            let Ok(adapter) = (unsafe { factory.EnumAdapters1(index) }) else {
                break;
            };
            // SAFETY: valid `IDXGIAdapter1`.
            let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
                continue;
            };
            if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
                continue;
            }
            let is_amd = desc.VendorId == AMD_VENDOR_ID;
            if wanted_index == Some(index) {
                return is_amd;
            }
            let end = desc
                .Description
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(desc.Description.len());
            let name = String::from_utf16_lossy(&desc.Description[..end]);
            if wanted_sub
                .as_deref()
                .is_some_and(|sub| name.to_ascii_lowercase().contains(sub))
            {
                return is_amd;
            }
            let vram = desc.DedicatedVideoMemory as u64;
            if best.is_none_or(|(best_vram, _)| vram > best_vram) {
                best = Some((vram, is_amd));
            }
        }
        best.is_some_and(|(_, is_amd)| is_amd)
    })
}

/// Ensures the lazy host D3D12 device is initialized now (used inside
/// `d3d12x::create_device` so AMD's `HighVaInitGuard` spans `D3D12CreateDevice`).
pub fn warm_host_for_init() -> bool {
    host::host().is_some()
}

pub fn set_q3_indirect_split(on: bool) {
    indirect::set_q3_split(on);
}

/// Whether Q3-gated indirect dispatch splitting is currently active.
pub fn q3_indirect_split() -> bool {
    indirect::q3_split()
}

/// Enables or disables Ultra GI temporal-resolve cache widening (`27-cnf-kittygasm` `39bdc67`).
pub fn set_ultra_gi_reflections(on: bool) {
    larp_shader::emit::set_host_ultra_gi_reflections(on);
}

/// Returns `Some(true)` once `Host` is initialized on a modern multi-queue GPU that
/// supports a dedicated async-compute queue (`!one_queue && mesh && !pre_turing_nv`),
/// `Some(false)` on single-queue / Maxwell / Pascal / `!mesh` GPUs, or `None` before
/// D3D12 device initialization completes. Never triggers lazy device creation.
#[inline]
pub fn host_has_async_compute_queue() -> Option<bool> {
    let host = host::host_if_initialized()?;
    let one_queue = queues::for_kind(2) == queues::GRAPHICS;
    let legacy_no_mesh = !hostcaps::of(&host.device).mesh;
    let pre_turing_nv =
        host.is_nvidia() && host.device_id().is_some_and(|id| !vendor::rtx(id));
    Some(!one_queue && !legacy_no_mesh && !pre_turing_nv)
}
