//! Intel XeSS Frame Generation (`LARP_XESS_FG=<2..4>` or `JAXE_XESS_FG=<2..4>`)
//! + Intel XeLL latency reduction (`libxess_fg.dll` and `libxell.dll` in
//! `LARP_XESS_PATH` / `xess\`, ported from `04-jaxe`, GPL-3.0-or-later).

use std::ffi::{CStr, c_char, c_void};
use std::ptr::{null, null_mut};
use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicU8, AtomicU32, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET,
    D3D12_RESOURCE_STATES, D3D12_VIEWPORT, ID3D12CommandQueue, ID3D12Device,
    ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::Win32::Graphics::Dxgi::{
    DXGI_SWAP_CHAIN_DESC1, IDXGIFactory2, IDXGISwapChain3, IDXGISwapChain4,
};
use windows::core::{GUID, Interface};

#[path = "xepacing.rs"]
mod xepacing;

type Handle = *mut c_void;
type LogFn = unsafe extern "C" fn(*const c_char, u32, *mut c_void);

const SUCCESS: i32 = 0;
const INIT_INVERTED_DEPTH: u32 = 1 << 0;
const INIT_HIGH_RES_MV: u32 = 1 << 2;
const INIT_JITTERED_MV: u32 = 1 << 4;
const RES_HUDLESS_COLOR: u32 = 0;
const RES_DEPTH: u32 = 1;
const RES_MOTION_VECTOR: u32 = 2;
const RES_BACK_BUFFER: u32 = 4;
/// `XEFG_D3D12_RV_UNTIL_NEXT_PRESENT` (`S-17`, `[CLEAN-ROOM]`): depth & MV copies
/// reside in our 3-slot input ring and stay valid through the upcoming `Present()`,
/// eliminating Intel runtime's per-frame full-res synchronous copies.
const RV_UNTIL_NEXT_PRESENT: u32 = 0;
const RV_ONLY_NOW: u32 = 1;
/// Auto UI composition mode (`51-larp-battlemage f49af38`).
const UI_MODE_AUTO: u32 = 0;
/// No UI composition (`48-amer 77c3047`).
const UI_MODE_NONE: u32 = 1;
/// Backbuffer + hudless UI composition (`48-amer 77c3047`, default unless `LARP_XEFG_UI_MODE=none|auto`).
const UI_MODE_BACKBUFFER_HUDLESS: u32 = 4;
const LOG_WARNING: u32 = 2;
const XELL_SIMULATION_START: u32 = 0;
const XELL_SIMULATION_END: u32 = 1;
const XELL_RENDERSUBMIT_START: u32 = 2;
const XELL_RENDERSUBMIT_END: u32 = 3;
const XELL_PRESENT_START: u32 = 4;
const XELL_PRESENT_END: u32 = 5;

#[repr(C)]
struct InitParams {
    application_swap_chain: *mut c_void,
    init_flags: u32,
    max_interpolated_frames: u32,
    creation_node_mask: u32,
    visible_node_mask: u32,
    temp_buffer_heap: *mut c_void,
    buffer_heap_offset: u64,
    temp_texture_heap: *mut c_void,
    texture_heap_offset: u64,
    pipeline_library: *mut c_void,
    ui_mode: u32,
}

#[repr(C)]
struct ResourceData {
    kind: u32,
    validity: u32,
    base: [u32; 2],
    size: [u32; 2],
    resource: *mut c_void,
    incoming_state: i32,
}

#[repr(C)]
struct FrameConstants {
    view: [f32; 16],
    projection: [f32; 16],
    jitter: [f32; 2],
    motion_scale: [f32; 2],
    reset_history: u32,
    frame_render_time: f32,
}

#[repr(C)]
#[derive(Default)]
struct PresentStatus {
    frames_presented: u32,
    frame_gen_result: i32,
    is_frame_gen_enabled: u32,
}

#[repr(C)]
#[derive(Default)]
struct Properties {
    required_descriptor_count: u32,
    temp_buffer_heap_size: u64,
    temp_texture_heap_size: u64,
    constant_buffer_size: u64,
    max_supported_interpolations: u32,
}

#[repr(C)]
#[derive(Default)]
struct Version {
    major: u16,
    minor: u16,
    patch: u16,
    reserved: u16,
}

#[repr(C)]
struct SleepParams {
    minimum_interval_us: u32,
    bits: u32,
}

const _: () = {
    assert!(size_of::<InitParams>() == 72);
    assert!(size_of::<ResourceData>() == 40);
    assert!(size_of::<FrameConstants>() == 152);
    assert!(size_of::<Properties>() == 40);
};

type Destroy = unsafe extern "C" fn(Handle) -> i32;

/// SDK 3.0.2 releases proxy COM references, then FG, then XeLL (`01-vodka 0e53bc9`).
struct Owned(Handle, Destroy);

impl Owned {
    fn transfer(self) -> Handle {
        std::mem::ManuallyDrop::new(self).0
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: a successful create handed this guard sole ownership.
        unsafe { (self.1)(self.0) };
    }
}

struct Api {
    create: unsafe extern "C" fn(*mut c_void, *mut Handle) -> i32,
    set_logging: unsafe extern "C" fn(Handle, u32, LogFn, *mut c_void) -> i32,
    set_latency: unsafe extern "C" fn(Handle, Handle) -> i32,
    init_from_desc: unsafe extern "C" fn(
        Handle,
        HWND,
        *const DXGI_SWAP_CHAIN_DESC1,
        *const c_void,
        *mut c_void,
        *mut c_void,
        *const InitParams,
    ) -> i32,
    swap_chain_ptr: unsafe extern "C" fn(Handle, *const GUID, *mut *mut c_void) -> i32,
    properties: unsafe extern "C" fn(Handle, *mut Properties) -> i32,
    set_interpolated: unsafe extern "C" fn(Handle, u32) -> i32,
    set_enabled: unsafe extern "C" fn(Handle, u32) -> i32,
    destroy: unsafe extern "C" fn(Handle) -> i32,
    tag_resource: unsafe extern "C" fn(Handle, *mut c_void, u32, *const ResourceData) -> i32,
    tag_constants: unsafe extern "C" fn(Handle, u32, *const FrameConstants) -> i32,
    set_present_id: unsafe extern "C" fn(Handle, u32) -> i32,
    last_status: unsafe extern "C" fn(Handle, *mut PresentStatus) -> i32,
    xell_create: unsafe extern "C" fn(*mut c_void, *mut Handle) -> i32,
    xell_destroy: unsafe extern "C" fn(Handle) -> i32,
    xell_sleep_mode: unsafe extern "C" fn(Handle, *const SleepParams) -> i32,
    xell_marker: unsafe extern "C" fn(Handle, u32, u32) -> i32,
    xell_sleep: unsafe extern "C" fn(Handle, u32) -> i32,
}

static API: OnceLock<Result<Api, String>> = OnceLock::new();
static VERSION: OnceLock<String> = OnceLock::new();

fn env_asked() -> u32 {
    if let Ok(v) = std::env::var("LARP_XESS_FG").or_else(|_| std::env::var("JAXE_XESS_FG")) {
        let trimmed = v.trim();
        if !trimmed.is_empty() {
            return trimmed
                .trim_end_matches(['x', 'X'])
                .parse()
                .ok()
                .filter(|n| (2..=4).contains(n))
                .unwrap_or(0);
        }
    }
    0
}

fn asked() -> u32 {
    let env = env_asked();
    if env > 0 {
        return env;
    }
    crate::dlssfg::asked_xess_multiplier()
}

/// Generation is wanted at this frame: frame generation is not off in settings
/// and either `LARP_XESS_FG`/`JAXE_XESS_FG` asked for it or XeSS is still the
/// generator selected in F10 (`WL-A12`, `61-aura 5299d68`/`cbdfc09`, GPL-3.0-or-later).
pub(crate) fn wanted_now() -> bool {
    crate::dlssfg::asked_count() > 0 && (env_asked() > 0 || crate::dlssfg::asked_xess_multiplier() > 0)
}

pub(crate) fn on() -> bool {
    asked() > 0
}

fn parse_ui_mode(raw: Option<&str>) -> u32 {
    match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("none" | "1") => UI_MODE_NONE,
        Some("auto" | "0") => UI_MODE_AUTO,
        _ => UI_MODE_BACKBUFFER_HUDLESS,
    }
}

fn configured_ui_mode() -> u32 {
    static MODE: OnceLock<u32> = OnceLock::new();
    *MODE.get_or_init(|| parse_ui_mode(std::env::var("LARP_XEFG_UI_MODE").ok().as_deref()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Startup {
    Disabled,
    Pending,
    Active,
    PlainFallback,
}

static STARTUP: AtomicU8 = AtomicU8::new(Startup::Pending as u8);
static PAUSED: AtomicBool = AtomicBool::new(false);
static AUTO_DISABLED: AtomicBool = AtomicBool::new(false);
static REBUILD_SWAPCHAIN: AtomicBool = AtomicBool::new(false);
static SWAPCHAIN_CREATE_FAILED: AtomicBool = AtomicBool::new(false);
static CAPPED_TO: AtomicU32 = AtomicU32::new(0);
static NEXT_ID: AtomicU32 = AtomicU32::new(0);
static SHOWN_EACH: AtomicU32 = AtomicU32::new(0);
static GENERATED: AtomicU64 = AtomicU64::new(0);

/// Consecutive black or failed XeFG frames before auto-disabling generation for
/// the session while keeping Intel's proxy swap chain in bypass mode (`132-hustler-amd 7a2a943`).
const BLACK_FAIL_STRIKES: u32 = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct BlackScreenGuard {
    strikes: u32,
    disabled: bool,
}

impl BlackScreenGuard {
    /// Records an enabled XeFG frame outcome. Healthy frames reset the consecutive
    /// strike count; returns `true` on the exact transition that trips auto-disable.
    fn observe(&mut self, healthy: bool) -> bool {
        if self.disabled {
            return false;
        }
        if healthy {
            self.strikes = 0;
            return false;
        }
        self.strikes = self.strikes.saturating_add(1);
        if self.strikes >= BLACK_FAIL_STRIKES {
            self.disabled = true;
            return true;
        }
        false
    }

    fn is_disabled(&self) -> bool {
        self.disabled
    }
}

/// Guards against submitting XeFG on undrawn / duplicate-present frames where no
/// new draw call ran since the previous XeFG evaluation (`132-hustler-amd 7a2a943`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct UndrawnGuard {
    last_drawn: u64,
}

impl UndrawnGuard {
    fn allow_submit(&mut self, drawn_now: u64) -> bool {
        if drawn_now == 0 || drawn_now == self.last_drawn {
            return false;
        }
        self.last_drawn = drawn_now;
        true
    }
}

fn phase(requested: bool, state: u8) -> Startup {
    // Once Intel's proxy swap chain is active, keep it alive in bypass mode
    // even if XeSS-FG is toggled OFF live in F10 (prevents `libxell.dll`
    // teardown crashes; `68-hyperport a679f41`).
    if state == Startup::Active as u8 {
        Startup::Active
    } else if !requested {
        Startup::Disabled
    } else if state == Startup::PlainFallback as u8 {
        Startup::PlainFallback
    } else {
        Startup::Pending
    }
}

fn startup() -> Startup {
    phase(on(), STARTUP.load(Acquire))
}

/// True while XeSS-FG owns (or is pending creation of) latency pacing via XeLL.
/// Once startup falls back to plain presentation, returns `false` so Reflex resumes (`01-vodka 0e53bc9`).
pub(crate) fn reserves_latency() -> bool {
    matches!(startup(), Startup::Pending | Startup::Active)
}

/// True while Intel's proxy swap chain is presenting (including live bypass mode).
pub(crate) fn presents() -> bool {
    STARTUP.load(Acquire) == Startup::Active as u8
}

/// Generated frames counted for swap-chain back-buffer sizing (`WL-A18`, `65-sixmoon d2537b1`,
/// `GPL-3.0-or-later`): returns `1` once XeSS-FG is pending or active so the swap chain gets
/// 4 buffers up front without recreating on F10 changes.
#[allow(dead_code)]
pub(crate) fn buffered_for() -> u32 {
    buffered_for_in(startup())
}

fn buffered_for_in(state: Startup) -> u32 {
    u32::from(matches!(state, Startup::Pending | Startup::Active))
}

/// A live XeSS swap chain with generation selected and not paused/auto-disabled, including
/// its first frame (`04-jaxe 60bcd99`).
#[allow(dead_code)]
pub(crate) fn active() -> bool {
    presents() && on() && !PAUSED.load(Relaxed) && !AUTO_DISABLED.load(Acquire)
}

/// Pauses or resumes XeSS-FG generation without tearing down Intel's proxy swap chain.
#[allow(dead_code)]
pub(crate) fn set_paused(paused: bool) {
    PAUSED.store(paused, Relaxed);
}

/// `W14C-12` (`86-aetos 9d08abf`): opt-in `LARP_XEFG_GPU_PACER=1` (default OFF,
/// 100% RVA-safe) smooths late-batch pacing by reserving bounded display-ahead
/// cushion on output 0 after missed slots and relaxing after clean batches.
pub(crate) fn gpu_pacer_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = matches!(
            std::env::var("LARP_XEFG_GPU_PACER")
                .ok()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("1" | "on" | "true" | "yes")
        );
        if on {
            tracing::info!("XeSS-FG: opt-in RVA-safe late-batch GPU pacer enabled (LARP_XEFG_GPU_PACER=1)");
        }
        on
    })
}

#[derive(Debug, Clone, Copy, Default)]
struct LateBatchBoost {
    late_boost_ns: i64,
    clean_firsts: u32,
}

impl LateBatchBoost {
    const MIN_NS: i64 = 500_000;
    const MAX_NS: i64 = 1_000_000;
    const MAX_FRAC: f64 = 0.20;
    const CLEAN_TO_RELAX: u32 = 60;

    fn slot_cushion_ns(&self, first: bool) -> i64 {
        if first { self.late_boost_ns } else { 0 }
    }

    fn observe(&mut self, first: bool, late: bool, interval_ns: f64, outputs: u32) {
        if !first || interval_ns <= 0.0 || outputs == 0 {
            return;
        }
        let batch_ns = interval_ns * f64::from(outputs);
        let ceiling = (Self::MAX_FRAC * batch_ns) as i64;
        let step = ((batch_ns / 48.0) as i64).clamp(Self::MIN_NS, Self::MAX_NS);
        if late {
            self.late_boost_ns = self.late_boost_ns.saturating_add(step).min(ceiling);
            self.clean_firsts = 0;
        } else {
            self.clean_firsts = self.clean_firsts.saturating_add(1);
            if self.clean_firsts >= Self::CLEAN_TO_RELAX {
                self.late_boost_ns = self.late_boost_ns.saturating_sub(step).max(0);
                self.clean_firsts = 0;
            }
        }
    }
}

static LATE_BATCH_BOOST: Mutex<LateBatchBoost> = Mutex::new(LateBatchBoost {
    late_boost_ns: 0,
    clean_firsts: 0,
});

/// True when XeSS-FG generation must be skipped (disabled, explicitly paused,
/// or F10 overlay open, matching DLSS-FG and FSR-FG).
#[inline]
const fn generation_blocked(want_mult: u32, paused: bool, overlay_shown: bool) -> bool {
    want_mult == 0 || paused || overlay_shown
}

/// True when `Host::present` should recreate the swap chain: either because
/// XeSS-FG requested a rebuild, because the user enabled XeSS-FG for the first
/// time in this session, or because an explicit FSR handoff is requested.
/// Toggling XeSS-FG OFF keeps Intel's proxy swap chain alive in bypass mode
/// (`set_enabled(false)`) to avoid `libxell.dll` teardown crashes (`68-hyperport a679f41`).
fn should_rebuild(
    streamline_active: bool,
    rebuild_flag: bool,
    active: bool,
    want: bool,
    create_failed: bool,
    has_api: bool,
    wants_fsr_handoff: bool,
) -> bool {
    if streamline_active {
        return false;
    }
    if rebuild_flag {
        return true;
    }
    (!active && want && !create_failed && has_api) || (active && wants_fsr_handoff)
}

#[allow(dead_code)]
pub(crate) fn needs_swapchain_rebuild() -> bool {
    let streamline_active = crate::slfg::live();
    let rebuild_flag = REBUILD_SWAPCHAIN.swap(false, Acquire);
    let want = on();
    let is_active = presents();
    should_rebuild(
        streamline_active,
        rebuild_flag,
        is_active,
        want,
        SWAPCHAIN_CREATE_FAILED.load(Relaxed),
        api().is_some(),
        false,
    )
}

pub(crate) fn shown_each() -> u32 {
    SHOWN_EACH.load(Relaxed).max(1)
}

pub(crate) fn status() -> Option<(String, u32)> {
    if !active() {
        return None;
    }
    let each = SHOWN_EACH.load(Relaxed);
    (each > 1).then(|| (VERSION.get().cloned().unwrap_or_default(), each))
}

/// If XeSS-FG was clamped below the requested multiplier (e.g. 2x on non-Intel GPUs),
/// returns `(requested, active)` (`16-darlinglucia aae84bc`).
pub(crate) fn capped() -> Option<(u32, u32)> {
    if !active() {
        return None;
    }
    let cap = CAPPED_TO.load(Relaxed);
    let req = asked();
    (cap > 0 && req > cap).then_some((req, cap))
}

/// Checks whether Intel XeSS Frame Generation (`libxess_fg.dll` + `libxell.dll`)
/// is installed in `LARP_XESS_PATH` / `xess\`.
pub(crate) fn available() -> Result<(), String> {
    if let Some(res) = API.get() {
        return res.as_ref().map(|_| ()).map_err(Clone::clone);
    }
    let dir = crate::xess::xess_dir().ok_or_else(|| {
        "LARP_XESS_PATH unset and no xess\\ folder found beside larp.exe".to_owned()
    })?;
    let root = std::path::Path::new(&dir);
    for dll in ["libxess_fg.dll", "libxell.dll"] {
        if !root.join(dll).is_file() {
            return Err(format!("no {dll} in {}", root.display()));
        }
    }
    Ok(())
}

fn load() -> Result<Api, String> {
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW,
    };
    let dir = crate::xess::xess_dir().ok_or("LARP_XESS_PATH unset and no xess\\ folder found")?;
    let open = |name: &str| -> Result<_, String> {
        let path = format!(r"{}\{name}", dir.trim_end_matches(['\\', '/']));
        let wide: Vec<u16> = path.encode_utf16().chain([0]).collect();
        // SAFETY: NUL-terminated path.
        let module = unsafe { LoadLibraryExW(wide.as_ptr(), null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
        if module.is_null() {
            Err(format!("no {path}"))
        } else {
            Ok(module)
        }
    };
    let xell = open("libxell.dll")?;
    let fg = open("libxess_fg.dll")?;
    if unlock_asked() {
        unlock(fg.cast());
    }
    xepacing::install(fg.cast());
    let find = |m, name: &CStr| -> Result<usize, String> {
        // SAFETY: loaded module and NUL-terminated export name.
        unsafe { GetProcAddress(m, name.as_ptr().cast()) }
            .map(|f| f as usize)
            .ok_or_else(|| format!("no {}", name.to_string_lossy()))
    };
    macro_rules! f {
        ($m:expr, $n:literal) => {
            // SAFETY: XeSS FG / XeLL SDK C ABI exports.
            unsafe { std::mem::transmute::<usize, _>(find($m, $n)?) }
        };
    }
    let mut v = Version::default();
    let get_version: unsafe extern "C" fn(*mut Version) -> i32 = f!(fg, c"xefgSwapChainGetVersion");
    // SAFETY: output struct for version query.
    if unsafe { get_version(&mut v) } == SUCCESS {
        let _ = VERSION.set(format!("{}.{}.{}", v.major, v.minor, v.patch));
    }
    Ok(Api {
        create: f!(fg, c"xefgSwapChainD3D12CreateContext"),
        set_logging: f!(fg, c"xefgSwapChainSetLoggingCallback"),
        set_latency: f!(fg, c"xefgSwapChainSetLatencyReduction"),
        init_from_desc: f!(fg, c"xefgSwapChainD3D12InitFromSwapChainDesc"),
        swap_chain_ptr: f!(fg, c"xefgSwapChainD3D12GetSwapChainPtr"),
        properties: f!(fg, c"xefgSwapChainGetProperties"),
        set_interpolated: f!(fg, c"xefgSwapChainSetNumInterpolatedFrames"),
        set_enabled: f!(fg, c"xefgSwapChainSetEnabled"),
        destroy: f!(fg, c"xefgSwapChainDestroy"),
        tag_resource: f!(fg, c"xefgSwapChainD3D12TagFrameResource"),
        tag_constants: f!(fg, c"xefgSwapChainTagFrameConstants"),
        set_present_id: f!(fg, c"xefgSwapChainSetPresentId"),
        last_status: f!(fg, c"xefgSwapChainGetLastPresentStatus"),
        xell_create: f!(xell, c"xellD3D12CreateContext"),
        xell_destroy: f!(xell, c"xellDestroyContext"),
        xell_sleep_mode: f!(xell, c"xellSetSleepMode"),
        xell_marker: f!(xell, c"xellAddMarkerData"),
        xell_sleep: f!(xell, c"xellSleep"),
    })
}

// ---- 3x/4x on cards other than Intel's (`LARP_XESS_UNLOCK`) ------------------------------------------------------
// Re-implemented from OptiScaler NR-PreSR-MFG (#20, GPL-3.0) via CNF-KittyGasm (`36f0a2e`).
// Strictly opt-in (`LARP_XESS_UNLOCK=1`), byte-verified across all 5 sites in SDK 3.0.2
// (`libxess_fg.dll` 1.3.1.78) in memory before any write occurs; unsupported by Intel.

/// Generated frames the patched checks allow (up to 6x; the multiplier asked for is set within it).
const UNLOCK_CEILING: u8 = 5;

/// The five patches: name, RVA in the 1.3.1.78 image, expected bytes (`?` any), replacement bytes.
const UNLOCKS: [(&str, usize, &str, &[u8]); 5] = [
    ("frame-count fallback", 0x20_da4f, "0F 85 CC 00 00 00 83 FB 01 0F 86 C3 00 00 00", &[0xE9, 0xCD, 0x00, 0x00, 0x00, 0x90]),
    ("model downgrade", 0x1a_5de4, "74 09 80 79 64 00 74 03 B0 01 C3 32 C0 C3", &[0xEB, 0x06]),
    ("default ceiling", 0x1a_517d, "BB 03 00 00 00 E8 ? ? ? ? 84 C0 74 0D 48 8B", &[0xBB, UNLOCK_CEILING, 0x00, 0x00, 0x00]),
    ("override clamp", 0x1a_45c2, "C7 87 6C 01 00 00 01 00 00 00 C6 87 68 01 00 00", &[0xC7, 0x87, 0x6C, 0x01, 0x00, 0x00, UNLOCK_CEILING, 0x00, 0x00, 0x00]),
    ("reported maximum", 0x20_973b, "B8 01 00 00 00 89 47 20 33 C0 48 8B 9C 24", &[0xB8, UNLOCK_CEILING, 0x00, 0x00, 0x00]),
];

fn unlock_asked() -> bool {
    std::env::var("LARP_XESS_UNLOCK").ok().is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
    })
}

/// Intel's checks were patched in this run.
static UNLOCKED: AtomicBool = AtomicBool::new(false);

/// Whether `bytes` start with `pattern` (hex bytes, `?` for any).
fn matches_pattern(bytes: &[u8], pattern: &str) -> bool {
    let wanted: Vec<Option<u8>> = pattern.split_whitespace().map(|b| u8::from_str_radix(b, 16).ok()).collect();
    bytes.len() >= wanted.len() && wanted.iter().zip(bytes).all(|(w, b)| w.is_none_or(|w| w == *b))
}

/// The image's size from its PE headers, if they are a PE image's.
///
/// # Safety
/// `base` is a loaded module's base.
unsafe fn image_size(base: *const u8) -> Option<usize> {
    // SAFETY: a loaded module's headers are readable; e_lfanew at 0x3C, SizeOfImage at 56 into optional header.
    unsafe {
        if base.cast::<u16>().read_unaligned() != 0x5A4D {
            return None;
        }
        let nt = base.add(base.add(0x3C).cast::<u32>().read_unaligned() as usize);
        if nt.cast::<u32>().read_unaligned() != 0x4550 {
            return None;
        }
        Some(nt.add(24 + 56).cast::<u32>().read_unaligned() as usize)
    }
}

fn unlock(base: *mut u8) {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: the module was just loaded.
    let Some(size) = (unsafe { image_size(base) }) else {
        tracing::warn!("XeSS 3x/4x unlock: libxess_fg.dll is not a recognized PE image; left as it is");
        return;
    };
    // Verify all 5 sites before patching any byte.
    for (name, at, pattern, _) in UNLOCKS {
        let len = pattern.split_whitespace().count();
        // SAFETY: checked within PE SizeOfImage.
        let found = at + len <= size && matches_pattern(unsafe { std::slice::from_raw_parts(base.add(at), len) }, pattern);
        if !found {
            tracing::warn!(
                site = name,
                "XeSS 3x/4x unlock: not Intel SDK 3.0.2 libxess_fg.dll (1.3.1.78); left unmodified"
            );
            return;
        }
    }
    for (name, at, _, new) in UNLOCKS {
        // SAFETY: matched site in loaded image; temporarily RWX then restored and I-cache flushed.
        unsafe {
            let site = base.add(at);
            let mut old = 0;
            if VirtualProtect(site.cast(), new.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
                tracing::warn!(site = name, "XeSS 3x/4x unlock: could not make site writable; stopped");
                return;
            }
            std::ptr::copy_nonoverlapping(new.as_ptr(), site, new.len());
            VirtualProtect(site.cast(), new.len(), old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), site.cast(), new.len());
        }
    }
    UNLOCKED.store(true, Relaxed);
    tracing::info!(
        most = UNLOCK_CEILING + 1,
        "XeSS 3x/4x unlock: Intel frame count checks patched in memory (opt-in LARP_XESS_UNLOCK=1; unsupported by Intel)"
    );
}

fn api() -> Option<&'static Api> {
    match API.get_or_init(load) {
        Ok(api) => Some(api),
        Err(why) => {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(why, "XeSS frame generation: not loaded; presenting as is");
            }
            None
        }
    }
}

unsafe extern "C" fn log(message: *const c_char, level: u32, _: *mut c_void) {
    if message.is_null() {
        return;
    }
    // SAFETY: NUL-terminated SDK log string.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    if level >= 3 {
        tracing::warn!(%text, "XeSS frame generation");
    } else {
        tracing::info!(%text, "XeSS frame generation");
    }
}

/// Per-frame XeLL sleep lifecycle (`51-larp-battlemage 7912bde`/`bb7cb0b`/`408223d`,
/// GPL-3.0-or-later): only the presenter can claim a sleep, in increasing id order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum SleepState {
    #[default]
    Unclaimed,
    InFlight,
    Completed,
    Failed,
}

/// Opaque simulation tick token. A delayed end cannot target a reused SDK id
/// after a resize, wrap, or swap-chain recreation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameToken {
    generation: u64,
    id: u32,
}

static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);
static SLEEP_ERRORS: AtomicU64 = AtomicU64::new(0);

/// Decoupled pipelined XeLL simulation vs submit/present marker tracks
/// (`51-larp-battlemage 7912bde`/`bb7cb0b`/`408223d`, GPL-3.0-or-later).
#[derive(Clone, Copy, PartialEq, Eq)]
enum SubmitPhase {
    Idle,
    Submitting(Instant),
    Submitted,
    Presenting,
    Closed,
}

#[derive(Clone, Copy)]
struct SimInFlight {
    id: u32,
    started: Instant,
}

#[derive(Default)]
struct MarkerFrame {
    sleep: SleepState,
    sim_started: bool,
    completed_sim: Option<Duration>,
}

struct MarkerCycle {
    id: u32,
    generation: u64,
    current: MarkerFrame,
    next: MarkerFrame,
    sim_in_flight: Option<SimInFlight>,
    submit: SubmitPhase,
    submit_marked: bool,
    active: Duration,
}

impl MarkerCycle {
    fn new(id: u32) -> Self {
        Self {
            id,
            generation: NEXT_GENERATION.fetch_add(1, Relaxed),
            current: MarkerFrame::default(),
            next: MarkerFrame::default(),
            sim_in_flight: None,
            submit: SubmitPhase::Idle,
            submit_marked: false,
            active: Duration::ZERO,
        }
    }

    /// After `Present(N-1)`, prepare `N` and `N+1` before `submit(N)` can overlap
    /// `simulation(N+1)`. Never look across a generation wrap.
    fn sleep_window(&self) -> std::ops::RangeInclusive<u32> {
        self.id..=self.id.saturating_add(1)
    }

    fn frame_mut(&mut self, id: u32) -> Option<&mut MarkerFrame> {
        if id == self.id {
            Some(&mut self.current)
        } else if self.id.checked_add(1) == Some(id) {
            Some(&mut self.next)
        } else {
            None
        }
    }

    fn reserve_sleep(&mut self, id: u32) -> Option<FrameToken> {
        if id != self.id && matches!(self.current.sleep, SleepState::Unclaimed | SleepState::InFlight) {
            return None;
        }
        let frame = self.frame_mut(id)?;
        if frame.sleep != SleepState::Unclaimed {
            return None;
        }
        frame.sleep = SleepState::InFlight;
        Some(FrameToken { generation: self.generation, id })
    }

    fn finish_sleep(&mut self, token: FrameToken, code: i32) -> bool {
        let generation = self.generation;
        let Some(frame) = self.frame_mut(token.id) else { return false };
        if token.generation != generation || frame.sleep != SleepState::InFlight {
            return false;
        }
        frame.sleep = if code == SUCCESS { SleepState::Completed } else { SleepState::Failed };
        true
    }

    fn simulation_start(&mut self, now: Instant) -> Option<u32> {
        // A tick during submit or Present belongs to the next id. Never
        // borrow the current sleep or replay a tick that missed its own.
        let id = if self.submit == SubmitPhase::Idle && !self.current.sim_started {
            self.id
        } else {
            self.id.checked_add(1)?
        };
        if self.sim_in_flight.is_some_and(|f| f.id >= self.id) {
            return None;
        }
        let frame = self.frame_mut(id)?;
        if frame.sleep != SleepState::Completed || frame.sim_started {
            return None;
        }
        frame.sim_started = true;
        self.sim_in_flight = Some(SimInFlight { id, started: now });
        Some(id)
    }

    /// Reverts a failed `XELL_SIMULATION_START` SDK call under `RUNNING` so it
    /// can never authorize downstream `RENDERSUBMIT` markers.
    fn cancel_simulation_start(&mut self) {
        if let Some(sim) = self.sim_in_flight.take()
            && let Some(frame) = self.frame_mut(sim.id)
        {
            frame.sim_started = false;
        }
    }

    fn end_tick(&mut self, frame: FrameToken, now: Instant) -> Option<u32> {
        (frame.generation == self.generation && self.simulation_end(frame.id, now)).then_some(frame.id)
    }

    fn simulation_end(&mut self, id: u32, now: Instant) -> bool {
        let Some(in_flight) = self.sim_in_flight else { return false };
        if in_flight.id != id {
            return false;
        }
        self.sim_in_flight = None;
        // A pipelined tick may finish on either side of `advance()`. An
        // overtaken tick closes its own marker without crediting the new id.
        if let Some(frame) = self.frame_mut(id) {
            frame.completed_sim = Some(now.saturating_duration_since(in_flight.started));
        }
        true
    }

    fn render_submit_start(&mut self, now: Instant) -> Option<u32> {
        if self.submit != SubmitPhase::Idle {
            return None;
        }
        // Freeze the simulation contribution here: allows concurrent `RENDERSUBMIT`
        // while current simulation is still in flight without double-counting overlap.
        self.active = match self.sim_in_flight {
            Some(sim) if sim.id == self.id => now.saturating_duration_since(sim.started),
            _ => self.current.completed_sim.take().unwrap_or_default(),
        };
        self.submit = SubmitPhase::Submitting(now);
        self.submit_marked = self.current.sleep == SleepState::Completed && self.current.sim_started;
        Some(self.id)
    }

    fn seal(&mut self, now: Instant) -> f32 {
        match self.submit {
            SubmitPhase::Submitting(start) => {
                self.active += now.saturating_duration_since(start);
                self.submit = SubmitPhase::Submitted;
            }
            SubmitPhase::Idle => {
                self.active = self.current.completed_sim.take().unwrap_or_default();
                self.submit = SubmitPhase::Closed;
            }
            SubmitPhase::Submitted | SubmitPhase::Presenting | SubmitPhase::Closed => {}
        }
        frame_render_time_ms(self.active.as_secs_f32() * 1000.0)
    }

    fn before_present(&mut self, now: Instant) -> bool {
        self.seal(now);
        if self.submit != SubmitPhase::Submitted {
            return false;
        }
        self.submit = SubmitPhase::Presenting;
        true
    }

    fn advance(&mut self) {
        let next = self.id.wrapping_add(1);
        if next == 0 {
            *self = Self::new(next);
            return;
        }
        self.id = next;
        self.current = std::mem::take(&mut self.next);
        self.submit = SubmitPhase::Idle;
        self.submit_marked = false;
        self.active = Duration::ZERO;
    }

    fn next_unused_id(&self) -> u32 {
        // Resize and recreation discard both slots, including failed waits.
        self.id.wrapping_add(if self.next.sleep == SleepState::Unclaimed { 1 } else { 2 })
    }

    fn reset_for_resize(&mut self) {
        *self = Self::new(self.next_unused_id());
    }
}

static SIM_HOOK_SEEN: AtomicBool = AtomicBool::new(false);
static MARKER_BUSY: AtomicU64 = AtomicU64::new(0);
static MARKER_ERRORS: AtomicU64 = AtomicU64::new(0);
static SIM_START_SKIPS: AtomicU64 = AtomicU64::new(0);
static SIM_END_SKIPS: AtomicU64 = AtomicU64::new(0);
static SUBMIT_SKIPS: AtomicU64 = AtomicU64::new(0);

/// Consecutive presents showing fewer pictures than requested before warning once per multiplier
/// (`60-vodka-rdna a9cf333`).
const SHORT_STREAK_WARN: u32 = 180;

#[derive(Default)]
struct ShortRun {
    streak: u32,
    last_mult: u32,
    warned_mult: u32,
}

impl ShortRun {
    fn presented(&mut self, shown: u32, multiplier: u32) -> bool {
        if self.last_mult != multiplier {
            self.last_mult = multiplier;
            self.streak = 0;
        }
        if multiplier < 2 || shown == 0 || shown >= multiplier {
            self.streak = 0;
            return false;
        }
        self.streak = self.streak.saturating_add(1);
        if self.streak >= SHORT_STREAK_WARN && self.warned_mult != multiplier {
            self.warned_mult = multiplier;
            return true;
        }
        false
    }
}

struct Running {
    fg: Handle,
    xell: Handle,
    cycle: MarkerCycle,
    flags: u32,
    ui_mode: u32,
    interpolated: u32,
    most: u32,
    enabled: bool,
    tagged: bool,
    /// Consecutive tagged presents (`W16A-8` clean-room hysteresis for opt-in `xellSleep`).
    tagged_streak: u32,
    /// Consecutive presents showing fewer pictures than the multiplier.
    short: ShortRun,
    /// Skips XeFG submission on undrawn / duplicate-present frames.
    undrawn: UndrawnGuard,
    /// 3-strike consecutive black/failed-frame auto-disable state machine.
    guard: BlackScreenGuard,
    /// Timestamp of the last tagged present for `frame_render_time` when legacy markers drive `tag()`.
    last_present: Option<Instant>,
    /// Retains the current and previous frame's `[ID3D12Resource; 2]` depth+MV copies
    /// across `Present()` for `RV_UNTIL_NEXT_PRESENT` (`S-17`, `[CLEAN-ROOM]`).
    held_inputs: [Option<crate::dlssfg::CopyLease>; 2],
}

fn rotate_held_inputs<T>(slots: &mut [Option<T>; 2], current: Option<T>) -> Option<T> {
    let evicted = slots[1].take();
    slots[1] = slots[0].take();
    slots[0] = current;
    evicted
}

/// Clean-room `W16A-8`: `xellSleep` defaults OFF (opt-in via `LARP_XELL_SLEEP=1`)
/// to avoid AMD APU `libxell.dll` sleep-collapse stutters while keeping `xellSetSleepMode(1)`
/// and all 6 XeLL markers active.
fn parse_xell_sleep(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

fn xell_sleep_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_xell_sleep(std::env::var("LARP_XELL_SLEEP").ok().as_deref()))
}

fn should_invoke_xell_sleep(enabled: bool, tagged_streak: u32) -> bool {
    enabled && tagged_streak >= 2
}

impl Running {
    fn mark_id(&mut self, api: &Api, id: u32, marker: u32, close_submit: bool) -> bool {
        tracing::trace!(id, marker, generation = self.cycle.generation, "XeLL marker");
        // SAFETY: `RUNNING` pins XeLL and serializes each transition with its SDK call.
        if unsafe { (api.xell_marker)(self.xell, id, marker) } != SUCCESS {
            if close_submit {
                self.cycle.submit = SubmitPhase::Closed;
            }
            MARKER_ERRORS.fetch_add(1, Relaxed);
            return false;
        }
        true
    }
}

// SAFETY: accessed only under `RUNNING` mutex (pinned across sleep by `PRESENTER`).
unsafe impl Send for Running {}

/// Serializes presenter lifecycle (`tag`, `before_present`, `after_present`,
/// `before_resize`, `swap_chain`) so `xellSleep` can release `RUNNING` without
/// risking teardown/resize/advance while the sleep is in flight.
/// Lock order: ALWAYS `PRESENTER` before `RUNNING`.
static PRESENTER: Mutex<u32> = Mutex::new(0);
static RUNNING: Mutex<Option<Running>> = Mutex::new(None);

fn presenter() -> MutexGuard<'static, u32> {
    PRESENTER.lock().unwrap_or_else(|e| e.into_inner())
}

fn held() -> MutexGuard<'static, Option<Running>> {
    RUNNING.lock().unwrap_or_else(|e| e.into_inner())
}

fn marker_lock<'a, T>(lock: &'a Mutex<T>, busy: &AtomicU64) -> Option<MutexGuard<'a, T>> {
    lock.try_lock().map_err(|_| busy.fetch_add(1, Relaxed)).ok()
}

fn try_marker_id(
    marker: u32,
    skips: &AtomicU64,
    close_submit: bool,
    transition: impl FnOnce(&mut MarkerCycle) -> Option<u32>,
    on_mark_err: impl FnOnce(&mut MarkerCycle),
) -> Option<FrameToken> {
    if !presents() {
        return None;
    }
    let Ok(api) = API.get()? else { return None };
    if let Some(mut running) = marker_lock(&RUNNING, &MARKER_BUSY)
        && let Some(r) = running.as_mut()
        && let Some(id) = transition(&mut r.cycle)
    {
        if r.mark_id(api, id, marker, close_submit) {
            return Some(FrameToken { generation: r.cycle.generation, id });
        }
        on_mark_err(&mut r.cycle);
    }
    skips.fetch_add(1, Relaxed);
    None
}

/// Pipelined XeLL simulation-start marker returning a generation-checked [`FrameToken`].
#[allow(dead_code)]
pub fn simulation_start() -> Option<FrameToken> {
    SIM_HOOK_SEEN.store(true, Relaxed);
    try_marker_id(
        XELL_SIMULATION_START,
        &SIM_START_SKIPS,
        false,
        |c| c.simulation_start(Instant::now()),
        MarkerCycle::cancel_simulation_start,
    )
}

/// Pipelined XeLL simulation-end marker matching a [`FrameToken`] from [`simulation_start`].
#[allow(dead_code)]
pub fn simulation_end(frame: Option<FrameToken>) {
    if let Some(frame) = frame {
        try_marker_id(
            XELL_SIMULATION_END,
            &SIM_END_SKIPS,
            false,
            |c| c.end_tick(frame, Instant::now()),
            |c| {
                if let Some(slot) = c.frame_mut(frame.id) {
                    slot.completed_sim = None;
                }
            },
        );
    }
}

/// Pipelined XeLL render-submit-start marker.
#[allow(dead_code)]
pub(crate) fn render_submit_start() {
    if !presents() {
        return;
    }
    let Some(Ok(api)) = API.get() else { return };
    if let Some(mut running) = marker_lock(&RUNNING, &MARKER_BUSY)
        && let Some(r) = running.as_mut()
        && let Some(id) = r.cycle.render_submit_start(Instant::now())
    {
        if r.cycle.submit_marked && !r.mark_id(api, id, XELL_RENDERSUBMIT_START, false) {
            r.cycle.submit_marked = false;
        }
        return;
    }
    SUBMIT_SKIPS.fetch_add(1, Relaxed);
}

/// Advances the XeLL marker cycle past any in-flight pipelined simulation, drops
/// retained depth+MV ring leases and cached bare target, and pauses FG on resize (`S-17`).
pub(crate) fn before_resize() {
    let _presenter = presenter();
    let mut running = held();
    *DRAWN_BARE.lock().unwrap_or_else(|e| e.into_inner()) = None;
    let (Some(r), Some(api)) = (running.as_mut(), api()) else {
        drop(running);
        crate::dlssfg::drop_input_copies_for_resize();
        return;
    };
    r.held_inputs = [None, None];
    r.cycle.reset_for_resize();
    NEXT_ID.store(r.cycle.next_unused_id(), Relaxed);
    crate::dlssfg::clear_xefg_camera_cache();
    set_enabled(api, r, false);
    drop(running);
    crate::dlssfg::drop_input_copies_for_resize();
}

fn activate<C, R>(
    requested: u32,
    state: &AtomicU8,
    capped: &AtomicU32,
    shown: &AtomicU32,
    slot: &mut Option<R>,
    attempt: impl FnOnce() -> Result<(C, R, u32), String>,
) -> Option<C> {
    if phase(requested != 0, state.load(Acquire)) != Startup::Pending {
        return None;
    }
    match attempt() {
        Ok((chain, running, multiplier)) => {
            *slot = Some(running);
            shown.store(0, Relaxed);
            capped.store(if multiplier < requested { multiplier } else { 0 }, Relaxed);
            state.store(Startup::Active as u8, Release);
            Some(chain)
        }
        Err(why) => {
            shown.store(0, Relaxed);
            capped.store(0, Relaxed);
            SWAPCHAIN_CREATE_FAILED.store(true, Relaxed);
            tracing::warn!(why, "XeSS frame generation declined the swap chain, using plain presentation");
            state.store(Startup::PlainFallback as u8, Release);
            None
        }
    }
}

fn checked(stage: &str, code: i32) -> Result<(), String> {
    if code == SUCCESS { Ok(()) } else { Err(format!("{stage} ({code})")) }
}

pub(crate) fn swap_chain(
    factory: &IDXGIFactory2,
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    hwnd: HWND,
    desc: &DXGI_SWAP_CHAIN_DESC1,
) -> Option<IDXGISwapChain3> {
    if startup() != Startup::Pending {
        return None;
    }
    let _presenter = presenter();
    let mut slot = held();
    activate(asked(), &STARTUP, &CAPPED_TO, &SHOWN_EACH, &mut slot, || {
        build(factory, device, queue, hwnd, desc)
    })
}

fn build(
    factory: &IDXGIFactory2,
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    hwnd: HWND,
    desc: &DXGI_SWAP_CHAIN_DESC1,
) -> Result<(IDXGISwapChain3, Running, u32), String> {
    if crate::queues::bars_xess_fg() {
        return Err(
            "Intel automatic hardware COMPUTE queue is active (avoids Event ID 4101 hang); restart with XeSS-FG enabled or set LARP_COMPUTE_QUEUE=direct"
                .into(),
        );
    }
    let api = API.get_or_init(load).as_ref().map_err(|why| format!("loading: {why}"))?;
    let mut xell = null_mut();
    // SAFETY: live device and out slot.
    checked("XeLL create", unsafe { (api.xell_create)(device.as_raw(), &mut xell) })?;
    if xell.is_null() {
        return Err("null XeLL handle".into());
    }
    let latency = Owned(xell, api.xell_destroy);
    // SAFETY: live XeLL context.
    checked("XeLL sleep mode", unsafe {
        (api.xell_sleep_mode)(xell, &SleepParams { minimum_interval_us: 0, bits: 1 })
    })?;
    let mut fg = null_mut();
    // SAFETY: live device and out slot.
    checked("FG create", unsafe { (api.create)(device.as_raw(), &mut fg) })?;
    if fg.is_null() {
        return Err("null FG handle".into());
    }
    let generation = Owned(fg, api.destroy);
    let flags = INIT_INVERTED_DEPTH;
    let ui_mode = configured_ui_mode();
    let params = InitParams {
        application_swap_chain: null_mut(),
        init_flags: flags,
        max_interpolated_frames: u32::MAX,
        creation_node_mask: 0,
        visible_node_mask: 0,
        temp_buffer_heap: null_mut(),
        buffer_heap_offset: 0,
        temp_texture_heap: null_mut(),
        texture_heap_offset: 0,
        pipeline_library: null_mut(),
        ui_mode,
    };
    let mut chain = null_mut();
    // SAFETY: live handles and params outliving call.
    unsafe {
        if let Err(why) = checked("logging", (api.set_logging)(fg, LOG_WARNING, log, null_mut())) {
            tracing::debug!(why, "XeSS FG logging unavailable");
        }
        checked("latency binding", (api.set_latency)(fg, xell))?;
        checked(
            "initialization",
            (api.init_from_desc)(fg, hwnd, desc, null(), queue.as_raw(), factory.as_raw(), &params),
        )?;
        checked("proxy fetch", (api.swap_chain_ptr)(fg, &IDXGISwapChain4::IID, &mut chain))?;
    }
    if chain.is_null() {
        return Err("null proxy".into());
    }
    // SAFETY: SDK hands out an owned `IDXGISwapChain4` reference; drops before `generation` and `latency` on error.
    let proxy = unsafe { IDXGISwapChain4::from_raw(chain) };
    let mut props = Properties::default();
    // SAFETY: live handle and output struct.
    checked("properties", unsafe { (api.properties)(fg, &mut props) })?;
    let uncapped = std::env::var_os("LARP_XESS_FG_UNCAPPED")
        .or_else(|| std::env::var_os("JAXE_XESS_FG_UNCAPPED"))
        .is_some_and(|v| v == "1");
    let req = asked();
    let most = props.max_supported_interpolations;
    let interpolated = if uncapped {
        req.saturating_sub(1)
    } else {
        req.saturating_sub(1).min(most)
    };
    if interpolated == 0 {
        return Err("no supported interpolation count".into());
    }
    let max_mult = most.saturating_add(1);
    let actual_mult = interpolated.saturating_add(1);
    if !uncapped && req > max_mult {
        tracing::warn!(
            asked = req,
            max_mult,
            actual = actual_mult,
            "XeSS frame generation: requested {req}x, but Intel libxess_fg caps non-Intel GPUs at {max_mult}x (3x/4x require Intel Arc); using {actual_mult}x"
        );
    }
    // SAFETY: live handle.
    checked("interpolation count", unsafe { (api.set_interpolated)(fg, interpolated) })?;
    let swap_chain = proxy.cast().map_err(|e| format!("proxy cast: {e}"))?;
    tracing::info!(
        version = VERSION.get().map_or("?", String::as_str),
        asked = req,
        most = max_mult,
        multiplier = actual_mult,
        ui_mode,
        "XeSS frame generation: its swap chain presents"
    );
    let start_id = NEXT_ID.load(Relaxed);
    let running = Running {
        fg: generation.transfer(),
        xell: latency.transfer(),
        cycle: MarkerCycle::new(start_id),
        flags,
        ui_mode,
        interpolated,
        most,
        enabled: false,
        tagged: false,
        tagged_streak: 0,
        short: ShortRun::default(),
        undrawn: UndrawnGuard::default(),
        guard: BlackScreenGuard::default(),
        last_present: None,
        held_inputs: [None, None],
    };
    Ok((swap_chain, running, actual_mult))
}

/// Which HUD-less picture source a present supplies to Intel XeFG (`WL-A18`,
/// `65-sixmoon c8bef5a`, `GPL-3.0-or-later`).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Bare {
    /// The title's picture copied directly as-is.
    Picture,
    /// `crate::hudless`'s pre-UI copy used directly as-is.
    Copy,
    /// Drawn through `planes::record` (look filter / exposure / scale) from the title's picture.
    DrawnFromPicture,
    /// Drawn through `planes::record` (look filter / exposure / scale) from `hudless`'s copy.
    DrawnFromCopy,
}

/// Selects whether XeFG can tag the HUD-less picture directly or must render it
/// through [`draw_bare`] (`whole`: back buffer is copied, not drawn through look
/// filter/exposure/scale; `planes`: UI is on a separate plane; `copy`: pre-UI copy exists).
#[allow(dead_code)]
pub(crate) fn bare_from(whole: bool, planes: bool, copy: bool) -> Bare {
    match (whole, copy && !planes) {
        (true, true) => Bare::Copy,
        (true, false) => Bare::Picture,
        (false, true) => Bare::DrawnFromCopy,
        (false, false) => Bare::DrawnFromPicture,
    }
}

static DRAWN_BARE: Mutex<Option<([u32; 2], i32, ID3D12Resource)>> = Mutex::new(None);

/// Renders a HUD-less source through `planes::record` (applying the look filter,
/// exposure, and output scaling) into a cached target resting in
/// [`crate::dlssfg::XEFG_INPUT_STATE`] (`WL-A18`, `65-sixmoon c8bef5a`,
/// `GPL-3.0-or-later`, Enhanced Barriers). `ours`: `source` is `hudless`'s copy
/// resting in `COPY_DEST`; otherwise the title's picture already in `PIXEL_SHADER_RESOURCE`.
/// Returns `None` when letterbox/pillarbox bars exist beside the picture.
#[allow(dead_code)]
pub(crate) fn draw_bare(
    host: &crate::host::Host,
    list: &ID3D12GraphicsCommandList,
    source: &ID3D12Resource,
    ours: bool,
    size: [u32; 2],
    format: DXGI_FORMAT,
) -> Option<ID3D12Resource> {
    if crate::planes::aspect_viewport(size).is_some() {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                "XeSS frame generation: window has aspect bars beside the picture; skipping look-filter bare draw (said once)"
            );
        }
        return None;
    }
    let rest = crate::dlssfg::XEFG_INPUT_STATE;
    // SAFETY: live source texture.
    let src_desc = unsafe { source.GetDesc() };
    let mut drawn = DRAWN_BARE.lock().unwrap_or_else(|e| e.into_inner());
    if drawn.as_ref().is_none_or(|(s, f, _)| *s != size || *f != format.0) {
        let mut desc = src_desc;
        desc.Width = u64::from(size[0]);
        desc.Height = size[1];
        desc.Format = format;
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        desc.Alignment = 0;
        desc.DepthOrArraySize = 1;
        desc.MipLevels = 1;
        *drawn = Some((size, format.0, crate::dlssfg::texture(&desc, rest)?));
    }
    let target = drawn.as_ref()?.2.clone();
    drop(drawn);
    let read = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    if ours {
        crate::barriers::record_state_transitions(
            list,
            &[
                (&target, rest, D3D12_RESOURCE_STATE_RENDER_TARGET),
                (source, D3D12_RESOURCE_STATE_COPY_DEST, read),
            ],
        );
    } else {
        crate::barriers::record_state_transitions(
            list,
            &[(&target, rest, D3D12_RESOURCE_STATE_RENDER_TARGET)],
        );
    }
    let done = crate::planes::record(
        host,
        list,
        &target,
        size,
        format,
        source,
        src_desc.Format,
        false,
        crate::planes::UiFlags::default(),
    );
    if ours {
        crate::barriers::record_state_transitions(
            list,
            &[
                (&target, D3D12_RESOURCE_STATE_RENDER_TARGET, rest),
                (source, read, D3D12_RESOURCE_STATE_COPY_DEST),
            ],
        );
    } else {
        crate::barriers::record_state_transitions(
            list,
            &[(&target, D3D12_RESOURCE_STATE_RENDER_TARGET, rest)],
        );
    }
    done.then_some(target)
}

fn flat(m: [[f32; 4]; 4]) -> [f32; 16] {
    let mut out = [0.0; 16];
    for (i, row) in m.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(row);
    }
    out
}

const IDENTITY: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

/// Clamps elapsed frame render time in milliseconds to a finite positive value (`51-larp-battlemage f49af38`).
fn frame_render_time_ms(elapsed_ms: f32) -> f32 {
    if elapsed_ms.is_finite() && elapsed_ms > 0.0 {
        elapsed_ms
    } else {
        0.0
    }
}

fn elapsed_frame_ms(last_present: Option<Instant>, now: Instant) -> f32 {
    last_present.map_or(0.0, |last| {
        frame_render_time_ms(now.saturating_duration_since(last).as_secs_f32() * 1000.0)
    })
}

fn sanitize_motion_scale(scale: [f32; 2]) -> [f32; 2] {
    scale.map(|v| if v == 0.0 || !v.is_finite() { 1.0 } else { v })
}

/// XeLL's wait before frame `id`, releasing `RUNNING` across the blocking
/// SDK call while `_presenter` pins context lifecycle (`51-larp-battlemage 7912bde`).
fn sleep(
    api: &Api,
    _presenter: &MutexGuard<'_, u32>,
    mut running: MutexGuard<'static, Option<Running>>,
    id: u32,
) -> MutexGuard<'static, Option<Running>> {
    let Some(r) = running.as_mut() else {
        return running;
    };
    if !should_invoke_xell_sleep(xell_sleep_enabled(), r.tagged_streak) {
        return running;
    }
    let Some(token) = r.cycle.reserve_sleep(id) else {
        return running;
    };
    let xell = r.xell;
    drop(running);
    let code = {
        let _zone = larp_tracy::zone!("xellSleep");
        // SAFETY: destroy, resize, and id advance all require `PRESENTER`.
        unsafe { (api.xell_sleep)(xell, token.id) }
    };
    let mut running = held();
    let Some(r) = running.as_mut() else {
        return running;
    };
    if !r.cycle.finish_sleep(token, code) {
        return running;
    }
    tracing::trace!(?token, code, "xellSleep returned");
    if code != SUCCESS && SLEEP_ERRORS.fetch_add(1, Relaxed) == 0 {
        tracing::warn!(?token, code, "xellSleep failed; skipping markers for this id");
    }
    running
}

/// Maps an optional letterbox/pillarbox aspect viewport to a clamped integer
/// `(base, size)` rectangle inside `extent` for XeSS-FG color/backbuffer tagging.
fn content_rect(viewport: Option<D3D12_VIEWPORT>, extent: [u32; 2]) -> ([u32; 2], [u32; 2]) {
    let Some(vp) = viewport else {
        return ([0, 0], extent);
    };
    let bx = (vp.TopLeftX.round().max(0.0) as u32).min(extent[0].saturating_sub(1));
    let by = (vp.TopLeftY.round().max(0.0) as u32).min(extent[1].saturating_sub(1));
    let max_w = extent[0].saturating_sub(bx).max(1);
    let max_h = extent[1].saturating_sub(by).max(1);
    let w = (vp.Width.round().max(1.0) as u32).min(max_w);
    let h = (vp.Height.round().max(1.0) as u32).min(max_h);
    ([bx, by], [w, h])
}

#[must_use]
pub(crate) fn tag(
    list: &ID3D12GraphicsCommandList,
    hudless: &ID3D12Resource,
    hudless_state: D3D12_RESOURCE_STATES,
    size: [u32; 2],
) -> Option<crate::dlssfg::CopyLease> {
    let presenter_guard = presenter();
    let mut running = held();
    let Some(api) = api() else {
        return None;
    };
    let (id, idle) = match running.as_ref() {
        Some(r) => (r.cycle.id, r.cycle.submit == SubmitPhase::Idle),
        None => return None,
    };
    let now = Instant::now();
    let pipelined = SIM_HOOK_SEEN.load(Relaxed);
    if !pipelined && idle {
        running = sleep(api, &presenter_guard, running, id);
        if let Some(r) = running.as_mut() {
            if let Some(sim_id) = r.cycle.simulation_start(now) {
                if !r.mark_id(api, sim_id, XELL_SIMULATION_START, false) {
                    r.cycle.cancel_simulation_start();
                } else if r.cycle.simulation_end(sim_id, now) {
                    r.mark_id(api, sim_id, XELL_SIMULATION_END, false);
                }
            }
            if let Some(sub_id) = r.cycle.render_submit_start(now)
                && r.cycle.submit_marked
            {
                r.mark_id(api, sub_id, XELL_RENDERSUBMIT_START, true);
            }
        }
    }
    let active_ms = running.as_mut().map_or(0.0, |r| r.cycle.seal(now));
    if pipelined {
        running = sleep(api, &presenter_guard, running, id);
    }
    let r = running.as_mut()?;
    r.tagged = false;
    // Consume this frame's inputs even when paused or in live bypass mode (`04-jaxe 60bcd99`):
    // reusing them after resuming would pair a new picture with stale depth/MVs.
    let input = if crate::dlssfg::generated_each() == 0 {
        crate::dlssfg::take_for_xefg()
    } else {
        None
    };
    let want_mult = asked();
    // Gate on `wanted_now()` so toggling F10 off or switching generators stops
    // XeSS-FG immediately while keeping the proxy swap chain alive (`WL-A12`).
    // Pause strictly on `overlay::menu_shown()` (`Place::Middle` F10 menu), never
    // F9 corner HUD or top toasts (`Place::Corner`/`Place::Top`).
    if r.guard.is_disabled()
        || !wanted_now()
        || generation_blocked(want_mult, PAUSED.load(Relaxed), crate::overlay::menu_shown())
    {
        set_enabled(api, r, false);
        return None;
    }
    if !r.undrawn.allow_submit(crate::draw::drawn()) {
        COUNTS[UNDRAWN_SKIPS].fetch_add(1, Relaxed);
        static SAID_UNDRAWN: AtomicBool = AtomicBool::new(false);
        if !SAID_UNDRAWN.swap(true, Relaxed) {
            tracing::info!(
                "XeSS frame generation: skipping submission on undrawn/duplicate frame (said once)"
            );
        }
        set_enabled(api, r, false);
        return None;
    }
    if gpu_pacer_enabled() {
        let mut boost = LATE_BATCH_BOOST.lock().unwrap_or_else(|e| e.into_inner());
        let interval_ns = (f64::from(active_ms.max(1.0)) * 1_000_000.0) / f64::from(want_mult.max(2));
        let late = active_ms > 33.4;
        boost.observe(true, late, interval_ns, want_mult);
        let _cushion = boost.slot_cushion_ns(true);
    }
    let uncapped = std::env::var_os("LARP_XESS_FG_UNCAPPED")
        .or_else(|| std::env::var_os("JAXE_XESS_FG_UNCAPPED"))
        .is_some_and(|v| v == "1");
    let wanted_interp = if uncapped {
        want_mult.saturating_sub(1)
    } else {
        want_mult.saturating_sub(1).min(r.most)
    };
    if should_pause_before_set_interpolated(wanted_interp, r.interpolated) {
        // Pause before changing the interpolated count so the next tagged frame resets history cleanly (`20-tequila ef01cace`).
        set_enabled(api, r, false);
        let pauses = INTERP_PAUSES.fetch_add(1, Relaxed) + 1;
        tracing::info!(
            xefg_interp_pauses = pauses,
            from = r.interpolated,
            to = wanted_interp,
            "XeSS frame generation: paused before changing interpolation count (xefg_interp_pauses)"
        );
        // SAFETY: live XeFG handle under presenter lock.
        if unsafe { (api.set_interpolated)(r.fg, wanted_interp) } == SUCCESS {
            r.interpolated = wanted_interp;
            let actual_mult = wanted_interp.saturating_add(1);
            CAPPED_TO.store(if actual_mult < want_mult { actual_mult } else { 0 }, Relaxed);
        }
    }
    let Some(input) = input else {
        COUNTS[NO_INPUTS].fetch_add(1, Relaxed);
        set_enabled(api, r, false);
        return None;
    };
    let want = (if input.depth_inverted {
        INIT_INVERTED_DEPTH
    } else {
        0
    }) | (if input.vectors_jittered {
        INIT_JITTERED_MV
    } else {
        0
    }) | (if input.vectors_at_output {
        INIT_HIGH_RES_MV
    } else {
        0
    });
    if want != r.flags {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                made = r.flags,
                frame = want,
                "XeSS frame generation: frame flags mismatch; presenting as is (said once)"
            );
        }
        set_enabled(api, r, false);
        return None;
    }
    if input.render.contains(&0)
        || input.vectors_size.contains(&0)
        || !input.jitter.iter().chain(&input.vectors_scale).all(|v| v.is_finite())
    {
        COUNTS[NO_INPUTS].fetch_add(1, Relaxed);
        set_enabled(api, r, false);
        return None;
    }
    let tag_res = |kind: u32,
                   validity: u32,
                   res: &ID3D12Resource,
                   (base, rect_size): ([u32; 2], [u32; 2]),
                   state: D3D12_RESOURCE_STATES| ResourceData {
        kind,
        validity,
        base,
        size: rect_size,
        resource: res.as_raw(),
        incoming_state: state.0,
    };
    let rest = crate::dlssfg::XEFG_INPUT_STATE;
    if input.camera_fallback {
        COUNTS[CAMERA_FALLBACKS].fetch_add(1, Relaxed);
    }
    let (view, projection) = input
        .camera
        .map_or((IDENTITY, IDENTITY), |(v, p)| (flat(v), flat(p)));
    let paced_ms = xepacing::render_time_ms();
    let frame_ms = if paced_ms > 0.0 {
        frame_render_time_ms(paced_ms as f32)
    } else if pipelined && active_ms > 0.0 {
        active_ms
    } else if r.enabled {
        elapsed_frame_ms(r.last_present, now)
    } else {
        0.0
    };
    xepacing::note_fed_frame_time(f64::from(frame_ms));
    let constants = FrameConstants {
        view,
        projection,
        jitter: input.jitter,
        motion_scale: sanitize_motion_scale(input.vectors_scale),
        reset_history: u32::from(input.reset || !r.enabled),
        frame_render_time: frame_ms,
    };
    let raw = list.as_raw();
    let bars = crate::planes::aspect_viewport(size);
    let picture = content_rect(bars, size);
    // SAFETY: live XeFG context, open list, live resources held by caller via `CopyLease`
    // and retained across `Present()` in `r.held_inputs` for `RV_UNTIL_NEXT_PRESENT` (`S-17`).
    // Note: `RES_DEPTH` MUST receive `input.render` (depth resolution), never `input.vectors_size`.
    let code = unsafe {
        let mut code = (api.tag_resource)(
            r.fg,
            raw,
            id,
            &tag_res(RES_DEPTH, RV_UNTIL_NEXT_PRESENT, &input.depth, ([0, 0], input.render), rest),
        );
        if code == SUCCESS {
            code = (api.tag_resource)(
                r.fg,
                raw,
                id,
                &tag_res(
                    RES_MOTION_VECTOR,
                    RV_UNTIL_NEXT_PRESENT,
                    &input.vectors,
                    ([0, 0], input.vectors_size),
                    rest,
                ),
            );
        }
        if code == SUCCESS && r.ui_mode != UI_MODE_NONE {
            code = (api.tag_resource)(
                r.fg,
                raw,
                id,
                &tag_res(RES_HUDLESS_COLOR, RV_ONLY_NOW, hudless, picture, hudless_state),
            );
        }
        if code == SUCCESS && bars.is_some() {
            code = (api.tag_resource)(
                r.fg,
                raw,
                id,
                &tag_res(RES_BACK_BUFFER, RV_ONLY_NOW, hudless, picture, hudless_state),
            );
        }
        if code == SUCCESS {
            code = (api.tag_constants)(r.fg, id, &constants);
        }
        code
    };
    if code != SUCCESS {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                code,
                "XeSS frame generation: a frame could not be tagged; presenting as is (said once)"
            );
        }
        if r.guard.observe(false) {
            AUTO_DISABLED.store(true, Release);
            tracing::error!(
                strikes = BLACK_FAIL_STRIKES,
                code,
                "XeSS frame generation: auto-disabled after {BLACK_FAIL_STRIKES} consecutive tag failures; staying in bypass mode"
            );
        }
        let _ = rotate_held_inputs(&mut r.held_inputs, None);
        set_enabled(api, r, false);
        return Some(input.lease);
    }
    let _ = rotate_held_inputs(&mut r.held_inputs, Some(input.lease.clone()));
    r.tagged = true;
    COUNTS[TAGGED].fetch_add(1, Relaxed);
    set_enabled(api, r, true);
    r.last_present = Some(now);
    Some(input.lease)
}

const TAGGED: usize = 0;
const NO_INPUTS: usize = 1;
const PRESENTS: usize = 2;
const WITH_GENERATED: usize = 3;
const SHORT_PRESENTS: usize = 4;
const CAMERA_FALLBACKS: usize = 5;
const UNDRAWN_SKIPS: usize = 6;
static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
static LAST_RESULT: AtomicI32 = AtomicI32::new(0);
static LAST_ENABLED: AtomicU32 = AtomicU32::new(0);

fn report() {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    match *last {
        Some(at) if now.duration_since(at) < std::time::Duration::from_secs(5) => return,
        None => {
            *last = Some(now);
            return;
        }
        _ => *last = Some(now),
    }
    let [tagged, no_inputs, presents, with_generated, short_presents, camera_fallbacks, undrawn_skips] =
        COUNTS.each_ref().map(|c| c.swap(0, Relaxed));
    tracing::info!(
        presents,
        tagged,
        no_upscaler_inputs = no_inputs,
        with_generated,
        short_presents,
        camera_fallbacks,
        undrawn_skips,
        last_result = LAST_RESULT.load(Relaxed),
        reported_enabled = LAST_ENABLED.load(Relaxed),
        "XeSS frame generation: status over the last 5 s"
    );
}

static INTERP_PAUSES: AtomicU64 = AtomicU64::new(0);

#[inline]
fn should_pause_before_set_interpolated(wanted_interp: u32, current_interp: u32) -> bool {
    wanted_interp > 0 && wanted_interp != current_interp
}

/// Evaluates `last_status` return code and `frame_gen_result` while enabled
/// (`NS3-9.1` / `20-tequila ef01cace`).
fn present_outcome(enabled: bool, status_code: i32, status: &PresentStatus) -> Result<u32, String> {
    if status_code != SUCCESS {
        return Err(format!("last_status query failed ({status_code})"));
    }
    if enabled && status.frame_gen_result < 0 {
        return Err(format!("generating failed ({})", status.frame_gen_result));
    }
    Ok(status.frames_presented.saturating_sub(1))
}

fn set_enabled(api: &Api, r: &mut Running, on: bool) {
    if r.enabled != on {
        // SAFETY: live XeFG handle.
        unsafe { (api.set_enabled)(r.fg, u32::from(on)) };
        r.enabled = on;
        r.last_present = None;
        if !on {
            r.tagged_streak = 0;
            SHOWN_EACH.store(0, Relaxed);
        }
    }
}

pub(crate) fn before_present() {
    let _presenter = presenter();
    let mut running = held();
    let (Some(r), Some(api)) = (running.as_mut(), api()) else {
        return;
    };
    let id = r.cycle.id;
    let submitted = r.cycle.before_present(Instant::now());
    let marked = submitted
        && r.cycle.submit_marked
        && r.mark_id(api, id, XELL_RENDERSUBMIT_END, true);
    // SAFETY: live XeFG handle needs its id even when XeLL markers were skipped.
    unsafe { (api.set_present_id)(r.fg, id) };
    if marked {
        r.mark_id(api, id, XELL_PRESENT_START, true);
    }
}

// F9 and the advisor need the latest multiplier, not the last successful
// one. A plain present can leave the proxy enabled for the following frame.
// Return true only for the first generated present, for the one-time log
// (`01-vodka 0494fe7`, #4687).
fn record_present(
    shown: &AtomicU32,
    generated: &AtomicU64,
    enabled: bool,
    code: i32,
    status: &PresentStatus,
) -> bool {
    let each = if enabled && code == SUCCESS && status.frame_gen_result >= 0 && status.frames_presented > 1 {
        status.frames_presented
    } else {
        0
    };
    shown.store(each, Relaxed);
    each > 1 && generated.fetch_add(u64::from(each - 1), Relaxed) == 0
}

pub(crate) fn after_present() {
    let presenter_guard = presenter();
    let mut running = held();
    let (Some(r), Some(api)) = (running.as_mut(), api()) else {
        return;
    };
    let mut status = PresentStatus::default();
    if r.cycle.submit == SubmitPhase::Presenting && r.cycle.submit_marked {
        let id = r.cycle.id;
        r.mark_id(api, id, XELL_PRESENT_END, true);
    }
    // SAFETY: live XeFG handle and output struct.
    let status_code = unsafe { (api.last_status)(r.fg, &mut status) };
    r.cycle.advance();
    NEXT_ID.store(r.cycle.next_unused_id(), Relaxed);
    let sleep_window = r.cycle.sleep_window();
    COUNTS[PRESENTS].fetch_add(1, Relaxed);
    if r.tagged {
        r.tagged_streak = r.tagged_streak.saturating_add(1);
    } else {
        r.tagged_streak = 0;
    }
    let first_generated = record_present(&SHOWN_EACH, &GENERATED, r.enabled, status_code, &status);
    let outcome = present_outcome(r.enabled, status_code, &status);
    if status_code != SUCCESS {
        static SAID_QUERY_FAIL: AtomicU64 = AtomicU64::new(0);
        let n = SAID_QUERY_FAIL.fetch_add(1, Relaxed);
        if n < 4 || n.is_multiple_of(256) {
            tracing::warn!(
                code = status_code,
                count = n + 1,
                error = outcome.as_ref().err().map_or("", String::as_str),
                "XeSS frame generation: last_status query failed; clearing observed state"
            );
        }
        if r.enabled && r.guard.observe(false) {
            AUTO_DISABLED.store(true, Release);
            tracing::error!(
                strikes = BLACK_FAIL_STRIKES,
                code = status_code,
                "XeSS frame generation: auto-disabled after {BLACK_FAIL_STRIKES} consecutive black/failed frames; staying in bypass mode"
            );
            set_enabled(api, r, false);
        }
        report();
        for id in sleep_window {
            running = sleep(api, &presenter_guard, running, id);
        }
        return;
    }
    if status.frames_presented > 1 {
        COUNTS[WITH_GENERATED].fetch_add(1, Relaxed);
    }
    if r.enabled && status.is_frame_gen_enabled != 0 {
        let shown = status.frames_presented;
        let multiplier = r.interpolated.saturating_add(1);
        if shown > 0 && shown < multiplier {
            COUNTS[SHORT_PRESENTS].fetch_add(1, Relaxed);
        }
        if r.short.presented(shown, multiplier) {
            tracing::warn!(
                shown,
                multiplier,
                "XeSS frame generation: Intel's library keeps showing fewer pictures than the multiplier (said once a multiplier)"
            );
        }
    }
    LAST_RESULT.store(status.frame_gen_result, Relaxed);
    LAST_ENABLED.store(status.is_frame_gen_enabled, Relaxed);
    report();
    if r.enabled {
        let healthy = outcome.is_ok() && (!r.tagged || status.frames_presented > 0);
        if !healthy {
            static SAID_FAIL: AtomicU64 = AtomicU64::new(0);
            let n = SAID_FAIL.fetch_add(1, Relaxed);
            if n < 4 || n.is_multiple_of(256) {
                tracing::warn!(
                    result = status.frame_gen_result,
                    presented = status.frames_presented,
                    count = n + 1,
                    "XeSS frame generation: generating failed or presented 0 frames; paused for this frame"
                );
            }
            if r.guard.observe(false) {
                AUTO_DISABLED.store(true, Release);
                tracing::error!(
                    strikes = BLACK_FAIL_STRIKES,
                    result = status.frame_gen_result,
                    presented = status.frames_presented,
                    "XeSS frame generation: auto-disabled after {BLACK_FAIL_STRIKES} consecutive black/failed frames; staying in bypass mode"
                );
            }
            set_enabled(api, r, false);
        } else {
            let _ = r.guard.observe(true);
            if status.frames_presented > 1 {
                crate::overlay::perf::presented_more(u64::from(status.frames_presented - 1));
                if first_generated {
                    tracing::info!(shown = status.frames_presented, "XeSS frame generation: generating");
                }
            }
        }
    }
    // Prime sleep for `N` and `N+1` on the presenting thread (`51-larp-battlemage bb7cb0b`)
    // so pipelined simulation(N+1) can overlap submit(N) without violating sleep-first ordering.
    for id in sleep_window {
        running = sleep(api, &presenter_guard, running, id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xell_sleep_defaults_off_and_requires_two_tagged_frames() {
        assert!(!parse_xell_sleep(None));
        assert!(!parse_xell_sleep(Some("")));
        assert!(!parse_xell_sleep(Some("0")));
        assert!(parse_xell_sleep(Some("1")));
        assert!(parse_xell_sleep(Some(" true ")));
        assert!(!should_invoke_xell_sleep(false, 10));
        assert!(!should_invoke_xell_sleep(true, 0));
        assert!(!should_invoke_xell_sleep(true, 1));
        assert!(should_invoke_xell_sleep(true, 2));
        assert!(should_invoke_xell_sleep(true, 5));
    }

    #[test]
    fn last_multiplier_clears_on_plain_disabled_and_failed_presents_then_recovers() {
        for (enabled, code, result, frames) in [
            (true, SUCCESS, 0, 1),
            (true, SUCCESS, 0, 0),
            (true, -1, 0, 2),
            (true, SUCCESS, -1, 2),
            (false, SUCCESS, 0, 2),
        ] {
            let shown = AtomicU32::new(0);
            let generated = AtomicU64::new(0);
            let first = PresentStatus { frames_presented: 2, ..Default::default() };
            assert!(record_present(&shown, &generated, true, SUCCESS, &first));
            assert_eq!(shown.load(Relaxed), 2);
            assert_eq!(generated.load(Relaxed), 1);
            let next = PresentStatus { frames_presented: frames, frame_gen_result: result, ..Default::default() };
            assert!(!record_present(&shown, &generated, enabled, code, &next));
            assert_eq!(shown.load(Relaxed), 0);
            assert_eq!(generated.load(Relaxed), 1);
            let resumed = PresentStatus { frames_presented: 4, ..Default::default() };
            assert!(!record_present(&shown, &generated, true, SUCCESS, &resumed));
            assert_eq!(shown.load(Relaxed), 4);
            assert_eq!(generated.load(Relaxed), 4);
        }
    }

    #[test]
    fn unlock_site_matches_bytes_with_wildcards() {
        assert!(matches_pattern(&[0xBB, 0x03, 0, 0, 0, 0xE8, 1, 2, 3, 4, 0x84, 0xC0, 0x74, 0x0D, 0x48, 0x8B], UNLOCKS[2].2));
        assert!(!matches_pattern(&[0xBB, 0x05, 0, 0, 0, 0xE8, 1, 2, 3, 4, 0x84, 0xC0, 0x74, 0x0D, 0x48, 0x8B], UNLOCKS[2].2));
        assert!(!matches_pattern(&[0xBB, 0x03], UNLOCKS[2].2));
    }

    #[test]
    fn each_unlock_writes_within_checked_non_wildcard_bytes() {
        for (name, _, pattern, new) in UNLOCKS {
            let checked: Vec<Option<u8>> = pattern.split_whitespace().map(|b| u8::from_str_radix(b, 16).ok()).collect();
            assert!(new.len() <= checked.len(), "{name}");
            assert!(checked[..new.len()].iter().all(Option::is_some), "{name} writes over an unchecked byte");
            assert!(checked.iter().zip(new.iter()).any(|(c, n)| *c != Some(*n)), "{name} changes nothing");
        }
    }

    #[test]
    fn xefg_ui_mode_auto_frame_time_and_motion_scale_sanitize() {
        assert_eq!(std::mem::size_of::<InitParams>(), 72);
        assert_eq!(std::mem::offset_of!(InitParams, ui_mode), 64);
        assert_eq!(UI_MODE_AUTO, 0);
        assert_eq!(frame_render_time_ms(16.666), 16.666);
        assert_eq!(frame_render_time_ms(0.0), 0.0);
        assert_eq!(frame_render_time_ms(-4.0), 0.0);
        assert_eq!(frame_render_time_ms(f32::NAN), 0.0);
        assert_eq!(frame_render_time_ms(f32::INFINITY), 0.0);
        let t0 = Instant::now();
        let t1 = t0 + std::time::Duration::from_micros(16_667);
        assert_eq!(elapsed_frame_ms(None, t0), 0.0);
        assert_eq!(elapsed_frame_ms(Some(t0), t0), 0.0);
        assert!((elapsed_frame_ms(Some(t0), t1) - 16.667).abs() < 0.01);
        assert_eq!(sanitize_motion_scale([0.0, f32::NAN]), [1.0, 1.0]);
        assert_eq!(sanitize_motion_scale([-1920.0, 1080.0]), [-1920.0, 1080.0]);
        assert_eq!(parse_ui_mode(None), UI_MODE_BACKBUFFER_HUDLESS);
        assert_eq!(parse_ui_mode(Some("hudless")), UI_MODE_BACKBUFFER_HUDLESS);
        assert_eq!(parse_ui_mode(Some("none")), UI_MODE_NONE);
        assert_eq!(parse_ui_mode(Some("1")), UI_MODE_NONE);
        assert_eq!(parse_ui_mode(Some("auto")), UI_MODE_AUTO);
        assert_eq!(parse_ui_mode(Some("0")), UI_MODE_AUTO);
    }

    fn complete_sleep(c: &mut MarkerCycle) {
        let owner = c.reserve_sleep(c.id).unwrap();
        assert!(c.finish_sleep(owner, SUCCESS));
    }

    #[test]
    fn startup_is_terminal_bypass_mode_stays_active_and_owned_drops_reverse() {
        assert_eq!(phase(false, Startup::Pending as u8), Startup::Disabled);
        assert_eq!(phase(false, Startup::PlainFallback as u8), Startup::Disabled);
        // Active Intel proxy swap chain stays Active in bypass mode when toggled OFF live.
        assert_eq!(phase(false, Startup::Active as u8), Startup::Active);
        for state in [Startup::Pending, Startup::Active, Startup::PlainFallback] {
            assert_eq!(phase(true, state as u8), state);
        }

        // Bypass-mode rebuild policy (`68-hyperport a679f41`):
        assert!(!should_rebuild(true, true, false, true, false, true, false), "Streamline owns swapchain");
        assert!(should_rebuild(false, true, true, false, false, true, false), "explicit rebuild flag wins");
        assert!(should_rebuild(false, false, false, true, false, true, false), "first-time enable builds proxy");
        assert!(!should_rebuild(false, false, false, true, true, true, false), "prior failure stops retry");
        assert!(!should_rebuild(false, false, true, false, false, true, false), "toggling OFF keeps proxy in bypass mode");
        assert!(should_rebuild(false, false, true, false, false, true, true), "explicit FSR handoff rebuilds");

        static ORDER: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        unsafe extern "C" fn destroy(h: Handle) -> i32 {
            ORDER.lock().unwrap().push(h as usize);
            SUCCESS
        }
        ORDER.lock().unwrap().clear();
        let state = AtomicU8::new(Startup::Pending as u8);
        let cap = AtomicU32::new(0);
        let shown = AtomicU32::new(0);
        let mut slot = None;
        let failed: Option<u32> = activate(4, &state, &cap, &shown, &mut slot, || {
            let _a = Owned(1usize as Handle, destroy);
            let _b = Owned(2usize as Handle, destroy);
            Err("boom".into())
        });
        assert_eq!(failed, None);
        assert_eq!(phase(true, state.load(Acquire)), Startup::PlainFallback);
        assert_eq!(*ORDER.lock().unwrap(), [2, 1]);
        assert_eq!(activate(4, &state, &cap, &shown, &mut slot, || -> Result<(u32, (), u32), String> { panic!() }), None);
    }

    #[test]
    fn marker_cycle_enforces_sleep_state_frame_tokens_and_concurrent_rendersubmit() {
        let mut c = MarkerCycle::new(10);
        let t0 = Instant::now();
        let ms = Duration::from_millis;

        // Simulation cannot start before its own sleep completes.
        assert_eq!(c.simulation_start(t0), None);
        let owner = c.reserve_sleep(10).unwrap();
        assert_eq!(c.current.sleep, SleepState::InFlight);
        assert_eq!(c.reserve_sleep(10), None);
        assert_eq!(c.reserve_sleep(11), None, "cannot sleep N+1 before N finishes");
        assert_eq!(c.simulation_start(t0), None);
        assert!(c.finish_sleep(owner, SUCCESS));

        // Concurrent RENDERSUBMIT while simulation 10 is still in flight counts overlap once.
        assert_eq!(c.simulation_start(t0), Some(10));
        let token10 = FrameToken { generation: c.generation, id: 10 };
        let next = c.reserve_sleep(11).unwrap();
        assert!(c.finish_sleep(next, SUCCESS));
        assert_eq!(c.render_submit_start(t0 + ms(3)), Some(10));
        assert!(c.submit_marked);
        assert_eq!(c.end_tick(token10, t0 + ms(5)), Some(10));
        assert_eq!(c.seal(t0 + ms(7)), 7.0);
        assert!(c.before_present(t0 + ms(7)));
        c.advance();
        assert_eq!(c.id, 11);
        assert_eq!(c.current.sleep, SleepState::Completed, "carried N+1 sleep forward");

        // Sleep failure suppresses markers until advance.
        let mut fail = MarkerCycle::new(5);
        let f_tok = fail.reserve_sleep(5).unwrap();
        assert!(fail.finish_sleep(f_tok, -1));
        assert_eq!(fail.current.sleep, SleepState::Failed);
        assert_eq!(fail.simulation_start(t0), None);
        assert_eq!(fail.render_submit_start(t0), Some(5));
        assert!(!fail.submit_marked);
        fail.advance();
        complete_sleep(&mut fail);
        assert_eq!(fail.simulation_start(t0), Some(6));

        // Resize past u32::MAX wraparound invalidates stale FrameTokens.
        let mut wrap = MarkerCycle::new(u32::MAX - 1);
        complete_sleep(&mut wrap);
        let stale = wrap.reserve_sleep(u32::MAX).unwrap();
        assert!(wrap.finish_sleep(stale, SUCCESS));
        assert_eq!(wrap.render_submit_start(t0), Some(u32::MAX - 1));
        assert_eq!(wrap.simulation_start(t0), Some(u32::MAX));
        wrap.reset_for_resize();
        assert_eq!(wrap.id, 0);
        assert_ne!(wrap.generation, stale.generation);
        assert_eq!(wrap.end_tick(stale, t0), None);
        assert!(!wrap.finish_sleep(stale, SUCCESS));
        complete_sleep(&mut wrap);
        assert_eq!(wrap.simulation_start(t0), Some(0));
        // Camera fallback counter index stays within COUNTS bounds.
        assert!(CAMERA_FALLBACKS < COUNTS.len());
    }

    #[test]
    fn undrawn_guard_and_three_strike_black_screen_auto_disable() {
        let mut undrawn = UndrawnGuard::default();
        assert!(!undrawn.allow_submit(0), "never submit before any draw");
        assert!(undrawn.allow_submit(10), "first drawn frame submits");
        assert!(!undrawn.allow_submit(10), "duplicate undrawn present skipped");
        assert!(undrawn.allow_submit(25), "next drawn frame submits");
        assert!(UNDRAWN_SKIPS < COUNTS.len());

        let mut guard = BlackScreenGuard::default();
        assert!(!guard.is_disabled());
        // Two consecutive strikes do not trip; a healthy frame resets back to 0.
        assert!(!guard.observe(false));
        assert!(!guard.observe(false));
        assert!(!guard.observe(true));
        assert_eq!(guard.strikes, 0);
        assert!(!guard.is_disabled());
        // Three consecutive strikes trip auto-disable once and remain latched.
        assert!(!guard.observe(false));
        assert!(!guard.observe(false));
        assert!(guard.observe(false));
        assert!(guard.is_disabled());
        assert!(!guard.observe(true), "auto-disable stays latched after tripping");
        assert!(guard.is_disabled());
        assert!(!guard.observe(false));
    }

    #[test]
    fn generation_pauses_when_f10_overlay_is_shown() {
        assert!(!generation_blocked(2, false, false));
        assert!(generation_blocked(0, false, false));
        assert!(generation_blocked(2, true, false));
        assert!(generation_blocked(2, false, true));
    }

    #[test]
    fn gpu_pacer_late_batch_boost_is_bounded_and_relaxes() {
        let mut boost = LateBatchBoost::default();
        // 30 fps real / 60 fps 2x output -> interval 16.6 ms, batch 33.3 ms -> ceiling 6.6 ms.
        boost.observe(false, true, 16_666_667.0, 2);
        assert_eq!(boost.late_boost_ns, 0, "only output 0 earns inter-batch cushion");
        boost.observe(true, true, 16_666_667.0, 2);
        assert!(boost.slot_cushion_ns(true) >= LateBatchBoost::MIN_NS);
        assert_eq!(boost.slot_cushion_ns(false), 0);
        let after_one = boost.late_boost_ns;
        for _ in 0..LateBatchBoost::CLEAN_TO_RELAX {
            boost.observe(true, false, 16_666_667.0, 2);
        }
        assert!(boost.late_boost_ns < after_one);
    }

    #[test]
    fn short_run_warns_once_per_multiplier_and_resets_on_full_present() {
        let mut run = ShortRun::default();
        for _ in 1..SHORT_STREAK_WARN {
            assert!(!run.presented(1, 2));
        }
        assert!(run.presented(1, 2));
        assert!(!run.presented(1, 2));
        assert!(!run.presented(2, 2));
        for _ in 0..SHORT_STREAK_WARN {
            assert!(!run.presented(1, 2));
        }
        for _ in 1..SHORT_STREAK_WARN {
            assert!(!run.presented(2, 4));
        }
        assert!(run.presented(2, 4));
    }

    #[test]
    fn content_rect_tracks_16_10_and_21_9_and_clamps_bounds() {
        assert_eq!(content_rect(None, [1920, 1080]), ([0, 0], [1920, 1080]));
        // 16:9 content inside 2560x1600 (16:10): letterboxed horizontally full width, inset vertically.
        let vp_16_10 = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 80.0,
            Width: 2560.0,
            Height: 1440.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        assert_eq!(content_rect(Some(vp_16_10), [2560, 1600]), ([0, 80], [2560, 1440]));
        // 16:9 content inside 3440x1440 (21:9): pillarboxed horizontally, full height.
        let vp_21_9 = D3D12_VIEWPORT {
            TopLeftX: 440.0,
            TopLeftY: 0.0,
            Width: 2560.0,
            Height: 1440.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        assert_eq!(content_rect(Some(vp_21_9), [3440, 1440]), ([440, 0], [2560, 1440]));
        // Out-of-bounds viewport clamps safely inside `extent`.
        let vp_oob = D3D12_VIEWPORT {
            TopLeftX: -12.0,
            TopLeftY: 2000.0,
            Width: 5000.0,
            Height: 5000.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        assert_eq!(content_rect(Some(vp_oob), [1920, 1080]), ([0, 1079], [1920, 1]));
    }

    #[test]
    fn xefg_pauses_before_live_interpolation_change_and_checks_present_outcome() {
        assert!(should_pause_before_set_interpolated(2, 1));
        assert!(!should_pause_before_set_interpolated(1, 1));
        assert!(!should_pause_before_set_interpolated(0, 1));
        let ok = PresentStatus { frames_presented: 2, frame_gen_result: 0, is_frame_gen_enabled: 1 };
        let bad = PresentStatus { frames_presented: 2, frame_gen_result: -19, is_frame_gen_enabled: 1 };
        assert_eq!(present_outcome(true, SUCCESS, &ok), Ok(1));
        assert!(present_outcome(true, -5, &ok).is_err());
        assert!(present_outcome(true, SUCCESS, &bad).is_err());
        assert_eq!(present_outcome(false, SUCCESS, &bad), Ok(1));
    }

    #[test]
    fn s17_rv_until_next_present_retains_two_frames_and_wla18_bare_and_buffers_match() {
        assert_eq!(RV_UNTIL_NEXT_PRESENT, 0);
        assert_eq!(RV_ONLY_NOW, 1);

        let mut held: [Option<u32>; 2] = [None, None];
        assert_eq!(rotate_held_inputs(&mut held, Some(1)), None);
        assert_eq!(held, [Some(1), None]);
        assert_eq!(rotate_held_inputs(&mut held, Some(2)), None);
        assert_eq!(held, [Some(2), Some(1)]);
        assert_eq!(rotate_held_inputs(&mut held, Some(3)), Some(1));
        assert_eq!(held, [Some(3), Some(2)]);
        assert_eq!(rotate_held_inputs(&mut held, None), Some(2));
        assert_eq!(held, [None, Some(3)]);

        // `WL-A18` (`65-sixmoon d2537b1` / `c8bef5a`):
        assert_eq!([Startup::Pending, Startup::Active].map(buffered_for_in), [1, 1]);
        assert_eq!([Startup::Disabled, Startup::PlainFallback].map(buffered_for_in), [0, 0]);
        assert_eq!(bare_from(false, false, true), Bare::DrawnFromCopy);
        assert_eq!(bare_from(false, false, false), Bare::DrawnFromPicture);
        assert_eq!(bare_from(false, true, true), Bare::DrawnFromPicture);
        assert_eq!(
            [bare_from(true, true, true), bare_from(true, false, true), bare_from(true, false, false)],
            [Bare::Picture, Bare::Copy, Bare::Picture]
        );
    }
}
