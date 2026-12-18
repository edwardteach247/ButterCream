//! Intel XeSS Frame Generation (`LARP_XESS_FG=<2..4>` or `JAXE_XESS_FG=<2..4>`)
//! + Intel XeLL latency reduction (`libxess_fg.dll` and `libxell.dll` in
//! `LARP_XESS_PATH` / `xess\`, ported from `04-jaxe`, GPL-3.0-or-later).

use std::ffi::{CStr, c_char, c_void};
use std::ptr::{null, null_mut};
use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicU8, AtomicU32, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_STATES, ID3D12CommandQueue, ID3D12Device, ID3D12GraphicsCommandList,
    ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::{
    DXGI_SWAP_CHAIN_DESC1, IDXGIFactory2, IDXGISwapChain3, IDXGISwapChain4,
};
use windows::core::{GUID, Interface};

type Handle = *mut c_void;
type LogFn = unsafe extern "C" fn(*const c_char, u32, *mut c_void);

const SUCCESS: i32 = 0;
const INIT_INVERTED_DEPTH: u32 = 1 << 0;
const INIT_HIGH_RES_MV: u32 = 1 << 2;
const INIT_JITTERED_MV: u32 = 1 << 4;
const RES_HUDLESS_COLOR: u32 = 0;
const RES_DEPTH: u32 = 1;
const RES_MOTION_VECTOR: u32 = 2;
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

fn asked() -> u32 {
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
    crate::dlssfg::asked_xess_multiplier()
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
static CAPPED_TO: AtomicU32 = AtomicU32::new(0);
static NEXT_ID: AtomicU32 = AtomicU32::new(0);
static SHOWN_EACH: AtomicU32 = AtomicU32::new(0);
static GENERATED: AtomicU64 = AtomicU64::new(0);

fn phase(requested: bool, state: u8) -> Startup {
    if !requested {
        Startup::Disabled
    } else if state == Startup::Active as u8 {
        Startup::Active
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

pub(crate) fn presents() -> bool {
    startup() == Startup::Active
}

pub(crate) fn shown_each() -> u32 {
    SHOWN_EACH.load(Relaxed).max(1)
}

pub(crate) fn status() -> Option<(String, u32)> {
    if !presents() {
        return None;
    }
    let each = SHOWN_EACH.load(Relaxed);
    (each > 1).then(|| (VERSION.get().cloned().unwrap_or_default(), each))
}

/// If XeSS-FG was clamped below the requested multiplier (e.g. 2x on non-Intel GPUs),
/// returns `(requested, active)` (`16-darlinglucia aae84bc`).
pub(crate) fn capped() -> Option<(u32, u32)> {
    if !presents() {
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

/// Decoupled pipelined XeLL simulation vs submit/present marker tracks
/// (`51-larp-battlemage 1a36d71` + `c9da7fd`).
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

struct MarkerCycle {
    id: u32,
    next_sim_id: u32,
    sim_in_flight: Option<SimInFlight>,
    sim_started_ids: [Option<u32>; 4],
    completed_sims: [Option<(u32, Duration)>; 4],
    submit: SubmitPhase,
    submit_marked: bool,
    active: Duration,
}

impl MarkerCycle {
    fn new(id: u32) -> Self {
        Self {
            id,
            next_sim_id: id,
            sim_in_flight: None,
            sim_started_ids: [None; 4],
            completed_sims: [None; 4],
            submit: SubmitPhase::Idle,
            submit_marked: false,
            active: Duration::ZERO,
        }
    }

    fn simulation_start(&mut self, now: Instant) -> Option<u32> {
        let min_id = if self.submit == SubmitPhase::Idle {
            self.id
        } else {
            self.id.wrapping_add(1)
        };
        if let Some(old) = self.sim_in_flight {
            if (min_id.wrapping_sub(old.id) as i32) > 0 {
                self.sim_in_flight = None;
            } else {
                return None;
            }
        }
        let cand = if (self.next_sim_id.wrapping_sub(min_id) as i32) < 0 {
            min_id
        } else {
            self.next_sim_id
        };
        if (cand.wrapping_sub(self.id) as i32) > 2 {
            return None;
        }
        self.sim_in_flight = Some(SimInFlight { id: cand, started: now });
        self.sim_started_ids[(cand as usize) & 3] = Some(cand);
        self.next_sim_id = cand.wrapping_add(1);
        Some(cand)
    }

    fn simulation_end(&mut self, id: u32, now: Instant) -> bool {
        let Some(in_flight) = self.sim_in_flight else { return false };
        if in_flight.id != id {
            return false;
        }
        self.sim_in_flight = None;
        let dur = now.saturating_duration_since(in_flight.started);
        self.completed_sims[(id as usize) & 3] = Some((id, dur));
        true
    }

    fn render_submit_start(&mut self, now: Instant) -> Option<u32> {
        if self.submit != SubmitPhase::Idle {
            return None;
        }
        self.submit = SubmitPhase::Submitting(now);
        let slot = &mut self.sim_started_ids[(self.id as usize) & 3];
        self.submit_marked = *slot == Some(self.id);
        if self.submit_marked {
            *slot = None;
        }
        Some(self.id)
    }

    fn take_sim_duration(&mut self, id: u32) -> Duration {
        let slot = &mut self.completed_sims[(id as usize) & 3];
        match *slot {
            Some((sid, dur)) if sid == id => {
                *slot = None;
                dur
            }
            _ => Duration::ZERO,
        }
    }

    fn seal(&mut self, now: Instant) -> f32 {
        match self.submit {
            SubmitPhase::Submitting(start) => {
                let sim = self.take_sim_duration(self.id);
                self.active = sim + now.saturating_duration_since(start);
                self.submit = SubmitPhase::Submitted;
            }
            SubmitPhase::Idle => {
                self.active = self.take_sim_duration(self.id);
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
        self.id = self.id.wrapping_add(1);
        self.submit = SubmitPhase::Idle;
        self.submit_marked = false;
        self.active = Duration::ZERO;
    }

    fn next_unused_id(&self) -> u32 {
        let next_present = self.id.wrapping_add(1);
        if (self.next_sim_id.wrapping_sub(next_present) as i32) > 0 {
            self.next_sim_id
        } else {
            next_present
        }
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

struct Running {
    fg: Handle,
    xell: Handle,
    cycle: MarkerCycle,
    flags: u32,
    ui_mode: u32,
    enabled: bool,
    tagged: bool,
    /// Frame id last passed to `xellSleep` (`48-amer b6fe0ca`): prevents double-sleep per id.
    slept: Option<u32>,
    /// Timestamp of the last tagged present for `frame_render_time` when legacy markers drive `tag()`.
    last_present: Option<Instant>,
}

impl Running {
    fn mark_id(&mut self, api: &Api, id: u32, marker: u32, close_submit: bool) -> bool {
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

// SAFETY: accessed only under `RUNNING` mutex.
unsafe impl Send for Running {}

static RUNNING: Mutex<Option<Running>> = Mutex::new(None);

fn held() -> std::sync::MutexGuard<'static, Option<Running>> {
    RUNNING.lock().unwrap_or_else(|e| e.into_inner())
}

fn try_marker_id(
    marker: u32,
    skips: &AtomicU64,
    close_submit: bool,
    transition: impl FnOnce(&mut MarkerCycle) -> Option<u32>,
    on_mark_err: impl FnOnce(&mut MarkerCycle),
) -> Option<u32> {
    if !presents() {
        return None;
    }
    let Ok(api) = API.get()? else { return None };
    if let Ok(mut running) = RUNNING.try_lock() {
        if let Some(r) = running.as_mut()
            && let Some(id) = transition(&mut r.cycle)
        {
            if r.mark_id(api, id, marker, close_submit) {
                return Some(id);
            }
            on_mark_err(&mut r.cycle);
        }
    } else {
        MARKER_BUSY.fetch_add(1, Relaxed);
    }
    skips.fetch_add(1, Relaxed);
    None
}

/// Pipelined XeLL simulation-start marker (for `ingame_tick` wiring in Round 1B).
#[allow(dead_code)]
pub fn simulation_start() -> Option<u32> {
    SIM_HOOK_SEEN.store(true, Relaxed);
    try_marker_id(
        XELL_SIMULATION_START,
        &SIM_START_SKIPS,
        false,
        |c| c.simulation_start(Instant::now()),
        |c| {
            if let Some(f) = c.sim_in_flight.take() {
                c.sim_started_ids[(f.id as usize) & 3] = None;
            }
        },
    )
}

/// Pipelined XeLL simulation-end marker (for `ingame_tick` wiring in Round 1B).
#[allow(dead_code)]
pub fn simulation_end(frame: Option<u32>) {
    if let Some(id) = frame {
        try_marker_id(
            XELL_SIMULATION_END,
            &SIM_END_SKIPS,
            false,
            |c| c.simulation_end(id, Instant::now()).then_some(id),
            |_| {},
        );
    }
}

/// Pipelined XeLL render-submit-start marker (for frame-origin wiring in Round 1B).
#[allow(dead_code)]
pub(crate) fn render_submit_start() {
    if !presents() {
        return;
    }
    let Some(Ok(api)) = API.get() else { return };
    if let Ok(mut running) = RUNNING.try_lock() {
        if let Some(r) = running.as_mut()
            && let Some(id) = r.cycle.render_submit_start(Instant::now())
        {
            if r.cycle.submit_marked && !r.mark_id(api, id, XELL_RENDERSUBMIT_START, false) {
                r.cycle.submit_marked = false;
            }
            return;
        }
    } else {
        MARKER_BUSY.fetch_add(1, Relaxed);
    }
    SUBMIT_SKIPS.fetch_add(1, Relaxed);
}

/// Advances the XeLL marker cycle past any in-flight pipelined simulation and pauses FG on resize.
pub(crate) fn before_resize() {
    let mut running = held();
    let (Some(r), Some(api)) = (running.as_mut(), api()) else { return };
    r.cycle.reset_for_resize();
    NEXT_ID.store(r.cycle.next_unused_id(), Relaxed);
    r.slept = None;
    set_enabled(api, r, false);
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
        enabled: false,
        tagged: false,
        slept: None,
        last_present: None,
    };
    Ok((swap_chain, running, actual_mult))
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

fn claim_sleep(slept: &mut Option<u32>, id: u32) -> bool {
    slept.replace(id) != Some(id)
}

/// XeLL's wait before frame `r.cycle.id`, once per id even on failure (`01-vodka 0e53bc9`).
fn sleep(api: &Api, r: &mut Running) {
    let id = r.cycle.id;
    if claim_sleep(&mut r.slept, id) {
        // SAFETY: live XeLL context.
        let code = unsafe { (api.xell_sleep)(r.xell, id) };
        if code != SUCCESS {
            tracing::warn!(code, id, "XeLL sleep failed");
        }
    }
}

#[must_use]
pub(crate) fn tag(
    list: &ID3D12GraphicsCommandList,
    hudless: &ID3D12Resource,
    hudless_state: D3D12_RESOURCE_STATES,
    size: [u32; 2],
) -> Option<crate::dlssfg::CopyLease> {
    let mut running = held();
    let r = running.as_mut()?;
    let api = api()?;
    let id = r.cycle.id;
    let now = Instant::now();
    let pipelined = SIM_HOOK_SEEN.load(Relaxed);
    if !pipelined && r.cycle.submit == SubmitPhase::Idle {
        sleep(api, r);
        if let Some(sim_id) = r.cycle.simulation_start(now) {
            r.mark_id(api, sim_id, XELL_SIMULATION_START, false);
            if r.cycle.simulation_end(sim_id, now) {
                r.mark_id(api, sim_id, XELL_SIMULATION_END, false);
            }
        }
        if let Some(sub_id) = r.cycle.render_submit_start(now)
            && r.cycle.submit_marked
        {
            r.mark_id(api, sub_id, XELL_RENDERSUBMIT_START, true);
        }
    }
    let active_ms = r.cycle.seal(now);
    if pipelined {
        sleep(api, r);
    }
    r.tagged = false;
    let Some(input) = crate::dlssfg::take_for_xefg() else {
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
    let tag_res = |kind: u32, res: &ID3D12Resource, size: [u32; 2], state: D3D12_RESOURCE_STATES| ResourceData {
        kind,
        validity: RV_ONLY_NOW,
        base: [0, 0],
        size,
        resource: res.as_raw(),
        incoming_state: state.0,
    };
    let rest = crate::dlssfg::XEFG_INPUT_STATE;
    let (view, projection) = input
        .camera
        .map_or((IDENTITY, IDENTITY), |(v, p)| (flat(v), flat(p)));
    let frame_ms = if pipelined && active_ms > 0.0 {
        active_ms
    } else if r.enabled {
        elapsed_frame_ms(r.last_present, now)
    } else {
        0.0
    };
    let constants = FrameConstants {
        view,
        projection,
        jitter: input.jitter,
        motion_scale: sanitize_motion_scale(input.vectors_scale),
        reset_history: u32::from(input.reset || !r.enabled),
        frame_render_time: frame_ms,
    };
    let raw = list.as_raw();
    // SAFETY: live XeFG context, open list, live resources held by caller via `CopyLease`.
    // Note: `RES_DEPTH` MUST receive `input.render` (depth resolution), never `input.vectors_size`.
    let code = unsafe {
        let mut code = (api.tag_resource)(
            r.fg,
            raw,
            id,
            &tag_res(RES_DEPTH, &input.depth, input.render, rest),
        );
        if code == SUCCESS {
            code = (api.tag_resource)(
                r.fg,
                raw,
                id,
                &tag_res(RES_MOTION_VECTOR, &input.vectors, input.vectors_size, rest),
            );
        }
        if code == SUCCESS && r.ui_mode != UI_MODE_NONE {
            code = (api.tag_resource)(
                r.fg,
                raw,
                id,
                &tag_res(RES_HUDLESS_COLOR, hudless, size, hudless_state),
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
        set_enabled(api, r, false);
        return Some(input.lease);
    }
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
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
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
    let [tagged, no_inputs, presents, with_generated] = COUNTS.each_ref().map(|c| c.swap(0, Relaxed));
    tracing::info!(
        presents,
        tagged,
        no_upscaler_inputs = no_inputs,
        with_generated,
        last_result = LAST_RESULT.load(Relaxed),
        reported_enabled = LAST_ENABLED.load(Relaxed),
        "XeSS frame generation: status over the last 5 s"
    );
}

fn set_enabled(api: &Api, r: &mut Running, on: bool) {
    if r.enabled != on {
        // SAFETY: live XeFG handle.
        unsafe { (api.set_enabled)(r.fg, u32::from(on)) };
        r.enabled = on;
        r.last_present = None;
        if !on {
            SHOWN_EACH.store(0, Relaxed);
        }
    }
}

pub(crate) fn before_present() {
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

pub(crate) fn after_present() {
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
    unsafe { (api.last_status)(r.fg, &mut status) };
    r.cycle.advance();
    NEXT_ID.store(r.cycle.next_unused_id(), Relaxed);
    // Start the next frame's latency pacing here on the presenting thread (`48-amer b6fe0ca`).
    sleep(api, r);
    COUNTS[PRESENTS].fetch_add(1, Relaxed);
    if status.frames_presented > 1 {
        COUNTS[WITH_GENERATED].fetch_add(1, Relaxed);
    }
    LAST_RESULT.store(status.frame_gen_result, Relaxed);
    LAST_ENABLED.store(status.is_frame_gen_enabled, Relaxed);
    report();
    if r.enabled && status.frame_gen_result < 0 {
        static SAID_FAIL: AtomicU64 = AtomicU64::new(0);
        let n = SAID_FAIL.fetch_add(1, Relaxed);
        if n < 4 || n.is_multiple_of(256) {
            tracing::warn!(
                result = status.frame_gen_result,
                count = n + 1,
                "XeSS frame generation: generating failed; paused for this frame"
            );
        }
        set_enabled(api, r, false);
        return;
    }
    if status.frames_presented > 1 {
        crate::overlay::perf::presented_more(u64::from(status.frames_presented - 1));
        if GENERATED.fetch_add(u64::from(status.frames_presented - 1), Relaxed) == 0 {
            tracing::info!(shown = status.frames_presented, "XeSS frame generation: generating");
        }
        SHOWN_EACH.store(status.frames_presented, Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn startup_is_terminal_sleep_once_and_owned_drops_reverse() {
        for state in [Startup::Pending, Startup::Active, Startup::PlainFallback] {
            assert_eq!(phase(false, state as u8), Startup::Disabled);
            assert_eq!(phase(true, state as u8), state);
        }
        let mut slept = None;
        for id in [0, 1, u32::MAX, 0] {
            assert!(claim_sleep(&mut slept, id));
            assert!(!claim_sleep(&mut slept, id));
        }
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
    fn marker_cycle_decouples_pipelined_sim_and_expires_stale_in_flight() {
        let mut c = MarkerCycle::new(10);
        let t0 = Instant::now();
        assert_eq!(c.simulation_start(t0), Some(10));
        assert_eq!(c.simulation_start(t0 + Duration::from_millis(1)), None);
        assert_eq!(c.render_submit_start(t0 + Duration::from_millis(2)), Some(10));
        assert!(c.submit_marked);
        assert_eq!(c.seal(t0 + Duration::from_millis(4)), 2.0);
        assert!(c.before_present(t0 + Duration::from_millis(4)));
        c.advance();
        assert_eq!(c.id, 11);
        assert!(!c.submit_marked);
        // Missed simulation_end(10) expires once min_id advances past 10.
        assert_eq!(c.simulation_start(t0 + Duration::from_millis(5)), Some(11));
        assert!(!c.simulation_end(10, t0 + Duration::from_millis(6)));
        assert!(c.simulation_end(11, t0 + Duration::from_millis(7)));

        // Non-ticked frame keeps submit_marked == false while still tracking submit time.
        let mut loading = MarkerCycle::new(50);
        assert_eq!(loading.render_submit_start(t0 + Duration::from_millis(10)), Some(50));
        assert!(!loading.submit_marked);
        assert_eq!(loading.seal(t0 + Duration::from_millis(13)), 3.0);

        // Resize past u32::MAX wraparound invalidates stale simulation id.
        let mut wrap = MarkerCycle::new(u32::MAX - 1);
        assert_eq!(wrap.render_submit_start(t0), Some(u32::MAX - 1));
        assert_eq!(wrap.simulation_start(t0), Some(u32::MAX));
        wrap.reset_for_resize();
        assert_eq!(wrap.id, 0);
        assert!(!wrap.simulation_end(u32::MAX, t0));
    }
}
