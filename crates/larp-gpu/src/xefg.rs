//! Intel XeSS Frame Generation (`LARP_XESS_FG=<2..4>` or `JAXE_XESS_FG=<2..4>`)
//! + Intel XeLL latency reduction (`libxess_fg.dll` and `libxell.dll` in
//! `LARP_XESS_PATH` / `xess\`, ported from `04-jaxe`, GPL-3.0-or-later).

use std::ffi::{CStr, c_char, c_void};
use std::ptr::{null, null_mut};
use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicU32, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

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
const RES_DEPTH: u32 = 1;
const RES_MOTION_VECTOR: u32 = 2;
const RV_ONLY_NOW: u32 = 1;
/// Auto UI composition mode (`51-larp-battlemage f49af38`): lets Intel XeFG handle UI without
/// tagging `RES_HUDLESS_COLOR` or dropping frames when hudless capture is absent.
const UI_MODE_AUTO: u32 = 0;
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

pub(crate) fn presents() -> bool {
    CHAIN_PRESENTS.load(Acquire)
}

pub(crate) fn shown_each() -> u32 {
    SHOWN_EACH.load(Relaxed).max(1)
}

static CHAIN_PRESENTS: AtomicBool = AtomicBool::new(false);
/// Latched after a fatal `swap_chain` failure so `host::present` stops retrying/leaking XeFG (`48-amer b6fe0ca`).
static FAILED: AtomicBool = AtomicBool::new(false);
static SHOWN_EACH: AtomicU32 = AtomicU32::new(0);
static GENERATED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn status() -> Option<(String, u32)> {
    let each = SHOWN_EACH.load(Relaxed);
    (each > 1).then(|| (VERSION.get().cloned().unwrap_or_default(), each))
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

struct Running {
    fg: Handle,
    xell: Handle,
    id: u32,
    flags: u32,
    enabled: bool,
    tagged: bool,
    /// Frame id last passed to `xellSleep` (`48-amer b6fe0ca`): prevents double-sleep per id.
    slept: Option<u32>,
    /// Timestamp of the last tagged present for `frame_render_time` (`51-larp-battlemage f49af38`).
    last_present: Option<Instant>,
}

// SAFETY: accessed only under `RUNNING` mutex.
unsafe impl Send for Running {}

static RUNNING: Mutex<Option<Running>> = Mutex::new(None);

fn held() -> std::sync::MutexGuard<'static, Option<Running>> {
    RUNNING.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn swap_chain(
    factory: &IDXGIFactory2,
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    hwnd: HWND,
    desc: &DXGI_SWAP_CHAIN_DESC1,
) -> Option<IDXGISwapChain3> {
    if !on() || FAILED.load(Acquire) {
        return None;
    }
    let api = api()?;
    let cleanup = |fg: Handle, xell: Handle| {
        if !fg.is_null() {
            // SAFETY: created context handle from `xefgSwapChainD3D12CreateContext`.
            unsafe { (api.destroy)(fg) };
        }
        if !xell.is_null() {
            // SAFETY: created context handle from `xellD3D12CreateContext`.
            unsafe { (api.xell_destroy)(xell) };
        }
    };
    let mut xell = null_mut();
    // SAFETY: live device and out slot.
    if unsafe { (api.xell_create)(device.as_raw(), &mut xell) } != SUCCESS || xell.is_null() {
        tracing::warn!("XeSS frame generation: XeLL could not be made; presenting without it");
        FAILED.store(true, Release);
        return None;
    }
    // SAFETY: live XeLL context.
    unsafe {
        (api.xell_sleep_mode)(
            xell,
            &SleepParams {
                minimum_interval_us: 0,
                bits: 1,
            },
        )
    };
    let mut fg = null_mut();
    // SAFETY: live device and out slot.
    if unsafe { (api.create)(device.as_raw(), &mut fg) } != SUCCESS || fg.is_null() {
        tracing::warn!("XeSS frame generation: not supported on this device; presenting without it");
        cleanup(null_mut(), xell);
        FAILED.store(true, Release);
        return None;
    }
    let flags = INIT_INVERTED_DEPTH;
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
        ui_mode: UI_MODE_AUTO,
    };
    let mut chain = null_mut();
    // SAFETY: live handles and params outliving call.
    let code = unsafe {
        (api.set_logging)(fg, LOG_WARNING, log, null_mut());
        (api.set_latency)(fg, xell);
        let code = (api.init_from_desc)(
            fg,
            hwnd,
            desc,
            null(),
            queue.as_raw(),
            factory.as_raw(),
            &params,
        );
        if code == SUCCESS {
            (api.swap_chain_ptr)(fg, &IDXGISwapChain4::IID, &mut chain)
        } else {
            code
        }
    };
    if code != SUCCESS || chain.is_null() {
        tracing::warn!(
            code,
            "XeSS frame generation: its swap chain could not be made; presenting without it"
        );
        cleanup(fg, xell);
        FAILED.store(true, Release);
        return None;
    }
    let mut props = Properties::default();
    // SAFETY: live handle and output struct.
    unsafe { (api.properties)(fg, &mut props) };
    let uncapped = std::env::var_os("LARP_XESS_FG_UNCAPPED")
        .or_else(|| std::env::var_os("JAXE_XESS_FG_UNCAPPED"))
        .is_some_and(|v| v == "1");
    let interpolated = if uncapped {
        asked() - 1
    } else {
        (asked() - 1).min(props.max_supported_interpolations.max(1))
    };
    // SAFETY: live handle.
    let set = unsafe { (api.set_interpolated)(fg, interpolated) };
    if set != SUCCESS {
        tracing::warn!(
            code = set,
            interpolated,
            "XeSS frame generation: the multiplier was refused"
        );
    }
    tracing::info!(
        version = VERSION.get().map_or("?", String::as_str),
        asked = asked(),
        most = props.max_supported_interpolations + 1,
        multiplier = interpolated + 1,
        ui_mode = "auto",
        "XeSS frame generation: its swap chain presents"
    );
    // SAFETY: SDK hands out an owned IDXGISwapChain4 reference; commit state
    // only after `.cast()` succeeds so a fallback plain swap chain never sees
    // `CHAIN_PRESENTS == true` or leaks handles.
    let chain = match unsafe { IDXGISwapChain4::from_raw(chain) }.cast() {
        Ok(sc) => sc,
        Err(e) => {
            tracing::warn!(error = %e, "XeSS frame generation: swap chain did not cast to IDXGISwapChain3; presenting without it");
            cleanup(fg, xell);
            FAILED.store(true, Release);
            return None;
        }
    };
    *held() = Some(Running {
        fg,
        xell,
        id: 0,
        flags,
        enabled: false,
        tagged: false,
        slept: None,
        last_present: None,
    });
    SHOWN_EACH.store(0, Relaxed);
    CHAIN_PRESENTS.store(true, Release);
    Some(chain)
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

/// XeLL's wait before frame `r.id`, once per id (`48-amer b6fe0ca`).
fn sleep(api: &Api, r: &mut Running) {
    if r.slept != Some(r.id) {
        // SAFETY: live XeLL context.
        unsafe { (api.xell_sleep)(r.xell, r.id) };
        r.slept = Some(r.id);
    }
}

#[must_use]
pub(crate) fn tag(
    list: &ID3D12GraphicsCommandList,
    _hudless: &ID3D12Resource,
    _hudless_state: D3D12_RESOURCE_STATES,
    _size: [u32; 2],
) -> Option<crate::dlssfg::CopyLease> {
    let mut running = held();
    let r = running.as_mut()?;
    let api = api()?;
    let id = r.id;
    sleep(api, r);
    // SAFETY: live XeLL handle.
    unsafe {
        for marker in [
            XELL_SIMULATION_START,
            XELL_SIMULATION_END,
            XELL_RENDERSUBMIT_START,
        ] {
            (api.xell_marker)(r.xell, id, marker);
        }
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
    let now = Instant::now();
    let frame_ms = if r.enabled { elapsed_frame_ms(r.last_present, now) } else { 0.0 };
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
    let running = held();
    let (Some(r), Some(api)) = (running.as_ref(), api()) else {
        return;
    };
    // SAFETY: live XeLL / XeFG handles.
    unsafe {
        (api.xell_marker)(r.xell, r.id, XELL_RENDERSUBMIT_END);
        (api.set_present_id)(r.fg, r.id);
        (api.xell_marker)(r.xell, r.id, XELL_PRESENT_START);
    }
}

pub(crate) fn after_present() {
    let mut running = held();
    let (Some(r), Some(api)) = (running.as_mut(), api()) else {
        return;
    };
    let mut status = PresentStatus::default();
    // SAFETY: live XeLL / XeFG handles and output struct.
    unsafe {
        (api.xell_marker)(r.xell, r.id, XELL_PRESENT_END);
        (api.last_status)(r.fg, &mut status);
    }
    r.id = r.id.wrapping_add(1);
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
    }
}
