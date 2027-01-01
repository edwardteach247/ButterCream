//! Skodar: NVIDIA DLSS frame generation through NVIDIA Streamline, as its
//! own frame generator beside the layer's others ([`crate::dlssfg`]), after
//! the way Darner (a fork of the same base, GPL-3.0) drives it. Ported from
//! the larp-framegen build; apart from this tree's own Streamline backend
//! ([`crate::slfg`], `LARP_FG_BACKEND=streamline`), which stays off while
//! this one is chosen (only one of them loads Streamline).
//!
//! The difference to the layer's own DLSS frame generation is who shows the
//! frames: here Streamline's swap chain does, at the driver's pace (with the
//! Reflex markers it needs), instead of the layer's pacer. Everything else
//! stays the layer's: the upscaler (DLSS through NGX, or FSR) gives the
//! frame's depth and motion vectors, whose copies [`crate::dlssfg`] already
//! makes, and the host presents as it always does, through Streamline's
//! proxy of its swap chain.
//!
//! Chosen at the start (`frame_generator = skodar` in the settings, or
//! `LARP_FRAME_GENERATOR=skodar`): Streamline has to be in before the
//! host device is made, the host's graphics queue is made through its proxy
//! of the device, and the swap chain through its proxy of the factory. With
//! anything missing (the folder, a signature, the feature on this card, a
//! proxy) the layer runs as it does without it, with a line in the log that
//! says why. The folder is `LARP_SKODAR_PATH`, else `LARP_STREAMLINE_PATH`,
//! else `LARP_STREAMLINE_DIR`, else `streamline` beside the program:
//! `sl.interposer.dll`, `sl.common.dll`, `sl.dlss_g.dll`, `sl.reflex.dll`,
//! `sl.pcl.dll` and `nvngx_dlssg.dll`, NVIDIA's own files. `LARP_DLSS_PATH`
//! is Streamline's second plugin folder, so that NGX, which Streamline sets
//! up with its plugin folders as model folders, still finds DLSS's model.
//!
//! Streamline is used with manual hooking: nothing of D3D12 or DXGI is hooked
//! globally; only the objects handed to `slUpgradeInterface` are proxies.

#![allow(clippy::not_unsafe_ptr_arg_deref)]

pub(crate) mod abi;

use std::ffi::{CStr, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Mutex, OnceLock, RwLock, TryLockError};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, ID3D12CommandQueue, ID3D12Device, ID3D12Fence, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::{IDXGIFactory2, IDXGISwapChain3};
use windows::core::Interface;

const INTERPOSER: &str = "sl.interposer.dll";
/// NGX's project id: the one [`crate::dlss`] gives NGX, so that both of the
/// process's starts of NGX name the same project.
const PROJECT_ID: &CStr = c"6e0c1f52-5b0a-4c1e-9d63-2f1a7c9b4d10";
const ENGINE_VERSION: &CStr = c"1.0";
/// Frame generation's viewport.
const VIEWPORT: u32 = 0;

/// The state the copies of depth and motion vectors are in at the present
/// (`crate::dlssfg`'s `INPUT_REST`, non-pixel shader resource).
pub(crate) const INPUT_STATE: u32 = 0x40;

/// The folder of Streamline's files.
fn folder() -> PathBuf {
    for name in ["LARP_SKODAR_PATH", "LARP_STREAMLINE_PATH", "LARP_STREAMLINE_DIR"] {
        if let Some(dir) = std::env::var_os(name).filter(|v| !v.is_empty()) {
            return PathBuf::from(dir);
        }
    }
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join("streamline")))
        .unwrap_or_else(|| PathBuf::from("streamline"))
}

/// Checks whether Streamline + `nvngx_dlssg.dll` are present on disk so F10 can
/// report installation status even when Skodar was not enabled at startup.
pub(crate) fn files_present() -> Result<(), String> {
    let dir = folder();
    for dll in [
        "sl.interposer.dll",
        "sl.common.dll",
        "sl.dlss_g.dll",
        "sl.reflex.dll",
        "sl.pcl.dll",
    ] {
        if !dir.join(dll).is_file() {
            return Err(format!("missing {dll} in {} (LARP_STREAMLINE_DIR)", dir.display()));
        }
    }
    let has_dlssg = dir.join("nvngx_dlssg.dll").is_file()
        || crate::dlss::model_folder()
            .is_some_and(|m| Path::new(&m).join("nvngx_dlssg.dll").is_file());
    if !has_dlssg {
        return Err("missing nvngx_dlssg.dll in streamline\\ or LARP_DLSS_PATH".to_owned());
    }
    Ok(())
}

/// The library's exports.
struct Sl {
    init: abi::SlInit,
    is_feature_supported: abi::SlIsFeatureSupported,
    set_tag_for_frame: abi::SlSetTagForFrame,
    get_feature_requirements: abi::SlGetFeatureRequirements,
    get_feature_version: abi::SlGetFeatureVersion,
    upgrade_interface: abi::SlUpgradeInterface,
    set_constants: abi::SlSetConstants,
    get_native_interface: abi::SlGetNativeInterface,
    get_feature_function: abi::SlGetFeatureFunction,
    get_new_frame_token: abi::SlGetNewFrameToken,
    set_d3d_device: abi::SlSetD3DDevice,
}

static SL: OnceLock<Sl> = OnceLock::new();

/// The per-feature functions, once the device is set.
struct Functions {
    dlssg_set_options: abi::SlDlssgSetOptions,
    dlssg_get_state: abi::SlDlssgGetState,
    reflex_set_options: abi::SlReflexSetOptions,
    reflex_sleep: abi::SlReflexSleep,
    reflex_get_state: Option<crate::slfg::abi::SlReflexGetState>,
    pcl_set_marker: abi::SlPclSetMarker,
}

struct ReflexStateBuf(Box<crate::slfg::abi::ReflexState>);
// SAFETY: accessed exclusively under `REFLEX_STATE_GATE` write lock with null `next`.
unsafe impl Send for ReflexStateBuf {}
// SAFETY: accessed exclusively under `REFLEX_STATE_GATE` write lock with null `next`.
unsafe impl Sync for ReflexStateBuf {}

static REFLEX_STATE_GATE: RwLock<Option<ReflexStateBuf>> = RwLock::new(None);
static REFLEX_DIRECT: Mutex<()> = Mutex::new(());

fn with_reflex_direct<R>(f: impl FnOnce() -> R) -> R {
    let _gate = REFLEX_STATE_GATE.read().unwrap_or_else(|e| e.into_inner());
    let _direct = REFLEX_DIRECT.lock().unwrap_or_else(|e| e.into_inner());
    f()
}

fn with_pcl_marker<R>(f: impl FnOnce() -> R) -> R {
    let _gate = REFLEX_STATE_GATE.read().unwrap_or_else(|e| e.into_inner());
    f()
}

static FUNCTIONS: OnceLock<Functions> = OnceLock::new();

/// Streamline's proxies, kept for the run: the device the graphics queue
/// was made with, and that queue, which the swap chain is made on.
struct Proxies {
    _device: ID3D12Device,
    queue: ID3D12CommandQueue,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Proxies {}
// SAFETY: as above.
unsafe impl Sync for Proxies {}

static PROXIES: OnceLock<Proxies> = OnceLock::new();

/// Why Streamline's frame generation is not there (empty before the start
/// looked); set once.
static MISSING: OnceLock<String> = OnceLock::new();
/// The host's swap chain is Streamline's proxy.
static SWAP_CHAIN_PROXIED: AtomicBool = AtomicBool::new(false);
/// The most frames the card generates to each of the title's, as the driver
/// last said (1 until it says).
static MOST: AtomicU32 = AtomicU32::new(1);

/// Consecutive valid frames required before (re-)enabling Streamline DLSS-G (`W37-B13`).
const ENOUGH: u32 = 4;

/// What the options last given say: on, and frames generated to each of the
/// title's (0 off). One caller at a time.
struct Given {
    on: bool,
    count: u32,
    generated: u32,
    ready_frames: u32,
    last_size: [u32; 2],
    last_set: i32,
}

static GIVEN: Mutex<Given> = Mutex::new(Given {
    on: false,
    count: 0,
    generated: 0,
    ready_frames: 0,
    last_size: [0, 0],
    last_set: 0,
});
static RECOVERY: Mutex<crate::dlssfg::StreamlineRecovery> = Mutex::new(crate::dlssfg::StreamlineRecovery::new());
static WATCH: Mutex<crate::fgresume::Watch> = Mutex::new(crate::fgresume::Watch::new());

fn dlssg_result_ok(code: i32) -> bool {
    code == abi::RESULT_OK || (crate::fgresume::on() && code == abi::RESULT_WARN_OUT_OF_VRAM)
}

fn note_watch(why: Option<crate::fgresume::Why>, world: bool) {
    use crate::fgresume::{Said, Why};
    let mut watch = WATCH.lock().unwrap_or_else(|e| e.into_inner());
    let said = watch.see(std::time::Instant::now(), why, world);
    let counts = matches!(said, Said::StillOff { .. }).then(|| watch.counts());
    drop(watch);
    match said {
        Said::Nothing => {}
        Said::Paused(reason) => {
            tracing::info!(reason = %reason.says(), "Skodar: DLSS Frame Generation paused");
            if reason == Why::NoWorld && crate::fgresume::on() {
                RECOVERY.lock().unwrap_or_else(|e| e.into_inner()).reset();
            }
        }
        Said::Resumed { after, presents } => {
            tracing::info!(
                after_ms = after.as_millis() as u64,
                presents,
                "Skodar: DLSS Frame Generation resumed"
            );
        }
        Said::StillOff { why: reason, world } => {
            tracing::warn!(
                reason = %reason.says(),
                world_secs = world.as_secs(),
                counts = ?counts.unwrap_or([0; Why::COUNT]),
                "Skodar: DLSS Frame Generation stayed off while world frames were drawn"
            );
        }
    }
}

fn picture_in(
    bars: Option<windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT>,
    size: [u32; 2],
) -> abi::Extent {
    bars.map_or(abi::Extent::sized(size), |v| {
        let edge = |x: f32| (x - 0.5).ceil().max(0.0) as u32;
        let (left, top) = (edge(v.TopLeftX), edge(v.TopLeftY));
        abi::Extent {
            top,
            left,
            width: edge(v.TopLeftX + v.Width).saturating_sub(left),
            height: edge(v.TopLeftY + v.Height).saturating_sub(top),
        }
    })
}

fn given() -> std::sync::MutexGuard<'static, Given> {
    GIVEN.lock().unwrap_or_else(|e| e.into_inner())
}

/// What the driver last said after a present: the frames it showed for it
/// (the title's and the generated), and its status.
static SHOWN: AtomicU32 = AtomicU32::new(0);
static STATUS: AtomicU32 = AtomicU32::new(0);
/// Presents with frame generation on, since the start.
static PRESENTS_ON: AtomicU64 = AtomicU64::new(0);

macro_rules! once {
    ($level:ident, $($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::$level!($($arg)*));
    }};
}

/// Loads Streamline and asks for frame generation and Reflex, where it was
/// chosen; before the host device is made. Fails soft: what is not there is
/// logged and left off.
pub(crate) fn init() {
    if !crate::dlssfg::select_skodar_at_start() {
        let _ = MISSING.set("not chosen at the start (frame_generator = skodar in the settings, then a restart)".into());
        return;
    }
    if let Err(why) = load_and_init() {
        tracing::warn!(folder = %folder().display(), "Skodar (Streamline): {why}; its frame generation is off for this run");
        let _ = MISSING.set(why);
    }
}

fn load_and_init() -> Result<(), String> {
    let dir = std::path::absolute(folder()).map_err(|e| e.to_string())?;
    let path = dir.join(INTERPOSER);
    if !path.is_file() {
        return Err(format!("no {INTERPOSER} in {} (LARP_SKODAR_PATH)", dir.display()));
    }
    crate::slfg::verify_signature(&path)?;
    let sl = match SL.get() {
        Some(sl) => sl,
        None => {
            let loaded = load(&path)?;
            SL.get_or_init(|| loaded)
        }
    };
    let dir_wide = wide(&dir);
    // Its own folder first, then DLSS's (the module's comment).
    let dlss_wide = std::env::var_os("LARP_DLSS_PATH").filter(|p| !p.is_empty()).map(|p| wide(Path::new(&p)));
    let paths: Vec<*const u16> = std::iter::once(dir_wide.as_ptr()).chain(dlss_wide.as_ref().map(|w| w.as_ptr())).collect();
    let log_dir = std::env::var_os("LARP_STREAMLINE_LOG").filter(|v| !v.is_empty() && v != "0").map(PathBuf::from);
    let log_wide = log_dir.as_deref().map(wide);
    let features = [abi::FEATURE_DLSS_G, abi::FEATURE_REFLEX, abi::FEATURE_PCL];
    let preferences = abi::Preferences {
        base: abi::BaseStructure::new(abi::PREFERENCES, 1),
        show_console: false,
        log_level: if log_dir.is_some() { abi::LOG_VERBOSE } else { abi::LOG_DEFAULT },
        paths_to_plugins: paths.as_ptr(),
        num_paths_to_plugins: paths.len() as u32,
        path_to_logs_and_data: log_wide.as_ref().map_or(std::ptr::null(), |w| w.as_ptr()),
        allocate_callback: std::ptr::null(),
        release_callback: std::ptr::null(),
        log_message_callback: Some(log_message),
        // No downloads: only what is in the folder runs.
        flags: abi::DISABLE_CL_STATE_TRACKING
            | abi::DISABLE_DEBUG_TEXT
            | abi::USE_MANUAL_HOOKING
            | abi::USE_DXGI_FACTORY_PROXY
            | abi::USE_FRAME_BASED_RESOURCE_TAGGING,
        features_to_load: features.as_ptr(),
        num_features_to_load: features.len() as u32,
        application_id: 0,
        engine: abi::ENGINE_CUSTOM,
        engine_version: ENGINE_VERSION.as_ptr(),
        project_id: PROJECT_ID.as_ptr(),
        render_api: abi::RENDER_API_D3D12,
    };
    // SAFETY: a filled preferences structure; the library copies what it keeps.
    let code = unsafe { (sl.init)(&preferences, abi::SDK_VERSION) };
    if code != abi::RESULT_OK {
        return Err(format!("slInit failed: {} ({code})", abi::result_name(code)));
    }
    tracing::info!(library = %path.display(), sdk = "2.14.16", "Skodar: Streamline loaded (manual hooking, no downloads)");
    Ok(())
}

fn check_support(sl: &Sl, device: &ID3D12Device) -> Result<(), String> {
    // SAFETY: a live native device. Check its adapter, since the layer may
    // have selected a different GPU than the first one DXGI enumerated.
    let luid = unsafe { device.GetAdapterLuid() };
    let supported = |feature: u32, name: &str| -> Result<(), String> {
        let info = abi::AdapterInfo {
            base: abi::BaseStructure::new(abi::ADAPTER_INFO, 1),
            device_luid: std::ptr::from_ref(&luid).cast(),
            device_luid_size: size_of_val(&luid) as u32,
            vk_physical_device: std::ptr::null_mut(),
        };
        // SAFETY: an adapter description that lives through the call.
        let code = unsafe { (sl.is_feature_supported)(feature, &info) };
        let needs = requirements(sl, feature);
        if code == abi::RESULT_OK {
            tracing::info!(requirements = needs, "Streamline: {name} is supported on this card");
            Ok(())
        } else {
            let hint = match code {
                abi::RESULT_OS_DISABLED_HWS => " (turn on Hardware-accelerated GPU scheduling in Windows' graphics settings)",
                abi::RESULT_DRIVER_OUT_OF_DATE => " (update the NVIDIA driver)",
                _ => "",
            };
            Err(format!("{name} is not supported here: {} ({code}){hint}; {needs}", abi::result_name(code)))
        }
    };
    supported(abi::FEATURE_DLSS_G, "DLSS frame generation")?;
    supported(abi::FEATURE_REFLEX, "Reflex")
}

fn requirements(sl: &Sl, feature: u32) -> String {
    // SAFETY: plain data; pointers null, counts zero.
    let mut r: abi::FeatureRequirements = unsafe { std::mem::zeroed() };
    r.base = abi::BaseStructure::new(abi::FEATURE_REQUIREMENTS, 2);
    // SAFETY: a structure to fill.
    if unsafe { (sl.get_feature_requirements)(feature, &mut r) } != abi::RESULT_OK {
        return "requirements not known".into();
    }
    format!(
        "OS {} (needs {}), driver {} (needs {}){}{}",
        r.os_version_detected,
        r.os_version_required,
        r.driver_version_detected,
        r.driver_version_required,
        if r.flags & abi::REQUIRES_HARDWARE_SCHEDULING != 0 { ", hardware GPU scheduling" } else { "" },
        if r.flags & abi::REQUIRES_VSYNC_OFF != 0 { ", v-sync off" } else { "" },
    )
}

fn wide(path: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    path.as_os_str().encode_wide().chain(Some(0)).collect()
}

fn load(path: &Path) -> Result<Sl, String> {
    crate::slfg::verify_signature(path)?;
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };
    let file = wide(path);
    // Its own folder and System32 only, never the current folder.
    // SAFETY: a terminated full path.
    let module =
        unsafe { LoadLibraryExW(file.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32) };
    if module.is_null() {
        return Err(format!("{INTERPOSER} did not load ({})", std::io::Error::last_os_error()));
    }
    let find = |name: &CStr| {
        // SAFETY: a loaded module and a terminated name.
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }
            .map(|f| f as *const c_void)
            .ok_or_else(|| format!("{INTERPOSER} has no {}", name.to_string_lossy()))
    };
    macro_rules! get {
        ($name:literal, $t:ty) => {
            // SAFETY: the export of that name has the header's signature.
            unsafe { std::mem::transmute::<*const c_void, $t>(find($name)?) }
        };
    }
    // The module stays loaded for the run.
    Ok(Sl {
        init: get!(c"slInit", abi::SlInit),
        is_feature_supported: get!(c"slIsFeatureSupported", abi::SlIsFeatureSupported),
        set_tag_for_frame: get!(c"slSetTagForFrame", abi::SlSetTagForFrame),
        get_feature_requirements: get!(c"slGetFeatureRequirements", abi::SlGetFeatureRequirements),
        get_feature_version: get!(c"slGetFeatureVersion", abi::SlGetFeatureVersion),
        upgrade_interface: get!(c"slUpgradeInterface", abi::SlUpgradeInterface),
        set_constants: get!(c"slSetConstants", abi::SlSetConstants),
        get_native_interface: get!(c"slGetNativeInterface", abi::SlGetNativeInterface),
        get_feature_function: get!(c"slGetFeatureFunction", abi::SlGetFeatureFunction),
        get_new_frame_token: get!(c"slGetNewFrameToken", abi::SlGetNewFrameToken),
        set_d3d_device: get!(c"slSetD3DDevice", abi::SlSetD3DDevice),
    })
}

/// Streamline's own log lines: errors and warnings in the log (each the
/// first time and then every thousandth), the rest at debug.
unsafe extern "C" fn log_message(kind: u32, message: *const c_char) {
    if message.is_null() {
        return;
    }
    // SAFETY: a terminated message for the call.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    let text = text.trim_end();
    if let Some(iflip) = crate::overlay::perf::parse_streamline_iflip_line(text) {
        crate::overlay::perf::flip_from_streamline(iflip);
    }
    if text.contains("was not requested by the host") {
        return;
    }
    if crate::host::on_wine() && text.contains("setDynamicMFGParams failed") {
        static SAID_WINE_MFG: std::sync::Once = std::sync::Once::new();
        SAID_WINE_MFG.call_once(|| {
            tracing::warn!(target: "skodar", "Wine/vkd3d-proton dynamic MFG log noise suppressed: {text}");
        });
        return;
    }
    match kind {
        abi::LOG_ERROR | abi::LOG_WARN => {
            static SEEN: Mutex<Option<std::collections::HashMap<String, u64>>> = Mutex::new(None);
            // Without its leading `[time][thread]` marks, which change.
            let key = text.rsplit(']').next().unwrap_or(text).trim().to_owned();
            let times = {
                let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                let seen = seen.get_or_insert_with(Default::default);
                if seen.len() >= 4096 && !seen.contains_key(&key) {
                    1
                } else {
                    let n = seen.entry(key).or_insert(0);
                    *n += 1;
                    *n
                }
            };
            if times == 1 || times.is_multiple_of(1000) {
                if kind == abi::LOG_ERROR {
                    tracing::error!(target: "skodar", times, "{text}");
                } else {
                    tracing::warn!(target: "skodar", times, "{text}");
                }
            }
        }
        _ => tracing::debug!(target: "skodar", "{text}"),
    }
}

/// The host device is made: Streamline is given it, its feature functions
/// are fetched, and the graphics queue is made through its proxy of the
/// device. The native queue behind that proxy, for all the host's graphics
/// work; `None` to make the queue as before.
pub(crate) fn device_made(device: &ID3D12Device) -> Option<ID3D12CommandQueue> {
    let sl = SL.get()?;
    if MISSING.get().is_some() {
        return None;
    }
    let fail = |why: String| {
        tracing::warn!("Streamline: {why}; its frame generation is off for this run");
        let _ = MISSING.set(why);
        None
    };
    if let Err(why) = check_support(sl, device) {
        return fail(why);
    }
    // SAFETY: the native device.
    let code = unsafe { (sl.set_d3d_device)(device.as_raw()) };
    if code != abi::RESULT_OK {
        return fail(format!("slSetD3DDevice failed: {} ({code})", abi::result_name(code)));
    }
    let function = |feature: u32, name: &CStr| -> Result<*mut c_void, String> {
        let mut f = std::ptr::null_mut();
        // SAFETY: a terminated name and an out pointer.
        let code = unsafe { (sl.get_feature_function)(feature, name.as_ptr(), &mut f) };
        if code != abi::RESULT_OK || f.is_null() {
            return Err(format!("no {} ({}, {code})", name.to_string_lossy(), abi::result_name(code)));
        }
        Ok(f)
    };
    macro_rules! f {
        ($feature:expr, $name:literal, $t:ty) => {
            // SAFETY: the function of that name has the header's signature.
            match function($feature, $name) {
                Ok(f) => unsafe { std::mem::transmute::<*mut c_void, $t>(f) },
                Err(why) => return fail(why),
            }
        };
    }
    let functions = Functions {
        dlssg_set_options: f!(abi::FEATURE_DLSS_G, c"slDLSSGSetOptions", abi::SlDlssgSetOptions),
        dlssg_get_state: f!(abi::FEATURE_DLSS_G, c"slDLSSGGetState", abi::SlDlssgGetState),
        reflex_set_options: f!(abi::FEATURE_REFLEX, c"slReflexSetOptions", abi::SlReflexSetOptions),
        reflex_sleep: f!(abi::FEATURE_REFLEX, c"slReflexSleep", abi::SlReflexSleep),
        reflex_get_state: function(abi::FEATURE_REFLEX, c"slReflexGetState")
            .ok()
            .map(|p| unsafe { std::mem::transmute::<*mut c_void, crate::slfg::abi::SlReflexGetState>(p) }),
        pcl_set_marker: f!(abi::FEATURE_PCL, c"slPCLSetMarker", abi::SlPclSetMarker),
    };
    for (feature, name) in [(abi::FEATURE_DLSS_G, "DLSS frame generation"), (abi::FEATURE_REFLEX, "Reflex")] {
        let mut version = abi::FeatureVersion {
            base: abi::BaseStructure::new(abi::FEATURE_VERSION, 1),
            version_sl: abi::Version::default(),
            version_ngx: abi::Version::default(),
        };
        // SAFETY: a structure to fill.
        if unsafe { (sl.get_feature_version)(feature, &mut version) } == abi::RESULT_OK {
            tracing::info!(streamline = %version.version_sl, ngx = %version.version_ngx, "Streamline: {name} loaded");
        }
    }
    // The graphics queue through the device's proxy.
    let mut raw = device.as_raw();
    // SAFETY: the native device stays live. A newly returned proxy holds
    // its own reference to the device.
    let code = unsafe { (sl.upgrade_interface)(&mut raw) };
    if code != abi::RESULT_OK || raw.is_null() || raw == device.as_raw() {
        return fail(format!("the device was not upgraded: {} ({code})", abi::result_name(code)));
    }
    // SAFETY: the proxy's one reference, now ours.
    let proxy_device = unsafe { ID3D12Device::from_raw(raw) };
    let desc = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() };
    // SAFETY: plain queue creation through the proxy.
    let proxy_queue: ID3D12CommandQueue = match unsafe { proxy_device.CreateCommandQueue(&desc) } {
        Ok(q) => q,
        Err(e) => return fail(format!("no queue from the device's proxy ({e})")),
    };
    let mut native = std::ptr::null_mut();
    // SAFETY: a proxy queue; the native one comes back with a reference.
    let code = unsafe { (sl.get_native_interface)(proxy_queue.as_raw(), &mut native) };
    if code != abi::RESULT_OK || native.is_null() {
        return fail(format!("no native queue behind the proxy: {} ({code})", abi::result_name(code)));
    }
    // SAFETY: the reference slGetNativeInterface added.
    let native = unsafe { ID3D12CommandQueue::from_raw(native) };
    let _ = FUNCTIONS.set(functions);
    let _ = PROXIES.set(Proxies { _device: proxy_device, queue: proxy_queue });
    tracing::info!("Streamline: the host's graphics queue was made through its proxy of the device");
    Some(native)
}

/// For the swap chain: Streamline's proxy of `factory` and the queue proxy
/// to make it on; `None` to make it as before.
pub(crate) fn swap_chain_factory(factory: &IDXGIFactory2) -> Option<(IDXGIFactory2, ID3D12CommandQueue)> {
    let sl = SL.get()?;
    FUNCTIONS.get()?;
    let queue = PROXIES.get()?.queue.clone();
    let mut raw = factory.as_raw();
    // SAFETY: as for the device: a new proxy with its own reference.
    let code = unsafe { (sl.upgrade_interface)(&mut raw) };
    if code != abi::RESULT_OK || raw.is_null() || raw == factory.as_raw() {
        let why = format!("the DXGI factory was not upgraded: {} ({code})", abi::result_name(code));
        tracing::warn!("Streamline: {why}; its frame generation is off");
        let _ = MISSING.set(why);
        return None;
    }
    // SAFETY: the proxy's reference, now ours.
    Some((unsafe { IDXGIFactory2::from_raw(raw) }, queue))
}

/// The swap chain was made through the proxy, or could not be (`error`):
/// then it was made as before and Streamline's frame generation stays off.
pub(crate) fn swap_chain_made(proxied: bool, error: Option<&windows::core::Error>) {
    SWAP_CHAIN_PROXIED.store(proxied, Release);
    if proxied {
        tracing::info!("Streamline: the swap chain is Streamline's proxy; its frame generation can run on the host's presents");
    } else {
        let why = format!("the swap chain could not be made through the proxy ({})", error.map(|e| e.to_string()).unwrap_or_default());
        tracing::warn!("Streamline: {why}; made as before, its frame generation off");
        let _ = MISSING.set(why);
    }
}

/// Streamline's frame generation can run: loaded, the device handed over,
/// and the swap chain its proxy.
#[inline(always)]
pub(crate) fn ready() -> bool {
    FUNCTIONS.get().is_some() && SWAP_CHAIN_PROXIED.load(Acquire)
}

/// The most frames Streamline's frame generation makes to each of the
/// title's, or why it is not there. Before the swap chain is made, what the
/// start found.
pub fn offered() -> Result<u32, String> {
    if let Some(why) = MISSING.get() {
        return Err(why.clone());
    }
    if FUNCTIONS.get().is_none() {
        return Err("Streamline did not start".into());
    }
    Ok(MOST.load(Relaxed).max(1))
}

// Reflex, for `crate::reflex` while Streamline is in: Streamline's
// frame generation needs its sleep and markers to come through Streamline.

/// Streamline's Reflex can take the layer's sleep and markers.
pub(crate) fn reflex_ready() -> bool {
    FUNCTIONS.get().is_some()
}

/// The driver's low latency mode through Streamline: 0 off, 1 on, 2 on with
/// boost; and its frame limiter's frame time (0: none), which this tree's
/// Reflex frame limiter gives (`crate::reflex`). Streamline's result.
pub(crate) fn reflex_mode(mode: u32, frame_limit_us: u32) -> i32 {
    let Some(f) = FUNCTIONS.get() else { return -1 };
    let options = abi::ReflexOptions {
        base: abi::BaseStructure::new(abi::REFLEX_OPTIONS, 1),
        mode,
        frame_limit_us,
        use_markers_to_optimize: false,
        virtual_key: 0,
        id_thread: 0,
    };
    with_reflex_direct(|| {
        // SAFETY: filled options, serialized against `slReflexGetState`.
        unsafe { (f.reflex_set_options)(&options) }
    })
}

/// Non-blocking sample of Skodar/Streamline's `slReflexGetState` latency ring (`02-larpcity #6897`).
pub(crate) fn reflex_latency_reports() -> Option<Vec<crate::reflex::FrameTiming>> {
    let get = FUNCTIONS.get()?.reflex_get_state?;
    let mut slot = match REFLEX_STATE_GATE.try_write() {
        Ok(g) => g,
        Err(TryLockError::WouldBlock) => return None,
        Err(TryLockError::Poisoned(e)) => e.into_inner(),
    };
    let state = &mut slot
        .get_or_insert_with(|| ReflexStateBuf(Box::new(crate::slfg::abi::ReflexState::default())))
        .0;
    **state = crate::slfg::abi::ReflexState::default();
    // SAFETY: exclusive write lock over an initialized `ReflexState` v2 buffer.
    let code = unsafe { get(&mut **state) };
    (code == abi::RESULT_OK && state.latency_report_available)
        .then(|| state.frame_report.iter().map(crate::reflex::FrameTiming::from_sl_report).collect())
}

fn token(frame: u64) -> Option<*mut abi::FrameToken> {
    let sl = SL.get()?;
    let index = (frame as u32).max(1);
    let mut token = std::ptr::null_mut();
    // SAFETY: an out pointer and an index.
    let code = unsafe { (sl.get_new_frame_token)(&mut token, &index) };
    (code == abi::RESULT_OK && !token.is_null()).then_some(token)
}

/// Reflex's sleep before the simulation of `frame`.
pub(crate) fn reflex_sleep(frame: u64) -> i32 {
    let (Some(f), Some(token)) = (FUNCTIONS.get(), token(frame)) else { return -1 };
    with_reflex_direct(|| {
        // SAFETY: thread-safe per `sl_reflex.h` for a live frame token.
        unsafe { (f.reflex_sleep)(token) }
    })
}

/// A latency marker (`NV_LATENCY_MARKER_TYPE`, the same numbers as
/// Streamline's `PCLMarker`) for `frame`.
pub(crate) fn reflex_marker(kind: u32, frame: u64) -> i32 {
    let (Some(f), Some(token)) = (FUNCTIONS.get(), token(frame)) else { return -1 };
    with_pcl_marker(|| {
        // SAFETY: thread-safe per `sl_pcl.h` for a live frame token.
        unsafe { (f.pcl_set_marker)(kind, token) }
    })
}

/// The title's real camera matrices and axes for a frame (row vectors,
/// matching Streamline's layout).
#[derive(Clone, Copy)]
pub(crate) struct Camera {
    pub view_to_clip: abi::Float4x4,
    pub clip_to_view: abi::Float4x4,
    pub clip_to_prev_clip: abi::Float4x4,
    pub prev_clip_to_clip: abi::Float4x4,
    pub position: [f32; 3],
    pub up: [f32; 3],
    pub right: [f32; 3],
    pub forward: [f32; 3],
    pub near: f32,
    pub far: f32,
    pub fov: f32,
    pub aspect: f32,
}

impl Camera {
    pub(crate) fn finite(&self) -> bool {
        let m_ok = |m: &abi::Float4x4| m.iter().flatten().all(|v| v.is_finite());
        let v_ok = |v: &[f32; 3]| v.iter().all(|x| x.is_finite());
        m_ok(&self.view_to_clip)
            && m_ok(&self.clip_to_view)
            && m_ok(&self.clip_to_prev_clip)
            && m_ok(&self.prev_clip_to_clip)
            && v_ok(&self.position)
            && v_ok(&self.up)
            && v_ok(&self.right)
            && v_ok(&self.forward)
            && self.near.is_finite()
            && self.far.is_finite()
            && self.fov.is_finite()
            && self.aspect.is_finite()
            && self.near > 0.0
            && self.aspect > 0.0
    }
}

/// What a frame gives frame generation: our copies of its depth and motion
/// vectors (in [`INPUT_STATE`]), optional real camera and pre-HUD colour,
/// and what its upscaler dispatch said.
pub(crate) struct Frame<'a> {
    pub depth: &'a ID3D12Resource,
    pub vectors: &'a ID3D12Resource,
    pub camera: Option<Camera>,
    /// Pre-HUD colour texture and its D3D12 resource state at present.
    pub hudless: Option<(&'a ID3D12Resource, u32)>,
    pub render: [u32; 2],
    pub vectors_size: [u32; 2],
    /// FidelityFX's: multiplies the motion vectors into render pixels.
    pub vectors_scale: [f32; 2],
    /// In render pixels.
    pub jitter: [f32; 2],
    pub reset: bool,
    pub planes: [f32; 2],
    /// Vertical, radians.
    pub fov: f32,
    pub depth_inverted: bool,
    pub vectors_jittered: bool,
}

const IDENTITY: abi::Float4x4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

/// A left-handed perspective projection in Streamline's layout (row
/// vectors): depth 0 at `near` and 1 at `far`, or reversed (Darner's).
pub(crate) fn projection(near: f32, far: f32, fov_y: f32, aspect: f32, inverted: bool) -> abi::Float4x4 {
    if !(near > 0.0 && fov_y > 0.0 && fov_y < std::f32::consts::PI && aspect > 0.0) {
        return IDENTITY;
    }
    let y = 1.0 / (fov_y * 0.5).tan();
    let x = y / aspect;
    let infinite = !far.is_finite() || far > 1e30 || far <= near;
    let (a, b) = match (infinite, inverted) {
        (false, false) => (far / (far - near), -near * far / (far - near)),
        (false, true) => (near / (near - far), far * near / (far - near)),
        (true, false) => (1.0, -near),
        (true, true) => (0.0, near),
    };
    [[x, 0.0, 0.0, 0.0], [0.0, y, 0.0, 0.0], [0.0, 0.0, a, 1.0], [0.0, 0.0, b, 0.0]]
}

/// The inverse of [`projection`]'s form.
pub(crate) fn unprojection(m: &abi::Float4x4) -> abi::Float4x4 {
    let (x, y, a, b) = (m[0][0], m[1][1], m[2][2], m[3][2]);
    if x == 0.0 || y == 0.0 || b == 0.0 {
        return IDENTITY;
    }
    [[1.0 / x, 0.0, 0.0, 0.0], [0.0, 1.0 / y, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0 / b], [0.0, 0.0, 1.0, -a / b]]
}

fn still_constants(f: &Frame) -> abi::Constants {
    still_constants_of(
        f.render,
        f.vectors_size,
        f.vectors_scale,
        f.jitter,
        f.reset,
        f.planes,
        f.fov,
        f.depth_inverted,
        f.vectors_jittered,
    )
}

#[allow(clippy::too_many_arguments)]
fn still_constants_of(
    render: [u32; 2],
    vectors_size: [u32; 2],
    vectors_scale: [f32; 2],
    jitter: [f32; 2],
    reset: bool,
    planes: [f32; 2],
    fov: f32,
    depth_inverted: bool,
    vectors_jittered: bool,
) -> abi::Constants {
    let (near, far) = (planes[0].min(planes[1]), planes[0].max(planes[1]));
    let aspect = render[0].max(1) as f32 / render[1].max(1) as f32;
    let to_clip = projection(near, far, fov, aspect, depth_inverted);
    let scale = |i: usize| {
        let s = if vectors_scale[i] == 0.0 { vectors_size[i] as f32 } else { vectors_scale[i] };
        s / vectors_size[i].max(1) as f32
    };
    let [cam_ov, dil_ov, jit_ov] = crate::dlssfg::ForStreamline::slfg_flag_overrides();
    abi::Constants {
        base: abi::BaseStructure::new(abi::CONSTANTS, 2),
        camera_view_to_clip: to_clip,
        clip_to_camera_view: unprojection(&to_clip),
        clip_to_lens_clip: IDENTITY,
        clip_to_prev_clip: IDENTITY,
        prev_clip_to_clip: IDENTITY,
        jitter_offset: jitter,
        mvec_scale: [scale(0), scale(1)],
        camera_pinhole_offset: [0.0, 0.0],
        camera_pos: [0.0, 0.0, 0.0],
        camera_up: [0.0, 1.0, 0.0],
        camera_right: [1.0, 0.0, 0.0],
        camera_fwd: [0.0, 0.0, 1.0],
        camera_near: near,
        camera_far: far,
        camera_fov: fov,
        camera_aspect_ratio: aspect,
        // Streamline treats pixels whose MV equals `motion_vectors_invalid_value`
        // as invalid; 0.0 wrongly invalidates every static pixel (sky, still camera).
        motion_vectors_invalid_value: abi::INVALID_FLOAT,
        depth_inverted: abi::boolean(depth_inverted),
        camera_motion_included: abi::boolean(cam_ov.unwrap_or(true)),
        motion_vectors_3d: abi::FALSE,
        reset: abi::boolean(reset),
        orthographic_projection: abi::FALSE,
        motion_vectors_dilated: abi::boolean(dil_ov.unwrap_or(false)),
        motion_vectors_jittered: abi::boolean(jit_ov.unwrap_or(vectors_jittered)),
        min_relative_linear_depth_object_separation: 40.0,
    }
}

/// A frame's constants: uses the title's real camera when finite, otherwise
/// falls back cleanly to [`still_constants`].
fn constants(f: &Frame) -> abi::Constants {
    let mut c = still_constants(f);
    if let Some(cam) = f.camera.as_ref().filter(|cam| cam.finite()) {
        c.camera_view_to_clip = cam.view_to_clip;
        c.clip_to_camera_view = cam.clip_to_view;
        c.clip_to_prev_clip = cam.clip_to_prev_clip;
        c.prev_clip_to_clip = cam.prev_clip_to_clip;
        c.camera_pos = cam.position;
        c.camera_up = cam.up;
        c.camera_right = cam.right;
        c.camera_fwd = cam.forward;
        c.camera_near = cam.near;
        c.camera_far = cam.far;
        c.camera_fov = cam.fov;
        c.camera_aspect_ratio = cam.aspect;
    }
    c
}

/// Before the host presents a title frame of `size` through Streamline's
/// swap chain: the frame's constants and tags (with `frame`, the inputs of
/// its upscaler dispatch; without, tags emptied: a menu or a load), and the
/// options for `count` frames generated to it (0 off), given when they
/// change. `number` is the frame's number in Reflex's markers. True if
/// frames are generated to it.
pub(crate) fn present(number: u64, frame: Option<&Frame>, size: [u32; 2], buffers: u32, count: u32) -> bool {
    if !ready() {
        return false;
    }
    let (Some(sl), Some(functions)) = (SL.get(), FUNCTIONS.get()) else { return false };
    let Some(token) = token(number) else {
        once!(warn, number, "Streamline: no frame token; frames are presented as they are");
        return false;
    };
    let viewport = abi::ViewportHandle::new(VIEWPORT);
    let mut given = given();
    let tagged = match frame {
        Some(f) if count > 0 => {
            let mut constants = constants(f);
            if !given.on {
                constants.reset = abi::TRUE;
            }
            // SAFETY: constants for this frame and viewport.
            let code = unsafe { (sl.set_constants)(&constants, token, &viewport) };
            if code != abi::RESULT_OK {
                once!(warn, "Streamline frame generation: slSetConstants: {} ({code})", abi::result_name(code));
            }
            let mut depth = abi::Resource::texture(f.depth.as_raw(), INPUT_STATE);
            let mut vectors = abi::Resource::texture(f.vectors.as_raw(), INPUT_STATE);
            let mut hudless_res = f.hudless.map(|(t, state)| abi::Resource::texture(t.as_raw(), state));
            let hudless_ptr = hudless_res.as_mut().map_or(std::ptr::null_mut(), |r| r as *mut _);
            let picture = picture_in(crate::planes::aspect_viewport(size), size);
            let tags = [
                abi::ResourceTag::new(&mut depth, abi::BUFFER_DEPTH, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(f.render)),
                abi::ResourceTag::new(&mut vectors, abi::BUFFER_MOTION_VECTORS, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(f.vectors_size)),
                abi::ResourceTag::new(std::ptr::null_mut(), abi::BUFFER_BACKBUFFER, abi::VALID_UNTIL_PRESENT, picture),
                abi::ResourceTag::new(hudless_ptr, abi::BUFFER_HUDLESS_COLOR, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(size)),
            ];
            // SAFETY: tags of live textures in the state they are in at the
            // present, which follows the lists that wrote them on the queue.
            let tagged = unsafe { (sl.set_tag_for_frame)(token, &viewport, tags.as_ptr(), tags.len() as u32, std::ptr::null_mut()) };
            if tagged != abi::RESULT_OK {
                once!(warn, "Streamline frame generation: slSetTagForFrame: {} ({tagged})", abi::result_name(tagged));
            }
            once!(
                info,
                render = ?f.render,
                motion_vectors = ?f.vectors_size,
                picture = ?size,
                real_camera = f.camera.as_ref().is_some_and(Camera::finite),
                hudless = f.hudless.is_some(),
                near = constants.camera_near,
                far = constants.camera_far,
                fov = constants.camera_fov,
                depth_inverted = f.depth_inverted,
                jitter = ?constants.jitter_offset,
                mvec_scale = ?constants.mvec_scale,
                "Streamline frame generation: the first frame with depth, motion vectors and pre-HUD colour tagged"
            );
            code == abi::RESULT_OK && tagged == abi::RESULT_OK
        }
        _ => {
            if given.on {
                // What was tagged may no longer hold what it did.
                let tags = [
                    abi::BUFFER_DEPTH,
                    abi::BUFFER_MOTION_VECTORS,
                    abi::BUFFER_BACKBUFFER,
                    abi::BUFFER_HUDLESS_COLOR,
                ]
                .map(|kind| abi::ResourceTag::new(std::ptr::null_mut(), kind, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(size)));
                // SAFETY: null tags.
                unsafe { (sl.set_tag_for_frame)(token, &viewport, tags.as_ptr(), tags.len() as u32, std::ptr::null_mut()) };
            }
            false
        }
    };
    if frame.is_some() && tagged && count > 0 {
        given.ready_frames = given.ready_frames.saturating_add(1);
    } else {
        given.ready_frames = 0;
    }
    let warming_fg = frame.is_some() && tagged && count > 0 && !given.on && given.ready_frames < ENOUGH;
    let on = tagged && count > 0 && (given.on || given.ready_frames >= ENOUGH);
    let wanted = if on { count } else { 0 };
    if on != given.on || wanted != given.count || (on && size != given.last_size) {
        let mut options = abi::DlssgOptions::new(if on { abi::DLSSG_ON } else { abi::DLSSG_OFF });
        options.flags = abi::DLSSG_RETAIN_RESOURCES_WHEN_OFF;
        options.num_back_buffers = buffers;
        options.color_width = size[0];
        options.color_height = size[1];
        options.on_error_callback = Some(present_error);
        options.num_frames_to_generate = 1;
        if on {
            // The most the driver makes for these back buffers and size.
            let mut state = abi::DlssgState::default();
            // SAFETY: a structure to fill, with the options it reads.
            let code = unsafe { (functions.dlssg_get_state)(&viewport, &mut state, &options) };
            if code == abi::RESULT_WARN_OUT_OF_VRAM {
                once!(
                    warn,
                    estimated_vram_mb = state.estimated_vram_usage_in_bytes >> 20,
                    max_gen = state.num_frames_to_generate_max,
                    "Skodar: slDLSSGGetState returned eWarnOutOfVRAM (39); accepting reported state"
                );
            }
            let most = if dlssg_result_ok(code) { state.num_frames_to_generate_max.max(1) } else { 1 };
            MOST.store(most, Relaxed);
            let max_gen = if crate::mfg_unlock::unlocked_now() || crate::mfg_unlocker::loaded() {
                most.max(5)
            } else {
                most
            };
            let max_gen = crate::dlssfg::cap_generated(crate::dlssfg::Generator::Skodar, max_gen);
            options.num_frames_to_generate = crate::mfg_unlock::allowed(count.min(max_gen)).max(1);
        }
        // SAFETY: filled options for the viewport, on the presenting thread.
        let code = unsafe { (functions.dlssg_set_options)(&viewport, &options) };
        given.last_set = code;
        tracing::info!(
            on,
            generated_each = if on { options.num_frames_to_generate } else { 0 },
            code,
            result = abi::result_name(code),
            "Streamline frame generation switched"
        );
        if dlssg_result_ok(code) {
            given.on = on;
            given.count = wanted;
            given.generated = if on { options.num_frames_to_generate } else { 0 };
            given.last_size = size;
            if !on {
                SHOWN.store(0, Relaxed);
            }
        }
    }
    let active = given.on;
    let last_set = given.last_set;
    drop(given);
    if count > 0 && !active && !warming_fg {
        let why = if frame.is_none() {
            crate::fgresume::Why::NoWorld
        } else if !tagged {
            crate::fgresume::Why::Failed
        } else if !dlssg_result_ok(last_set) {
            crate::fgresume::Why::Refused(last_set)
        } else {
            crate::fgresume::Why::Failed
        };
        note_watch(Some(why), frame.is_some());
    }
    if active {
        let presents = PRESENTS_ON.fetch_add(1, Relaxed) + 1;
        if (presents == 1 || presents == 240)
            && let Some(host) = crate::host::host()
        {
            host.log_video_memory(if presents == 1 {
                "right before the first present with Streamline's frame generation on"
            } else {
                "240 presents with Streamline's frame generation on later"
            });
        }
    }
    active
}

unsafe extern "C" fn present_error(error: *const i32) {
    // SAFETY: the error for the call.
    let code = unsafe { error.as_ref() }.copied().unwrap_or(0);
    once!(warn, hresult = format_args!("{:#x}", code as u32), "Streamline frame generation: a present failed");
}

pub(crate) struct InputCompletion {
    fence: ID3D12Fence,
    value: u64,
}

impl InputCompletion {
    pub(crate) fn finished(&self) -> bool {
        crate::host::fence_completed_value(&self.fence) >= self.value
    }
}

/// After a successful present: update the displayed-frame count and get
/// the fence that guards the inputs associated with this present.
pub(crate) fn presented(swap_chain: &IDXGISwapChain3) -> Option<(u32, Option<InputCompletion>)> {
    if !ready() || !given().on {
        return None;
    }
    let functions = FUNCTIONS.get()?;
    let mut state = abi::DlssgState::default();
    let viewport = abi::ViewportHandle::new(VIEWPORT);
    // SAFETY: a structure to fill, no options.
    let code = unsafe { (functions.dlssg_get_state)(&viewport, &mut state, std::ptr::null()) };
    if code == abi::RESULT_WARN_OUT_OF_VRAM {
        once!(
            warn,
            estimated_vram_mb = state.estimated_vram_usage_in_bytes >> 20,
            presented = state.num_frames_actually_presented,
            "Skodar: post-present slDLSSGGetState returned eWarnOutOfVRAM (39); keeping live state and completion fence"
        );
    }
    if !dlssg_result_ok(code) {
        note_watch(Some(crate::fgresume::Why::NoState(code)), true);
        return None;
    }
    SHOWN.store(state.num_frames_actually_presented, Relaxed);
    if state.num_frames_actually_presented > 1 {
        note_watch(None, true);
    } else {
        note_watch(Some(crate::fgresume::Why::OneFrame), true);
    }
    // The panel's shown rate (F9) counts the frames Streamline added to the present;
    // floor with `given().generated + 1` for drivers that report 1 while active.
    let mult = state.num_frames_actually_presented.max(given().generated + 1);
    let generated = mult.saturating_sub(1);
    crate::overlay::perf::presented_more(u64::from(generated));
    if state.num_frames_to_generate_max > 0 {
        MOST.store(state.num_frames_to_generate_max, Relaxed);
    }
    let before = STATUS.swap(state.status, Relaxed);
    if state.status != before {
        tracing::warn!(
            status = format_args!("{:#x}", state.status),
            "Streamline frame generation: status changed (0 fine, 1 picture too small, 2 Reflex not seen, 4 HDR format, \
             8 constants not valid, 16 back buffer index not asked)"
        );
    }
    // SAFETY: the D3D12 SDK returns its own fence. Clone the borrowed
    // interface while the Streamline feature is live.
    let fence = unsafe { ID3D12Fence::from_raw_borrowed(&state.inputs_processing_completion_fence) };
    let completion = fence.map(|fence| InputCompletion {
        fence: fence.clone(),
        value: state.last_present_inputs_processing_completion_fence_value,
    });
    if RECOVERY.lock().unwrap_or_else(|e| e.into_inner())
        .retry(swap_chain, state.num_frames_actually_presented, state.status)
    {
        tracing::info!("Skodar: generation stopped adding frames in the foreground; re-arming DLSS-G");
        rearm();
    }
    Some((generated, completion))
}

/// Soft 2-frame re-arm on foreground stall recovery: retains DLSS-G VRAM
/// allocations across the off/on cycle instead of tearing them down.
fn rearm() {
    if !ready() {
        return;
    }
    let Some(functions) = FUNCTIONS.get() else { return };
    let mut given = given();
    given.ready_frames = 0;
    if given.on {
        let mut options = abi::DlssgOptions::new(abi::DLSSG_OFF);
        options.flags = abi::DLSSG_RETAIN_RESOURCES_WHEN_OFF;
        let viewport = abi::ViewportHandle::new(VIEWPORT);
        // SAFETY: filled options.
        unsafe { (functions.dlssg_set_options)(&viewport, &options) };
        given.on = false;
        given.count = 0;
        given.generated = 0;
        SHOWN.store(0, Relaxed);
    }
}

/// The host's swap chain buffers are about to be made again: frame
/// generation is off until the next present that tags a frame (Streamline
/// asks so).
pub(crate) fn resizing() {
    if !ready() {
        return;
    }
    let Some(functions) = FUNCTIONS.get() else { return };
    let mut given = given();
    given.ready_frames = 0;
    if given.on {
        let options = abi::DlssgOptions::new(abi::DLSSG_OFF);
        let viewport = abi::ViewportHandle::new(VIEWPORT);
        // SAFETY: filled options.
        unsafe { (functions.dlssg_set_options)(&viewport, &options) };
        given.on = false;
        given.count = 0;
        given.generated = 0;
        given.last_size = [0, 0];
        SHOWN.store(0, Relaxed);
    }
}

/// Frames the driver showed for the title's last presented one (its own and
/// the generated), 0 while Streamline's frame generation is off.
pub fn shown_each() -> u32 {
    SHOWN.load(Relaxed)
}

/// Frames generated to each of the title's as last given (0 off).
pub(crate) fn generating() -> u32 {
    let given = given();
    if given.on { given.count.min(MOST.load(Relaxed)) } else { 0 }
}

#[cfg(test)]
#[test]
fn still_constants_use_invalid_float_for_motion_vectors_invalid_value() {
    let c = still_constants_of([1920, 1080], [1920, 1080], [-1920.0, -1080.0], [0.0, 0.0], false, [0.1, 1000.0], 1.0, true, false);
    assert_eq!(c.motion_vectors_invalid_value, abi::INVALID_FLOAT);
    assert_ne!(c.motion_vectors_invalid_value, 0.0);
}

#[cfg(test)]
#[test]
#[ignore = "requires native RTX hardware and the signed Streamline SDK in LARP_SKODAR_PATH"]
fn creates_streamline_swap_chain_on_selected_adapter() {
    use windows::Win32::Foundation::HWND;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, DXGI_SWAP_CHAIN_DESC1, DXGI_SWAP_EFFECT_FLIP_DISCARD,
        DXGI_USAGE_RENDER_TARGET_OUTPUT,
    };
    use windows::Win32::UI::WindowsAndMessaging::{CreateWindowExW, DestroyWindow, WINDOW_EX_STYLE, WS_POPUP};
    use windows::core::w;

    struct HiddenWindow(HWND);
    impl Drop for HiddenWindow {
        fn drop(&mut self) {
            // SAFETY: this thread created the window and owns its handle.
            let _ = unsafe { DestroyWindow(self.0) };
        }
    }

    larp_core::logging::init();
    crate::dlssfg::ask_generator(Some(5));
    crate::host::host().expect("native D3D12 device");
    assert!(reflex_ready(), "Skodar device setup failed: {:?}", offered());

    // SAFETY: a hidden window owned by this test thread; the factory,
    // queue and window stay alive for the lifetime of the swap chain.
    unsafe {
        let hwnd = HiddenWindow(CreateWindowExW(
            WINDOW_EX_STYLE(0), w!("STATIC"), w!("DelusionFix Skodar test"),
            WS_POPUP, 0, 0, 256, 256, None, None, None, None,
        ).expect("hidden swap-chain window"));
        let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let (proxy, queue) = swap_chain_factory(&factory).expect("Streamline factory and queue proxies");
        let desc = DXGI_SWAP_CHAIN_DESC1 {
            Width: 256,
            Height: 256,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            BufferCount: crate::host::swap_chain_buffer_count(),
            SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            ..Default::default()
        };
        let swap_chain = proxy.CreateSwapChainForHwnd(&queue, hwnd.0, &desc, None, None)
            .expect("Streamline swap-chain proxy");
        swap_chain_made(true, None);
        assert!(ready());
        assert_eq!(swap_chain.GetDesc1().unwrap().BufferCount, 3);
        crate::dlssfg::ask_generator(Some(1));
        assert!(crate::dlssfg::skodar_asked(), "moving away from Skodar must wait for restart");
    }
}
