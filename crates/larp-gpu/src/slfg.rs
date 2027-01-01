//! DLSS Frame Generation and Reflex through NVIDIA Streamline: the second
//! frame generation backend, ported from Darner (`darner-gpu::streamline`,
//! its Linux/NVIDIA fork "ultimate"), where it is the path that shows
//! generated frames under Proton.
//!
//! `LARP_FG_BACKEND` picks the backend of DLSS frame generation:
//!
//! - `streamline` (opt-in, never the default): Streamline's `sl.interposer.dll`
//!   and its plugins (`sl.dlss_g.dll`, `sl.reflex.dll`, `sl.pcl.dll`,
//!   `sl.common.dll`, `nvngx_dlssg.dll`) are loaded from a folder
//!   ([`dir`]) when the host device is made; the direct queue is made through
//!   Streamline's device proxy and the swap chain through its DXGI factory
//!   proxy, so the swap chain is Streamline's and DLSS-G generates and paces
//!   the frames itself at each of our presents. Every present is tagged with
//!   the copies of the frame's depth and motion vectors that
//!   [`crate::dlssfg`] takes at the title's upscaler dispatch, and with
//!   constants made from the same camera. Reflex's sleep and PCL markers
//!   ([`crate::reflex`]) go through Streamline (DLSS-G needs them).
//! - `ngx` (the default, on Windows and under Wine alike): larp's own path, NGX's frame generation
//!   evaluated by the layer and paced by its own thread ([`crate::dlssfg`]).
//!
//! `LARP_STREAMLINE_DIR` names the folder; without it the first of
//! `<exe>\streamline` and `<exe>\dlss` that
//! holds `sl.interposer.dll`. `LARP_STREAMLINE_VERIFY=0` skips the
//! signature check of the interposer. `LARP_STREAMLINE_LOG=<folder>`:
//! Streamline's own verbose log there.
//!
//! How many frames are generated follows the layer's frame generation
//! setting (its menu: 2x to 4x), within what DLSS-G says this card gives.
//! Anything missing leaves our plain present as it was, with a warning.
//! Without `LARP_FG_BACKEND=streamline` nothing of this module runs:
//! [`init`] is not called, nothing is loaded, and every hook in
//! `crate::host`, `crate::dlssfg` and `crate::reflex` sees it as off.

#![allow(clippy::not_unsafe_ptr_arg_deref)]

pub(crate) mod abi;

use std::collections::VecDeque;
use std::ffi::{CStr, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI8, AtomicI32, AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Mutex, OnceLock, RwLock, TryLockError};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::LUID;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;

const INTERPOSER: &str = "sl.interposer.dll";
/// The project id NGX is given (engine "custom", no NVIDIA application id).
const PROJECT_ID: &CStr = c"4e1b7a3c-52d9-4f60-8c2e-91a7d3b5f04c";
const ENGINE_VERSION: &CStr = c"larp 0.1";
/// Frame generation wants viewport 0.
const VIEWPORT_FG: u32 = 0;
/// `D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE`: the state of rest of
/// the input copies of `crate::dlssfg`.
const INPUT_STATE: u32 = 0x40;

macro_rules! once {
    ($level:ident, $($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::$level!($($arg)*));
    }};
}

/// Whether `LARP_FRAME_GENERATION` explicitly turned frame generation off
/// (`off` / `0` / `false` / `no` / `none`), so Streamline's DXGI swapchain
/// proxy does not wrap `PresentQueue` in pure Native mode (`W22A-18(c)`).
///
/// Ported from AMER (`48-amer 1ec5abe`):
/// Copyright (C) 2026 Moriz Brasco (AMER)
/// Licensed under GPL-3.0-or-later (§7(b) attribution preserved).
pub(crate) fn generation_explicitly_off(raw: Option<&str>) -> bool {
    let Some(t) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    matches!(
        t.to_ascii_lowercase().as_str(),
        "off" | "0" | "false" | "no" | "none"
    )
}

/// `W14C-12` (`80-vcrr`) + `W22A-18(c)` (`48-amer 1ec5abe`): resolves whether
/// DLSS-FG uses Streamline. Skips Streamline when `LARP_FRAME_GENERATION` is
/// explicitly off (pure Native mode), otherwise honors `LARP_FG_BACKEND`, or
/// defaults on when BOTH `System32\nvapi64.dll` and `sl.interposer.dll` exist.
pub(crate) fn default_backend_streamline_with_fg(
    nvapi_present: bool,
    sl_runtime_present: bool,
    explicit: Option<&str>,
    frame_generation: Option<&str>,
) -> bool {
    if generation_explicitly_off(frame_generation) {
        return false;
    }
    default_backend_streamline(nvapi_present, sl_runtime_present, explicit)
}

/// `W14C-12` (`80-vcrr`): resolves whether DLSS-FG uses Streamline.
/// When `LARP_FG_BACKEND` is unset/empty, defaults to `true` when BOTH
/// `System32\nvapi64.dll` and a Streamline runtime (`sl.interposer.dll`) are
/// present; explicit `LARP_FG_BACKEND=ngx|dlss|0|off|...` forces native NGX.
pub(crate) fn default_backend_streamline(
    nvapi_present: bool,
    sl_runtime_present: bool,
    explicit: Option<&str>,
) -> bool {
    match explicit.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("streamline" | "sl") => true,
        Some("") | None => nvapi_present && sl_runtime_present,
        Some(_) => false,
    }
}

fn system_nvapi_present() -> bool {
    #[cfg(windows)]
    {
        let sys_dir = std::env::var_os("SystemRoot")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
        sys_dir.join("System32").join("nvapi64.dll").is_file()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Whether DLSS frame generation goes through Streamline (`W14C-12`, `80-vcrr`,
/// `W22A-18(c)` `48-amer 1ec5abe`): explicit `LARP_FG_BACKEND=streamline|sl`
/// forces on unless `LARP_FRAME_GENERATION` explicitly turns FG off; explicit
/// other values force off; when unset, defaults on only when `System32\nvapi64.dll`
/// and a Streamline runtime (`sl.interposer.dll`) are both present.
pub fn backend_streamline() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let explicit = std::env::var("LARP_FG_BACKEND").ok();
        let fg_env = std::env::var("LARP_FRAME_GENERATION").ok();
        let on = default_backend_streamline_with_fg(
            system_nvapi_present(),
            dir().is_some(),
            explicit.as_deref(),
            fg_env.as_deref(),
        );
        if on {
            if explicit.as_deref().is_some_and(|v| !v.trim().is_empty()) {
                tracing::info!("frame generation: Streamline backend asked for (LARP_FG_BACKEND=streamline)");
            } else {
                tracing::info!(
                    "frame generation: defaulting to Streamline backend (System32\\nvapi64.dll + sl.interposer.dll present)"
                );
            }
        } else if generation_explicitly_off(fg_env.as_deref()) {
            tracing::info!(
                frame_generation = fg_env.as_deref().unwrap_or(""),
                "frame generation: Streamline swapchain proxy skipped in Native mode (LARP_FRAME_GENERATION=off)"
            );
        }
        on
    })
}

struct Library(windows_sys::Win32::Foundation::HMODULE);

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: this owns the reference LoadLibraryExW took.
        unsafe { windows_sys::Win32::Foundation::FreeLibrary(self.0) };
    }
}

// SAFETY: a module handle.
unsafe impl Send for Library {}
// SAFETY: as above.
unsafe impl Sync for Library {}

struct Sl {
    _library: Library,
    init: abi::SlInit,
    shutdown: Option<abi::SlShutdown>,
    free_resources: Option<abi::SlFreeResources>,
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
/// Set once shutdown begins so concurrent `GetState`, tagging, and enable calls stop cleanly.
static SHUTDOWN: AtomicBool = AtomicBool::new(false);
/// Ensures `slShutdown()` runs at most once.
static SHUTDOWN_DONE: AtomicBool = AtomicBool::new(false);

#[derive(Default)]
struct Functions {
    dlssg_set_options: Option<abi::SlDlssgSetOptions>,
    dlssg_get_state: Option<abi::SlDlssgGetState>,
    reflex_set_options: Option<abi::SlReflexSetOptions>,
    reflex_sleep: Option<abi::SlReflexSleep>,
    reflex_get_state: Option<abi::SlReflexGetState>,
    pcl_set_marker: Option<abi::SlPclSetMarker>,
}

/// Owned `sl::ReflexState` buffer guarded exclusively by `REFLEX_STATE_GATE.write()`;
/// its `BaseStructure.next` pointer is always null.
struct ReflexStateBuf(Box<abi::ReflexState>);
// SAFETY: accessed exclusively under `REFLEX_STATE_GATE` write lock with null `next`.
unsafe impl Send for ReflexStateBuf {}
// SAFETY: accessed exclusively under `REFLEX_STATE_GATE` write lock with null `next`.
unsafe impl Sync for ReflexStateBuf {}

/// Serializes `slReflexGetState` (exclusive write lock) against `slReflexSleep`,
/// `slReflexSetOptions`, and `slPCLSetMarker` (shared read locks), while `REFLEX_DIRECT`
/// serializes Sleep/SetOptions without blocking PCL markers (`02-larpcity 330871d2` `#6897`).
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
/// slInit said DLSS-G and Reflex are supported on this adapter.
static SUPPORTED: AtomicBool = AtomicBool::new(false);
/// The device was handed over and the functions found.
static FG_READY: AtomicBool = AtomicBool::new(false);
static REFLEX_READY: AtomicBool = AtomicBool::new(false);
/// Our swap chain is Streamline's proxy.
static SWAP_CHAIN_PROXIED: AtomicBool = AtomicBool::new(false);
/// Streamline gave up after stalling without generating any frame (`LARP_SL_GIVE_UP`, `26-mandy 8c0474df7`).
static GAVE_UP: AtomicBool = AtomicBool::new(false);
/// Last independent-flip report parsed from Streamline's RSYNC log line (`45-larp-frontier ae94d13`):
/// `-1` unknown, `0` composed by desktop, `1` fullscreen independent flip.
static SL_IFLIP: AtomicI8 = AtomicI8::new(-1);
/// Why Streamline is not in, for the menu's status.
static WHY_NOT: OnceLock<String> = OnceLock::new();

struct Proxies {
    device: ID3D12Device,
    queue: Option<ID3D12CommandQueue>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Proxies {}
// SAFETY: as above.
unsafe impl Sync for Proxies {}

static PROXIES: OnceLock<Proxies> = OnceLock::new();

/// Frame generation through Streamline can run: device and swap chain are
/// its proxies, and Streamline has not given up to larp's own path.
#[inline(always)]
pub(crate) fn live() -> bool {
    FG_READY.load(Acquire) && SWAP_CHAIN_PROXIED.load(Acquire) && !GAVE_UP.load(Acquire)
}

/// Whether Streamline gave way to larp's own NGX/FSR frame-generation path (`LARP_SL_GIVE_UP`).
#[allow(dead_code)]
pub(crate) fn gave_way() -> bool {
    GAVE_UP.load(Acquire)
}

/// Independent-flip state parsed from Streamline's RSYNC log line (`45-larp-frontier ae94d13`).
pub fn independent_flip() -> Option<bool> {
    match SL_IFLIP.load(Relaxed) {
        1 => Some(true),
        0 => Some(false),
        _ => None,
    }
}

fn backend_explicit_other(raw: Option<&str>) -> bool {
    raw.map(|v| v.trim().to_ascii_lowercase())
        .is_some_and(|v| !v.is_empty() && v != "streamline" && v != "sl")
}

/// Whether Streamline should be loaded at startup: always if explicitly named via
/// `LARP_FG_BACKEND=streamline`, otherwise only if FG is requested at start.
pub(crate) fn should_load_at_start(explicit_backend: bool, asked_count: u32) -> bool {
    explicit_backend || asked_count != 0
}

/// Whether a mute/stalled Streamline gives way to larp's own NGX/FSR path (`LARP_SL_GIVE_UP`, default ON unless `0`).
fn give_up_allowed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_SL_GIVE_UP")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

#[cfg(test)]
fn parse_rsync_iflip(text: &str) -> Option<bool> {
    crate::overlay::perf::parse_streamline_iflip_line(text)
}

/// The device was handed to Streamline for frame generation (its swap chain
/// is made through it when the presenter is made).
#[inline(always)]
pub(crate) fn ready() -> bool {
    FG_READY.load(Acquire)
}

/// Reflex goes through Streamline ([`crate::reflex`]).
pub(crate) fn reflex_ready() -> bool {
    REFLEX_READY.load(Acquire)
}

/// Whether DLSS-G reports VSync support on this adapter (`DlssgState::is_vsync_support_available`).
static VSYNC_SUPPORTED: AtomicBool = AtomicBool::new(false);

/// Whether Streamline DLSS-G reports VSync support on this adapter.
#[allow(dead_code)]
pub(crate) fn vsync_supported() -> bool {
    VSYNC_SUPPORTED.load(Relaxed)
}

/// Actual back-buffer count of the active Streamline proxy swap chain (`0` when not proxied).
static PROXIED_BACK_BUFFERS: AtomicU32 = AtomicU32::new(0);
/// Set once when FG turns on against a 3-buffer resting Streamline swap chain so the
/// host presenter can drop back to 2 buffers (RTX 50 flip metering).
static FG_DROP_NEEDED: AtomicBool = AtomicBool::new(false);
static FG_DROP_COUNT: AtomicU64 = AtomicU64::new(0);

fn buffers_for(swap_said: Option<&str>, fg_on: bool) -> u32 {
    if fg_on {
        return 2;
    }
    swap_said
        .and_then(|v| v.trim().parse::<i64>().ok())
        .map_or(3, |n| n.clamp(2, 4) as u32)
}

#[cfg(test)]
fn swapchain_needs_fg_drop(current_count: u32, fg_on: bool) -> bool {
    fg_on && current_count > 2
}

/// True when Streamline is currently proxying a `>2`-buffer resting swap chain
/// and FG has been requested (host presenter may recreate with `2` buffers).
#[allow(dead_code)]
pub(crate) fn needs_fg_buffer_drop() -> bool {
    FG_DROP_NEEDED.load(Acquire)
}

fn swap_buffers_env() -> Option<String> {
    ["LARP_SWAP_BUFFERS", "LARP_SWAPCHAIN_BUFFERS"]
        .into_iter()
        .find_map(|name| std::env::var(name).ok())
}

const fn buffers_for_fg() -> u32 {
    2
}

fn buffers_resting() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| buffers_for(swap_buffers_env().as_deref(), false))
}

fn fg_active_for_buffers() -> bool {
    crate::dlssfg::asked_count() > 0 || generating() != 0
}

fn options_buffers_for_switch(actual_proxied: u32, fg_on: bool) -> (u32, bool) {
    let target = if fg_on { buffers_for_fg() } else { buffers_resting() };
    let drop_needed = actual_proxied != 0 && fg_on && actual_proxied > target;
    let passed = if actual_proxied != 0 { actual_proxied } else { target };
    (passed, drop_needed)
}

/// The back buffers of a swap chain Streamline owns: `3` while FG is off to
/// eliminate present-queue stalls (`NS3-9.1` / `20-tequila 3419dd96`), dropping
/// to `2` when FG is active to preserve RTX 50 hardware flip metering.
pub(crate) fn buffers() -> u32 {
    if fg_active_for_buffers() {
        buffers_for_fg()
    } else {
        buffers_resting()
    }
}

/// The folder Streamline is loaded from: `LARP_STREAMLINE_DIR`, else the
/// first of the usual places that holds the interposer.
pub fn dir() -> Option<PathBuf> {
    if let Some(v) = std::env::var_os("LARP_STREAMLINE_DIR").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(v));
    }
    let mut candidates = Vec::new();
    if let Some(exe_dir) = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)) {
        candidates.push(exe_dir.join("streamline"));
        candidates.push(exe_dir.join("streamline").join("bin").join("x64"));
        candidates.push(exe_dir.join("dlss"));
    }
    if let Some(dlss) = std::env::var_os("LARP_DLSS_PATH").filter(|v| !v.is_empty()) {
        candidates.push(PathBuf::from(dlss));
    }
    candidates.into_iter().find(|d| d.join(INTERPOSER).is_file())
}

/// Loads Streamline and asks for DLSS-G, Reflex and PCL; call once, before
/// the host device is made. Fails soft: logged, and the plain present stays.
pub(crate) fn init() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let raw_backend = std::env::var("LARP_FG_BACKEND").ok();
        let explicit_streamline = raw_backend
            .as_deref()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "streamline" | "sl"));
        let explicit_backend = backend_streamline();
        let asked_count = crate::dlssfg::asked_count();
        let other_backend = !explicit_backend
            && backend_explicit_other(raw_backend.as_deref());
        // Keep ButterCream's default `ngx` backend intact when `LARP_FG_BACKEND` is
        // unset or names another backend, and never preload Streamline at start merely
        // because `sl.interposer.dll` sits on disk when FG is off (`V7-A7e` `slfg.rs:326`).
        if other_backend
            || crate::dlssfg::skodar_asked()
            || crate::xefg::on()
            || !explicit_backend
            || !should_load_at_start(explicit_streamline, asked_count)
        {
            tracing::debug!(
                explicit_backend,
                explicit_streamline,
                asked_count,
                other_backend,
                "Streamline: skipping startup preload"
            );
            return;
        }
        crate::mfg_unlocker::ensure_started();
        match load_and_init() {
            Ok(()) => {}
            Err(why) => {
                tracing::warn!("Streamline frame generation (LARP_FG_BACKEND=streamline): {why}; larp's own present stays");
                let _ = WHY_NOT.set(why);
            }
        }
    });
}

/// Loads `dlssg-to-fsr3` / `OptiScaler` before `sl.interposer.dll` when opted
/// in via `LARP_FG_UNLOCKER=1`, allowing RTX 20/30-series GPUs to run DLSS
/// Frame Generation through the unlocker shim.
fn load_fg_unlocker(streamline_dir: &Path) {
    use windows_sys::Win32::System::LibraryLoader::LoadLibraryW;
    if !std::env::var_os("LARP_FG_UNLOCKER").is_some_and(|v| v == "1") {
        return;
    }
    let mut folders = Vec::new();
    if let Some(custom) = std::env::var_os("LARP_FG_UNLOCKER_PATH").filter(|p| !p.is_empty()) {
        let p = PathBuf::from(custom);
        if p.is_file() {
            let w = wide(&p);
            // SAFETY: terminated full path to the configured unlocker DLL.
            let module = unsafe { LoadLibraryW(w.as_ptr()) };
            if !module.is_null() {
                tracing::info!(path = %p.display(), "Streamline: loaded FG unlocker");
            } else {
                tracing::warn!(
                    path = %p.display(),
                    error = %std::io::Error::last_os_error(),
                    "Streamline: FG unlocker failed to load"
                );
            }
            return;
        }
        folders.push(p);
    }
    if let Some(exe_dir) = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)) {
        folders.push(exe_dir.clone());
        folders.push(exe_dir.join("streamline").join("unlocker"));
    }
    if let Some(parent) = streamline_dir.parent().and_then(|p| p.parent()) {
        folders.push(parent.join("unlocker"));
    }
    folders.push(streamline_dir.join("unlocker"));
    folders.push(streamline_dir.to_path_buf());

    for dir in folders {
        for dll in ["dlssg_to_fsr3_amd_is_better.dll", "OptiScaler.dll"] {
            let candidate = dir.join(dll);
            if !candidate.is_file() {
                continue;
            }
            let w = wide(&candidate);
            // SAFETY: terminated full path to an unlocker DLL.
            let module = unsafe { LoadLibraryW(w.as_ptr()) };
            if !module.is_null() {
                tracing::info!(path = %candidate.display(), "Streamline: loaded FG unlocker");
                return;
            }
            tracing::warn!(
                path = %candidate.display(),
                error = %std::io::Error::last_os_error(),
                "Streamline: FG unlocker failed to load"
            );
        }
    }
    tracing::warn!(
        "Streamline: LARP_FG_UNLOCKER=1 set but no dlssg_to_fsr3_amd_is_better.dll or OptiScaler.dll was found"
    );
}

fn parse_streamline_quiet(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

/// `V7-A7b`: `STREAMLINE_QUIET=1` suppresses non-error Streamline log callbacks when
/// `LARP_STREAMLINE_LOG` is unset.
pub(crate) fn streamline_quiet() -> bool {
    static QUIET: OnceLock<bool> = OnceLock::new();
    *QUIET.get_or_init(|| parse_streamline_quiet(std::env::var("STREAMLINE_QUIET").ok().as_deref()))
}

fn load_and_init() -> Result<(), String> {
    let dir = dir().ok_or_else(|| {
        format!("no {INTERPOSER} found (LARP_STREAMLINE_DIR, <exe>\\streamline, <exe>\\dlss)")
    })?;
    load_fg_unlocker(&dir);
    let path = std::path::absolute(dir.join(INTERPOSER)).map_err(|e| e.to_string())?;
    if !path.is_file() {
        return Err(format!("no {INTERPOSER} in {}", dir.display()));
    }
    let unlocker = std::env::var_os("LARP_FG_UNLOCKER").is_some_and(|v| v == "1");
    if unlocker || std::env::var("LARP_STREAMLINE_VERIFY").is_ok_and(|v| v.trim() == "0") {
        tracing::warn!(
            "Streamline: the interposer's signature is not checked ({})",
            if unlocker { "LARP_FG_UNLOCKER=1" } else { "LARP_STREAMLINE_VERIFY=0" }
        );
    } else {
        verify_signature(&path)?;
    }
    let loaded = load(&path)?;
    let _ = SL.set(loaded);
    let sl = SL.get().ok_or("Streamline was loaded twice")?;
    let dir_wide = wide(&dir);
    let dlss_wide = std::env::var_os("LARP_DLSS_PATH")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .filter(|p| p != &dir)
        .map(|p| wide(&p));
    let mut paths = Vec::with_capacity(2);
    paths.push(dir_wide.as_ptr());
    if let Some(ref w) = dlss_wide {
        paths.push(w.as_ptr());
    }
    let log_dir = std::env::var_os("LARP_STREAMLINE_LOG").filter(|v| !v.is_empty() && v != "0").map(PathBuf::from);
    let log_wide = log_dir.as_deref().map(wide);
    let features = [abi::FEATURE_DLSS_G, abi::FEATURE_REFLEX, abi::FEATURE_PCL];
    let preferences = abi::Preferences {
        base: abi::BaseStructure::new(abi::PREFERENCES, 1),
        show_console: false,
        log_level: if log_dir.is_some() {
            abi::LOG_VERBOSE
        } else if streamline_quiet() {
            0
        } else {
            abi::LOG_DEFAULT
        },
        paths_to_plugins: paths.as_ptr(),
        num_paths_to_plugins: paths.len() as u32,
        path_to_logs_and_data: log_wide.as_ref().map_or(std::ptr::null(), |w| w.as_ptr()),
        allocate_callback: std::ptr::null(),
        release_callback: std::ptr::null(),
        log_message_callback: Some(log_message),
        // No downloads (OTA): only what is in the folder runs.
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
    if code != 0 {
        return Err(format!("slInit failed: {} ({code})", abi::result_name(code)));
    }
    let adapter = default_adapter();
    let luid = adapter.as_ref().map(|a| a.1);
    let mut last_hint = "";
    let mut supported = |feature: u32, name: &str| -> bool {
        let Some(luid) = luid else { return false };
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
            tracing::info!(requirements = needs, "Streamline: {name} is supported on this GPU");
            true
        } else {
            if feature == abi::FEATURE_DLSS_G {
                LAST_REFUSAL_CODE.store(code, Relaxed);
            }
            let hint = unsupported_hint(code, Some(luid));
            if !hint.is_empty() {
                last_hint = hint;
            }
            tracing::warn!(
                requirements = needs,
                "Streamline: {name} is not supported here: {} ({code}){hint}",
                abi::result_name(code)
            );
            false
        }
    };
    let framegen = supported(abi::FEATURE_DLSS_G, "DLSS Frame Generation");
    let reflex = supported(abi::FEATURE_REFLEX, "Reflex");
    tracing::info!(
        library = %path.display(),
        adapter = adapter.as_ref().map_or("?", |a| a.0.as_str()),
        framegen,
        reflex,
        "Streamline loaded (manual hooking, no downloads)"
    );
    if !(framegen && reflex) {
        return Err(format!(
            "DLSS Frame Generation or Reflex is not supported on this adapter{last_hint} (see above)"
        ));
    }
    SUPPORTED.store(true, Release);
    Ok(())
}

fn requirements(sl: &Sl, feature: u32) -> String {
    // SAFETY: plain data; pointers null, counts zero.
    let mut r: abi::FeatureRequirements = unsafe { std::mem::zeroed() };
    r.base = abi::BaseStructure::new(abi::FEATURE_REQUIREMENTS, 2);
    // SAFETY: a structure to fill.
    if unsafe { (sl.get_feature_requirements)(feature, &mut r) } != 0 {
        return "?".into();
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

#[derive(Clone, Debug, PartialEq)]
struct Adapter {
    name: String,
    luid: LUID,
    flags: u32,
}

impl From<DXGI_ADAPTER_DESC1> for Adapter {
    fn from(desc: DXGI_ADAPTER_DESC1) -> Self {
        let len = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        Adapter { name: String::from_utf16_lossy(&desc.Description[..len]), luid: desc.AdapterLuid, flags: desc.Flags }
    }
}

static ASKED_ADAPTER: OnceLock<LUID> = OnceLock::new();

fn warn_if_device_adapter_differs(device: LUID) {
    if let Some(asked) = ASKED_ADAPTER.get().filter(|asked| **asked != device) {
        tracing::warn!(?asked, ?device, "Streamline was asked about another adapter than the host device's");
    }
}

fn host_adapter(by_performance: Vec<Adapter>, by_output: impl FnOnce() -> Vec<Adapter>) -> Option<Adapter> {
    by_performance
        .into_iter()
        .find(|a| a.flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0)
        .or_else(|| by_output().into_iter().next())
}

fn adapters_by_performance() -> Vec<Adapter> {
    // SAFETY: plain DXGI 1.6 factory and adapter enumeration.
    let Ok(factory) = (unsafe { CreateDXGIFactory2::<IDXGIFactory6>(DXGI_CREATE_FACTORY_FLAGS(0)) }) else {
        return Vec::new();
    };
    (0..)
        .map_while(|i| {
            // SAFETY: live factory, ascending index terminated on `DXGI_ERROR_NOT_FOUND`.
            unsafe { factory.EnumAdapterByGpuPreference::<IDXGIAdapter1>(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE) }.ok()
        })
        // SAFETY: live adapter.
        .filter_map(|a| unsafe { a.GetDesc1() }.ok())
        .map(Adapter::from)
        .collect()
}

fn adapters_by_output() -> Vec<Adapter> {
    // SAFETY: plain DXGI 1.1 factory and adapter enumeration.
    let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }) else {
        return Vec::new();
    };
    (0..)
        // SAFETY: live factory.
        .map_while(|i| unsafe { factory.EnumAdapters1(i) }.ok())
        // SAFETY: live adapter.
        .filter_map(|a| unsafe { a.GetDesc1() }.ok())
        .map(Adapter::from)
        .collect()
}

fn unsupported_hint(code: i32, adapter: Option<LUID>) -> &'static str {
    match (code, adapter) {
        (abi::RESULT_OS_DISABLED_HWS, Some(luid)) => crate::hags::Hags::of(luid).disabled_hint(),
        (abi::RESULT_OS_DISABLED_HWS, None) => crate::hags::Hags::Off.disabled_hint(),
        (abi::RESULT_DRIVER_OUT_OF_DATE, _) => " (update the NVIDIA driver)",
        _ => "",
    }
}

fn default_adapter() -> Option<(String, LUID)> {
    let chosen = crate::host::chosen_adapter()
        .or_else(|| host_adapter(adapters_by_performance(), adapters_by_output).map(|a| (a.name, a.luid)))?;
    let _ = ASKED_ADAPTER.set(chosen.1);
    Some(chosen)
}

/// Log substring emitted when Streamline waited ~500 ms on a GPU fence and timed out
/// (`09-darner d4cd2044`).
const GPU_FENCE_TIMEOUT_LOG: &str = "Wait on gpu fence timed out";

/// Sliding-window detector for repeated Streamline GPU-fence stalls (`09-darner d4cd2044`):
/// trips after `5` distinct stalls (spaced `>= 1 s` apart) within a `60 s` window.
#[derive(Default)]
struct StallWindow(VecDeque<Instant>);

impl StallWindow {
    const MAX_STALLS: usize = 5;
    const WINDOW: Duration = Duration::from_secs(60);
    const MIN_GAP: Duration = Duration::from_secs(1);

    fn record(&mut self, now: Instant) {
        if self.0.back().is_none_or(|last| now.saturating_duration_since(*last) >= Self::MIN_GAP) {
            self.0.push_back(now);
        }
        while self.0.len() > Self::MAX_STALLS {
            self.0.pop_front();
        }
    }

    /// `WL-A06` (`[CLEAN-ROOM]`): exclude unfocused (`!in_foreground`) frames from SL failure strikes.
    fn record_if(&mut self, now: Instant, in_foreground: bool) {
        if in_foreground {
            self.record(now);
        }
    }

    fn tripped(&self) -> bool {
        self.0.len() >= Self::MAX_STALLS
            && self
                .0
                .back()
                .zip(self.0.front())
                .is_some_and(|(last, first)| last.saturating_duration_since(*first) <= Self::WINDOW)
    }
}

static STALLS: Mutex<StallWindow> = Mutex::new(StallWindow(VecDeque::new()));

fn too_many_stalls() -> bool {
    give_up_allowed() && STALLS.lock().unwrap_or_else(|e| e.into_inner()).tripped()
}

unsafe extern "C" fn log_message(kind: u32, message: *const c_char) {
    if message.is_null() {
        return;
    }
    // SAFETY: a NUL-terminated message for the call.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    let text = text.trim_end();
    // (Every plugin in the folder that was not asked for says so.)
    if text.contains("since it is was not requested by the host") {
        return;
    }
    if text.contains(GPU_FENCE_TIMEOUT_LOG) {
        let in_foreground = process_has_foreground();
        STALLS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .record_if(Instant::now(), in_foreground);
    }
    // Streamline's RSYNC log reports whether frames reach the display via Independent Flip (`45-larp-frontier ae94d13`).
    if let Some(iflip) = crate::overlay::perf::parse_streamline_iflip_line(&text) {
        SL_IFLIP.store(i8::from(iflip), Relaxed);
        crate::overlay::perf::flip_from_streamline(iflip);
    }
    if crate::host::on_wine() && text.contains("setDynamicMFGParams failed") {
        static SAID_WINE_MFG: std::sync::Once = std::sync::Once::new();
        SAID_WINE_MFG.call_once(|| {
            tracing::warn!(target: "streamline", "Wine/vkd3d-proton dynamic MFG log noise suppressed: {text}");
        });
        return;
    }
    let quiet = streamline_quiet() && std::env::var_os("LARP_STREAMLINE_LOG").is_none_or(|v| v.is_empty() || v == "0");
    match kind {
        abi::LOG_ERROR => {
            if streamline_log_allowed(kind, &text) {
                tracing::error!(target: "streamline", "{text}");
            }
        }
        abi::LOG_WARN if !quiet => {
            // Per-key bound (`C-13`): one noisy Streamline warning cannot silence others.
            if streamline_log_allowed(kind, &text) {
                tracing::warn!(target: "streamline", "{text}");
            }
        }
        _ if !quiet => tracing::debug!(target: "streamline", "{text}"),
        _ => {}
    }
}

fn should_log_streamline_key(counts: &mut crate::host::FastMap<u64, u64>, key: u64) -> bool {
    let n = if let Some(entry) = counts.get_mut(&key) {
        let prev = *entry;
        *entry = prev.saturating_add(1);
        prev
    } else if counts.len() < 64 {
        counts.insert(key, 1);
        0
    } else {
        // Bounded 64-key map (`C-13`): fall back to bucket 0 once saturated.
        let entry = counts.entry(0).or_insert(0);
        let prev = *entry;
        *entry = prev.saturating_add(1);
        prev
    };
    n < 200 || n.is_multiple_of(1000)
}

fn streamline_log_allowed(kind: u32, text: &str) -> bool {
    static COUNTS: std::sync::OnceLock<Mutex<crate::host::FastMap<u64, u64>>> = std::sync::OnceLock::new();
    let mut hash = u64::from(kind) ^ 0xcbf2_9ce4_8422_2325;
    for b in text.bytes().take(64) {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let mut map = COUNTS
        .get_or_init(|| Mutex::new(crate::host::FastMap::default()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    should_log_streamline_key(&mut map, hash)
}

fn wide(path: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    path.as_os_str().encode_wide().chain([0]).collect()
}

/// The interposer is NVIDIA's, by its Authenticode signature.
pub(crate) fn verify_signature(path: &Path) -> Result<(), String> {
    use windows_sys::Win32::Security::WinTrust::*;
    let file = wide(path);
    let mut info = WINTRUST_FILE_INFO {
        cbStruct: size_of::<WINTRUST_FILE_INFO>() as u32,
        pcwszFilePath: file.as_ptr(),
        hFile: std::ptr::null_mut(),
        pgKnownSubject: std::ptr::null_mut(),
    };
    let mut data = WINTRUST_DATA {
        cbStruct: size_of::<WINTRUST_DATA>() as u32,
        dwUIChoice: WTD_UI_NONE,
        fdwRevocationChecks: WTD_REVOKE_NONE,
        dwUnionChoice: WTD_CHOICE_FILE,
        Anonymous: WINTRUST_DATA_0 { pFile: &mut info },
        dwStateAction: WTD_STATEACTION_VERIFY,
        dwProvFlags: WTD_CACHE_ONLY_URL_RETRIEVAL | WTD_REVOCATION_CHECK_NONE,
        ..Default::default()
    };
    let mut action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
    // SAFETY: filled structures that live through both calls.
    let code = unsafe { WinVerifyTrust(std::ptr::null_mut(), &mut action, (&raw mut data).cast()) };
    data.dwStateAction = WTD_STATEACTION_CLOSE;
    // SAFETY: as above; closes the state the first call opened.
    unsafe { WinVerifyTrust(std::ptr::null_mut(), &mut action, (&raw mut data).cast()) };
    if code == 0 {
        Ok(())
    } else {
        Err(format!(
            "{} is not validly signed ({:#x}; LARP_STREAMLINE_VERIFY=0 skips the check)",
            path.display(),
            code as u32
        ))
    }
}

fn load(path: &Path) -> Result<Sl, String> {
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };
    let file = wide(path);
    // Its own folder and System32 only, never the current folder.
    // SAFETY: a NUL-terminated full path.
    let module =
        unsafe { LoadLibraryExW(file.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32) };
    if module.is_null() {
        return Err(format!("{INTERPOSER} did not load ({})", std::io::Error::last_os_error()));
    }
    let library = Library(module);
    let find = |name: &CStr| {
        // SAFETY: a loaded module and a NUL-terminated name.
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
    Ok(Sl {
        init: get!(c"slInit", abi::SlInit),
        shutdown: find(c"slShutdown")
            .ok()
            // SAFETY: sl_core_api.h, `slShutdown() -> sl::Result`.
            .map(|f| unsafe { std::mem::transmute::<*const c_void, abi::SlShutdown>(f) }),
        free_resources: find(c"slFreeResources")
            .ok()
            // SAFETY: sl_core_api.h, `slFreeResources(feature, const ViewportHandle&) -> sl::Result`.
            .map(|f| unsafe { std::mem::transmute::<*const c_void, abi::SlFreeResources>(f) }),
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
        _library: library,
    })
}

fn log_version(sl: &Sl, feature: u32, name: &str) {
    let mut version = abi::FeatureVersion {
        base: abi::BaseStructure::new(abi::FEATURE_VERSION, 1),
        version_sl: abi::Version::default(),
        version_ngx: abi::Version::default(),
    };
    // SAFETY: a structure to fill.
    let code = unsafe { (sl.get_feature_version)(feature, &mut version) };
    if code == 0 {
        tracing::info!(streamline = %version.version_sl, ngx = %version.version_ngx, "Streamline: {name} loaded");
    }
}

/// The host device is made: it is handed to Streamline, and the direct
/// queue is made through Streamline's device proxy. The native queue behind
/// that proxy is returned for the host's own submissions (the swap chain is
/// made on the proxy, [`swap_chain_factory`]); `None`: the host makes its
/// queue as before.
pub(crate) fn device_made(device: &ID3D12Device) -> Option<ID3D12CommandQueue> {
    if !SUPPORTED.load(Acquire) {
        return None;
    }
    // SAFETY: live D3D12 device.
    let luid = unsafe { device.GetAdapterLuid() };
    warn_if_device_adapter_differs(luid);
    crate::mfg_unlock::set_device_adapter(luid);
    let sl = SL.get()?;
    crate::mfg_unlock::before_streamline_start();
    // SAFETY: the native device.
    let code = unsafe { (sl.set_d3d_device)(device.as_raw()) };
    if code != 0 {
        tracing::warn!("Streamline: slSetD3DDevice failed: {} ({code}); frame generation through it stays off", abi::result_name(code));
        return None;
    }
    crate::mfg_unlock::after_streamline_start();
    let function = |feature: u32, name: &CStr| -> Option<*mut c_void> {
        let mut f = std::ptr::null_mut();
        // SAFETY: a NUL-terminated name and an out pointer.
        let code = unsafe { (sl.get_feature_function)(feature, name.as_ptr(), &mut f) };
        if code != 0 || f.is_null() {
            tracing::warn!("Streamline: no {} ({}, {code})", name.to_string_lossy(), abi::result_name(code));
            return None;
        }
        Some(f)
    };
    macro_rules! f {
        ($feature:expr, $name:literal, $t:ty) => {
            // SAFETY: the function of that name has the header's signature.
            function($feature, $name).map(|f| unsafe { std::mem::transmute::<*mut c_void, $t>(f) })
        };
    }
    let functions = Functions {
        dlssg_set_options: f!(abi::FEATURE_DLSS_G, c"slDLSSGSetOptions", abi::SlDlssgSetOptions),
        dlssg_get_state: f!(abi::FEATURE_DLSS_G, c"slDLSSGGetState", abi::SlDlssgGetState),
        reflex_set_options: f!(abi::FEATURE_REFLEX, c"slReflexSetOptions", abi::SlReflexSetOptions),
        reflex_sleep: f!(abi::FEATURE_REFLEX, c"slReflexSleep", abi::SlReflexSleep),
        reflex_get_state: f!(abi::FEATURE_REFLEX, c"slReflexGetState", abi::SlReflexGetState),
        pcl_set_marker: f!(abi::FEATURE_PCL, c"slPCLSetMarker", abi::SlPclSetMarker),
    };
    log_version(sl, abi::FEATURE_DLSS_G, "DLSS Frame Generation");
    log_version(sl, abi::FEATURE_REFLEX, "Reflex");
    let reflex = functions.reflex_set_options.is_some() && functions.reflex_sleep.is_some() && functions.pcl_set_marker.is_some();
    let have = reflex && functions.dlssg_set_options.is_some() && functions.dlssg_get_state.is_some();
    let _ = FUNCTIONS.set(functions);
    REFLEX_READY.store(reflex, Release);
    let (fg_ok, queue) = if have {
        match proxied_queue(sl, device) {
            Some(q) => (true, q),
            None => (false, None),
        }
    } else {
        (false, None)
    };
    FG_READY.store(fg_ok, Release);
    if !fg_ok {
        tracing::warn!("Streamline: DLSS Frame Generation stays off: the device hand-over did not complete");
    }
    queue
}

/// Returns `Some(Some(native_graphics_queue))` in normal mode, `Some(None)` when
/// `LARP_PRESENT_QUEUE=1` is active (the present queue will be created through the
/// proxy device later while the main graphics queue stays native), or `None` on failure.
fn proxied_queue(sl: &Sl, device: &ID3D12Device) -> Option<Option<ID3D12CommandQueue>> {
    let mut raw = device.as_raw();
    // SAFETY: an owned reference of ours; on success `raw` is a new proxy
    // that holds its own reference to the device.
    let code = unsafe { (sl.upgrade_interface)(&mut raw) };
    if code != 0 || raw.is_null() || raw == device.as_raw() {
        tracing::warn!("Streamline: the device was not upgraded: {} ({code})", abi::result_name(code));
        return None;
    }
    // SAFETY: the proxy's one reference, now ours.
    let proxy_device = unsafe { ID3D12Device::from_raw(raw) };
    if crate::host::presentq::present_live() {
        tracing::info!(
            "Streamline: device upgraded; deferring proxied queue creation to LARP_PRESENT_QUEUE=1"
        );
        let _ = PROXIES.set(Proxies { device: proxy_device, queue: None });
        return Some(None);
    }
    let desc = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() };
    // SAFETY: plain queue creation through the proxy.
    let proxy_queue: ID3D12CommandQueue = match unsafe { proxy_device.CreateCommandQueue(&desc) } {
        Ok(q) => q,
        Err(e) => {
            tracing::warn!(error = %e, "Streamline: no queue from the device proxy");
            return None;
        }
    };
    let mut native = std::ptr::null_mut();
    // SAFETY: a proxy queue; the native one comes back with a reference.
    let code = unsafe { (sl.get_native_interface)(proxy_queue.as_raw(), &mut native) };
    if code != 0 || native.is_null() {
        tracing::warn!("Streamline: no native queue behind the proxy: {} ({code})", abi::result_name(code));
        return None;
    }
    // SAFETY: the reference slGetNativeInterface added.
    let native = unsafe { ID3D12CommandQueue::from_raw(native) };
    tracing::info!("Streamline: the direct queue was made through the device proxy (frame generation)");
    let _ = PROXIES.set(Proxies { device: proxy_device, queue: Some(proxy_queue) });
    Some(Some(native))
}

/// For `LARP_PRESENT_QUEUE=1`: creates a Streamline-proxied direct command queue
/// for the swap chain and returns `(proxy_queue, native_queue)` so `presentq` can
/// wait/signal on `native_queue` while DXGI/Streamline owns `proxy_queue`.
pub(crate) fn create_present_queue() -> Option<(ID3D12CommandQueue, ID3D12CommandQueue)> {
    if !FG_READY.load(Acquire) {
        return None;
    }
    let sl = SL.get()?;
    let proxies = PROXIES.get()?;
    let desc = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() };
    // SAFETY: plain queue creation through Streamline's device proxy.
    let proxy_queue: ID3D12CommandQueue = match unsafe { proxies.device.CreateCommandQueue(&desc) } {
        Ok(q) => q,
        Err(e) => {
            tracing::warn!(error = %e, "Streamline: present queue creation through proxy device failed");
            return None;
        }
    };
    let mut native = std::ptr::null_mut();
    // SAFETY: query native queue behind Streamline's proxy queue.
    let code = unsafe { (sl.get_native_interface)(proxy_queue.as_raw(), &mut native) };
    if code != 0 || native.is_null() {
        tracing::warn!("Streamline: no native queue behind proxied present queue: {} ({code})", abi::result_name(code));
        return None;
    }
    // SAFETY: owns the reference returned by `slGetNativeInterface`.
    let native = unsafe { ID3D12CommandQueue::from_raw(native) };
    Some((proxy_queue, native))
}

/// Streamline's proxy of `factory` and the direct queue (or `present_queue` override
/// from `LARP_PRESENT_QUEUE=1`), for the swap chain; `None` where Streamline FG is not ready.
pub(crate) fn swap_chain_factory(
    factory: &IDXGIFactory2,
    present_queue: Option<ID3D12CommandQueue>,
) -> Option<(IDXGIFactory2, ID3D12CommandQueue)> {
    if !FG_READY.load(Acquire) {
        return None;
    }
    let sl = SL.get()?;
    let queue = present_queue.or_else(|| PROXIES.get()?.queue.clone())?;
    let mut raw = factory.as_raw();
    // SAFETY: as for the device: a new proxy with its own reference.
    let code = unsafe { (sl.upgrade_interface)(&mut raw) };
    if code != 0 || raw.is_null() || raw == factory.as_raw() {
        tracing::warn!("Streamline: the DXGI factory was not upgraded: {} ({code})", abi::result_name(code));
        FG_READY.store(false, Release);
        return None;
    }
    // SAFETY: the proxy's reference, now ours.
    Some((unsafe { IDXGIFactory2::from_raw(raw) }, queue))
}

pub(crate) fn swap_chain_made(proxied: bool, error: Option<&windows::core::Error>) {
    reset_input_off_trim();
    SWAP_CHAIN_PROXIED.store(proxied, Release);
    if proxied {
        let count = buffers();
        PROXIED_BACK_BUFFERS.store(count, Release);
        if count <= buffers_for_fg() {
            FG_DROP_NEEDED.store(false, Release);
        }
        tracing::info!(
            buffers = count,
            fg_active = fg_active_for_buffers(),
            "Streamline: our swap chain is Streamline's proxy; DLSS Frame Generation runs on its presents"
        );
    } else {
        PROXIED_BACK_BUFFERS.store(0, Release);
        FG_DROP_NEEDED.store(false, Release);
        FG_READY.store(false, Release);
        tracing::warn!(
            error = error.map(|e| e.to_string()).unwrap_or_default(),
            "Streamline: the swap chain could not be made through the proxy; made as before, frame generation off"
        );
    }
}

/// Token cache for Streamline's recycled token ring (`02-larpcity #374`,
/// GPL-3.0-or-later): interleaved markers across adjacent frames reuse the
/// frame's existing token instead of advancing the ring multiple times.
const TOKEN_SLOTS: usize = 8;

struct TokenCache {
    slots: [(u32, usize); TOKEN_SLOTS],
    next: usize,
}

impl TokenCache {
    const fn new() -> Self {
        Self { slots: [(0, 0); TOKEN_SLOTS], next: 0 }
    }

    fn clear(&mut self) {
        *self = Self::new();
    }

    fn get_or_fetch(
        &mut self,
        index: u32,
        fetch: impl FnOnce() -> Option<*mut abi::FrameToken>,
    ) -> Option<*mut abi::FrameToken> {
        if let Some(&(_, ptr)) = self.slots.iter().find(|&&(id, ptr)| id == index && ptr != 0) {
            return Some(ptr as *mut abi::FrameToken);
        }
        let token = fetch()?;
        let ptr = token as usize;
        // A recycled pointer now names this index alone.
        if let Some(slot) = self.slots.iter_mut().find(|(_, cached)| *cached == ptr) {
            *slot = (index, ptr);
        } else {
            self.slots[self.next] = (index, ptr);
            self.next = (self.next + 1) % TOKEN_SLOTS;
        }
        Some(token)
    }
}

static TOKENS: Mutex<TokenCache> = Mutex::new(TokenCache::new());

fn clear_token_cache() {
    TOKENS.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

fn frame_token(sl: &Sl, index: u32) -> Option<*mut abi::FrameToken> {
    TOKENS.lock().unwrap_or_else(|e| e.into_inner()).get_or_fetch(index, || {
        let mut token = std::ptr::null_mut();
        // SAFETY: both the out pointer and the frame index live through the call.
        let code = unsafe { (sl.get_new_frame_token)(&mut token, &index) };
        (code == 0 && !token.is_null()).then_some(token)
    })
}

/// Frame numbers given to Streamline are 32-bit and never 0.
fn index(frame: u64) -> u32 {
    (frame as u32).max(1)
}

// Reflex through Streamline, for `crate::reflex` (same frame numbers, same
// marker kinds: SL's PCL markers are NVAPI's).

/// `slReflexSetOptions`: 0 off, 1 low latency, 2 with boost. The SL result.
pub(crate) fn reflex_set(mode: u32, frame_limit_us: u32) -> i32 {
    let Some(set) = FUNCTIONS.get().and_then(|f| f.reflex_set_options) else { return -1 };
    let options = abi::ReflexOptions {
        base: abi::BaseStructure::new(abi::REFLEX_OPTIONS, 1),
        mode,
        frame_limit_us,
        use_markers_to_optimize: true,
        virtual_key: 0,
        id_thread: 0,
    };
    with_reflex_direct(|| {
        // SAFETY: filled options, serialized against `slReflexGetState`.
        unsafe { set(&options) }
    })
}

/// Non-blocking sample of Streamline's `slReflexGetState` latency ring (`02-larpcity #6897`).
pub(crate) fn reflex_latency_reports() -> Option<Vec<crate::reflex::FrameTiming>> {
    let get = FUNCTIONS.get()?.reflex_get_state?;
    let mut slot = match REFLEX_STATE_GATE.try_write() {
        Ok(g) => g,
        Err(TryLockError::WouldBlock) => return None,
        Err(TryLockError::Poisoned(e)) => e.into_inner(),
    };
    let state = &mut slot
        .get_or_insert_with(|| ReflexStateBuf(Box::new(abi::ReflexState::default())))
        .0;
    **state = abi::ReflexState::default();
    // SAFETY: exclusive write lock over an initialized `ReflexState` v2 buffer.
    let code = unsafe { get(&mut **state) };
    (code == abi::RESULT_OK && state.latency_report_available)
        .then(|| state.frame_report.iter().map(crate::reflex::FrameTiming::from_sl_report).collect())
}

/// `slReflexSleep` for frame `frame`.
pub(crate) fn reflex_sleep(frame: u64) -> i32 {
    let (Some(sl), Some(sleep)) = (SL.get(), FUNCTIONS.get().and_then(|f| f.reflex_sleep)) else { return -1 };
    let Some(token) = frame_token(sl, index(frame)) else { return -1 };
    with_reflex_direct(|| {
        // SAFETY: a live frame token, serialized against `slReflexGetState`.
        unsafe { sleep(token) }
    })
}

/// `slPCLSetMarker` of `kind` (NVAPI's numbering) for frame `frame`.
pub(crate) fn pcl_marker(frame: u64, kind: u32) -> i32 {
    let (Some(sl), Some(marker)) = (SL.get(), FUNCTIONS.get().and_then(|f| f.pcl_set_marker)) else { return -1 };
    let Some(token) = frame_token(sl, index(frame)) else { return -1 };
    with_pcl_marker(|| {
        // SAFETY: a live frame token, serialized against `slReflexGetState`.
        unsafe { marker(kind, token) }
    })
}

// Frame generation at the present.

/// Tagged presents in a row before Streamline DLSS-G re-enables after a menu or
/// load (`18-larpcity-neo 97f9533c`); the very first enable of a run is immediate.
const SETTLED_RUN: u32 = 12;

#[derive(Default)]
struct OnSettle {
    tagged_run: u32,
    been_on: bool,
}

fn settled_on(settle: &mut OnSettle, tagged: bool, on_now: bool) -> bool {
    settle.tagged_run = if tagged {
        settle.tagged_run.min(SETTLED_RUN - 1) + 1
    } else {
        0
    };
    let first = !settle.been_on;
    settle.been_on |= on_now;
    if !tagged {
        return false;
    }
    if on_now || first {
        settle.been_on = true;
        return true;
    }
    settle.tagged_run >= SETTLED_RUN
}

/// Local VRAM budget threshold from which DLSS-G retains its resources while off
/// (`42-yotikz c466ffb`): below 10 GiB (e.g. 8 GB RTX 4060/5060 Ti), let them go
/// so toggling FG off does not pin VRAM over budget.
const ROOMY_VRAM: u64 = 10 << 30;

fn retain_when_off_flags() -> u32 {
    let roomy = crate::host::host()
        .and_then(|h| h.video_memory_groups())
        .is_some_and(|g| g[0][0] >= ROOMY_VRAM);
    if roomy { abi::DLSSG_RETAIN_RESOURCES_WHEN_OFF } else { 0 }
}

/// Consecutive foreground status-0 presents without a generated frame before
/// restarting DLSS-G with resources released (`02-larpcity #124`).
const STALLED_PRESENTS: u32 = 90;
/// Maximum restarts tried before waiting for a generated frame (`02-larpcity #124`).
const MOST_RESTARTS: u32 = 3;
/// Gap between presents after which DLSS-G history starts anew (`02-larpcity #124`).
const HISTORY_GAP: Duration = Duration::from_millis(100);
/// Presents with valid upscaler inputs where Streamline never turned on before giving way (`26-mandy 8c0474df7`).
const NEVER_ON_AFTER: u32 = 600;
/// Continuous unfocused duration without generated frames before giving way (`26-mandy 8c0474df7`).
const UNFOCUSED_GIVE_UP: Duration = Duration::from_secs(30);

/// Holds Streamline frame generation off immediately when another window owns
/// foreground focus, requiring two consecutive foreground presents before re-arming
/// so Alt-Tab transitions do not flicker (`W18A-7 #3`, `09-darner c63a5cb8`).
/// Retains `DLSSG_RETAIN_RESOURCES_WHEN_OFF` across normal menus/background pauses,
/// dropping it only after a prior `RESULT_WARN_OUT_OF_VRAM` warning.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct FocusGate {
    held: bool,
    returning: bool,
    pressure: bool,
}

impl FocusGate {
    fn update(&mut self, foreground: bool) -> bool {
        if !foreground {
            self.held = true;
            self.returning = false;
        } else if self.held {
            self.held = !self.returning;
            self.returning = self.held;
        }
        self.held
    }

    fn retain(&self, enabling: bool) -> bool {
        enabling || !self.held || !self.pressure
    }
}

/// Decides whether `DLSSG_RETAIN_RESOURCES_WHEN_OFF` stays set when switching
/// Streamline DLSS-G. Drops retention immediately when the user turns FG off
/// (`requested == 0`), during stall restarts (`restart == true`), on `<10 GiB`
/// GPUs (`!base_retain`), or under `RESULT_WARN_OUT_OF_VRAM` pressure, while
/// retaining resources across transient pacer-guard, menu, load, and unpressured
/// focus pauses so pause/resume transitions do not thrash feature recreation.
fn retain_resources_for_pause(
    base_retain: bool,
    enabling: bool,
    requested: u32,
    restart: bool,
    pacer_paused: bool,
    focus: &FocusGate,
) -> bool {
    if requested == 0 || restart {
        return false;
    }
    if enabling {
        return base_retain;
    }
    if pacer_paused {
        return base_retain && !focus.pressure;
    }
    base_retain && focus.retain(false)
}

#[cfg(test)]
fn retain_resources_when_off(base_retain: bool, enabling: bool, requested: u32, focus: &FocusGate) -> bool {
    retain_resources_for_pause(base_retain, enabling, requested, false, false, focus)
}

/// Stage 0 counters for Streamline DLSS-G retention vs release transitions.
static RETAIN_DROPPED: AtomicU64 = AtomicU64::new(0);
static PAUSE_RETAINED: AtomicU64 = AtomicU64::new(0);

fn focus_gate_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_FG_FOCUS_GATE")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

fn process_has_foreground() -> bool {
    use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};
    if crate::host::on_wine() {
        return true;
    }
    let mut pid = 0u32;
    // SAFETY: queries only the foreground window's owning PID into a live stack u32.
    unsafe { GetWindowThreadProcessId(GetForegroundWindow(), Some(&mut pid)) };
    pid == std::process::id()
}

/// Five seconds of continuous explicit Streamline off before trimming inactive
/// input copy sets (`W23C-4(c)`, ref `02-larpcity 781c709bb #1491`,
/// `GPL-3.0-or-later`). Gaps >= 2 s, failures, re-enables, and swap-chain
/// changes restart the idle window cleanly.
#[derive(Default)]
struct InputOffTrim {
    since_ms: Option<u64>,
    last_seen_ms: Option<u64>,
    last_trim_ms: Option<u64>,
}

impl InputOffTrim {
    fn due(&mut self, now_ms: u64, qualifying: bool) -> bool {
        if !qualifying {
            *self = Self::default();
            return false;
        }
        if self
            .last_seen_ms
            .and_then(|last| now_ms.checked_sub(last))
            .is_none_or(|gap| gap >= 2_000)
        {
            *self = Self::default();
        }
        self.last_seen_ms = Some(now_ms);
        let since = *self.since_ms.get_or_insert(now_ms);
        if now_ms.saturating_sub(since) < 5_000
            || self
                .last_trim_ms
                .is_some_and(|last| now_ms.saturating_sub(last) < 1_000)
        {
            return false;
        }
        self.last_trim_ms = Some(now_ms);
        true
    }
}

fn reset_input_off_trim() {
    if let Some(state) = STATE.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        state.input_off_trim = InputOffTrim::default();
    }
}

/// Same-resolution upscaler-context / depth-MV format fingerprint (`WL-A06`, `[CLEAN-ROOM]`):
/// detects same-res `dlss::begun()` / `forget_inputs()` generation bumps or depth/MV DXGI format
/// changes so Streamline runs one clean `DLSSG_OFF` (`flags = 0`) + calm re-arm instead of
/// feeding mismatched formats into a live DLSS-G context (which causes 2 s freezes / TDRs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct InputSignature {
    generation: u64,
    depth_format: u32,
    vectors_format: u32,
}

fn needs_clean_rearm(was_on: bool, prev: Option<InputSignature>, curr: InputSignature) -> bool {
    was_on && prev.is_some_and(|p| p != curr)
}

static SLFG_FORMAT_REARMS: AtomicU64 = AtomicU64::new(0);

#[derive(Default)]
struct State {
    /// Immediate focus pause with 2-frame foreground re-arm (`W18A-7 #3`).
    focus: FocusGate,
    /// True while Streamline holds DLSS-G allocations (active or retained across off).
    retained: bool,
    /// True after DLSS-G was enabled until `slFreeResources` retires viewport 0 (`37-legend b4a0ef21`).
    fg_resources: bool,
    /// Continuous explicit-off timer trimming inactive Streamline copy sets (`W23C-4(c)`).
    input_off_trim: InputOffTrim,
    /// Last tagged upscaler generation + depth/MV DXGI format signature (`WL-A06`).
    last_input_sig: Option<InputSignature>,
    /// Frame generation on, and the frames generated to each it was asked.
    on: bool,
    generated: u32,
    /// The most the card generates, as DLSS-G said (0 not asked yet).
    most: u32,
    /// Last DXGI_FORMAT reported to Streamline via `dlssg_set_options`.
    last_format: u32,
    /// Last back-buffer size reported to Streamline via `dlssg_set_options`.
    last_size: [u32; 2],
    /// Last `slDLSSGSetOptions` result code.
    last_set: i32,
    /// Menu/load re-enable settling window (`18-larpcity-neo 97f9533c`).
    settle: OnSettle,
    /// Render, motion-vector and output sizes of the last usable present.
    previous_sizes: Option<[[u32; 2]; 3]>,
    /// When the last present was made (for `HISTORY_GAP > 100ms` reset).
    last_present: Option<Instant>,
    /// Presents in a row counted as silently stalled by [`State::watch`].
    stalled: u32,
    /// Stall restarts attempted since a generated frame was last shown.
    restarts: u32,
    /// Next `switch()` runs one full present with `DLSSG_OFF` and `flags = 0` (`02-larpcity #124`).
    restart: bool,
    /// Queued 1-present `DLSSG_OFF` re-arm (`26-mandy`): prevents out-of-band disable races.
    rearm_pending: bool,
    /// Last present had valid upscaler inputs.
    had_inputs: bool,
    /// Consecutive presents with inputs where DLSS-G stayed off while requested (`26-mandy 8c0474df7`).
    off_presents: u32,
    /// Window lacked foreground focus at the last present.
    unfocused: bool,
    /// First present in a continuous unfocused stretch showing 1 frame.
    unfocused_since: Option<Instant>,
    /// True once Streamline has actually shown at least one generated frame in this run.
    generated_once: bool,
}

impl State {
    /// Returns the last usable present's sizes, or `None` after a `> 100 ms` gap so
    /// DLSS-G starts its temporal history anew (`02-larpcity #124`).
    fn take_previous(&mut self, now: Instant) -> Option<[[u32; 2]; 3]> {
        let last = self.last_present.replace(now);
        let late = last.is_some_and(|prev| now.saturating_duration_since(prev) > HISTORY_GAP);
        self.previous_sizes.take().filter(|_| !late)
    }

    /// Watches post-present DLSS-G status for silent stalls (`02-larpcity #124`):
    /// after `STALLED_PRESENTS` consecutive in-front status-0 single-frame presents,
    /// requests a full 1-present teardown (`flags = 0`), up to `MOST_RESTARTS` times.
    fn watch(&mut self, status: u32, shown: u32, counts: bool) -> bool {
        if shown > 1 {
            self.restarts = 0;
            self.generated_once = true;
        }
        if shown > 1 || status != 0 || !counts || !self.on {
            self.stalled = 0;
            return false;
        }
        self.stalled = self.stalled.saturating_add(1);
        if self.stalled < STALLED_PRESENTS || self.restarts >= MOST_RESTARTS {
            return false;
        }
        self.stalled = 0;
        self.restarts += 1;
        self.restart = true;
        true
    }
}

/// Counts foreground presents where inputs were present and FG was wanted yet DLSS-G stayed off
/// (`26-mandy 8c0474df7`; `WL-A06`: excludes `!in_foreground` frames from SL failure strikes).
fn never_on(state: &mut State, wanted: u32, cycle: bool, in_foreground: bool) -> bool {
    if state.on || wanted == 0 {
        state.off_presents = 0;
        return false;
    }
    if !in_foreground || !state.had_inputs || cycle {
        return false;
    }
    state.off_presents = state.off_presents.saturating_add(1);
    state.off_presents >= NEVER_ON_AFTER
}

/// Tracks continuous unfocused single-frame presents (`26-mandy 8c0474df7`).
fn out_of_sight(state: &mut State, shown: u32, focused: bool, now: Instant) -> bool {
    if shown > 1 || focused {
        state.unfocused_since = None;
        return false;
    }
    let since = *state.unfocused_since.get_or_insert(now);
    now.saturating_duration_since(since) >= UNFOCUSED_GIVE_UP
}

/// Streamline accepted the call: `eWarnOutOfVRAM` (39) is a warning, never a failure (`02-larpcity #124`).
fn accepted(code: i32) -> bool {
    code == abi::RESULT_OK || code == abi::RESULT_WARN_OUT_OF_VRAM
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static RECOVERY: Mutex<crate::dlssfg::StreamlineRecovery> = Mutex::new(crate::dlssfg::StreamlineRecovery::new());
static WATCH: Mutex<crate::fgresume::Watch> = Mutex::new(crate::fgresume::Watch::new());
static FG_PER: AtomicU32 = AtomicU32::new(1);
static FG_STATUS: AtomicU32 = AtomicU32::new(0);
static TAGGED: AtomicU64 = AtomicU64::new(0);
static UNTAGGED: AtomicU64 = AtomicU64::new(0);
static SHOWN: AtomicU64 = AtomicU64::new(0);

/// Periodic 600-present Streamline FG diagnostic tally (`03-gimzzy 6a1c900`).
#[derive(Clone, Copy)]
enum PresentWhy {
    Generating,
    NotAsked,
    NoReflexFrame,
    NoToken,
    Held,
    NoInputs,
    InputsRefused,
    SetRefused,
    StateUnread,
    ShowsNone,
}

const WHY_TEXT: [&str; 10] = [
    "generating",
    "off: not asked for (F10 frame generation off, or another generator)",
    "off: no Reflex frame number",
    "off: no frame token",
    "off: held by settle/re-arm",
    "off: no depth and motion vectors",
    "off: Streamline refused the frame's inputs",
    "off: DLSS-G refused the settings",
    "on: DLSS-G's state could not be read",
    "on: DLSS-G shows no generated frame",
];
const REPORT_EVERY: u32 = 600;
static TALLY: [AtomicU32; WHY_TEXT.len()] = [const { AtomicU32::new(0) }; WHY_TEXT.len()];
static NOTED: AtomicU32 = AtomicU32::new(0);
static SET_CODE: AtomicI32 = AtomicI32::new(0);
static LAST_NO_TOKEN: AtomicBool = AtomicBool::new(false);

fn report_why(counts: &[u32]) -> String {
    counts
        .iter()
        .zip(WHY_TEXT)
        .filter(|(n, _)| **n != 0)
        .map(|(n, text)| format!("{n} {text}"))
        .collect::<Vec<_>>()
        .join("; ")
}

fn note_why(why: PresentWhy) {
    TALLY[why as usize].fetch_add(1, Relaxed);
    if NOTED.fetch_add(1, Relaxed) + 1 < REPORT_EVERY {
        return;
    }
    NOTED.store(0, Relaxed);
    let counts: [u32; WHY_TEXT.len()] = std::array::from_fn(|i| TALLY[i].swap(0, Relaxed));
    tracing::info!(
        set_options_code = SET_CODE.load(Relaxed),
        status = format_args!("{:#x}", FG_STATUS.load(Relaxed)),
        last_missing_input = crate::dlssfg::missing_input(),
        "Frame generation, last {REPORT_EVERY} presents: {}",
        report_why(&counts)
    );
}
static PRESENTS: AtomicU64 = AtomicU64::new(0);

fn dlssg_result_ok(code: i32) -> bool {
    accepted(code)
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
            tracing::info!(reason = %reason.says(), "Streamline: DLSS Frame Generation paused");
            if reason == Why::NoWorld && crate::fgresume::on() {
                RECOVERY.lock().unwrap_or_else(|e| e.into_inner()).reset();
            }
        }
        Said::Resumed { after, presents } => {
            tracing::info!(
                after_ms = after.as_millis() as u64,
                presents,
                "Streamline: DLSS Frame Generation resumed"
            );
        }
        Said::StillOff { why: reason, world } => {
            tracing::warn!(
                reason = %reason.says(),
                world_secs = world.as_secs(),
                counts = ?counts.unwrap_or([0; Why::COUNT]),
                "Streamline: DLSS Frame Generation stayed off while world frames were drawn"
            );
        }
    }
}

/// Where the picture is in a back buffer of `size`: the part `bars` (the
/// window's aspect viewport) covers, or all of it where there are no bars.
fn picture_in(bars: Option<D3D12_VIEWPORT>, size: [u32; 2]) -> abi::Extent {
    bars.map_or(abi::Extent::sized(size), |v| picture_extent(&v))
}

/// The back buffer's pixels a viewport covers (the pixels whose centres
/// are inside it), as Streamline's extent.
fn picture_extent(v: &D3D12_VIEWPORT) -> abi::Extent {
    let edge = |x: f32| (x - 0.5).ceil().max(0.0) as u32;
    let (left, top) = (edge(v.TopLeftX), edge(v.TopLeftY));
    abi::Extent {
        top,
        left,
        width: edge(v.TopLeftX + v.Width).saturating_sub(left),
        height: edge(v.TopLeftY + v.Height).saturating_sub(top),
    }
}

/// Describes a live 2D texture for `sl::Resource` (with `GetDesc()` filled in
/// so Streamline plugins have dimensions, format and mip/array counts).
fn describe_resource(texture: &ID3D12Resource, state: u32) -> abi::Resource {
    // SAFETY: a live texture of ours.
    let desc = unsafe { texture.GetDesc() };
    let mut r = abi::Resource::texture(texture.as_raw(), state);
    r.width = desc.Width as u32;
    r.height = desc.Height;
    r.native_format = desc.Format.0 as u32;
    r.mip_levels = u32::from(desc.MipLevels);
    r.array_layers = u32::from(desc.DepthOrArraySize);
    r.flags = desc.Flags.0 as u32;
    r
}

/// Optional HUD-less colour resource to tag for Streamline on the open present
/// command list (`ONLY_VALID_NOW`): the texture, its legacy D3D12 state on the
/// list right now, and the extent that holds the picture.
pub(crate) struct HudlessTag<'a> {
    pub texture: &'a ID3D12Resource,
    pub state: u32,
    pub extent: [u32; 2],
}

/// Streamline DLSS-G UI recomposition surface format (`02-larpcity #753`):
/// alpha needs >2 bits (unlike R10G10B10A2) and DLSS-G refuses FP16.
pub(crate) const UI_FORMAT: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT =
    windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;

/// Minimum base (pre-FG) FPS preserved under Auto VRR / bounded sub-refresh caps
/// so Streamline FG never throttles itself into a `HISTORY_GAP` / recovery deadlock
/// (`118-beer 369235953` pure Rust policy).
const VRR_MIN_BASE_FPS: f64 = 25.0;

/// Clamps Streamline generated frames (`wanted`, where `shown = g + 1`) so an active
/// VRR/bounded cap `cap_fps` keeps base FPS `>= min_base_fps` (never clamps when uncapped).
pub(crate) fn vrr_safe_generated(wanted: u32, cap_fps: f64, min_base_fps: f64) -> u32 {
    if wanted == 0
        || !cap_fps.is_finite()
        || cap_fps <= 0.0
        || cap_fps >= crate::framecap::UNCAPPED_FPS
        || !min_base_fps.is_finite()
        || min_base_fps <= 0.0
    {
        return wanted;
    }
    (1..=wanted)
        .rev()
        .find(|&g| cap_fps / f64::from(g.saturating_add(1)) >= min_base_fps)
        .unwrap_or(0)
}

/// Pure helper returning Streamline's effective `asked_per_frame` multiplier for
/// `framecap`: returns `1` during stall/restart recovery so Auto VRR cannot pin
/// base frames at 30 FPS and deadlock recovery, and applies `vrr_safe_generated`.
fn asked_per_frame_for(
    live: bool,
    on: bool,
    restart: bool,
    stalled: u32,
    generated: u32,
    cap_fps: f64,
) -> u32 {
    if !live || !on || restart || stalled > 0 {
        return 1;
    }
    vrr_safe_generated(generated, cap_fps, VRR_MIN_BASE_FPS).saturating_add(1)
}

/// Records Streamline's constants and resource tags (`depth`, `motion_vectors`,
/// and optional `hudless`) onto `list` with `ONLY_VALID_NOW` before `list` is
/// closed and submitted ahead of `Present`. Returns `(tagged, keep)` where
/// `keep` holds the input copies alive until `list` finishes executing.
pub(crate) fn tag_on_list(
    frame: u64,
    size: [u32; 2],
    list: &ID3D12GraphicsCommandList,
    hudless: Option<HudlessTag<'_>>,
) -> (bool, Option<Box<dyn std::any::Any + Send>>) {
    if !live() || SHUTDOWN.load(Acquire) {
        return (false, None);
    }
    let Some(sl) = SL.get() else { return (false, None) };
    let wanted = if crate::dlssfg::dlss_chosen() { crate::dlssfg::asked_count() } else { 0 };
    if frame == 0 {
        LAST_NO_TOKEN.store(false, Relaxed);
        return (false, None);
    }
    let Some(token) = frame_token(sl, index(frame)) else {
        LAST_NO_TOKEN.store(true, Relaxed);
        once!(warn, frame, "Streamline: no frame token");
        return (false, None);
    };
    LAST_NO_TOKEN.store(false, Relaxed);
    let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
    // `W14A-12`: pause Streamline FG strictly when F10 menu (`Place::Middle`) is open,
    // never for F9 corner HUD (`Place::Corner`) or status toasts (`Place::Top`).
    let inputs = if crate::overlay::menu_shown() {
        None
    } else {
        crate::dlssfg::for_streamline(wanted != 0)
    };
    let (previous_sizes, was_on, format_rearm) = {
        let now = Instant::now();
        let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let st = guard.get_or_insert_with(State::default);
        st.had_inputs = inputs.is_some();
        let prev = st.take_previous(now);
        let mut format_rearm = false;
        if let Some(ref f) = inputs {
            st.previous_sizes = Some([f.render, f.vectors_size, size]);
            let sig = InputSignature {
                generation: f.generation,
                depth_format: f.formats[0],
                vectors_format: f.formats[1],
            };
            if needs_clean_rearm(st.on, st.last_input_sig, sig) {
                st.rearm_pending = true;
                st.settle.tagged_run = 0;
                format_rearm = true;
            }
            st.last_input_sig = Some(sig);
        }
        (prev, st.on, format_rearm)
    };
    if format_rearm {
        let count = SLFG_FORMAT_REARMS.fetch_add(1, Relaxed) + 1;
        tracing::info!(
            slfg_format_rearms = count,
            "Streamline: detected upscaler reset or depth/MV format change; forcing clean DLSSG_OFF + calm re-arm (WL-A06)"
        );
    }
    match inputs {
        Some(f) => {
            let mut constants = f.constants();
            let current_sizes = [f.render, f.vectors_size, size];
            if previous_sizes != Some(current_sizes) || format_rearm {
                constants.reset = abi::TRUE;
            }
            // SAFETY: constants for this frame and viewport.
            let code = unsafe { (sl.set_constants)(&constants, token, &viewport) };
            if code != 0 {
                once!(warn, "Streamline: slSetConstants: {} ({code})", abi::result_name(code));
            }
            let mut depth = describe_resource(&f.depth, INPUT_STATE);
            let mut vectors = describe_resource(&f.vectors, INPUT_STATE);
            let mut hudless_res = hudless.as_ref().map(|h| describe_resource(h.texture, h.state));
            let bars = crate::planes::aspect_viewport(size);
            let picture = picture_in(bars, size);
            let mut tags = [
                abi::ResourceTag::new(&mut depth, abi::BUFFER_DEPTH, abi::ONLY_VALID_NOW, abi::Extent::sized(f.render)),
                abi::ResourceTag::new(&mut vectors, abi::BUFFER_MOTION_VECTORS, abi::ONLY_VALID_NOW, abi::Extent::sized(f.vectors_size)),
                abi::ResourceTag::new(std::ptr::null_mut(), abi::BUFFER_BACKBUFFER, abi::VALID_UNTIL_PRESENT, picture),
                abi::ResourceTag::new(std::ptr::null_mut(), abi::BUFFER_HUDLESS_COLOR, abi::ONLY_VALID_NOW, picture),
            ];
            let count = if let (Some(h), Some(res)) = (&hudless, hudless_res.as_mut()) {
                // `02-larpcity #753`: verify blended overlays and matching-format opaque F9
                // panels remain compatible with UI recomposition over clean `plane 0`.
                if !crate::overlay::ui_recomp_compatible(UI_FORMAT) {
                    once!(
                        warn,
                        ui_format = UI_FORMAT.0,
                        "Streamline: an opaque overlay format does not match UI_FORMAT; verify F9/F10 UI recomposition"
                    );
                }
                // On letterboxed screens (16:10 / 21:9), match the back buffer's `picture`
                // extent so DLSS-G does not read black bars as picture (`26-mandy 5308cefc5`).
                let hud_extent = if bars.is_some() { picture } else { abi::Extent::sized(h.extent) };
                tags[3] = abi::ResourceTag::new(res, abi::BUFFER_HUDLESS_COLOR, abi::ONLY_VALID_NOW, hud_extent);
                4
            } else {
                3
            };
            // SAFETY: tags of live textures of ours in their declared states on
            // the open command list `list`, which runs before `Present`.
            let code = unsafe { (sl.set_tag_for_frame)(token, &viewport, tags.as_ptr(), count, list.as_raw()) };
            if code != 0 {
                once!(warn, "Streamline: slSetTagForFrame: {} ({code})", abi::result_name(code));
            }
            once!(
                info,
                render = ?f.render,
                motion_vectors = ?f.vectors_size,
                back_buffer = ?size,
                hudless = hudless.is_some(),
                camera = f.camera,
                near = constants.camera_near,
                far = constants.camera_far,
                fov = constants.camera_fov,
                depth_inverted = constants.depth_inverted,
                jitter = ?constants.jitter_offset,
                mvec_scale = ?constants.mvec_scale,
                "Streamline: the first frame with depth, motion vectors and hudless tagged"
            );
            (code == 0, Some(f.keep))
        }
        None => {
            if was_on {
                // No upscaling this frame (a menu, a load): clear previous tags.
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
            (false, None)
        }
    }
}

/// Before the present of frame `frame` (its Reflex number) of a picture of
/// `size` (the back buffer's): updates frame generation options based on
/// whether [`tag_on_list`] tagged this frame's inputs. Call only on a swap
/// chain that is Streamline's ([`live`]).
pub(crate) fn before_present(
    frame: u64,
    size: [u32; 2],
    format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    tagged: bool,
) {
    if !live() || SHUTDOWN.load(Acquire) {
        return;
    }
    if too_many_stalls() {
        tracing::warn!(
            stalls = StallWindow::MAX_STALLS,
            window_secs = StallWindow::WINDOW.as_secs(),
            "Streamline: GPU fence wait timed out {} times within {} s; auto-disabling Streamline DLSS-G cleanly to prevent hangs",
            StallWindow::MAX_STALLS,
            StallWindow::WINDOW.as_secs()
        );
        let _ = resizing();
        GAVE_UP.store(true, Release);
        FG_PER.store(1, Relaxed);
        return;
    }
    let Some(functions) = FUNCTIONS.get() else { return };
    PRESENTS.fetch_add(1, Relaxed);
    let requested = if crate::dlssfg::dlss_chosen() { crate::dlssfg::asked_count() } else { 0 };
    let display_asleep = DISPLAY_ASLEEP.load(Acquire);
    let front = requested == 0 || (!display_asleep && (!focus_gate_enabled() || process_has_foreground()));
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = guard.get_or_insert_with(State::default);
    let was_held = state.focus.held;
    let held = state.focus.update(front);
    state.unfocused = !front;
    crate::frame::cadence_engine::set_focus_fg_paused(held);
    if held != was_held {
        tracing::info!(
            held,
            pressure = state.focus.pressure,
            "Streamline: FocusGate paused/resumed frame generation"
        );
    }
    let wanted = if held { 0 } else { requested };
    if frame == 0 {
        // Reflex is not active: no frame number, no markers, no generation.
        if requested != 0 && !held {
            once!(warn, "Streamline: a present without a Reflex frame number (Reflex refused?): frame generation needs Reflex");
        }
        switch(functions, state, false, wanted, requested, size, format);
        let trim_off = state.input_off_trim.due(
            crate::host::now_ms(),
            requested == 0 && !state.on && !state.retained,
        );
        if trim_off {
            state.previous_sizes = None;
        }
        drop(guard);
        if trim_off {
            crate::dlssfg::forget_inputs();
        }
        note_why(if requested == 0 {
            PresentWhy::NotAsked
        } else if held {
            PresentWhy::Held
        } else {
            PresentWhy::NoReflexFrame
        });
        return;
    }
    if tagged { &TAGGED } else { &UNTAGGED }.fetch_add(1, Relaxed);
    let cycling = state.restart || state.rearm_pending;
    let enable = settled_on(&mut state.settle, tagged, state.on);
    switch(functions, state, enable, wanted, requested, size, format);
    if requested == 0 && !state.on && !state.retained {
        let trim_off = state.input_off_trim.due(crate::host::now_ms(), true);
        if trim_off {
            state.previous_sizes = None;
            drop(guard);
            crate::dlssfg::forget_inputs();
            note_why(PresentWhy::NotAsked);
            return;
        }
    } else {
        state.input_off_trim = InputOffTrim::default();
    }
    if !state.generated_once
        && never_on(state, wanted, cycling, front && !state.unfocused)
        && give_up_allowed()
        && crate::dlssfg::takes_over()
    {
        tracing::warn!(
            presents = NEVER_ON_AFTER,
            "Streamline: DLSS-G stayed off across {NEVER_ON_AFTER} presents with valid inputs; giving way to larp's own frame-generation path"
        );
        GAVE_UP.store(true, Release);
        FG_PER.store(1, Relaxed);
        drop(guard);
        note_why(PresentWhy::SetRefused);
        return;
    }
    if !state.on {
        let diag_why = if wanted == 0 {
            PresentWhy::NotAsked
        } else if LAST_NO_TOKEN.swap(false, Relaxed) {
            PresentWhy::NoToken
        } else if !state.had_inputs {
            PresentWhy::NoInputs
        } else if !tagged {
            PresentWhy::InputsRefused
        } else if !enable || cycling {
            PresentWhy::Held
        } else {
            PresentWhy::SetRefused
        };
        let watch_why = (wanted != 0).then(|| {
            if !tagged {
                crate::fgresume::Why::NoWorld
            } else if !dlssg_result_ok(state.last_set) {
                crate::fgresume::Why::Refused(state.last_set)
            } else {
                crate::fgresume::Why::Failed
            }
        });
        drop(guard);
        note_why(diag_why);
        if let Some(why) = watch_why {
            note_watch(Some(why), tagged);
        }
    }
}

fn should_query_retain_vram(changed: bool, on: bool, retained: bool) -> bool {
    changed || (!on && retained)
}

fn switch(
    functions: &Functions,
    state: &mut State,
    on: bool,
    wanted: u32,
    requested: u32,
    size: [u32; 2],
    format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
) {
    let Some(set_options) = functions.dlssg_set_options else { return };
    let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
    if wanted == 0 {
        state.restarts = 0;
        state.rearm_pending = false;
    }
    // A silent-stall restart (`02-larpcity #124`) or queued re-arm (`26-mandy`)
    // executes one full present with `DLSSG_OFF` and `flags = 0` (releasing
    // resources), then re-enables cleanly on the following present.
    let restart = (std::mem::take(&mut state.restart) || std::mem::take(&mut state.rearm_pending)) && state.on;
    let on = on && wanted != 0 && !restart;
    let format_u32 = format.0 as u32;
    let (option_buffers, drop_needed) = options_buffers_for_switch(PROXIED_BACK_BUFFERS.load(Acquire), on);
    if drop_needed && !FG_DROP_NEEDED.swap(true, Release) {
        let drops = FG_DROP_COUNT.fetch_add(1, Relaxed) + 1;
        tracing::warn!(
            slfg_fg_drop_requests = drops,
            proxied_buffers = option_buffers,
            target_buffers = buffers_for_fg(),
            "Streamline: FG activated on a >2-buffer resting swap chain; requesting host recreate to 2 buffers (slfg_fg_drop_requests)"
        );
    }
    if on && state.most == 0 {
        let mut options = abi::DlssgOptions::new(abi::DLSSG_ON);
        options.num_back_buffers = option_buffers;
        options.color_width = size[0];
        options.color_height = size[1];
        options.color_buffer_format = format_u32;
        options.hud_less_buffer_format = format_u32;
        let mut s = abi::DlssgState::default();
        // SAFETY: a structure to fill, options informing the estimate.
        let code = functions.dlssg_get_state.map_or(-1, |get| unsafe { get(&viewport, &mut s, &options) });
        if code == abi::RESULT_WARN_OUT_OF_VRAM {
            once!(
                warn,
                estimated_vram_mb = s.estimated_vram_usage_in_bytes >> 20,
                max_gen = s.num_frames_to_generate_max,
                "Streamline: slDLSSGGetState returned eWarnOutOfVRAM (39); accepting reported state"
            );
        }
        if dlssg_result_ok(code) {
            VSYNC_SUPPORTED.store(s.is_vsync_support_available != 0, Relaxed);
        }
        state.most = if dlssg_result_ok(code) { s.num_frames_to_generate_max.max(1) } else { 1 };
        tracing::info!(
            most = state.most,
            vsync_supported = s.is_vsync_support_available != 0,
            estimated_vram_mb = s.estimated_vram_usage_in_bytes >> 20,
            code,
            "Streamline: DLSS Frame Generation: most frames generated to each on this card"
        );
    }
    let max_gen = if crate::mfg_unlock::unlocked_now() || crate::mfg_unlocker::loaded() {
        state.most.max(5)
    } else {
        state.most.max(1)
    };
    let max_gen = crate::dlssfg::cap_generated(crate::dlssfg::Generator::Dlss, max_gen);
    let raw_generated = if on { crate::mfg_unlock::allowed(wanted.min(max_gen)) } else { 0 };
    let cap_fps = crate::framecap::effective_cap_fps();
    let generated = vrr_safe_generated(raw_generated, cap_fps, VRR_MIN_BASE_FPS);
    if generated < raw_generated {
        once!(
            warn,
            requested = raw_generated + 1,
            clamped = generated + 1,
            cap_fps,
            min_base_fps = VRR_MIN_BASE_FPS,
            "Streamline: clamped FG multiplier under active VRR/frame cap to prevent base-FPS deadlock"
        );
    }
    let pacer_paused = on && raw_generated > 0 && generated == 0;
    let on = on && !pacer_paused;
    let changed = on != state.on
        || generated != state.generated
        || format_u32 != state.last_format
        || size != state.last_size;
    // Skip per-present DXGI QueryVideoMemoryInfo (2 WDDM kernel queries) on steady-state frames.
    if !should_query_retain_vram(changed, on, state.retained) {
        return;
    }
    let base_retain = retain_when_off_flags() != 0;
    let retain = retain_resources_for_pause(base_retain, on, requested, restart, pacer_paused, &state.focus);
    let release_now = !on && !retain && state.retained;
    if !changed && !release_now {
        return;
    }
    let mut options = abi::DlssgOptions::new(if on { abi::DLSSG_ON } else { abi::DLSSG_OFF });
    options.num_frames_to_generate = generated.max(1);
    options.flags = if restart || !retain {
        0
    } else {
        abi::DLSSG_RETAIN_RESOURCES_WHEN_OFF
    };
    options.num_back_buffers = option_buffers;
    options.color_width = size[0];
    options.color_height = size[1];
    options.color_buffer_format = format_u32;
    options.hud_less_buffer_format = format_u32;
    options.on_error_callback = Some(present_error);
    let was_on = state.on;
    // SAFETY: filled options for viewport 0, on the presenting thread.
    let code = unsafe { set_options(&viewport, &options) };
    state.last_set = code;
    SET_CODE.store(code, Relaxed);
    if !on && !retain && code == abi::RESULT_OK {
        state.focus.pressure = false;
        state.retained = false;
        let dropped = RETAIN_DROPPED.fetch_add(1, Relaxed) + 1;
        tracing::info!(
            slfg_retain_dropped = dropped,
            user_off = (requested == 0),
            pacer_paused,
            "Streamline: FG off dropped DLSSG_RETAIN_RESOURCES_WHEN_OFF"
        );
    } else if !on && retain && accepted(code) {
        let kept = PAUSE_RETAINED.fetch_add(1, Relaxed) + 1;
        tracing::debug!(
            slfg_pause_retained = kept,
            pacer_paused,
            focus_held = state.focus.held,
            "Streamline: retained DLSS-G resources across transient pause"
        );
    }
    state.focus.pressure |= code == abi::RESULT_WARN_OUT_OF_VRAM;
    tracing::info!(
        on,
        restart,
        pacer_paused,
        retain,
        times = if on { generated + 1 } else { 1 },
        format = format_u32,
        code,
        result = abi::result_name(code),
        "Streamline: DLSS Frame Generation switched"
    );
    if accepted(code) {
        if on && !was_on {
            state.stalled = 0;
        }
        state.on = on;
        state.fg_resources |= on;
        state.generated = generated;
        if on || retain {
            state.retained = true;
        }
        state.last_format = format_u32;
        state.last_size = size;
        if !on {
            if restart {
                state.last_input_sig = None;
            }
            FG_PER.store(1, Relaxed);
        }
    }
}

unsafe extern "C" fn present_error(error: *const i32) {
    // SAFETY: the error for the call.
    let code = unsafe { error.as_ref() }.copied().unwrap_or(0);
    once!(warn, hresult = format_args!("{:#x}", code as u32), "Streamline: DLSS Frame Generation: a present failed");
}

/// After the present: what DLSS-G says it showed, plus foreground-aware
/// recovery if Streamline silently stops adding frames while in focus.
pub(crate) fn after_present(swap_chain: &IDXGISwapChain3) {
    if !live() || SHUTDOWN.load(Acquire) {
        return;
    }
    if too_many_stalls() {
        tracing::warn!(
            stalls = StallWindow::MAX_STALLS,
            window_secs = StallWindow::WINDOW.as_secs(),
            "Streamline: GPU fence wait timed out {} times within {} s; auto-disabling Streamline DLSS-G cleanly to prevent hangs",
            StallWindow::MAX_STALLS,
            StallWindow::WINDOW.as_secs()
        );
        let _ = resizing();
        GAVE_UP.store(true, Release);
        FG_PER.store(1, Relaxed);
        return;
    }
    let Some(get_state) = FUNCTIONS.get().and_then(|f| f.dlssg_get_state) else { return };
    let mut state = abi::DlssgState::default();
    let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
    // Keep the viewport live under `STATE` until `GetState` returns, including during shutdown (`37-legend b4a0ef21`).
    let code = {
        let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if !guard.as_ref().is_some_and(|s| s.on) || SHUTDOWN.load(Acquire) {
            return;
        }
        // SAFETY: a structure to fill, no options; viewport stays live under `STATE`.
        let code = unsafe { get_state(&viewport, &mut state, std::ptr::null()) };
        if code == abi::RESULT_WARN_OUT_OF_VRAM
            && let Some(s) = guard.as_mut()
        {
            s.focus.pressure = true;
        }
        code
    };
    if code == abi::RESULT_WARN_OUT_OF_VRAM {
        once!(
            warn,
            estimated_vram_mb = state.estimated_vram_usage_in_bytes >> 20,
            presented = state.num_frames_actually_presented,
            "Streamline: post-present slDLSSGGetState returned eWarnOutOfVRAM (39); keeping live state"
        );
    }
    if !dlssg_result_ok(code) {
        note_why(PresentWhy::StateUnread);
        note_watch(Some(crate::fgresume::Why::NoState(code)), true);
        return;
    }
    note_why(if state.num_frames_actually_presented > 1 {
        PresentWhy::Generating
    } else {
        PresentWhy::ShowsNone
    });
    FG_PER.store(state.num_frames_actually_presented.max(1), Relaxed);
    SHOWN.fetch_add(u64::from(state.num_frames_actually_presented), Relaxed);
    if state.num_frames_actually_presented > 1 {
        note_watch(None, true);
    } else {
        note_watch(Some(crate::fgresume::Why::OneFrame), true);
    }
    let before = FG_STATUS.swap(state.status, Relaxed);
    if state.status != before {
        let invalid_hdr = (state.status & 4) != 0;
        tracing::warn!(
            status = format_args!("{:#x}", state.status),
            invalid_hdr_format = invalid_hdr,
            "Streamline: DLSS Frame Generation status changed (0 ok, 1 output too small, 2 Reflex not seen, 4 eFailInvalidHDRFormat, 8 constants invalid, 16 back buffer index not asked)"
        );
    }
    let shown = state.num_frames_actually_presented;
    let foreground = swap_chain_in_foreground(swap_chain);
    let now = Instant::now();
    let mut should_give_up = false;
    {
        let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = guard.as_mut() {
            s.unfocused = !foreground;
            if s.watch(state.status, shown, foreground) {
                tracing::warn!(
                    attempt = s.restarts,
                    most = MOST_RESTARTS,
                    "Streamline: no generated frame shown for {STALLED_PRESENTS} presents; turning DLSS-G off with flags=0 for one present and re-enabling"
                );
            } else if !s.generated_once
                && s.restarts >= MOST_RESTARTS
                && shown <= 1
                && foreground
                && give_up_allowed()
                && crate::dlssfg::takes_over()
            {
                should_give_up = true;
            } else if !s.generated_once
                && foreground
                && out_of_sight(s, shown, foreground, now)
                && give_up_allowed()
                && crate::dlssfg::takes_over()
            {
                should_give_up = true;
            }
        }
    }
    if should_give_up {
        tracing::warn!("Streamline: DLSS-G produced no frames after recovery attempts; giving way to larp's own frame-generation path");
        let _ = resizing();
        GAVE_UP.store(true, Release);
        FG_PER.store(1, Relaxed);
        return;
    }
    if RECOVERY
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retry(swap_chain, shown, state.status)
    {
        tracing::info!("Streamline: generation stopped adding frames in the foreground; queueing 1-frame DLSS-G re-arm");
        rearm();
    }
}

fn swap_chain_in_foreground(swap_chain: &IDXGISwapChain3) -> bool {
    use windows::Win32::UI::WindowsAndMessaging::{GA_ROOT, GetAncestor, GetForegroundWindow};
    // SAFETY: live swap chain and plain Win32 window queries.
    unsafe {
        swap_chain.GetHwnd().is_ok_and(|window| {
            let root = GetAncestor(window, GA_ROOT);
            !root.0.is_null() && root == GetForegroundWindow()
        })
    }
}

static LAST_REFUSAL_CODE: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

/// Last Streamline DLSS-G feature-support refusal code (`0` = none/OK).
pub(crate) fn last_refusal() -> i32 {
    LAST_REFUSAL_CODE.load(Relaxed)
}

static DISPLAY_ASLEEP: AtomicBool = AtomicBool::new(false);

/// Updates console display power state (`GUID_CONSOLE_DISPLAY_STATE`, `W37-C03`)
/// so Streamline DLSS-G pauses cleanly while the monitor is off or sleeping.
pub fn set_display_sleep(asleep: bool) {
    let was = DISPLAY_ASLEEP.swap(asleep, AcqRel);
    if was != asleep {
        tracing::info!(
            asleep,
            "Streamline: console display power state changed; pausing/resuming DLSS-G"
        );
    }
}

/// Frame generation is on through Streamline, the game window lacks focus,
/// and no generated frame is currently shown (`26-mandy 8c0474df7`).
#[allow(dead_code)]
pub(crate) fn out_of_focus() -> bool {
    live()
        && FG_PER.load(Relaxed) <= 1
        && STATE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|s| s.on && s.unfocused)
}

/// Queues a 1-frame `DLSSG_OFF` re-arm (`26-mandy`): handled inside the next
/// `before_present()` -> `switch()` so one complete present runs with DLSS-G off
/// before re-enabling cleanly on the following present.
fn rearm() {
    if !live() || SHUTDOWN.load(Acquire) {
        return;
    }
    if too_many_stalls() {
        tracing::warn!(
            stalls = StallWindow::MAX_STALLS,
            window_secs = StallWindow::WINDOW.as_secs(),
            "Streamline: GPU fence wait timed out {} times within {} s; auto-disabling Streamline DLSS-G cleanly to prevent hangs",
            StallWindow::MAX_STALLS,
            StallWindow::WINDOW.as_secs()
        );
        let _ = resizing();
        GAVE_UP.store(true, Release);
        FG_PER.store(1, Relaxed);
        return;
    }
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = state.as_mut().filter(|s| s.on) {
        s.rearm_pending = true;
    }
}

/// ButterCream-styled frame-generation status notice (`LARP_FG_NOTICE`, default ON
/// unless `=0`; adapted from `26-mandy 2d66bb665` using ButterCream brand palette).
pub mod notice {
    use std::sync::{Mutex, OnceLock};

    /// ButterCream UI tokens (`BRAND_AND_UI_STYLE_GUIDE.md`).
    pub const ACCENT_GOLD: u32 = 0xFFF4_C97A; // Whipped ButterCream Gold `#F4C97A`
    pub const ACCENT_ROSE: u32 = 0xFFF0_6E9C; // Berry Frosting Rose `#F06E9C`
    pub const WARN_AMBER: u32 = 0xFFF5_B942;  // Caramel Warn `#F5B942`
    pub const TEXT_CREAM: u32 = 0xFFFF_F5E4;  // Vanilla Frosting `#FFF5E4`
    pub const BG_ESPRESSO: u32 = 0xE612_0E0C; // Espresso Dark `#120E0C`
    pub const BORDER_INK: u32 = 0xFF1A_110C;  // Deep Espresso Ink `#1A110C`

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Why {
        NeedsUpscaler,
        NoFocus,
        NotStarted,
        NoFiles,
        GaveWay,
        /// Streamline refused frame generation because Windows HAGS is off
        /// (`RESULT_OS_DISABLED_HWS`, code 4; `WL-E1`, `26-mandy bba002083`).
        HagsDisabled,
    }

    const ALL: [Why; 6] = [
        Why::NeedsUpscaler,
        Why::NoFocus,
        Why::NotStarted,
        Why::NoFiles,
        Why::GaveWay,
        Why::HagsDisabled,
    ];
    const SHOWN_FOR: u32 = 15;

    /// Maps a Streamline refusal code to its dedicated user-facing notice, if any.
    pub fn for_refusal(code: i32) -> Option<Why> {
        (code == super::abi::RESULT_OS_DISABLED_HWS).then_some(Why::HagsDisabled)
    }

    impl Why {
        pub fn lines(self) -> [&'static str; 2] {
            match self {
                Why::NeedsUpscaler => [
                    "Frame generation is off: it needs DLSS, FSR, or XeSS.",
                    "Press F10 and enable an upscaler to feed frame generation.",
                ],
                Why::NoFocus => [
                    "Frame generation is paused: the game window is not focused.",
                    "Click the game window to resume frame generation.",
                ],
                Why::NotStarted => [
                    "Frame generation did not start on this GPU.",
                    "Press F10 and switch Frame Generator to FSR or MVFG.",
                ],
                Why::NoFiles => [
                    "NVIDIA Streamline DLLs are missing: using ButterCream's built-in FG path.",
                    "Open Runtime DLLs in ButterCream Launcher to install Streamline.",
                ],
                Why::GaveWay => [
                    "NVIDIA Streamline stopped generating frames: ButterCream switched to its built-in FG path.",
                    "Check F10 -> Frame Generation for details.",
                ],
                Why::HagsDisabled => [
                    "NVIDIA Streamline refused frame generation: GPU scheduling (HAGS) is off.",
                    "Settings > System > Display > Graphics: turn on Hardware-accelerated GPU scheduling, restart.",
                ],
            }
        }

        pub fn accent_argb(self) -> u32 {
            match self {
                Why::GaveWay | Why::NotStarted | Why::HagsDisabled => ACCENT_ROSE,
                Why::NeedsUpscaler | Why::NoFocus | Why::NoFiles => ACCENT_GOLD,
            }
        }

        fn after(self) -> u32 {
            match self {
                Why::NoFocus => 5,
                Why::NeedsUpscaler | Why::NotStarted => 12,
                Why::NoFiles | Why::GaveWay | Why::HagsDisabled => 2,
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct NoticeBanner {
        pub why: Why,
        pub title: &'static str,
        pub hint: &'static str,
        pub accent_argb: u32,
        pub text_argb: u32,
        pub bg_argb: u32,
    }

    #[derive(Default)]
    struct Watch {
        holds: Option<(Why, u32)>,
        shown: Option<(Why, u32)>,
        said: [bool; ALL.len()],
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Change {
        Show(Why),
        Hide,
    }

    impl Watch {
        fn second(&mut self, why: Option<Why>) -> Option<Change> {
            self.holds = match (why, self.holds) {
                (None, _) => None,
                (Some(w), Some((before, n))) if w == before => Some((w, n + 1)),
                (Some(w), _) => Some((w, 1)),
            };
            if let Some((shown, left)) = self.shown {
                let gone = matches!(shown, Why::NoFocus | Why::NeedsUpscaler | Why::NotStarted) && why != Some(shown);
                if gone || left <= 1 {
                    self.shown = None;
                    return Some(Change::Hide);
                }
                self.shown = Some((shown, left - 1));
                return None;
            }
            let (w, n) = self.holds?;
            let said = &mut self.said[w as usize];
            if *said || n < w.after() {
                return None;
            }
            *said = true;
            self.shown = Some((w, SHOWN_FOR));
            Some(Change::Show(w))
        }
    }

    static WATCH: Mutex<Watch> = Mutex::new(Watch { holds: None, shown: None, said: [false; ALL.len()] });

    pub fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            !std::env::var("LARP_FG_NOTICE")
                .ok()
                .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
        })
    }

    /// Advances the 1 Hz notice watcher and returns the currently active ButterCream banner, if any.
    pub fn tick(why: Option<Why>) -> Option<NoticeBanner> {
        if !enabled() {
            return None;
        }
        let mut w = WATCH.lock().unwrap_or_else(|e| e.into_inner());
        let _ = w.second(why);
        w.shown.map(|(active, _)| {
            let [title, hint] = active.lines();
            NoticeBanner {
                why: active,
                title,
                hint,
                accent_argb: active.accent_argb(),
                text_argb: TEXT_CREAM,
                bg_argb: BG_ESPRESSO,
            }
        })
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn fg_notice_shows_once_per_reason_with_buttercream_palette() {
            let mut w = Watch::default();
            for _ in 0..4 {
                assert_eq!(w.second(Some(Why::NoFocus)), None);
            }
            assert_eq!(w.second(Some(Why::NoFocus)), Some(Change::Show(Why::NoFocus)));
            // Goes away immediately once focus returns.
            assert_eq!(w.second(None), Some(Change::Hide));
            // Same reason is not repeated in the same run.
            for _ in 0..20 {
                assert_eq!(w.second(Some(Why::NoFocus)), None);
            }
            assert_eq!(Why::GaveWay.accent_argb(), ACCENT_ROSE);
            assert_eq!(Why::HagsDisabled.accent_argb(), ACCENT_ROSE);
            assert_eq!(for_refusal(super::super::abi::RESULT_OS_DISABLED_HWS), Some(Why::HagsDisabled));
            assert_eq!(for_refusal(super::super::abi::RESULT_OK), None);
            assert_eq!(Why::NeedsUpscaler.accent_argb(), ACCENT_GOLD);
            assert!(Why::GaveWay.lines()[0].contains("ButterCream"));
        }
    }
}

/// Switch off frame generation before replacing the back buffers (`#6869`).
/// On failure keep the current swap chain and retry at the next present.
#[must_use]
pub(crate) fn resizing() -> bool {
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let ready = resizing_with(live(), state.as_mut(), &FG_PER, |options| {
        let set_options = FUNCTIONS.get()?.dlssg_set_options?;
        let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
        // SAFETY: the presenting thread keeps the viewport and options alive for the call.
        Some(unsafe { set_options(&viewport, options) })
    });
    drop(state);
    if ready {
        clear_token_cache();
    }
    ready
}

fn resizing_with(
    live: bool,
    state: Option<&mut State>,
    fg_per: &AtomicU32,
    set_options: impl FnOnce(&abi::DlssgOptions) -> Option<i32>,
) -> bool {
    let Some(s) = state else { return true };
    // Restart explicit-off trim interval across any swap-chain resize even when already off.
    s.input_off_trim = InputOffTrim::default();
    if !s.on {
        return true;
    }
    if !live {
        once!(warn, "Streamline: frame generation is still on but Streamline is unavailable, retrying the swap chain change at the next present (said once)");
        return false;
    }
    let options = abi::DlssgOptions::new(abi::DLSSG_OFF);
    let Some(code) = set_options(&options) else {
        once!(warn, "Streamline: slDLSSGSetOptions unavailable, retrying the swap chain change at the next present (said once)");
        return false;
    };
    if code != abi::RESULT_OK {
        once!(warn, code, result = abi::result_name(code),
            "Streamline: slDLSSGSetOptions failed to disable frame generation, retrying the swap chain change at the next present (said once)");
        return false;
    }
    s.on = false;
    s.generated = 0;
    s.last_format = 0;
    s.last_size = [0, 0];
    s.last_input_sig = None;
    fg_per.store(1, Relaxed);
    true
}

// NVIDIA ProgrammingGuideDLSS_G.md, "Disabling DLSS-G": Off, then
// `slFreeResources`. An Off present is not guaranteed on the exit path (`37-legend b4a0ef21`).
fn release_viewport(
    state: &mut State,
    free: impl FnOnce(u32, &abi::ViewportHandle) -> i32,
) -> Option<i32> {
    if state.on || !std::mem::take(&mut state.fg_resources) {
        return None;
    }
    Some(free(abi::FEATURE_DLSS_G, &abi::ViewportHandle::new(VIEWPORT_FG)))
}

fn drain_graphics_for_shutdown(timeout: Duration) -> bool {
    use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

    struct EventGuard(HANDLE);
    impl Drop for EventGuard {
        fn drop(&mut self) {
            // SAFETY: owns the handle returned by `CreateEventW`.
            unsafe {
                let _ = CloseHandle(self.0);
            }
        }
    }

    let Some(host) = crate::host::host() else {
        return true;
    };
    // SAFETY: creates a temporary fence on the live host device.
    let Ok(fence) = (unsafe { host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }) else {
        return false;
    };
    if host.signal_graphics(&fence, 1).is_err() {
        return false;
    }
    // SAFETY: read-only fence completion query.
    let done = unsafe { fence.GetCompletedValue() };
    if done == u64::MAX {
        return false;
    }
    if done >= 1 {
        return true;
    }
    // SAFETY: plain auto-reset event creation.
    let Ok(raw_event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return false;
    };
    let event = EventGuard(raw_event);
    // SAFETY: live fence and event handle outliving wait.
    if unsafe { fence.SetEventOnCompletion(1, event.0) }.is_err() {
        return false;
    }
    let wait_ms = timeout.as_millis().min(u32::MAX as u128) as u32;
    // SAFETY: live event handle and bounded timeout.
    unsafe { WaitForSingleObject(event.0, wait_ms) == WAIT_OBJECT_0 }
}

/// After GPU idle and `DLSSG_OFF`, retires DLSS-G viewport 0 via `slFreeResources`
/// while the device's NGX instance is still live (`37-legend b4a0ef21`).
pub(crate) fn release_fg_resources() {
    let Some(sl) = SL.get() else { return };
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.as_mut() else { return };
    let Some(free) = sl.free_resources else {
        if state.fg_resources {
            tracing::warn!("Streamline: missing slFreeResources at shutdown");
        }
        return;
    };
    if let Some(code) = release_viewport(state, |feature, viewport| {
        // SAFETY: `slInit` succeeded, viewport is off, GPU is drained, and `STATE`
        // excludes concurrent DLSS-G calls on this viewport.
        unsafe { free(feature, viewport) }
    }) {
        if code == abi::RESULT_OK {
            state.retained = false;
            tracing::info!("Streamline: released DLSS-G viewport before NGX shutdown");
        } else {
            tracing::warn!(
                code,
                result = abi::result_name(code),
                "Streamline: slFreeResources(DLSS-G) failed"
            );
        }
    }
}

/// Final Streamline shutdown phase (`37-legend b4a0ef21`): caller must run this
/// AFTER GPU drain, `release_fg_resources()`, and NGX `Shutdown1` (and after
/// Streamline's proxy swap chain is dropped) to avoid `0xbad00004` on exit.
pub(crate) fn finish_shutdown() {
    if SHUTDOWN_DONE.swap(true, AcqRel) {
        return;
    }
    SHUTDOWN.store(true, Release);
    let _ = resizing();
    release_fg_resources();
    if !SUPPORTED.load(Acquire) {
        return;
    }
    let Some(sl) = SL.get() else { return };
    FG_READY.store(false, Release);
    SWAP_CHAIN_PROXIED.store(false, Release);
    REFLEX_READY.store(false, Release);
    match sl.shutdown {
        Some(shutdown) => {
            // SAFETY: called once on shutdown after GPU drain and `slFreeResources`.
            let code = unsafe { shutdown() };
            if code == abi::RESULT_OK {
                tracing::info!("Streamline: slShutdown completed cleanly");
            } else {
                tracing::warn!(
                    code,
                    result = abi::result_name(code),
                    "Streamline: slShutdown returned an error"
                );
            }
        }
        None => tracing::warn!("Streamline: missing slShutdown export"),
    }
}

/// Turns Streamline DLSS-G off cleanly when the window is closing, drains GPU
/// work, and frees viewport 0 via `slFreeResources` so Streamline stops
/// querying `getRefreshRate` on a destroyed HWND and never hits `0xbad00004`.
/// (`finish_shutdown()` should run after NGX `Shutdown1` & swap chain drop.)
pub(crate) fn window_closed() {
    SHUTDOWN.store(true, Release);
    let _ = resizing();
    if drain_graphics_for_shutdown(Duration::from_secs(2)) {
        release_fg_resources();
    } else {
        tracing::warn!("Streamline: skipping slFreeResources after GPU drain timed out");
    }
}

/// Frames shown for each of the title's, as DLSS-G last said (1: none
/// generated).
pub fn shown_per_frame() -> u32 {
    if live() { FG_PER.load(Relaxed) } else { 1 }
}

/// Configured total frames per title frame (`generated + 1`, or `1` when off);
/// floors `shown_per_frame()` on healthy drivers that report `1` while DLSS-G is live,
/// while returning `1` during stall/restart recovery and respecting Auto VRR base-FPS floor.
pub fn asked_per_frame() -> u32 {
    if !live() {
        return 1;
    }
    let cap_fps = crate::framecap::effective_cap_fps();
    STATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(1, |s| asked_per_frame_for(true, s.on, s.restart, s.stalled, s.generated, cap_fps))
}

/// Frames Streamline DLSS-G is currently configured to generate per title frame.
#[allow(dead_code)]
pub(crate) fn generating() -> u32 {
    if !live() {
        return 0;
    }
    STATE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |s| s.generated)
}

/// For the layer's menu: what Streamline does, or why it does not.
pub(crate) fn status() -> Option<String> {
    if !crate::dlssfg::dlss_chosen() && generating() == 0 {
        return None;
    }
    if !backend_streamline() && !live() && WHY_NOT.get().is_none() {
        return None;
    }
    if let Some(why) = WHY_NOT.get() {
        return Some(format!("Streamline: {why}."));
    }
    if !live() {
        return Some("Streamline: not in (see the log).".to_owned());
    }
    let state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    Some(match state.as_ref() {
        Some(s) if s.on => format!("DLSS-G through Streamline: {}x (shown {}x).", s.generated + 1, FG_PER.load(Relaxed)),
        _ if !crate::dlss::on() => {
            "DLSS-G through Streamline: off (upscaler is off; enable DLSS, FSR, or XeSS upscaling).".to_owned()
        }
        _ => "DLSS-G through Streamline: off (on at the next frame with the upscaler's inputs).".to_owned(),
    })
}

/// A line for the frame-rate report.
#[allow(dead_code)]
pub(crate) fn line(frames: f64) {
    if !live() || SHUTDOWN.load(Acquire) {
        return;
    }
    if too_many_stalls() {
        tracing::warn!(
            stalls = StallWindow::MAX_STALLS,
            window_secs = StallWindow::WINDOW.as_secs(),
            "Streamline: GPU fence wait timed out {} times within {} s; auto-disabling Streamline DLSS-G cleanly to prevent hangs",
            StallWindow::MAX_STALLS,
            StallWindow::WINDOW.as_secs()
        );
        let _ = resizing();
        GAVE_UP.store(true, Release);
        FG_PER.store(1, Relaxed);
        return;
    }
    let presents = PRESENTS.swap(0, Relaxed);
    if presents == 0 {
        return;
    }
    tracing::debug!(
        "  Streamline frame generation: {presents} presents ({:.2} per title frame), {} tagged, {} without inputs, {} frames shown by DLSS-G, status {:#x}",
        presents as f64 / frames.max(1.0),
        TAGGED.swap(0, Relaxed),
        UNTAGGED.swap(0, Relaxed),
        SHOWN.swap(0, Relaxed),
        FG_STATUS.load(Relaxed),
    );
}

#[cfg(test)]
mod slfg_stability_tests {
    use super::*;

    #[test]
    fn settled_on_starts_immediately_then_requires_steady_tagged_run() {
        let mut s = OnSettle::default();
        assert!(!settled_on(&mut s, false, false));
        assert!(settled_on(&mut s, true, false), "first enable is immediate");
        assert!(settled_on(&mut s, true, true));
        assert!(!settled_on(&mut s, false, true), "menu breaks generation");
        for _ in 0..(SETTLED_RUN - 1) {
            assert!(!settled_on(&mut s, true, false));
        }
        assert!(settled_on(&mut s, true, false), "12th consecutive tagged present re-enables");
    }

    #[test]
    fn resizing_defers_until_streamline_releases_buffers() {
        let mut state = State { on: true, generated: 2, last_format: 28, last_size: [1920, 1080], ..State::default() };
        let fg_per = AtomicU32::new(3);
        assert!(!resizing_with(false, Some(&mut state), &fg_per, |_| panic!("not live")));
        assert!(state.on && fg_per.load(Relaxed) == 3);
        assert!(!resizing_with(true, Some(&mut state), &fg_per, |_| Some(abi::RESULT_WARN_OUT_OF_VRAM)));
        assert!(state.on && state.generated == 2);
        assert!(resizing_with(true, Some(&mut state), &fg_per, |opt| {
            assert_eq!(opt.mode, abi::DLSSG_OFF);
            assert_eq!(opt.flags & abi::DLSSG_RETAIN_RESOURCES_WHEN_OFF, 0);
            Some(abi::RESULT_OK)
        }));
        assert!(!state.on && state.generated == 0 && fg_per.load(Relaxed) == 1);
    }

    #[test]
    fn token_cache_fetches_once_per_interleaved_frame_and_evicts_recycled_pointers() {
        let mut cache = TokenCache::new();
        let mut ring = [0u32; 6];
        let mut calls = 0;
        for id in [1, 2, 1, 2, 1, 3, 4, 5, 6, 1, 7, 7, 1] {
            let token = cache.get_or_fetch(id, || {
                let slot = calls % ring.len();
                calls += 1;
                ring[slot] = id;
                Some(std::ptr::addr_of_mut!(ring[slot]).cast())
            });
            let slot = ring.iter().position(|&frame| frame == id).expect("frame still in the ring");
            assert_eq!(token, Some(std::ptr::addr_of_mut!(ring[slot]).cast()));
        }
        assert_eq!(calls, 8);
        cache.clear();
        assert_eq!(cache.get_or_fetch(2, || None), None);
    }

    #[test]
    fn streamline_log_backoff_is_per_key_and_bounded() {
        let mut map = crate::host::FastMap::default();
        for _ in 0..200 {
            assert!(should_log_streamline_key(&mut map, 1));
        }
        assert!(!should_log_streamline_key(&mut map, 1));
        // A distinct warning key is not silenced by key 1 hitting 200.
        assert!(should_log_streamline_key(&mut map, 2));
        for k in 3..=80 {
            let _ = should_log_streamline_key(&mut map, k);
        }
        assert!(map.len() <= 65, "bounded map grew to {}", map.len());
    }

    #[test]
    fn stall_watchdog_history_gap_give_up_and_rsync_iflip_behave_accurately() {
        // Silent stall asks for 1-present teardown at 90 frames, max 3 times (`02-larpcity #124`).
        let mut s = State { on: true, generated: 1, ..State::default() };
        assert_eq!((0..STALLED_PRESENTS * 3).filter(|_| s.watch(0, 1, false)).count(), 0);
        assert_eq!((0..STALLED_PRESENTS - 1).filter(|_| s.watch(0, 1, true)).count(), 0);
        assert!(s.watch(0, 1, true));
        assert!(s.restart);
        assert_eq!((0..STALLED_PRESENTS * 5).filter(|_| s.watch(0, 1, true)).count(), 2);
        // Generated frame resets restart budget.
        assert!(!s.watch(0, 2, false));
        assert!(s.generated_once);
        assert_eq!((0..STALLED_PRESENTS * 5).filter(|_| s.watch(0, 1, true)).count(), 3);

        // History gap > 100ms drops previous sizes.
        let sizes = Some([[1280, 720], [1280, 720], [1920, 1080]]);
        let t0 = Instant::now();
        let mut g = State { previous_sizes: sizes, ..State::default() };
        assert_eq!(g.take_previous(t0), sizes);
        g.previous_sizes = sizes;
        assert_eq!(g.take_previous(t0 + HISTORY_GAP), sizes);
        g.previous_sizes = sizes;
        assert_eq!(g.take_previous(t0 + HISTORY_GAP * 3), None);

        // Unconditional RESULT_WARN_OUT_OF_VRAM acceptance.
        assert!(accepted(abi::RESULT_OK));
        assert!(accepted(abi::RESULT_WARN_OUT_OF_VRAM));
        assert!(!accepted(-1));

        // Never-on & unfocused give-up (`26-mandy 8c0474df7`, `WL-A06` foreground exclusion).
        let mut u = State { had_inputs: true, ..State::default() };
        assert!(!(0..NEVER_ON_AFTER * 2).any(|_| never_on(&mut u, 1, false, false)));
        assert_eq!(u.off_presents, 0, "unfocused presents must not count toward SL failure strikes");
        assert!(!(0..NEVER_ON_AFTER - 1).any(|_| never_on(&mut u, 1, false, true)));
        assert!(!never_on(&mut u, 1, true, true));
        assert!(never_on(&mut u, 1, false, true));
        assert!(!out_of_sight(&mut u, 1, false, t0));
        assert!(!out_of_sight(&mut u, 1, false, t0 + Duration::from_secs(29)));
        assert!(out_of_sight(&mut u, 1, false, t0 + Duration::from_secs(30)));

        assert!(!backend_explicit_other(None));
        assert!(!backend_explicit_other(Some("")));
        assert!(!backend_explicit_other(Some("streamline")));
        assert!(!backend_explicit_other(Some("SL")));
        assert!(backend_explicit_other(Some("ngx")));
        assert!(!should_load_at_start(false, 0));
        assert!(should_load_at_start(false, 1));
        assert!(should_load_at_start(true, 0));
        assert!(should_load_at_start(true, 2));

        // Streamline RSYNC iFlip parser (`45-larp-frontier ae94d13`).
        assert_eq!(parse_rsync_iflip("[RSYNC] fullscreen iFlip is 1"), Some(true));
        assert_eq!(parse_rsync_iflip("[RSYNC] fullscreen iFlip is 0"), Some(false));
        assert_eq!(parse_rsync_iflip("unrelated streamline log"), None);

        // Periodic 600-present diagnostic tally (`03-gimzzy 6a1c900`).
        let mut counts = [0u32; WHY_TEXT.len()];
        counts[PresentWhy::Generating as usize] = 2;
        counts[PresentWhy::ShowsNone as usize] = 598;
        assert_eq!(report_why(&counts), "2 generating; 598 on: DLSS-G shows no generated frame");

        // Multi-GPU adapter selection skips software adapters and falls back to output order.
        let sw = Adapter {
            name: "WARP".into(),
            luid: LUID { LowPart: 1, HighPart: 0 },
            flags: DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32,
        };
        let dgpu = Adapter { name: "RTX".into(), luid: LUID { LowPart: 2, HighPart: 0 }, flags: 0 };
        let igpu = Adapter { name: "iGPU".into(), luid: LUID { LowPart: 3, HighPart: 0 }, flags: 0 };
        assert_eq!(host_adapter(vec![sw.clone(), dgpu.clone()], || vec![igpu.clone()]), Some(dgpu));
        assert_eq!(host_adapter(vec![sw], || vec![igpu.clone()]), Some(igpu));
        assert_eq!(unsupported_hint(abi::RESULT_DRIVER_OUT_OF_DATE, None), " (update the NVIDIA driver)");
        assert!(!unsupported_hint(abi::RESULT_OS_DISABLED_HWS, None).is_empty());
        assert_eq!(unsupported_hint(abi::RESULT_OK, None), "");

        // `W14C-12` (`80-vcrr`): default to Streamline only when nvapi64 + runtime exist.
        assert!(default_backend_streamline(true, true, None));
        assert!(!parse_streamline_quiet(None));
        assert!(!parse_streamline_quiet(Some("0")));
        assert!(parse_streamline_quiet(Some("1")));
        assert!(parse_streamline_quiet(Some(" TRUE ")));
        assert!(!default_backend_streamline(true, false, None));
        assert!(!default_backend_streamline(false, true, None));
        assert!(!default_backend_streamline(true, true, Some("ngx")));
        assert!(default_backend_streamline(false, false, Some("streamline")));
        assert!(default_backend_streamline(false, false, Some("SL")));
    }

    #[test]
    fn focus_gate_pauses_immediately_rearms_in_two_frames_and_reclaims_only_on_vram_pressure() {
        let mut gate = FocusGate::default();
        assert!(!gate.update(true));
        // Backgrounding pauses immediately; allocations remain retained without VRAM pressure.
        assert!(gate.update(false));
        assert!(gate.retain(false));
        // After RESULT_WARN_OUT_OF_VRAM, background off drops DLSSG_RETAIN_RESOURCES_WHEN_OFF.
        gate.pressure = true;
        assert!(!gate.retain(false));
        // Foreground enable always keeps retain enabled.
        assert!(gate.retain(true));
        // 1st foreground present keeps FG paused while starting re-arm.
        assert!(gate.update(true));
        // Bouncing back unfocused resets the 2-frame re-arm counter.
        assert!(gate.update(false));
        assert!(gate.update(true));
        // 2nd consecutive foreground present resumes FG.
        assert!(!gate.update(true));
        assert!(gate.retain(false));
    }

    #[test]
    fn user_fg_off_drops_retain_resources_even_on_roomy_foreground_gpu() {
        let mut gate = FocusGate::default();
        // User turns FG off (`requested == 0`) while foreground on a >=10 GiB card -> drop retain.
        assert!(!retain_resources_when_off(true, false, 0, &gate));
        // Menu/load pause while user still requests FG -> retain on roomy GPU, drop on <10 GiB.
        assert!(retain_resources_when_off(true, false, 1, &gate));
        assert!(!retain_resources_when_off(false, false, 1, &gate));
        // Alt-Tab focus hold without VRAM warning retains on roomy GPU; warning drops it.
        assert!(gate.update(false));
        assert!(retain_resources_when_off(true, false, 1, &gate));
        gate.pressure = true;
        assert!(!retain_resources_when_off(true, false, 1, &gate));
    }

    #[test]
    fn retain_vram_query_skips_steady_state_presents() {
        assert!(!should_query_retain_vram(false, true, true));
        assert!(!should_query_retain_vram(false, true, false));
        assert!(!should_query_retain_vram(false, false, false));
        assert!(should_query_retain_vram(false, false, true));
        assert!(should_query_retain_vram(true, true, true));
        assert!(should_query_retain_vram(true, false, false));
    }

    #[test]
    fn vrr_sub_refresh_cap_deadlock_guard_clamps_multiplier_and_releases_on_stall() {
        // 60 Hz Auto VRR (59.0): 2x keeps 29.5 FPS base; 3x/4x clamp to 2x.
        assert_eq!(vrr_safe_generated(1, 59.0, VRR_MIN_BASE_FPS), 1);
        assert_eq!(vrr_safe_generated(2, 59.0, VRR_MIN_BASE_FPS), 1);
        assert_eq!(vrr_safe_generated(3, 59.0, VRR_MIN_BASE_FPS), 1);
        // 120 Hz Auto VRR (116.0): 4x keeps 29.0 FPS base.
        assert_eq!(vrr_safe_generated(3, 116.0, VRR_MIN_BASE_FPS), 3);
        // 144 Hz Auto VRR (138.24): 5x keeps 27.65 FPS base; 6x clamps to 5x.
        assert_eq!(vrr_safe_generated(4, 138.24, VRR_MIN_BASE_FPS), 4);
        assert_eq!(vrr_safe_generated(5, 138.24, VRR_MIN_BASE_FPS), 4);
        // 240 Hz Auto VRR (224.0): 6x keeps 37.33 FPS base.
        assert_eq!(vrr_safe_generated(5, 224.0, VRR_MIN_BASE_FPS), 5);
        // Uncapped / disabled / invalid caps never clamp.
        for uncapped in [0.0, -1.0, 500.0, 1000.0, f64::NAN] {
            assert_eq!(vrr_safe_generated(5, uncapped, VRR_MIN_BASE_FPS), 5);
        }
        // asked_per_frame drops to 1 during stall or restart so Auto VRR cannot deadlock recovery.
        assert_eq!(asked_per_frame_for(true, true, false, 0, 3, 116.0), 4);
        assert_eq!(asked_per_frame_for(true, true, false, 1, 3, 116.0), 1);
        assert_eq!(asked_per_frame_for(true, true, true, 0, 3, 116.0), 1);
        assert_eq!(asked_per_frame_for(false, true, false, 0, 3, 116.0), 1);
        assert_eq!(asked_per_frame_for(true, false, false, 0, 3, 116.0), 1);
        assert_eq!(asked_per_frame_for(true, true, false, 0, 3, 59.0), 2);
        // UI recomposition format matches R8G8B8A8_UNORM (`02-larpcity #753`).
        assert_eq!(UI_FORMAT, windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM);
    }

    #[test]
    fn input_off_trim_requires_five_seconds_and_resets_on_gap_or_resize() {
        let mut idle = InputOffTrim::default();
        for now in (0..5_000).step_by(1_000) {
            assert!(!idle.due(now, true));
        }
        assert!(idle.due(5_000, true));
        // Rate-limited to at most once per second after initial trim.
        assert!(!idle.due(5_999, true));
        assert!(idle.due(6_000, true));
        // Non-qualifying frame resets the 5 s window.
        assert!(!idle.due(7_000, false));
        for now in (7_500..12_500).step_by(1_000) {
            assert!(!idle.due(now, true));
        }
        assert!(!idle.due(12_499, true));
        assert!(idle.due(12_500, true));
        // >= 2 s gap resets the 5 s window.
        for now in (15_000..20_000).step_by(1_000) {
            assert!(!idle.due(now, true));
        }
        assert!(!idle.due(19_999, true));
        assert!(idle.due(20_000, true));
        // Resize resets even when FG is already off.
        let fg_per = AtomicU32::new(1);
        let mut s = State { on: false, input_off_trim: idle, ..State::default() };
        assert!(resizing_with(true, Some(&mut s), &fg_per, |_| Some(-1)));
        for now in (21_000..26_000).step_by(1_000) {
            assert!(!s.input_off_trim.due(now, true));
        }
        assert!(!s.input_off_trim.due(25_999, true));
        assert!(s.input_off_trim.due(26_000, true));
    }

    #[test]
    fn release_only_a_retained_off_viewport_once_and_report_errors() {
        let mut state = State::default();
        assert_eq!(release_viewport(&mut state, |_, _| unreachable!()), None);
        state.on = true;
        state.fg_resources = true;
        assert_eq!(release_viewport(&mut state, |_, _| unreachable!()), None);
        state.on = false;
        let mut seen = None;
        let code = release_viewport(&mut state, |f, v| {
            seen = Some((f, v.value));
            abi::RESULT_OK
        });
        assert_eq!(seen, Some((abi::FEATURE_DLSS_G, VIEWPORT_FG)));
        assert_eq!(code, Some(abi::RESULT_OK));
        assert_eq!(release_viewport(&mut state, |_, _| unreachable!()), None);

        let mut failed = State { fg_resources: true, ..State::default() };
        assert_eq!(release_viewport(&mut failed, |_, _| 17), Some(17));
        assert_eq!(release_viewport(&mut failed, |_, _| unreachable!()), None);
    }

    #[test]
    fn stall_window_trips_at_five_distinct_stalls_within_sixty_seconds() {
        let start = Instant::now();
        let after = |seconds: &[f64]| {
            let mut w = StallWindow::default();
            let mut when = None;
            for &s in seconds {
                w.record(start + Duration::from_secs_f64(s));
                when = when.or(w.tripped().then_some(s));
            }
            when
        };
        assert_eq!(after(&[0.0, 48.6, 48.6, 51.4, 51.4, 59.1, 59.1, 62.2, 62.2, 63.8, 63.8]), Some(63.8));
        assert_eq!(after(&[0.0, 1.3, 3.0, 4.4, 6.0, 7.6]), Some(6.0));
        assert_eq!(after(&[0.0, 30.1, 50.1, 55.1, 60.2, 65.2]), Some(65.2));
        // Duplicate bursts under 1 s apart and sparse stalls do not trip.
        assert_eq!(after(&[0.0, 0.5, 1.0, 1.6, 2.4, 3.2, 4.1]), None);
        assert_eq!(after(&[0.0, 90.3]), None);
        assert_eq!(after(&[0.0, 20.0, 40.0, 65.0, 85.0, 105.0]), None);
    }

    #[test]
    fn pacer_pause_retains_on_roomy_gpu_and_reclaims_on_low_vram_or_pressure() {
        let mut gate = FocusGate::default();
        // Transient pacer-guard pause on >=10 GiB GPU retains SL resources without thrashing.
        assert!(retain_resources_for_pause(true, false, 1, false, true, &gate));
        // <10 GiB GPU always drops retention to preserve low-VRAM reclaim behavior.
        assert!(!retain_resources_for_pause(false, false, 1, false, true, &gate));
        // User FG off or stall restart always drops retention even during pacer pause.
        assert!(!retain_resources_for_pause(true, false, 0, false, true, &gate));
        assert!(!retain_resources_for_pause(true, false, 1, true, true, &gate));
        // RESULT_WARN_OUT_OF_VRAM pressure drops retention across pacer pause.
        gate.pressure = true;
        assert!(!retain_resources_for_pause(true, false, 1, false, true, &gate));
        // Re-enabling on roomy GPU retains; on <10 GiB drops.
        assert!(retain_resources_for_pause(true, true, 1, false, false, &gate));
        assert!(!retain_resources_for_pause(false, true, 1, false, false, &gate));
    }

    #[test]
    fn generation_explicitly_off_gates_streamline_proxy() {
        assert!(generation_explicitly_off(Some("off")));
        assert!(generation_explicitly_off(Some("OFF")));
        assert!(generation_explicitly_off(Some(" 0 ")));
        assert!(generation_explicitly_off(Some("false")));
        assert!(generation_explicitly_off(Some("no")));
        assert!(generation_explicitly_off(Some("none")));
        assert!(!generation_explicitly_off(None));
        assert!(!generation_explicitly_off(Some("")));
        assert!(!generation_explicitly_off(Some("2x")));
        assert!(!default_backend_streamline_with_fg(true, true, Some("streamline"), Some("off")));
        assert!(!default_backend_streamline_with_fg(true, true, None, Some("0")));
        assert!(default_backend_streamline_with_fg(true, true, None, Some("2x")));
        assert!(default_backend_streamline_with_fg(true, true, Some("sl"), None));
    }

    #[test]
    fn streamline_uses_three_buffers_with_fg_off_and_drops_to_two_for_fg() {
        // Default resting (FG off) uses 3; FG active uses 2 for RTX 50 flip metering.
        assert_eq!(buffers_for(None, false), 3);
        assert_eq!(buffers_for(None, true), 2);
        // `LARP_SWAP_BUFFERS` / `LARP_SWAPCHAIN_BUFFERS` shapes resting count within 2..=4.
        assert_eq!(buffers_for(Some("4"), false), 4);
        assert_eq!(buffers_for(Some("1"), false), 2);
        assert_eq!(buffers_for(Some("9"), false), 4);
        // Drop-to-2 fires only when `count > 2 && fg_on`.
        assert!(swapchain_needs_fg_drop(3, true));
        assert!(!swapchain_needs_fg_drop(3, false));
        assert!(!swapchain_needs_fg_drop(2, true));
        // Switch passes actual proxied buffer count until host recreates.
        assert_eq!(options_buffers_for_switch(3, true), (3, true));
        assert_eq!(options_buffers_for_switch(2, true), (2, false));
        assert_eq!(options_buffers_for_switch(3, false), (3, false));
    }

    #[test]
    fn wla06_same_res_context_or_format_change_forces_clean_rearm_and_ignores_unfocused_stalls() {
        let base = InputSignature { generation: 1, depth_format: 40, vectors_format: 34 };
        let same_res_new_gen = InputSignature { generation: 2, ..base };
        let depth_fmt_changed = InputSignature { depth_format: 41, ..base };
        let mv_fmt_changed = InputSignature { vectors_format: 16, ..base };

        assert!(!needs_clean_rearm(true, None, base));
        assert!(!needs_clean_rearm(true, Some(base), base));
        assert!(!needs_clean_rearm(false, Some(base), same_res_new_gen));
        assert!(needs_clean_rearm(true, Some(base), same_res_new_gen));
        assert!(needs_clean_rearm(true, Some(base), depth_fmt_changed));
        assert!(needs_clean_rearm(true, Some(base), mv_fmt_changed));

        // Unfocused stalls never accumulate strikes in StallWindow.
        let t0 = Instant::now();
        let mut stalls = StallWindow::default();
        for i in 0..10 {
            stalls.record_if(t0 + Duration::from_secs(i * 2), false);
        }
        assert!(!stalls.tripped());
        for i in 0..StallWindow::MAX_STALLS {
            stalls.record_if(t0 + Duration::from_secs(30 + (i as u64) * 2), true);
        }
        assert!(stalls.tripped());
    }
}
