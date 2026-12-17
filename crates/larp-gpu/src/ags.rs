//! Optional AMD GPU Services (AGS) SDK (`amd_ags_x64.dll`) and Radeon GPU
//! Detective (RGD) / RGP device integration on native Windows (W10D-3).
//!
//! Ported from `L5-thanos-doomsday` `8f378041` (`crates/foolery-gpu/src/ags.rs`,
//! GPL-3.0-or-later). Zero proprietary binaries are shipped or redistributed:
//! `amd_ags_x64.dll` is loaded strictly dynamically at runtime via
//! `LoadLibraryExW` / `LoadLibraryW` + `GetProcAddress` only for native Windows
//! AMD adapters (`VendorId == 0x1002 && !on_wine()`). When the DLL is absent or
//! any call fails, device creation falls back transparently to standard
//! `D3D12CreateDevice`.
//!
//! Creating the host D3D12 device through `agsDriverExtensionsDX12_CreateDevice`
//! enables:
//! - **RGD / RGP User Markers** (`agsDriverExtensionsDX12_{Push,Pop,Set}Marker`)
//!   for post-mortem TDR / device-removal breadcrumbs.
//! - **Application Registration** with AMD Adrenalin.
//! - **Native GPU Info (`AGSGPUInfo` / `AGSDeviceInfo`)**: `AGSAsicFamily`,
//!   CU/WGP counts, driver/Adrenalin versions, and local/shared memory sizes.
//!
//! Struct layouts match AMD's official `amd_ags.h` (AGS SDK 6.3.1, ABI-compatible
//! across AGS 6.x on x86_64 Windows).
//!
//! Switches:
//! - `LARP_AGS`: unset/empty/`auto` = auto-load `amd_ags_x64.dll` on AMD if
//!   present (RGD markers activate when `LARP_D3D12_DRED=1` or PIX is capturing);
//!   `0`/`off`/`false`/`no` = disabled; `1`/`on`/`true`/`yes` = enabled (warns
//!   if DLL missing); `markers`/`rgd` = enabled with RGD user markers and host
//!   object naming active even without `LARP_D3D12_DRED=1`.
//! - `LARP_AGS_PATH`: optional directory containing `amd_ags_x64.dll`, or full
//!   path to the DLL.

#![allow(dead_code)]

use std::cell::RefCell;
use std::ffi::{CStr, OsStr, c_char, c_int, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL;
use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12GraphicsCommandList};
use windows::Win32::Graphics::Dxgi::IDXGIAdapter1;
use windows::core::{GUID, Interface};
use windows_sys::Win32::Foundation::{FreeLibrary, HMODULE};
use windows_sys::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW, LoadLibraryW,
};

const DLL_NAME: &str = "amd_ags_x64.dll";
const AMD_VENDOR_ID: u32 = 0x1002;
const AGS_SUPPORTED_MAJOR: u32 = 6;
const AGS_UNSPECIFIED_VERSION: u32 = 0xFFFF_AD00;
const MAX_MARKER_BYTES: usize = 512;

/// `AGS_MAKE_VERSION(major, minor, patch)` from `amd_ags.h`.
pub(crate) const fn make_version(major: u32, minor: u32, patch: u32) -> u32 {
    ((major & 0x3ff) << 22) | ((minor & 0x3ff) << 12) | (patch & 0xfff)
}

const fn version_major(version: u32) -> u32 {
    (version >> 22) & 0x3ff
}

const fn version_minor(version: u32) -> u32 {
    (version >> 12) & 0x3ff
}

const fn version_patch(version: u32) -> u32 {
    version & 0xfff
}

fn parse_pkg_version(version: &str) -> u32 {
    let core = version.split(['-', '+']).next().unwrap_or("");
    let mut parts = core.split('.');
    let Some(major) = parts.next().and_then(|s| s.parse::<u32>().ok()) else {
        return AGS_UNSPECIFIED_VERSION;
    };
    let minor = parts.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
    let patch = parts.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
    make_version(major, minor, patch)
}

const AGS_SUCCESS: c_int = 0;

fn return_code_name(code: c_int) -> &'static str {
    match code {
        0 => "AGS_SUCCESS",
        1 => "AGS_FAILURE",
        2 => "AGS_INVALID_ARGS",
        3 => "AGS_OUT_OF_MEMORY",
        4 => "AGS_MISSING_D3D_DLL",
        5 => "AGS_LEGACY_DRIVER",
        6 => "AGS_NO_AMD_DRIVER_INSTALLED",
        7 => "AGS_EXTENSION_NOT_SUPPORTED",
        8 => "AGS_ADL_FAILURE",
        9 => "AGS_DX_FAILURE",
        10 => "AGS_D3DDEVICE_NOT_CREATED",
        _ => "AGS_UNKNOWN",
    }
}

/// AMD ASIC architecture family from `AGSAsicFamily` (`amd_ags.h` 6.3.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AsicFamily {
    Unknown,
    PreGcn,
    Gcn1,
    Gcn2,
    Gcn3,
    Gcn4,
    Vega,
    Rdna,
    Rdna2,
    Rdna3,
    Rdna4,
    Future(i32),
}

impl AsicFamily {
    pub(crate) fn from_raw(raw: i32) -> Self {
        match raw {
            0 => Self::Unknown,
            1 => Self::PreGcn,
            2 => Self::Gcn1,
            3 => Self::Gcn2,
            4 => Self::Gcn3,
            5 => Self::Gcn4,
            6 => Self::Vega,
            7 => Self::Rdna,
            8 => Self::Rdna2,
            9 => Self::Rdna3,
            10 => Self::Rdna4,
            other if other > 10 => Self::Future(other),
            _ => Self::Unknown,
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Unknown => "Unknown",
            Self::PreGcn => "Pre-GCN",
            Self::Gcn1 => "GCN1",
            Self::Gcn2 => "GCN2",
            Self::Gcn3 => "GCN3",
            Self::Gcn4 => "GCN4",
            Self::Vega => "Vega",
            Self::Rdna => "RDNA",
            Self::Rdna2 => "RDNA2",
            Self::Rdna3 => "RDNA3",
            Self::Rdna4 => "RDNA4",
            Self::Future(_) => "RDNA+",
        }
    }
}

/// Native AMD GPU metadata extracted from `AGSGPUInfo` / `AGSDeviceInfo`.
#[derive(Clone, Debug)]
pub(crate) struct GpuInfo {
    pub(crate) adapter_string: String,
    pub(crate) asic_family: AsicFamily,
    pub(crate) is_apu: bool,
    pub(crate) is_external: bool,
    pub(crate) vendor_id: u32,
    pub(crate) device_id: u32,
    pub(crate) revision_id: u32,
    pub(crate) num_cus: u32,
    pub(crate) num_wgps: u32,
    pub(crate) num_rops: u32,
    pub(crate) core_clock_mhz: u32,
    pub(crate) memory_clock_mhz: u32,
    pub(crate) memory_bandwidth_mb_s: u32,
    pub(crate) tera_flops: f32,
    pub(crate) local_memory_bytes: u64,
    pub(crate) shared_memory_bytes: u64,
    pub(crate) driver_version: String,
    pub(crate) radeon_software_version: String,
}

impl GpuInfo {
    pub(crate) fn summary(&self) -> String {
        let mut parts = Vec::new();
        if self.asic_family != AsicFamily::Unknown {
            parts.push(self.asic_family.label().to_owned());
        }
        if self.num_cus > 0 {
            if self.num_wgps > 0 {
                parts.push(format!("{} CUs / {} WGPs", self.num_cus, self.num_wgps));
            } else {
                parts.push(format!("{} CUs", self.num_cus));
            }
        }
        if !self.radeon_software_version.is_empty() {
            parts.push(format!("Adrenalin {}", self.radeon_software_version));
        }
        parts.join(", ")
    }
}

// --- Raw C ABI structures from `amd_ags.h` (AGS 6.3.1, x86_64 Windows) ---

#[repr(C)]
struct AgsDeviceInfo {
    adapter_string: *const c_char,
    asic_family: c_int,
    flags: u32, // isAPU:1, isPrimaryDevice:1, isExternal:1, reservedPadding:29
    vendor_id: c_int,
    device_id: c_int,
    revision_id: c_int,
    num_cus: c_int,
    num_wgps: c_int,
    num_rops: c_int,
    core_clock: c_int,
    memory_clock: c_int,
    memory_bandwidth: c_int,
    tera_flops: f32,
    local_memory_in_bytes: u64,
    shared_memory_in_bytes: u64,
    num_displays: c_int,
    displays: *mut c_void,
    eyefinity_enabled: c_int,
    eyefinity_grid_width: c_int,
    eyefinity_grid_height: c_int,
    eyefinity_resolution_x: c_int,
    eyefinity_resolution_y: c_int,
    eyefinity_bezel_compensated: c_int,
    adl_adapter_index: c_int,
    reserved: c_int,
}

#[repr(C)]
struct AgsGpuInfo {
    driver_version: *const c_char,
    radeon_software_version: *const c_char,
    num_devices: c_int,
    devices: *mut AgsDeviceInfo,
}

#[repr(C)]
struct AgsDx12DeviceCreationParams {
    p_adapter: *mut c_void,
    iid: GUID,
    feature_level: D3D_FEATURE_LEVEL,
}

#[repr(C)]
struct AgsDx12ExtensionParams {
    p_app_name: *const u16,
    p_engine_name: *const u16,
    app_version: u32,
    engine_version: u32,
    uav_slot: u32,
}

#[repr(C)]
#[derive(Default)]
struct AgsDx12ReturnedParams {
    p_device: *mut c_void,
    extensions_supported: u32,
}

/// Bitmask positions in `AGSDX12ExtensionsSupported` (`amd_ags.h`).
const EXT_USER_MARKERS: u32 = 1 << 2;
const EXT_APP_REGISTRATION: u32 = 1 << 3;

const _: () = {
    assert!(size_of::<AgsDeviceInfo>() == 120);
    assert!(std::mem::offset_of!(AgsDeviceInfo, flags) == 12);
    assert!(std::mem::offset_of!(AgsDeviceInfo, local_memory_in_bytes) == 56);
    assert!(std::mem::offset_of!(AgsDeviceInfo, displays) == 80);
    assert!(size_of::<AgsGpuInfo>() == 32);
    assert!(std::mem::offset_of!(AgsGpuInfo, num_devices) == 16);
    assert!(std::mem::offset_of!(AgsGpuInfo, devices) == 24);
    assert!(size_of::<AgsDx12DeviceCreationParams>() == 32);
    assert!(std::mem::offset_of!(AgsDx12DeviceCreationParams, iid) == 8);
    assert!(std::mem::offset_of!(AgsDx12DeviceCreationParams, feature_level) == 24);
    assert!(size_of::<AgsDx12ExtensionParams>() == 32);
    assert!(std::mem::offset_of!(AgsDx12ExtensionParams, app_version) == 16);
    assert!(std::mem::offset_of!(AgsDx12ExtensionParams, uav_slot) == 24);
    assert!(size_of::<AgsDx12ReturnedParams>() == 16);
    assert!(std::mem::offset_of!(AgsDx12ReturnedParams, extensions_supported) == 8);
};

// --- Function pointer types matching `amd_ags.h` ---

type GetVersionNumberFn = unsafe extern "C" fn() -> c_int;
type InitializeFn =
    unsafe extern "C" fn(c_int, *const c_void, *mut *mut c_void, *mut AgsGpuInfo) -> c_int;
type DeInitializeFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type CreateDeviceFn = unsafe extern "C" fn(
    *mut c_void,
    *const AgsDx12DeviceCreationParams,
    *const AgsDx12ExtensionParams,
    *mut AgsDx12ReturnedParams,
) -> c_int;
type DestroyDeviceFn = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut u32) -> c_int;
type PushMarkerFn = unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_char) -> c_int;
type PopMarkerFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
type SetMarkerFn = unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_char) -> c_int;

#[derive(Clone, Copy)]
struct Exports {
    get_version_number: GetVersionNumberFn,
    initialize: InitializeFn,
    deinitialize: DeInitializeFn,
    create_device: CreateDeviceFn,
    destroy_device: DestroyDeviceFn,
    push_marker: PushMarkerFn,
    pop_marker: PopMarkerFn,
    set_marker: SetMarkerFn,
}

/// Active AGS session committed once the host D3D12 device is accepted.
struct ActiveAgs {
    context: *mut c_void,
    _module: HMODULE,
    exports: Exports,
    gpu_info: Option<GpuInfo>,
    user_markers_supported: bool,
}

// SAFETY: `AGSContext` is created once at startup and used for thread-safe
// command-list marker calls on separate `ID3D12GraphicsCommandList` instances.
unsafe impl Send for ActiveAgs {}
// SAFETY: see `Send`.
unsafe impl Sync for ActiveAgs {}

static ACTIVE: OnceLock<ActiveAgs> = OnceLock::new();
static MARKERS_ACTIVE: AtomicBool = AtomicBool::new(false);

unsafe fn destroy_raw_device(
    destroy: DestroyDeviceFn,
    deinit: DeInitializeFn,
    context: *mut c_void,
    raw_device: *mut c_void,
) -> u32 {
    let mut refs = 0u32;
    // SAFETY: caller passes the live `AGSContext` and owning `ID3D12Device` returned
    // by `agsDriverExtensionsDX12_CreateDevice`.
    unsafe {
        let _ = destroy(context, raw_device, &mut refs);
        let _ = deinit(context);
    }
    refs
}

/// Pending AGS-created device returned by [`try_create_device`] before `Host`
/// finishes selecting the adapter and verifying `enhanced_barriers`. Dropping
/// without calling [`Self::commit`] releases the device through
/// `agsDriverExtensionsDX12_DestroyDevice` and calls `agsDeInitialize`.
pub(crate) struct PendingDevice {
    device: Option<ID3D12Device>,
    context: *mut c_void,
    module: HMODULE,
    exports: Exports,
    gpu_info: Option<GpuInfo>,
    extensions_supported: u32,
    ags_version: u32,
    dll_path: PathBuf,
}

// SAFETY: `ID3D12Device`, `AGSContext`, and `HMODULE` may move across threads.
unsafe impl Send for PendingDevice {}

impl PendingDevice {
    #[inline]
    pub(crate) fn device(&self) -> &ID3D12Device {
        self.device.as_ref().expect("PendingDevice device taken before drop")
    }

    /// Commits this AGS-created device as the active host session and returns it.
    pub(crate) fn commit(mut self) -> ID3D12Device {
        let device = self.device.take().expect("PendingDevice device taken twice");
        let context = std::mem::replace(&mut self.context, std::ptr::null_mut());
        let module = std::mem::replace(&mut self.module, std::ptr::null_mut());
        let user_markers_supported = (self.extensions_supported & EXT_USER_MARKERS) != 0;
        let app_registration = (self.extensions_supported & EXT_APP_REGISTRATION) != 0;
        let want_markers = user_markers_supported
            && (env_mode() == EnvMode::Markers
                || crate::host::dred_on()
                || crate::pix::capturing());

        if let Some(ref info) = self.gpu_info {
            tracing::info!(
                ags = format_args!(
                    "{}.{}.{}",
                    version_major(self.ags_version),
                    version_minor(self.ags_version),
                    version_patch(self.ags_version)
                ),
                dll = %self.dll_path.display(),
                asic = info.asic_family.label(),
                cus = info.num_cus,
                wgps = info.num_wgps,
                local_mib = info.local_memory_bytes >> 20,
                shared_mib = info.shared_memory_bytes >> 20,
                driver = %info.driver_version,
                adrenalin = %info.radeon_software_version,
                app_registration,
                user_markers_supported,
                rgd_markers = want_markers,
                "AGS: D3D12 device created"
            );
        } else {
            tracing::info!(
                ags = format_args!(
                    "{}.{}.{}",
                    version_major(self.ags_version),
                    version_minor(self.ags_version),
                    version_patch(self.ags_version)
                ),
                dll = %self.dll_path.display(),
                app_registration,
                user_markers_supported,
                rgd_markers = want_markers,
                "AGS: D3D12 device created (adapter not matched in AGSGPUInfo)"
            );
        }

        let active = ActiveAgs {
            context,
            _module: module,
            exports: self.exports,
            gpu_info: self.gpu_info.take(),
            user_markers_supported,
        };
        if let Err(unused) = ACTIVE.set(active) {
            tracing::warn!("AGS: session already active; keeping device without double-registering context");
            // Keep `module` loaded while `device` remains alive; only release the duplicate context.
            // SAFETY: `unused.context` was created by `agsInitialize` above.
            unsafe {
                let _ = (unused.exports.deinitialize)(unused.context);
            }
            return device;
        }
        if want_markers {
            MARKERS_ACTIVE.store(true, Ordering::Release);
        }
        device
    }

    /// Explicitly destroys a rejected candidate AGS device.
    pub(crate) fn reject(self) {
        drop(self);
    }
}

impl Drop for PendingDevice {
    fn drop(&mut self) {
        let Some(device) = self.device.take() else {
            return;
        };
        let context = std::mem::replace(&mut self.context, std::ptr::null_mut());
        let module = std::mem::replace(&mut self.module, std::ptr::null_mut());
        // SAFETY: `device` is the owning `ID3D12Device` returned by AGS for `context`.
        let refs = unsafe {
            destroy_raw_device(
                self.exports.destroy_device,
                self.exports.deinitialize,
                context,
                device.into_raw(),
            )
        };
        if refs == 0 && !module.is_null() {
            // SAFETY: balances the `LoadLibraryExW`/`LoadLibraryW` refcount once device refs hit 0.
            unsafe {
                let _ = FreeLibrary(module);
            }
        } else if refs != 0 {
            tracing::warn!(
                refs,
                "AGS: rejected candidate device still has outstanding COM refs; keeping amd_ags_x64.dll mapped"
            );
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EnvMode {
    Auto,
    Disabled,
    Enabled,
    Markers,
}

const AGS_ENV_WORDS: &[&str] = &[
    "0", "off", "false", "no", "1", "on", "true", "yes", "auto", "markers", "rgd",
];

fn parse_env(value: Option<&OsStr>) -> EnvMode {
    let Some(raw) = value.and_then(|v| v.to_str()) else {
        return EnvMode::Auto;
    };
    let lower = raw.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return EnvMode::Auto;
    }
    match lower.as_str() {
        "0" | "off" | "false" | "no" => EnvMode::Disabled,
        "1" | "on" | "true" | "yes" => EnvMode::Enabled,
        "markers" | "rgd" => EnvMode::Markers,
        "auto" => EnvMode::Auto,
        other => {
            tracing::warn!(value = other, allowed = ?AGS_ENV_WORDS, "LARP_AGS: unrecognized value; using auto");
            EnvMode::Auto
        }
    }
}

fn env_mode() -> EnvMode {
    static MODE: OnceLock<EnvMode> = OnceLock::new();
    *MODE.get_or_init(|| parse_env(std::env::var_os("LARP_AGS").as_deref()))
}

#[inline]
fn should_probe_ags(vendor_id: u32, on_wine: bool, mode: EnvMode) -> bool {
    vendor_id == AMD_VENDOR_ID && !on_wine && mode != EnvMode::Disabled
}

/// Whether `LARP_AGS=markers` / `rgd` was requested (used by `host::names_on`
/// before the device is created, matching `aftermath::wanted`).
pub(crate) fn markers_wanted() -> bool {
    !crate::host::on_wine() && env_mode() == EnvMode::Markers
}

/// Fast-path gate: whether AGS user markers are live on the host device.
#[inline]
pub(crate) fn markers_enabled() -> bool {
    MARKERS_ACTIVE.load(Ordering::Relaxed)
}

/// Enables AGS user markers if an AGS device with `userMarkers` support is live
/// and PIX is attached dynamically.
pub(crate) fn sync_markers_with_pix() {
    if let Some(ags) = ACTIVE.get()
        && ags.user_markers_supported
        && crate::pix::capturing()
    {
        MARKERS_ACTIVE.store(true, Ordering::Release);
    }
}

/// Returns native AMD GPU metadata queried via `AGSGPUInfo`, if available.
pub(crate) fn gpu_info() -> Option<&'static GpuInfo> {
    ACTIVE.get()?.gpu_info.as_ref()
}

/// Returns the native AMD `AGSAsicFamily` detected by AGS, if available.
pub(crate) fn asic_family() -> Option<AsicFamily> {
    let family = gpu_info()?.asic_family;
    (family != AsicFamily::Unknown).then_some(family)
}

fn candidate_dll_paths(env_path: Option<&OsStr>, exe_dir: Option<&Path>) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Some(custom) = env_path.filter(|v| !v.is_empty()) {
        let p = PathBuf::from(custom);
        if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("dll")) {
            paths.push(p);
        } else {
            paths.push(p.join(DLL_NAME));
        }
    }
    if let Some(dir) = exe_dir {
        paths.push(dir.join(DLL_NAME));
        paths.push(dir.join("amd").join(DLL_NAME));
        paths.push(dir.join("fsr").join(DLL_NAME));
    }
    paths
}

fn load_ags_from_paths(
    candidates: &[PathBuf],
    search_system: bool,
    mode: EnvMode,
) -> Option<(HMODULE, Exports, PathBuf)> {
    let mut loaded: Option<(HMODULE, PathBuf)> = None;
    for path in candidates {
        if !path.is_file() {
            continue;
        }
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
        // SAFETY: NUL-terminated path to an existing DLL file.
        let module = unsafe {
            LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH)
        };
        if !module.is_null() {
            loaded = Some((module, path.clone()));
            break;
        }
    }

    if loaded.is_none() && search_system {
        let wide: Vec<u16> = OsStr::new(DLL_NAME).encode_wide().chain(Some(0)).collect();
        // SAFETY: NUL-terminated DLL filename on standard Windows search path.
        let module = unsafe { LoadLibraryW(wide.as_ptr()) };
        if !module.is_null() {
            loaded = Some((module, PathBuf::from(DLL_NAME)));
        }
    }

    let Some((module, path)) = loaded else {
        if matches!(mode, EnvMode::Enabled | EnvMode::Markers) {
            tracing::warn!(
                dll = DLL_NAME,
                "AGS: {DLL_NAME} not found (set LARP_AGS_PATH or place it beside larp.exe / amd / fsr); falling back to standard D3D12CreateDevice"
            );
        } else {
            tracing::debug!(
                dll = DLL_NAME,
                "AGS: {DLL_NAME} not present; using standard D3D12CreateDevice"
            );
        }
        return None;
    };

    macro_rules! export {
        ($name:literal) => {{
            // SAFETY: NUL-terminated ASCII export name on the freshly loaded module.
            match unsafe { GetProcAddress(module, concat!($name, "\0").as_ptr()) } {
                // SAFETY: export matches the exact C signature in `amd_ags.h`.
                Some(proc) => unsafe { std::mem::transmute(proc) },
                None => {
                    tracing::warn!(
                        path = %path.display(),
                        export = $name,
                        "AGS: DLL is missing required export; falling back to standard D3D12CreateDevice"
                    );
                    // SAFETY: balances the load above.
                    unsafe {
                        let _ = FreeLibrary(module);
                    }
                    return None;
                }
            }
        }};
    }

    let exports = Exports {
        get_version_number: export!("agsGetVersionNumber"),
        initialize: export!("agsInitialize"),
        deinitialize: export!("agsDeInitialize"),
        create_device: export!("agsDriverExtensionsDX12_CreateDevice"),
        destroy_device: export!("agsDriverExtensionsDX12_DestroyDevice"),
        push_marker: export!("agsDriverExtensionsDX12_PushMarker"),
        pop_marker: export!("agsDriverExtensionsDX12_PopMarker"),
        set_marker: export!("agsDriverExtensionsDX12_SetMarker"),
    };
    Some((module, exports, path))
}

fn load_ags_dll(mode: EnvMode) -> Option<(HMODULE, Exports, PathBuf)> {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let env_path = std::env::var_os("LARP_AGS_PATH");
    let candidates = candidate_dll_paths(env_path.as_deref(), exe_dir.as_deref());
    load_ags_from_paths(&candidates, true, mode)
}

unsafe fn cstr_to_string(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY: valid NUL-terminated C string returned by AGS.
    unsafe { CStr::from_ptr(ptr) }.to_string_lossy().trim().to_owned()
}

fn match_ags_device(
    gpu_info: &AgsGpuInfo,
    vendor_id: u32,
    device_id: u32,
    revision_id: u32,
) -> Option<GpuInfo> {
    if gpu_info.devices.is_null() || gpu_info.num_devices <= 0 {
        return None;
    }
    // SAFETY: `agsInitialize` populated `num_devices` contiguous `AgsDeviceInfo` records.
    let devices = unsafe { std::slice::from_raw_parts(gpu_info.devices, gpu_info.num_devices as usize) };
    let chosen = devices
        .iter()
        .find(|d| {
            d.vendor_id as u32 == vendor_id
                && d.device_id as u32 == device_id
                && d.revision_id as u32 == revision_id
        })
        .or_else(|| {
            devices
                .iter()
                .find(|d| d.vendor_id as u32 == vendor_id && d.device_id as u32 == device_id)
        })
        .or_else(|| devices.iter().find(|d| d.vendor_id as u32 == AMD_VENDOR_ID))?;

    // SAFETY: strings owned by `AGSContext`, copied into Rust `String`s immediately.
    let (adapter_string, driver_version, radeon_software_version) = unsafe {
        (
            cstr_to_string(chosen.adapter_string),
            cstr_to_string(gpu_info.driver_version),
            cstr_to_string(gpu_info.radeon_software_version),
        )
    };

    Some(GpuInfo {
        adapter_string,
        asic_family: AsicFamily::from_raw(chosen.asic_family),
        is_apu: (chosen.flags & (1 << 0)) != 0,
        is_external: (chosen.flags & (1 << 2)) != 0,
        vendor_id: chosen.vendor_id as u32,
        device_id: chosen.device_id as u32,
        revision_id: chosen.revision_id as u32,
        num_cus: chosen.num_cus.max(0) as u32,
        num_wgps: chosen.num_wgps.max(0) as u32,
        num_rops: chosen.num_rops.max(0) as u32,
        core_clock_mhz: chosen.core_clock.max(0) as u32,
        memory_clock_mhz: chosen.memory_clock.max(0) as u32,
        memory_bandwidth_mb_s: chosen.memory_bandwidth.max(0) as u32,
        tera_flops: chosen.tera_flops.max(0.0),
        local_memory_bytes: chosen.local_memory_in_bytes,
        shared_memory_bytes: chosen.shared_memory_in_bytes,
        driver_version,
        radeon_software_version,
    })
}

/// Attempts to create a D3D12 device on an AMD adapter via
/// `agsDriverExtensionsDX12_CreateDevice`.
///
/// Returns `None` immediately on non-AMD adapters, on Wine, when `LARP_AGS=0`,
/// or when `amd_ags_x64.dll` is absent or refuses device creation, so the caller
/// falls back transparently to `D3D12CreateDevice`.
pub(crate) fn try_create_device(
    adapter: &IDXGIAdapter1,
    vendor_id: u32,
    device_id: u32,
    revision_id: u32,
    feature_level: D3D_FEATURE_LEVEL,
) -> Option<PendingDevice> {
    let mode = env_mode();
    if !should_probe_ags(vendor_id, crate::host::on_wine(), mode) {
        return None;
    }

    let (module, exports, dll_path) = load_ags_dll(mode)?;

    // SAFETY: `agsGetVersionNumber` takes no arguments and returns the packed version word.
    let dll_version = unsafe { (exports.get_version_number)() } as u32;
    if version_major(dll_version) != AGS_SUPPORTED_MAJOR {
        tracing::warn!(
            path = %dll_path.display(),
            major = version_major(dll_version),
            minor = version_minor(dll_version),
            patch = version_patch(dll_version),
            "AGS: unsupported DLL major version (expected {AGS_SUPPORTED_MAJOR}.x); falling back to D3D12CreateDevice"
        );
        // SAFETY: balances the `LoadLibrary*` call above; no AGS context was created.
        unsafe {
            let _ = FreeLibrary(module);
        }
        return None;
    }

    let mut context: *mut c_void = std::ptr::null_mut();
    let mut raw_gpu_info = AgsGpuInfo {
        driver_version: std::ptr::null(),
        radeon_software_version: std::ptr::null(),
        num_devices: 0,
        devices: std::ptr::null_mut(),
    };
    // SAFETY: `dll_version` matches the verified AGS 6.x binary; out-params live on the stack.
    let init_rc = unsafe {
        (exports.initialize)(
            dll_version as c_int,
            std::ptr::null(),
            &mut context,
            &mut raw_gpu_info,
        )
    };
    if init_rc != AGS_SUCCESS || context.is_null() {
        tracing::warn!(
            code = init_rc,
            name = return_code_name(init_rc),
            "AGS: agsInitialize failed; falling back to D3D12CreateDevice"
        );
        // SAFETY: balances the `LoadLibrary*` call above.
        unsafe {
            let _ = FreeLibrary(module);
        }
        return None;
    }

    let gpu_info = match_ags_device(&raw_gpu_info, vendor_id, device_id, revision_id);

    let app_name: Vec<u16> = "larp\0".encode_utf16().collect();
    let engine_name: Vec<u16> = "larp-gpu\0".encode_utf16().collect();
    let version = parse_pkg_version(env!("CARGO_PKG_VERSION"));

    let creation_params = AgsDx12DeviceCreationParams {
        p_adapter: adapter.as_raw(),
        iid: ID3D12Device::IID,
        feature_level,
    };
    let extension_params = AgsDx12ExtensionParams {
        p_app_name: app_name.as_ptr(),
        p_engine_name: engine_name.as_ptr(),
        app_version: version,
        engine_version: version,
        uav_slot: 0,
    };
    let mut returned = AgsDx12ReturnedParams::default();

    // SAFETY: `context` is live, `adapter` derives from `IDXGIAdapter`, and all
    // pointed-to parameters outlive the call.
    let create_rc = unsafe {
        (exports.create_device)(context, &creation_params, &extension_params, &mut returned)
    };
    if create_rc != AGS_SUCCESS || returned.p_device.is_null() {
        tracing::warn!(
            code = create_rc,
            name = return_code_name(create_rc),
            "AGS: agsDriverExtensionsDX12_CreateDevice failed; falling back to D3D12CreateDevice"
        );
        // SAFETY: `context` was created above and no device was returned.
        unsafe {
            let _ = (exports.deinitialize)(context);
            let _ = FreeLibrary(module);
        }
        return None;
    }

    // SAFETY: `returned.p_device` is a non-null owning `ID3D12Device` COM reference.
    let device = unsafe { ID3D12Device::from_raw(returned.p_device) };
    Some(PendingDevice {
        device: Some(device),
        context,
        module,
        exports,
        gpu_info,
        extensions_supported: returned.extensions_supported,
        ags_version: dll_version,
        dll_path,
    })
}

fn with_utf8_nul<R>(text: &str, f: impl FnOnce(*const c_char) -> R) -> R {
    thread_local! {
        static SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    }
    SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        buf.clear();
        for &b in text.as_bytes().iter().take(MAX_MARKER_BYTES) {
            if b != 0 {
                buf.push(b);
            }
        }
        buf.push(0);
        f(buf.as_ptr().cast())
    })
}

/// Pushes an AGS RGD/RGP user marker scope onto `list` when AGS markers are active.
#[inline]
pub(crate) fn push_marker(list: &ID3D12GraphicsCommandList, name: &str) {
    if !markers_enabled() {
        return;
    }
    let Some(ags) = ACTIVE.get() else { return };
    with_utf8_nul(name, |cstr| {
        // SAFETY: live `AGSContext`, open command list, NUL-terminated UTF-8 string.
        let _ = unsafe { (ags.exports.push_marker)(ags.context, list.as_raw(), cstr) };
    });
}

/// Pops an AGS RGD/RGP user marker scope from `list` when AGS markers are active.
#[inline]
pub(crate) fn pop_marker(list: &ID3D12GraphicsCommandList) {
    if !markers_enabled() {
        return;
    }
    let Some(ags) = ACTIVE.get() else { return };
    // SAFETY: live `AGSContext` and open command list.
    let _ = unsafe { (ags.exports.pop_marker)(ags.context, list.as_raw()) };
}

/// Inserts a single-event AGS RGD/RGP user marker onto `list` when AGS markers are active.
#[inline]
pub(crate) fn set_marker(list: &ID3D12GraphicsCommandList, name: &str) {
    if !markers_enabled() {
        return;
    }
    let Some(ags) = ACTIVE.get() else { return };
    with_utf8_nul(name, |cstr| {
        // SAFETY: live `AGSContext`, open command list, NUL-terminated UTF-8 string.
        let _ = unsafe { (ags.exports.set_marker)(ags.context, list.as_raw(), cstr) };
    });
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    #[test]
    fn version_packing_matches_ags_macro() {
        let v = make_version(6, 3, 1);
        assert_eq!(v, (6 << 22) | (3 << 12) | 1);
        assert_eq!(version_major(v), 6);
        assert_eq!(version_minor(v), 3);
        assert_eq!(version_patch(v), 1);
        assert_eq!(parse_pkg_version("1.3.0"), make_version(1, 3, 0));
        assert_eq!(parse_pkg_version("3.5.0-rc.1"), make_version(3, 5, 0));
        assert_eq!(parse_pkg_version("invalid"), AGS_UNSPECIFIED_VERSION);
    }

    #[test]
    fn missing_dll_and_vendor_guards_fall_back_gracefully() {
        assert!(!should_probe_ags(0x10DE, false, EnvMode::Auto));
        assert!(!should_probe_ags(0x8086, false, EnvMode::Enabled));
        assert!(!should_probe_ags(AMD_VENDOR_ID, true, EnvMode::Auto));
        assert!(!should_probe_ags(AMD_VENDOR_ID, false, EnvMode::Disabled));
        assert!(should_probe_ags(AMD_VENDOR_ID, false, EnvMode::Auto));
        assert!(should_probe_ags(AMD_VENDOR_ID, false, EnvMode::Enabled));
        assert!(should_probe_ags(AMD_VENDOR_ID, false, EnvMode::Markers));

        let missing = [PathBuf::from(r"Z:\nonexistent-larp-ags-dir\amd_ags_x64.dll")];
        assert!(load_ags_from_paths(&missing, false, EnvMode::Auto).is_none());
        assert!(load_ags_from_paths(&missing, false, EnvMode::Enabled).is_none());
        assert!(load_ags_from_paths(&[], false, EnvMode::Auto).is_none());
    }

    #[test]
    fn env_parsing_and_candidate_paths() {
        assert_eq!(parse_env(None), EnvMode::Auto);
        assert_eq!(parse_env(Some(OsStr::new(""))), EnvMode::Auto);
        assert_eq!(parse_env(Some(OsStr::new("auto"))), EnvMode::Auto);
        assert_eq!(parse_env(Some(OsStr::new("0"))), EnvMode::Disabled);
        assert_eq!(parse_env(Some(OsStr::new("off"))), EnvMode::Disabled);
        assert_eq!(parse_env(Some(OsStr::new("1"))), EnvMode::Enabled);
        assert_eq!(parse_env(Some(OsStr::new("on"))), EnvMode::Enabled);
        assert_eq!(parse_env(Some(OsStr::new("markers"))), EnvMode::Markers);
        assert_eq!(parse_env(Some(OsStr::new("RGD"))), EnvMode::Markers);

        let exe = Path::new(r"C:\larp\bin");
        let dir_paths = candidate_dll_paths(Some(OsStr::new(r"C:\sdk\ags")), Some(exe));
        assert_eq!(dir_paths[0], PathBuf::from(r"C:\sdk\ags\amd_ags_x64.dll"));
        assert_eq!(dir_paths[1], PathBuf::from(r"C:\larp\bin\amd_ags_x64.dll"));
        assert_eq!(dir_paths[2], PathBuf::from(r"C:\larp\bin\amd\amd_ags_x64.dll"));
        assert_eq!(dir_paths[3], PathBuf::from(r"C:\larp\bin\fsr\amd_ags_x64.dll"));

        let file_paths = candidate_dll_paths(Some(OsStr::new(r"C:\sdk\custom_ags.dll")), None);
        assert_eq!(file_paths, vec![PathBuf::from(r"C:\sdk\custom_ags.dll")]);
    }

    #[test]
    fn match_ags_device_prefers_exact_revision_and_extracts_fields() {
        let name = c"AMD Radeon RX 9070 XT";
        let driver = c"25.10.01.02-250301a";
        let adrenalin = c"25.3.1";
        let mut raw_devices = [AgsDeviceInfo {
            adapter_string: name.as_ptr(),
            asic_family: 10,
            flags: 0,
            vendor_id: 0x1002,
            device_id: 0x7550,
            revision_id: 0xC0,
            num_cus: 64,
            num_wgps: 32,
            num_rops: 128,
            core_clock: 2970,
            memory_clock: 2518,
            memory_bandwidth: 644_000,
            tera_flops: 48.7,
            local_memory_in_bytes: 16 << 30,
            shared_memory_in_bytes: 16 << 30,
            num_displays: 1,
            displays: std::ptr::null_mut(),
            eyefinity_enabled: 0,
            eyefinity_grid_width: 0,
            eyefinity_grid_height: 0,
            eyefinity_resolution_x: 0,
            eyefinity_resolution_y: 0,
            eyefinity_bezel_compensated: 0,
            adl_adapter_index: 0,
            reserved: 0,
        }];
        let gpu = AgsGpuInfo {
            driver_version: driver.as_ptr(),
            radeon_software_version: adrenalin.as_ptr(),
            num_devices: 1,
            devices: raw_devices.as_mut_ptr(),
        };
        let info = match_ags_device(&gpu, 0x1002, 0x7550, 0xC0).expect("matched");
        assert_eq!(info.asic_family, AsicFamily::Rdna4);
        assert_eq!(info.num_cus, 64);
        assert_eq!(info.num_wgps, 32);
        assert_eq!(info.local_memory_bytes, 16 << 30);
        assert_eq!(info.radeon_software_version, "25.3.1");
        assert_eq!(info.summary(), "RDNA4, 64 CUs / 32 WGPs, Adrenalin 25.3.1");
    }

    #[test]
    fn destroy_raw_device_orders_destroy_before_deinit() {
        static STEP: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "C" fn fake_destroy(
            ctx: *mut c_void,
            dev: *mut c_void,
            refs: *mut u32,
        ) -> c_int {
            assert_eq!(ctx as usize, 0x1111);
            assert_eq!(dev as usize, 0x2222);
            assert_eq!(STEP.fetch_add(1, Ordering::SeqCst), 0);
            unsafe { *refs = 0 };
            AGS_SUCCESS
        }
        unsafe extern "C" fn fake_deinit(ctx: *mut c_void) -> c_int {
            assert_eq!(ctx as usize, 0x1111);
            assert_eq!(STEP.fetch_add(1, Ordering::SeqCst), 1);
            AGS_SUCCESS
        }
        STEP.store(0, Ordering::SeqCst);
        let refs = unsafe {
            destroy_raw_device(fake_destroy, fake_deinit, 0x1111 as *mut c_void, 0x2222 as *mut c_void)
        };
        assert_eq!(refs, 0);
        assert_eq!(STEP.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn with_utf8_nul_strips_interior_nuls_and_terminates() {
        with_utf8_nul("pass\0inner", |ptr| {
            // SAFETY: `with_utf8_nul` guarantees NUL termination.
            let s = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap();
            assert_eq!(s, "passinner");
        });
    }
}
