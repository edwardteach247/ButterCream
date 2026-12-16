//! Dynamic loader for Intel Graphics Extensions (`igdext64.dll`), strictly
//! gated to native Windows Intel Arc (`vendor == 0x8086 && !on_wine()`) so
//! NVIDIA, AMD, and Wine paths incur zero overhead (`52-larp-on-arc 806dd0b`).
//!
//! Capabilities:
//! - Alchemist emulated 64-bit typed atomics (`LARP_TYPED_ATOMIC64=1` via
//!   `_INTC_D3D12_SetFeatureSupport`, fixing 109 refused glass/hair/alpha PSOs).
//! - Write-only CPU-Visible VRAM (`LARP_INTEL_CVV`) via `_INTC_D3D12_CreateCommittedResource1`.
//! - Fast Stage-1 / Stage-2 PSO cached blob extraction (`_INTC_D3D12_GetCachedBlob`).
//! - Hardware capability probing (`XMXEnabled` for Intel XeSS-SR XMX offload).
//!
//! Never bundles or redistributes `igdext64.dll`: discovers it dynamically next
//! to the loaded Intel D3D12 UMD driver (or `DriverStore` / `System32` /
//! `LARP_IGDEXT_PATH`). ABI matches Intel `GameTechDev/d3dext-sdk` `igdext.h`.

#![allow(dead_code)]

use std::ffi::{CStr, c_void};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, Interface};
use windows_sys::Win32::Foundation::{GetLastError, HMODULE};
use windows_sys::Win32::System::LibraryLoader::{
    GetModuleFileNameW, GetModuleHandleW, GetProcAddress, LOAD_WITH_ALTERED_SEARCH_PATH,
    LoadLibraryExW, LoadLibraryW,
};
use windows_sys::Win32::System::ProcessStatus::EnumProcessModules;
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const MIN_REBAR_TOTAL_BYTES: u64 = 1 << 30;
const MIN_REBAR_FREE_HEADROOM: u64 = 256 << 20;
const INTEL_VENDOR_ID: u32 = 0x8086;

#[repr(C)]
pub(crate) struct IntcExtensionContext {
    _opaque: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct IntcExtensionVersion {
    pub(crate) hw_feature_level: u32,
    pub(crate) api_version: u32,
    pub(crate) revision: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct IntcDeviceInfo {
    pub(crate) gpu_max_freq: u32,
    pub(crate) gpu_min_freq: u32,
    pub(crate) gt_generation: u32,
    pub(crate) eu_count: u32,
    pub(crate) package_tdp: u32,
    pub(crate) max_fill_rate: u32,
    pub(crate) gt_generation_name: [u16; 64],
}

impl Default for IntcDeviceInfo {
    fn default() -> Self {
        // SAFETY: plain POD integer array.
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct IntcDeviceInfo1 {
    pub(crate) base: IntcDeviceInfo,
    pub(crate) gmd_id: u32,
    pub(crate) xe_cores_count: u32,
}

impl Default for IntcDeviceInfo1 {
    fn default() -> Self {
        // SAFETY: plain POD fields.
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
pub(crate) struct IntcExtensionInfo {
    pub(crate) requested_extension_version: IntcExtensionVersion,
    pub(crate) intel_device_info: IntcDeviceInfo,
    pub(crate) device_driver_desc: *const u16,
    pub(crate) device_driver_version: *const u16,
    pub(crate) device_driver_build_number: u32,
}

impl Default for IntcExtensionInfo {
    fn default() -> Self {
        // SAFETY: plain POD fields + null pointers.
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
pub(crate) struct IntcExtensionInfo1 {
    pub(crate) requested_extension_version: IntcExtensionVersion,
    pub(crate) intel_device_info: IntcDeviceInfo1,
    pub(crate) device_driver_desc: *const u16,
    pub(crate) device_driver_version: *const u16,
    pub(crate) device_driver_build_number: u32,
}

impl Default for IntcExtensionInfo1 {
    fn default() -> Self {
        // SAFETY: plain POD fields + null pointers.
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub(crate) struct IntcAppInfoVersion {
    pub(crate) major: u32,
    pub(crate) minor: u32,
    pub(crate) patch: u32,
    pub(crate) reserved: u32,
}

#[repr(C)]
pub(crate) struct IntcExtensionAppInfo1 {
    pub(crate) application_name: *const u16,
    pub(crate) application_version: IntcAppInfoVersion,
    pub(crate) engine_name: *const u16,
    pub(crate) engine_version: IntcAppInfoVersion,
}

#[repr(C)]
pub(crate) struct IntcD3d12ResourceDesc {
    pub(crate) d3d12_desc: *const D3D12_RESOURCE_DESC,
    pub(crate) texture2d_array_mip_pack: i32,
}

#[repr(C)]
pub(crate) struct IntcD3d12ResourceDesc0001 {
    pub(crate) base: IntcD3d12ResourceDesc,
    pub(crate) emulated_typed_64bit_atomics: i32,
}

#[repr(C)]
pub(crate) struct IntcD3d12ResourceDesc0002 {
    pub(crate) base: IntcD3d12ResourceDesc0001,
    pub(crate) resource_flag_cpu_visible_video_memory: i32,
}

pub(crate) const INTC_D3D12_FEATURE_D3D12_OPTIONS1: u32 = 0;

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub(crate) struct IntcD3d12FeatureDataOptions1 {
    pub(crate) xmx_enabled: i32,
    pub(crate) dl_boost_enabled: i32,
    pub(crate) emulated_typed_64bit_atomics: i32,
}

#[repr(C)]
struct IntcD3d12Feature {
    emulated_typed_64bit_atomics: i32,
}

pub(crate) const INTC_CACHED_BLOB_FLAG_NONE: u32 = 0;
pub(crate) const INTC_CACHED_BLOB_FLAG_STAGE_2: u32 = 1;
pub(crate) const INTC_CACHED_BLOB_FLAG_WAIT_FOR_READY: u32 = 2;

const _: () = assert!(size_of::<IntcExtensionVersion>() == 12);
const _: () = assert!(size_of::<IntcDeviceInfo>() == 152);
const _: () = assert!(size_of::<IntcDeviceInfo1>() == 160);
const _: () = assert!(size_of::<IntcExtensionInfo>() == 192);
const _: () = assert!(size_of::<IntcExtensionInfo1>() == 200);
const _: () = assert!(size_of::<IntcExtensionAppInfo1>() == 48);
const _: () = assert!(size_of::<IntcD3d12ResourceDesc>() == 16);
const _: () = assert!(size_of::<IntcD3d12ResourceDesc0001>() == 24);
const _: () = assert!(size_of::<IntcD3d12ResourceDesc0002>() == 32);
const _: () = assert!(
    std::mem::offset_of!(IntcD3d12ResourceDesc0002, resource_flag_cpu_visible_video_memory) == 24
);
const _: () = assert!(size_of::<IntcD3d12FeatureDataOptions1>() == 12);
const _: () = assert!(size_of::<IntcD3d12Feature>() == 4);

type FnGetSupportedVersions = unsafe extern "system" fn(
    device: *const c_void,
    versions: *mut IntcExtensionVersion,
    count: *mut u32,
) -> HRESULT;
type FnCreateContext1 = unsafe extern "system" fn(
    device: *const c_void,
    out_ctx: *mut *mut IntcExtensionContext,
    info: *mut IntcExtensionInfo,
    app_info: *const IntcExtensionAppInfo1,
) -> HRESULT;
type FnCreateContext2 = unsafe extern "system" fn(
    device: *const c_void,
    out_ctx: *mut *mut IntcExtensionContext,
    info: *mut IntcExtensionInfo1,
    app_info: *const IntcExtensionAppInfo1,
) -> HRESULT;
type FnDestroyContext = unsafe extern "system" fn(ctx: *mut *mut IntcExtensionContext) -> HRESULT;
type FnQueryCpuVisibleVidmem = unsafe extern "system" fn(
    ctx: *mut IntcExtensionContext,
    total_bytes: *mut u64,
    free_bytes: *mut u64,
);
type FnCreateCommittedResource1 = unsafe extern "system" fn(
    ctx: *mut IntcExtensionContext,
    heap_props: *const D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    desc: *const IntcD3d12ResourceDesc0002,
    initial_state: D3D12_RESOURCE_STATES,
    optimized_clear: *const D3D12_CLEAR_VALUE,
    riid: *const GUID,
    out_resource: *mut *mut c_void,
) -> HRESULT;
type FnCheckFeatureSupport = unsafe extern "system" fn(
    ctx: *mut IntcExtensionContext,
    feature: u32,
    data: *mut c_void,
    data_size: u32,
) -> HRESULT;
type FnGetCachedBlob = unsafe extern "system" fn(
    ctx: *mut IntcExtensionContext,
    pso: *const c_void,
    out_blob: *mut *mut c_void,
    flags: u32,
) -> HRESULT;
type FnSetFeatureSupport =
    unsafe extern "system" fn(ctx: *mut IntcExtensionContext, feature: *const IntcD3d12Feature) -> HRESULT;

pub(crate) struct IntelExtensionsLib {
    set_feature_support: Option<FnSetFeatureSupport>,
    _module: usize,
    path: PathBuf,
    get_supported_versions: FnGetSupportedVersions,
    create_context1: Option<FnCreateContext1>,
    create_context2: Option<FnCreateContext2>,
    destroy_context: FnDestroyContext,
    query_cpu_visible_vidmem: Option<FnQueryCpuVisibleVidmem>,
    create_committed_resource1: Option<FnCreateCommittedResource1>,
    check_feature_support: Option<FnCheckFeatureSupport>,
    get_cached_blob: Option<FnGetCachedBlob>,
}

// SAFETY: `igdext64.dll` stays loaded for the process lifetime and exports are process-global.
unsafe impl Send for IntelExtensionsLib {}
unsafe impl Sync for IntelExtensionsLib {}

fn wide_z(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn wide_path(p: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    p.as_os_str().encode_wide().chain(std::iter::once(0)).collect()
}

fn module_path(module: HMODULE) -> Option<PathBuf> {
    if module.is_null() {
        return None;
    }
    let mut buf = vec![0u16; 1024];
    // SAFETY: valid buffer and module handle.
    let len = unsafe { GetModuleFileNameW(module, buf.as_mut_ptr(), buf.len() as u32) } as usize;
    if len == 0 || len >= buf.len() {
        return None;
    }
    Some(PathBuf::from(String::from_utf16_lossy(&buf[..len])))
}

fn discover_igdext_paths() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(explicit) = std::env::var("LARP_IGDEXT_PATH") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_file() {
                out.push(p);
            } else if p.is_dir() {
                let dll = p.join("igdext64.dll");
                if dll.is_file() {
                    out.push(dll);
                }
            }
        }
    }

    const KNOWN_UMDS: [&str; 7] = [
        "igd12umd64.dll",
        "igd12um64xel.dll",
        "igd12um64xe.dll",
        "igd12dxva64.dll",
        "igd10iumd64.dll",
        "igc-default64.dll",
        "igc64.dll",
    ];
    for name in KNOWN_UMDS {
        let w = wide_z(name);
        // SAFETY: null-terminated UTF-16 module name.
        let h = unsafe { GetModuleHandleW(w.as_ptr()) };
        if let Some(p) = module_path(h)
            && let Some(dir) = p.parent()
        {
            let candidate = dir.join("igdext64.dll");
            if candidate.is_file() && !out.contains(&candidate) {
                out.push(candidate);
            }
        }
    }

    let mut mods = vec![std::ptr::null_mut(); 512];
    let mut needed = 0u32;
    // SAFETY: `GetCurrentProcess()` + valid output slice.
    let ok = unsafe {
        EnumProcessModules(
            GetCurrentProcess(),
            mods.as_mut_ptr(),
            (mods.len() * size_of::<HMODULE>()) as u32,
            &mut needed,
        )
    };
    if ok != 0 {
        let count = (needed as usize / size_of::<HMODULE>()).min(mods.len());
        for &m in &mods[..count] {
            if let Some(p) = module_path(m)
                && let Some(fname) = p.file_name().and_then(|n| n.to_str())
            {
                let lower = fname.to_ascii_lowercase();
                if (lower.starts_with("igd12") || lower.starts_with("igc") || lower.starts_with("igdgmm"))
                    && let Some(dir) = p.parent()
                {
                    let candidate = dir.join("igdext64.dll");
                    if candidate.is_file() && !out.contains(&candidate) {
                        out.push(candidate);
                    }
                }
            }
        }
    }

    if let Ok(windir) = std::env::var("SystemRoot").or_else(|_| std::env::var("WINDIR")) {
        let repo = PathBuf::from(windir)
            .join("System32")
            .join("DriverStore")
            .join("FileRepository");
        if let Ok(entries) = std::fs::read_dir(&repo) {
            let mut found: Vec<(std::time::SystemTime, PathBuf)> = entries
                .flatten()
                .filter_map(|e| {
                    let name = e.file_name().to_string_lossy().to_ascii_lowercase();
                    if !name.starts_with("iigd") {
                        return None;
                    }
                    let dll = e.path().join("igdext64.dll");
                    let meta = std::fs::metadata(&dll).ok()?;
                    let mtime = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
                    Some((mtime, dll))
                })
                .collect();
            found.sort_by_key(|b| std::cmp::Reverse(b.0));
            for (_, dll) in found {
                if !out.contains(&dll) {
                    out.push(dll);
                }
            }
        }
    }
    out
}

unsafe fn proc_addr<T>(module: HMODULE, symbol: &'static CStr) -> Option<T> {
    // SAFETY: `module` is live and `symbol` is a valid C string; `T` is a fn pointer.
    let raw = unsafe { GetProcAddress(module, symbol.as_ptr().cast()) }?;
    Some(unsafe { std::mem::transmute_copy::<_, T>(&raw) })
}

pub(crate) fn igdext_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_IGDEXT").is_none_or(|v| v != "0"))
}

pub(crate) fn cpu_visible_vram_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_INTEL_CVV").is_none_or(|v| v != "0"))
}

pub(crate) fn parse_typed_atomic64(raw: Option<&str>, is_alchemist_native: bool) -> bool {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => false,
        Some("1" | "on" | "true" | "yes") => true,
        _ => is_alchemist_native,
    }
}

pub(crate) fn load_extensions_library(vendor_id: u32) -> Option<&'static IntelExtensionsLib> {
    if crate::host::on_wine() || !igdext_enabled() || vendor_id != INTEL_VENDOR_ID {
        return None;
    }
    static LIB: OnceLock<Option<IntelExtensionsLib>> = OnceLock::new();
    LIB.get_or_init(|| {
        let mut handle: HMODULE = std::ptr::null_mut();
        let mut loaded_path = PathBuf::new();
        for path in discover_igdext_paths() {
            let w = wide_path(&path);
            // SAFETY: null-terminated path to installed Intel driver DLL.
            let h = unsafe { LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
            if !h.is_null() {
                handle = h;
                loaded_path = path;
                break;
            }
        }
        if handle.is_null() {
            let w = wide_z("igdext64.dll");
            // SAFETY: standard DLL search fallback.
            let h = unsafe { LoadLibraryW(w.as_ptr()) };
            if !h.is_null() {
                handle = h;
                loaded_path = module_path(h).unwrap_or_else(|| PathBuf::from("igdext64.dll"));
            }
        }
        if handle.is_null() {
            let err = unsafe { GetLastError() };
            tracing::info!(win32_error = err, "igdext64.dll not loaded; using standard D3D12 paths");
            return None;
        }
        // SAFETY: `handle` is a valid loaded `igdext64.dll`.
        unsafe {
            let get_supported_versions =
                proc_addr::<FnGetSupportedVersions>(handle, c"_INTC_D3D12_GetSupportedVersions")?;
            let destroy_context =
                proc_addr::<FnDestroyContext>(handle, c"_INTC_DestroyDeviceExtensionContext")?;
            let create_context2 =
                proc_addr::<FnCreateContext2>(handle, c"_INTC_D3D12_CreateDeviceExtensionContext2");
            let create_context1 =
                proc_addr::<FnCreateContext1>(handle, c"_INTC_D3D12_CreateDeviceExtensionContext1");
            if create_context2.is_none() && create_context1.is_none() {
                tracing::warn!(path = %loaded_path.display(), "igdext64.dll missing CreateDeviceExtensionContext");
                return None;
            }
            let query_cpu_visible_vidmem =
                proc_addr::<FnQueryCpuVisibleVidmem>(handle, c"_INTC_D3D12_QueryCpuVisibleVidmem");
            let create_committed_resource1 = proc_addr::<FnCreateCommittedResource1>(
                handle,
                c"_INTC_D3D12_CreateCommittedResource1",
            );
            let check_feature_support =
                proc_addr::<FnCheckFeatureSupport>(handle, c"_INTC_D3D12_CheckFeatureSupport");
            let get_cached_blob =
                proc_addr::<FnGetCachedBlob>(handle, c"_INTC_D3D12_GetCachedBlob");
            let set_feature_support =
                proc_addr::<FnSetFeatureSupport>(handle, c"_INTC_D3D12_SetFeatureSupport");
            tracing::info!(
                path = %loaded_path.display(),
                has_ctx2 = create_context2.is_some(),
                has_typed_atomic64 = set_feature_support.is_some(),
                has_cpu_visible_vram = query_cpu_visible_vidmem.is_some() && create_committed_resource1.is_some(),
                has_cached_blob = get_cached_blob.is_some(),
                "loaded Intel igdext64.dll dynamically"
            );
            Some(IntelExtensionsLib {
                set_feature_support,
                _module: handle as usize,
                path: loaded_path,
                get_supported_versions,
                create_context1,
                create_context2,
                destroy_context,
                query_cpu_visible_vidmem,
                create_committed_resource1,
                check_feature_support,
                get_cached_blob,
            })
        }
    })
    .as_ref()
}

struct RawExtCtx(*mut IntcExtensionContext);

// SAFETY: `IntelExtContext::ctx` wraps `RawExtCtx` in a `Mutex`.
unsafe impl Send for RawExtCtx {}

pub(crate) struct IntelExtContext {
    device: ID3D12Device,
    lib: &'static IntelExtensionsLib,
    ctx: Mutex<RawExtCtx>,
    rebar_ready: bool,
    cpu_visible_total_bytes: u64,
    xmx_enabled: bool,
}

impl Drop for IntelExtContext {
    fn drop(&mut self) {
        let raw = self.ctx.get_mut().unwrap_or_else(|e| e.into_inner());
        if !raw.0.is_null() {
            // SAFETY: exclusive `&mut self` on drop; valid context handle.
            let _ = unsafe { (self.lib.destroy_context)(&mut raw.0) };
            raw.0 = std::ptr::null_mut();
        }
    }
}

fn wide_ptr_to_string(ptr: *const u16) -> String {
    if ptr.is_null() {
        return String::new();
    }
    let mut len = 0usize;
    // SAFETY: NUL-terminated UTF-16 string from driver, capped at 512 chars.
    unsafe {
        while len < 512 && *ptr.add(len) != 0 {
            len += 1;
        }
        String::from_utf16_lossy(std::slice::from_raw_parts(ptr, len))
    }
}

/// Enables Intel's emulated 64-bit typed atomics before host `D3D12CreateDevice`
/// on native Windows Intel Alchemist (`0x8086:0x56xx`) when native typed 64-bit
/// atomics are absent (`LARP_TYPED_ATOMIC64=0` disables; `=1` forces on Intel).
/// No-op on NVIDIA, AMD, and Wine.
pub(crate) fn before_host_device(adapter: &windows::Win32::Graphics::Dxgi::IDXGIAdapter1) {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    if crate::host::on_wine() {
        return;
    }
    // SAFETY: plain DXGI query.
    let Ok(desc) = (unsafe { adapter.GetDesc1() }) else { return };
    if desc.VendorId != INTEL_VENDOR_ID {
        return;
    }
    let is_alchemist =
        crate::vendor::intel_gen_of(desc.VendorId, desc.DeviceId) == crate::vendor::IntelGen::Alchemist;
    if !parse_typed_atomic64(std::env::var("LARP_TYPED_ATOMIC64").ok().as_deref(), is_alchemist) {
        return;
    }
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: temporary probe device released before the real host device is created.
    if unsafe { D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
        return;
    }
    let Some(device) = device else { return };
    let mut native = D3D12_FEATURE_DATA_D3D12_OPTIONS9::default();
    // SAFETY: writes `native` of the given size.
    let asked = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS9,
            (&raw mut native).cast(),
            size_of_val(&native) as u32,
        )
    };
    if asked.is_ok() && native.AtomicInt64OnTypedResourceSupported.as_bool() {
        tracing::info!("64-bit atomics on typed resources: Intel GPU supports native typed atomic64");
        return;
    }
    let Some(context) = IntelExtContext::new(&device, desc.VendorId) else { return };
    let Some(set) = context.lib.set_feature_support else { return };
    let raw = context.ctx.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: live extension context and valid feature struct.
    let result = unsafe { set(raw.0, &IntcD3d12Feature { emulated_typed_64bit_atomics: 1 }) };
    drop(raw);
    tracing::info!(
        ?result,
        device_id = format_args!("{:#06x}", desc.DeviceId),
        "64-bit atomics on typed resources: Intel emulation requested via igdext64 (LARP_TYPED_ATOMIC64)"
    );
}

impl IntelExtContext {
    pub(crate) fn new(device: &ID3D12Device, vendor_id: u32) -> Option<Self> {
        let lib = load_extensions_library(vendor_id)?;
        let raw_dev = device.as_raw();

        let mut count = 0u32;
        // SAFETY: two-step count + fill query per `igdext.h`.
        let hr = unsafe { (lib.get_supported_versions)(raw_dev, std::ptr::null_mut(), &mut count) };
        if hr.is_err() || count == 0 {
            return None;
        }
        let mut versions = vec![IntcExtensionVersion::default(); count as usize];
        // SAFETY: `versions` has room for `count` elements.
        let hr = unsafe { (lib.get_supported_versions)(raw_dev, versions.as_mut_ptr(), &mut count) };
        if hr.is_err() || count == 0 {
            return None;
        }
        versions.truncate(count as usize);
        let chosen = versions
            .iter()
            .copied()
            .max_by_key(|v| (v.hw_feature_level, v.api_version, v.revision))?;

        let app_name = wide_z("ButterCreme");
        let engine_name = wide_z("larp-D3D12X");
        let app_info = IntcExtensionAppInfo1 {
            application_name: app_name.as_ptr(),
            application_version: IntcAppInfoVersion { major: 1, minor: 0, patch: 0, reserved: 0 },
            engine_name: engine_name.as_ptr(),
            engine_version: IntcAppInfoVersion { major: 1, minor: 0, patch: 0, reserved: 0 },
        };

        let mut ctx: *mut IntcExtensionContext = std::ptr::null_mut();
        let mut driver_ver = String::new();
        if let Some(create2) = lib.create_context2 {
            let mut info = IntcExtensionInfo1 { requested_extension_version: chosen, ..Default::default() };
            let hr = unsafe { create2(raw_dev, &mut ctx, &mut info, &app_info) };
            if hr.is_ok() && !ctx.is_null() {
                driver_ver = wide_ptr_to_string(info.device_driver_version);
            } else {
                ctx = std::ptr::null_mut();
            }
        }
        if ctx.is_null()
            && let Some(create1) = lib.create_context1
        {
            let mut info = IntcExtensionInfo { requested_extension_version: chosen, ..Default::default() };
            let hr = unsafe { create1(raw_dev, &mut ctx, &mut info, &app_info) };
            if hr.is_ok() && !ctx.is_null() {
                driver_ver = wide_ptr_to_string(info.device_driver_version);
            } else {
                ctx = std::ptr::null_mut();
            }
        }
        if ctx.is_null() {
            return None;
        }

        let (mut total, mut free) = (0u64, 0u64);
        if let Some(query) = lib.query_cpu_visible_vidmem {
            unsafe { query(ctx, &mut total, &mut free) };
        }
        let rebar_ready = cpu_visible_vram_enabled()
            && lib.create_committed_resource1.is_some()
            && total >= MIN_REBAR_TOTAL_BYTES
            && free >= MIN_REBAR_FREE_HEADROOM;

        let mut xmx_enabled = false;
        if let Some(check) = lib.check_feature_support {
            let mut o1 = IntcD3d12FeatureDataOptions1::default();
            if unsafe {
                check(
                    ctx,
                    INTC_D3D12_FEATURE_D3D12_OPTIONS1,
                    (&raw mut o1).cast(),
                    size_of::<IntcD3d12FeatureDataOptions1>() as u32,
                )
            }
            .is_ok()
            {
                xmx_enabled = o1.xmx_enabled != 0;
            }
        }

        tracing::info!(
            path = %lib.path.display(),
            driver = %driver_ver,
            xmx_enabled,
            rebar_ready,
            cpu_visible_total_mib = total >> 20,
            "Intel igdext64 extension context initialized"
        );
        Some(Self {
            device: device.clone(),
            lib,
            ctx: Mutex::new(RawExtCtx(ctx)),
            rebar_ready,
            cpu_visible_total_bytes: total,
            xmx_enabled,
        })
    }

    fn device_removed(&self) -> bool {
        unsafe { self.device.GetDeviceRemovedReason() }.is_err()
    }

    pub(crate) fn rebar_ready(&self) -> bool {
        self.rebar_ready
    }

    pub(crate) fn cpu_visible_total_bytes(&self) -> u64 {
        self.cpu_visible_total_bytes
    }

    pub(crate) fn xmx_enabled(&self) -> bool {
        self.xmx_enabled
    }

    pub(crate) fn supports_cached_blob(&self) -> bool {
        self.lib.get_cached_blob.is_some()
    }

    pub(crate) fn get_cached_blob(
        &self,
        pso: &ID3D12PipelineState,
        flags: u32,
    ) -> windows::core::Result<Vec<u8>> {
        if self.device_removed() {
            return Err(windows::core::Error::from_hresult(
                windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED,
            ));
        }
        let Some(get_blob) = self.lib.get_cached_blob else {
            return Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_NOINTERFACE));
        };
        let mut raw_blob: *mut c_void = std::ptr::null_mut();
        let hr = {
            let guard = self.ctx.lock().unwrap_or_else(|e| e.into_inner());
            if guard.0.is_null() {
                return Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL));
            }
            unsafe { get_blob(guard.0, pso.as_raw(), &mut raw_blob, flags) }
        };
        if hr.is_err() || raw_blob.is_null() {
            return Err(windows::core::Error::from_hresult(hr));
        }
        let blob = unsafe { ID3DBlob::from_raw(raw_blob) };
        unsafe {
            let ptr = blob.GetBufferPointer().cast::<u8>();
            let len = blob.GetBufferSize();
            if ptr.is_null() || len == 0 {
                return Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL));
            }
            Ok(std::slice::from_raw_parts(ptr, len).to_vec())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_atomic64_defaults_on_for_alchemist_and_respects_overrides() {
        assert!(parse_typed_atomic64(None, true));
        assert!(!parse_typed_atomic64(None, false));
        assert!(!parse_typed_atomic64(Some("0"), true));
        assert!(!parse_typed_atomic64(Some("off"), true));
        assert!(parse_typed_atomic64(Some("1"), false));
        assert!(parse_typed_atomic64(Some("true"), false));
    }

    #[test]
    fn non_intel_vendor_never_loads_igdext() {
        assert!(load_extensions_library(0x10DE).is_none());
        assert!(load_extensions_library(0x1002).is_none());
        assert!(load_extensions_library(0).is_none());
    }
}
