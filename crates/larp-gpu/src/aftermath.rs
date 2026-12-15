//! NVIDIA's Aftermath on Windows (`LARP_AFTERMATH=<folder>`): the card
//! driver's own record of a fault, taken by the program itself.
//!
//! For a device that asked, the driver keeps what the card was at when it
//! stopped: the kind of fault, the faulting address and the resource it
//! lay in (alive or destroyed, by the name the layer gave it,
//! `crate::host::names_on`), and the shaders that ran. NVIDIA's library
//! (`GFSDK_Aftermath_Lib.x64.dll` of the Aftermath SDK, whose headers are
//! the source of every declaration here: API version 2.27) asks for that
//! and is handed the record as a dump. Without the library the record goes
//! only to Nsight Graphics' crash-dump monitor, which must be installed and
//! running, with the driver's setting changed for the whole machine.
//!
//! The folder then holds, for a fault:
//! - `larp-<pid>-<date>_<time>.nv-gpudmp`: the dump, as Nsight Graphics
//!   opens it;
//! - the same name with `.json`: the dump decoded by the library, without
//!   the shaders' lines (that needs each shader's code by the driver's hash
//!   of it, which is not kept);
//! - `shader-<id>.nvdbg`: the driver's line tables of the shaders in the
//!   dump, which Nsight Graphics reads beside it.
//!
//! Built only with the `aftermath` feature. The library is looked for in
//! `LARP_AFTERMATH_PATH`, else beside the program. Nothing is loaded
//! without the switch. Not under Wine, where
//! D3D12 is vkd3d-proton and not NVIDIA's driver: the library loads there
//! and refuses to enable crash dumps (driver version not supported, in a
//! bare prefix of Proton's Wine).
//!
//! The driver's features asked for: resource tracking and the shaders'
//! debug information. Not its shader error reporting, with which the card
//! stops at reads it otherwise lets pass; not event markers, which the
//! layer does not set; not call stacks.

use std::ffi::{c_char, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12GraphicsCommandList};
use windows::core::Interface;
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

/// `GFSDK_Aftermath_Version_API`: the library refuses another.
const API: u32 = 0x21B;
const DLL: &str = "GFSDK_Aftermath_Lib.x64.dll";

/// `GFSDK_Aftermath_GpuCrashDumpWatchedApiFlags_DX`.
const WATCH_DX: u32 = 0x1;
/// `GFSDK_Aftermath_GpuCrashDumpFeatureFlags_DeferDebugInfoCallbacks`: the
/// library keeps the shaders' debug information and hands over, at a dump,
/// only that of the shaders in it (else one call for every shader the
/// driver compiles).
const DEFER_DEBUG_INFO: u32 = 0x1;
/// `GFSDK_Aftermath_FeatureFlags_EnableMarkers`.
const ENABLE_MARKERS: u32 = 0x1;
/// `GFSDK_Aftermath_FeatureFlags_EnableResourceTracking` and
/// `_GenerateShaderDebugInfo`.
const FEATURES: u32 = 0x2 | 0x8;
/// `GFSDK_Aftermath_GpuCrashDumpDecoderFlags_ALL_INFO` without
/// `_SHADER_MAPPING_INFO`.
const DECODE: u32 = 0x3FFF & !0x100;
/// `GFSDK_Aftermath_GpuCrashDumpDescriptionKey_ApplicationName`.
const KEY_APPLICATION: u32 = 0x1;

/// `GFSDK_Aftermath_CrashDump_Status`.
const NOT_STARTED: u32 = 0;
const COLLECTING_FAILED: u32 = 2;
const FINISHED: u32 = 4;
const UNKNOWN: u32 = 5;

/// How long after a dump the run is ended if nothing else ended it.
const END_S: u64 = 15;

/// `GFSDK_Aftermath_GpuCrashDumpCb` and `_ShaderDebugInfoCb`: the data, its
/// size, the user pointer.
type DataCb = unsafe extern "C" fn(*const c_void, u32, *mut c_void);
/// `PFN_GFSDK_Aftermath_AddGpuCrashDumpDescription`.
type AddDescription = unsafe extern "C" fn(u32, *const c_char);
/// `GFSDK_Aftermath_GpuCrashDumpDescriptionCb`.
type DescriptionCb = unsafe extern "C" fn(AddDescription, *mut c_void);

/// The library with crash dumps enabled, and the dumps' folder.
struct Lib {
    folder: PathBuf,
    /// `GFSDK_Aftermath_DX12_Initialize(version, flags, device)`.
    initialize: unsafe extern "C" fn(u32, u32, *mut c_void) -> u32,
    /// `GFSDK_Aftermath_GetCrashDumpStatus(out status)`.
    status: unsafe extern "C" fn(*mut u32) -> u32,
    /// `GFSDK_Aftermath_GetShaderDebugInfoIdentifier(version, data, size, out id)`.
    identifier: unsafe extern "C" fn(u32, *const c_void, u32, *mut [u64; 2]) -> u32,
    /// `GFSDK_Aftermath_GpuCrashDump_CreateDecoder(version, dump, size, out decoder)`.
    create_decoder: unsafe extern "C" fn(u32, *const c_void, u32, *mut *mut c_void) -> u32,
    /// `GFSDK_Aftermath_GpuCrashDump_DestroyDecoder(decoder)`.
    destroy_decoder: unsafe extern "C" fn(*mut c_void) -> u32,
    /// `GFSDK_Aftermath_GpuCrashDump_GenerateJSON(decoder, decoder flags,
    /// format flags, three lookup callbacks, user pointer, out size)`.
    generate_json: unsafe extern "C" fn(
        *mut c_void,
        u32,
        u32,
        *const c_void,
        *const c_void,
        *const c_void,
        *mut c_void,
        *mut u32,
    ) -> u32,
    /// `GFSDK_Aftermath_GpuCrashDump_GetJSON(decoder, buffer size, buffer)`.
    get_json: unsafe extern "C" fn(*mut c_void, u32, *mut c_char) -> u32,
    /// `GFSDK_Aftermath_DX12_CreateContextHandle(command_list, out handle)`.
    create_context: Option<unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> u32>,
    /// `GFSDK_Aftermath_ReleaseContextHandle(handle)`.
    release_context: Option<unsafe extern "C" fn(*mut c_void) -> u32>,
    /// `GFSDK_Aftermath_SetEventMarker(handle, data, size)`.
    set_event_marker: Option<unsafe extern "C" fn(*mut c_void, *const c_void, u32) -> u32>,
}

static LIB: OnceLock<Lib> = OnceLock::new();

/// The dumps' folder, if the switch is set and this is Windows itself.
fn folder() -> Option<&'static PathBuf> {
    static FOLDER: OnceLock<Option<PathBuf>> = OnceLock::new();
    FOLDER
        .get_or_init(|| {
            let folder = std::env::var_os("LARP_AFTERMATH").filter(|v| !v.is_empty())?;
            if crate::host::on_wine() {
                tracing::warn!("Aftermath (LARP_AFTERMATH): not under Wine; off");
                return None;
            }
            Some(PathBuf::from(folder))
        })
        .as_ref()
}

/// Whether Aftermath is asked for: host objects are then named
/// (`crate::host::names_on`).
pub(crate) fn wanted() -> bool {
    folder().is_some()
}

/// `GFSDK_Aftermath_SUCCEED`.
fn ok(result: u32) -> bool {
    result & 0xFFF0_0000 != 0xBAD0_0000
}

/// A `GFSDK_Aftermath_Result` for the log: the failures of enabling and
/// of the device's initialisation by name.
fn said(result: u32) -> String {
    let name = match result {
        0xBAD0_0001 => "the library is of another API version",
        0xBAD0_0003 => "not an NVIDIA card",
        0xBAD0_0007 => "the driver's NvAPI is too old",
        0xBAD0_0009 => "already initialised",
        0xBAD0_000B => "the driver failed to initialise it",
        0xBAD0_000C => "the driver is too old",
        0xBAD0_0014 => "this D3D12 runtime is not supported",
        0xBAD0_0015 => "a tool that intercepts D3D12 is in the process (PIX)",
        0xBAD0_0016 => "forced off for this user (registry, NVIDIA Corporation\\Nsight Aftermath\\ForceOff)",
        _ => "",
    };
    if name.is_empty() { format!("result {result:#x}") } else { format!("{name} (result {result:#x})") }
}

/// Loads the library and enables crash dumps, if the switch is set; says
/// why not. Before the host device is made: the library takes no device
/// made earlier.
pub(crate) fn enable() {
    let Some(folder) = folder() else { return };
    if let Err(error) = std::fs::create_dir_all(folder) {
        tracing::warn!(folder = %folder.display(), %error, "Aftermath: the dumps' folder cannot be made; off");
        return;
    }
    let path = match std::env::var_os("LARP_AFTERMATH_PATH").filter(|v| !v.is_empty()) {
        Some(dir) => PathBuf::from(dir).join(DLL),
        None => PathBuf::from(DLL),
    };
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
    // SAFETY: a null-terminated path.
    let module = unsafe { LoadLibraryW(wide.as_ptr()) };
    if module.is_null() {
        let error = std::io::Error::last_os_error();
        tracing::warn!(
            path = %path.display(),
            %error,
            "Aftermath: the library did not load (LARP_AFTERMATH_PATH names its folder, else it lies beside the program); off"
        );
        return;
    }
    // An export of the library as the function its header declares.
    macro_rules! export {
        ($name:literal) => {{
            // SAFETY: a null-terminated name, a module that stays loaded.
            match unsafe { GetProcAddress(module, concat!($name, "\0").as_ptr()) } {
                // SAFETY: the export has the signature the header gives
                // it, which the place this goes to declares.
                Some(export) => unsafe { std::mem::transmute(export) },
                None => {
                    tracing::warn!(path = %path.display(), "Aftermath: the library has no {}; off", $name);
                    return;
                }
            }
        }};
    }
    // Optional export of the library (returns None if absent).
    macro_rules! try_export {
        ($name:literal) => {{
            // SAFETY: a null-terminated name, a module that stays loaded.
            unsafe { GetProcAddress(module, concat!($name, "\0").as_ptr()) }
                // SAFETY: the export has the signature the header declares.
                .map(|export| unsafe { std::mem::transmute(export) })
        }};
    }
    // `GFSDK_Aftermath_EnableGpuCrashDumps(version, watched APIs, flags,
    // dump callback, debug information callback, description callback,
    // marker callback, user pointer)`.
    let enable: unsafe extern "C" fn(
        u32,
        u32,
        u32,
        Option<DataCb>,
        Option<DataCb>,
        Option<DescriptionCb>,
        *const c_void,
        *mut c_void,
    ) -> u32 = export!("GFSDK_Aftermath_EnableGpuCrashDumps");
    let lib = Lib {
        folder: folder.clone(),
        initialize: export!("GFSDK_Aftermath_DX12_Initialize"),
        status: export!("GFSDK_Aftermath_GetCrashDumpStatus"),
        identifier: export!("GFSDK_Aftermath_GetShaderDebugInfoIdentifier"),
        create_decoder: export!("GFSDK_Aftermath_GpuCrashDump_CreateDecoder"),
        destroy_decoder: export!("GFSDK_Aftermath_GpuCrashDump_DestroyDecoder"),
        generate_json: export!("GFSDK_Aftermath_GpuCrashDump_GenerateJSON"),
        get_json: export!("GFSDK_Aftermath_GpuCrashDump_GetJSON"),
        create_context: try_export!("GFSDK_Aftermath_DX12_CreateContextHandle"),
        release_context: try_export!("GFSDK_Aftermath_ReleaseContextHandle"),
        set_event_marker: try_export!("GFSDK_Aftermath_SetEventMarker"),
    };
    // SAFETY: the call as the header declares it; the callbacks are
    // functions of ours that live as long as the process. None comes
    // before a device has faulted, by when `LIB` is set.
    let result = unsafe {
        enable(
            API,
            WATCH_DX,
            DEFER_DEBUG_INFO,
            Some(on_dump),
            Some(on_debug_info),
            Some(on_description),
            std::ptr::null(),
            std::ptr::null_mut(),
        )
    };
    if !ok(result) {
        tracing::warn!("Aftermath: crash dumps were not enabled: {}; off", said(result));
        return;
    }
    let _ = LIB.set(lib);
}

/// Asks the driver for its features on the host device, just made (the
/// driver tracks the resources made after this).
pub(crate) fn initialize(device: &ID3D12Device) {
    let Some(lib) = LIB.get() else { return };
    let markers_ready = lib.create_context.is_some()
        && lib.release_context.is_some()
        && lib.set_event_marker.is_some();
    let flags = if markers_ready { FEATURES | ENABLE_MARKERS } else { FEATURES };
    // SAFETY: the call as the header declares it, on a live device.
    let result = unsafe { (lib.initialize)(API, flags, device.as_raw()) };
    if ok(result) {
        tracing::debug!(
            folder = %lib.folder.display(),
            markers = markers_ready,
            "Aftermath: on; the driver tracks resources, event markers, and shader debug info, and a fault's dump goes to the folder"
        );
    } else {
        tracing::warn!(
            "Aftermath: the device did not take it: {}; a dump, if one comes, has the fault alone",
            said(result)
        );
    }
}

/// Injects an Aftermath GPU breadcrumb event marker onto an open DX12 command
/// list (mirrors `LARP_PIX_MARKERS=1` when `LARP_AFTERMATH` is active).
/// No-op when Aftermath is not enabled or the marker exports are absent.
pub(crate) fn set_event_marker(list: &ID3D12GraphicsCommandList, name: &str) {
    let Some(lib) = LIB.get() else { return };
    let (Some(create_ctx), Some(release_ctx), Some(set_marker)) =
        (lib.create_context, lib.release_context, lib.set_event_marker)
    else {
        return;
    };
    let mut ctx: *mut c_void = std::ptr::null_mut();
    // SAFETY: `list` is a live open DX12 command list; handle is released immediately below.
    let r = unsafe { create_ctx(list.as_raw(), &mut ctx) };
    if !ok(r) || ctx.is_null() {
        return;
    }
    let mut buf = [0u8; 128];
    let n = name.len().min(buf.len() - 1);
    buf[..n].copy_from_slice(&name.as_bytes()[..n]);
    buf[n] = 0;
    // SAFETY: `ctx` is a valid Aftermath context handle and `buf` holds a NUL-terminated UTF-8 string
    // copied inline by Aftermath (`size > 0`).
    unsafe {
        let _ = set_marker(ctx, buf.as_ptr().cast(), (n + 1) as u32);
        let _ = release_ctx(ctx);
    }
}

/// After the host device was found removed: waits until the driver has
/// handed its dump over and [`on_dump`] has written it, so that the
/// process does not end under it. 10 s for the driver to say it saw a
/// fault of the card (a device removed for another reason has none), then
/// 30 s for the dump.
pub(crate) fn wait_dump() {
    let Some(lib) = LIB.get() else { return };
    let began = Instant::now();
    let mut status = UNKNOWN;
    loop {
        // SAFETY: the call as the header declares it.
        let result = unsafe { (lib.status)(&mut status) };
        if !ok(result) {
            tracing::error!("Aftermath: the dump's state was not said: {}", said(result));
            return;
        }
        let limit = if status == NOT_STARTED || status == UNKNOWN { 10 } else { 30 };
        if status == FINISHED || status == COLLECTING_FAILED || began.elapsed() > Duration::from_secs(limit) {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    match status {
        // Said by `on_dump`.
        FINISHED => {}
        COLLECTING_FAILED => tracing::error!("Aftermath: the driver could not collect its dump"),
        NOT_STARTED | UNKNOWN => tracing::error!("Aftermath: no dump, the driver named no fault of the card in 10 s"),
        _ => tracing::error!("Aftermath: the dump was not whole after 30 s (state {status})"),
    }
}

/// The local time as `<date>_<time>`, as the crash-dump monitor names its
/// dumps.
fn stamp() -> String {
    let mut t = windows_sys::Win32::Foundation::SYSTEMTIME::default();
    // SAFETY: a plain query into a structure of ours.
    unsafe { windows_sys::Win32::System::SystemInformation::GetLocalTime(&mut t) };
    format!("{:04}{:02}{:02}_{:02}{:02}{:02}", t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond)
}

impl Lib {
    /// The dump decoded as JSON text.
    ///
    /// # Safety
    /// `dump` is a dump of `size` bytes, as the library handed it over.
    unsafe fn json(&self, dump: *const c_void, size: u32) -> Result<Vec<u8>, String> {
        let mut decoder = std::ptr::null_mut();
        // SAFETY: the calls as the header declares them; the lookup
        // callbacks are optional and serve the mapping left out of `DECODE`.
        unsafe {
            let result = (self.create_decoder)(API, dump, size, &mut decoder);
            if !ok(result) {
                return Err(said(result));
            }
            let mut length = 0u32;
            let mut result = (self.generate_json)(
                decoder,
                DECODE,
                0,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                &mut length,
            );
            let mut text = vec![0u8; length as usize];
            if ok(result) && length > 0 {
                result = (self.get_json)(decoder, length, text.as_mut_ptr().cast());
            }
            (self.destroy_decoder)(decoder);
            if !ok(result) {
                return Err(said(result));
            }
            // The text ends in a zero.
            while text.last() == Some(&0) {
                text.pop();
            }
            Ok(text)
        }
    }
}

/// The driver's dump of a fault, on a thread of the driver's: written to
/// the folder, and decoded beside it. The card has stopped, and a thread
/// of ours that waits on it may wait for good: the run is ended from here
/// [`END_S`] seconds on, if the thread that finds the device removed has
/// not ended it by then (`crate::host::fail`, which waits for this call
/// to return).
unsafe extern "C" fn on_dump(dump: *const c_void, size: u32, _user: *mut c_void) {
    let Some(lib) = LIB.get() else { return };
    if dump.is_null() {
        return;
    }
    // SAFETY: the library's data, valid for this call.
    let bytes = unsafe { std::slice::from_raw_parts(dump.cast::<u8>(), size as usize) };
    let path = lib.folder.join(format!("larp-{}-{}.nv-gpudmp", std::process::id(), stamp()));
    match std::fs::write(&path, bytes) {
        Ok(()) => tracing::error!(path = %path.display(), bytes = size, "Aftermath: the card driver's dump of a fault"),
        Err(error) => tracing::error!(path = %path.display(), %error, "Aftermath: the dump could not be written"),
    }
    // SAFETY: the dump as handed over.
    match unsafe { lib.json(dump, size) } {
        Ok(text) => {
            let path = path.with_extension("json");
            match std::fs::write(&path, text) {
                Ok(()) => tracing::error!(path = %path.display(), "Aftermath: the dump decoded"),
                Err(error) => tracing::error!(path = %path.display(), %error, "Aftermath: the decoded dump could not be written"),
            }
        }
        Err(why) => tracing::error!("Aftermath: the dump was not decoded: {why}"),
    }
    std::thread::spawn(|| {
        std::thread::sleep(Duration::from_secs(END_S));
        crate::host::fail(format_args!(
            "the card driver wrote a fault's dump (Aftermath) {END_S} s ago and the run did not end"
        ));
    });
}

/// The driver's line tables of one shader in a dump (before [`on_dump`]):
/// written to the folder under the name NVIDIA's sample gives them, the
/// identifier the dump refers to them by.
unsafe extern "C" fn on_debug_info(data: *const c_void, size: u32, _user: *mut c_void) {
    let Some(lib) = LIB.get() else { return };
    if data.is_null() {
        return;
    }
    let mut id = [0u64; 2];
    // SAFETY: the call as the header declares it, on the library's data.
    let result = unsafe { (lib.identifier)(API, data, size, &mut id) };
    if !ok(result) {
        tracing::error!("Aftermath: a shader's debug information has no identifier: {}", said(result));
        return;
    }
    // SAFETY: the library's data, valid for this call.
    let bytes = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), size as usize) };
    let path = lib.folder.join(format!("shader-{:016x}-{:016x}.nvdbg", id[0], id[1]));
    if let Err(error) = std::fs::write(&path, bytes) {
        tracing::error!(path = %path.display(), %error, "Aftermath: a shader's debug information could not be written");
    }
}

/// What the dump says of the program that made it.
unsafe extern "C" fn on_description(add: AddDescription, _user: *mut c_void) {
    // SAFETY: the library's function, called on this thread before the
    // callback returns, as it asks.
    unsafe { add(KEY_APPLICATION, c"larp".as_ptr()) };
}
