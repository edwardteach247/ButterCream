//! WrongGPU clean-room DLSS Super Resolution (Model M) backend on AMD RDNA 4.
//!
//! Dynamically loads `wgGetUpscalerBackend` from `wronggpu_runtime.dll` (MIT,
//! `phantoslayer21/wronggpu`, `clean/fsr/include/wronggpu_upscaler.h`) and runs Model M
//! directly on the host D3D12 command list (`executor=dx12`, zero HIP / zero OptiScaler).
//!
//! Zero vendor binaries or weights are shipped: the user converts their own `nvngx_dlss.dll`
//! (v310.5+) into `model.wgcm` via `WrongGPU-0.6.5.exe model convert --preset=M`.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering::*};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use super::DispatchParams;
use crate::host::HostList;

const WG_UPSCALER_INTERFACE_VERSION: u32 = 2;
const WG_UPSCALER_INTERFACE_VERSION_MIN: u32 = 1;

const WG_OK: u32 = 0;
const WG_ERROR_NOT_READY: u32 = 6;

const WG_CREATE_HDR: u32 = 1 << 0;
const WG_CREATE_DEPTH_INVERTED: u32 = 1 << 1;
const WG_CREATE_AUTO_EXPOSURE: u32 = 1 << 2;
const WG_CREATE_MOTION_OUTPUT_RES: u32 = 1 << 4;
const WG_CREATE_DYNAMIC_RESOLUTION: u32 = 1 << 6;

const WG_EXPOSURE_VALUE: u32 = 0;
const WG_EXPOSURE_TEXTURE: u32 = 1;
const WG_EXPOSURE_COMPUTE: u32 = 2;

const FFX_HDR: u32 = 1 << 0;
const FFX_DISPLAY_RES_MV: u32 = 1 << 1;
const FFX_DEPTH_INVERTED: u32 = 1 << 2;
const FFX_AUTO_EXPOSURE: u32 = 1 << 5;

const GIVE_UP_AFTER: u64 = 30;

type WgLogFn = unsafe extern "C" fn(*mut c_void, c_int, *const c_char);

#[repr(C)]
struct WgCreateInfo {
    struct_size: u32,
    interface_version: u32,
    d3d12_device: *mut c_void,
    max_render_width: u32,
    max_render_height: u32,
    output_width: u32,
    output_height: u32,
    flags: u32,
    log: WgLogFn,
    log_user: *mut c_void,
    options: *const c_char,
    services: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct WgTexture {
    resource: *mut c_void,
    format: u32,
    width: u32,
    height: u32,
    state: u32,
}

#[repr(C)]
struct WgFrame {
    struct_size: u32,
    command_list: *mut c_void,
    color: WgTexture,
    depth: WgTexture,
    motion: WgTexture,
    exposure: WgTexture,
    output: WgTexture,
    motion_scale: [f32; 2],
    motion_offset: [f32; 2],
    jitter: [f32; 2],
    exposure_mode: u32,
    exposure_value: f32,
    pre_exposure: f32,
    reset: u32,
    render_x: u32,
    render_y: u32,
    render_width: u32,
    render_height: u32,
    output_width: u32,
    output_height: u32,
    frame_time_ms: f32,
    frame_index: u64,
    command_queue: *mut c_void,
    command_list_type: u32,
}

#[repr(C)]
struct WgUpscalerBackend {
    struct_size: u32,
    interface_version: u32,
    name: *const c_char,
    create: unsafe extern "C" fn(*const WgCreateInfo, *mut *mut c_void) -> u32,
    dispatch: unsafe extern "C" fn(*mut c_void, *const WgFrame) -> u32,
    destroy: unsafe extern "C" fn(*mut c_void),
    gpu_memory_bytes: Option<unsafe extern "C" fn(*mut c_void) -> u64>,
    backend_flags: u32,
}

type GetBackendFn = unsafe extern "C" fn(u32) -> *const WgUpscalerBackend;

struct Loaded {
    backend: &'static WgUpscalerBackend,
    _module: usize,
    path: PathBuf,
    model_dir: Option<PathBuf>,
    name: String,
}

// SAFETY: calls into the WrongGPU backend are serialized through `INSTANCE`.
unsafe impl Send for Loaded {}
unsafe impl Sync for Loaded {}

struct InstanceState {
    handle: *mut c_void,
    max_render: [u32; 2],
    output: [u32; 2],
    flags: u32,
    frame_index: u64,
}

// SAFETY: `handle` is serialized under `INSTANCE`'s mutex.
unsafe impl Send for InstanceState {}

static LOADED: OnceLock<Result<Loaded, String>> = OnceLock::new();
static INSTANCE: Mutex<Option<InstanceState>> = Mutex::new(None);
/// Settings override: `u8::MAX` = unset (use env), `0` = off, `1` = on.
static ASKED_OVERRIDE: AtomicU8 = AtomicU8::new(u8::MAX);
static GIVEN_UP: AtomicBool = AtomicBool::new(false);
static FAILED_IN_A_ROW: AtomicU64 = AtomicU64::new(0);
static USED: AtomicU64 = AtomicU64::new(0);
static FELL_BACK: AtomicU64 = AtomicU64::new(0);

unsafe extern "C" fn wg_log(_user: *mut c_void, level: c_int, message: *const c_char) {
    if message.is_null() {
        return;
    }
    // SAFETY: NUL-terminated ASCII/UTF-8 message from WrongGPU runtime.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    match level {
        2 => tracing::error!("wronggpu-sr: {text}"),
        1 => tracing::warn!("wronggpu-sr: {text}"),
        _ => tracing::info!("wronggpu-sr: {text}"),
    }
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(Some(0)).collect()
}

fn find_model_m_dir(dll_path: &PathBuf) -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("LARP_WRONGGPU_MODEL_M") {
        let p = PathBuf::from(env_dir.trim());
        if p.join("model.wgcm").is_file() {
            return Some(p);
        }
    }
    if let Some(dir) = dll_path.parent() {
        let local_m = dir.join("model-m");
        if local_m.join("model.wgcm").is_file() {
            return Some(local_m);
        }
    }
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        let base = PathBuf::from(local.trim()).join("WrongGPU").join("model");
        if base.join("model.wgcm").is_file() {
            return Some(base);
        }
        let m_sub = base.join("M");
        if m_sub.join("model.wgcm").is_file() {
            return Some(m_sub);
        }
    }
    None
}

fn load_runtime() -> Result<Loaded, String> {
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW};
    crate::host::host().ok_or("no host D3D12 device")?;
    let path = super::wronggpu::candidate_paths()
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| "wronggpu_runtime.dll not found in bin\\wronggpu\\ (or %LOCALAPPDATA%\\WrongGPU)".to_owned())?;
    let model_dir = find_model_m_dir(&path)
        .ok_or_else(|| "Model M model.wgcm missing (open ✦ DLSS in launcher to convert nvngx_dlss.dll)".to_owned())?;
    let w = wide(&path.display().to_string());
    // SAFETY: NUL-terminated UTF-16 path.
    let module = unsafe { LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
    if module.is_null() {
        return Err(format!("failed loading {}", path.display()));
    }
    // SAFETY: loaded DLL handle + export name.
    let sym = unsafe { GetProcAddress(module, c"wgGetUpscalerBackend".as_ptr().cast()) }
        .ok_or_else(|| format!("{} lacks wgGetUpscalerBackend export", path.display()))?;
    // SAFETY: `wgGetUpscalerBackend` signature from `wronggpu_upscaler.h`.
    let get_backend: GetBackendFn = unsafe { std::mem::transmute(sym) };
    let ptr = unsafe {
        let v2 = get_backend(WG_UPSCALER_INTERFACE_VERSION);
        if !v2.is_null() { v2 } else { get_backend(WG_UPSCALER_INTERFACE_VERSION_MIN) }
    };
    if ptr.is_null() {
        return Err("wgGetUpscalerBackend returned null".to_owned());
    }
    // SAFETY: static table valid until DLL unload.
    let backend: &'static WgUpscalerBackend = unsafe { &*ptr };
    let name = if backend.name.is_null() {
        "WrongGPU Model M".to_owned()
    } else {
        // SAFETY: NUL-terminated static string from backend.
        unsafe { CStr::from_ptr(backend.name) }.to_string_lossy().into_owned()
    };
    Ok(Loaded { backend, _module: module as usize, path, model_dir: Some(model_dir), name })
}

pub fn prepare() -> Result<String, String> {
    match LOADED.get_or_init(load_runtime) {
        Ok(rt) => Ok(format!(
            "{} ({}, model {})",
            rt.name,
            rt.path.display(),
            rt.model_dir.as_ref().map_or_else(|| "default".to_owned(), |p| p.display().to_string())
        )),
        Err(why) => Err(why.clone()),
    }
}

pub fn available() -> bool {
    LOADED.get().is_some_and(Result::is_ok)
}

pub fn unavailable_reason() -> String {
    match LOADED.get() {
        Some(Err(why)) => why.clone(),
        Some(Ok(_)) => "ready".to_owned(),
        None => "not initialized".to_owned(),
    }
}

pub fn ask(on: Option<bool>) {
    let code = match on {
        None => u8::MAX,
        Some(false) => 0,
        Some(true) => 1,
    };
    let prev = ASKED_OVERRIDE.swap(code, Relaxed);
    if prev != code {
        GIVEN_UP.store(false, Relaxed);
        FAILED_IN_A_ROW.store(0, Relaxed);
    }
}

pub fn asked() -> bool {
    match ASKED_OVERRIDE.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            static ENV: OnceLock<bool> = OnceLock::new();
            *ENV.get_or_init(|| {
                std::env::var("LARP_WRONGGPU_SR")
                    .ok()
                    .map(|v| {
                        let t = v.trim();
                        t == "1" || t.eq_ignore_ascii_case("on") || t.eq_ignore_ascii_case("true")
                    })
                    .unwrap_or(false)
            })
        }
    }
}

pub fn active() -> bool {
    asked() && available() && !GIVEN_UP.load(Relaxed)
}

pub fn status() -> String {
    if !asked() {
        return if available() {
            "Off (WrongGPU Model M ready).".to_owned()
        } else {
            "Off (install WrongGPU & convert nvngx_dlss.dll in ✦ DLSS to enable).".to_owned()
        };
    }
    if GIVEN_UP.load(Relaxed) {
        return "Fell back to AMD FSR after repeated backend errors.".to_owned();
    }
    if !available() {
        return format!("Unavailable ({}).", unavailable_reason());
    }
    let used = USED.load(Relaxed);
    let fell = FELL_BACK.load(Relaxed);
    if used > 0 {
        format!("WrongGPU Model M active ({used} frames, {fell} FSR fallbacks).")
    } else {
        "WrongGPU Model M armed.".to_owned()
    }
}

fn resolved_typed_format(fmt: DXGI_FORMAT, is_depth: bool) -> u32 {
    if is_depth {
        return match fmt {
            DXGI_FORMAT_D32_FLOAT | DXGI_FORMAT_R32_TYPELESS => DXGI_FORMAT_R32_FLOAT.0 as u32,
            DXGI_FORMAT_D32_FLOAT_S8X24_UINT | DXGI_FORMAT_R32G8X24_TYPELESS => DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS.0 as u32,
            DXGI_FORMAT_D24_UNORM_S8_UINT | DXGI_FORMAT_R24G8_TYPELESS => DXGI_FORMAT_R24_UNORM_X8_TYPELESS.0 as u32,
            DXGI_FORMAT_D16_UNORM | DXGI_FORMAT_R16_TYPELESS => DXGI_FORMAT_R16_UNORM.0 as u32,
            other => other.0 as u32,
        };
    }
    match fmt {
        DXGI_FORMAT_R16G16B16A16_TYPELESS => DXGI_FORMAT_R16G16B16A16_FLOAT.0 as u32,
        DXGI_FORMAT_R8G8B8A8_TYPELESS => DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32,
        DXGI_FORMAT_R10G10B10A2_TYPELESS => DXGI_FORMAT_R10G10B10A2_UNORM.0 as u32,
        DXGI_FORMAT_R16G16_TYPELESS => DXGI_FORMAT_R16G16_FLOAT.0 as u32,
        DXGI_FORMAT_R32G32_TYPELESS => DXGI_FORMAT_R32G32_FLOAT.0 as u32,
        other => other.0 as u32,
    }
}

fn make_tex(tex: &ID3D12Resource, state: u32, is_depth: bool) -> WgTexture {
    // SAFETY: live D3D12 resource.
    let desc = unsafe { tex.GetDesc() };
    WgTexture {
        resource: tex.as_raw(),
        format: resolved_typed_format(desc.Format, is_depth),
        width: desc.Width as u32,
        height: desc.Height,
        state,
    }
}

fn ensure_instance<'a>(
    rt: &Loaded,
    slot: &'a mut Option<InstanceState>,
    max_render: [u32; 2],
    output: [u32; 2],
    ctx_flags: u32,
) -> Result<&'a mut InstanceState, String> {
    let mut wg_flags = WG_CREATE_DYNAMIC_RESOLUTION;
    if ctx_flags & FFX_HDR != 0 {
        wg_flags |= WG_CREATE_HDR;
    }
    if ctx_flags & FFX_DEPTH_INVERTED != 0 {
        wg_flags |= WG_CREATE_DEPTH_INVERTED;
    }
    if ctx_flags & FFX_AUTO_EXPOSURE != 0 {
        wg_flags |= WG_CREATE_AUTO_EXPOSURE;
    }
    if ctx_flags & FFX_DISPLAY_RES_MV != 0 {
        wg_flags |= WG_CREATE_MOTION_OUTPUT_RES;
    }

    let needs_recreate = slot.as_ref().is_none_or(|s| {
        s.output != output
            || s.flags != wg_flags
            || max_render[0] > s.max_render[0]
            || max_render[1] > s.max_render[1]
    });
    if needs_recreate {
        if let Some(old) = slot.take() {
            // SAFETY: serialized under `INSTANCE`.
            unsafe { (rt.backend.destroy)(old.handle) };
        }
        let host = crate::host::host().ok_or("no host D3D12 device")?;
        let mut opts_str = String::from("executor=dx12");
        if let Some(ref md) = rt.model_dir {
            opts_str.push_str(";model_dir=");
            opts_str.push_str(&md.display().to_string());
        }
        let opts_c = CString::new(opts_str).map_err(|e| format!("invalid model_dir: {e}"))?;
        let info = WgCreateInfo {
            struct_size: std::mem::size_of::<WgCreateInfo>() as u32,
            interface_version: rt.backend.interface_version,
            d3d12_device: host.device.as_raw(),
            max_render_width: max_render[0],
            max_render_height: max_render[1],
            output_width: output[0],
            output_height: output[1],
            flags: wg_flags,
            log: wg_log,
            log_user: std::ptr::null_mut(),
            options: opts_c.as_ptr(),
            services: std::ptr::null(),
        };
        let mut handle = std::ptr::null_mut();
        // SAFETY: valid device and create descriptor.
        let rc = unsafe { (rt.backend.create)(&info, &mut handle) };
        if rc != WG_OK || handle.is_null() {
            return Err(format!("WrongGPU Model M create returned {rc}"));
        }
        tracing::info!(
            max_render = format_args!("{}x{}", max_render[0], max_render[1]),
            output = format_args!("{}x{}", output[0], output[1]),
            flags = format_args!("{wg_flags:#x}"),
            "WrongGPU Model M: upscaler context created"
        );
        *slot = Some(InstanceState {
            handle,
            max_render,
            output,
            flags: wg_flags,
            frame_index: 0,
        });
    }
    Ok(slot.as_mut().unwrap())
}

/// Evaluates WrongGPU DLSS Model M Super Resolution into `p.output`.
/// Returns `Ok(true)` if Model M wrote the frame, `Ok(false)` to fall back cleanly to FSR for this frame.
pub(crate) fn evaluate(
    list: &HostList,
    p: &DispatchParams<'_>,
    exposure: Option<(&ID3D12Resource, u32)>,
    pre_exposure: f32,
    frame_time_ms: f32,
    max_render: [u32; 2],
) -> Result<bool, String> {
    let Some(Ok(rt)) = LOADED.get() else {
        return Ok(false);
    };
    let mut guard = INSTANCE.lock().unwrap_or_else(|e| e.into_inner());
    let bound_render = [max_render[0].max(p.render[0]), max_render[1].max(p.render[1])];
    let inst = ensure_instance(rt, &mut guard, bound_render, p.upscale, p.ctx_flags)?;

    let (exp_mode, exp_tex) = if let Some((tex, state)) = exposure {
        (WG_EXPOSURE_TEXTURE, make_tex(tex, state, false))
    } else if p.ctx_flags & FFX_AUTO_EXPOSURE != 0 {
        (WG_EXPOSURE_COMPUTE, WgTexture::default())
    } else {
        (WG_EXPOSURE_VALUE, WgTexture::default())
    };
    let safe_pre = if pre_exposure.is_finite() && pre_exposure > 0.0 { pre_exposure } else { 1.0 };

    let frame = WgFrame {
        struct_size: std::mem::size_of::<WgFrame>() as u32,
        command_list: list.list.as_raw(),
        color: make_tex(p.colour, p.colour_state, false),
        depth: make_tex(p.depth, p.depth_state, true),
        motion: make_tex(p.motion, p.motion_state, false),
        exposure: exp_tex,
        output: make_tex(p.output, p.output_state, false),
        motion_scale: p.vectors_scale,
        motion_offset: [0.0, 0.0],
        jitter: p.jitter,
        exposure_mode: exp_mode,
        exposure_value: 1.0,
        pre_exposure: safe_pre,
        reset: u32::from(p.reset),
        render_x: 0,
        render_y: 0,
        render_width: p.render[0],
        render_height: p.render[1],
        output_width: p.upscale[0],
        output_height: p.upscale[1],
        frame_time_ms,
        frame_index: inst.frame_index,
        command_queue: std::ptr::null_mut(),
        command_list_type: 0, // DIRECT
    };

    // SAFETY: open command list, live resources, serialized upscaler handle.
    let rc = unsafe { (rt.backend.dispatch)(inst.handle, &frame) };
    if rc == WG_ERROR_NOT_READY {
        FELL_BACK.fetch_add(1, Relaxed);
        return Ok(false);
    }
    if rc != WG_OK {
        FELL_BACK.fetch_add(1, Relaxed);
        if FAILED_IN_A_ROW.fetch_add(1, Relaxed) + 1 >= GIVE_UP_AFTER && !GIVEN_UP.swap(true, Relaxed) {
            tracing::warn!("WrongGPU Model M: {GIVE_UP_AFTER} consecutive errors; falling back to AMD FSR for this run");
        }
        return Err(format!("WrongGPU Model M dispatch returned {rc}"));
    }

    FAILED_IN_A_ROW.store(0, Relaxed);
    USED.fetch_add(1, Relaxed);
    inst.frame_index = inst.frame_index.wrapping_add(1);
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wronggpu_sr_abi_struct_sizes_are_valid() {
        assert!(std::mem::size_of::<WgCreateInfo>() >= 64);
        assert!(std::mem::size_of::<WgTexture>() == 24);
        assert!(std::mem::size_of::<WgFrame>() >= 200);
        assert!(std::mem::size_of::<WgUpscalerBackend>() >= 56);
    }
}
