//! WrongGPU clean-room DLSS Ray Reconstruction (Preset F) backend on AMD RDNA 4.
//!
//! Dynamically loads `wronggpu_runtime.dll` (MIT, `phantoslayer21/wronggpu`) from
//! `LARP_WRONGGPU_PATH`, `<exe_dir>\wronggpu\`, or `<exe_dir>\` and calls its public
//! `WrongGPU_RrRuntimeV1` C ABI directly on the host D3D12 command list.
//!
//! Zero vendor binaries or weights are shipped: the user converts their own `nvngx_dlssd.dll`
//! (310.7+) into `model.wgcm` beside `wronggpu_runtime.dll` using `wronggpu-convert.exe`.

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface;

use super::{DispatchParams, Guides, View};
use crate::host::HostList;

const WG_RR_ADAPTER_VERSION: u32 = 1;
const WG_RR_RT_READY: u32 = 1;
const WG_RR_RT_MODEL_LOADED: u32 = 2;
const WG_RR_RT_PREPARING: u32 = 4;

const WG_ROLE_COLOUR: usize = 0;
const WG_ROLE_OUTPUT: usize = 1;
const WG_ROLE_DEPTH: usize = 2;
const WG_ROLE_MOTION: usize = 3;
const WG_ROLE_DIFFUSE_ALBEDO: usize = 4;
const WG_ROLE_SPECULAR_ALBEDO: usize = 5;
const WG_ROLE_NORMALS: usize = 6;
const WG_ROLE_ROUGHNESS: usize = 7;
const WG_ROLE_SPECULAR_MOTION: usize = 8;
const WG_ROLE_SPECULAR_HIT_DIST: usize = 9;
const WG_ROLE_COUNT: usize = 18;

const WG_FMT_UNSUPPORTED: u32 = 0;
const WG_FMT_FLOAT: u32 = 1;
const WG_FMT_UNORM: u32 = 2;
const WG_FMT_SNORM: u32 = 3;
const WG_FMT_SRGB: u32 = 4;
const WG_FMT_DEPTH_FLOAT: u32 = 5;
const WG_FMT_DEPTH_UNORM: u32 = 6;

const WG_RR_SET_HIT_DISTANCE_FILTER: u32 = 1 << 2;

const FFX_HDR: u32 = 1 << 0;
const FFX_DEPTH_INVERTED: u32 = 1 << 2;
const FFX_MV_JITTERED: u32 = 1 << 3;

#[repr(C)]
#[derive(Clone, Copy)]
struct WgRrImage {
    resource: *mut c_void,
    buffer_type: u32,
    format: u32,
    format_class: u32,
    state: u32,
    width: u32,
    height: u32,
    origin_x: u32,
    origin_y: u32,
    extent_width: u32,
    extent_height: u32,
    lifetime: u32,
    conversion: u32,
    conversion_scale: f32,
    conversion_bias: f32,
}

impl Default for WgRrImage {
    fn default() -> Self {
        Self {
            resource: std::ptr::null_mut(),
            buffer_type: 0,
            format: 0,
            format_class: WG_FMT_UNSUPPORTED,
            state: 0xffff_ffff,
            width: 0,
            height: 0,
            origin_x: 0,
            origin_y: 0,
            extent_width: 0,
            extent_height: 0,
            lifetime: 0,
            conversion: 0,
            conversion_scale: 1.0,
            conversion_bias: 0.0,
        }
    }
}

#[repr(C)]
struct WgRrCreate {
    size: u32,
    api_minor: u32,
    device: *mut c_void,
    output_width: u32,
    output_height: u32,
    render_width: u32,
    render_height: u32,
    mode: u32,
    packing: u32,
    presets: [u32; 6],
    colour_hdr: u32,
    depth_inverted: u32,
    mv_jittered: u32,
    mv_output_resolution: u32,
    hw_depth: u32,
    alpha_upscaling: u32,
    sharpen_request: u32,
    latched_settings: u32,
}

#[repr(C)]
struct WgRrFrame {
    size: u32,
    api_minor: u32,
    command_list: *mut c_void,
    render_width: u32,
    render_height: u32,
    output_width: u32,
    output_height: u32,
    jitter: [f32; 2],
    prev_jitter: [f32; 2],
    mv_scale: [f32; 2],
    reset: u32,
    parity: u32,
    counter: u32,
    rebuild_render_items: u32,
    depth_is_linear: u32,
    settings: u32,
    view_to_clip: [f32; 16],
    world_to_view: [f32; 16],
    prev_view_to_clip: [f32; 16],
    prev_world_to_view: [f32; 16],
    attached: u32,
    layer_origin_x: u32,
    layer_origin_y: u32,
    images: [WgRrImage; WG_ROLE_COUNT],
}

#[repr(C)]
#[derive(Default)]
struct WgRrFrameResult {
    size: u32,
    passes_started: u32,
    input_jitter_consumed: u32,
    camera_fallback_used: u32,
}

#[repr(C)]
struct WgRrRuntimeV1 {
    size: u32,
    version: u32,
    ctx: *mut c_void,
    status: unsafe extern "C" fn(*mut c_void) -> u32,
    adapter_supported: unsafe extern "C" fn(*mut c_void, *const c_void, u32) -> u32,
    release_version: unsafe extern "C" fn(*mut c_void, *mut u32),
    set_device: unsafe extern "C" fn(*mut c_void, *mut c_void) -> u32,
    create_instance: unsafe extern "C" fn(*mut c_void, *const WgRrCreate, *mut *mut c_void) -> u32,
    destroy_instance: unsafe extern "C" fn(*mut c_void, *mut c_void),
    instance_vram: unsafe extern "C" fn(*mut c_void, *mut c_void) -> u64,
    evaluate: unsafe extern "C" fn(*mut c_void, *mut c_void, *const WgRrFrame, *mut WgRrFrameResult) -> u32,
    retain_transient: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, u32, *mut *mut c_void) -> u32,
    release_transient: unsafe extern "C" fn(*mut c_void, *mut c_void),
    describe_resource: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut u32, *mut u32) -> u32,
    describe_resource_size: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut u32, *mut u32) -> u32,
    passthrough: unsafe extern "C" fn(*mut c_void, *const WgRrFrame) -> u32,
    frame_gpu_ms: unsafe extern "C" fn(*mut c_void) -> f32,
    retain_transient_state: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, u32, u32, *mut *mut c_void) -> u32,
}

type EntryFn = unsafe extern "C" fn() -> *const WgRrRuntimeV1;

struct Loaded {
    table: &'static WgRrRuntimeV1,
    _module: usize,
    path: PathBuf,
    version: [u32; 3],
}

// SAFETY: calls into the WrongGPU runtime are serialized through `INSTANCE`'s mutex.
unsafe impl Send for Loaded {}
unsafe impl Sync for Loaded {}

static LOADED: OnceLock<Result<Loaded, String>> = OnceLock::new();

struct InstanceState {
    handle: *mut c_void,
    output: [u32; 2],
    last_render: [u32; 2],
    packing: u32,
    depth_inverted: bool,
    mv_jittered: bool,
    parity: u32,
    counter: u32,
    prev_jitter: [f32; 2],
    prev_v2c: [f32; 16],
    prev_w2v: [f32; 16],
    has_prev_camera: bool,
}

// SAFETY: `handle` is an opaque runtime pointer serialized under `INSTANCE`.
unsafe impl Send for InstanceState {}

static INSTANCE: Mutex<Option<InstanceState>> = Mutex::new(None);

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(Some(0)).collect()
}

pub(super) fn candidate_paths() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(env_dir) = std::env::var("LARP_WRONGGPU_PATH") {
        let p = PathBuf::from(env_dir.trim());
        if p.is_file() {
            out.push(p);
        } else if !p.as_os_str().is_empty() {
            out.push(p.join("wronggpu_runtime.dll"));
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        out.push(dir.join("wronggpu").join("wronggpu_runtime.dll"));
        out.push(dir.join("wronggpu_runtime.dll"));
    }
    if let Ok(local) = std::env::var("LOCALAPPDATA")
        && !local.trim().is_empty()
    {
        out.push(PathBuf::from(local.trim()).join("WrongGPU").join("wronggpu_runtime.dll"));
    }
    out
}

fn load_runtime() -> Result<Loaded, String> {
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW};
    let host = crate::host::host().ok_or("no host D3D12 device")?;
    let path = candidate_paths()
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| "wronggpu_runtime.dll not found in bin\\wronggpu\\ (or LARP_WRONGGPU_PATH)".to_owned())?;
    // If model.wgcm isn't beside wronggpu_runtime.dll yet, point WG_RR_MODEL at WrongGPU's shared
    // %LOCALAPPDATA%\WrongGPU\model\F\model.wgcm when present so headless rr-data conversions work automatically.
    if std::env::var_os("WG_RR_MODEL").is_none() {
        let beside = path.with_file_name("model.wgcm");
        if !beside.is_file()
            && let Ok(local) = std::env::var("LOCALAPPDATA")
        {
            let shared = PathBuf::from(local.trim()).join("WrongGPU").join("model").join("F").join("model.wgcm");
            if shared.is_file() {
                // SAFETY: called once during single-threaded upscaler preparation before title threads start.
                unsafe { std::env::set_var("WG_RR_MODEL", &shared) };
            }
        }
    }
    let w = wide(&path.display().to_string());
    // SAFETY: valid null-terminated UTF-16 path.
    let module = unsafe { LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
    if module.is_null() {
        return Err(format!("failed loading {}", path.display()));
    }
    // SAFETY: loaded DLL handle and null-terminated export name.
    let sym = unsafe { GetProcAddress(module, c"WrongGPU_RrRuntimeV1".as_ptr().cast()) }
        .ok_or_else(|| format!("{} lacks WrongGPU_RrRuntimeV1 export", path.display()))?;
    // SAFETY: `WrongGPU_RrRuntimeV1` returns a static `WgRrRuntimeV1` table pointer.
    let entry: EntryFn = unsafe { std::mem::transmute(sym) };
    let ptr = unsafe { entry() };
    if ptr.is_null() {
        return Err("WrongGPU_RrRuntimeV1 returned null".to_owned());
    }
    // SAFETY: static table valid until DLL unload.
    let table: &'static WgRrRuntimeV1 = unsafe { &*ptr };
    if table.version != WG_RR_ADAPTER_VERSION || (table.size as usize) < std::mem::offset_of!(WgRrRuntimeV1, describe_resource_size) {
        return Err(format!("unsupported WrongGPU RR adapter version {} (size {})", table.version, table.size));
    }
    let mut ver = [0u32; 3];
    // SAFETY: valid table & ctx.
    unsafe { (table.release_version)(table.ctx, ver.as_mut_ptr()) };
    let rc = unsafe { (table.set_device)(table.ctx, host.device.as_raw()) };
    if rc != 0 {
        return Err(format!("WrongGPU set_device returned {rc}"));
    }
    let st = unsafe { (table.status)(table.ctx) };
    if st & WG_RR_RT_READY == 0 {
        let navi48 = crate::vendor::is_rdna4_navi48(crate::vendor::vendor(), crate::vendor::device());
        return Err(format!(
            "GPU not supported by WrongGPU (requires AMD RX 9000 / RDNA 4; navi48={navi48})"
        ));
    }
    if st & WG_RR_RT_MODEL_LOADED == 0 {
        return Err(format!(
            "WrongGPU model.wgcm missing beside {} (convert your nvngx_dlssd.dll via launcher)",
            path.display()
        ));
    }
    Ok(Loaded { table, _module: module as usize, path, version: ver })
}

pub fn prepare() -> Result<String, String> {
    match LOADED.get_or_init(load_runtime) {
        Ok(rt) => Ok(format!(
            "WrongGPU v{}.{}.{} ({}, Preset F model loaded)",
            rt.version[0],
            rt.version[1],
            rt.version[2],
            rt.path.display()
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

pub fn is_preparing() -> bool {
    let Some(Ok(rt)) = LOADED.get() else { return false };
    // SAFETY: static table & ctx.
    let st = unsafe { (rt.table.status)(rt.table.ctx) };
    (st & WG_RR_RT_PREPARING) != 0
}

fn format_class(dxgi_fmt: u32) -> u32 {
    match dxgi_fmt {
        2 | 10 | 16 | 26 | 34 | 41 | 54 => WG_FMT_FLOAT,
        24 | 28 | 49 | 56 | 61 | 65 | 87 => WG_FMT_UNORM,
        11 | 31 | 37 | 51 | 58 | 63 => WG_FMT_SNORM,
        29 | 91 => WG_FMT_SRGB,
        20 | 39 | 40 => WG_FMT_DEPTH_FLOAT,
        45 | 55 => WG_FMT_DEPTH_UNORM,
        _ => WG_FMT_FLOAT,
    }
}

fn make_image(tex: &ID3D12Resource, buffer_type: u32, state: u32, extent: [u32; 2]) -> WgRrImage {
    // SAFETY: live D3D12 resource.
    let desc = unsafe { tex.GetDesc() };
    let fmt = desc.Format.0 as u32;
    WgRrImage {
        resource: tex.as_raw(),
        buffer_type,
        format: fmt,
        format_class: format_class(fmt),
        state,
        width: desc.Width as u32,
        height: desc.Height,
        origin_x: 0,
        origin_y: 0,
        extent_width: extent[0],
        extent_height: extent[1],
        lifetime: 2,
        conversion: 0,
        conversion_scale: 1.0,
        conversion_bias: 0.0,
    }
}

fn ensure_instance<'a>(
    rt: &Loaded,
    slot: &'a mut Option<InstanceState>,
    p: &DispatchParams<'_>,
    packed: bool,
) -> Result<&'a mut InstanceState, String> {
    let packing = u32::from(packed);
    let depth_inverted = p.ctx_flags & FFX_DEPTH_INVERTED != 0;
    let mv_jittered = p.ctx_flags & FFX_MV_JITTERED != 0;
    let needs_recreate = slot.as_ref().is_none_or(|s| {
        s.output != p.upscale
            || s.packing != packing
            || s.depth_inverted != depth_inverted
            || s.mv_jittered != mv_jittered
    });
    if needs_recreate {
        if let Some(old) = slot.take() {
            // SAFETY: serialized under `INSTANCE`.
            unsafe { (rt.table.destroy_instance)(rt.table.ctx, old.handle) };
        }
        let host = crate::host::host().ok_or("no host D3D12 device")?;
        let preset = match super::preset() {
            0 => super::RR_PRESET_F,
            p => p,
        };
        let create = WgRrCreate {
            size: std::mem::size_of::<WgRrCreate>() as u32,
            api_minor: 7,
            device: host.device.as_raw(),
            output_width: p.upscale[0],
            output_height: p.upscale[1],
            render_width: p.render[0],
            render_height: p.render[1],
            mode: 2, // Quality
            packing,
            presets: [preset; 6],
            colour_hdr: u32::from(p.ctx_flags & FFX_HDR != 0),
            depth_inverted: u32::from(depth_inverted),
            mv_jittered: u32::from(mv_jittered),
            mv_output_resolution: 0,
            hw_depth: 1,
            alpha_upscaling: 0,
            sharpen_request: 0,
            latched_settings: 0,
        };
        let mut handle = std::ptr::null_mut();
        // SAFETY: valid device and create descriptor.
        let rc = unsafe { (rt.table.create_instance)(rt.table.ctx, &create, &mut handle) };
        if rc != 0 || handle.is_null() {
            return Err(format!("WrongGPU create_instance returned {rc}"));
        }
        tracing::info!(
            render = format_args!("{}x{}", p.render[0], p.render[1]),
            output = format_args!("{}x{}", p.upscale[0], p.upscale[1]),
            packed,
            "WrongGPU DLSS-RR: created Preset F instance"
        );
        *slot = Some(InstanceState {
            handle,
            output: p.upscale,
            last_render: p.render,
            packing,
            depth_inverted,
            mv_jittered,
            parity: 0,
            counter: 0,
            prev_jitter: [0.0, 0.0],
            prev_v2c: [0.0; 16],
            prev_w2v: [0.0; 16],
            has_prev_camera: false,
        });
    }
    Ok(slot.as_mut().unwrap())
}

/// Evaluates WrongGPU DLSS-RR Preset F directly into `p.output`.
/// Returns `Ok(true)` if WrongGPU wrote the upscaled/denoised frame, or `Ok(false)` when
/// kernels are still compiling / frame should fall back to standard FSR.
pub(crate) fn evaluate(list: &HostList, p: &DispatchParams<'_>, guides: &Guides) -> Result<bool, String> {
    let Some(Ok(rt)) = LOADED.get() else {
        return Ok(false);
    };
    // SAFETY: static table & ctx.
    let st = unsafe { (rt.table.status)(rt.table.ctx) };
    if (st & WG_RR_RT_PREPARING) != 0 {
        return Ok(false);
    }
    if (st & (WG_RR_RT_READY | WG_RR_RT_MODEL_LOADED)) != (WG_RR_RT_READY | WG_RR_RT_MODEL_LOADED) {
        return Err(format!("WrongGPU runtime not ready (status={st:#x})"));
    }

    let mut guard = INSTANCE.lock().unwrap_or_else(|e| e.into_inner());
    let inst = ensure_instance(rt, &mut guard, p, guides.packed)?;

    let rebuild_render_items = inst.last_render != p.render;
    let reset = p.reset || rebuild_render_items || super::switching(true) || !inst.has_prev_camera;
    if rebuild_render_items {
        inst.last_render = p.render;
    }

    let aspect = if p.render[1] > 0 { p.render[0] as f32 / p.render[1] as f32 } else { 16.0 / 9.0 };
    let depth_inverted = p.ctx_flags & FFX_DEPTH_INVERTED != 0;
    let ours_flat = View::projection_row_major(p.fov, aspect, p.planes[0], p.planes[1], depth_inverted, true);
    let ours_mat: [[f32; 4]; 4] = std::array::from_fn(|r| std::array::from_fn(|c| ours_flat[r * 4 + c]));
    let v2c_mat = super::projection::handed(guides.view, Some(ours_mat), depth_inverted).unwrap_or(ours_mat);
    let mut v2c = [0.0f32; 16];
    for r in 0..4 {
        v2c[r * 4..r * 4 + 4].copy_from_slice(&v2c_mat[r]);
    }
    let w2v = guides
        .view
        .map(|v| v.world_to_view_flat())
        .unwrap_or([
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ]);

    let (prev_v2c, prev_w2v) = if reset || !inst.has_prev_camera {
        (v2c, w2v)
    } else {
        (inst.prev_v2c, inst.prev_w2v)
    };

    let mut images = [WgRrImage::default(); WG_ROLE_COUNT];
    let mut attached: u32 = 0;
    let mut attach = |role: usize, img: WgRrImage| {
        images[role] = img;
        attached |= 1u32 << role;
    };

    // Converted guide textures are left in ALL_SHADER_RESOURCE (0xC0) by `rr::convert`.
    const SRV_ALL: u32 = 0x40 | 0x80;
    attach(WG_ROLE_COLOUR, make_image(p.colour, 3, p.colour_state, p.render));
    attach(WG_ROLE_OUTPUT, make_image(p.output, 4, p.output_state, p.upscale));
    attach(WG_ROLE_DEPTH, make_image(p.depth, 0, p.depth_state, p.render));
    attach(WG_ROLE_MOTION, make_image(p.motion, 1, p.motion_state, p.render));
    attach(WG_ROLE_DIFFUSE_ALBEDO, make_image(&guides.albedo, 7, SRV_ALL, p.render));
    attach(WG_ROLE_SPECULAR_ALBEDO, make_image(&guides.specular, 8, SRV_ALL, p.render));
    attach(
        WG_ROLE_NORMALS,
        make_image(&guides.normals, if guides.packed { 14 } else { 5 }, SRV_ALL, p.render),
    );
    if let Some(rough) = &guides.roughness {
        attach(WG_ROLE_ROUGHNESS, make_image(rough, 6, SRV_ALL, p.render));
    }
    if let Some(smv) = &guides.specular_mv {
        attach(WG_ROLE_SPECULAR_MOTION, make_image(smv, 10, SRV_ALL, p.render));
    }
    if let Some(hit) = &guides.hit {
        attach(WG_ROLE_SPECULAR_HIT_DIST, make_image(hit, 42, SRV_ALL, p.render));
    }

    // WrongGPU expects mv_scale in render pixels (`scale * Wr, scale * Hr`).
    // FFX's vectors_scale already converts vectors to render pixels, so pass it directly.
    let frame = WgRrFrame {
        size: std::mem::size_of::<WgRrFrame>() as u32,
        api_minor: 7,
        command_list: list.list.as_raw(),
        render_width: p.render[0],
        render_height: p.render[1],
        output_width: p.upscale[0],
        output_height: p.upscale[1],
        jitter: p.jitter,
        prev_jitter: inst.prev_jitter,
        mv_scale: p.vectors_scale,
        reset: u32::from(reset),
        parity: inst.parity,
        counter: inst.counter,
        rebuild_render_items: u32::from(rebuild_render_items),
        depth_is_linear: 0,
        settings: WG_RR_SET_HIT_DISTANCE_FILTER,
        view_to_clip: v2c,
        world_to_view: w2v,
        prev_view_to_clip: prev_v2c,
        prev_world_to_view: prev_w2v,
        attached,
        layer_origin_x: 0,
        layer_origin_y: 0,
        images,
    };

    let mut result = WgRrFrameResult {
        size: std::mem::size_of::<WgRrFrameResult>() as u32,
        ..Default::default()
    };

    // SAFETY: open host command list, live resources, serialized instance.
    let rc = unsafe { (rt.table.evaluate)(rt.table.ctx, inst.handle, &frame, &mut result) };
    if result.input_jitter_consumed != 0 {
        inst.prev_jitter = p.jitter;
    }
    if rc != 0 {
        return Err(format!("WrongGPU evaluate returned {rc} (passes_started={})", result.passes_started));
    }

    inst.parity ^= 1;
    inst.counter = inst.counter.wrapping_add(1);
    inst.prev_v2c = v2c;
    inst.prev_w2v = w2v;
    inst.has_prev_camera = true;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wronggpu_abi_struct_layout_is_stable() {
        assert_eq!(WG_ROLE_COUNT, 18);
        assert!(std::mem::size_of::<WgRrCreate>() >= 88);
        assert!(std::mem::size_of::<WgRrFrame>() > std::mem::size_of::<WgRrImage>() * WG_ROLE_COUNT);
        assert_eq!(std::mem::size_of::<WgRrFrameResult>(), 16);
    }
}
