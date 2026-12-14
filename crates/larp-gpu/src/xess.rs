//! Intel XeSS in place of the title's FidelityFX upscaler (`LARP_XESS_PATH`
//! or `xess\` beside `larp.exe`, ported from `04-jaxe`, GPL-3.0-or-later).
//! Works on any Shader Model 6.4+ card (DP4a path on AMD/NVIDIA/Intel).

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface;

use crate::object::This;

type Handle = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Size {
    x: u32,
    y: u32,
}

#[repr(C)]
struct InitParams {
    output: Size,
    quality: i32,
    flags: u32,
    creation_node_mask: u32,
    visible_node_mask: u32,
    buffer_heap: *mut c_void,
    buffer_heap_offset: u64,
    texture_heap: *mut c_void,
    texture_heap_offset: u64,
    pipeline_library: *mut c_void,
}

#[repr(C)]
struct ExecuteParams {
    color: *mut c_void,
    velocity: *mut c_void,
    depth: *mut c_void,
    exposure: *mut c_void,
    responsive: *mut c_void,
    output: *mut c_void,
    jitter: [f32; 2],
    exposure_scale: f32,
    reset: u32,
    input: Size,
    bases: [Size; 6],
    descriptor_heap: *mut c_void,
    descriptor_heap_offset: u32,
}

#[repr(C)]
#[derive(Default)]
struct Version {
    major: u16,
    minor: u16,
    patch: u16,
    reserved: u16,
}

const _: () = {
    assert!(std::mem::size_of::<InitParams>() == 64);
    assert!(std::mem::offset_of!(ExecuteParams, jitter) == 48);
    assert!(std::mem::offset_of!(ExecuteParams, descriptor_heap) == 120);
    assert!(std::mem::size_of::<ExecuteParams>() == 136);
};

const SUCCESS: i32 = 0;
const OLD_DRIVER: i32 = 2;

const QUALITIES: [(i32, &str); 7] = [
    (106, "native AA"),
    (105, "ultra quality plus"),
    (104, "ultra quality"),
    (103, "quality"),
    (102, "balanced"),
    (101, "performance"),
    (100, "ultra performance"),
];

const HIGH_RES_MV: u32 = 1 << 0;
const INVERTED_DEPTH: u32 = 1 << 1;
const LDR_INPUT_COLOR: u32 = 1 << 6;
const JITTERED_MV: u32 = 1 << 7;
const ENABLE_AUTOEXPOSURE: u32 = 1 << 8;

const FFX_HDR: u32 = 1 << 0;
const FFX_DISPLAY_RESOLUTION_MV: u32 = 1 << 1;
const FFX_MV_JITTERED: u32 = 1 << 2;
const FFX_DEPTH_INVERTED: u32 = 1 << 3;
const FFX_AUTO_EXPOSURE: u32 = 1 << 5;

struct Api {
    create: unsafe extern "C" fn(*mut c_void, *mut Handle) -> i32,
    init: unsafe extern "C" fn(Handle, *const InitParams) -> i32,
    execute: unsafe extern "C" fn(Handle, *mut c_void, *const ExecuteParams) -> i32,
    destroy: unsafe extern "C" fn(Handle) -> i32,
    optimal: unsafe extern "C" fn(Handle, *const Size, i32, *mut Size, *mut Size, *mut Size) -> i32,
    velocity_scale: unsafe extern "C" fn(Handle, f32, f32) -> i32,
}

static API: OnceLock<Api> = OnceLock::new();
static PREPARED: OnceLock<Result<String, String>> = OnceLock::new();
static VERSION: OnceLock<String> = OnceLock::new();
static MODE: Mutex<Option<&'static str>> = Mutex::new(None);

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}

pub(crate) fn xess_dir() -> Option<String> {
    std::env::var("LARP_XESS_PATH")
        .or_else(|_| std::env::var("JAXE_XESS_PATH"))
        .ok()
        .filter(|p| !p.trim().is_empty())
        .or_else(|| {
            let exe = std::env::current_exe().ok()?;
            let dir = exe.parent()?.join("xess");
            dir.join("libxess.dll").is_file().then(|| dir.to_string_lossy().into_owned())
        })
}

/// Loads `libxess.dll` from `LARP_XESS_PATH`, `JAXE_XESS_PATH`, or `xess\` beside `larp.exe`.
pub fn prepare() -> Result<String, String> {
    PREPARED.get_or_init(load).clone()
}

fn load() -> Result<String, String> {
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW,
    };
    crate::host::host().ok_or("no host D3D12 device")?;
    let folder = xess_dir().ok_or("LARP_XESS_PATH unset and no xess\\libxess.dll beside larp.exe")?;
    let path = format!(r"{}\libxess.dll", folder.trim_end_matches(['\\', '/']));
    let w = wide(&path);
    // SAFETY: NUL-terminated path.
    let module = unsafe { LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
    if module.is_null() {
        return Err(format!("no XeSS library at {path}"));
    }
    let get = |name: &std::ffi::CStr| -> Result<usize, String> {
        // SAFETY: loaded module and NUL-terminated export name.
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }
            .map(|f| f as usize)
            .ok_or_else(|| format!("{path} has no {}", name.to_string_lossy()))
    };
    // SAFETY: XeSS SDK C ABI signatures (`xess.h`, `xess_d3d12.h`).
    let api = unsafe {
        Api {
            create: std::mem::transmute::<usize, _>(get(c"xessD3D12CreateContext")?),
            init: std::mem::transmute::<usize, _>(get(c"xessD3D12Init")?),
            execute: std::mem::transmute::<usize, _>(get(c"xessD3D12Execute")?),
            destroy: std::mem::transmute::<usize, _>(get(c"xessDestroyContext")?),
            optimal: std::mem::transmute::<usize, _>(get(c"xessGetOptimalInputResolution")?),
            velocity_scale: std::mem::transmute::<usize, _>(get(c"xessSetVelocityScale")?),
        }
    };
    let mut v = Version::default();
    // SAFETY: `xessGetVersion` C ABI.
    let got = unsafe {
        std::mem::transmute::<usize, unsafe extern "C" fn(*mut Version) -> i32>(get(c"xessGetVersion")?)(&mut v)
    };
    let version = if got == SUCCESS {
        format!("{}.{}.{}", v.major, v.minor, v.patch)
    } else {
        "?".to_owned()
    };
    let _ = VERSION.set(version.clone());
    let _ = API.set(api);
    Ok(format!("XeSS {version} at {path}"))
}

pub fn ready() -> bool {
    PREPARED.get().is_some_and(Result::is_ok)
}

pub fn version() -> Option<String> {
    VERSION.get().cloned()
}

pub fn mode() -> Option<&'static str> {
    *MODE.lock().unwrap_or_else(|e| e.into_inner())
}

struct Runtime {
    handle: Mutex<Handle>,
    output: Size,
    velocity_scale: Mutex<[f32; 2]>,
}

// SAFETY: XeSS context handle used under mutex.
unsafe impl Send for Runtime {}
// SAFETY: as above.
unsafe impl Sync for Runtime {}

impl Drop for Runtime {
    fn drop(&mut self) {
        let Some(api) = API.get() else { return };
        let handle = *self.handle.get_mut().unwrap_or_else(|e| e.into_inner());
        // SAFETY: live handle with no command lists in flight.
        unsafe { (api.destroy)(handle) };
    }
}

pub(crate) struct Context {
    flags: u32,
    max_render: [u32; 2],
    runtime: Mutex<Option<Arc<Runtime>>>,
}

static EVALUATED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn create(flags: u32, max_render: [u32; 2]) -> Context {
    Context {
        flags,
        max_render,
        runtime: Mutex::new(None),
    }
}

fn make(ctx: &Context, output: Size) -> Option<Arc<Runtime>> {
    let api = API.get()?;
    let host = crate::host::host()?;
    let mut handle: Handle = std::ptr::null_mut();
    // SAFETY: live D3D12 device and output slot.
    let made = unsafe { (api.create)(host.device.as_raw(), &mut handle) };
    if (made != SUCCESS && made != OLD_DRIVER) || handle.is_null() {
        tracing::error!(result = made, "XeSS: the context could not be made");
        return None;
    }
    let render = Size {
        x: ctx.max_render[0].max(1),
        y: ctx.max_render[1].max(1),
    };
    let fits = |q: i32| {
        let (mut best, mut least, mut most) = (Size::default(), Size::default(), Size::default());
        // SAFETY: live XeSS handle and output structs.
        let r = unsafe { (api.optimal)(handle, &output, q, &mut best, &mut least, &mut most) };
        r == SUCCESS
            && (least.x..=most.x).contains(&render.x)
            && (least.y..=most.y).contains(&render.y)
    };
    let ratio = f64::from(output.x) / f64::from(render.x);
    let (quality, name) = QUALITIES
        .into_iter()
        .find(|&(q, _)| fits(q))
        .unwrap_or_else(|| {
            let by_ratio = [1.0, 1.2, 1.3, 1.5, 1.7, 2.0, 3.0];
            let i = by_ratio
                .iter()
                .enumerate()
                .min_by(|a, b| (a.1 - ratio).abs().total_cmp(&(b.1 - ratio).abs()))
                .map_or(5, |(i, _)| i);
            QUALITIES[i]
        });
    let f = ctx.flags;
    let mut flags = 0;
    if f & FFX_DISPLAY_RESOLUTION_MV != 0 {
        flags |= HIGH_RES_MV;
    }
    if f & FFX_DEPTH_INVERTED != 0 {
        flags |= INVERTED_DEPTH;
    }
    if f & FFX_MV_JITTERED != 0 {
        flags |= JITTERED_MV;
    }
    if f & FFX_HDR == 0 {
        flags |= LDR_INPUT_COLOR;
    }
    if f & FFX_AUTO_EXPOSURE != 0 {
        flags |= ENABLE_AUTOEXPOSURE;
    }
    let init = InitParams {
        output,
        quality,
        flags,
        creation_node_mask: 0,
        visible_node_mask: 0,
        buffer_heap: std::ptr::null_mut(),
        buffer_heap_offset: 0,
        texture_heap: std::ptr::null_mut(),
        texture_heap_offset: 0,
        pipeline_library: std::ptr::null_mut(),
    };
    // SAFETY: live handle and complete init params.
    let r = unsafe { (api.init)(handle, &init) };
    if r != SUCCESS && r != OLD_DRIVER {
        tracing::error!(result = r, quality = name, "XeSS: the context could not be initialised");
        // SAFETY: handle created above.
        unsafe { (api.destroy)(handle) };
        return None;
    }
    *MODE.lock().unwrap_or_else(|e| e.into_inner()) = Some(name);
    tracing::info!(
        version = VERSION.get().map_or("?", String::as_str),
        quality = name,
        output = format_args!("{}x{}", output.x, output.y),
        max_render = format_args!("{}x{}", render.x, render.y),
        flags = format_args!("{flags:#x}"),
        "XeSS: the upscaler context made"
    );
    Some(Arc::new(Runtime {
        handle: Mutex::new(handle),
        output,
        velocity_scale: Mutex::new([f32::NAN; 2]),
    }))
}

fn negate_jitter() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_XESS_JITTER")
            .or_else(|_| std::env::var("JAXE_XESS_JITTER"))
            .as_deref()
            == Ok("negate")
    })
}

fn raw(r: Option<&ID3D12Resource>) -> *mut c_void {
    r.map_or(std::ptr::null_mut(), Interface::as_raw)
}

pub(crate) fn dispatch(ctx: &Context, desc: *const u8, title_list: This) -> u32 {
    const FFX_OK: u32 = 0;
    const FFX_ERROR: u32 = 1;
    let _zone = larp_tracy::zone!("upscaler: XeSS dispatch");
    let Some(api) = API.get() else {
        return FFX_ERROR;
    };
    let read = |o: usize| -> usize {
        // SAFETY: field of title's FidelityFX dispatch description.
        unsafe { desc.add(o).cast::<usize>().read_unaligned() }
    };
    let f32_at = |o: usize| -> f32 {
        // SAFETY: as above.
        unsafe { desc.add(o).cast::<f32>().read_unaligned() }
    };
    let u32_at = |o: usize| -> u32 {
        // SAFETY: as above.
        unsafe { desc.add(o).cast::<u32>().read_unaligned() }
    };
    let named: [This; 7] = std::array::from_fn(|i| read(0x18 + i * 0x30) as This);
    let states: [u32; 7] = std::array::from_fn(|i| u32_at(0x18 + i * 0x30 + 0x28));
    let mut jitter = [f32_at(0x168), f32_at(0x16C)];
    if negate_jitter() {
        jitter = [-jitter[0], -jitter[1]];
    }
    let scale = [f32_at(0x170), f32_at(0x174)];
    let render = [u32_at(0x178), u32_at(0x17C)];
    let upscale = [u32_at(0x180), u32_at(0x184)];
    // SAFETY: reset byte in dispatch desc.
    let reset = unsafe { desc.add(0x198).read() } != 0;
    let output = Size {
        x: upscale[0],
        y: upscale[1],
    };
    let runtime = {
        let mut held = ctx.runtime.lock().unwrap_or_else(|e| e.into_inner());
        if held
            .as_ref()
            .is_none_or(|r| r.output.x != output.x || r.output.y != output.y)
        {
            *held = make(ctx, output);
        }
        held.clone()
    };
    let Some(runtime) = runtime else {
        return FFX_ERROR;
    };
    {
        let mut v = runtime.velocity_scale.lock().unwrap_or_else(|e| e.into_inner());
        if *v != scale {
            let handle = *runtime.handle.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: live XeSS context handle.
            unsafe { (api.velocity_scale)(handle, scale[0], scale[1]) };
            *v = scale;
        }
    }
    let mut code = FFX_ERROR;
    crate::list::with_state(title_list, |list, state| {
        const COMPUTE_READ: u32 = 1 << 2;
        const UNORDERED: u32 = 1 << 1;
        const OUTPUT: usize = 6;
        let used = [0, 1, 2, OUTPUT];
        let needs = |i: usize| if i == OUTPUT { UNORDERED } else { COMPUTE_READ };
        let legacy = |s: u32| -> u32 {
            [
                (UNORDERED, 0x8),
                (COMPUTE_READ, 0x40),
                (1 << 3, 0x80),
                (1 << 4, 0x800),
                (1 << 5, 0x400),
                (1 << 8, 0x4),
                (1 << 9, 0x10),
            ]
            .iter()
            .filter(|(b, _)| s & b != 0)
            .fold(0, |a, (_, l)| a | l)
        };
        let moved: Vec<(usize, u32, u32)> = used
            .into_iter()
            .filter(|&i| {
                !named[i].is_null()
                    && crate::resource::host_side(named[i]).is_some()
                    && states[i] & needs(i) == 0
            })
            .map(|i| (i, legacy(states[i]), legacy(needs(i))))
            .collect();
        for &(i, from, to) in &moved {
            crate::barriers::title_transition(list, named[i] as usize, u32::MAX, from, to);
        }
        let host: [Option<&ID3D12Resource>; 4] = [
            crate::dlss::input_resource(list, named[0]),
            crate::dlss::input_resource(list, named[1]),
            crate::dlss::input_resource(list, named[2]),
            crate::dlss::output_resource(list, named[OUTPUT]),
        ];
        let mut result = None;
        if host.iter().all(Option::is_some) {
            list.mark_gpu_work();
            let params = ExecuteParams {
                color: raw(host[0]),
                velocity: raw(host[2]),
                depth: raw(host[1]),
                exposure: std::ptr::null_mut(),
                responsive: std::ptr::null_mut(),
                output: raw(host[3]),
                jitter,
                exposure_scale: 1.0,
                reset: u32::from(reset),
                input: Size {
                    x: render[0],
                    y: render[1],
                },
                bases: [Size::default(); 6],
                descriptor_heap: std::ptr::null_mut(),
                descriptor_heap_offset: 0,
            };
            let handle = *runtime.handle.lock().unwrap_or_else(|e| e.into_inner());
            crate::barriers::loom_work(list);
            // SAFETY: live XeSS context, open host list, live D3D12 resources.
            result = Some(unsafe { (api.execute)(handle, list.list.as_raw(), &params) });
        } else {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    "XeSS: a dispatch recorded nothing; a resource the title named has no host copy (said once)"
                );
            }
        }
        for &(i, from, to) in &moved {
            crate::barriers::title_transition(list, named[i] as usize, u32::MAX, to, from);
        }
        let Some(result) = result else { return };
        state.after_foreign(list);
        list.hold(Box::new(runtime.clone()));
        if result != SUCCESS {
            FAILED.fetch_add(1, Relaxed);
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::error!(
                    result,
                    "XeSS: a dispatch failed; the upscaled picture is not written (said once)"
                );
            }
            return;
        }
        EVALUATED.fetch_add(1, Relaxed);
        code = FFX_OK;
        crate::dlssfg::dispatched(
            list,
            title_list,
            &crate::dlssfg::Dispatched {
                depth: named[1],
                vectors: named[2],
                render,
                upscale,
                vectors_scale: scale,
                jitter,
                reset,
                planes: [f32_at(0x19C), f32_at(0x1A0)],
                fov: f32_at(0x1A4),
                depth_inverted: ctx.flags & FFX_DEPTH_INVERTED != 0,
                vectors_jittered: ctx.flags & FFX_MV_JITTERED != 0,
                vectors_at_output: ctx.flags & FFX_DISPLAY_RESOLUTION_MV != 0,
            },
        );
    });
    code
}
