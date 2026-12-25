//! Intel XeSS in place of the title's FidelityFX upscaler (`LARP_XESS_PATH`
//! or `xess\` beside `larp.exe`, ported from `04-jaxe`, GPL-3.0-or-later).
//! Works on any Shader Model 6.4+ card (DP4a path on AMD/NVIDIA/Intel).

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_CPU_DESCRIPTOR_HANDLE,
    D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, D3D12_DESCRIPTOR_HEAP_DESC,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_FEATURE_DATA_FORMAT_SUPPORT, D3D12_FEATURE_FORMAT_SUPPORT,
    D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW, D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE,
    D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_SHADER_BYTECODE,
    D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_SHADER_RESOURCE_VIEW_DESC_0,
    D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_TEX2D_SRV, D3D12_TEX2D_UAV, D3D12_TEXTURE_LAYOUT_UNKNOWN,
    D3D12_UAV_DIMENSION_TEXTURE2D, D3D12_UNORDERED_ACCESS_VIEW_DESC,
    D3D12_UNORDERED_ACCESS_VIEW_DESC_0, ID3D12DescriptorHeap, ID3D12Device, ID3D12PipelineState,
    ID3D12Resource, ID3D12RootSignature,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R16G16B16A16_FLOAT,
    DXGI_FORMAT_R16G16B16A16_TYPELESS, DXGI_FORMAT_R32G32B32A32_FLOAT,
    DXGI_FORMAT_R32G32B32A32_TYPELESS, DXGI_SAMPLE_DESC,
};
use windows::core::{Interface, s};

use crate::host::HostList;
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

fn result_name(result: i32) -> String {
    let name = match result {
        2 => "warning: old driver",
        1 => "warning: nonexisting folder",
        0 => "success",
        -1 => "unsupported device",
        -2 => "unsupported driver",
        -3 => "uninitialized",
        -4 => "invalid argument",
        -5 => "device out of memory",
        -6 => "device error",
        -7 => "not implemented",
        -8 => "invalid context",
        -9 => "operation in progress",
        -10 => "unsupported",
        -11 => "cannot load library",
        _ => "unknown error",
    };
    format!("{name} ({result})")
}

fn load() -> Result<String, String> {
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW,
    };
    let host = crate::host::host().ok_or("no host D3D12 device")?;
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
    // Upfront probe (`68-hyperport` / `51-larp-battlemage` / `W12A-19b`):
    // verify the host GPU/driver actually accepts a XeSS context during
    // `prepare()` so unsupported devices fail fast and fall back cleanly
    // (`XESS -> FSR -> OWN`) instead of failing every dispatch.
    let mut probe: Handle = std::ptr::null_mut();
    // SAFETY: live host D3D12 device and output context pointer.
    let probed = unsafe { (api.create)(host.device.as_raw(), &mut probe) };
    if probed < SUCCESS || probe.is_null() {
        return Err(format!(
            "XeSS {version} at {path} takes no context on this card ({})",
            result_name(probed)
        ));
    }
    // SAFETY: context just created by `xessD3D12CreateContext` above.
    unsafe { (api.destroy)(probe) };
    let _ = VERSION.set(version.clone());
    let _ = API.set(api);
    Ok(format!("XeSS {version} at {path}"))
}

pub fn ready() -> bool {
    PREPARED.get().is_some_and(Result::is_ok)
}

/// Human-readable reason XeSS failed to initialize or probe, if any.
pub(crate) fn unavailable_reason() -> Option<&'static str> {
    PREPARED.get().and_then(|r| r.as_ref().err().map(String::as_str))
}

pub fn version() -> Option<String> {
    VERSION.get().cloned()
}

pub fn mode() -> Option<&'static str> {
    *MODE.lock().unwrap_or_else(|e| e.into_inner())
}

struct RuntimeState {
    handle: Handle,
    velocity_scale: [f32; 2],
    evaluated: bool,
    had_nonzero_jitter: bool,
    sanitizer: Option<SanitizeScratch>,
}

struct Runtime {
    state: Mutex<RuntimeState>,
    output: Size,
    input_range: (Size, Size),
    built_flags: u32,
}

impl Runtime {
    fn fits(&self, output: Size, render: Size) -> bool {
        input_range_fits(self.output, self.input_range, output, render)
    }
}

fn input_range_fits(built_output: Size, range: (Size, Size), output: Size, render: Size) -> bool {
    built_output.x == output.x
        && built_output.y == output.y
        && (range.0.x..=range.1.x).contains(&render.x)
        && (range.0.y..=range.1.y).contains(&render.y)
}

/// Picks the candidate XeSS quality preset whose `[min..=max]` input range
/// contains `render` and whose `optimal` resolution is closest (L1 distance)
/// to `render` (`51-larp-battlemage`, GPL-3.0-or-later).
fn pick_closest_quality(
    render: Size,
    candidates: &[(i32, &'static str, Size, Size, Size)],
) -> Option<(i32, &'static str, (Size, Size), Size)> {
    candidates
        .iter()
        .copied()
        .filter(|(_, _, _, min, max)| {
            (min.x..=max.x).contains(&render.x) && (min.y..=max.y).contains(&render.y)
        })
        .min_by_key(|(_, _, opt, _, _)| opt.x.abs_diff(render.x) + opt.y.abs_diff(render.y))
        .map(|(q, name, opt, min, max)| (q, name, (min, max), opt))
}

// SAFETY: XeSS context handle and scratch texture used under mutex.
unsafe impl Send for Runtime {}
// SAFETY: as above.
unsafe impl Sync for Runtime {}

impl Drop for Runtime {
    fn drop(&mut self) {
        let Some(api) = API.get() else { return };
        let handle = self.state.get_mut().unwrap_or_else(|e| e.into_inner()).handle;
        // SAFETY: live handle with no command lists in flight.
        unsafe { (api.destroy)(handle) };
    }
}

/// Dual-context exposure-mode cache (`03-gimzzy 74367f8`): keeps both texture-exposure
/// and auto-exposure XeSS runtimes alive so alternating modes never re-init an in-flight
/// context or block rebuilding pipelines. Switching always resets temporal history.
struct ExposureModes<T> {
    current: Arc<T>,
    other: Option<Arc<T>>,
}

impl<T> ExposureModes<T> {
    fn new(current: Arc<T>) -> Self {
        Self { current, other: None }
    }

    fn select(
        &mut self,
        desired: u32,
        flags: impl Fn(&T) -> u32,
        build: impl FnOnce(u32) -> Option<Arc<T>>,
    ) -> Option<bool> {
        if flags(&self.current) == desired {
            return Some(false);
        }
        let next = if self.other.as_ref().is_some_and(|r| flags(r) == desired) {
            self.other.take()?
        } else {
            build(desired)?
        };
        self.other = Some(std::mem::replace(&mut self.current, next));
        Some(true)
    }
}

pub(crate) struct Context {
    flags: u32,
    max_render: [u32; 2],
    runtime: Mutex<Option<ExposureModes<Runtime>>>,
}

static EVALUATED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);

impl Context {
    /// Marks every cached runtime in this context as requiring a history reset
    /// after a skipped or refused dispatch (`01-vodka 0e53bc9`).
    pub(crate) fn skipped(&self) {
        if let Some(modes) = self.runtime.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            modes.current.state.lock().unwrap_or_else(|e| e.into_inner()).evaluated = false;
            if let Some(other) = &modes.other {
                other.state.lock().unwrap_or_else(|e| e.into_inner()).evaluated = false;
            }
        }
        SKIPPED.fetch_add(1, Relaxed);
    }
}

impl RuntimeState {
    fn begin(&mut self, requested: bool) -> bool {
        let prior = std::mem::take(&mut self.evaluated);
        requested || !prior
    }
}

fn set_changed<T: PartialEq>(cached: &mut T, value: T, set: impl FnOnce() -> i32) -> Result<(), i32> {
    if *cached != value {
        let code = set();
        if code < SUCCESS {
            return Err(code);
        }
        *cached = value;
    }
    Ok(())
}

/// Returns `true` when the live `upscaler_sharpening` slider should run the
/// sharpening pass on XeSS output (`51-larp-battlemage c0039a6`).
fn should_record_xess_sharpen(strength: f32) -> bool {
    strength.is_finite() && strength > 0.0
}

pub(crate) fn create(flags: u32, max_render: [u32; 2]) -> Context {
    Context {
        flags,
        max_render,
        runtime: Mutex::new(None),
    }
}

fn init_flags(ctx_flags: u32, has_exposure: bool) -> u32 {
    let mut flags = 0;
    if ctx_flags & FFX_DISPLAY_RESOLUTION_MV != 0 {
        flags |= HIGH_RES_MV;
    }
    if ctx_flags & FFX_DEPTH_INVERTED != 0 {
        flags |= INVERTED_DEPTH;
    }
    if ctx_flags & FFX_MV_JITTERED != 0 {
        flags |= JITTERED_MV;
    }
    // XeSS auto-exposure is valid only for HDR inputs (`51-larp-battlemage 8372756`);
    // setting `ENABLE_AUTOEXPOSURE` with `LDR_INPUT_COLOR` violates the XeSS spec.
    let is_hdr = ctx_flags & FFX_HDR != 0;
    if !is_hdr {
        flags |= LDR_INPUT_COLOR;
    }
    if is_hdr && (ctx_flags & FFX_AUTO_EXPOSURE != 0 || !has_exposure) {
        flags |= ENABLE_AUTOEXPOSURE;
    }
    flags
}

fn make(ctx: &Context, output: Size, render_hint: Size, flags: u32) -> Option<Arc<Runtime>> {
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
        x: render_hint.x.max(1),
        y: render_hint.y.max(1),
    };
    let mut candidates = Vec::with_capacity(QUALITIES.len());
    for (q, name) in QUALITIES {
        let (mut best, mut least, mut most) = (Size::default(), Size::default(), Size::default());
        // SAFETY: live XeSS handle and output structs.
        let r = unsafe { (api.optimal)(handle, &output, q, &mut best, &mut least, &mut most) };
        if r == SUCCESS {
            candidates.push((q, name, best, least, most));
        }
    }
    let (quality, name, input_range) = pick_closest_quality(render, &candidates)
        .map(|(q, name, range, _)| (q, name, range))
        .unwrap_or_else(|| {
            let ratio = f64::from(output.x) / f64::from(render.x.max(ctx.max_render[0].max(1)));
            let by_ratio = [1.0, 1.2, 1.3, 1.5, 1.7, 2.0, 3.0];
            let i = by_ratio
                .iter()
                .enumerate()
                .min_by(|a, b| (a.1 - ratio).abs().total_cmp(&(b.1 - ratio).abs()))
                .map_or(5, |(i, _)| i);
            let (q, name) = QUALITIES[i];
            let range = candidates
                .iter()
                .find(|(cq, ..)| *cq == q)
                .map_or((render, render), |&(_, _, _, min, max)| (min, max));
            (q, name, range)
        });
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
        render = format_args!("{}x{}", render.x, render.y),
        min_input = format_args!("{}x{}", input_range.0.x, input_range.0.y),
        max_input = format_args!("{}x{}", input_range.1.x, input_range.1.y),
        flags = format_args!("{flags:#x}"),
        "XeSS: the upscaler context made"
    );
    Some(Arc::new(Runtime {
        state: Mutex::new(RuntimeState {
            handle,
            velocity_scale: [f32::NAN; 2],
            evaluated: false,
            had_nonzero_jitter: false,
            sanitizer: None,
        }),
        output,
        input_range,
        built_flags: flags,
    }))
}

/// Pre-XeSS 8x8 compute HDR sanitizer (`51-larp-battlemage f49af38`): zeroes out-of-rect
/// border texels, replaces NaN/±Inf and firefly spikes with a 4-neighbor average, and caps
/// HDR luminance hue-preservingly at `SANITIZE_HDR_CAP`.
const SANITIZE_HDR_CAP: f32 = 64.0;
const SANITIZE_THREADS: u32 = 8;
const SANITIZE_CONSTANTS: u32 = 5;
const SANITIZE_VIEWS: u32 = 64;
const CARD_SANITIZE: &str = "layer: XeSS sanitize";

const SANITIZE_ROOT: &str =
    "DescriptorTable(SRV(t0, numDescriptors=1), UAV(u0, numDescriptors=1)), RootConstants(num32BitConstants=5, b0)";

const SANITIZE_HLSL: &str = r#"
Texture2D<float4> src : register(t0);
RWTexture2D<float4> dst : register(u0);
cbuffer Extent : register(b0) { uint width; uint height; uint tex_w; uint tex_h; float hdr_cap; };

bool is_nonfinite_rgb(float3 rgb) {
    uint3 b = asuint(rgb);
    return any((b & 0x7F800000u) == 0x7F800000u);
}

bool is_firefly_rgb(float3 rgb, float cap) {
    if (is_nonfinite_rgb(rgb)) return true;
    float mx = max(rgb.x, max(rgb.y, rgb.z));
    float mn = max(0.0, min(rgb.x, min(rgb.y, rgb.z)));
    if (mx > 1024.0) return true;
    if (mx > cap && mx > mn * 8.0 + 16.0) return true;
    return false;
}

float3 clamp_hdr(float3 rgb, float cap) {
    rgb = max(rgb, 0.0.xxx);
    float mx = max(rgb.x, max(rgb.y, rgb.z));
    if (mx > cap) {
        rgb *= (cap / mx);
    }
    return rgb;
}

[RootSignature(LARP_XESS_SANITIZE_ROOT)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= tex_w || id.y >= tex_h) return;
    if (id.x >= width || id.y >= height) {
        dst[id.xy] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }
    float4 c = src.Load(int3(id.xy, 0));
    uint a_bits = asuint(c.w);
    float a = ((a_bits & 0x7F800000u) != 0x7F800000u) ? clamp(c.w, 0.0, 1.0) : 1.0;
    bool nonfin = is_nonfinite_rgb(c.xyz);
    float3 rgb;
    if (nonfin || is_firefly_rgb(c.xyz, hdr_cap)) {
        float3 sum = 0.0.xxx;
        float cnt = 0.0;
        int2 p = int2(id.xy);
        int2 lim = int2(width - 1, height - 1);
        int2 offs[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
        [unroll]
        for (int i = 0; i < 4; ++i) {
            int2 q = clamp(p + offs[i], int2(0, 0), lim);
            float3 n = src.Load(int3(q, 0)).xyz;
            if (!is_firefly_rgb(n, hdr_cap)) {
                sum += clamp_hdr(n, hdr_cap);
                cnt += 1.0;
            }
        }
        if (nonfin) {
            if (cnt > 0.0) {
                rgb = sum / cnt;
            } else {
                float3 fsum = 0.0.xxx;
                float fcnt = 0.0;
                [unroll]
                for (int i = 0; i < 4; ++i) {
                    int2 q = clamp(p + offs[i], int2(0, 0), lim);
                    float3 n = src.Load(int3(q, 0)).xyz;
                    if (!is_nonfinite_rgb(n)) {
                        fsum += clamp_hdr(n, hdr_cap);
                        fcnt += 1.0;
                    }
                }
                rgb = (fcnt > 0.0) ? (fsum / fcnt) : 0.0.xxx;
            }
        } else if (cnt >= 3.0) {
            rgb = sum / cnt;
        } else {
            rgb = clamp_hdr(c.xyz, hdr_cap);
        }
    } else {
        rgb = clamp_hdr(c.xyz, hdr_cap);
    }
    dst[id.xy] = float4(rgb, a);
}
"#;

fn sanitize_source() -> String {
    format!("#define LARP_XESS_SANITIZE_ROOT \"{SANITIZE_ROOT}\"\n{SANITIZE_HLSL}")
}

fn hdr_srv_format(fmt: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    match fmt {
        DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R16G16B16A16_TYPELESS => {
            Some(DXGI_FORMAT_R16G16B16A16_FLOAT)
        }
        DXGI_FORMAT_R11G11B10_FLOAT => Some(DXGI_FORMAT_R11G11B10_FLOAT),
        DXGI_FORMAT_R32G32B32A32_FLOAT | DXGI_FORMAT_R32G32B32A32_TYPELESS => {
            Some(DXGI_FORMAT_R32G32B32A32_FLOAT)
        }
        _ => None,
    }
}

fn sanitize_constants(render: [u32; 2], tex: [u32; 2]) -> Option<([u32; 5], [u32; 2])> {
    let [tex_w, tex_h] = tex;
    let dispatch_w = render[0].min(tex_w);
    let dispatch_h = render[1].min(tex_h);
    if dispatch_w == 0 || dispatch_h == 0 {
        return None;
    }
    let groups = [tex_w.div_ceil(SANITIZE_THREADS), tex_h.div_ceil(SANITIZE_THREADS)];
    Some(([dispatch_w, dispatch_h, tex_w, tex_h, SANITIZE_HDR_CAP.to_bits()], groups))
}

fn compute_reset_history(title_reset: bool, jitter: [f32; 2], had_nonzero_jitter: &mut bool) -> bool {
    let nonzero_jitter =
        (jitter[0].is_finite() && jitter[0] != 0.0) || (jitter[1].is_finite() && jitter[1] != 0.0);
    let jitter_started = nonzero_jitter && !*had_nonzero_jitter;
    if nonzero_jitter {
        *had_nonzero_jitter = true;
    }
    title_reset || !*had_nonzero_jitter || jitter_started
}

struct SanitizePipeline {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
}

// SAFETY: D3D12 descriptor heap, root signature, and compute PSO are free-threaded.
unsafe impl Send for SanitizePipeline {}
// SAFETY: as above.
unsafe impl Sync for SanitizePipeline {}

impl SanitizePipeline {
    fn new(device: &ID3D12Device) -> Result<Self, String> {
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let code = crate::host::compile(&sanitize_source(), s!("main"), s!("cs_5_1"))
            .map_err(|e| format!("compile failed: {e}"))?;
        // SAFETY: live device and compiled CS bytecode containing inline root signature.
        unsafe {
            let root: ID3D12RootSignature = device
                .CreateRootSignature(0, &code)
                .map_err(|e| format!("root signature failed: {e}"))?;
            let pipeline: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .map_err(|e| format!("PSO failed: {e}"))?;
            let views: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: SANITIZE_VIEWS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| format!("heap failed: {e}"))?;
            Ok(Self {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: device.GetDescriptorHandleIncrementSize(kind),
                views,
                next: AtomicU32::new(0),
                root,
                pipeline,
            })
        }
    }
}

fn sanitize_pipeline(device: &ID3D12Device) -> Option<&'static SanitizePipeline> {
    static PIPELINE: OnceLock<Option<SanitizePipeline>> = OnceLock::new();
    PIPELINE
        .get_or_init(|| match SanitizePipeline::new(device) {
            Ok(p) => Some(p),
            Err(error) => {
                tracing::warn!(%error, "XeSS: pre-XeSS HDR sanitizer pipeline unavailable; passing raw color");
                None
            }
        })
        .as_ref()
}

fn uav_store_supported(device: &ID3D12Device, format: DXGI_FORMAT) -> bool {
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: format, ..Default::default() };
    // SAFETY: plain query into a struct of its own size on a live device.
    let ok = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_SUPPORT,
            (&raw mut support).cast(),
            std::mem::size_of_val(&support) as u32,
        )
    };
    ok.is_ok()
        && support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
        && support.Support2.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0 != 0
}

fn choose_sanitize_uav_format(device: &ID3D12Device, srv_fmt: DXGI_FORMAT) -> DXGI_FORMAT {
    if srv_fmt == DXGI_FORMAT_R16G16B16A16_FLOAT || uav_store_supported(device, srv_fmt) {
        srv_fmt
    } else {
        DXGI_FORMAT_R16G16B16A16_FLOAT
    }
}

struct SanitizeScratch {
    tex: ID3D12Resource,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
}

impl SanitizeScratch {
    fn allocate(device: &ID3D12Device, width: u32, height: u32, format: DXGI_FORMAT) -> windows::core::Result<Self> {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: u64::from(width),
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut tex: Option<ID3D12Resource> = None;
        // SAFETY: valid default-heap 2D UAV texture created in UNORDERED_ACCESS.
        unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                None,
                &mut tex,
            )?;
        }
        let tex = tex.ok_or_else(windows::core::Error::empty)?;
        crate::hostmem::committed(crate::hostmem::Pool::Textures, &heap, &tex);
        crate::residency::set_resource(device, &tex, crate::residency::Priority::Critical);
        Ok(Self { tex, width, height, format })
    }
}

fn record_sanitize(
    list: &HostList,
    slot: &mut Option<SanitizeScratch>,
    color_tex: &ID3D12Resource,
    render: [u32; 2],
) -> Option<ID3D12Resource> {
    let host = crate::host::host()?;
    let pipe = sanitize_pipeline(&host.device)?;
    // SAFETY: live color resource.
    let desc = unsafe { color_tex.GetDesc() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.DepthOrArraySize != 1
        || desc.SampleDesc.Count != 1
    {
        return None;
    }
    let srv_fmt = hdr_srv_format(desc.Format)?;
    let tex_w = u32::try_from(desc.Width).ok()?;
    let tex_h = desc.Height;
    let (constants, groups) = sanitize_constants(render, [tex_w, tex_h])?;
    let uav_fmt = choose_sanitize_uav_format(&host.device, srv_fmt);

    if slot.as_ref().is_none_or(|s| s.width != tex_w || s.height != tex_h || s.format != uav_fmt) {
        match SanitizeScratch::allocate(&host.device, tex_w, tex_h, uav_fmt) {
            Ok(s) => *slot = Some(s),
            Err(error) => {
                static WARNED: AtomicBool = AtomicBool::new(false);
                if !WARNED.swap(true, Relaxed) {
                    tracing::warn!(%error, tex_w, tex_h, "XeSS: HDR sanitizer scratch alloc failed (said once)");
                }
                return None;
            }
        }
    }
    let scratch = slot.as_ref()?;
    let pair = pipe.next.fetch_add(1, Relaxed) % (SANITIZE_VIEWS / 2) * 2;
    let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pipe.cpu + ((pair + at) * pipe.step) as usize };
    let gpu = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pipe.gpu + u64::from(pair * pipe.step) };
    let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: srv_fmt,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
        },
    };
    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: scratch.format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
        },
    };
    list.keep(color_tex);
    list.keep(&scratch.tex);
    crate::cardzones::own(list, CARD_SANITIZE);
    // SAFETY: live device, open host list, ring descriptor pair, valid resource states.
    unsafe {
        host.device.CreateShaderResourceView(Some(color_tex), Some(&srv_desc), cpu(0));
        host.device.CreateUnorderedAccessView(Some(&scratch.tex), None::<&ID3D12Resource>, Some(&uav_desc), cpu(1));
        let l = &list.list;
        l.SetDescriptorHeaps(&[Some(pipe.views.clone())]);
        l.SetComputeRootSignature(&pipe.root);
        l.SetPipelineState(&pipe.pipeline);
        l.SetComputeRootDescriptorTable(0, gpu);
        l.SetComputeRoot32BitConstants(1, SANITIZE_CONSTANTS, constants.as_ptr().cast(), 0);
        l.Dispatch(groups[0], groups[1], 1);
        crate::barriers::record_state_transitions7(
            &list.list7,
            &[(
                &scratch.tex,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )],
        );
    }
    Some(scratch.tex.clone())
}

fn restore_sanitize_uav(list: &HostList, tex: &ID3D12Resource) {
    crate::barriers::record_state_transitions7(
        &list.list7,
        &[(
            tex,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )],
    );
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
    const FFX_PARAMETER: u32 = 4;
    let _zone = larp_tracy::zone!("upscaler: XeSS dispatch");
    let Some(api) = API.get() else {
        ctx.skipped();
        crate::dlssfg::missed_upscale(Some(title_list));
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
    // Sanitize jitter & motion-vector scale ONCE so XeSS and FG see identical inputs (`03-gimzzy 3f843ff`).
    let jitter = crate::dlss::signed_jitter(
        crate::dlss::sanitize_jitter([f32_at(0x168), f32_at(0x16C)]),
        negate_jitter(),
    );
    let scale = crate::dlss::sanitize_mv_scale([f32_at(0x170), f32_at(0x174)]);
    let render = [u32_at(0x178), u32_at(0x17C)];
    let upscale = [u32_at(0x180), u32_at(0x184)];
    if !crate::dlss::sizes_usable(render, upscale) {
        ctx.skipped();
        crate::dlss::refuse_sizes("XeSS", render, upscale);
        crate::dlssfg::missed_upscale(Some(title_list));
        return FFX_PARAMETER;
    }
    // SAFETY: reset byte in dispatch desc.
    let title_reset = unsafe { desc.add(0x198).read() } != 0;
    let output = Size {
        x: upscale[0],
        y: upscale[1],
    };
    // Skip execution cleanly if the host D3D12 device was removed (`03-gimzzy e86d422`).
    if crate::host::host().is_some_and(|h| unsafe { h.device.GetDeviceRemovedReason() }.is_err()) {
        ctx.skipped();
        crate::dlssfg::missed_upscale(Some(title_list));
        return FFX_ERROR;
    }
    // Optional external Neural Rendering pre-upscale cut (`03-gimzzy e86d422`).
    if crate::nr::on() {
        let mut nr_frame = None;
        crate::list::with_state(title_list, |list, _| {
            let color_res = crate::dlss::input_resource(list, named[0]);
            if let Some(colour) = color_res {
                let legacy = |s: u32| -> u32 {
                    [(1 << 1, 0x8), (1 << 2, 0x40), (1 << 3, 0x80), (1 << 4, 0x800), (1 << 5, 0x400), (1 << 8, 0x4), (1 << 9, 0x10)]
                        .iter()
                        .filter(|(b, _)| s & b != 0)
                        .fold(0, |a, (_, l)| a | l)
                };
                nr_frame = Some(crate::nr::Upscaled {
                    colour: crate::nr::Input { resource: colour.clone(), state: legacy(states[0]).max(0x40) },
                    depth: crate::dlss::input_resource(list, named[1]).map(|r| crate::nr::Input {
                        resource: r.clone(),
                        state: legacy(states[1]).max(0x40),
                    }),
                    motion: crate::dlss::input_resource(list, named[2]).map(|r| crate::nr::Input {
                        resource: r.clone(),
                        state: legacy(states[2]).max(0x40),
                    }),
                    motion_scale: scale,
                    depth_inverted: ctx.flags & FFX_DEPTH_INVERTED != 0,
                    reset: title_reset,
                });
            }
        });
        if let Some(frame) = nr_frame {
            let _ = crate::nr::before_upscale(title_list, frame);
        }
    }
    let mut code = FFX_ERROR;
    let mut ran_list = false;
    crate::list::with_state(title_list, |list, state| {
        ran_list = true;
        list.materialize_pod_prefix(crate::host::frame_compiler::PodFallbackReason::Other);
        const COMPUTE_READ: u32 = 1 << 2;
        const UNORDERED: u32 = 1 << 1;
        const EXPOSURE: usize = 3;
        const OUTPUT: usize = 6;
        let used = [0, 1, 2, EXPOSURE, OUTPUT];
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
        let host_color = crate::dlss::input_resource(list, named[0]);
        let host_depth = crate::dlss::input_resource(list, named[1]);
        let host_motion = crate::dlss::input_resource(list, named[2]);
        let host_exposure = crate::dlss::input_resource(list, named[EXPOSURE]);
        let host_output = crate::dlss::output_resource(list, named[OUTPUT]);
        let desired_flags = init_flags(ctx.flags, host_exposure.is_some());
        let render_size = Size {
            x: render[0].max(1),
            y: render[1].max(1),
        };
        let selected: Option<(Arc<Runtime>, bool)> = {
            let mut held = ctx.runtime.lock().unwrap_or_else(|e| e.into_inner());
            if held.as_ref().is_none_or(|m| !m.current.fits(output, render_size)) {
                // Output size changed OR DRS moved `render` outside the active preset's
                // `[min..=max]` input range: rebuild context and force `reset = true`.
                *held = make(ctx, output, render_size, desired_flags).map(ExposureModes::new);
                held.as_ref().map(|m| (Arc::clone(&m.current), true))
            } else if let Some(modes) = held.as_mut() {
                modes
                    .select(desired_flags, |r| r.built_flags, |f| make(ctx, output, render_size, f))
                    .map(|switched| (Arc::clone(&modes.current), switched))
            } else {
                None
            }
        };
        let mut result = None;
        let mut effective_reset = title_reset;
        let mut sharpen_target = None;
        let hdr = ctx.flags & FFX_HDR != 0;
        if let (Some((runtime, switched)), Some(color_tex), Some(depth_tex), Some(motion_tex), Some(output_tex)) =
            (selected.as_ref(), host_color, host_depth, host_motion, host_output)
        {
            list.mark_gpu_work();
            let mut rs = runtime.state.lock().unwrap_or_else(|e| e.into_inner());
            let mut next_had_nonzero_jitter = rs.had_nonzero_jitter;
            effective_reset = compute_reset_history(
                rs.begin(title_reset || *switched),
                jitter,
                &mut next_had_nonzero_jitter,
            );
            let handle = rs.handle;
            // SAFETY: live XeSS context handle under its state lock.
            if let Err(err_code) = set_changed(&mut rs.velocity_scale, scale, || unsafe {
                (api.velocity_scale)(handle, scale[0], scale[1])
            }) {
                drop(rs);
                result = Some((err_code, Arc::clone(runtime), false));
            } else {
                sharpen_target = if should_record_xess_sharpen(crate::sharpen::strength()) {
                    crate::sharpen::prepare_dlss_target(output_tex.as_raw(), hdr)
                } else {
                    crate::sharpen::note_dispatch(hdr);
                    None
                };
                let xess_out_ptr = sharpen_target.as_ref().map_or_else(
                    || output_tex.as_raw(),
                    |(scratch, _, _)| {
                        list.keep(scratch);
                        scratch.as_raw()
                    },
                );
                let sanitized = record_sanitize(list, &mut rs.sanitizer, color_tex, render);
                let color_ptr = sanitized.as_ref().map_or_else(|| color_tex.as_raw(), ID3D12Resource::as_raw);
                let params = ExecuteParams {
                    color: color_ptr,
                    velocity: motion_tex.as_raw(),
                    depth: depth_tex.as_raw(),
                    exposure: raw(host_exposure),
                    responsive: std::ptr::null_mut(),
                    output: xess_out_ptr,
                    jitter,
                    exposure_scale: 1.0,
                    reset: u32::from(effective_reset),
                    input: Size {
                        x: render[0],
                        y: render[1],
                    },
                    bases: [Size::default(); 6],
                    descriptor_heap: std::ptr::null_mut(),
                    descriptor_heap_offset: 0,
                };
                crate::barriers::loom_work(list);
                // SAFETY: live XeSS context, open host list, live D3D12 resources.
                let r = unsafe { (api.execute)(rs.handle, list.list.as_raw(), &params) };
                if let Some(ref tex) = sanitized {
                    restore_sanitize_uav(list, tex);
                }
                rs.evaluated = r >= SUCCESS;
                if r >= SUCCESS {
                    rs.had_nonzero_jitter = next_had_nonzero_jitter;
                }
                drop(rs);
                result = Some((r, Arc::clone(runtime), true));
            }
        } else {
            ctx.skipped();
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    "XeSS: a dispatch recorded nothing; a resource the title named has no host copy or runtime unavailable (said once)"
                );
            }
        }
        let succeeded_ok = matches!(result, Some((r, _, true)) if r >= SUCCESS);
        if succeeded_ok
            && let (Some((src, strength, mode)), Some(output_tex)) = (sharpen_target.as_ref(), host_output)
        {
            crate::sharpen::record_from(list, state, src, output_tex.as_raw(), hdr, *strength, *mode);
        }
        for &(i, from, to) in &moved {
            crate::barriers::title_transition(list, named[i] as usize, u32::MAX, to, from);
        }
        let Some((result, runtime, executed)) = result else {
            crate::dlssfg::missed_upscale(Some(title_list));
            return;
        };
        if executed && sharpen_target.is_none() {
            state.after_foreign(list);
        } else if executed && !succeeded_ok {
            state.after_foreign(list);
        }
        list.hold(Box::new(runtime));
        if result < SUCCESS {
            FAILED.fetch_add(1, Relaxed);
            crate::dlssfg::missed_upscale(Some(title_list));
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
                reset: effective_reset,
                planes: [f32_at(0x19C), f32_at(0x1A0)],
                fov: f32_at(0x1A4),
                depth_inverted: ctx.flags & FFX_DEPTH_INVERTED != 0,
                vectors_jittered: ctx.flags & FFX_MV_JITTERED != 0,
                vectors_at_output: ctx.flags & FFX_DISPLAY_RESOLUTION_MV != 0,
            },
        );
    });
    if !ran_list {
        ctx.skipped();
        crate::dlssfg::missed_upscale(None);
    }
    code
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_UNKNOWN,
    };

    #[test]
    fn exposure_modes_caches_both_exposure_paths_without_rebuilding() {
        let texture = init_flags(FFX_HDR, true);
        let auto = init_flags(FFX_HDR, false);
        assert_ne!(texture, auto);
        let mut modes = ExposureModes::new(Arc::new(texture));
        let first = Arc::clone(&modes.current);
        assert_eq!(modes.select(texture, |v| *v, |_| panic!("unexpected build")), Some(false));
        assert_eq!(modes.select(auto, |v| *v, |_| None), None);
        assert!(Arc::ptr_eq(&first, &modes.current));
        assert_eq!(modes.select(auto, |v| *v, |f| Some(Arc::new(f))), Some(true));
        let second = Arc::clone(&modes.current);
        for _ in 0..8 {
            assert_eq!(modes.select(texture, |v| *v, |_| panic!("must hit cache")), Some(true));
            assert!(Arc::ptr_eq(&first, &modes.current));
            assert_eq!(modes.select(auto, |v| *v, |_| panic!("must hit cache")), Some(true));
            assert!(Arc::ptr_eq(&second, &modes.current));
        }
    }

    #[test]
    fn zero_jitter_reset_history_and_hdr_sanitizer_helpers_work() {
        let mut had = false;
        assert!(compute_reset_history(false, [0.0, 0.0], &mut had));
        assert!(!had);
        assert!(compute_reset_history(false, [f32::NAN, 0.0], &mut had));
        assert!(!had);
        assert!(compute_reset_history(false, [0.25, -0.125], &mut had));
        assert!(had);
        assert!(!compute_reset_history(false, [-0.25, 0.125], &mut had));
        assert!(compute_reset_history(true, [0.1, -0.1], &mut had));

        assert_eq!(hdr_srv_format(DXGI_FORMAT_R16G16B16A16_FLOAT), Some(DXGI_FORMAT_R16G16B16A16_FLOAT));
        assert_eq!(hdr_srv_format(DXGI_FORMAT_R16G16B16A16_TYPELESS), Some(DXGI_FORMAT_R16G16B16A16_FLOAT));
        assert_eq!(hdr_srv_format(DXGI_FORMAT_R11G11B10_FLOAT), Some(DXGI_FORMAT_R11G11B10_FLOAT));
        assert_eq!(hdr_srv_format(DXGI_FORMAT_R8G8B8A8_UNORM), None);
        assert_eq!(hdr_srv_format(DXGI_FORMAT_R10G10B10A2_UNORM), None);
        assert_eq!(hdr_srv_format(DXGI_FORMAT_UNKNOWN), None);

        let (consts, groups) = sanitize_constants([1136, 640], [1920, 1080]).expect("valid");
        assert_eq!(consts, [1136, 640, 1920, 1080, 64.0f32.to_bits()]);
        assert_eq!(groups, [240, 135]);
        assert!(sanitize_constants([0, 640], [1920, 1080]).is_none());

        let bytecode = crate::host::compile(&sanitize_source(), s!("main"), s!("cs_5_1"))
            .expect("pre-XeSS HDR sanitizer HLSL must compile");
        assert!(!bytecode.is_empty());
    }

    #[test]
    fn xess_setter_retry_and_live_sharpen_gate() {
        let mut cached = [1.0f32, 1.0];
        assert_eq!(set_changed(&mut cached, [2.0, -2.0], || -1), Err(-1));
        assert_eq!(cached, [1.0, 1.0]);
        assert_eq!(set_changed(&mut cached, [2.0, -2.0], || 1), Ok(()));
        assert_eq!(cached, [2.0, -2.0]);
        assert_eq!(set_changed(&mut cached, [2.0, -2.0], || panic!("already cached")), Ok(()));

        let mut rs = RuntimeState {
            handle: std::ptr::null_mut(),
            velocity_scale: [1.0, 1.0],
            evaluated: false,
            had_nonzero_jitter: false,
            sanitizer: None,
        };
        assert!(rs.begin(false));
        rs.evaluated = true;
        assert!(!rs.begin(false));
        assert!(rs.begin(false), "begin clears evaluated until execute succeeds");

        for off in [0.0, -0.0, -0.2, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(!should_record_xess_sharpen(off));
        }
        for on in [0.05, 0.3, 1.0] {
            assert!(should_record_xess_sharpen(on));
        }
    }

    #[test]
    fn ldr_never_enables_autoexposure_and_drs_input_range_triggers_rebuild() {
        let ldr_auto = init_flags(FFX_DISPLAY_RESOLUTION_MV | FFX_AUTO_EXPOSURE, true);
        assert_eq!(ldr_auto, HIGH_RES_MV | LDR_INPUT_COLOR);
        assert_eq!(ldr_auto & ENABLE_AUTOEXPOSURE, 0);

        let ldr_no_exp = init_flags(0, false);
        assert_eq!(ldr_no_exp, LDR_INPUT_COLOR);
        assert_eq!(ldr_no_exp & ENABLE_AUTOEXPOSURE, 0);

        let hdr_with_exp = init_flags(FFX_HDR, true);
        assert_eq!(hdr_with_exp & ENABLE_AUTOEXPOSURE, 0);
        assert_eq!(hdr_with_exp & LDR_INPUT_COLOR, 0);

        let hdr_no_exp = init_flags(FFX_HDR, false);
        assert_eq!(hdr_no_exp, ENABLE_AUTOEXPOSURE);

        let out = Size { x: 2560, y: 1440 };
        let range = (Size { x: 1280, y: 720 }, Size { x: 1706, y: 960 });
        assert!(input_range_fits(out, range, out, Size { x: 1280, y: 720 }));
        assert!(input_range_fits(out, range, out, Size { x: 1706, y: 960 }));
        assert!(!input_range_fits(out, range, out, Size { x: 1264, y: 711 }));
        assert!(!input_range_fits(out, range, out, Size { x: 1920, y: 1080 }));
        assert!(!input_range_fits(out, range, Size { x: 1920, y: 1080 }, Size { x: 1440, y: 810 }));

        let candidates = [
            (103, "quality", Size { x: 1706, y: 960 }, Size { x: 1280, y: 720 }, Size { x: 1920, y: 1080 }),
            (102, "balanced", Size { x: 1506, y: 847 }, Size { x: 1280, y: 720 }, Size { x: 1706, y: 960 }),
            (101, "performance", Size { x: 1280, y: 720 }, Size { x: 854, y: 480 }, Size { x: 1506, y: 847 }),
        ];
        let picked = pick_closest_quality(Size { x: 1488, y: 837 }, &candidates).expect("matches balanced");
        assert_eq!(picked.0, 102);
        assert_eq!(picked.1, "balanced");
        assert!(pick_closest_quality(Size { x: 640, y: 360 }, &candidates).is_none());

        assert!(result_name(-1).contains("unsupported device"));
        assert!(result_name(-2).contains("unsupported driver"));
        assert!(result_name(0).contains("success"));
    }
}
