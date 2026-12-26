//! AMD FidelityFX Ray Regeneration (`amd_fidelityfx_denoiser_dx12.dll`) backend.
//!
//! Uses AMD's official MIT FidelityFX Denoiser API (`ffx_denoiser.h`, effect ID `0x00050000`)
//! through our existing `crate::ffx` loader (`amd_fidelityfx_loader_dx12.dll` +
//! `amd_fidelityfx_denoiser_dx12.dll` in `bin\fsr\`).
//!
//! Pipeline per frame (at render resolution, directly before FSR 4 / FSR 3.1 upscaling):
//! 1. **Pack pass (`fsr_rr_pack`)**: converts our `rr::Guides` (linear diffuse albedo, integrated
//!    specular albedo, world normals + linear roughness, optional specular hit distance) plus
//!    hardware depth and motion vectors into the exact buffers `ffxDispatchDescDenoiser` expects
//!    (`linearDepth`, `motionVectors` with linear depth delta in `.b`, `normals` with octahedral
//!    world normals in `.rg` + linear roughness in `.b`, demodulated indirect specular & diffuse
//!    signals, and a sky/emissive residual buffer).
//! 2. **AMD FSR Ray Regeneration (`ffxDispatch`)**: denoises `IndirectSpecular` and
//!    `IndirectDiffuse` lobes using AMD's ML denoiser.
//! 3. **Compose pass (`fsr_rr_compose`)**: re-modulates denoised specular & diffuse radiance with
//!    surface albedos, adds back sky/emissive residual, keeps mirrors intact, and returns the
//!    clean denoised HDR render-resolution texture for FSR upscaling.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use super::{DispatchParams, Guides, View};
use crate::barriers::record_legacy_transitions;
use crate::ffx::{self, Header, Library, Resource};
use crate::host::HostList;

const FFX_DENOISER_VERSION: u32 = (1 << 22) | (2 << 12) | 1; // 1.2.1
const FFX_DENOISER_ENABLE_VALIDATION: u32 = 1 << 1;
const FFX_DENOISER_SIGNAL_INDIRECT_DIFFUSE: u32 = 1 << 4;
const FFX_DENOISER_SIGNAL_INDIRECT_SPECULAR: u32 = 1 << 5;
const FFX_DENOISER_DISPATCH_RESET: u32 = 1 << 0;
const FFX_DENOISER_DISPATCH_NON_GAMMA_ALBEDO: u32 = 1 << 1;

const FFX_DEPTH_INVERTED: u32 = 1 << 2;
const GROUP: u32 = 8;
/// Ring-buffered 256-byte constant buffer slots so in-flight frames never alias `PackCB`.
const CB_SLOTS: usize = 8;
const CB_STRIDE: usize = 256;
/// Descriptors per frame: 13 for pack (7 SRV + 6 UAV) + 7 for compose (6 SRV + 1 UAV).
const VIEWS: u32 = 20;
const RING_SLOTS: usize = 6;
const RING_MOST: usize = 48;

#[repr(C)]
#[derive(Clone, Copy)]
struct Dimensions2D {
    width: u32,
    height: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FloatCoords2D {
    x: f32,
    y: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FloatCoords3D {
    x: f32,
    y: f32,
    z: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FloatBounds {
    min: f32,
    max: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Matrix4x4 {
    data: [f32; 16],
}

#[repr(C)]
struct CreateDenoiser {
    header: Header,
    version: u32,
    max_render_size: Dimensions2D,
    signal_flags: u32,
    checkerboard_signal_flags: u32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DenoiserSignal {
    input: Resource,
    output: Resource,
    checkerboard_origin: u32,
}

#[repr(C)]
struct DispatchDenoiser {
    header: Header,
    command_list: *mut c_void,
    linear_depth: Resource,
    motion_vectors: Resource,
    normals: Resource,
    specular_albedo: Resource,
    diffuse_albedo: Resource,
    motion_vector_scale: FloatCoords3D,
    jitter_offsets: FloatCoords2D,
    camera_position_delta: FloatCoords3D,
    view: Matrix4x4,
    projection: Matrix4x4,
    linear_depth_bounds: FloatBounds,
    render_size: Dimensions2D,
    frame_index: u32,
    flags: u32,
}

#[repr(C)]
struct DispatchIndirectDiffuse {
    header: Header,
    signal: DenoiserSignal,
}

#[repr(C)]
struct DispatchIndirectSpecular {
    header: Header,
    signal: DenoiserSignal,
}

const PACK_HLSL: &str = r#"
#define RS "CBV(b0), DescriptorTable(SRV(t0, numDescriptors=7), UAV(u0, numDescriptors=6))"
cbuffer PackCB : register(b0) {
    row_major float4x4 inv_view;
    row_major float4x4 prev_view;
    uint width;
    uint height;
    float inv_scale_x;
    float inv_scale_y;
    float near_plane;
    float far_plane;
    uint flags;
    float _pad;
};
Texture2D<float4> in_color    : register(t0);
Texture2D<float>  in_depth    : register(t1);
Texture2D<float4> in_motion   : register(t2);
Texture2D<float4> in_diff_alb : register(t3);
Texture2D<float4> in_spec_alb : register(t4);
Texture2D<float4> in_normals  : register(t5);
Texture2D<float>  in_hit      : register(t6);

RWTexture2D<float>  out_linear_depth : register(u0);
RWTexture2D<float4> out_motion       : register(u1);
RWTexture2D<float4> out_normals      : register(u2);
RWTexture2D<float4> out_spec_sig     : register(u3);
RWTexture2D<float4> out_diff_sig     : register(u4);
RWTexture2D<float4> out_residual     : register(u5);

float2 oct_encode(float3 n) {
    float l1 = abs(n.x) + abs(n.y) + abs(n.z);
    n /= max(l1, 1e-6);
    float2 e = n.xy;
    if (n.z < 0.0) {
        float2 s = float2(e.x >= 0.0 ? 1.0 : -1.0, e.y >= 0.0 ? 1.0 : -1.0);
        e = (1.0 - abs(e.yx)) * s;
    }
    return e * 0.5 + 0.5;
}

bool finite1(float x) {
    return (asuint(x) & 0x7f800000u) != 0x7f800000u;
}

bool2 finite2(float2 v) {
    return (asuint(v) & 0x7f800000u) != 0x7f800000u;
}

bool3 finite3(float3 v) {
    return (asuint(v) & 0x7f800000u) != 0x7f800000u;
}

float3 safe_fp16(float3 v) {
    return all(finite3(v)) ? clamp(v, 0.0, 65000.0) : float3(0.0, 0.0, 0.0);
}

float linearize_depth(float hw_d) {
    float d = saturate(hw_d);
    bool inv = (flags & 1u) != 0u;
    float z_ndc = inv ? (1.0 - d) : d;
    float denom = far_plane - z_ndc * (far_plane - near_plane);
    return clamp((near_plane * far_plane) / max(denom, 1e-5), near_plane, far_plane);
}

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height) return;
    int2 px = int2(id.xy);

    float3 raw_color = safe_fp16(in_color[px].rgb);
    float3 diff_alb = safe_fp16(in_diff_alb[px].rgb);
    float3 spec_alb = safe_fp16(in_spec_alb[px].rgb);
    float4 nr = in_normals[px];
    float3 world_n = nr.xyz;
    float n_len2 = dot(world_n, world_n);
    float lin_z = linearize_depth(in_depth[px]);
    out_linear_depth[px] = lin_z;

    float2 mv = in_motion[px].xy;
    if (!all(finite2(mv))) mv = float2(0.0, 0.0);

    // Sky, unwritten G-buffer pixels, or pure emissives bypass denoising cleanly via residual.
    float alb_sum = dot(diff_alb + spec_alb, float3(1.0, 1.0, 1.0));
    bool valid_surface = (lin_z < far_plane * 0.985) && (n_len2 > 1e-4) && (alb_sum > 1e-3);
    if (!valid_surface) {
        out_motion[px] = float4(mv, 0.0, 0.0);
        out_normals[px] = float4(0.5, 0.5, 1.0, 0.0);
        // Carry sky/emissive color so the denoiser does not bleed black halos onto silhouettes.
        out_spec_sig[px] = float4(raw_color, 0.0);
        out_diff_sig[px] = float4(raw_color, 0.0);
        out_residual[px] = float4(raw_color, 1.0);
        return;
    }

    world_n *= rsqrt(n_len2);
    float roughness = saturate(nr.w);
    out_normals[px] = float4(oct_encode(world_n), roughness, 0.0);

    // Reconstruct current view-space position (left-handed +Z forward) and compute depth delta.
    float2 uv = (float2(px) + 0.5) / float2((float)width, (float)height);
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    float3 view_pos = float3(ndc.x * inv_scale_x * lin_z, ndc.y * inv_scale_y * lin_z, lin_z);
    float depth_delta = 0.0;
    if ((flags & 2u) != 0u) {
        float3 world_pos = mul(float4(view_pos, 1.0), inv_view).xyz;
        float3 prev_view_pos = mul(float4(world_pos, 1.0), prev_view).xyz;
        depth_delta = prev_view_pos.z - lin_z;
        if (!finite1(depth_delta)) depth_delta = 0.0;
        else depth_delta = clamp(depth_delta, -far_plane, far_plane);
    }
    out_motion[px] = float4(mv, depth_delta, 0.0);

    // Energy-conserving demodulation into specular & diffuse indirect radiance lobes.
    float3 s_alb = clamp(spec_alb, 1e-4, 1.0);
    float3 d_alb = clamp(diff_alb, 1e-4, 1.0);
    float3 w_sum = s_alb + d_alb;
    float3 spec_share = s_alb / w_sum;
    float3 spec_col = raw_color * spec_share;
    float3 diff_col = raw_color - spec_col;

    float3 demod_spec = safe_fp16(spec_col / s_alb);
    float3 demod_diff = safe_fp16(diff_col / d_alb);
    float3 remod = demod_spec * s_alb + demod_diff * d_alb;
    float3 residual = max(raw_color - remod, 0.0);

    float hit_dist = 0.0;
    if ((flags & 4u) != 0u && roughness < 0.35) {
        float h = in_hit[px];
        if (finite1(h) && h > 0.0) hit_dist = clamp(h, 0.0, 65000.0);
    }

    out_spec_sig[px] = float4(demod_spec, hit_dist);
    out_diff_sig[px] = float4(demod_diff, 0.0);
    // Preserve crisp mirror reflections by how much light is specular (`72-kittygasm 000e2bd`).
    float spec_luma = dot(spec_col, float3(0.2126, 0.7152, 0.0722));
    float diff_luma = dot(diff_col, float3(0.2126, 0.7152, 0.0722));
    float mirror = (1.0 - smoothstep(0.05, 0.15, roughness))
        * saturate(spec_luma / max(spec_luma + diff_luma, 1e-3));
    out_residual[px] = float4(residual, mirror);
}
"#;

const COMPOSE_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), DescriptorTable(SRV(t0, numDescriptors=6), UAV(u0, numDescriptors=1))"
cbuffer CompCB : register(b0) {
    uint width;
    uint height;
};
Texture2D<float4> in_spec_dn  : register(t0);
Texture2D<float4> in_diff_dn  : register(t1);
Texture2D<float4> in_spec_alb : register(t2);
Texture2D<float4> in_diff_alb : register(t3);
Texture2D<float4> in_residual : register(t4);
Texture2D<float4> in_raw      : register(t5);

RWTexture2D<float4> out_color : register(u0);

bool3 finite3(float3 v) {
    return (asuint(v) & 0x7f800000u) != 0x7f800000u;
}

float3 safe_fp16(float3 v) {
    return all(finite3(v)) ? clamp(v, 0.0, 65000.0) : float3(0.0, 0.0, 0.0);
}

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height) return;
    int2 px = int2(id.xy);

    float4 res_tex = in_residual[px];
    float3 raw = safe_fp16(in_raw[px].rgb);
    if (res_tex.a >= 1.0) {
        out_color[px] = float4(raw, 1.0);
        return;
    }

    float3 s_alb = clamp(safe_fp16(in_spec_alb[px].rgb), 1e-4, 1.0);
    float3 d_alb = clamp(safe_fp16(in_diff_alb[px].rgb), 1e-4, 1.0);
    float3 spec_dn = safe_fp16(in_spec_dn[px].rgb);
    float3 diff_dn = safe_fp16(in_diff_dn[px].rgb);

    float3 composed = spec_dn * s_alb + diff_dn * d_alb + safe_fp16(res_tex.rgb);
    float3 final_rgb = lerp(composed, raw, saturate(res_tex.a));
    out_color[px] = float4(safe_fp16(final_rgb), 1.0);
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct PackConstants {
    inv_view: [f32; 16],
    prev_view: [f32; 16],
    width: u32,
    height: u32,
    inv_scale_x: f32,
    inv_scale_y: f32,
    near_plane: f32,
    far_plane: f32,
    flags: u32,
    _pad: f32,
}

struct Pipeline {
    pack_root: ID3D12RootSignature,
    pack_pso: ID3D12PipelineState,
    comp_root: ID3D12RootSignature,
    comp_pso: ID3D12PipelineState,
}

unsafe impl Send for Pipeline {}
unsafe impl Sync for Pipeline {}

impl Pipeline {
    fn new(device: &ID3D12Device) -> Result<Self, String> {
        let pack_bc = crate::host::compile(PACK_HLSL, windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .map_err(|e| format!("FSR-RR pack HLSL compile: {e}"))?;
        let comp_bc = crate::host::compile(COMPOSE_HLSL, windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .map_err(|e| format!("FSR-RR compose HLSL compile: {e}"))?;
        // SAFETY: valid compiled cs_5_1 bytecode with embedded `[RootSignature(RS)]`.
        unsafe {
            let pack_root: ID3D12RootSignature = device
                .CreateRootSignature(0, &pack_bc)
                .map_err(|e| format!("FSR-RR pack CreateRootSignature: {e}"))?;
            let pack_pso: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&pack_root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: pack_bc.as_ptr().cast(), BytecodeLength: pack_bc.len() },
                    ..Default::default()
                })
                .map_err(|e| format!("FSR-RR pack CreateComputePipelineState: {e}"))?;
            let comp_root: ID3D12RootSignature = device
                .CreateRootSignature(0, &comp_bc)
                .map_err(|e| format!("FSR-RR compose CreateRootSignature: {e}"))?;
            let comp_pso: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&comp_root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: comp_bc.as_ptr().cast(), BytecodeLength: comp_bc.len() },
                    ..Default::default()
                })
                .map_err(|e| format!("FSR-RR compose CreateComputePipelineState: {e}"))?;
            Ok(Self { pack_root, pack_pso, comp_root, comp_pso })
        }
    }
}

fn pipeline(device: &ID3D12Device) -> Result<&'static Pipeline, String> {
    static PIPE: OnceLock<Result<Pipeline, String>> = OnceLock::new();
    PIPE.get_or_init(|| Pipeline::new(device)).as_ref().map_err(String::clone)
}

struct Targets {
    size: [u32; 2],
    linear_depth: ID3D12Resource,
    motion: ID3D12Resource,
    normals: ID3D12Resource,
    spec_in: ID3D12Resource,
    spec_out: ID3D12Resource,
    diff_in: ID3D12Resource,
    diff_out: ID3D12Resource,
    residual: ID3D12Resource,
    composed: ID3D12Resource,
    cb_upload: ID3D12Resource,
}

/// Ref-counted FidelityFX denoiser context held by both `STATE` and every in-flight `HostList`
/// (`list.hold(Box::new(Arc::clone(&st.ctx)))`) so `ffxDestroyContext` runs only after the GPU
/// retires every list referencing it (`27-cnf-kittygasm` `ac71639`).
struct DenoiserCtx {
    ctx: Mutex<ffx::Context>,
    max_size: [u32; 2],
}

// SAFETY: `ffx::Context` is serialized through `ctx`'s mutex and destroyed only after GPU retirement.
unsafe impl Send for DenoiserCtx {}
unsafe impl Sync for DenoiserCtx {}

impl Drop for DenoiserCtx {
    fn drop(&mut self) {
        let ctx = self.ctx.get_mut().unwrap_or_else(|e| e.into_inner());
        if !ctx.is_null()
            && let Some(api) = ffx::api(Library::Amd)
        {
            // SAFETY: valid FidelityFX denoiser context with no in-flight GPU work remaining.
            let rc = unsafe { (api.destroy)(ctx, std::ptr::null()) };
            if rc != ffx::OK {
                tracing::warn!(rc, "AMD FSR Ray Regeneration: ffxDestroyContext returned non-OK");
            }
            *ctx = std::ptr::null_mut();
        }
    }
}

struct DenoiserState {
    ctx: Arc<DenoiserCtx>,
    targets: Targets,
    frame_index: u32,
    last_cam_pos: [f32; 3],
    prev_view_lh: [f32; 16],
    has_prev_view: bool,
}

// SAFETY: `DenoiserState` is accessed exclusively under `STATE`'s mutex.
unsafe impl Send for DenoiserState {}

struct HeapRing {
    heap: ID3D12DescriptorHeap,
    tokens: Vec<Arc<()>>,
    next: usize,
}

// SAFETY: D3D12 descriptor heaps are free-threaded; slot selection is serialized under `HEAP_RING`.
unsafe impl Send for HeapRing {}

impl HeapRing {
    fn new(device: &ID3D12Device, slots: usize) -> Result<Self, String> {
        let heap = make_heap(device, VIEWS * slots as u32)?;
        Ok(Self { heap, tokens: (0..slots).map(|_| Arc::new(())).collect(), next: 0 })
    }

    fn take(&mut self) -> Option<(ID3D12DescriptorHeap, usize, Arc<()>)> {
        let len = self.tokens.len();
        let slot = (0..len).map(|i| (self.next + i) % len).find(|&s| Arc::strong_count(&self.tokens[s]) == 1)?;
        std::sync::atomic::fence(Ordering::Acquire);
        self.next = (slot + 1) % len;
        Some((self.heap.clone(), slot, self.tokens[slot].clone()))
    }
}

static AVAILABLE: OnceLock<Result<String, String>> = OnceLock::new();
static PROVIDER_VERSION: OnceLock<Option<(u64, String)>> = OnceLock::new();
static STATE: Mutex<Option<DenoiserState>> = Mutex::new(None);
static HEAP_RING: Mutex<Option<HeapRing>> = Mutex::new(None);
static RUNTIME_WARNINGS: AtomicU64 = AtomicU64::new(0);

unsafe extern "C" fn denoiser_message(kind: u32, text: *const u16) {
    let n = RUNTIME_WARNINGS.fetch_add(1, Ordering::Relaxed);
    if text.is_null() || n >= 50 {
        return;
    }
    let mut len = 0usize;
    // SAFETY: FidelityFX passes a null-terminated UTF-16 string valid for the callback duration.
    while unsafe { text.add(len).read() } != 0 {
        len += 1;
    }
    // SAFETY: `len` valid UTF-16 code units measured above.
    let msg = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(text, len) });
    let level = if kind == 0 { "error" } else { "warning" };
    tracing::warn!(level, "AMD FSR Ray Regeneration runtime: {}", msg.trim_end());
}

fn validation_enabled() -> bool {
    std::env::var("LARP_FSR_RR_VALIDATION")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
}

pub fn prepare() -> Result<String, String> {
    AVAILABLE
        .get_or_init(|| {
            let _ = ffx::prepare(Library::Amd);
            let Some(api) = ffx::api(Library::Amd) else {
                return Err("AMD FidelityFX loader not available".to_owned());
            };
            let versions = ffx::versions(Library::Amd, ffx::CREATE_DENOISER);
            if versions.is_empty() {
                return Err("amd_fidelityfx_denoiser_dx12.dll missing in bin\\fsr\\ (or GPU unsupported)".to_owned());
            }
            let _ = PROVIDER_VERSION.set(versions.first().cloned());
            let cfg = ffx::ConfigureGlobalDebug {
                header: Header::new(ffx::CONFIGURE_GLOBALDEBUG),
                effect_id: ffx::EFFECT_ID_DENOISER,
                message: Some(denoiser_message),
                debug_level: if validation_enabled() {
                    ffx::GLOBALDEBUG_LEVEL_VERBOSE
                } else {
                    ffx::GLOBALDEBUG_LEVEL_WARNINGS
                },
            };
            // SAFETY: global configure call (null context) with static callback pointer.
            let _ = unsafe { (api.configure)(std::ptr::null_mut(), &cfg.header) };
            let names: Vec<&str> = versions.iter().map(|(_, n)| n.as_str()).collect();
            Ok(format!("AMD FidelityFX Ray Regeneration ready (versions: {})", names.join(", ")))
        })
        .clone()
}

pub fn available() -> bool {
    AVAILABLE.get().is_some_and(Result::is_ok)
}

pub fn unavailable_reason() -> String {
    match AVAILABLE.get() {
        Some(Err(why)) => why.clone(),
        Some(Ok(_)) => "ready".to_owned(),
        None => "not initialized".to_owned(),
    }
}

pub(super) fn release_targets() {
    // Any in-flight HostList still holds `Arc<DenoiserCtx>` and `list.keep(res)` until GPU retirement.
    let old = STATE.lock().unwrap_or_else(|e| e.into_inner()).take();
    drop(old);
    let ring = HEAP_RING.lock().unwrap_or_else(|e| e.into_inner()).take();
    drop(ring);
}

const DEFAULT_HEAP: D3D12_HEAP_PROPERTIES = D3D12_HEAP_PROPERTIES {
    Type: D3D12_HEAP_TYPE_DEFAULT,
    CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
    MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
    CreationNodeMask: 0,
    VisibleNodeMask: 0,
};

const UPLOAD_HEAP: D3D12_HEAP_PROPERTIES = D3D12_HEAP_PROPERTIES {
    Type: D3D12_HEAP_TYPE_UPLOAD,
    CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
    MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
    CreationNodeMask: 0,
    VisibleNodeMask: 0,
};

fn create_uav_tex(device: &ID3D12Device, size: [u32; 2], format: DXGI_FORMAT) -> Result<ID3D12Resource, String> {
    let mut tex: Option<ID3D12Resource> = None;
    // SAFETY: standard committed UAV-capable 2D texture in ALL_SHADER_RESOURCE.
    unsafe {
        device
            .CreateCommittedResource(
                &DEFAULT_HEAP,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: u64::from(size[0]),
                    Height: size[1],
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: format,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
                None,
                &mut tex,
            )
            .map_err(|e| format!("FSR-RR CreateCommittedResource({:?}): {e}", format))?;
    }
    let tex = tex.ok_or("FSR-RR texture creation returned null")?;
    crate::hostmem::committed(crate::hostmem::Pool::RayReconstruction, &DEFAULT_HEAP, &tex);
    Ok(tex)
}

fn create_cb_upload(device: &ID3D12Device) -> Result<ID3D12Resource, String> {
    let mut buf: Option<ID3D12Resource> = None;
    // SAFETY: 8 x 256-byte ring-buffered CBV upload buffer so in-flight frames never alias.
    unsafe {
        device
            .CreateCommittedResource(
                &UPLOAD_HEAP,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: (CB_SLOTS * CB_STRIDE) as u64,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_UNKNOWN,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut buf,
            )
            .map_err(|e| format!("FSR-RR CB upload buffer: {e}"))?;
    }
    let buf = buf.ok_or("FSR-RR CB upload buffer null")?;
    crate::hostmem::committed(crate::hostmem::Pool::RayReconstruction, &UPLOAD_HEAP, &buf);
    Ok(buf)
}

fn create_targets(device: &ID3D12Device, size: [u32; 2]) -> Result<Targets, String> {
    let f16 = DXGI_FORMAT_R16G16B16A16_FLOAT;
    Ok(Targets {
        size,
        linear_depth: create_uav_tex(device, size, DXGI_FORMAT_R32_FLOAT)?,
        motion: create_uav_tex(device, size, f16)?,
        normals: create_uav_tex(device, size, f16)?,
        spec_in: create_uav_tex(device, size, f16)?,
        spec_out: create_uav_tex(device, size, f16)?,
        diff_in: create_uav_tex(device, size, f16)?,
        diff_out: create_uav_tex(device, size, f16)?,
        residual: create_uav_tex(device, size, f16)?,
        composed: create_uav_tex(device, size, f16)?,
        cb_upload: create_cb_upload(device)?,
    })
}

fn create_ctx(max_size: [u32; 2]) -> Result<Arc<DenoiserCtx>, String> {
    let api = ffx::api(Library::Amd).ok_or("AMD FidelityFX API unavailable")?;
    if ffx::device_removed() {
        return Err("host device removed".to_owned());
    }
    let mut backend = ffx::backend().ok_or("no host D3D12 device")?;
    let mut override_ver = PROVIDER_VERSION.get().and_then(|v| v.as_ref()).map(|(id, _)| ffx::OverrideVersion {
        header: Header::new(ffx::OVERRIDE_VERSION),
        version_id: *id,
    });
    if let Some(ref mut ov) = override_ver {
        backend.header.next = &mut ov.header;
    }
    let create_flags = if validation_enabled() { FFX_DENOISER_ENABLE_VALIDATION } else { 0 };
    let mut desc = CreateDenoiser {
        header: Header { kind: ffx::CREATE_DENOISER, next: &mut backend.header },
        version: FFX_DENOISER_VERSION,
        max_render_size: Dimensions2D { width: max_size[0], height: max_size[1] },
        signal_flags: FFX_DENOISER_SIGNAL_INDIRECT_DIFFUSE | FFX_DENOISER_SIGNAL_INDIRECT_SPECULAR,
        checkerboard_signal_flags: 0,
        flags: create_flags,
    };
    let mut ctx: ffx::Context = std::ptr::null_mut();
    // SAFETY: valid FidelityFX denoiser create chain.
    let rc = unsafe { (api.create)(&mut ctx, &mut desc.header, std::ptr::null()) };
    if rc != ffx::OK || ctx.is_null() {
        return Err(format!("ffxCreateContext(DENOISER) failed ({rc})"));
    }
    let running = PROVIDER_VERSION.get().and_then(|v| v.as_ref()).map(|(_, name)| name.as_str()).unwrap_or("?");
    tracing::info!(
        max_render = format_args!("{}x{}", max_size[0], max_size[1]),
        provider = running,
        validation = create_flags != 0,
        "AMD FSR Ray Regeneration: denoiser context created"
    );
    Ok(Arc::new(DenoiserCtx { ctx: Mutex::new(ctx), max_size }))
}

fn srv_format_for_depth(fmt: DXGI_FORMAT) -> DXGI_FORMAT {
    match fmt {
        DXGI_FORMAT_D32_FLOAT | DXGI_FORMAT_R32_TYPELESS => DXGI_FORMAT_R32_FLOAT,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT | DXGI_FORMAT_R32G8X24_TYPELESS => DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        DXGI_FORMAT_D24_UNORM_S8_UINT | DXGI_FORMAT_R24G8_TYPELESS => DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        DXGI_FORMAT_D16_UNORM | DXGI_FORMAT_R16_TYPELESS => DXGI_FORMAT_R16_UNORM,
        other => other,
    }
}

fn srv_format_for_color(fmt: DXGI_FORMAT) -> DXGI_FORMAT {
    match fmt {
        DXGI_FORMAT_R16G16B16A16_TYPELESS => DXGI_FORMAT_R16G16B16A16_FLOAT,
        DXGI_FORMAT_R32G32B32A32_TYPELESS => DXGI_FORMAT_R32G32B32A32_FLOAT,
        DXGI_FORMAT_R16G16_TYPELESS => DXGI_FORMAT_R16G16_FLOAT,
        DXGI_FORMAT_R32G32_TYPELESS => DXGI_FORMAT_R32G32_FLOAT,
        DXGI_FORMAT_R16_TYPELESS => DXGI_FORMAT_R16_FLOAT,
        DXGI_FORMAT_R32_TYPELESS => DXGI_FORMAT_R32_FLOAT,
        DXGI_FORMAT_R10G10B10A2_TYPELESS => DXGI_FORMAT_R10G10B10A2_UNORM,
        DXGI_FORMAT_R8G8B8A8_TYPELESS => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_TYPELESS => DXGI_FORMAT_B8G8R8A8_UNORM,
        other => other,
    }
}

/// Converts a row-major right-handed `world_to_view` matrix to left-handed (+Z forward) by
/// negating column 2 (`z' = -z`).
fn flip_view_to_lh(mut m: [f32; 16]) -> [f32; 16] {
    for r in 0..4 {
        m[r * 4 + 2] = -m[r * 4 + 2];
    }
    m
}

/// Converts a row-major right-handed `view_to_world` matrix to left-handed (+Z forward) by
/// negating row 2 (matching `flip_view_to_lh`'s inverse).
fn flip_inv_view_to_lh(mut m: [f32; 16]) -> [f32; 16] {
    for c in 0..3 {
        m[8 + c] = -m[8 + c];
    }
    m
}

fn make_heap(device: &ID3D12Device, count: u32) -> Result<ID3D12DescriptorHeap, String> {
    // SAFETY: shader-visible descriptor heap for pack + compose passes.
    unsafe {
        device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: count,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                ..Default::default()
            })
            .map_err(|e| format!("FSR-RR CreateDescriptorHeap: {e}"))
    }
}

/// Acquires a free 20-descriptor slot from the reusable shader-visible heap ring, keeping
/// the slot's token on `list` until the GPU completes execution.
fn views_slot(list: &HostList, device: &ID3D12Device) -> Result<(ID3D12DescriptorHeap, usize), String> {
    let mut ring = HEAP_RING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(r) = ring.as_mut()
        && let Some((heap, slot, token)) = r.take()
    {
        list.hold(Box::new(token));
        return Ok((heap, slot));
    }
    let slots = ring.as_ref().map_or(RING_SLOTS, |r| r.tokens.len() * 2);
    if slots <= RING_MOST {
        let r = ring.insert(HeapRing::new(device, slots)?);
        if let Some((heap, slot, token)) = r.take() {
            list.hold(Box::new(token));
            return Ok((heap, slot));
        }
    }
    Ok((make_heap(device, VIEWS)?, 0))
}

/// Denoises `p.colour` at render resolution using AMD FSR Ray Regeneration and returns the
/// denoised HDR texture (in `ALL_SHADER_RESOURCE` state) to feed directly into FSR upscaling.
pub(crate) fn denoise(list: &HostList, p: &DispatchParams<'_>, guides: &Guides) -> Result<ID3D12Resource, String> {
    if !available() {
        return Err(unavailable_reason());
    }
    if p.render[0] == 0 || p.render[1] == 0 {
        return Err("render size is zero".to_owned());
    }
    if ffx::device_removed() {
        return Err("host device removed".to_owned());
    }
    let host = crate::host::host().ok_or("no host D3D12 device")?;
    let api = ffx::api(Library::Amd).ok_or("AMD FidelityFX API unavailable")?;
    let pipe = pipeline(&host.device)?;

    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let need_max = [p.render[0].max(p.upscale[0]), p.render[1].max(p.upscale[1])];
    let mut render_changed = false;
    let needs_new_ctx = guard
        .as_ref()
        .is_none_or(|s| p.render[0] > s.ctx.max_size[0] || p.render[1] > s.ctx.max_size[1]);
    if needs_new_ctx {
        let ctx = create_ctx(need_max)?;
        let targets = create_targets(&host.device, p.render)?;
        *guard = Some(DenoiserState {
            ctx,
            targets,
            frame_index: 0,
            last_cam_pos: [0.0; 3],
            prev_view_lh: [0.0; 16],
            has_prev_view: false,
        });
        render_changed = true;
    } else if let Some(st) = guard.as_mut()
        && st.targets.size != p.render
    {
        st.targets = create_targets(&host.device, p.render)?;
        render_changed = true;
    }
    let st = guard.as_mut().unwrap();

    // Keep the FidelityFX context alive until this command list finishes on the GPU.
    list.hold(Box::new(Arc::clone(&st.ctx)));

    let reset = p.reset || render_changed || super::switching(true) || !st.has_prev_view;
    let aspect = p.render[0] as f32 / p.render[1] as f32;
    let near = if p.planes[0].is_finite() && p.planes[0] > 1e-4 { p.planes[0] } else { 0.1 };
    let far = if p.planes[1].is_finite() && p.planes[1] > near + 1.0 { p.planes[1].min(100_000.0) } else { 10_000.0 };
    let fov = p.fov.clamp(0.05, std::f32::consts::PI - 0.05);
    let tan_half_y = (0.5 * fov).tan();
    let tan_half_x = tan_half_y * aspect;

    let (view_lh, inv_view_lh, cam_pos) = if let Some(v) = guides.view {
        (
            flip_view_to_lh(v.world_to_view_flat()),
            flip_inv_view_to_lh(v.view_to_world_flat()),
            v.position,
        )
    } else {
        let id = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        (id, id, [0.0; 3])
    };
    let prev_view_lh = if reset || !st.has_prev_view { view_lh } else { st.prev_view_lh };
    let cam_delta = if reset || !st.has_prev_view {
        [0.0, 0.0, 0.0]
    } else {
        [
            st.last_cam_pos[0] - cam_pos[0],
            st.last_cam_pos[1] - cam_pos[1],
            st.last_cam_pos[2] - cam_pos[2],
        ]
    };
    let proj_lh = View::projection_row_major(fov, aspect, near, far, false, false);

    // Upload pack constant buffer.
    let cb = PackConstants {
        inv_view: inv_view_lh,
        prev_view: prev_view_lh,
        width: p.render[0],
        height: p.render[1],
        inv_scale_x: tan_half_x,
        inv_scale_y: tan_half_y,
        near_plane: near,
        far_plane: far,
        flags: u32::from(p.ctx_flags & FFX_DEPTH_INVERTED != 0)
            | (u32::from(guides.view.is_some()) << 1)
            | (u32::from(guides.hit.is_some()) << 2),
        _pad: 0.0,
    };
    let cb_slot = (st.frame_index as usize) % CB_SLOTS;
    let cb_offset = cb_slot * CB_STRIDE;
    let cb_gpu_va = unsafe { st.targets.cb_upload.GetGPUVirtualAddress() } + cb_offset as u64;
    // SAFETY: `cb_upload` is `CB_SLOTS * CB_STRIDE` bytes, kept alive by `list.keep`.
    unsafe {
        let mut mapped = std::ptr::null_mut();
        let read_none = D3D12_RANGE { Begin: 0, End: 0 };
        st.targets
            .cb_upload
            .Map(0, Some(&read_none), Some(&mut mapped))
            .map_err(|e| format!("FSR-RR CB map: {e}"))?;
        let dst = (mapped as *mut u8).add(cb_offset);
        std::ptr::copy_nonoverlapping(&cb as *const PackConstants as *const u8, dst, std::mem::size_of::<PackConstants>());
        let written = D3D12_RANGE { Begin: cb_offset, End: cb_offset + std::mem::size_of::<PackConstants>() };
        st.targets.cb_upload.Unmap(0, Some(&written));
    }

    let (heap, slot) = views_slot(list, &host.device)?;
    let srv_desc = |format: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
        },
    };
    let uav_desc = |format: DXGI_FORMAT| D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV::default() },
    };

    let (pack_table, comp_table) = unsafe {
        let step = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let slot_bytes = slot * VIEWS as usize * step;
        let cpu_base = heap.GetCPUDescriptorHandleForHeapStart().ptr + slot_bytes;
        let gpu_base = heap.GetGPUDescriptorHandleForHeapStart().ptr + slot_bytes as u64;
        let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu_base + i * step };

        let colour_fmt = srv_format_for_color(p.colour.GetDesc().Format);
        let depth_fmt = srv_format_for_depth(p.depth.GetDesc().Format);
        let motion_fmt = srv_format_for_color(p.motion.GetDesc().Format);
        let albedo_fmt = srv_format_for_color(guides.albedo.GetDesc().Format);
        let spec_fmt = srv_format_for_color(guides.specular.GetDesc().Format);
        let norm_fmt = srv_format_for_color(guides.normals.GetDesc().Format);

        // Pack SRVs (0..7)
        host.device.CreateShaderResourceView(p.colour, Some(&srv_desc(colour_fmt)), at(0));
        host.device.CreateShaderResourceView(p.depth, Some(&srv_desc(depth_fmt)), at(1));
        host.device.CreateShaderResourceView(p.motion, Some(&srv_desc(motion_fmt)), at(2));
        host.device.CreateShaderResourceView(&guides.albedo, Some(&srv_desc(albedo_fmt)), at(3));
        host.device.CreateShaderResourceView(&guides.specular, Some(&srv_desc(spec_fmt)), at(4));
        host.device.CreateShaderResourceView(&guides.normals, Some(&srv_desc(norm_fmt)), at(5));
        let hit_fmt = guides.hit.as_ref().map_or(DXGI_FORMAT_R16_FLOAT, |h| srv_format_for_color(h.GetDesc().Format));
        host.device.CreateShaderResourceView(guides.hit.as_ref(), Some(&srv_desc(hit_fmt)), at(6));

        // Pack UAVs (7..13)
        host.device.CreateUnorderedAccessView(&st.targets.linear_depth, None, Some(&uav_desc(DXGI_FORMAT_R32_FLOAT)), at(7));
        host.device.CreateUnorderedAccessView(&st.targets.motion, None, Some(&uav_desc(DXGI_FORMAT_R16G16B16A16_FLOAT)), at(8));
        host.device.CreateUnorderedAccessView(&st.targets.normals, None, Some(&uav_desc(DXGI_FORMAT_R16G16B16A16_FLOAT)), at(9));
        host.device.CreateUnorderedAccessView(&st.targets.spec_in, None, Some(&uav_desc(DXGI_FORMAT_R16G16B16A16_FLOAT)), at(10));
        host.device.CreateUnorderedAccessView(&st.targets.diff_in, None, Some(&uav_desc(DXGI_FORMAT_R16G16B16A16_FLOAT)), at(11));
        host.device.CreateUnorderedAccessView(&st.targets.residual, None, Some(&uav_desc(DXGI_FORMAT_R16G16B16A16_FLOAT)), at(12));

        // Compose SRVs (13..19) + UAV (19)
        host.device.CreateShaderResourceView(&st.targets.spec_out, Some(&srv_desc(DXGI_FORMAT_R16G16B16A16_FLOAT)), at(13));
        host.device.CreateShaderResourceView(&st.targets.diff_out, Some(&srv_desc(DXGI_FORMAT_R16G16B16A16_FLOAT)), at(14));
        host.device.CreateShaderResourceView(&guides.specular, Some(&srv_desc(spec_fmt)), at(15));
        host.device.CreateShaderResourceView(&guides.albedo, Some(&srv_desc(albedo_fmt)), at(16));
        host.device.CreateShaderResourceView(&st.targets.residual, Some(&srv_desc(DXGI_FORMAT_R16G16B16A16_FLOAT)), at(17));
        host.device.CreateShaderResourceView(p.colour, Some(&srv_desc(colour_fmt)), at(18));
        host.device.CreateUnorderedAccessView(&st.targets.composed, None, Some(&uav_desc(DXGI_FORMAT_R16G16B16A16_FLOAT)), at(19));

        (
            D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu_base },
            D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu_base + (13 * step) as u64 },
        )
    };

    // Keep all intermediate resources alive until the command list retires.
    for res in [
        &st.targets.linear_depth,
        &st.targets.motion,
        &st.targets.normals,
        &st.targets.spec_in,
        &st.targets.spec_out,
        &st.targets.diff_in,
        &st.targets.diff_out,
        &st.targets.residual,
        &st.targets.composed,
        &st.targets.cb_upload,
    ] {
        list.keep(res);
    }
    list.keep(&heap);

    let gx = p.render[0].div_ceil(GROUP);
    let gy = p.render[1].div_ceil(GROUP);

    // 1. Pack compute pass (pure legacy ResourceBarrier so FidelityFX never sees enhanced/legacy mixing).
    let pack_outs = [
        &st.targets.linear_depth,
        &st.targets.motion,
        &st.targets.normals,
        &st.targets.spec_in,
        &st.targets.diff_in,
        &st.targets.residual,
    ];
    record_legacy_transitions(
        &list.list,
        &pack_outs,
        D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    // SAFETY: valid open command list, root signature, PSO, CBV, descriptor table.
    unsafe {
        list.list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.list.SetComputeRootSignature(&pipe.pack_root);
        list.list.SetPipelineState(&pipe.pack_pso);
        list.list.SetComputeRootConstantBufferView(0, cb_gpu_va);
        list.list.SetComputeRootDescriptorTable(1, pack_table);
        list.list.Dispatch(gx, gy, 1);
    }
    record_legacy_transitions(
        &list.list,
        &pack_outs,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
    );

    // 2. AMD FidelityFX Ray Regeneration dispatch.
    let denoise_outs = [&st.targets.spec_out, &st.targets.diff_out];
    record_legacy_transitions(
        &list.list,
        &denoise_outs,
        D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );

    let mut diff_desc = DispatchIndirectDiffuse {
        header: Header::new(ffx::DISPATCH_DENOISER_INDIRECT_DIFFUSE),
        signal: DenoiserSignal {
            input: ffx::resource(&st.targets.diff_in, ffx::STATE_PIXEL_COMPUTE_READ),
            output: ffx::resource(&st.targets.diff_out, ffx::STATE_UNORDERED_ACCESS),
            checkerboard_origin: 0,
        },
    };
    let mut spec_desc = DispatchIndirectSpecular {
        header: Header { kind: ffx::DISPATCH_DENOISER_INDIRECT_SPECULAR, next: &mut diff_desc.header },
        signal: DenoiserSignal {
            input: ffx::resource(&st.targets.spec_in, ffx::STATE_PIXEL_COMPUTE_READ),
            output: ffx::resource(&st.targets.spec_out, ffx::STATE_UNORDERED_ACCESS),
            checkerboard_origin: 0,
        },
    };
    let mv_scale_x = p.vectors_scale[0] / p.render[0] as f32;
    let mv_scale_y = p.vectors_scale[1] / p.render[1] as f32;

    let dispatch = DispatchDenoiser {
        header: Header { kind: ffx::DISPATCH_DENOISER, next: &mut spec_desc.header },
        command_list: list.list.as_raw(),
        linear_depth: ffx::resource(&st.targets.linear_depth, ffx::STATE_PIXEL_COMPUTE_READ),
        motion_vectors: ffx::resource(&st.targets.motion, ffx::STATE_PIXEL_COMPUTE_READ),
        normals: ffx::resource(&st.targets.normals, ffx::STATE_PIXEL_COMPUTE_READ),
        specular_albedo: ffx::resource(&guides.specular, ffx::STATE_PIXEL_COMPUTE_READ),
        diffuse_albedo: ffx::resource(&guides.albedo, ffx::STATE_PIXEL_COMPUTE_READ),
        motion_vector_scale: FloatCoords3D { x: mv_scale_x, y: mv_scale_y, z: 1.0 },
        // Per ffx_denoiser.h: subpixel jitter offset is expressed in screen pixels.
        jitter_offsets: FloatCoords2D { x: p.jitter[0], y: p.jitter[1] },
        camera_position_delta: FloatCoords3D { x: cam_delta[0], y: cam_delta[1], z: cam_delta[2] },
        view: Matrix4x4 { data: view_lh },
        projection: Matrix4x4 { data: proj_lh },
        linear_depth_bounds: FloatBounds { min: near, max: far },
        render_size: Dimensions2D { width: p.render[0], height: p.render[1] },
        frame_index: st.frame_index,
        flags: FFX_DENOISER_DISPATCH_NON_GAMMA_ALBEDO | if reset { FFX_DENOISER_DISPATCH_RESET } else { 0 },
    };

    let rc = {
        let mut ctx_guard = st.ctx.ctx.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: live FidelityFX denoiser context held by `list.hold`, open command list, chained descriptors.
        unsafe { (api.dispatch)(&mut *ctx_guard, &dispatch.header) }
    };
    record_legacy_transitions(
        &list.list,
        &denoise_outs,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
    );
    if rc != ffx::OK {
        return Err(format!("ffxDispatch(DENOISER) failed ({rc})"));
    }

    // 3. Compose compute pass -> denoised HDR color texture in ALL_SHADER_RESOURCE.
    let comp_outs = [&st.targets.composed];
    record_legacy_transitions(
        &list.list,
        &comp_outs,
        D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    // SAFETY: rebind descriptor heap (FidelityFX dispatch changed it), root signature, PSO.
    unsafe {
        list.list.SetDescriptorHeaps(&[Some(heap)]);
        list.list.SetComputeRootSignature(&pipe.comp_root);
        list.list.SetPipelineState(&pipe.comp_pso);
        list.list.SetComputeRoot32BitConstants(0, 2, p.render.as_ptr().cast(), 0);
        list.list.SetComputeRootDescriptorTable(1, comp_table);
        list.list.Dispatch(gx, gy, 1);
    }
    record_legacy_transitions(
        &list.list,
        &comp_outs,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
    );

    st.frame_index = st.frame_index.wrapping_add(1);
    st.last_cam_pos = cam_pos;
    st.prev_view_lh = view_lh;
    st.has_prev_view = true;
    Ok(st.targets.composed.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fsr_rr_hlsl_shaders_compile_under_fxc() {
        assert!(PACK_HLSL.contains("row_major float4x4 inv_view"));
        assert!(PACK_HLSL.contains("row_major float4x4 prev_view"));
        let pack = crate::host::compile(PACK_HLSL, windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .expect("FSR-RR pack HLSL must compile under cs_5_1");
        let comp = crate::host::compile(COMPOSE_HLSL, windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .expect("FSR-RR compose HLSL must compile under cs_5_1");
        assert!(!pack.is_empty());
        assert!(!comp.is_empty());
        for src in [PACK_HLSL, COMPOSE_HLSL] {
            let code: String = src.lines().filter(|l| !l.trim_start().starts_with("//")).collect();
            assert!(!code.contains("isfinite("));
        }
    }

    #[test]
    fn ffx_denoiser_abi_matches_sdk_1_2_1() {
        assert_eq!(FFX_DENOISER_VERSION, (1 << 22) | (2 << 12) | 1);
        assert_eq!(std::mem::size_of::<CreateDenoiser>(), 40);
        assert_eq!(std::mem::size_of::<DenoiserSignal>(), 104);
        assert_eq!(std::mem::size_of::<DispatchDenoiser>(), 448);
        assert_eq!(std::mem::size_of::<DispatchIndirectDiffuse>(), 120);
        assert_eq!(std::mem::size_of::<DispatchIndirectSpecular>(), 120);
        assert_eq!(std::mem::size_of::<ffx::ConfigureGlobalDebug>(), 40);
        assert!(std::mem::size_of::<PackConstants>() <= CB_STRIDE);
        assert_eq!(srv_format_for_color(DXGI_FORMAT_R16G16B16A16_TYPELESS), DXGI_FORMAT_R16G16B16A16_FLOAT);
        assert_eq!(srv_format_for_color(DXGI_FORMAT_R16G16_TYPELESS), DXGI_FORMAT_R16G16_FLOAT);
        assert_eq!(srv_format_for_depth(DXGI_FORMAT_D32_FLOAT), DXGI_FORMAT_R32_FLOAT);
    }

    #[test]
    fn flip_view_and_inv_view_remain_inverses() {
        let view = [
            0.0, -1.0, 0.0, 0.0,
            1.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            2.0, 3.0, -5.0, 1.0,
        ];
        // Inverse of rotation+translation above: R^T and -t * R^T = (3, -2, 5)
        let inv = [
            0.0, 1.0, 0.0, 0.0,
            -1.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            3.0, -2.0, 5.0, 1.0,
        ];
        let v_lh = flip_view_to_lh(view);
        let iv_lh = flip_inv_view_to_lh(inv);
        // Multiply v_lh * iv_lh -> identity
        for r in 0..4 {
            for c in 0..4 {
                let sum: f32 = (0..4).map(|k| v_lh[r * 4 + k] * iv_lh[k * 4 + c]).sum();
                let want = if r == c { 1.0 } else { 0.0 };
                assert!((sum - want).abs() < 1e-5, "({r},{c}) got {sum}, want {want}");
            }
        }
    }
}
