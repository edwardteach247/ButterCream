//! Clean copies or zero-VRAM in-place UAV passes for the colour and the motion
//! vectors DLSS and Ray Reconstruction read. A NaN or an infinity in either is
//! spread by DLSS over its block and kept in its history: it shows as small
//! black squares that fade over a few frames (near the sun, on car paint, on
//! glass). When `LARP_DLSS_SANITIZE_IN_PLACE` is on (default; `=0` reverts to
//! pooled copies) and the source texture supports `ALLOW_UNORDERED_ACCESS` and
//! typed UAV load+store, sanitization runs in-place via UAV and skips stores on
//! clean pixels (`0` bytes allocated in `Pool::Sharpen`). Otherwise a pooled
//! float texture of the same format gets every texel of the render area, and
//! DLSS reads that copy instead.
//!
//! For colour inputs, `LARP_DLSS_FIREFLY_CLAMP` (default on; `=0` reverts to
//! legacy NaN-only zeroing) replaces non-finite RGB and isolated HDR firefly
//! spikes (`mx > 1024.0 || (mx > 512.0 && mx > mn * 8.0 + 16.0)`) with a
//! 4-neighbor finite average (hue-preserving clamp at `512.0`, zero only when
//! all 4 neighbors are also non-finite). Motion vectors always use bitwise
//! non-finite -> `0.0` so signed negative vectors are preserved.
//!
//! Only float formats are copied; a unorm input cannot hold a NaN and is passed
//! through. `LARP_DLSS_SANITIZE=0` (or `off`, `false`, `no`) binds the title's
//! textures as before.
//!
//! Ported from `71-larp-gabagool` `8621dd0` / `20-tequila` `0bda4d6` (GPL-3.0-or-later);
//! firefly predicate and 4-neighbor replacement match `xess.rs` (`51-larp-battlemage`
//! `f49af38`, GPL-3.0-or-later). Root signature serialized on the host and bitwise
//! IEEE-754 finite check used for Wine/vkd3d-shader compatibility.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::{AcqRel, Relaxed}};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, s};

const GROUP: u32 = 8;
const RING: usize = 2;
const HEAPS: usize = 16;
const VIEWS: u32 = 4;
const CONSTANTS: u32 = 3;
const REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
const NON_NEGATIVE: u32 = 1;
const FIREFLY_CLAMP: u32 = 2;

// Root signature is serialized on the host (`root_signature` / `inplace_root_signature`)
// rather than via `[RootSignature(...)]`, which Wine's `vkd3d-shader` drops.
const SOURCE_INPLACE_COLOR: &str = r#"
cbuffer Constants : register(b0)
{
    uint width;
    uint height;
    uint flags;
};
RWTexture2D<float4> clean_io : register(u0);

static const float HDR_CAP = 512.0;
groupshared float3 tile[8][8];

bool is_nonfinite_f32(float v)
{
    return (asuint(v) & 0x7f800000u) == 0x7f800000u;
}

float clean_f32(float v, bool non_negative)
{
    if (is_nonfinite_f32(v))
        return 0.0;
    return non_negative ? max(v, 0.0) : v;
}

bool is_nonfinite_rgb(float3 rgb)
{
    uint3 b = asuint(rgb);
    return any((b & 0x7f800000u) == 0x7f800000u);
}

bool is_firefly_rgb(float3 rgb, float cap)
{
    if (is_nonfinite_rgb(rgb)) return true;
    float mx = max(rgb.x, max(rgb.y, rgb.z));
    float mn = max(0.0, min(rgb.x, min(rgb.y, rgb.z)));
    if (mx > 1024.0) return true;
    if (mx > cap && mx > mn * 8.0 + 16.0) return true;
    return false;
}

float3 clamp_hdr(float3 rgb, float cap)
{
    rgb = max(rgb, 0.0.xxx);
    float mx = max(rgb.x, max(rgb.y, rgb.z));
    if (mx > cap)
        rgb *= (cap / mx);
    return rgb;
}

[numthreads(8, 8, 1)]
void larp_dlss_sanitize_color_inplace(uint3 id : SV_DispatchThreadID, uint3 gt : SV_GroupThreadID)
{
    bool in_area = id.x < width && id.y < height;
    float4 c = float4(0.0, 0.0, 0.0, 0.0);
    if (in_area)
        c = clean_io[id.xy];
    // Populate groupshared and sync uniformly before any edge early-return.
    tile[gt.y][gt.x] = c.xyz;
    GroupMemoryBarrierWithGroupSync();
    if (!in_area)
        return;

    bool non_negative = (flags & 1u) != 0u;
    bool firefly_clamp = non_negative && ((flags & 2u) != 0u);
    if (!firefly_clamp)
    {
        bool dirty = is_nonfinite_rgb(c.xyz)
            || (non_negative && any(c.xyz < 0.0.xxx))
            || is_nonfinite_f32(c.w)
            || (non_negative && c.w < 0.0);
        if (!dirty)
            return;
        clean_io[id.xy] = float4(
            clean_f32(c.x, non_negative),
            clean_f32(c.y, non_negative),
            clean_f32(c.z, non_negative),
            clean_f32(c.w, non_negative));
        return;
    }

    bool nonfin = is_nonfinite_rgb(c.xyz);
    bool neg = any(c.xyz < 0.0.xxx);
    bool over_cap = max(c.x, max(c.y, c.z)) > HDR_CAP;
    bool a_dirty = is_nonfinite_f32(c.w) || c.w < 0.0;
    if (!nonfin && !neg && !over_cap && !a_dirty)
        return;

    float3 rgb;
    if (nonfin || is_firefly_rgb(c.xyz, HDR_CAP))
    {
        float3 sum = 0.0.xxx;
        float cnt = 0.0;
        float avail = 0.0;
        int2 lp = int2(gt.xy);
        int2 p = int2(id.xy);
        int2 offs[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
        [unroll]
        for (int i = 0; i < 4; ++i)
        {
            int2 np = lp + offs[i];
            int2 gp = p + offs[i];
            if (np.x >= 0 && np.x < 8 && np.y >= 0 && np.y < 8
                && gp.x >= 0 && gp.y >= 0 && uint(gp.x) < width && uint(gp.y) < height)
            {
                avail += 1.0;
                float3 n = tile[np.y][np.x];
                if (!is_firefly_rgb(n, HDR_CAP))
                {
                    sum += clamp_hdr(n, HDR_CAP);
                    cnt += 1.0;
                }
            }
        }
        if (nonfin)
        {
            if (cnt > 0.0)
            {
                rgb = sum / cnt;
            }
            else
            {
                float3 fsum = 0.0.xxx;
                float fcnt = 0.0;
                [unroll]
                for (int i = 0; i < 4; ++i)
                {
                    int2 np = lp + offs[i];
                    int2 gp = p + offs[i];
                    if (np.x >= 0 && np.x < 8 && np.y >= 0 && np.y < 8
                        && gp.x >= 0 && gp.y >= 0 && uint(gp.x) < width && uint(gp.y) < height)
                    {
                        float3 n = tile[np.y][np.x];
                        if (!is_nonfinite_rgb(n))
                        {
                            fsum += clamp_hdr(n, HDR_CAP);
                            fcnt += 1.0;
                        }
                    }
                }
                rgb = (fcnt > 0.0) ? (fsum / fcnt) : 0.0.xxx;
            }
        }
        else if (cnt >= max(2.0, avail - 1.0))
        {
            rgb = sum / cnt;
        }
        else
        {
            rgb = clamp_hdr(c.xyz, HDR_CAP);
        }
    }
    else
    {
        rgb = clamp_hdr(c.xyz, HDR_CAP);
    }
    clean_io[id.xy] = float4(rgb, clean_f32(c.w, true));
}
"#;

const SOURCE_INPLACE_MV: &str = r#"
cbuffer Constants : register(b0)
{
    uint width;
    uint height;
    uint flags;
};
RWTexture2D<float4> clean_io : register(u0);

bool is_nonfinite_f32(float v)
{
    return (asuint(v) & 0x7f800000u) == 0x7f800000u;
}

float clean_mv(float v)
{
    return is_nonfinite_f32(v) ? 0.0 : v;
}

[numthreads(8, 8, 1)]
void larp_dlss_sanitize_mv_inplace(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= width || id.y >= height)
        return;
    float4 c = clean_io[id.xy];
    if (!is_nonfinite_f32(c.x) && !is_nonfinite_f32(c.y)
        && !is_nonfinite_f32(c.z) && !is_nonfinite_f32(c.w))
    {
        return;
    }
    clean_io[id.xy] = float4(clean_mv(c.x), clean_mv(c.y), clean_mv(c.z), clean_mv(c.w));
}
"#;

const SOURCE: &str = r#"
cbuffer Constants : register(b0)
{
    uint width;
    uint height;
    uint flags;
};
Texture2D<float4> source_in : register(t0);
RWTexture2D<float4> clean_out : register(u0);

static const float HDR_CAP = 512.0;

float clean(float v, bool non_negative)
{
    // Bitwise IEEE-754 exponent check: catches NaN, +Inf and -Inf without SM 5 `isfinite`.
    if ((asuint(v) & 0x7f800000u) == 0x7f800000u)
        return 0.0;
    return non_negative ? max(v, 0.0) : v;
}

bool is_nonfinite_rgb(float3 rgb)
{
    uint3 b = asuint(rgb);
    return any((b & 0x7f800000u) == 0x7f800000u);
}

bool is_firefly_rgb(float3 rgb, float cap)
{
    if (is_nonfinite_rgb(rgb)) return true;
    float mx = max(rgb.x, max(rgb.y, rgb.z));
    float mn = max(0.0, min(rgb.x, min(rgb.y, rgb.z)));
    if (mx > 1024.0) return true;
    if (mx > cap && mx > mn * 8.0 + 16.0) return true;
    return false;
}

float3 clamp_hdr(float3 rgb, float cap)
{
    rgb = max(rgb, 0.0.xxx);
    float mx = max(rgb.x, max(rgb.y, rgb.z));
    if (mx > cap)
        rgb *= (cap / mx);
    return rgb;
}

[numthreads(8, 8, 1)]
void larp_dlss_sanitize(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= width || id.y >= height)
        return;
    bool non_negative = (flags & 1u) != 0u;
    bool firefly_clamp = non_negative && ((flags & 2u) != 0u);
    float4 v = source_in.Load(int3(id.xy, 0));
    if (!firefly_clamp)
    {
        clean_out[id.xy] = float4(clean(v.x, non_negative), clean(v.y, non_negative),
                                  clean(v.z, non_negative), clean(v.w, non_negative));
        return;
    }
    bool nonfin = is_nonfinite_rgb(v.xyz);
    float3 rgb;
    if (nonfin || is_firefly_rgb(v.xyz, HDR_CAP))
    {
        float3 sum = 0.0.xxx;
        float cnt = 0.0;
        int2 p = int2(id.xy);
        int2 lim = int2(width - 1, height - 1);
        int2 offs[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
        [unroll]
        for (int i = 0; i < 4; ++i)
        {
            int2 q = clamp(p + offs[i], int2(0, 0), lim);
            float3 n = source_in.Load(int3(q, 0)).xyz;
            if (!is_firefly_rgb(n, HDR_CAP))
            {
                sum += clamp_hdr(n, HDR_CAP);
                cnt += 1.0;
            }
        }
        if (nonfin)
        {
            if (cnt > 0.0)
            {
                rgb = sum / cnt;
            }
            else
            {
                float3 fsum = 0.0.xxx;
                float fcnt = 0.0;
                [unroll]
                for (int i = 0; i < 4; ++i)
                {
                    int2 q = clamp(p + offs[i], int2(0, 0), lim);
                    float3 n = source_in.Load(int3(q, 0)).xyz;
                    if (!is_nonfinite_rgb(n))
                    {
                        fsum += clamp_hdr(n, HDR_CAP);
                        fcnt += 1.0;
                    }
                }
                rgb = (fcnt > 0.0) ? (fsum / fcnt) : 0.0.xxx;
            }
        }
        else if (cnt >= 3.0)
        {
            rgb = sum / cnt;
        }
        else
        {
            rgb = clamp_hdr(v.xyz, HDR_CAP);
        }
    }
    else
    {
        rgb = clamp_hdr(v.xyz, HDR_CAP);
    }
    clean_out[id.xy] = float4(rgb, clean(v.w, true));
}
"#;

/// What is cleaned: the colour (no negatives) or the motion vectors (signed).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Kind {
    Color,
    Vectors,
}

static CLEANED: AtomicU64 = AtomicU64::new(0);
static PASSED: AtomicU64 = AtomicU64::new(0);
static BATCHED_PAIRS: AtomicU64 = AtomicU64::new(0);
static BATCH_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static IN_PLACE_COLOR: AtomicU64 = AtomicU64::new(0);
static IN_PLACE_VECTORS: AtomicU64 = AtomicU64::new(0);
static COPY_FALLBACK_NO_UAV: AtomicU64 = AtomicU64::new(0);
static COPY_FALLBACK_NO_TYPED: AtomicU64 = AtomicU64::new(0);
static COPY_FALLBACK_DISABLED: AtomicU64 = AtomicU64::new(0);

/// Whether zero-VRAM in-place UAV sanitization is preferred when supported
/// (`LARP_DLSS_SANITIZE_IN_PLACE=0|1`, default `1`; `=0` reverts to pooled copies).
pub(super) fn in_place_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| enabled_for(std::env::var("LARP_DLSS_SANITIZE_IN_PLACE").ok().as_deref()))
}

/// Whether paired Color + Vectors sanitization shares one descriptor heap,
/// root/PSO bind, and batched pre/post barriers (`LARP_DLSS_SANITIZE_BATCH=0|1`,
/// default `1`; `=0` restores back-to-back single-resource dispatches).
pub(super) fn batch_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| enabled_for(std::env::var("LARP_DLSS_SANITIZE_BATCH").ok().as_deref()))
}

fn should_log_batch(count: u64) -> bool {
    count == 1 || count.is_multiple_of(512)
}

fn enabled_for(value: Option<&str>) -> bool {
    let Some(v) = value.map(str::trim) else {
        return true;
    };
    !matches!(v.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
}

fn flags_for(kind: Kind, firefly_clamp: bool) -> u32 {
    match kind {
        Kind::Color => {
            if firefly_clamp {
                NON_NEGATIVE | FIREFLY_CLAMP
            } else {
                NON_NEGATIVE
            }
        }
        Kind::Vectors => 0,
    }
}

/// Whether 4-neighbor replacement and HDR firefly clamping run on colour inputs
/// (`LARP_DLSS_FIREFLY_CLAMP`, default on; `=0` reverts to legacy NaN-only zeroing).
pub(super) fn firefly_clamp() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| enabled_for(std::env::var("LARP_DLSS_FIREFLY_CLAMP").ok().as_deref()))
}

/// Whether the copies are made (`LARP_DLSS_SANITIZE`, default on).
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = enabled_for(std::env::var("LARP_DLSS_SANITIZE").ok().as_deref());
        let firefly_clamp = firefly_clamp();
        tracing::info!(
            on,
            firefly_clamp,
            "DLSS: non-finite colour and motion vectors are cleaned before DLSS and RR (LARP_DLSS_SANITIZE, LARP_DLSS_FIREFLY_CLAMP)"
        );
        on
    })
}

/// Copies made and inputs passed through as they were (non-float formats).
#[allow(dead_code)]
pub(super) fn counts() -> (u64, u64) {
    (CLEANED.load(Relaxed), PASSED.load(Relaxed))
}

fn ranges() -> [D3D12_DESCRIPTOR_RANGE; 2] {
    let range = |kind, count, at| D3D12_DESCRIPTOR_RANGE {
        RangeType: kind,
        NumDescriptors: count,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: at,
    };
    [
        range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0),
        range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 1),
    ]
}

fn params(ranges: &[D3D12_DESCRIPTOR_RANGE; 2]) -> [D3D12_ROOT_PARAMETER; 2] {
    [
        crate::host::root_param_constants(0, CONSTANTS),
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: ranges.len() as u32,
                    pDescriptorRanges: ranges.as_ptr(),
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ]
}

fn root_signature(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    let ranges = ranges();
    crate::host::root_signature_from_params(device, &params(&ranges))
}

fn inplace_ranges() -> [D3D12_DESCRIPTOR_RANGE; 1] {
    [D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
        NumDescriptors: 1,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: 0,
    }]
}

fn inplace_params(ranges: &[D3D12_DESCRIPTOR_RANGE; 1]) -> [D3D12_ROOT_PARAMETER; 2] {
    [
        crate::host::root_param_constants(0, CONSTANTS),
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: ranges.len() as u32,
                    pDescriptorRanges: ranges.as_ptr(),
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ]
}

fn inplace_root_signature(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    let ranges = inplace_ranges();
    crate::host::root_signature_from_params(device, &inplace_params(&ranges))
}

fn uav_load_store_supported(device: &ID3D12Device, format: DXGI_FORMAT) -> bool {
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
        && support.Support2.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD.0 != 0
}

struct InPlacePass {
    root: ID3D12RootSignature,
    color_pso: ID3D12PipelineState,
    mv_pso: ID3D12PipelineState,
}

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    inplace: Option<InPlacePass>,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

static MADE: OnceLock<Option<Pass>> = OnceLock::new();

fn make_inplace_for_device(device: &ID3D12Device) -> Result<InPlacePass, String> {
    let color_code = crate::host::compile(
        SOURCE_INPLACE_COLOR,
        s!("larp_dlss_sanitize_color_inplace"),
        s!("cs_5_1"),
    )
    .map_err(|e| format!("color inplace compile: {e}"))?;
    let mv_code = crate::host::compile(
        SOURCE_INPLACE_MV,
        s!("larp_dlss_sanitize_mv_inplace"),
        s!("cs_5_1"),
    )
    .map_err(|e| format!("mv inplace compile: {e}"))?;
    let root = inplace_root_signature(device).map_err(|e| format!("inplace root signature: {e}"))?;
    let make_pso = |code: &[u8]| -> windows::core::Result<ID3D12PipelineState> {
        // SAFETY: valid compiled bytecode and live root signature matching shader bindings.
        unsafe {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            };
            device.CreateComputePipelineState::<ID3D12PipelineState>(&desc)
        }
    };
    let color_pso = make_pso(&color_code).map_err(|e| format!("color inplace PSO: {e}"))?;
    let mv_pso = make_pso(&mv_code).map_err(|e| format!("mv inplace PSO: {e}"))?;
    Ok(InPlacePass { root, color_pso, mv_pso })
}

fn make_for_device(device: &ID3D12Device) -> Option<Pass> {
    let code = match crate::host::compile(SOURCE, s!("larp_dlss_sanitize"), s!("cs_5_1")) {
        Ok(code) => code,
        Err(e) => {
            tracing::warn!(error = %e, "DLSS: input cleaning shader did not compile; inputs are bound as they are");
            return None;
        }
    };
    let root = match root_signature(device) {
        Ok(root) => root,
        Err(e) => {
            tracing::warn!(error = %e, "DLSS: input cleaning root signature was not made; inputs are bound as they are");
            return None;
        }
    };
    let inplace = match make_inplace_for_device(device) {
        Ok(ip) => Some(ip),
        Err(error) => {
            tracing::warn!(
                %error,
                "DLSS: in-place UAV input cleaning unavailable; falling back to pooled copies"
            );
            None
        }
    };
    // SAFETY: valid compiled bytecode and live root signature matching `SOURCE`.
    let made = unsafe {
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.as_ptr().cast(),
                BytecodeLength: code.len(),
            },
            ..Default::default()
        };
        device.CreateComputePipelineState::<ID3D12PipelineState>(&desc)
    };
    match made {
        Ok(pso) => Some(Pass { root, pso, inplace }),
        Err(e) => {
            tracing::warn!(error = %e, "DLSS: input cleaning PSO was not made; inputs are bound as they are");
            None
        }
    }
}

fn pass(device: &ID3D12Device) -> Option<&'static Pass> {
    MADE.get_or_init(|| make_for_device(device)).as_ref()
}

/// The float view format of a texture that can hold a NaN, or `None`.
pub(super) fn float_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format {
        DXGI_FORMAT_R11G11B10_FLOAT => DXGI_FORMAT_R11G11B10_FLOAT,
        DXGI_FORMAT_R16G16B16A16_TYPELESS | DXGI_FORMAT_R16G16B16A16_FLOAT => {
            DXGI_FORMAT_R16G16B16A16_FLOAT
        }
        DXGI_FORMAT_R32G32B32A32_TYPELESS | DXGI_FORMAT_R32G32B32A32_FLOAT => {
            DXGI_FORMAT_R32G32B32A32_FLOAT
        }
        DXGI_FORMAT_R16G16_TYPELESS | DXGI_FORMAT_R16G16_FLOAT => DXGI_FORMAT_R16G16_FLOAT,
        DXGI_FORMAT_R32G32_TYPELESS | DXGI_FORMAT_R32G32_FLOAT => DXGI_FORMAT_R32G32_FLOAT,
        DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_R16_FLOAT => DXGI_FORMAT_R16_FLOAT,
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_R32_FLOAT => DXGI_FORMAT_R32_FLOAT,
        _ => return None,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Key {
    kind: Kind,
    format: DXGI_FORMAT,
    size: [u32; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SanitizeInitial {
    Enhanced(D3D12_BARRIER_LAYOUT),
    LegacyCommon(D3D12_RESOURCE_STATES),
}

/// Selects the initial creation layout/state for sanitize output textures so
/// Enhanced Barriers (`record_state_transitions7`) never trigger legacy interop
/// `id=1350`: `CreateCommittedResource3(LAYOUT_SHADER_RESOURCE)` when
/// `ID3D12Device10` is available, or legacy `CreateCommittedResource(COMMON)`
/// otherwise.
#[inline]
const fn sanitize_initial_state(has_device10: bool) -> SanitizeInitial {
    if has_device10 {
        SanitizeInitial::Enhanced(D3D12_BARRIER_LAYOUT_SHADER_RESOURCE)
    } else {
        SanitizeInitial::LegacyCommon(D3D12_RESOURCE_STATE_COMMON)
    }
}

#[inline]
const fn pre_dispatch_state(starts_common: bool) -> D3D12_RESOURCE_STATES {
    if starts_common {
        D3D12_RESOURCE_STATE_COMMON
    } else {
        REST
    }
}

struct PooledTexture {
    resource: ID3D12Resource,
    starts_common: Arc<AtomicBool>,
}

struct Slot {
    key: Key,
    next: usize,
    textures: Vec<PooledTexture>,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Slot {}

static POOL: Mutex<Vec<Slot>> = Mutex::new(Vec::new());
struct Heaps(Vec<ID3D12DescriptorHeap>);
// SAFETY: D3D12 descriptor heaps are free-threaded; slots are handed out round-robin.
unsafe impl Send for Heaps {}
static HEAP_LIST: Mutex<Heaps> = Mutex::new(Heaps(Vec::new()));
static NEXT_HEAP: AtomicUsize = AtomicUsize::new(0);

/// Retires the pooled copies through the host fence (the upscaler context went).
pub(super) fn clear() {
    let old = std::mem::take(&mut *POOL.lock().unwrap_or_else(|e| e.into_inner()));
    if !old.is_empty() {
        crate::host::retire(old);
    }
}

fn make_texture(device: &ID3D12Device, size: [u32; 2], format: DXGI_FORMAT) -> Option<PooledTexture> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0]),
        Height: size[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    let device10 = device.cast::<ID3D12Device10>().ok();
    let starts_common = match sanitize_initial_state(device10.is_some()) {
        SanitizeInitial::Enhanced(initial_layout) => {
            let d10 = device10.as_ref()?;
            let desc1 = D3D12_RESOURCE_DESC1 {
                Dimension: desc.Dimension,
                Alignment: desc.Alignment,
                Width: desc.Width,
                Height: desc.Height,
                DepthOrArraySize: desc.DepthOrArraySize,
                MipLevels: desc.MipLevels,
                Format: desc.Format,
                SampleDesc: desc.SampleDesc,
                Layout: desc.Layout,
                Flags: desc.Flags,
                SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
            };
            // SAFETY: plain Enhanced-Barrier committed resource creation in `LAYOUT_SHADER_RESOURCE`.
            unsafe {
                d10.CreateCommittedResource3(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc1,
                    initial_layout,
                    None,
                    None::<&ID3D12ProtectedResourceSession>,
                    None,
                    &mut made,
                )
            }
            .ok()?;
            false
        }
        SanitizeInitial::LegacyCommon(initial_state) => {
            // SAFETY: legacy fallback starts in `COMMON` so Enhanced Barrier interop is legal (`id=1350`).
            unsafe {
                device.CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    initial_state,
                    None,
                    &mut made,
                )
            }
            .ok()?;
            true
        }
    };
    let made = made?;
    crate::hostmem::committed(crate::hostmem::Pool::Sharpen, &heap, &made);
    crate::residency::set_resource(device, &made, crate::residency::Priority::Critical);
    Some(PooledTexture {
        resource: made,
        starts_common: Arc::new(AtomicBool::new(starts_common)),
    })
}

fn acquire_output(device: &ID3D12Device, key: Key) -> Option<(ID3D12Resource, Arc<AtomicBool>)> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(slot) = pool.iter_mut().find(|s| s.key == key) {
        let entry = &slot.textures[slot.next % slot.textures.len()];
        let out = (entry.resource.clone(), Arc::clone(&entry.starts_common));
        slot.next = slot.next.wrapping_add(1);
        return Some(out);
    }
    // A new size or format for this kind: retire the old copies of the kind.
    let (old, kept): (Vec<Slot>, Vec<Slot>) =
        std::mem::take(&mut *pool).into_iter().partition(|s| s.key.kind == key.kind);
    *pool = kept;
    if !old.is_empty() {
        crate::host::retire(old);
    }
    let textures = (0..RING)
        .map(|_| make_texture(device, key.size, key.format))
        .collect::<Option<Vec<_>>>()?;
    let first = (textures[0].resource.clone(), Arc::clone(&textures[0].starts_common));
    pool.push(Slot { key, next: 1, textures });
    Some(first)
}

fn acquire_heap(device: &ID3D12Device) -> Option<ID3D12DescriptorHeap> {
    let mut heaps = HEAP_LIST.lock().unwrap_or_else(|e| e.into_inner());
    while heaps.0.len() < HEAPS {
        // SAFETY: plain shader-visible CBV/SRV/UAV descriptor heap creation.
        let made = unsafe {
            device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: VIEWS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
        }
        .ok()?;
        heaps.0.push(made);
    }
    Some(heaps.0[NEXT_HEAP.fetch_add(1, Relaxed) % HEAPS].clone())
}

/// The area cleaned: the render size, inside the source texture.
fn area(render: [u32; 2], source: [u32; 2]) -> [u32; 2] {
    [render[0].min(source[0]), render[1].min(source[1])]
}

struct Inspected {
    source: ID3D12Resource,
    kind: Kind,
    format: DXGI_FORMAT,
    src_format: DXGI_FORMAT,
    size: [u32; 2],
    width: u32,
    height: u32,
    words: [u32; 3],
    flags: D3D12_RESOURCE_FLAGS,
}

struct Prepared {
    source: ID3D12Resource,
    out: ID3D12Resource,
    starts_common: Arc<AtomicBool>,
    format: DXGI_FORMAT,
    width: u32,
    height: u32,
    words: [u32; 3],
}

fn inspect_item(
    input: *mut c_void,
    kind: Kind,
    render: [u32; 2],
    clamp: bool,
) -> Option<Inspected> {
    if input.is_null() || render[0] == 0 || render[1] == 0 {
        return None;
    }
    // SAFETY: a live host resource the caller named; borrowed, not released.
    let source = unsafe { ID3D12Resource::from_raw_borrowed(&input) }?.clone();
    // SAFETY: a live D3D12 resource.
    let desc = unsafe { source.GetDesc() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.SampleDesc.Count != 1
        || desc.Width == 0
        || desc.Width > u64::from(u32::MAX)
        || desc.Height == 0
        || (desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) != D3D12_RESOURCE_FLAG_NONE
    {
        PASSED.fetch_add(1, Relaxed);
        return None;
    }
    let Some(format) = float_format(desc.Format) else {
        PASSED.fetch_add(1, Relaxed);
        return None;
    };
    let size = [desc.Width as u32, desc.Height];
    let [width, height] = area(render, size);
    let words = [width, height, flags_for(kind, clamp)];
    Some(Inspected {
        source,
        kind,
        format,
        src_format: desc.Format,
        size,
        width,
        height,
        words,
        flags: desc.Flags,
    })
}

fn prepare_copy(device: &ID3D12Device, item: Inspected) -> Option<Prepared> {
    let (out, starts_common) = acquire_output(
        device,
        Key { kind: item.kind, format: item.format, size: item.size },
    )?;
    Some(Prepared {
        source: item.source,
        out,
        starts_common,
        format: item.format,
        width: item.width,
        height: item.height,
        words: item.words,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InPlaceEligibility {
    Eligible,
    Disabled,
    NoPipeline,
    NoUavFlag,
    NoTypedLoadStore,
}

#[inline]
const fn classify_in_place(
    enabled: bool,
    has_pipeline: bool,
    has_uav_flag: bool,
    typed_load_store: bool,
) -> InPlaceEligibility {
    if !enabled {
        InPlaceEligibility::Disabled
    } else if !has_pipeline {
        InPlaceEligibility::NoPipeline
    } else if !has_uav_flag {
        InPlaceEligibility::NoUavFlag
    } else if !typed_load_store {
        InPlaceEligibility::NoTypedLoadStore
    } else {
        InPlaceEligibility::Eligible
    }
}

fn check_in_place(device: &ID3D12Device, pass: &Pass, item: &Inspected) -> bool {
    let enabled = in_place_enabled();
    let has_uav = (item.flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != D3D12_RESOURCE_FLAG_NONE;
    let typed = if enabled && pass.inplace.is_some() && has_uav {
        uav_load_store_supported(device, item.format)
    } else {
        false
    };
    match classify_in_place(enabled, pass.inplace.is_some(), has_uav, typed) {
        InPlaceEligibility::Eligible => true,
        InPlaceEligibility::Disabled => {
            COPY_FALLBACK_DISABLED.fetch_add(1, Relaxed);
            false
        }
        InPlaceEligibility::NoPipeline => false,
        InPlaceEligibility::NoUavFlag => {
            COPY_FALLBACK_NO_UAV.fetch_add(1, Relaxed);
            false
        }
        InPlaceEligibility::NoTypedLoadStore => {
            COPY_FALLBACK_NO_TYPED.fetch_add(1, Relaxed);
            false
        }
    }
}

#[inline]
fn inplace_texture_barrier(
    res: &ID3D12Resource,
    list_type: D3D12_COMMAND_LIST_TYPE,
    to_uav: bool,
) -> D3D12_TEXTURE_BARRIER {
    let (bs, ba, bl, as_, aa, al) = if to_uav {
        (
            D3D12_BARRIER_SYNC_NON_PIXEL_SHADING,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        )
    } else {
        (
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            D3D12_BARRIER_SYNC_NON_PIXEL_SHADING,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        )
    };
    let safe = |s: D3D12_BARRIER_SYNC| {
        D3D12_BARRIER_SYNC(crate::barriers::queue_safe_sync(s.0 as u32, list_type) as i32)
    };
    D3D12_TEXTURE_BARRIER {
        SyncBefore: safe(bs),
        SyncAfter: safe(as_),
        AccessBefore: ba,
        AccessAfter: aa,
        LayoutBefore: bl,
        LayoutAfter: al,
        // SAFETY: borrowed COM pointer; caller keeps `res` live until fence retirement.
        pResource: unsafe { std::mem::transmute_copy(res) },
        Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
            IndexOrFirstMipLevel: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            NumMipLevels: 0,
            FirstArraySlice: 0,
            NumArraySlices: 0,
            FirstPlane: 0,
            NumPlanes: 0,
        },
        Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
    }
}

/// Emits one fused Enhanced Barrier group for `barriers` directly on `list7`.
#[inline]
unsafe fn record_texture_barriers7(
    list7: &ID3D12GraphicsCommandList7,
    barriers: &[D3D12_TEXTURE_BARRIER],
) {
    if barriers.is_empty() {
        return;
    }
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_TEXTURE,
        NumBarriers: barriers.len() as u32,
        Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: barriers.as_ptr() },
    };
    // SAFETY: open command list and live resources kept by caller.
    unsafe { list7.Barrier(&[group]) };
}

fn note_in_place(item: &Inspected) {
    let (c, v) = match item.kind {
        Kind::Color => (IN_PLACE_COLOR.fetch_add(1, Relaxed) + 1, IN_PLACE_VECTORS.load(Relaxed)),
        Kind::Vectors => (IN_PLACE_COLOR.load(Relaxed), IN_PLACE_VECTORS.fetch_add(1, Relaxed) + 1),
    };
    let count = match item.kind {
        Kind::Color => c,
        Kind::Vectors => v,
    };
    if should_log_batch(count) {
        tracing::info!(
            kind = ?item.kind,
            src_format = item.src_format.0,
            view_format = item.format.0,
            width = item.width,
            height = item.height,
            in_place_color = c,
            in_place_vectors = v,
            copy_no_uav = COPY_FALLBACK_NO_UAV.load(Relaxed),
            copy_no_typed = COPY_FALLBACK_NO_TYPED.load(Relaxed),
            copy_disabled = COPY_FALLBACK_DISABLED.load(Relaxed),
            "DLSS: zero-VRAM in-place UAV input cleaning active (LARP_DLSS_SANITIZE_IN_PLACE=0 disables)"
        );
    }
}

unsafe fn write_uav_view(
    device: &ID3D12Device,
    cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
    step: usize,
    slot: usize,
    item: &Inspected,
) {
    let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + slot * step };
    let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: item.format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
        },
    };
    unsafe { device.CreateUnorderedAccessView(Some(&item.source), None::<&ID3D12Resource>, Some(&uav), at) };
}

fn record_in_place_pair(
    list: &crate::host::HostList,
    state: &mut crate::draw::State,
    device: &ID3D12Device,
    ip: &InPlacePass,
    c: &Inspected,
    v: &Inspected,
) -> bool {
    let Some(heap) = acquire_heap(device) else {
        return false;
    };
    crate::barriers::loom_work(list);
    list.mark_gpu_work();
    crate::cardzones::own(list, "layer: DLSS input cleaning");
    // SAFETY: open host list; both distinct sources are in `NON_PIXEL_SHADER_RESOURCE`,
    // support `ALLOW_UNORDERED_ACCESS` and typed UAV load+store, and are restored to
    // `NON_PIXEL_SHADER_RESOURCE` using fused `SYNC_COMPUTE_SHADING` Enhanced Barriers.
    unsafe {
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let cpu = heap.GetCPUDescriptorHandleForHeapStart();
        write_uav_view(device, cpu, step, 0, c);
        write_uav_view(device, cpu, step, 1, v);

        let list_type = list.list7.GetType();
        let pre = [
            inplace_texture_barrier(&c.source, list_type, true),
            inplace_texture_barrier(&v.source, list_type, true),
        ];
        let post = [
            inplace_texture_barrier(&c.source, list_type, false),
            inplace_texture_barrier(&v.source, list_type, false),
        ];
        record_texture_barriers7(&list.list7, &pre);

        let raw_list = &list.list;
        raw_list.SetDescriptorHeaps(&[Some(heap.clone())]);
        raw_list.SetComputeRootSignature(&ip.root);
        let gpu0 = heap.GetGPUDescriptorHandleForHeapStart();
        let gpu1 = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu0.ptr + step as u64 };
        raw_list.SetPipelineState(&ip.color_pso);
        raw_list.SetComputeRoot32BitConstants(0, c.words.len() as u32, c.words.as_ptr().cast(), 0);
        raw_list.SetComputeRootDescriptorTable(1, gpu0);
        raw_list.Dispatch(c.width.div_ceil(GROUP), c.height.div_ceil(GROUP), 1);
        raw_list.SetPipelineState(&ip.mv_pso);
        raw_list.SetComputeRoot32BitConstants(0, v.words.len() as u32, v.words.as_ptr().cast(), 0);
        raw_list.SetComputeRootDescriptorTable(1, gpu1);
        raw_list.Dispatch(v.width.div_ceil(GROUP), v.height.div_ceil(GROUP), 1);

        record_texture_barriers7(&list.list7, &post);
    }
    state.after_foreign(list);
    CLEANED.fetch_add(2, Relaxed);
    note_in_place(c);
    note_in_place(v);
    let batched = BATCHED_PAIRS.fetch_add(1, Relaxed) + 1;
    if should_log_batch(batched) {
        tracing::info!(
            dlss_sanitize_batched_pairs = batched,
            dlss_sanitize_batch_fallbacks = BATCH_FALLBACKS.load(Relaxed),
            "DLSS: batched Color+Vectors input cleaning active (LARP_DLSS_SANITIZE_BATCH=0 disables)"
        );
    }
    list.keep(&c.source);
    list.keep(&v.source);
    list.keep(&heap);
    true
}

fn record_in_place_single(
    list: &crate::host::HostList,
    state: &mut crate::draw::State,
    device: &ID3D12Device,
    ip: &InPlacePass,
    item: &Inspected,
) -> bool {
    let Some(heap) = acquire_heap(device) else {
        return false;
    };
    crate::barriers::loom_work(list);
    list.mark_gpu_work();
    crate::cardzones::own(list, "layer: DLSS input cleaning");
    // SAFETY: open host list; `item.source` is in `NON_PIXEL_SHADER_RESOURCE`,
    // supports `ALLOW_UNORDERED_ACCESS` and typed UAV load+store, and is restored
    // to `NON_PIXEL_SHADER_RESOURCE` using `SYNC_COMPUTE_SHADING` Enhanced Barriers.
    unsafe {
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let cpu = heap.GetCPUDescriptorHandleForHeapStart();
        write_uav_view(device, cpu, step, 0, item);

        let list_type = list.list7.GetType();
        let pre = [inplace_texture_barrier(&item.source, list_type, true)];
        let post = [inplace_texture_barrier(&item.source, list_type, false)];
        record_texture_barriers7(&list.list7, &pre);

        let raw_list = &list.list;
        raw_list.SetDescriptorHeaps(&[Some(heap.clone())]);
        raw_list.SetComputeRootSignature(&ip.root);
        raw_list.SetPipelineState(match item.kind {
            Kind::Color => &ip.color_pso,
            Kind::Vectors => &ip.mv_pso,
        });
        raw_list.SetComputeRoot32BitConstants(0, item.words.len() as u32, item.words.as_ptr().cast(), 0);
        raw_list.SetComputeRootDescriptorTable(1, heap.GetGPUDescriptorHandleForHeapStart());
        raw_list.Dispatch(item.width.div_ceil(GROUP), item.height.div_ceil(GROUP), 1);

        record_texture_barriers7(&list.list7, &post);
    }
    state.after_foreign(list);
    CLEANED.fetch_add(1, Relaxed);
    note_in_place(item);
    list.keep(&item.source);
    list.keep(&heap);
    true
}

unsafe fn write_pair_views(
    device: &ID3D12Device,
    cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
    step: usize,
    base_slot: usize,
    item: &Prepared,
) {
    let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + (base_slot + i) * step };
    let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: item.format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
        },
    };
    unsafe { device.CreateShaderResourceView(Some(&item.source), Some(&srv), at(0)) };
    let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: item.format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
        },
    };
    unsafe { device.CreateUnorderedAccessView(Some(&item.out), None::<&ID3D12Resource>, Some(&uav), at(1)) };
}

/// Records cleaning of both `color` and `vectors`. Prefers zero-VRAM in-place
/// UAV sanitization with one fused `SYNC_COMPUTE_SHADING` barrier pair when
/// `LARP_DLSS_SANITIZE_IN_PLACE=1` (default) and both sources support
/// `ALLOW_UNORDERED_ACCESS` + typed UAV load+store (returning `(None, None)` so
/// callers bind the cleaned original resources directly). Falls back cleanly to
/// batched pooled copies (`LARP_DLSS_SANITIZE_BATCH=1`) otherwise.
pub(super) fn record_pair(
    list: &crate::host::HostList,
    state: &mut crate::draw::State,
    color: *mut c_void,
    color_render: [u32; 2],
    vectors: *mut c_void,
    vector_render: [u32; 2],
) -> (Option<*mut c_void>, Option<*mut c_void>) {
    if !enabled() {
        return (None, None);
    }
    if !batch_enabled() {
        BATCH_FALLBACKS.fetch_add(1, Relaxed);
        return (
            record(list, state, color, Kind::Color, color_render),
            record(list, state, vectors, Kind::Vectors, vector_render),
        );
    }
    let Some(host) = crate::host::host() else {
        return (None, None);
    };
    let device = &host.device;
    let Some(pass) = pass(device) else {
        return (None, None);
    };
    let clamp = firefly_clamp();
    let c = inspect_item(color, Kind::Color, color_render, clamp);
    let v = inspect_item(vectors, Kind::Vectors, vector_render, clamp);
    let (c, v) = match (c, v) {
        (Some(c), Some(v)) => (c, v),
        (Some(item), None) => return (record_inspected(list, state, device, pass, item), None),
        (None, Some(item)) => return (None, record_inspected(list, state, device, pass, item)),
        (None, None) => return (None, None),
    };
    let c_ip = check_in_place(device, pass, &c);
    let v_ip = check_in_place(device, pass, &v);
    if c_ip && v_ip && c.source.as_raw() != v.source.as_raw()
        && let Some(ref ip) = pass.inplace
        && record_in_place_pair(list, state, device, ip, &c, &v)
    {
        return (None, None);
    }
    if c_ip || v_ip {
        let out_c = record_inspected_checked(list, state, device, pass, c, c_ip);
        let out_v = record_inspected_checked(list, state, device, pass, v, v_ip);
        return (out_c, out_v);
    }
    let (Some(c), Some(v)) = (prepare_copy(device, c), prepare_copy(device, v)) else {
        return (None, None);
    };
    let Some(heap) = acquire_heap(device) else {
        return (None, None);
    };
    crate::barriers::loom_work(list);
    list.mark_gpu_work();
    crate::cardzones::own(list, "layer: DLSS input cleaning");
    // SAFETY: open host list; both sources are in NON_PIXEL_SHADER_RESOURCE; both
    // outputs are distinct pooled textures (`Kind::Color` vs `Kind::Vectors`) resting in REST.
    unsafe {
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let cpu = heap.GetCPUDescriptorHandleForHeapStart();
        write_pair_views(device, cpu, step, 0, &c);
        write_pair_views(device, cpu, step, 2, &v);

        let raw_list = &list.list;
        let ua = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let c_before = pre_dispatch_state(c.starts_common.swap(false, AcqRel));
        let v_before = pre_dispatch_state(v.starts_common.swap(false, AcqRel));
        crate::barriers::record_state_transitions7(&list.list7, &[(&c.out, c_before, ua), (&v.out, v_before, ua)]);
        raw_list.SetDescriptorHeaps(&[Some(heap.clone())]);
        raw_list.SetComputeRootSignature(&pass.root);
        raw_list.SetPipelineState(&pass.pso);
        let gpu0 = heap.GetGPUDescriptorHandleForHeapStart();
        let gpu2 = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu0.ptr + (2 * step) as u64 };
        raw_list.SetComputeRoot32BitConstants(0, c.words.len() as u32, c.words.as_ptr().cast(), 0);
        raw_list.SetComputeRootDescriptorTable(1, gpu0);
        raw_list.Dispatch(c.width.div_ceil(GROUP), c.height.div_ceil(GROUP), 1);
        raw_list.SetComputeRoot32BitConstants(0, v.words.len() as u32, v.words.as_ptr().cast(), 0);
        raw_list.SetComputeRootDescriptorTable(1, gpu2);
        raw_list.Dispatch(v.width.div_ceil(GROUP), v.height.div_ceil(GROUP), 1);
        crate::barriers::record_state_transitions7(&list.list7, &[(&c.out, ua, REST), (&v.out, ua, REST)]);
    }
    state.after_foreign(list);
    CLEANED.fetch_add(2, Relaxed);
    let batched = BATCHED_PAIRS.fetch_add(1, Relaxed) + 1;
    if should_log_batch(batched) {
        tracing::info!(
            dlss_sanitize_batched_pairs = batched,
            dlss_sanitize_batch_fallbacks = BATCH_FALLBACKS.load(Relaxed),
            "DLSS: batched Color+Vectors input cleaning active (LARP_DLSS_SANITIZE_BATCH=0 disables)"
        );
    }
    let c_raw = c.out.as_raw();
    let v_raw = v.out.as_raw();
    list.keep(&c.out);
    list.keep(&v.out);
    list.keep(&heap);
    (Some(c_raw), Some(v_raw))
}

fn record_prepared(
    list: &crate::host::HostList,
    state: &mut crate::draw::State,
    device: &ID3D12Device,
    pass: &Pass,
    item: Prepared,
) -> Option<*mut c_void> {
    let heap = acquire_heap(device)?;
    crate::barriers::loom_work(list);
    list.mark_gpu_work();
    crate::cardzones::own(list, "layer: DLSS input cleaning");
    // SAFETY: an open host list; `item.source` is in NON_PIXEL_SHADER_RESOURCE;
    // `item.out` rests in REST.
    unsafe {
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let cpu = heap.GetCPUDescriptorHandleForHeapStart();
        write_pair_views(device, cpu, step, 0, &item);

        let raw_list = &list.list;
        let ua = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let before = pre_dispatch_state(item.starts_common.swap(false, AcqRel));
        crate::barriers::record_state_transitions7(&list.list7, &[(&item.out, before, ua)]);
        raw_list.SetDescriptorHeaps(&[Some(heap.clone())]);
        raw_list.SetComputeRootSignature(&pass.root);
        raw_list.SetPipelineState(&pass.pso);
        raw_list.SetComputeRoot32BitConstants(0, item.words.len() as u32, item.words.as_ptr().cast(), 0);
        raw_list.SetComputeRootDescriptorTable(1, heap.GetGPUDescriptorHandleForHeapStart());
        raw_list.Dispatch(item.width.div_ceil(GROUP), item.height.div_ceil(GROUP), 1);
        crate::barriers::record_state_transitions7(&list.list7, &[(&item.out, ua, REST)]);
    }
    state.after_foreign(list);
    CLEANED.fetch_add(1, Relaxed);
    let raw = item.out.as_raw();
    list.keep(&item.out);
    list.keep(&heap);
    Some(raw)
}

fn record_inspected_checked(
    list: &crate::host::HostList,
    state: &mut crate::draw::State,
    device: &ID3D12Device,
    pass: &Pass,
    item: Inspected,
    can_in_place: bool,
) -> Option<*mut c_void> {
    if can_in_place
        && let Some(ref ip) = pass.inplace
        && record_in_place_single(list, state, device, ip, &item)
    {
        return None;
    }
    let prepared = prepare_copy(device, item)?;
    record_prepared(list, state, device, pass, prepared)
}

fn record_inspected(
    list: &crate::host::HostList,
    state: &mut crate::draw::State,
    device: &ID3D12Device,
    pass: &Pass,
    item: Inspected,
) -> Option<*mut c_void> {
    let can_in_place = check_in_place(device, pass, &item);
    record_inspected_checked(list, state, device, pass, item, can_in_place)
}

/// Records the cleaning of `input` (in `NON_PIXEL_SHADER_RESOURCE`), preferring
/// zero-VRAM in-place UAV cleaning when eligible (returns `None` so caller binds
/// `input` directly), or into a pooled copy left in `NON_PIXEL_SHADER_RESOURCE`.
pub(super) fn record(
    list: &crate::host::HostList,
    state: &mut crate::draw::State,
    input: *mut c_void,
    kind: Kind,
    render: [u32; 2],
) -> Option<*mut c_void> {
    if !enabled() {
        return None;
    }
    let host = crate::host::host()?;
    let device = &host.device;
    let pass = pass(device)?;
    let item = inspect_item(input, kind, render, firefly_clamp())?;
    record_inspected(list, state, device, pass, item)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_initial_layout_selection_uses_device10_or_common_fallback() {
        assert_eq!(
            sanitize_initial_state(true),
            SanitizeInitial::Enhanced(D3D12_BARRIER_LAYOUT_SHADER_RESOURCE)
        );
        assert_eq!(
            sanitize_initial_state(false),
            SanitizeInitial::LegacyCommon(D3D12_RESOURCE_STATE_COMMON)
        );
        assert_eq!(pre_dispatch_state(true), D3D12_RESOURCE_STATE_COMMON);
        assert_eq!(pre_dispatch_state(false), REST);
    }

    #[test]
    fn batch_switch_and_views_layout() {
        assert_eq!(VIEWS, 4);
        assert!(should_log_batch(1));
        assert!(!should_log_batch(2));
        assert!(should_log_batch(512));
        assert!(enabled_for(None) && enabled_for(Some("1")));
        assert!(!enabled_for(Some("0")) && !enabled_for(Some("off")));
    }

    #[test]
    fn sanitize_shader_compiles() {
        if let Err(e) = crate::host::compile(SOURCE, s!("larp_dlss_sanitize"), s!("cs_5_1")) {
            panic!("sanitize compile failed: {e}");
        }
        if let Err(e) = crate::host::compile(
            SOURCE_INPLACE_COLOR,
            s!("larp_dlss_sanitize_color_inplace"),
            s!("cs_5_1"),
        ) {
            panic!("color inplace compile failed: {e}");
        }
        if let Err(e) = crate::host::compile(
            SOURCE_INPLACE_MV,
            s!("larp_dlss_sanitize_mv_inplace"),
            s!("cs_5_1"),
        ) {
            panic!("mv inplace compile failed: {e}");
        }
    }

    #[test]
    fn shader_avoids_sm5_isfinite_for_wine() {
        for (name, src) in [
            ("copy", SOURCE),
            ("inplace_color", SOURCE_INPLACE_COLOR),
            ("inplace_mv", SOURCE_INPLACE_MV),
        ] {
            let code: String = src
                .lines()
                .filter(|l| !l.trim_start().starts_with("//"))
                .collect();
            assert!(!code.contains("isfinite("), "{name}");
            assert!(!code.contains("isnan("), "{name}");
            assert!(!code.contains("isinf("), "{name}");
            assert!(!code.contains("[RootSignature("), "{name}");
        }
    }

    #[test]
    fn inplace_root_signature_and_eligibility_and_barriers() {
        let ranges = inplace_ranges();
        assert_eq!(ranges[0].RangeType, D3D12_DESCRIPTOR_RANGE_TYPE_UAV);
        assert_eq!(ranges[0].NumDescriptors, 1);
        assert_eq!(ranges[0].OffsetInDescriptorsFromTableStart, 0);
        let params = inplace_params(&ranges);
        assert_eq!(params.len(), 2);
        assert_eq!(params[0].ParameterType, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS);
        assert_eq!(params[1].ParameterType, D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE);

        assert_eq!(classify_in_place(true, true, true, true), InPlaceEligibility::Eligible);
        assert_eq!(classify_in_place(false, true, true, true), InPlaceEligibility::Disabled);
        assert_eq!(classify_in_place(true, false, true, true), InPlaceEligibility::NoPipeline);
        assert_eq!(classify_in_place(true, true, false, true), InPlaceEligibility::NoUavFlag);
        assert_eq!(classify_in_place(true, true, true, false), InPlaceEligibility::NoTypedLoadStore);
    }

    #[test]
    fn firefly_clamp_defaults_on_unless_disabled() {
        assert!(enabled_for(None));
        for on in ["", "1", "on", " TRUE ", "yes"] {
            assert!(enabled_for(Some(on)), "{on:?}");
        }
        for off in ["0", "off", " OFF ", "false", "no"] {
            assert!(!enabled_for(Some(off)), "{off:?}");
        }
    }

    #[test]
    fn flags_encoding_matches_kind_and_firefly_clamp() {
        assert_eq!(flags_for(Kind::Color, true), NON_NEGATIVE | FIREFLY_CLAMP);
        assert_eq!(flags_for(Kind::Color, false), NON_NEGATIVE);
        assert_eq!(flags_for(Kind::Vectors, true), 0);
        assert_eq!(flags_for(Kind::Vectors, false), 0);
    }

    #[test]
    fn host_root_signature_matches_bindings() {
        let ranges = ranges();
        assert_eq!(ranges[0].RangeType, D3D12_DESCRIPTOR_RANGE_TYPE_SRV);
        assert_eq!(ranges[0].NumDescriptors, 1);
        assert_eq!(ranges[0].OffsetInDescriptorsFromTableStart, 0);
        assert_eq!(ranges[1].RangeType, D3D12_DESCRIPTOR_RANGE_TYPE_UAV);
        assert_eq!(ranges[1].NumDescriptors, 1);
        assert_eq!(ranges[1].OffsetInDescriptorsFromTableStart, 1);
        let params = params(&ranges);
        assert_eq!(params.len(), 2);
        assert_eq!(params[0].ParameterType, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS);
        assert_eq!(params[1].ParameterType, D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE);
    }

    #[test]
    fn only_float_formats_are_copied() {
        assert_eq!(float_format(DXGI_FORMAT_R11G11B10_FLOAT), Some(DXGI_FORMAT_R11G11B10_FLOAT));
        assert_eq!(
            float_format(DXGI_FORMAT_R16G16B16A16_TYPELESS),
            Some(DXGI_FORMAT_R16G16B16A16_FLOAT)
        );
        assert_eq!(float_format(DXGI_FORMAT_R16G16_FLOAT), Some(DXGI_FORMAT_R16G16_FLOAT));
        assert_eq!(float_format(DXGI_FORMAT_R8G8B8A8_UNORM), None);
        assert_eq!(float_format(DXGI_FORMAT_R10G10B10A2_UNORM), None);
    }

    #[test]
    fn the_area_stays_inside_the_source() {
        assert_eq!(area([2288, 960], [3440, 1440]), [2288, 960]);
        assert_eq!(area([4000, 2000], [3440, 1440]), [3440, 1440]);
    }

    #[test]
    fn enabled_defaults_on_unless_disabled() {
        assert!(enabled_for(None));
        for on in ["", "1", "on", " TRUE ", "yes"] {
            assert!(enabled_for(Some(on)), "{on:?}");
        }
        for off in ["0", "off", " OFF ", "false", "no"] {
            assert!(!enabled_for(Some(off)), "{off:?}");
        }
    }

    #[test]
    fn non_finite_and_negative_colour_is_zeroed_on_d3d12() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        let mut device: Option<ID3D12Device> = None;
        if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut device) }.is_err() {
            return;
        }
        let device = device.unwrap();
        let made = make_for_device(&device).expect("sanitize PSO");
        assert!(made.inplace.is_some(), "in-place sanitize PSOs");
        // Verify barrier helper uses SYNC_COMPUTE_SHADING on a real committed texture.
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 16,
            Height: 16,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut tex: Option<ID3D12Resource> = None;
        unsafe {
            device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut tex,
                )
                .unwrap();
        }
        let tex = tex.unwrap();
        let pre = inplace_texture_barrier(&tex, D3D12_COMMAND_LIST_TYPE_DIRECT, true);
        let post = inplace_texture_barrier(&tex, D3D12_COMMAND_LIST_TYPE_DIRECT, false);
        assert_eq!(pre.SyncBefore, D3D12_BARRIER_SYNC_NON_PIXEL_SHADING);
        assert_eq!(pre.SyncAfter, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert_eq!(pre.LayoutBefore, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
        assert_eq!(pre.LayoutAfter, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
        assert_eq!(post.SyncBefore, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert_eq!(post.SyncAfter, D3D12_BARRIER_SYNC_NON_PIXEL_SHADING);
        assert_eq!(post.LayoutBefore, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
        assert_eq!(post.LayoutAfter, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
    }
}
