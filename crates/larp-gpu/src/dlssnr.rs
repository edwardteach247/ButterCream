//! Official signed NVIDIA NGX Feature 18 (`DLSS 5 Neural Rendering`) support.
//!
//! Strictly opt-in (`LARP_DLSS_NR=1`, default **OFF**) with **0 bytes VRAM** and
//! **~0 ns overhead** when disabled (a single relaxed `AtomicBool` load).
//!
//! Only official Authenticode-signed `nvngx_dlssnr.dll` binaries verified via
//! dynamically loaded Windows `WinVerifyTrust` (`wintrust.dll`) and
//! `CertGetNameStringW` (`crypt32.dll`) as signed by `NVIDIA Corporation` are
//! accepted. Unsigned, self-signed, test-signed, or third-party neural
//! rendering libraries are never loaded or supported.
//!
//! Five-gate activation filter:
//! 1. `LARP_DLSS_NR` explicitly enabled (`1`/`on`/`true`/`yes`).
//! 2. Official `nvngx_dlssnr.dll` located and verified via `WinVerifyTrust` as
//!    signed by `NVIDIA Corporation`.
//! 3. Driver `_nvngx.dll` initialized (`crate::dlss::ngx()`) and reports NGX
//!    Feature 18 (`NGX_FEAT_DLSS_NR = 18`) availability.
//! 4. Active World Plane 0 (`world_frames_drawn > 0` and primary world plane;
//!    skips menus, FMVs, and loading overlays).
//! 5. Valid non-zero target dimensions before `dlssfg`/`slfg`/present.
//!
//! Runs at a 16 px-aligned `67%` `RGBA16F` working resolution using Preset B
//! FP8 parameter keys, tracks [`LastEvalConfig`] (including
//! `paper_white_bits: u32`) to update/recreate cleanly on HDR/paper-white/size
//! changes, upsamples via a 3x3 local-affine guided residual shader with HDR10
//! PQ / `scRGB` highlight ratio blending, and trips a non-fatal one-way OOM
//! fallback on `0xBAD0_000D` (`NVSDK_NGX_RESULT_FAIL_OUT_OF_GPU_MEMORY`).

use std::ffi::{CStr, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

/// Official NVIDIA NGX Feature ID for DLSS Neural Rendering.
pub const NGX_FEAT_DLSS_NR: i32 = 18;
/// Working-resolution scale percentage (`67%` of target dimensions, 16 px aligned).
pub const WORKING_RES_PERCENT: u32 = 67;
/// Working-resolution texture format (`RGBA16F`).
pub const WORKING_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;
/// NGX Preset B identifier for Feature 18.
pub const PRESET_B: u32 = 2;
/// NGX FP8 precision selector for Feature 18.
pub const PRECISION_FP8: u32 = 1;
/// Non-fatal NGX out-of-GPU-memory error code (`0xBAD0_000D`).
pub const NGX_RESULT_FAIL_OUT_OF_GPU_MEMORY: u32 = crate::dlss::NVSDK_NGX_RESULT_FAIL_OUT_OF_GPU_MEMORY;
/// Output texture state after [`record_world_plane0`] completes on the list.
pub(crate) const WORLD_OUT_AFTER: D3D12_RESOURCE_STATES =
    D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_COPY_SOURCE.0 | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0);

/// NGX parameter keys for Feature 18 (Preset B FP8).
pub mod params {
    use std::ffi::CStr;

    pub const WIDTH: &CStr = c"Width";
    pub const HEIGHT: &CStr = c"Height";
    pub const OUT_WIDTH: &CStr = c"OutWidth";
    pub const OUT_HEIGHT: &CStr = c"OutHeight";
    pub const COLOR: &CStr = c"Color";
    pub const OUTPUT: &CStr = c"Output";
    pub const RESET: &CStr = c"Reset";
    pub const PERF_QUALITY: &CStr = c"PerfQualityValue";
    pub const CREATION_NODE_MASK: &CStr = c"CreationNodeMask";
    pub const VISIBILITY_NODE_MASK: &CStr = c"VisibilityNodeMask";
    pub const PRESET: &CStr = c"DLSSNR.Preset";
    pub const PRECISION: &CStr = c"DLSSNR.Precision";
    pub const HDR_MODE: &CStr = c"DLSSNR.HdrMode";
    pub const PAPER_WHITE_NITS: &CStr = c"DLSSNR.PaperWhiteNits";
    pub const AVAILABLE: &CStr = c"DLSSNR.Available";
    pub const INIT_RESULT: &CStr = c"DLSSNR.FeatureInitResult";
}

/// Official DLL filename searched in NGX core folders (never unsigned alternatives).
pub const OFFICIAL_DLL_NAME: &str = "nvngx_dlssnr.dll";
const OFFICIAL_SIGNER: &str = "nvidia corporation";
const OUTPUT_RING: usize = 4;
const DEFAULT_PAPER_WHITE_NITS: f32 = 203.0;
const MIN_PAPER_WHITE_NITS: f32 = 80.0;
const MAX_PAPER_WHITE_NITS: f32 = 1000.0;
const PQ_M1: f32 = 0.1593017578125;
const PQ_M2: f32 = 78.84375;
const PQ_C1: f32 = 0.8359375;
const PQ_C2: f32 = 18.8515625;
const PQ_C3: f32 = 18.6875;

/// 3x3 local-affine guided residual upsample + HDR10 PQ / `scRGB` highlight
/// ratio blend compute shader (`cs_5_1`).
pub const GUIDED_RESIDUAL_UPSAMPLE_HLSL: &str = r#"
Texture2D<float4> BaseScene : register(t0);
Texture2D<float4> NrWorking : register(t1);
RWTexture2D<float4> OutputTex : register(u0);
SamplerState LinearClamp : register(s0);

cbuffer NrUpsampleParams : register(b0) {
    uint TargetW;
    uint TargetH;
    uint WorkW;
    uint WorkH;
    uint HdrMode;
    float PaperWhiteNits;
    float Strength;
    uint Reserved;
};

static const float M1 = 0.1593017578125;
static const float M2 = 78.84375;
static const float C1 = 0.8359375;
static const float C2 = 18.8515625;
static const float C3 = 18.6875;

float3 sanitize_nonneg(float3 c) {
    float3 clean = float3(
        isfinite(c.x) ? c.x : 0.0,
        isfinite(c.y) ? c.y : 0.0,
        isfinite(c.z) ? c.z : 0.0
    );
    return max(clean, 0.0);
}

float luma709(float3 c) {
    return max(dot(c, float3(0.2126, 0.7152, 0.0722)), 0.0);
}

float3 pq_to_nits(float3 pq) {
    float3 p = pow(saturate(pq), 1.0 / M2);
    float3 num = max(p - C1, 0.0);
    float3 den = max(C2 - C3 * p, 1e-6);
    return clamp(pow(num / den, 1.0 / M1) * 10000.0, 0.0, 10000.0);
}

float3 nits_to_pq(float3 nits) {
    float3 y = saturate(max(nits, 0.0) / 10000.0);
    float3 p = pow(y, M1);
    return saturate(pow((C1 + C2 * p) / (1.0 + C3 * p), M2));
}

float3 ratio_blend_linear(float3 base_lin, float3 nr_lin, float ref_white, float strength) {
    float3 b = sanitize_nonneg(base_lin);
    float3 n = sanitize_nonneg(nr_lin);
    float s = saturate(strength);
    float b_l = luma709(b);
    float n_l = luma709(n);
    float knee = max(ref_white, 1.0);
    float hi_w = 1.0 / (1.0 + max(b_l - knee, 0.0) / knee);
    float blend_s = s * hi_w;
    float target_l = lerp(b_l, n_l, blend_s);
    float ratio = (b_l > 1e-5) ? clamp(target_l / b_l, 0.0, 4.0) : 1.0;
    float3 scaled = b * ratio;
    float3 blended = lerp(b, n, blend_s);
    return sanitize_nonneg(lerp(blended, scaled, 0.65));
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= TargetW || dtid.y >= TargetH) {
        return;
    }
    float2 inv_target = float2(1.0 / max((float)TargetW, 1.0), 1.0 / max((float)TargetH, 1.0));
    float2 uv = (float2(dtid.xy) + 0.5) * inv_target;
    float2 inv_work = float2(1.0 / max((float)WorkW, 1.0), 1.0 / max((float)WorkH, 1.0));

    float mean_i = 0.0;
    float mean_p = 0.0;
    float mean_ii = 0.0;
    float mean_ip = 0.0;

    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            float2 s_uv = clamp(uv + float2((float)dx, (float)dy) * inv_work, 0.0, 1.0);
            float3 guide_rgb = sanitize_nonneg(BaseScene.SampleLevel(LinearClamp, s_uv, 0.0).rgb);
            float3 nr_rgb = sanitize_nonneg(NrWorking.SampleLevel(LinearClamp, s_uv, 0.0).rgb);
            if (HdrMode == 1u) {
                guide_rgb = pq_to_nits(guide_rgb);
                nr_rgb = pq_to_nits(nr_rgb);
            }
            float gi = luma709(guide_rgb);
            float pi = luma709(nr_rgb) - gi;
            mean_i += gi;
            mean_p += pi;
            mean_ii += gi * gi;
            mean_ip += gi * pi;
        }
    }

    const float inv_n = 1.0 / 9.0;
    mean_i *= inv_n;
    mean_p *= inv_n;
    float var_i = max(mean_ii * inv_n - mean_i * mean_i, 0.0);
    float cov_ip = mean_ip * inv_n - mean_i * mean_p;
    float eps = (HdrMode == 1u) ? (PaperWhiteNits * PaperWhiteNits * 1e-4) : 1e-4;
    float a = cov_ip / (var_i + eps);
    float b = mean_p - a * mean_i;

    float4 base_px = BaseScene.Load(int3(dtid.xy, 0));
    float3 base_rgb = sanitize_nonneg(base_px.rgb);
    float3 nr_base = sanitize_nonneg(NrWorking.SampleLevel(LinearClamp, uv, 0.0).rgb);
    float3 out_rgb;

    if (HdrMode == 1u) {
        float3 base_nits = pq_to_nits(base_rgb);
        float residual = a * luma709(base_nits) + b;
        float3 nr_nits = sanitize_nonneg(pq_to_nits(nr_base) + residual * 0.5);
        out_rgb = nits_to_pq(clamp(ratio_blend_linear(base_nits, nr_nits, PaperWhiteNits, Strength), 0.0, 10000.0));
    } else if (HdrMode == 2u) {
        float ref_white = max(PaperWhiteNits / 80.0, 1.0);
        float residual = a * luma709(base_rgb) + b;
        float3 nr_lin = sanitize_nonneg(nr_base + residual * 0.5);
        out_rgb = ratio_blend_linear(base_rgb, nr_lin, ref_white, Strength);
    } else {
        float residual = a * luma709(base_rgb) + b;
        float3 nr_sdr = saturate(nr_base + residual * 0.5);
        out_rgb = saturate(lerp(saturate(base_rgb), nr_sdr, saturate(Strength)));
    }

    OutputTex[dtid.xy] = float4(out_rgb, base_px.a);
}
"#;

/// HDR transfer mode for Feature 18 parameter packing and highlight blending.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HdrTransfer {
    Sdr = 0,
    Pq = 1,
    ScRgb = 2,
}

impl HdrTransfer {
    fn from_active() -> Self {
        if crate::hdr::hdr_pq_active() {
            Self::Pq
        } else if crate::hdr::hdr_scrgb_active() {
            Self::ScRgb
        } else {
            Self::Sdr
        }
    }
}

/// 16 px-aligned `67%` working-resolution plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkingPlan {
    pub target_w: u32,
    pub target_h: u32,
    pub work_w: u32,
    pub work_h: u32,
    pub format: DXGI_FORMAT,
}

/// Rounds a positive dimension up to a 16-pixel multiple (`0` stays `0`).
#[inline]
pub const fn align16(v: u32) -> u32 {
    if v == 0 {
        0
    } else {
        (v.saturating_add(15)) & !15
    }
}

/// `W14C-11` (`87-lnx-xsp 9f82bd2`): selectable working-resolution quarters via
/// `LARP_DLSS_NR_SCALE` (`2` = 50%, `3` = 75%, `4` = 100%; unset keeps default 67%).
/// Runs ONLY with official Authenticode-signed `nvngx_dlssnr.dll` (never openNR).
pub fn parse_nr_scale_quarters(raw: Option<&str>) -> Option<u32> {
    match raw.map(str::trim) {
        Some("2" | "50" | "50%") => Some(2),
        Some("3" | "75" | "75%") => Some(3),
        Some("4" | "100" | "100%") => Some(4),
        _ => None,
    }
}

/// Active `LARP_DLSS_NR_SCALE` override (`None` = default `67%`).
pub fn nr_scale_quarters() -> Option<u32> {
    static Q: OnceLock<Option<u32>> = OnceLock::new();
    *Q.get_or_init(|| parse_nr_scale_quarters(std::env::var("LARP_DLSS_NR_SCALE").ok().as_deref()))
}

/// Working-res downsample + lighting-ratio resolve shader (`87-lnx-xsp 9f82bd2`,
/// zero SM6 `isfinite()`): applies `after / max(before, 1.0 / 255.0)` clamped `[0.25, 4.0]`
/// onto full-res `original` to preserve crisp display detail at reduced NR working resolution.
pub const NR_PROXY_RATIO_HLSL: &str = r#"
Texture2D<float4> original : register(t0);
Texture2D<float4> proxy : register(t1);
Texture2D<float4> enhanced : register(t2);
RWTexture2D<float4> target : register(u0);
SamplerState linearClamp : register(s0);

#define NR_ROOT "DescriptorTable(SRV(t0,numDescriptors=3),UAV(u0)),StaticSampler(s0,filter=FILTER_MIN_MAG_LINEAR_MIP_POINT,addressU=TEXTURE_ADDRESS_CLAMP,addressV=TEXTURE_ADDRESS_CLAMP,addressW=TEXTURE_ADDRESS_CLAMP)"

[RootSignature(NR_ROOT)]
[numthreads(8,8,1)]
void downsample(uint3 id : SV_DispatchThreadID) {
    uint w, h;
    target.GetDimensions(w, h);
    if (id.x >= w || id.y >= h) return;
    target[id.xy] = original.SampleLevel(linearClamp, (id.xy + 0.5) / float2(w, h), 0);
}

[RootSignature(NR_ROOT)]
[numthreads(8,8,1)]
void resolve(uint3 id : SV_DispatchThreadID) {
    uint w, h;
    target.GetDimensions(w, h);
    if (id.x >= w || id.y >= h) return;
    float2 uv = (id.xy + 0.5) / float2(w, h);
    float3 before = proxy.SampleLevel(linearClamp, uv, 0).rgb;
    float3 after = enhanced.SampleLevel(linearClamp, uv, 0).rgb;
    float4 p = original.Load(int3(id.xy, 0));
    float3 ratio = after / max(before, 1.0 / 255.0);
    target[id.xy] = float4(p.rgb * clamp(ratio, 0.25, 4.0), p.a);
}
"#;

/// CPU reference for [`NR_PROXY_RATIO_HLSL`] lighting-ratio resolve (`87-lnx-xsp 9f82bd2`).
#[inline]
pub fn lighting_ratio_apply(original: [f32; 3], proxy: [f32; 3], enhanced: [f32; 3]) -> [f32; 3] {
    let floor = 1.0 / 255.0;
    let mut out = [0.0f32; 3];
    for i in 0..3 {
        let ratio = (enhanced[i] / proxy[i].max(floor)).clamp(0.25, 4.0);
        out[i] = original[i] * ratio;
    }
    out
}

/// Plans the 16 px-aligned working resolution for `target`, honoring `LARP_DLSS_NR_SCALE`
/// (`2` = 50%, `3` = 75%, `4` = 100%) or defaulting to `67%`.
pub const fn working_size_for_scale(width: u32, height: u32, quarters: Option<u32>) -> Option<WorkingPlan> {
    if width == 0 || height == 0 {
        return None;
    }
    let (work_w, work_h) = match quarters {
        Some(q) if q >= 4 => (width, height),
        Some(q) if q == 2 || q == 3 => (
            align16(width.saturating_mul(q) / 4),
            align16(height.saturating_mul(q) / 4),
        ),
        _ => (
            align16((width.saturating_mul(WORKING_RES_PERCENT).saturating_add(50)) / 100),
            align16((height.saturating_mul(WORKING_RES_PERCENT).saturating_add(50)) / 100),
        ),
    };
    Some(WorkingPlan {
        target_w: width,
        target_h: height,
        work_w,
        work_h,
        format: WORKING_FORMAT,
    })
}

/// Plans the 16 px-aligned `67%` `RGBA16F` working resolution for `target` (honoring `LARP_DLSS_NR_SCALE`).
pub const fn working_size(width: u32, height: u32) -> Option<WorkingPlan> {
    working_size_for_scale(width, height, None)
}

/// Five-gate activation inputs evaluated without side effects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GateInputs {
    pub env_enabled: bool,
    pub signed_dll_verified: bool,
    pub ngx_feature_18: bool,
    pub world_plane_0: bool,
    pub width: u32,
    pub height: u32,
}

/// First gate blocking Feature 18 activation (or `Ready` when all 5 pass).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateVerdict {
    Ready,
    EnvDisabled,
    DllNotVerified,
    NgxFeature18Unavailable,
    NotWorldPlane0,
    InvalidDimensions,
}

/// Pure 5-gate filter guaranteeing 0 VRAM / 0 work whenever any gate is closed.
#[inline]
pub const fn evaluate_gates(inputs: GateInputs) -> GateVerdict {
    if !inputs.env_enabled {
        return GateVerdict::EnvDisabled;
    }
    if !inputs.signed_dll_verified {
        return GateVerdict::DllNotVerified;
    }
    if !inputs.ngx_feature_18 {
        return GateVerdict::NgxFeature18Unavailable;
    }
    if !inputs.world_plane_0 {
        return GateVerdict::NotWorldPlane0;
    }
    if inputs.width == 0 || inputs.height == 0 {
        return GateVerdict::InvalidDimensions;
    }
    GateVerdict::Ready
}

/// Evaluation configuration tracked across frames to detect changes cleanly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvalConfig {
    pub target_w: u32,
    pub target_h: u32,
    pub work_w: u32,
    pub work_h: u32,
    pub hdr: HdrTransfer,
    pub paper_white_bits: u32,
    pub preset: u32,
    pub fp8: bool,
}

impl EvalConfig {
    pub fn new(target_w: u32, target_h: u32, hdr: HdrTransfer, paper_white_nits: f32) -> Option<Self> {
        let plan = working_size_for_scale(target_w, target_h, nr_scale_quarters())?;
        let sanitized = sanitize_paper_white(paper_white_nits);
        Some(Self {
            target_w: plan.target_w,
            target_h: plan.target_h,
            work_w: plan.work_w,
            work_h: plan.work_h,
            hdr,
            paper_white_bits: sanitized.to_bits(),
            preset: PRESET_B,
            fp8: true,
        })
    }

    pub fn paper_white_nits(self) -> f32 {
        f32::from_bits(self.paper_white_bits)
    }
}

/// Action required when comparing the current frame's config with [`LastEvalConfig`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigAction {
    Reuse,
    UpdatePaperWhite,
    Recreate,
}

/// Tracks the previous frame's [`EvalConfig`], including `paper_white_bits: u32`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LastEvalConfig(Option<EvalConfig>);

impl LastEvalConfig {
    pub const fn new() -> Self {
        Self(None)
    }

    pub fn current(&self) -> Option<EvalConfig> {
        self.0
    }

    pub fn record(&mut self, next: EvalConfig) -> ConfigAction {
        let action = match self.0 {
            None => ConfigAction::Recreate,
            Some(prev) if prev == next => ConfigAction::Reuse,
            Some(prev)
                if prev.target_w == next.target_w
                    && prev.target_h == next.target_h
                    && prev.work_w == next.work_w
                    && prev.work_h == next.work_h
                    && prev.hdr == next.hdr
                    && prev.preset == next.preset
                    && prev.fp8 == next.fp8
                    && prev.paper_white_bits != next.paper_white_bits =>
            {
                ConfigAction::UpdatePaperWhite
            }
            Some(_) => ConfigAction::Recreate,
        };
        self.0 = Some(next);
        action
    }
}

/// Outcome of an NGX Feature 18 create or evaluate call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvalOutcome {
    Applied,
    Skipped,
    DisabledOom,
}

/// Pure non-fatal `0xBAD0_000D` OOM state guard.
#[derive(Debug, Default)]
pub struct OomGuard {
    tripped: bool,
}

impl OomGuard {
    pub const fn new() -> Self {
        Self { tripped: false }
    }

    pub const fn is_tripped(&self) -> bool {
        self.tripped
    }

    pub fn classify(&mut self, ngx_result: u32) -> EvalOutcome {
        if self.tripped {
            return EvalOutcome::DisabledOom;
        }
        if crate::dlss::succeeded(ngx_result) {
            return EvalOutcome::Applied;
        }
        if ngx_result == NGX_RESULT_FAIL_OUT_OF_GPU_MEMORY {
            self.tripped = true;
            return EvalOutcome::DisabledOom;
        }
        EvalOutcome::Skipped
    }
}

/// Authenticode verification errors (always fail-closed).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifyError {
    MissingFile(PathBuf),
    WinTrustUnavailable,
    InvalidSignature(u32),
    MissingSignerInfo,
    UntrustedSigner(String),
}

fn sanitize_paper_white(nits: f32) -> f32 {
    if nits.is_finite() && nits > 0.0 {
        nits.clamp(MIN_PAPER_WHITE_NITS, MAX_PAPER_WHITE_NITS)
    } else {
        DEFAULT_PAPER_WHITE_NITS
    }
}

#[inline]
fn finite_nonneg(x: f32) -> f32 {
    if x.is_finite() && x > 0.0 { x } else { 0.0 }
}

/// ST 2084 PQ `[0, 1]` -> linear nits `[0, 10000]`.
#[inline]
pub fn pq_to_nits(pq: f32) -> f32 {
    let clamped = if pq.is_finite() { pq.clamp(0.0, 1.0) } else { 0.0 };
    let p = clamped.powf(1.0 / PQ_M2);
    let num = (p - PQ_C1).max(0.0);
    let den = (PQ_C2 - PQ_C3 * p).max(1e-6);
    ((num / den).powf(1.0 / PQ_M1) * 10000.0).clamp(0.0, 10000.0)
}

/// Linear nits `[0, 10000]` -> ST 2084 PQ `[0, 1]`.
#[inline]
pub fn nits_to_pq(nits: f32) -> f32 {
    let y = (finite_nonneg(nits) / 10000.0).clamp(0.0, 1.0);
    let p = y.powf(PQ_M1);
    (((PQ_C1 + PQ_C2 * p) / (1.0 + PQ_C3 * p)).powf(PQ_M2)).clamp(0.0, 1.0)
}

#[inline]
fn luma709(rgb: [f32; 3]) -> f32 {
    (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]).max(0.0)
}

fn ratio_blend_linear(base: [f32; 3], nr: [f32; 3], ref_white: f32, strength: f32) -> [f32; 3] {
    let b = base.map(finite_nonneg);
    let n = nr.map(finite_nonneg);
    let s = if strength.is_finite() { strength.clamp(0.0, 1.0) } else { 0.0 };
    let b_l = luma709(b);
    let n_l = luma709(n);
    let knee = finite_nonneg(ref_white).max(1.0);
    let hi_w = 1.0 / (1.0 + (b_l - knee).max(0.0) / knee);
    let blend_s = s * hi_w;
    let target_l = b_l + (n_l - b_l) * blend_s;
    let ratio = if b_l > 1e-5 { (target_l / b_l).clamp(0.0, 4.0) } else { 1.0 };
    [0, 1, 2].map(|i| {
        let scaled = b[i] * ratio;
        let blended = b[i] + (n[i] - b[i]) * blend_s;
        finite_nonneg(blended + (scaled - blended) * 0.65)
    })
}

/// Highlight-ratio-preserving blend for linear `scRGB` (`1.0 == 80 nits`).
pub fn highlight_ratio_blend_scrgb(
    base: [f32; 3],
    nr: [f32; 3],
    paper_white_nits: f32,
    strength: f32,
) -> [f32; 3] {
    let ref_white = (sanitize_paper_white(paper_white_nits) / 80.0).max(1.0);
    ratio_blend_linear(base, nr, ref_white, strength)
}

/// Highlight-ratio-preserving blend for HDR10 ST 2084 PQ (`[0, 1]`).
pub fn highlight_ratio_blend_pq(
    base_pq: [f32; 3],
    nr_pq: [f32; 3],
    paper_white_nits: f32,
    strength: f32,
) -> [f32; 3] {
    let base_nits = base_pq.map(pq_to_nits);
    let nr_nits = nr_pq.map(pq_to_nits);
    let pw = sanitize_paper_white(paper_white_nits);
    let out_nits = ratio_blend_linear(base_nits, nr_nits, pw, strength);
    out_nits.map(|c| nits_to_pq(c.clamp(0.0, 10000.0)))
}

/// Reference 3x3 local-affine guided residual filter matching [`GUIDED_RESIDUAL_UPSAMPLE_HLSL`].
pub fn guided_residual_affine_3x3(
    guide: &[f32; 9],
    residual: &[f32; 9],
    center_guide: f32,
    eps: f32,
) -> f32 {
    let mut mean_i = 0.0f32;
    let mut mean_p = 0.0f32;
    let mut mean_ii = 0.0f32;
    let mut mean_ip = 0.0f32;
    for k in 0..9 {
        let gi = finite_nonneg(guide[k]);
        let pi = if residual[k].is_finite() { residual[k] } else { 0.0 };
        mean_i += gi;
        mean_p += pi;
        mean_ii += gi * gi;
        mean_ip += gi * pi;
    }
    let inv_n = 1.0 / 9.0;
    mean_i *= inv_n;
    mean_p *= inv_n;
    let var_i = (mean_ii * inv_n - mean_i * mean_i).max(0.0);
    let cov_ip = mean_ip * inv_n - mean_i * mean_p;
    let reg = if eps.is_finite() && eps > 0.0 { eps } else { 1e-4 };
    let a = cov_ip / (var_i + reg);
    let b = mean_p - a * mean_i;
    let out = a * finite_nonneg(center_guide) + b;
    if out.is_finite() { out } else { 0.0 }
}

fn parse_env_flag(raw: Option<&str>) -> bool {
    matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("1" | "on" | "true" | "yes")
    )
}

fn signer_matches_nvidia(cn: &str, org: &str) -> bool {
    cn.to_ascii_lowercase().contains(OFFICIAL_SIGNER)
        || org.to_ascii_lowercase().contains(OFFICIAL_SIGNER)
}

type PfnWinVerifyTrust = unsafe extern "system" fn(
    windows_sys::Win32::Foundation::HWND,
    *mut windows_sys::core::GUID,
    *mut c_void,
) -> i32;
type PfnWTHelperProvDataFromStateData =
    unsafe extern "system" fn(windows_sys::Win32::Foundation::HANDLE) -> *mut c_void;
type PfnWTHelperGetProvSignerFromChain = unsafe extern "system" fn(
    *mut c_void,
    u32,
    windows_sys::core::BOOL,
    u32,
) -> *mut windows_sys::Win32::Security::WinTrust::CRYPT_PROVIDER_SGNR;
type PfnWTHelperGetProvCertFromChain = unsafe extern "system" fn(
    *mut windows_sys::Win32::Security::WinTrust::CRYPT_PROVIDER_SGNR,
    u32,
) -> *mut windows_sys::Win32::Security::WinTrust::CRYPT_PROVIDER_CERT;
type PfnCertGetNameStringW = unsafe extern "system" fn(
    *const windows_sys::Win32::Security::Cryptography::CERT_CONTEXT,
    u32,
    u32,
    *const c_void,
    windows_sys::core::PWSTR,
    u32,
) -> u32;

struct WinTrustApi {
    verify: PfnWinVerifyTrust,
    prov_data: PfnWTHelperProvDataFromStateData,
    signer_from_chain: PfnWTHelperGetProvSignerFromChain,
    cert_from_chain: PfnWTHelperGetProvCertFromChain,
    cert_name: PfnCertGetNameStringW,
}

// SAFETY: plain function pointers into System32 DLLs pinned for process lifetime.
unsafe impl Send for WinTrustApi {}
unsafe impl Sync for WinTrustApi {}

fn wintrust_api() -> Option<&'static WinTrustApi> {
    static API: OnceLock<Option<WinTrustApi>> = OnceLock::new();
    API.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{
            GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
        };
        let load_sys = |name: &str| {
            let w: Vec<u16> = name.encode_utf16().chain([0]).collect();
            // SAFETY: pinned System32-only load; never searches CWD.
            let module = unsafe { LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) };
            (!module.is_null()).then_some(module)
        };
        let wt = load_sys("wintrust.dll")?;
        let cr = load_sys("crypt32.dll")?;
        let find = |module: windows_sys::Win32::Foundation::HMODULE, name: &CStr| {
            // SAFETY: live module and NUL-terminated ASCII export name.
            unsafe { GetProcAddress(module, name.as_ptr().cast()) }
        };
        // SAFETY: exact Win32 ABI signatures for `wintrust.dll` and `crypt32.dll`.
        unsafe {
            Some(WinTrustApi {
                verify: std::mem::transmute::<_, PfnWinVerifyTrust>(find(wt, c"WinVerifyTrust")?),
                prov_data: std::mem::transmute::<_, PfnWTHelperProvDataFromStateData>(find(
                    wt,
                    c"WTHelperProvDataFromStateData",
                )?),
                signer_from_chain: std::mem::transmute::<_, PfnWTHelperGetProvSignerFromChain>(find(
                    wt,
                    c"WTHelperGetProvSignerFromChain",
                )?),
                cert_from_chain: std::mem::transmute::<_, PfnWTHelperGetProvCertFromChain>(find(
                    wt,
                    c"WTHelperGetProvCertFromChain",
                )?),
                cert_name: std::mem::transmute::<_, PfnCertGetNameStringW>(find(cr, c"CertGetNameStringW")?),
            })
        }
    })
    .as_ref()
}

fn read_cert_name(
    api: &WinTrustApi,
    cert: *const windows_sys::Win32::Security::Cryptography::CERT_CONTEXT,
    name_type: u32,
    type_para: *const c_void,
) -> String {
    let mut buf = [0u16; 256];
    // SAFETY: live cert context and writable UTF-16 output buffer.
    let len = unsafe { (api.cert_name)(cert, name_type, 0, type_para, buf.as_mut_ptr(), buf.len() as u32) };
    if len <= 1 {
        return String::new();
    }
    let chars = (len as usize - 1).min(buf.len());
    String::from_utf16_lossy(&buf[..chars])
}

/// Verifies `path` exists, passes Windows Authenticode `WinVerifyTrust`
/// (`WINTRUST_ACTION_GENERIC_VERIFY_V2 == 0`), is neither self-signed nor a
/// test cert, and is signed by `NVIDIA Corporation`. Fail-closed on all errors.
pub fn verify_official_signature(path: &Path) -> Result<(), VerifyError> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Security::Cryptography::{
        CERT_NAME_ATTR_TYPE, CERT_NAME_SIMPLE_DISPLAY_TYPE, szOID_ORGANIZATION_NAME,
    };
    use windows_sys::Win32::Security::WinTrust::*;

    if !path.is_file() {
        return Err(VerifyError::MissingFile(path.to_path_buf()));
    }
    let api = wintrust_api().ok_or(VerifyError::WinTrustUnavailable)?;
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    let mut file_info = WINTRUST_FILE_INFO {
        cbStruct: size_of::<WINTRUST_FILE_INFO>() as u32,
        pcwszFilePath: wide.as_ptr(),
        hFile: std::ptr::null_mut(),
        pgKnownSubject: std::ptr::null_mut(),
    };
    let mut data = WINTRUST_DATA {
        cbStruct: size_of::<WINTRUST_DATA>() as u32,
        dwUIChoice: WTD_UI_NONE,
        fdwRevocationChecks: WTD_REVOKE_NONE,
        dwUnionChoice: WTD_CHOICE_FILE,
        Anonymous: WINTRUST_DATA_0 { pFile: &mut file_info },
        dwStateAction: WTD_STATEACTION_VERIFY,
        dwProvFlags: WTD_CACHE_ONLY_URL_RETRIEVAL | WTD_REVOCATION_CHECK_NONE,
        ..Default::default()
    };
    let mut action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
    // SAFETY: valid initialized structs live across verify and close calls.
    let status = unsafe { (api.verify)(std::ptr::null_mut(), &mut action, (&raw mut data).cast()) };
    let outcome = if status != 0 {
        Err(VerifyError::InvalidSignature(status as u32))
    } else {
        // SAFETY: `hWVTStateData` is valid until `WTD_STATEACTION_CLOSE`.
        unsafe {
            let prov = (api.prov_data)(data.hWVTStateData);
            let signer = (!prov.is_null())
                .then(|| (api.signer_from_chain)(prov, 0, 0, 0))
                .unwrap_or(std::ptr::null_mut());
            let cert_node = (!signer.is_null())
                .then(|| (api.cert_from_chain)(signer, 0))
                .unwrap_or(std::ptr::null_mut());
            if cert_node.is_null() {
                Err(VerifyError::MissingSignerInfo)
            } else {
                let leaf = &*cert_node;
                if leaf.pCert.is_null() {
                    Err(VerifyError::MissingSignerInfo)
                } else if leaf.fSelfSigned != 0 || leaf.fTestCert != 0 {
                    Err(VerifyError::UntrustedSigner("self-signed or test certificate".to_owned()))
                } else {
                    let cn = read_cert_name(api, leaf.pCert, CERT_NAME_SIMPLE_DISPLAY_TYPE, std::ptr::null());
                    let org = read_cert_name(
                        api,
                        leaf.pCert,
                        CERT_NAME_ATTR_TYPE,
                        szOID_ORGANIZATION_NAME.cast(),
                    );
                    if signer_matches_nvidia(&cn, &org) {
                        Ok(())
                    } else {
                        Err(VerifyError::UntrustedSigner(format!("cn={cn:?} org={org:?}")))
                    }
                }
            }
        }
    };
    data.dwStateAction = WTD_STATEACTION_CLOSE;
    // SAFETY: releases provider state opened by `WTD_STATEACTION_VERIFY`.
    unsafe {
        let _ = (api.verify)(std::ptr::null_mut(), &mut action, (&raw mut data).cast());
    }
    outcome
}

fn registry_text(key: &str, value: &str) -> Option<String> {
    use windows_sys::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ, RegGetValueW};
    let key_w: Vec<u16> = key.encode_utf16().chain([0]).collect();
    let val_w: Vec<u16> = value.encode_utf16().chain([0]).collect();
    let mut buf = vec![0u16; 1024];
    let mut bytes = (buf.len() * 2) as u32;
    // SAFETY: NUL-terminated UTF-16 strings and properly sized buffer.
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key_w.as_ptr(),
            val_w.as_ptr(),
            RRF_RT_REG_SZ,
            std::ptr::null_mut(),
            buf.as_mut_ptr().cast(),
            &mut bytes,
        )
    };
    if status != 0 {
        return None;
    }
    let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    Some(String::from_utf16_lossy(&buf[..len]))
}

fn candidate_dll_paths() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(explicit) = std::env::var("LARP_DLSS_NR_PATH") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.file_name().is_some_and(|n| n.eq_ignore_ascii_case(OFFICIAL_DLL_NAME)) {
                out.push(p);
            } else {
                tracing::warn!(
                    path = %p.display(),
                    expected = OFFICIAL_DLL_NAME,
                    "dlssnr: ignoring LARP_DLSS_NR_PATH because filename is not official nvngx_dlssnr.dll"
                );
            }
        }
    }
    for (key, value) in [
        (r"SYSTEM\CurrentControlSet\Services\nvlddmkm\Parameters\NGXCore", "NGXPath"),
        (r"SYSTEM\CurrentControlSet\Services\nvlddmkm\NGXCore", "NGXPath"),
        (r"SOFTWARE\NVIDIA Corporation\Global\NGXCore", "FullPath"),
    ] {
        if let Some(dir) = registry_text(key, value) {
            out.push(PathBuf::from(dir.trim_end_matches('\\')).join(OFFICIAL_DLL_NAME));
        }
    }
    out
}

fn probe_official_dll() -> Option<PathBuf> {
    for path in candidate_dll_paths() {
        match verify_official_signature(&path) {
            Ok(()) => {
                tracing::info!(
                    path = %path.display(),
                    "dlssnr: verified official NVIDIA Authenticode signature on nvngx_dlssnr.dll"
                );
                return Some(path);
            }
            Err(VerifyError::MissingFile(_)) => continue,
            Err(err) => {
                tracing::warn!(
                    path = %path.display(),
                    ?err,
                    "dlssnr: rejected nvngx_dlssnr.dll (failed Authenticode / NVIDIA signer verification)"
                );
            }
        }
    }
    None
}

fn probe_ngx_feature_18() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    if let Some(&cached) = AVAILABLE.get() {
        return cached;
    }
    let Some(ngx) = crate::dlss::ngx() else {
        return false;
    };
    let _guard = crate::dlss::lock();
    let mut caps = std::ptr::null_mut();
    // SAFETY: NGX capability export under `dlss::lock()`.
    let rc = unsafe { (ngx.capability)(&mut caps) };
    if !crate::dlss::succeeded(rc) || caps.is_null() {
        if rc == NGX_RESULT_FAIL_OUT_OF_GPU_MEMORY {
            trip_oom("capability query");
        }
        return *AVAILABLE.get_or_init(|| false);
    }
    let map = crate::dlss::Map { params: caps, layout: ngx.layout };
    let available = map.get_i32(params::AVAILABLE).unwrap_or(0);
    let init_rc = map.get_i32(params::INIT_RESULT);
    // SAFETY: capability bag returned by `get_capability`, released here as in `dlss.rs`.
    unsafe {
        let _ = (ngx.destroy)(caps);
    }
    let ok = available == 1;
    if !ok {
        tracing::info!(
            available,
            init_result = ?init_rc,
            feature = NGX_FEAT_DLSS_NR,
            "dlssnr: driver _nvngx.dll does not report NGX Feature 18 available"
        );
    }
    *AVAILABLE.get_or_init(|| ok)
}

fn populate_create_params(map: &crate::dlss::Map, cfg: EvalConfig) {
    map.set_u32(params::WIDTH, cfg.work_w);
    map.set_u32(params::HEIGHT, cfg.work_h);
    map.set_u32(params::OUT_WIDTH, cfg.work_w);
    map.set_u32(params::OUT_HEIGHT, cfg.work_h);
    map.set_u32(params::CREATION_NODE_MASK, 1);
    map.set_u32(params::VISIBILITY_NODE_MASK, 1);
    map.set_u32(params::PRESET, cfg.preset);
    map.set_u32(params::PRECISION, u32::from(cfg.fp8) * PRECISION_FP8);
    map.set_u32(params::HDR_MODE, cfg.hdr as u32);
    map.set_f32(params::PAPER_WHITE_NITS, cfg.paper_white_nits());
    map.set_u32(params::PERF_QUALITY, 1);
}

static ENABLED: AtomicBool = AtomicBool::new(false);
static OOM_TRIPPED: AtomicBool = AtomicBool::new(false);
static PROBED: OnceLock<Option<PathBuf>> = OnceLock::new();
static RUNTIME: Mutex<Option<RuntimeState>> = Mutex::new(None);
static FRAME_SEQ: AtomicU64 = AtomicU64::new(0);

/// Reads `LARP_DLSS_NR` once during host device startup. Default OFF (0 bytes allocated).
pub(crate) fn init_from_env() {
    let on = parse_env_flag(std::env::var("LARP_DLSS_NR").ok().as_deref());
    ENABLED.store(on, Ordering::Relaxed);
    if on {
        tracing::info!("dlssnr: opt-in LARP_DLSS_NR=1 enabled (official signed nvngx_dlssnr.dll + Feature 18 required)");
    }
}

/// Fast-path relaxed atomic check (~0 ns idle when default OFF).
#[inline]
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed) && !OOM_TRIPPED.load(Ordering::Relaxed)
}

/// Whether the non-fatal `0xBAD0_000D` OOM fallback has tripped for this session.
#[inline]
pub fn oom_tripped() -> bool {
    OOM_TRIPPED.load(Ordering::Relaxed)
}

fn trip_oom(stage: &str) {
    if !OOM_TRIPPED.swap(true, Ordering::AcqRel) {
        tracing::warn!(
            code = format_args!("{NGX_RESULT_FAIL_OUT_OF_GPU_MEMORY:#x}"),
            stage,
            "dlssnr: out of GPU memory (0xBAD0000D); disabling DLSS 5 Neural Rendering cleanly for this session"
        );
    }
}

struct OwnedNgxHandle(*mut c_void);

// SAFETY: NGX feature handle is released under `crate::dlss::lock()`.
unsafe impl Send for OwnedNgxHandle {}

impl Drop for OwnedNgxHandle {
    fn drop(&mut self) {
        if !self.0.is_null()
            && let Some(ngx) = crate::dlss::ngx()
        {
            let _guard = crate::dlss::lock();
            // SAFETY: live handle produced by `ngx.create`.
            unsafe {
                let _ = (ngx.release)(self.0);
            }
        }
    }
}

struct SlotResources {
    work_tex: ID3D12Resource,
    out_tex: ID3D12Resource,
    format: DXGI_FORMAT,
    cfg: EvalConfig,
}

struct UpsamplePipeline {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    heap: ID3D12DescriptorHeap,
    cpu_start: usize,
    gpu_start: u64,
    step: u32,
}

struct RuntimeState {
    handle: Option<OwnedNgxHandle>,
    last_cfg: LastEvalConfig,
    slots: [Option<SlotResources>; OUTPUT_RING],
    pipe: Option<UpsamplePipeline>,
    oom: OomGuard,
}

// SAFETY: D3D12 interfaces are free-threaded; handle access is serialized under `RUNTIME` + `dlss::lock()`.
unsafe impl Send for RuntimeState {}

fn make_upsample_pipeline(device: &ID3D12Device) -> windows::core::Result<UpsamplePipeline> {
    use windows::core::s;
    let ranges = [
        D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 2,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
        },
        D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
        },
    ];
    let root_params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: &ranges[0],
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: &ranges[1],
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 8,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let sampler = D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        MaxLOD: f32::MAX,
        ShaderRegister: 0,
        RegisterSpace: 0,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        ..Default::default()
    };
    let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: root_params.len() as u32,
        pParameters: root_params.as_ptr(),
        NumStaticSamplers: 1,
        pStaticSamplers: &sampler,
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    let cs = crate::host::compile(GUIDED_RESIDUAL_UPSAMPLE_HLSL, s!("main"), s!("cs_5_1"))?;
    // SAFETY: live stack descriptors and bytecode slice throughout creation.
    unsafe {
        let mut blob = None;
        D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr().cast(), BytecodeLength: cs.len() },
            ..Default::default()
        };
        let pso: ID3D12PipelineState = device.CreateComputePipelineState(&pso_desc)?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: kind,
            NumDescriptors: (OUTPUT_RING * 3) as u32,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })?;
        Ok(UpsamplePipeline {
            root,
            pso,
            cpu_start: heap.GetCPUDescriptorHandleForHeapStart().ptr,
            gpu_start: heap.GetGPUDescriptorHandleForHeapStart().ptr,
            step: device.GetDescriptorHandleIncrementSize(kind),
            heap,
        })
    }
}

fn create_uav_texture(
    device: &ID3D12Device,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
) -> windows::core::Result<ID3D12Resource> {
    let mut out: Option<ID3D12Resource> = None;
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(width),
        Height: height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    // SAFETY: plain committed default-heap texture creation.
    unsafe {
        device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut out)?;
    }
    out.ok_or_else(windows::core::Error::empty)
}

fn supported_output_format(format: DXGI_FORMAT) -> bool {
    matches!(
        format,
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R10G10B10A2_UNORM | DXGI_FORMAT_R16G16B16A16_FLOAT
    )
}

/// Evaluates official signed NGX Feature 18 (`DLSS 5 Neural Rendering`) on active
/// World Plane 0 (`scene_tex` in `LAYOUT_SHADER_RESOURCE`), returning our owned
/// blended output texture in [`WORLD_OUT_AFTER`] state (`None` on any gate miss,
/// unsupported format, or non-fatal `0xBAD0_000D` OOM fallback).
pub(crate) fn record_world_plane0(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    scene_tex: &ID3D12Resource,
    size: [u32; 2],
    format: DXGI_FORMAT,
    is_world_plane_0: bool,
) -> Option<ID3D12Resource> {
    if !enabled() {
        return None;
    }
    let dll_ok = PROBED.get_or_init(probe_official_dll).is_some();
    let ngx_18 = dll_ok && probe_ngx_feature_18();
    let verdict = evaluate_gates(GateInputs {
        env_enabled: true,
        signed_dll_verified: dll_ok,
        ngx_feature_18: ngx_18,
        world_plane_0: is_world_plane_0,
        width: size[0],
        height: size[1],
    });
    if verdict != GateVerdict::Ready || !supported_output_format(format) {
        return None;
    }
    let hdr = HdrTransfer::from_active();
    let paper_white = crate::hdr::paper_white();
    let cfg = EvalConfig::new(size[0], size[1], hdr, paper_white)?;
    let ngx = crate::dlss::ngx()?;
    let slot_idx = (FRAME_SEQ.fetch_add(1, Ordering::Relaxed) as usize) % OUTPUT_RING;
    let mut retired_handle: Option<OwnedNgxHandle> = None;

    let result = {
        let mut guard = RUNTIME.lock().unwrap_or_else(|e| e.into_inner());
        let state = guard.get_or_insert_with(|| RuntimeState {
            handle: None,
            last_cfg: LastEvalConfig::new(),
            slots: [None, None, None, None],
            pipe: None,
            oom: OomGuard::new(),
        });
        if state.oom.is_tripped() {
            return None;
        }
        if state.pipe.is_none() {
            match make_upsample_pipeline(device) {
                Ok(pipe) => state.pipe = Some(pipe),
                Err(e) => {
                    tracing::warn!(error = %e, "dlssnr: guided residual upsample pipeline failed to build; disabling");
                    trip_oom("pipeline build");
                    return None;
                }
            }
        }
        let slot_stale = state.slots[slot_idx]
            .as_ref()
            .is_none_or(|s| s.cfg.target_w != cfg.target_w || s.cfg.target_h != cfg.target_h || s.cfg.work_w != cfg.work_w || s.cfg.work_h != cfg.work_h || s.format != format);
        if slot_stale {
            let work_tex = match create_uav_texture(device, cfg.work_w, cfg.work_h, WORKING_FORMAT) {
                Ok(t) => t,
                Err(_) => {
                    let _ = state.oom.classify(NGX_RESULT_FAIL_OUT_OF_GPU_MEMORY);
                    state.slots = [None, None, None, None];
                    let old = state.handle.take();
                    drop(guard);
                    if let Some(h) = old {
                        crate::host::retire(h);
                    }
                    trip_oom("working texture alloc");
                    return None;
                }
            };
            let out_tex = match create_uav_texture(device, cfg.target_w, cfg.target_h, format) {
                Ok(t) => t,
                Err(_) => {
                    let _ = state.oom.classify(NGX_RESULT_FAIL_OUT_OF_GPU_MEMORY);
                    state.slots = [None, None, None, None];
                    let old = state.handle.take();
                    drop(guard);
                    if let Some(h) = old {
                        crate::host::retire(h);
                    }
                    trip_oom("output texture alloc");
                    return None;
                }
            };
            state.slots[slot_idx] = Some(SlotResources { work_tex, out_tex, format, cfg });
        }
        let action = state.last_cfg.record(cfg);
        let need_create = action == ConfigAction::Recreate || state.handle.is_none();
        let reset = action != ConfigAction::Reuse;

        let ngx_guard = crate::dlss::lock();
        let mut params_ptr = std::ptr::null_mut();
        // SAFETY: allocates NGX parameter bag under `dlss::lock()`.
        let alloc_rc = unsafe { (ngx.allocate)(&mut params_ptr) };
        if !crate::dlss::succeeded(alloc_rc) || params_ptr.is_null() {
            if state.oom.classify(alloc_rc) == EvalOutcome::DisabledOom {
                state.slots = [None, None, None, None];
                retired_handle = state.handle.take();
                drop(ngx_guard);
                drop(guard);
                if let Some(h) = retired_handle {
                    crate::host::retire(h);
                }
                trip_oom("allocate parameters");
            }
            return None;
        }
        let map = crate::dlss::Map { params: params_ptr, layout: ngx.layout };
        populate_create_params(&map, cfg);
        map.set_u32(params::RESET, u32::from(reset));

        if need_create {
            retired_handle = state.handle.take();
            let mut handle = std::ptr::null_mut();
            // SAFETY: creates NGX Feature 18 handle under `dlss::lock()`.
            let create_rc = unsafe { (ngx.create)(list.as_raw(), NGX_FEAT_DLSS_NR, params_ptr, &mut handle) };
            match state.oom.classify(create_rc) {
                EvalOutcome::Applied if !handle.is_null() => {
                    state.handle = Some(OwnedNgxHandle(handle));
                }
                EvalOutcome::DisabledOom => {
                    // SAFETY: destroys allocated param bag.
                    unsafe {
                        let _ = (ngx.destroy)(params_ptr);
                    }
                    state.slots = [None, None, None, None];
                    drop(ngx_guard);
                    drop(guard);
                    if let Some(h) = retired_handle {
                        crate::host::retire(h);
                    }
                    trip_oom("create feature 18");
                    return None;
                }
                _ => {
                    // SAFETY: destroys allocated param bag.
                    unsafe {
                        let _ = (ngx.destroy)(params_ptr);
                    }
                    drop(ngx_guard);
                    drop(guard);
                    if let Some(h) = retired_handle {
                        crate::host::retire(h);
                    }
                    return None;
                }
            }
        }

        let Some(handle) = state.handle.as_ref().map(|h| h.0) else {
            // SAFETY: destroys allocated param bag.
            unsafe {
                let _ = (ngx.destroy)(params_ptr);
            }
            return None;
        };
        let slot = state.slots[slot_idx].as_ref()?;
        // SAFETY: internal resources created in `COMMON`.
        unsafe {
            list.ResourceBarrier(&[
                crate::host::transition(&slot.work_tex, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                crate::host::transition(&slot.out_tex, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            ]);
        }
        map.set_resource(params::COLOR, scene_tex.as_raw());
        map.set_resource(params::OUTPUT, slot.work_tex.as_raw());
        // SAFETY: evaluates Feature 18 on live list under `dlss::lock()`.
        let eval_rc = unsafe { (ngx.evaluate)(list.as_raw(), handle, params_ptr, std::ptr::null()) };
        // SAFETY: destroys allocated param bag.
        unsafe {
            let _ = (ngx.destroy)(params_ptr);
        }
        drop(ngx_guard);

        match state.oom.classify(eval_rc) {
            EvalOutcome::Applied => {
                let pipe = state.pipe.as_ref()?;
                let base_idx = slot_idx * 3;
                let cpu = |offset: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: pipe.cpu_start + (base_idx + offset) * pipe.step as usize,
                };
                let gpu = |offset: usize| D3D12_GPU_DESCRIPTOR_HANDLE {
                    ptr: pipe.gpu_start + ((base_idx + offset) as u64) * u64::from(pipe.step),
                };
                let srv_scene = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: format,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                    },
                };
                let srv_work = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: WORKING_FORMAT,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                    },
                };
                let uav_out = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: format,
                    ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_UAV::default(),
                    },
                };
                let constants: [u32; 8] = [
                    cfg.target_w,
                    cfg.target_h,
                    cfg.work_w,
                    cfg.work_h,
                    cfg.hdr as u32,
                    cfg.paper_white_nits().to_bits(),
                    1.0f32.to_bits(),
                    0,
                ];
                // SAFETY: valid descriptors, heap, root sig, PSO, and barriers for our owned resources.
                unsafe {
                    list.ResourceBarrier(&[crate::host::transition(
                        &slot.work_tex,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    )]);
                    device.CreateShaderResourceView(scene_tex, Some(&srv_scene), cpu(0));
                    device.CreateShaderResourceView(&slot.work_tex, Some(&srv_work), cpu(1));
                    device.CreateUnorderedAccessView(&slot.out_tex, None, Some(&uav_out), cpu(2));
                    list.SetDescriptorHeaps(&[Some(pipe.heap.clone())]);
                    list.SetComputeRootSignature(&pipe.root);
                    list.SetPipelineState(&pipe.pso);
                    list.SetComputeRootDescriptorTable(0, gpu(0));
                    list.SetComputeRootDescriptorTable(1, gpu(2));
                    list.SetComputeRoot32BitConstants(2, constants.len() as u32, constants.as_ptr().cast(), 0);
                    list.Dispatch(cfg.target_w.div_ceil(8), cfg.target_h.div_ceil(8), 1);
                    list.ResourceBarrier(&[
                        crate::host::transition(
                            &slot.work_tex,
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            D3D12_RESOURCE_STATE_COMMON,
                        ),
                        crate::host::transition(
                            &slot.out_tex,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            WORLD_OUT_AFTER,
                        ),
                    ]);
                }
                Some(slot.out_tex.clone())
            }
            EvalOutcome::DisabledOom => {
                // SAFETY: restore internal resources to `COMMON` before dropping.
                unsafe {
                    list.ResourceBarrier(&[
                        crate::host::transition(&slot.work_tex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON),
                        crate::host::transition(&slot.out_tex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON),
                    ]);
                }
                state.slots = [None, None, None, None];
                if let Some(old) = state.handle.take() {
                    retired_handle = Some(old);
                }
                trip_oom("evaluate feature 18");
                None
            }
            EvalOutcome::Skipped => {
                // SAFETY: restore internal resources to `COMMON` on passthrough.
                unsafe {
                    list.ResourceBarrier(&[
                        crate::host::transition(&slot.work_tex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON),
                        crate::host::transition(&slot.out_tex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON),
                    ]);
                }
                None
            }
        }
    };

    if let Some(old) = retired_handle {
        crate::host::retire(old);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn five_gate_filter_blocks_off_and_invalid_states() {
        assert_eq!(parse_nr_scale_quarters(Some("2")), Some(2));
        assert_eq!(parse_nr_scale_quarters(Some("75%")), Some(3));
        assert_eq!(parse_nr_scale_quarters(Some("4")), Some(4));
        assert_eq!(parse_nr_scale_quarters(None), None);
        assert!(!NR_PROXY_RATIO_HLSL.contains("isfinite("));
        let full = working_size_for_scale(1920, 1080, Some(4)).unwrap();
        assert_eq!((full.work_w, full.work_h), (1920, 1080));
        let half = working_size_for_scale(1920, 1080, Some(2)).unwrap();
        assert_eq!((half.work_w, half.work_h), (960, 544));
        let applied = lighting_ratio_apply([0.5, 0.5, 0.5], [0.25, 0.0, 1.0], [0.5, 1.0, 0.1]);
        assert!((applied[0] - 1.0).abs() < 1e-5);
        assert!((applied[1] - 2.0).abs() < 1e-5);
        assert!((applied[2] - 0.125).abs() < 1e-5);
        let ready = GateInputs {
            env_enabled: true,
            signed_dll_verified: true,
            ngx_feature_18: true,
            world_plane_0: true,
            width: 1920,
            height: 1080,
        };
        assert_eq!(evaluate_gates(ready), GateVerdict::Ready);
        assert_eq!(evaluate_gates(GateInputs { env_enabled: false, ..ready }), GateVerdict::EnvDisabled);
        assert_eq!(evaluate_gates(GateInputs { signed_dll_verified: false, ..ready }), GateVerdict::DllNotVerified);
        assert_eq!(evaluate_gates(GateInputs { ngx_feature_18: false, ..ready }), GateVerdict::NgxFeature18Unavailable);
        assert_eq!(evaluate_gates(GateInputs { world_plane_0: false, ..ready }), GateVerdict::NotWorldPlane0);
        assert_eq!(evaluate_gates(GateInputs { width: 0, ..ready }), GateVerdict::InvalidDimensions);
        assert_eq!(evaluate_gates(GateInputs { height: 0, ..ready }), GateVerdict::InvalidDimensions);

        assert!(!parse_env_flag(None));
        assert!(!parse_env_flag(Some("0")));
        assert!(!parse_env_flag(Some("off")));
        assert!(parse_env_flag(Some("1")));
        assert!(parse_env_flag(Some(" true ")));
    }

    #[test]
    fn working_resolution_is_16px_aligned_67_percent_rgba16f() {
        assert_eq!(working_size(0, 1080), None);
        assert_eq!(working_size(1920, 0), None);
        for (w, h) in [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160), (16, 16)] {
            let plan = working_size(w, h).expect("non-zero dims");
            assert_eq!(plan.format, DXGI_FORMAT_R16G16B16A16_FLOAT);
            assert_eq!(plan.work_w % 16, 0, "work_w unaligned for {w}x{h}");
            assert_eq!(plan.work_h % 16, 0, "work_h unaligned for {w}x{h}");
            let expected_w = align16((w * 67 + 50) / 100);
            let expected_h = align16((h * 67 + 50) / 100);
            assert_eq!((plan.work_w, plan.work_h), (expected_w, expected_h));
        }
        assert_eq!(working_size(1920, 1080).unwrap().work_w, 1296);
        assert_eq!(working_size(1920, 1080).unwrap().work_h, 736);
        assert_eq!(NGX_FEAT_DLSS_NR, 18);
    }

    #[test]
    fn last_eval_config_detects_paper_white_bits_hdr_and_size_changes() {
        let mut last = LastEvalConfig::new();
        let c1 = EvalConfig::new(1920, 1080, HdrTransfer::Pq, 203.0).unwrap();
        assert_eq!(last.record(c1), ConfigAction::Recreate);
        assert_eq!(last.record(c1), ConfigAction::Reuse);

        let c_pw = EvalConfig::new(1920, 1080, HdrTransfer::Pq, 350.0).unwrap();
        assert_ne!(c1.paper_white_bits, c_pw.paper_white_bits);
        assert_eq!(last.record(c_pw), ConfigAction::UpdatePaperWhite);
        assert_eq!(last.record(c_pw), ConfigAction::Reuse);

        let c_hdr = EvalConfig::new(1920, 1080, HdrTransfer::ScRgb, 350.0).unwrap();
        assert_eq!(last.record(c_hdr), ConfigAction::Recreate);

        let c_res = EvalConfig::new(2560, 1440, HdrTransfer::ScRgb, 350.0).unwrap();
        assert_eq!(last.record(c_res), ConfigAction::Recreate);

        let c_nan = EvalConfig::new(2560, 1440, HdrTransfer::ScRgb, f32::NAN).unwrap();
        assert_eq!(c_nan.paper_white_nits(), DEFAULT_PAPER_WHITE_NITS);
    }

    #[test]
    fn hdr_pq_and_scrgb_ratio_blends_stay_finite_and_non_negative() {
        for base in [
            [0.0, 0.0, 0.0],
            [0.18, 0.18, 0.18],
            [1.0, 0.5, 0.25],
            [12.0, 8.0, 4.0],
            [f32::NAN, -1.0, f32::INFINITY],
        ] {
            for nr in [
                [0.0, 0.0, 0.0],
                [0.5, 0.7, 0.9],
                [25.0, 20.0, 15.0],
                [f32::NEG_INFINITY, f32::NAN, -3.0],
            ] {
                let scrgb = highlight_ratio_blend_scrgb(base, nr, 203.0, 1.0);
                let pq = highlight_ratio_blend_pq(base, nr, 203.0, 1.0);
                for c in scrgb {
                    assert!(c.is_finite() && c >= 0.0, "scRGB invalid: {c} for {base:?}/{nr:?}");
                }
                for c in pq {
                    assert!(c.is_finite() && (0.0..=1.0).contains(&c), "PQ invalid: {c} for {base:?}/{nr:?}");
                }
            }
        }
        let nits = 203.0;
        let roundtrip = pq_to_nits(nits_to_pq(nits));
        assert!((roundtrip - nits).abs() < 0.05, "roundtrip={roundtrip}");

        let guide = [0.2; 9];
        let residual = [0.05; 9];
        let out = guided_residual_affine_3x3(&guide, &residual, 0.2, 1e-4);
        assert!(out.is_finite() && (out - 0.05).abs() < 1e-4);
    }

    #[test]
    fn wintrust_fails_closed_on_missing_and_unsigned_files() {
        let missing = std::env::temp_dir().join("larp-dlssnr-nonexistent-file-12345.dll");
        assert_eq!(verify_official_signature(&missing), Err(VerifyError::MissingFile(missing)));

        let unsigned = std::env::temp_dir().join(format!("larp-dlssnr-unsigned-{}.dll", std::process::id()));
        std::fs::write(&unsigned, b"MZ-not-a-signed-nvidia-dll").expect("write temp file");
        let res = verify_official_signature(&unsigned);
        let _ = std::fs::remove_file(&unsigned);
        assert!(
            matches!(res, Err(VerifyError::InvalidSignature(_)) | Err(VerifyError::WinTrustUnavailable)),
            "expected fail-closed rejection, got {res:?}"
        );
        assert!(signer_matches_nvidia("NVIDIA Corporation", ""));
        assert!(signer_matches_nvidia("", "nvidia corporation"));
        assert!(!signer_matches_nvidia("Example Unsigned Corp", "Other Org"));
    }

    #[test]
    fn oom_0xbad0000d_trips_non_fatal_one_way_fallback() {
        let mut guard = OomGuard::new();
        assert!(!guard.is_tripped());
        assert_eq!(guard.classify(0x0000_0001), EvalOutcome::Applied);
        assert_eq!(guard.classify(0xBAD0_0001), EvalOutcome::Skipped);
        assert!(!guard.is_tripped());
        assert_eq!(guard.classify(0xBAD0_000D), EvalOutcome::DisabledOom);
        assert!(guard.is_tripped());
        assert_eq!(guard.classify(0x0000_0001), EvalOutcome::DisabledOom);
    }
}
