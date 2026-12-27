//! Sharpening of the upscaled picture, one strength for whichever upscaler
//! answers the title's (the layer's settings, [`ask`]): FSR sharpens with
//! its own RCAS, given the strength in its dispatch (`crate::fsr`); DLSS
//! has no sharpening of its own, so a compute pass of ours runs directly on
//! DLSS's output using either **AMD FidelityFX RCAS** (default, with
//! anti-ringing + denoise) or **AMD FidelityFX CAS** (contrast-adaptive
//! micro-contrast), selectable live via [`ask_mode`] or `LARP_SHARPENER` /
//! `LARP_SHARPEN_MODE`. Native TAAU (`OWN`) can also sharpen at present time
//! via [`record_present`].
//!
//! # HDR-safe math (`SHARPEN_HDR`)
//!
//! When the upscaler runs pre-tonemap on linear, scene-referred HDR
//! (`FFX_HDR`), naive sharpening creates dark halos around bright edges and
//! spikes specular highlights into bloom blowups. Both RCAS and CAS wrap
//! their taps in a hue-preserving perceptual Reinhard transform
//! (`tm = sqrt(m / (1 + m))`), run in `[0, 1)`, and invert back to linear
//! HDR with a local neighborhood radiance ceiling so highlights stay crisp
//! without fireflies or halo rings. Display-referred SDR and PQ HDR10 are
//! already perceptually encoded in `[0, 1]` and run directly in perceptual
//! space (`SHARPEN_HDR = 0`).
//!
//! # Zero-copy DLSS dispatch ([`prepare_dlss_target`], [`record_from`])
//!
//! DLSS writes directly into our scratch UAV texture (`src`), then this pass
//! reads `src` (`SRV`) and writes the sharpened image straight into the
//! title's `output` (`UAV`) with zero full-frame copy.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::barriers::{ACCESS_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS};
use crate::host::HostList;

/// Which sharpening filter runs on DLSS / present pictures ([`ask_mode`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Mode {
    /// AMD FidelityFX RCAS: analytical anti-ringing lobe bounds + single-pixel
    /// noise damping (best default for DLSS + ray tracing).
    Rcas = 0,
    /// AMD FidelityFX CAS: 3x3 contrast-adaptive micro-contrast sharpening.
    Cas = 1,
    /// NVIDIA Image Scaling SDK 1.0.3 (`NVSharpen`, MIT, `nis/LICENSE.txt`):
    /// directional adaptive sharpening pass.
    Nis = 2,
}

impl Mode {
    fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Cas,
            2 => Self::Nis,
            _ => Self::Rcas,
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Rcas => "AMD RCAS",
            Self::Cas => "AMD CAS",
            Self::Nis => "NVIDIA NIS",
        }
    }

    fn index(self, hdr: bool) -> usize {
        (self as usize) * 2 + usize::from(hdr)
    }
}

/// Transfer/color-space mode for sharpening shaders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum ColorMode {
    /// Gamma / display-referred SDR `[0, 1]`.
    Sdr = 0,
    /// Linear scene-referred / scRGB HDR.
    LinearHdr = 1,
    /// HDR10 PQ / BT.2020 `[0, 1]` (already perceptually encoded).
    PqHdr = 2,
}

impl ColorMode {
    fn is_linear_hdr(self) -> bool {
        matches!(self, Self::LinearHdr)
    }

    fn label(self) -> &'static str {
        match self {
            Self::Sdr => "SDR",
            Self::LinearHdr => "linear HDR",
            Self::PqHdr => "HDR10 PQ",
        }
    }
}

/// The state a present-time sharpened output rests in while consumed by `CopyResource` / `planes`.
pub(crate) const PRESENT_OUT_AFTER: D3D12_RESOURCE_STATES =
    D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_COPY_SOURCE.0 | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0);

/// The strength asked for, 0 (off) to 1, as an `f32`'s bits.
static ASKED: AtomicU32 = AtomicU32::new(0);

/// Sentinel for uninitialized `MODE` (reads `LARP_SHARPENER` / `LARP_SHARPEN_MODE` once).
const MODE_UNSET: u32 = u32::MAX;
static MODE: AtomicU32 = AtomicU32::new(MODE_UNSET);

fn parse_mode(text: Option<&str>) -> (Mode, bool) {
    match text.map(str::trim) {
        None | Some("") => (Mode::Rcas, true),
        Some(t) if t.eq_ignore_ascii_case("rcas") || t.eq_ignore_ascii_case("0") => (Mode::Rcas, true),
        Some(t) if t.eq_ignore_ascii_case("cas") || t.eq_ignore_ascii_case("1") => (Mode::Cas, true),
        Some(t) if t.eq_ignore_ascii_case("nis") || t.eq_ignore_ascii_case("2") => (Mode::Nis, true),
        Some(_) => (Mode::Rcas, false),
    }
}

/// Asks for a strength, 0 (off) to 1; taken at the next dispatch.
pub fn ask(strength: f64) {
    let s = if strength.is_finite() { strength.clamp(0.0, 1.0) as f32 } else { 0.0 };
    ASKED.store(s.to_bits(), Relaxed);
}

/// The strength asked for, 0 (off) to 1.
pub fn strength() -> f32 {
    f32::from_bits(ASKED.load(Relaxed))
}

/// Selects the sharpening filter used on DLSS output (`0` = RCAS, `1` = CAS);
/// taken at the next dispatch.
pub fn ask_mode(mode: u32) {
    MODE.store(Mode::from_u32(mode) as u32, Relaxed);
}

/// The currently selected DLSS sharpening filter.
pub fn mode() -> Mode {
    let cur = MODE.load(Relaxed);
    if cur != MODE_UNSET {
        return Mode::from_u32(cur);
    }
    let text = std::env::var("LARP_SHARPENER")
        .ok()
        .or_else(|| std::env::var("LARP_SHARPEN_MODE").ok());
    let (parsed, known) = parse_mode(text.as_deref());
    if !known {
        tracing::warn!(
            "LARP_SHARPENER/LARP_SHARPEN_MODE={}: takes rcas, cas, or nis; AMD RCAS is used",
            text.unwrap_or_default()
        );
    } else if parsed == Mode::Nis {
        tracing::info!("sharpening: NVIDIA NIS 1.0.3 selected (LARP_SHARPENER/LARP_SHARPEN_MODE=nis)");
    }
    let _ = MODE.compare_exchange(MODE_UNSET, parsed as u32, Relaxed, Relaxed);
    Mode::from_u32(MODE.load(Relaxed))
}

const GROUP_DIM: u32 = 8;

/// Descriptor pairs in our heap (`PAIRS = 32` recordings x 2 descriptors = 64).
/// Retained lists pin their pair via an `Arc<()>` token until reset/retirement
/// (`W23A-8(a)`, ref `02-larpcity 78f9519ae #1484`, `GPL-3.0-or-later`).
const PAIRS: usize = 32;
const VIEWS: u32 = 2 * PAIRS as u32;

struct RingState<const N: usize> {
    slots: [Option<std::sync::Arc<()>>; N],
    cursor: usize,
}

impl<const N: usize> RingState<N> {
    const fn new() -> Self {
        Self { slots: [const { None }; N], cursor: 0 }
    }

    fn acquire(&mut self) -> Option<(usize, std::sync::Arc<()>)> {
        for off in 0..N {
            let idx = (self.cursor + off) % N;
            let free = match &self.slots[idx] {
                None => true,
                Some(tok) => std::sync::Arc::strong_count(tok) == 1,
            };
            if free {
                let tok = std::sync::Arc::new(());
                self.slots[idx] = Some(std::sync::Arc::clone(&tok));
                self.cursor = (idx + 1) % N;
                return Some((idx, tok));
            }
        }
        None
    }
}

fn take_views(ring: &Mutex<RingState<PAIRS>>) -> Option<(u32, std::sync::Arc<()>)> {
    let (pair, token) = ring.lock().unwrap_or_else(|e| e.into_inner()).acquire()?;
    Some((pair as u32 * 2, token))
}

/// Stage 0 counter: sharpening passes skipped because all 32 descriptor pairs were held.
static RING_FULL: AtomicU64 = AtomicU64::new(0);

/// The first subresource, as a barrier's range.
const FIRST: [u32; 6] = [0; 6];

/// Why each sharpening filter was given up for the run (per mode so a NIS
/// failure never disables RCAS/CAS).
static GIVEN_UP: [OnceLock<String>; 3] = [const { OnceLock::new() }; 3];
/// The frame of the last DLSS evaluation ([`prepare_dlss_target`]; 0: none yet).
static LAST_DLSS: AtomicU64 = AtomicU64::new(0);
/// The frame of the last present-time native-TAAU sharpening pass (`record_present`).
static LAST_PRESENT: AtomicU64 = AtomicU64::new(0);
static LAST_COLOR_MODE: AtomicU8 = AtomicU8::new(0);
/// Passes recorded since the last report; scratch textures made since start.
static PASSES: AtomicU64 = AtomicU64::new(0);
static NIS_PASSES: AtomicU64 = AtomicU64::new(0);
static NIS_LOGGED: AtomicBool = AtomicBool::new(false);
static MADE: AtomicU64 = AtomicU64::new(0);
/// Frame on which `gametaa` already sharpened pre-tonemap (`record_as`), so
/// present-time sharpening avoids double-sharpening the same frame.
static LAST_GAMETAA: AtomicU64 = AtomicU64::new(0);

fn give_up(mode: Mode, why: String) {
    if GIVEN_UP[mode as usize].set(why.clone()).is_ok() {
        tracing::warn!(
            "sharpening: {} given up for the run; output is not sharpened: {why}",
            mode.label()
        );
    }
}

fn note_nis_pass(width: u32, height: u32, hdr: bool, strength: f32) {
    let count = NIS_PASSES.fetch_add(1, Relaxed) + 1;
    if !NIS_LOGGED.swap(true, Relaxed) {
        tracing::info!(
            width,
            height,
            hdr,
            strength,
            count,
            "sharpening: first NVIDIA NIS 1.0.3 compute pass recorded"
        );
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    width: u32,
    height: u32,
    strength: f32,
    _pad: u32,
}

const CONSTANTS: u32 = (size_of::<Params>() / 4) as u32;
const _: () = assert!(CONSTANTS == 4);

// NVIDIA Image Scaling SDK 1.0.3 (MIT, nis/LICENSE.txt), sharpen only.
// Each 32x32 tile is shared by four wave32 or two wave64 groups of lanes.
const NIS_BLOCK: u32 = 32;
const NIS_THREADS: u32 = 128;
const NIS_MAIN: &str = include_str!("nis/NIS_Main.hlsl");
const NIS_SCALER: &str = include_str!("nis/NIS_Scaler.h");

/// `NISConfig` (`NIS_Config.h`), serialized directly as root constants (`b0`).
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct NisConfig {
    detect_ratio: f32,
    detect_thres: f32,
    min_contrast_ratio: f32,
    ratio_norm: f32,
    contrast_boost: f32,
    eps: f32,
    sharp_start_y: f32,
    sharp_scale_y: f32,
    sharp_strength_min: f32,
    sharp_strength_scale: f32,
    sharp_limit_min: f32,
    sharp_limit_scale: f32,
    scale: [f32; 2],
    dst_norm: [f32; 2],
    src_norm: [f32; 2],
    input_viewport: [u32; 4],
    output_viewport: [u32; 4],
    reserved: [f32; 2],
}

const NIS_CONSTANTS: u32 = (size_of::<NisConfig>() / 4) as u32;
const _: () = assert!(NIS_CONSTANTS == 28);

/// `NVSharpenUpdateConfig` (`NIS_Config.h`) for a full `width` x `height` target.
fn nis_config(sharpness: f32, width: u32, height: u32, hdr: bool) -> NisConfig {
    let slider = sharpness.clamp(0.0, 1.0) - 0.5;
    let (max_scale, min_scale, limit_scale) =
        if slider >= 0.0 { (1.25, 1.25, 1.25) } else { (1.75, 1.0, 1.0) };
    let (detect_thres, min_contrast, max_contrast, start_y, end_y) = if hdr {
        (32.0 / 1024.0, 1.5, 5.0, 0.3, 0.5)
    } else {
        (64.0 / 1024.0, 2.0, 10.0, 0.45, 0.9)
    };
    let (strength_min, strength_max, limit_min, limit_max) = if hdr {
        (
            (0.4 + slider * min_scale * 1.1f32).max(0.0),
            2.2 + slider * max_scale * 1.8,
            (0.10 + slider * limit_scale * 0.28f32).max(0.06),
            0.6 + slider * limit_scale * 0.6,
        )
    } else {
        (
            (0.4 + slider * min_scale * 1.2f32).max(0.0),
            1.6 + slider * max_scale * 1.8,
            (0.14 + slider * limit_scale * 0.32f32).max(0.1),
            0.5 + slider * limit_scale * 0.6,
        )
    };
    let norm = [1.0 / width.max(1) as f32, 1.0 / height.max(1) as f32];
    NisConfig {
        detect_ratio: 2.0 * 1127.0 / 1024.0,
        detect_thres,
        min_contrast_ratio: min_contrast,
        ratio_norm: 1.0 / (max_contrast - min_contrast),
        contrast_boost: 1.0,
        eps: 1.0 / 255.0,
        sharp_start_y: start_y,
        sharp_scale_y: 1.0 / (end_y - start_y),
        sharp_strength_min: strength_min,
        sharp_strength_scale: strength_max - strength_min,
        sharp_limit_min: limit_min,
        sharp_limit_scale: limit_max - limit_min,
        scale: [1.0, 1.0],
        dst_norm: norm,
        src_norm: norm,
        input_viewport: [0, 0, width, height],
        output_viewport: [0, 0, width, height],
        reserved: [0.0; 2],
    }
}

fn nis_source(hdr: bool) -> String {
    let options = format!(
        "#define NIS_SCALER 0\n#define NIS_VIEWPORT_SUPPORT 1\n#define NIS_HDR_MODE {}\n#define NIS_CLAMP_OUTPUT {}\n\
         #define NIS_BLOCK_WIDTH {NIS_BLOCK}\n#define NIS_BLOCK_HEIGHT {NIS_BLOCK}\n#define NIS_THREAD_GROUP_SIZE {NIS_THREADS}\n",
        u8::from(hdr),
        u8::from(!hdr)
    );
    options + &NIS_MAIN.replacen("#include \"NIS_Scaler.h\"", NIS_SCALER, 1)
}

const SHADER_BODY: &str = r#"
cbuffer Params : register(b0) {
    uint g_width;
    uint g_height;
    float g_strength;
    uint g_pad;
};

Texture2D<float4> g_src : register(t0);
RWTexture2D<float4> g_dst : register(u0);

float3 sanitize(float3 c) {
    return float3(
        (c.r > 0.0) ? min(c.r, 16384.0) : 0.0,
        (c.g > 0.0) ? min(c.g, 16384.0) : 0.0,
        (c.b > 0.0) ? min(c.b, 16384.0) : 0.0
    );
}

float4 load_clamped(int2 p) {
    int2 q = clamp(p, int2(0, 0), int2((int)g_width - 1, (int)g_height - 1));
    return g_src.Load(int3(q, 0));
}

float3 to_work(float3 c) {
    c = sanitize(c);
#if SHARPEN_HDR
    // Hue-preserving perceptual Reinhard: maps linear [0, +inf) -> [0, 1)
    // with ~gamma-2 perceptual spacing in shadows/midtones and smooth roll-off
    // on bright specular highlights.
    float m = max(c.r, max(c.g, c.b));
    float tm = sqrt(m / (1.0 + m));
    return (m > 1e-6) ? c * (tm / m) : float3(0.0, 0.0, 0.0);
#else
    return saturate(c);
#endif
}

float3 from_work(float3 t, float max_linear) {
#if SHARPEN_HDR
    t = max(t, 0.0);
    float tm = max(t.r, max(t.g, t.b));
    if (tm <= 1e-6) {
        return float3(0.0, 0.0, 0.0);
    }
    float u = min(tm, 0.9999);
    float u2 = u * u;
    float m = u2 / max(1.0 - u2, 1e-4);
    // Bound linear peak relative to local neighborhood and strictly below
    // 32768.0 so R16G16B16A16_FLOAT (max 65504.0) never overflows to +Inf
    // into sunlit bloom/auto-exposure flashbang whiteouts.
    // Under HDR CAS, `max_linear` already carries the 5/3 five-tap cross bound
    // (`W23A-13(e)`, ref `20-tequila 50267a52`, `GPL-3.0-or-later`).
#if SHARPEN_CAS
    m = min(min(m, max_linear), 32767.0);
#else
    m = min(min(m, max_linear * 1.25 + 0.25), 32767.0);
#endif
    return t * (m / tm);
#else
    return saturate(t);
#endif
}

float fast_luma(float3 c) {
    return 0.25 * c.r + 0.5 * c.g + 0.25 * c.b;
}

float max3(float3 v) {
    return max(v.r, max(v.g, v.b));
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= g_width || tid.y >= g_height) {
        return;
    }
    int2 pos = int2(tid.xy);
    float4 center = load_clamped(pos);
    float3 b_lin = sanitize(load_clamped(pos + int2( 0, -1)).rgb);
    float3 d_lin = sanitize(load_clamped(pos + int2(-1,  0)).rgb);
    float3 e_lin = sanitize(center.rgb);
    float3 f_lin = sanitize(load_clamped(pos + int2( 1,  0)).rgb);
    float3 h_lin = sanitize(load_clamped(pos + int2( 0,  1)).rgb);

    float3 b = to_work(b_lin);
    float3 d = to_work(d_lin);
    float3 e = to_work(e_lin);
    float3 f = to_work(f_lin);
    float3 h = to_work(h_lin);

    float max_lin = max(max(max(max3(b_lin), max3(d_lin)), max(max3(f_lin), max3(h_lin))), max3(e_lin));
    float s = saturate(g_strength);

#if SHARPEN_CAS
    // AMD FidelityFX CAS (Contrast Adaptive Sharpening) with 3x3 soft min/max.
    float3 a_lin = sanitize(load_clamped(pos + int2(-1, -1)).rgb);
    float3 c_lin = sanitize(load_clamped(pos + int2( 1, -1)).rgb);
    float3 g_lin = sanitize(load_clamped(pos + int2(-1,  1)).rgb);
    float3 i_lin = sanitize(load_clamped(pos + int2( 1,  1)).rgb);
    float3 a = to_work(a_lin);
    float3 c = to_work(c_lin);
    float3 g = to_work(g_lin);
    float3 i = to_work(i_lin);
#if SHARPEN_HDR
    // Only the five cross taps contribute to CAS output: a bright diagonal
    // neighbor must not inflate the linear-light highlight limit into a white dot.
    float cross_limit = max_lin * (5.0 / 3.0);
    float peak = max(max_lin, max(max(max3(a_lin), max3(c_lin)), max(max3(g_lin), max3(i_lin))));
    max_lin = min(cross_limit, peak * 1.25 + 0.25);
#else
    max_lin = max(max_lin, max(max(max3(a_lin), max3(c_lin)), max(max3(g_lin), max3(i_lin))));
#endif

    float3 mnRGB = min(min(min(d, e), min(f, b)), h);
    float3 mnRGB2 = min(mnRGB, min(min(a, c), min(g, i)));
    mnRGB += mnRGB2;

    float3 mxRGB = max(max(max(d, e), max(f, b)), h);
    float3 mxRGB2 = max(mxRGB, max(max(a, c), max(g, i)));
    mxRGB += mxRGB2;

    float3 rcpMRGB = rcp(max(mxRGB, 1e-5));
    float3 ampRGB = sqrt(saturate(min(mnRGB, 2.0 - mxRGB) * rcpMRGB));

    // Scale linearly from 0.0 (off) to 1.0 (full official CAS peak -1/5) so
    // low values (0.1..0.3) are genuinely subtle instead of jumping straight
    // to -1/8.
    float3 wRGB = ampRGB * (-0.2 * s);
    float3 rcpWeightRGB = rcp(1.0 + 4.0 * wRGB);
    float3 outRGB = (b * wRGB + d * wRGB + f * wRGB + h * wRGB + e) * rcpWeightRGB;
#else
    // AMD FidelityFX RCAS (Robust Contrast Adaptive Sharpening) with single-
    // pixel denoise damping and analytical anti-ringing lobe bounds.
    float bL = fast_luma(b);
    float dL = fast_luma(d);
    float eL = fast_luma(e);
    float fL = fast_luma(f);
    float hL = fast_luma(h);

    float nz = 0.25 * (bL + dL + fL + hL) - eL;
    float maxL = max(max(max(bL, dL), max(fL, hL)), eL);
    float minL = min(min(min(bL, dL), min(fL, hL)), eL);
    nz = saturate(abs(nz) * rcp(max(maxL - minL, 1e-5)));
    nz = -0.5 * nz + 1.0;

    float3 mn4 = min(min(b, d), min(f, h));
    float3 mx4 = max(max(b, d), max(f, h));

    float3 hitMin = min(mn4, e) * rcp(max(4.0 * mx4, 1e-5));
    float3 hitMax = (1.0 - max(mx4, e)) * rcp(min(4.0 * mn4 - 4.0, -1e-5));
    float3 lobeRGB = max(-hitMin, hitMax);

    // RCAS limit: 0.25 - 1/16 = 0.1875.
    float lobe = max(-0.1875, min(max3(lobeRGB), 0.0)) * s * nz;
    float3 outRGB = (lobe * (b + d + f + h) + e) * rcp(4.0 * lobe + 1.0);
#endif

    g_dst[pos] = float4(from_work(outRGB, max_lin), center.a);
}
"#;

/// The HLSL compute shader source for `mode` (RCAS, CAS, or NIS) and `hdr`
/// (linear HDR or perceptual SDR/PQ).
fn source(mode: Mode, hdr: bool) -> String {
    if mode == Mode::Nis {
        return nis_source(hdr);
    }
    format!(
        "#define SHARPEN_HDR {}\n#define SHARPEN_CAS {}\n{SHADER_BODY}",
        u8::from(hdr),
        u8::from(mode == Mode::Cas),
    )
}

/// What the pass records with: the heap of its views, the root signature,
/// lazy NIS root signature, pipelines for `(RCAS|CAS|NIS) x (SDR/PQ|LinearHDR)`,
/// our DLSS scratch target, and our present-time TAAU output target.
struct Pass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    ring: Mutex<RingState<PAIRS>>,
    present_pins: Mutex<std::collections::VecDeque<std::sync::Arc<()>>>,
    root: ID3D12RootSignature,
    nis_root: OnceLock<windows::core::Result<ID3D12RootSignature>>,
    pipelines: [OnceLock<Option<ID3D12PipelineState>>; 6],
    copy: Mutex<Option<(ID3D12Resource, Mode)>>,
    present_out: Mutex<Option<(ID3D12Resource, Mode)>>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn pass(device: &ID3D12Device) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        Pass::new(device)
            .map_err(|e| {
                for mode in [Mode::Rcas, Mode::Cas, Mode::Nis] {
                    give_up(mode, format!("its heap or root signature ({e})"));
                }
            })
            .ok()
    })
    .as_ref()
}

impl Pass {
    fn signature(nis: bool) -> windows::core::Result<Vec<u8>> {
        let range = |kind, at| D3D12_DESCRIPTOR_RANGE {
            RangeType: kind,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: at,
        };
        // t0, then u0.
        let ranges = [range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0), range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1)];
        let params = [
            crate::host::root_param_constants(0, if nis { NIS_CONSTANTS } else { CONSTANTS }),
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
        ];
        // s0: NIS's `samplerLinearClamp`.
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
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: u32::from(nis),
            pStaticSamplers: if nis { &sampler } else { std::ptr::null() },
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        // SAFETY: the description points at live parameters, ranges, and static sampler;
        // the blob's bytes are copied before the blob is dropped.
        unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
            let blob = blob.ok_or_else(windows::core::Error::empty)?;
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            Ok(bytes.to_vec())
        }
    }

    fn new(device: &ID3D12Device) -> windows::core::Result<Pass> {
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let bytes = Self::signature(false)?;
        // SAFETY: serialized signature bytes are live; plain heap creation.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &bytes)?;
            let views: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: VIEWS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
            Ok(Pass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: device.GetDescriptorHandleIncrementSize(kind),
                views,
                ring: Mutex::new(RingState::new()),
                present_pins: Mutex::new(std::collections::VecDeque::with_capacity(8)),
                root,
                nis_root: OnceLock::new(),
                pipelines: [const { OnceLock::new() }; 6],
                copy: Mutex::new(None),
                present_out: Mutex::new(None),
            })
        }
    }

    /// The pipeline for `(mode, linear_hdr)`.
    fn pipeline(&self, device: &ID3D12Device, mode: Mode, hdr: bool) -> Option<&ID3D12PipelineState> {
        self.pipelines[mode.index(hdr)]
            .get_or_init(|| {
                let made = self.make(device, mode, hdr);
                made.map_err(|e| give_up(mode, format!("{} pipeline, HDR {hdr} ({e})", mode.label()))).ok()
            })
            .as_ref()
    }

    fn make(&self, device: &ID3D12Device, mode: Mode, hdr: bool) -> windows::core::Result<ID3D12PipelineState> {
        use windows::core::s;
        let code = crate::host::compile(&source(mode, hdr), s!("main"), s!("cs_5_1"))?;
        let root = if mode == Mode::Nis {
            self.nis_root
                .get_or_init(|| {
                    let bytes = Self::signature(true)?;
                    // SAFETY: the serialized NIS root signature bytes are live through creation.
                    unsafe { device.CreateRootSignature(0, &bytes) }
                })
                .as_ref()
                .map_err(Clone::clone)?
        } else {
            &self.root
        };
        // SAFETY: the description points at the live code and root signature.
        unsafe {
            device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })
        }
    }

    /// Our UAV output texture for present-time sharpening (native TAAU, zero extra input copy).
    fn present_out(
        &self,
        device: &ID3D12Device,
        width: u64,
        height: u32,
        format: DXGI_FORMAT,
        mode: Mode,
        color: ColorMode,
    ) -> Option<ID3D12Resource> {
        let mut slot = self.present_out.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((c, checked)) = slot.as_mut() {
            // SAFETY: a live resource.
            let d = unsafe { c.GetDesc() };
            if (d.Width, d.Height, d.Format) == (width, height, format) {
                if *checked != mode && !usable(device, format, mode) {
                    give_up(mode, format!("the present picture's format {} is unsupported by {}", format.0, mode.label()));
                    return None;
                }
                *checked = mode;
                return Some(c.clone());
            }
        }
        if !usable(device, format, mode) {
            give_up(mode, format!("the present picture's format {} cannot be read and stored by shaders on this host", format.0));
            return None;
        }
        let made_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: width,
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain texture creation in COMMON state.
        let result = unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &made_desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut made,
            )
        };
        let made = match (result, made) {
            (Ok(()), Some(t)) => t,
            (result, _) => {
                give_up(mode, format!("a sharpen output texture ({width}x{height}, format {}: {result:?})", format.0));
                return None;
            }
        };
        crate::residency::set_resource(device, &made, crate::residency::Priority::Critical);
        crate::hostmem::committed(crate::hostmem::Pool::Sharpen, &heap, &made);
        MADE.fetch_add(1, Relaxed);
        tracing::info!(
            size = format_args!("{width}x{height}"),
            format = format.0,
            mode = color.label(),
            strength = strength(),
            "sharpening: {} on the title's picture (native TAAU); output texture made",
            mode.label()
        );
        *slot = Some((made.clone(), mode));
        Some(made)
    }

    /// Our scratch UAV texture matching `desc`'s size and format for zero-copy DLSS output.
    fn copy(&self, device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC, mode: Mode, hdr: bool) -> Option<ID3D12Resource> {
        let mut copy = self.copy.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((c, checked)) = copy.as_mut() {
            // SAFETY: a live resource.
            let d = unsafe { c.GetDesc() };
            if (d.Width, d.Height, d.Format) == (desc.Width, desc.Height, desc.Format) {
                if *checked != mode && !usable(device, desc.Format, mode) {
                    give_up(mode, format!("the output's format {} is unsupported by {}", desc.Format.0, mode.label()));
                    return None;
                }
                *checked = mode;
                return Some(c.clone());
            }
        }
        if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.DepthOrArraySize != 1 || desc.SampleDesc.Count != 1 {
            give_up(mode, format!("the output is no plain 2D texture ({desc:?})"));
            return None;
        }
        if !usable(device, desc.Format, mode) {
            give_up(mode, format!("the output's format {} cannot be read and stored by shaders on this host", desc.Format.0));
            return None;
        }
        let made_desc = D3D12_RESOURCE_DESC {
            MipLevels: 1,
            Alignment: 0,
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..*desc
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a texture; starts in UAV layout so DLSS can
        // write directly into it before RCAS/CAS/NIS sharpens into the title's output.
        let result = unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &made_desc,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                None,
                &mut made,
            )
        };
        let made = match (result, made) {
            (Ok(()), Some(t)) => t,
            (result, _) => {
                give_up(mode, format!("a scratch target ({}x{}, format {}: {result:?})", desc.Width, desc.Height, desc.Format.0));
                return None;
            }
        };
        crate::residency::set_resource(device, &made, crate::residency::Priority::Critical);
        crate::hostmem::committed(crate::hostmem::Pool::Sharpen, &heap, &made);
        MADE.fetch_add(1, Relaxed);
        tracing::info!(
            size = format_args!("{}x{}", desc.Width, desc.Height),
            format = desc.Format.0,
            filter = mode.label(),
            space = if hdr { "linear HDR" } else { "SDR" },
            strength = strength(),
            "sharpening: {} on DLSS's picture; scratch target made",
            mode.label(),
        );
        *copy = Some((made.clone(), mode));
        Some(made)
    }
}

/// Whether shaders on the host can sample (NIS) or load (RCAS/CAS) from `format`
/// and store to it through a typed unordered access view.
fn usable(device: &ID3D12Device, format: DXGI_FORMAT, mode: Mode) -> bool {
    let read = if mode == Mode::Nis {
        D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE
    } else {
        D3D12_FORMAT_SUPPORT1_SHADER_LOAD
    };
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: format, ..Default::default() };
    // SAFETY: a plain query into a struct of its size.
    let asked = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, (&raw mut support).cast(), size_of_val(&support) as u32)
    };
    asked.is_ok()
        && support.Support1.0 & read.0 != 0
        && support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
        && support.Support2.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0 != 0
}

/// Whether the sharpener can read and write `format` on this host (`crate::gametaa`).
pub(crate) fn sharpens(format: DXGI_FORMAT) -> bool {
    crate::host::host().is_some_and(|host| usable(&host.device, format, mode()))
}

/// In-place RCAS/CAS sharpening of a UAV texture (`output`, optionally typed
/// with `format` when `output` is typeless) via copy-to-scratch + [`record_from`],
/// used by `crate::gametaa` for the game's native TAA output.
pub(crate) fn record_as(
    list: &HostList,
    state: &mut crate::draw::State,
    output: *mut c_void,
    hdr: bool,
    format: Option<DXGI_FORMAT>,
) {
    let strength = strength();
    let mode = mode();
    if strength <= 0.0 || GIVEN_UP[mode as usize].get().is_some() {
        return;
    }
    crate::barriers::loom_work(list);
    // SAFETY: live host texture borrowed for this call.
    let Some(out_tex) = (unsafe { ID3D12Resource::from_raw_borrowed(&output) }) else { return };
    let Some(host) = crate::host::host() else { return };
    let Some(pass) = pass(&host.device) else { return };
    let Some(pipeline) = pass.pipeline(&host.device, mode, hdr) else { return };
    // SAFETY: live resource.
    let mut desc = unsafe { out_tex.GetDesc() };
    if let Some(fmt) = format {
        desc.Format = fmt;
    }
    let (width, height) = (desc.Width as u32, desc.Height);
    let params = Params { width, height, strength, _pad: 0 };
    let config;
    let nis = if mode == Mode::Nis {
        let Some(Ok(root)) = pass.nis_root.get() else {
            give_up(mode, "NIS root signature unavailable at dispatch".to_owned());
            return;
        };
        config = nis_config(strength, width, height, hdr);
        Some((root, &config))
    } else {
        None
    };
    let Some((slot, token)) = take_views(&pass.ring) else {
        RING_FULL.fetch_add(1, Relaxed);
        return;
    };
    let Some(copy) = pass.copy(&host.device, &desc, mode, hdr) else { return };
    let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pass.cpu + ((slot + at) * pass.step) as usize };
    let read = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: desc.Format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
        },
    };
    let write = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: desc.Format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
    };
    let location = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    let [out_to_src, out_to_uav] =
        crate::barriers::around(out_tex, FIRST, LAYOUT_UNORDERED_ACCESS, crate::barriers::ACCESS_COPY_SOURCE);
    let [copy_to_dst, copy_to_srv] =
        crate::barriers::around(&copy, FIRST, LAYOUT_UNORDERED_ACCESS, crate::barriers::ACCESS_COPY_DEST);
    let [copy_from_uav_to_srv, copy_back_to_uav] =
        crate::barriers::around(&copy, FIRST, LAYOUT_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE);
    crate::cardzones::own(
        list,
        match mode {
            Mode::Rcas => "layer: AMD RCAS sharpening of game TAA picture",
            Mode::Cas => "layer: AMD CAS sharpening of game TAA picture",
            Mode::Nis => "layer: NVIDIA NIS sharpening of game TAA picture",
        },
    );
    let l = &list.list;
    // SAFETY: open list, live output and scratch texture kept on list, static pass objects.
    unsafe {
        host.device.CreateShaderResourceView(&copy, Some(&read), cpu(0));
        crate::shows::wrote(cpu(0), Some(&copy), "as sharpener's view of game TAA scratch copy");
        host.device.CreateUnorderedAccessView(out_tex, None::<&ID3D12Resource>, Some(&write), cpu(1));
        crate::shows::wrote(cpu(1), Some(out_tex), "as sharpener's view of game TAA output");
        crate::barriers::record_textures(l, &[out_to_src, copy_to_dst]);
        l.CopyTextureRegion(&location(&copy), 0, 0, 0, &location(out_tex), None);
        crate::barriers::record_textures(l, &[out_to_uav, copy_to_srv, copy_from_uav_to_srv]);
        l.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        l_dispatch(l, &pass.root, pipeline, &params, nis, pass.gpu + u64::from(slot * pass.step), width, height);
        crate::barriers::record_textures(l, &[copy_back_to_uav]);
    }
    if nis.is_some() {
        note_nis_pass(width, height, hdr, strength);
    }
    list.keep(&copy);
    list.hold(Box::new(token));
    state.after_foreign(list);
    LAST_GAMETAA.store(crate::frame::current().max(1), Relaxed);
    LAST_COLOR_MODE.store(if hdr { ColorMode::LinearHdr } else { ColorMode::Sdr } as u8, Relaxed);
    PASSES.fetch_add(1, Relaxed);
}

/// Records that an upscaler eligible for our post-upscale sharpener (DLSS or XeSS)
/// dispatched in linear HDR or SDR so F10 status reflects the active colour space
/// even when strength is 0 (`51-larp-battlemage c0039a6`).
pub(crate) fn note_dispatch(hdr: bool) {
    LAST_DLSS.store(crate::frame::current().max(1), Relaxed);
    LAST_COLOR_MODE.store(if hdr { ColorMode::LinearHdr } else { ColorMode::Sdr } as u8, Relaxed);
}

/// Prepares our scratch UAV texture for DLSS to write directly into when
/// sharpening is active, avoiding a full-frame `CopyTextureRegion` and barriers
/// on the title's output texture. Returns the scratch texture paired with the
/// captured strength and filter mode so [`record_from`] always runs with the
/// exact pipeline validated here.
pub(crate) fn prepare_dlss_target(output: *mut c_void, hdr: bool) -> Option<(ID3D12Resource, f32, Mode)> {
    note_dispatch(hdr);
    let strength = strength();
    let mode = mode();
    if strength <= 0.0
        || GIVEN_UP[mode as usize].get().is_some()
        || LAST_GAMETAA.load(Relaxed) == crate::frame::current().max(1)
    {
        return None;
    }
    // SAFETY: the host texture of the title's output, alive through this call.
    let output = unsafe { ID3D12Resource::from_raw_borrowed(&output) }?;
    let host = crate::host::host()?;
    let pass = pass(&host.device)?;
    let _pipeline = pass.pipeline(&host.device, mode, hdr)?;
    // SAFETY: a live resource.
    let desc = unsafe { output.GetDesc() };
    pass.copy(&host.device, &desc, mode, hdr).map(|src| (src, strength, mode))
}

/// Runs RCAS or CAS sharpening reading directly from `src` (which DLSS just
/// wrote in `LAYOUT_UNORDERED_ACCESS`) and writing into the title's `output`
/// (already in `LAYOUT_UNORDERED_ACCESS`), with zero full-frame copy.
pub(crate) fn record_from(
    list: &HostList,
    state: &mut crate::draw::State,
    src: &ID3D12Resource,
    output: *mut c_void,
    hdr: bool,
    strength: f32,
    mode: Mode,
) {
    if GIVEN_UP[mode as usize].get().is_some() {
        return;
    }
    crate::barriers::loom_work(list);
    // SAFETY: the host texture of the title's output, alive through this call.
    let Some(output) = (unsafe { ID3D12Resource::from_raw_borrowed(&output) }) else { return };
    let Some(host) = crate::host::host() else { return };
    let Some(pass) = pass(&host.device) else { return };
    let Some(pipeline) = pass.pipeline(&host.device, mode, hdr) else { return };
    // SAFETY: a live resource.
    let desc = unsafe { output.GetDesc() };
    let (width, height) = (desc.Width as u32, desc.Height);
    let params = Params { width, height, strength, _pad: 0 };
    let config;
    let nis = if mode == Mode::Nis {
        let Some(Ok(root)) = pass.nis_root.get() else {
            give_up(mode, "NIS root signature unavailable at dispatch".to_owned());
            return;
        };
        config = nis_config(strength, width, height, hdr);
        Some((root, &config))
    } else {
        None
    };
    let Some((slot, token)) = take_views(&pass.ring) else {
        RING_FULL.fetch_add(1, Relaxed);
        return;
    };
    let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pass.cpu + ((slot + at) * pass.step) as usize };
    let read = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: desc.Format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
        },
    };
    let write = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: desc.Format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
    };
    let [src_to_srv, src_to_uav] = crate::barriers::around(src, FIRST, LAYOUT_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE);
    let zone_name = match mode {
        Mode::Rcas => "layer: AMD RCAS sharpening of DLSS's picture",
        Mode::Cas => "layer: AMD CAS sharpening of DLSS's picture",
        Mode::Nis => "layer: NVIDIA NIS sharpening of DLSS's picture",
    };
    crate::cardzones::own(list, zone_name);
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("{} sharpening (ours): zero-copy sharpen from DLSS scratch into output", mode.label()));
    let l = &list.list;
    // SAFETY: an open list; slots of our heap; `src` kept alive on the list and
    // `output` live; our heap, root signature and pipeline live for the process.
    unsafe {
        host.device.CreateShaderResourceView(src, Some(&read), cpu(0));
        crate::shows::wrote(cpu(0), Some(src), "as sharpener's view of DLSS's direct scratch output");
        host.device.CreateUnorderedAccessView(output, None::<&ID3D12Resource>, Some(&write), cpu(1));
        crate::shows::wrote(cpu(1), Some(output), "as sharpener's view of the upscaled picture");
        crate::barriers::record_textures(l, &[src_to_srv]);
        l.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        l_dispatch(l, &pass.root, pipeline, &params, nis, pass.gpu + u64::from(slot * pass.step), width, height);
        crate::barriers::record_textures(l, &[src_to_uav]);
    }
    if nis.is_some() {
        note_nis_pass(width, height, hdr, strength);
    }
    list.keep(src);
    list.hold(Box::new(token));
    state.after_foreign(list);
    PASSES.fetch_add(1, Relaxed);
}

/// Present-time sharpening for the title's own TAAU (`upscaler = off`): reads
/// `source` directly as SRV (`NON_PIXEL_SHADER_RESOURCE`, zero extra input copy),
/// dispatches HDR-safe AMD RCAS/CAS into a sharpen-owned UAV texture, and
/// transitions the output to [`PRESENT_OUT_AFTER`] so `CopyResource` or `planes`
/// can consume it before HUD compositing. Caller must hold the returned texture
/// on the command list and transition it back to `COMMON` before closing.
pub(crate) fn record_present(
    host: &crate::host::Host,
    list: &ID3D12GraphicsCommandList,
    source: &ID3D12Resource,
    format: DXGI_FORMAT,
    color: ColorMode,
) -> Option<ID3D12Resource> {
    let strength = strength();
    let mode = mode();
    if strength <= 0.0
        || GIVEN_UP[mode as usize].get().is_some()
        || LAST_GAMETAA.load(Relaxed) == crate::frame::current().max(1)
    {
        return None;
    }
    // SAFETY: live resource.
    let desc = unsafe { source.GetDesc() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.DepthOrArraySize != 1 || desc.SampleDesc.Count != 1 {
        return None;
    }
    let pass = pass(&host.device)?;
    let hdr = color.is_linear_hdr();
    let pipeline = pass.pipeline(&host.device, mode, hdr)?;
    let (width, height) = (desc.Width as u32, desc.Height);
    let params = Params { width, height, strength, _pad: 0 };
    let config;
    let nis = if mode == Mode::Nis {
        let Some(Ok(root)) = pass.nis_root.get() else {
            give_up(mode, "NIS root signature unavailable at dispatch".to_owned());
            return None;
        };
        config = nis_config(strength, width, height, hdr);
        Some((root, &config))
    } else {
        None
    };
    let Some((slot, token)) = take_views(&pass.ring) else {
        RING_FULL.fetch_add(1, Relaxed);
        return None;
    };
    let out = pass.present_out(&host.device, desc.Width, desc.Height, format, mode, color)?;
    let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pass.cpu + ((slot + at) * pass.step) as usize };
    let read = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
        },
    };
    let write = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
    };
    // SAFETY: open present list; source already in SHADER_RESOURCE; `out` rests in COMMON.
    unsafe {
        host.device.CreateShaderResourceView(source, Some(&read), cpu(0));
        crate::shows::wrote(cpu(0), Some(source), "as the sharpener's view of the present picture");
        host.device.CreateUnorderedAccessView(&out, None::<&ID3D12Resource>, Some(&write), cpu(1));
        crate::shows::wrote(cpu(1), Some(&out), "as the sharpener's present output");
        crate::barriers::record_state_transitions(
            list,
            &[(&out, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)],
        );
        list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        l_dispatch(list, &pass.root, pipeline, &params, nis, pass.gpu + u64::from(slot * pass.step), width, height);
        crate::barriers::record_state_transitions(
            list,
            &[(&out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, PRESENT_OUT_AFTER)],
        );
    }
    {
        let mut pins = pass.present_pins.lock().unwrap_or_else(|e| e.into_inner());
        if pins.len() >= 8 {
            pins.pop_front();
        }
        pins.push_back(token);
    }
    if nis.is_some() {
        note_nis_pass(width, height, hdr, strength);
    }
    LAST_PRESENT.store(crate::frame::current().max(1), Relaxed);
    LAST_COLOR_MODE.store(color as u8, Relaxed);
    PASSES.fetch_add(1, Relaxed);
    Some(out)
}

#[allow(clippy::too_many_arguments)]
unsafe fn l_dispatch(
    list: &ID3D12GraphicsCommandList,
    default_root: &ID3D12RootSignature,
    pipeline: &ID3D12PipelineState,
    params: &Params,
    nis: Option<(&ID3D12RootSignature, &NisConfig)>,
    gpu_table: u64,
    width: u32,
    height: u32,
) {
    let (root, constants, data, block) = if let Some((root, config)) = nis {
        (root, NIS_CONSTANTS, std::ptr::from_ref(config).cast(), NIS_BLOCK)
    } else {
        (default_root, CONSTANTS, std::ptr::from_ref(params).cast(), GROUP_DIM)
    };
    // SAFETY: caller holds an open list with valid root signature, pipeline, and descriptor table.
    unsafe {
        list.SetComputeRootSignature(root);
        list.SetPipelineState(pipeline);
        list.SetComputeRoot32BitConstants(0, constants, data, 0);
        list.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu_table });
        list.Dispatch(width.div_ceil(block), height.div_ceil(block), 1);
    }
}

/// For the settings menu: which sharpener runs, or why none.
pub fn status() -> String {
    let color = match LAST_COLOR_MODE.load(Relaxed) {
        1 => ColorMode::LinearHdr,
        2 => ColorMode::PqHdr,
        _ => ColorMode::Sdr,
    };
    let active_mode = mode();
    status_for(
        strength(),
        active_mode,
        GIVEN_UP[active_mode as usize].get().map(String::as_str),
        crate::dlss::upscaler(),
        LAST_DLSS.load(Relaxed) != 0,
        LAST_PRESENT.load(Relaxed) != 0,
        color,
    )
}

fn status_for(
    strength: f32,
    mode_kind: Mode,
    given_up: Option<&str>,
    upscaler: u32,
    ran_upscaler: bool,
    ran_present: bool,
    color: ColorMode,
) -> String {
    if !strength.is_finite() || strength <= 0.0 {
        return larp_core::i18n::text("status.sharpen_off").to_owned();
    }
    if let Some(why) = given_up {
        return format!("{} failed: {why}.", mode_kind.label());
    }
    match upscaler {
        crate::dlss::DLSS | crate::dlss::DLSS_RR if ran_upscaler => {
            format!("{} on DLSS's picture ({}).", mode_kind.label(), color.label())
        }
        crate::dlss::DLSS | crate::dlss::DLSS_RR => format!("{} on DLSS's picture.", mode_kind.label()),
        crate::dlss::XESS if ran_upscaler => {
            format!("{} on XeSS's picture ({}).", mode_kind.label(), color.label())
        }
        crate::dlss::XESS => format!("{} on XeSS's picture.", mode_kind.label()),
        crate::dlss::FSR | crate::dlss::DITTO => larp_core::i18n::text("status.sharpen_fsr").to_owned(),
        _ => {
            if ran_present {
                format!("{} on the title's picture ({}).", mode_kind.label(), color.label())
            } else {
                format!("{} on the title's picture (before HUD).", mode_kind.label())
            }
        }
    }
}

/// The report's line (diagnostics builds), once DLSS has evaluated.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    let nis = NIS_PASSES.swap(0, Relaxed);
    if LAST_DLSS.load(Relaxed) == 0 && nis == 0 {
        return;
    }
    let active_mode = mode();
    tracing::debug!(
        "  sharpening ({}) per frame: {:.2} passes (nis {:.2}); strength {:.2}; since the start {} scratch targets \
         made{}",
        active_mode.label(),
        PASSES.swap(0, Relaxed) as f64 / frames,
        nis as f64 / frames,
        strength(),
        MADE.load(Relaxed),
        GIVEN_UP[active_mode as usize].get().map_or(String::new(), |why| format!("; given up: {why}")),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retained_recording_keeps_its_view_pair_across_many_short_recordings() {
        let ring = Mutex::new(RingState::new());
        let (first, retained) = take_views(&ring).expect("a pair");
        assert_eq!(first, 0);
        for _ in 0..4 * PAIRS {
            let (next, _short) = take_views(&ring).expect("another pair");
            assert_ne!(next, first);
            assert!(next % 2 == 0 && next + 1 < VIEWS);
        }
        drop(retained);
        let all: Vec<_> = (0..PAIRS).map(|_| take_views(&ring).unwrap()).collect();
        assert!(all.iter().any(|(slot, _)| *slot == first));
        assert!(take_views(&ring).is_none());
    }

    #[test]
    fn exhausted_pairs_are_reused_only_when_the_corresponding_recording_is_reset() {
        let ring = Mutex::new(RingState::new());
        let mut held: Vec<_> = (0..PAIRS).map(|_| take_views(&ring).unwrap()).collect();
        assert_eq!(
            held.iter().map(|(slot, _)| *slot).collect::<Vec<_>>(),
            (0..VIEWS).step_by(2).collect::<Vec<_>>()
        );
        assert!(take_views(&ring).is_none());
        let (index, token) = held.remove(7);
        drop(token);
        let (again, _live) = take_views(&ring).unwrap();
        assert_eq!(again, index);
        assert!(take_views(&ring).is_none());
    }

    #[test]
    fn hdr_cas_shader_uses_five_tap_cross_limit() {
        let src = source(Mode::Cas, true);
        assert!(src.contains("float cross_limit = max_lin * (5.0 / 3.0);"));
        assert!(src.contains("max_lin = min(cross_limit, peak * 1.25 + 0.25);"));
        assert!(src.contains("m = min(min(m, max_linear), 32767.0);"));
        assert!(!src.contains("isfinite("));
    }

    #[test]
    fn all_rcas_cas_and_nis_shader_variants_compile_cleanly() {
        use windows::core::s;
        for filter in [Mode::Rcas, Mode::Cas, Mode::Nis] {
            for hdr in [false, true] {
                let hlsl = source(filter, hdr);
                assert!(!hlsl.contains("isfinite("), "{} (hdr={hdr}) must not contain isfinite()", filter.label());
                let bytecode = crate::host::compile(&hlsl, s!("main"), s!("cs_5_1"))
                    .unwrap_or_else(|e| panic!("{} (hdr={hdr}) failed to compile: {e}", filter.label()));
                assert!(bytecode.len() > 64, "{} (hdr={hdr}) bytecode unexpectedly tiny", filter.label());
            }
        }
    }

    #[test]
    fn nis_uses_bitwise_finite_check_and_full_viewport_config() {
        assert!(!NIS_MAIN.contains("isfinite("));
        assert!(!NIS_SCALER.contains("isfinite("));
        assert!(NIS_SCALER.contains("(asuint(y) & 0x7F800000u) != 0x7F800000u"));
        for hdr in [false, true] {
            let cfg = nis_config(0.5, 1919, 1079, hdr);
            assert_eq!(cfg.input_viewport, [0, 0, 1919, 1079]);
            assert_eq!(cfg.input_viewport, cfg.output_viewport);
            assert_eq!(cfg.scale, [1.0, 1.0]);
            assert_eq!(cfg.src_norm, [1.0 / 1919.0, 1.0 / 1079.0]);
            assert_eq!(cfg.src_norm, cfg.dst_norm);
            assert_eq!(cfg.detect_thres, if hdr { 32.0 / 1024.0 } else { 64.0 / 1024.0 });
            assert_eq!(cfg.sharp_strength_min, 0.4);
            assert!(nis_config(1.0, 1, 1, hdr).sharp_strength_min > cfg.sharp_strength_min);
            let hlsl = source(Mode::Nis, hdr);
            assert!(hlsl.starts_with("#define NIS_SCALER 0\n#define NIS_VIEWPORT_SUPPORT 1\n"));
            assert!(hlsl.contains(&format!("#define NIS_HDR_MODE {}\n", u8::from(hdr))));
            assert!(hlsl.contains(&format!("#define NIS_CLAMP_OUTPUT {}\n", u8::from(!hdr))));
            assert!(hlsl.contains("return sqrt(safeY) * kHDRCompressionFactor;"));
            assert!(hlsl.contains("return safeY;"));
        }
    }

    #[test]
    fn default_and_nis_root_layouts_are_distinct() {
        for nis in [false, true] {
            let bytes = Pass::signature(nis).unwrap();
            let mut raw = std::ptr::null_mut();
            // SAFETY: deserialize our live blob; the deserializer owns all inspected pointers.
            unsafe {
                D3D12CreateRootSignatureDeserializer(
                    bytes.as_ptr().cast(),
                    bytes.len(),
                    &ID3D12RootSignatureDeserializer::IID,
                    &mut raw,
                )
                .unwrap();
                let signature = ID3D12RootSignatureDeserializer::from_raw(raw);
                let desc = &*signature.GetRootSignatureDesc();
                assert_eq!(desc.NumParameters, 2);
                let constants = &*desc.pParameters;
                assert_eq!(constants.ParameterType, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS);
                assert_eq!(constants.Anonymous.Constants.ShaderRegister, 0);
                assert_eq!(constants.Anonymous.Constants.Num32BitValues, if nis { 28 } else { 4 });
                assert_eq!(desc.NumStaticSamplers, u32::from(nis));
                if nis {
                    let s = &*desc.pStaticSamplers;
                    assert_eq!(s.Filter, D3D12_FILTER_MIN_MAG_MIP_LINEAR);
                    assert_eq!(s.AddressU, D3D12_TEXTURE_ADDRESS_MODE_CLAMP);
                    assert_eq!(s.ShaderRegister, 0);
                }
            }
        }
    }

    #[test]
    fn mode_and_strength_round_trip_and_clamp() {
        assert_eq!(parse_mode(None), (Mode::Rcas, true));
        assert_eq!(parse_mode(Some("")), (Mode::Rcas, true));
        assert_eq!(parse_mode(Some("rcas")), (Mode::Rcas, true));
        assert_eq!(parse_mode(Some(" CAS ")), (Mode::Cas, true));
        assert_eq!(parse_mode(Some("nis")), (Mode::Nis, true));
        assert_eq!(parse_mode(Some(" NIS ")), (Mode::Nis, true));
        assert_eq!(parse_mode(Some("2")), (Mode::Nis, true));
        assert_eq!(parse_mode(Some("unknown")), (Mode::Rcas, false));
        assert_eq!(Mode::from_u32(0), Mode::Rcas);
        assert_eq!(Mode::from_u32(1), Mode::Cas);
        assert_eq!(Mode::from_u32(2), Mode::Nis);
        assert_eq!(Mode::from_u32(99), Mode::Rcas);
        assert_eq!(Mode::Rcas.index(false), 0);
        assert_eq!(Mode::Rcas.index(true), 1);
        assert_eq!(Mode::Cas.index(false), 2);
        assert_eq!(Mode::Cas.index(true), 3);
        assert_eq!(Mode::Nis.index(false), 4);
        assert_eq!(Mode::Nis.index(true), 5);

        ask(0.35);
        assert!((strength() - 0.35).abs() < 1e-6);
        ask(2.0);
        assert_eq!(strength(), 1.0);
        ask(-1.0);
        assert_eq!(strength(), 0.0);
        ask(f64::NAN);
        assert_eq!(strength(), 0.0);

        ask_mode(1);
        assert_eq!(mode(), Mode::Cas);
        ask_mode(2);
        assert_eq!(mode(), Mode::Nis);
        ask_mode(0);
        assert_eq!(mode(), Mode::Rcas);
    }

    #[test]
    fn sharpen_status_reports_xess_and_dlss_live() {
        assert_eq!(
            status_for(0.5, Mode::Rcas, None, crate::dlss::XESS, true, false, ColorMode::LinearHdr),
            "AMD RCAS on XeSS's picture (linear HDR)."
        );
        assert_eq!(
            status_for(0.3, Mode::Cas, None, crate::dlss::XESS, false, false, ColorMode::Sdr),
            "AMD CAS on XeSS's picture."
        );
        assert_eq!(
            status_for(0.5, Mode::Rcas, Some("err"), crate::dlss::XESS, true, false, ColorMode::Sdr),
            "AMD RCAS failed: err."
        );
        assert_eq!(
            status_for(f32::NAN, Mode::Rcas, None, crate::dlss::XESS, true, false, ColorMode::Sdr),
            larp_core::i18n::text("status.sharpen_off")
        );
    }
}
