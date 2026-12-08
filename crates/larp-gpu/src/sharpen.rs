//! Sharpening of the upscaled picture, one strength for whichever upscaler
//! answers the title's (the layer's settings, [`ask`]): FSR sharpens with
//! its own RCAS, given the strength in its dispatch (`crate::fsr`); DLSS
//! has no sharpening of its own, so a pass of ours runs on DLSS's output, in
//! the title's list where the dispatch stands: NVIDIA Image Scaling in its
//! sharpen-only mode, or with `LARP_SHARPEN_MODE=cas` AMD FidelityFX CAS in
//! its sharpen-only mode ([`Mode`]), at the same strength. With the title's
//! own upscaler nothing is sharpened.
//!
//! The title sharpens neither: its FidelityFX dispatch asks for none (the
//! FSR object's sharpness, 0 from its constructor), and its own sharpening
//! pass runs only below upscaler mode 2, so never with TAA2 (6) or
//! FidelityFX (7). Off
//! by default, as on the console.
//!
//! # The pass ([`record`])
//!
//! NVIDIA's sources (Image Scaling SDK 1.0.3, MIT: `nis/LICENSE.txt`),
//! unchanged, `NVSharpen` with the options NVIDIA's `NISOptimizer` gives
//! sharpening alone on its own cards (DLSS runs on no other), compiled by
//! `D3DCompile` at the first pass (`crate::host::compile`, cs_5_1; NIS's
//! HLSL 5 path takes both compilers it may be, Microsoft's and Wine's
//! vkd3d-shader). NIS reads one texture and writes another; DLSS wrote the
//! title's output, so the output's first subresource is copied into a
//! texture of ours (made for its size and format, again when they change)
//! and NIS writes from that back into the output. The output stands in the
//! unordered access layout the title hands it in (`crate::dlss` `output`):
//! it is taken to the copy's layout and back around the copy, and NIS
//! writes it there. Our texture rests in the common layout, which holds
//! the shader's read, and is taken to the copy's layout and back around
//! the copy; those barriers order the copy after the previous pass's read
//! and before this one's. Root
//! signature, pipeline and the shader-visible heap of the two views are
//! ours; the title's next draw or dispatch sets its own again
//! (`crate::draw::State::after_foreign`, as after NGX).
//!
//! The mode follows the context's FFX_HDR. With it the upscaler's output
//! is linear and scene-referred (the title's tone mapping comes after it):
//! NIS's linear HDR mode, which sharpens the square root of the luminance
//! and scales the colour by the change, never below 0, and with no clamp
//! (its clamp, at 12.5, would cut the highlights the tone mapping has yet
//! to compress). Without it the input is in [0, 1], as FSR takes it: the
//! SDR mode, which adds the change to each channel, clamped to [0, 1].
//! Not known: where the title's unexposed values lie against the scale
//! NIS's linear mode is tuned for (1.0 is 80 nits, 12.5 is 1000); its edge
//! threshold and its luminance ramp are absolute, its correction relative.
//!
//! # CAS (`LARP_SHARPEN_MODE=cas`)
//!
//! AMD's sources (FidelityFX CAS 1.20190610, MIT: `cas/LICENSE.txt`),
//! `ffx_a.h` (its CPU-only half float tables cut out) and `ffx_cas.h`, inlined after our load functions
//! ([`cas_source`]), `CasFilter` in its sharpen-only form (the 3x3
//! neighbourhood, no scaling), 32-bit, four pixels of a 16 x 16 tile a
//! thread as AMD's sample runs it. The constants are `CasSetup`'s for an
//! input of the output's size ([`cas_config`]); a load outside the picture
//! takes its edge pixel. The same copy, views, barriers and root signature
//! as NIS's; the sampler goes unused.
//!
//! CAS takes colours in [0, 1]: it weighs the neighbourhood by its distance
//! from 0 and 1, and clamps its result there. Without FFX_HDR that is what
//! DLSS writes. With it (linear, scene-referred, unbounded) each channel is
//! sharpened as `x / (1 + x)`, a tone mapped proxy in [0, 1), and taken back
//! with `y / (1 - y)` (at most 1023, where CAS clamps to 1): a proxy that
//! can be undone keeps the highlights the title's tone mapping has yet to
//! compress, and sharpens dark and mid tones much as in SDR. (NIS's linear
//! mode sharpens the square root of luminance instead; CAS has no such
//! mode, and its per-channel weights want each channel bounded.)
//!
//! A failure (the compiler, the host's objects, a format the host cannot
//! sample or store) is said once and gives the pass up for the run: the
//! picture stays as DLSS made it.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::barriers::{ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, LAYOUT_COMMON, LAYOUT_UNORDERED_ACCESS};
use crate::host::HostList;

/// The strength asked for, 0 (off) to 1, as an `f32`'s bits.
static ASKED: AtomicU32 = AtomicU32::new(0);

/// Asks for a strength, 0 (off) to 1; taken at the next dispatch.
pub fn ask(strength: f64) {
    let s = if strength.is_finite() { strength.clamp(0.0, 1.0) as f32 } else { 0.0 };
    ASKED.store(s.to_bits(), Relaxed);
}

/// The strength asked for, 0 (off) to 1.
pub fn strength() -> f32 {
    f32::from_bits(ASKED.load(Relaxed))
}

/// Which sharpener runs on DLSS's picture (`LARP_SHARPEN_MODE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// NVIDIA Image Scaling's sharpen-only pass (`nis`, the default).
    Nis,
    /// AMD FidelityFX CAS's sharpen-only pass (`cas`).
    Cas,
}

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Mode::Nis => "NVIDIA Image Scaling",
            Mode::Cas => "AMD FidelityFX CAS",
        }
    }
}

/// `LARP_SHARPEN_MODE`'s value: `nis` or `cas`, any case; unset or empty
/// NIS; anything else NIS, and false.
fn parse_mode(text: Option<&str>) -> (Mode, bool) {
    match text.map(str::trim) {
        None | Some("") => (Mode::Nis, true),
        Some(t) if t.eq_ignore_ascii_case("nis") => (Mode::Nis, true),
        Some(t) if t.eq_ignore_ascii_case("cas") => (Mode::Cas, true),
        Some(_) => (Mode::Nis, false),
    }
}

/// The sharpener for DLSS's picture (`LARP_SHARPEN_MODE`, read once).
pub fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let text = std::env::var("LARP_SHARPEN_MODE").ok();
        let (mode, known) = parse_mode(text.as_deref());
        if !known {
            tracing::warn!("LARP_SHARPEN_MODE={}: takes nis or cas; NIS is used", text.unwrap_or_default());
        }
        mode
    })
}

const NIS_MAIN: &str = include_str!("nis/NIS_Main.hlsl");
const NIS_SCALER: &str = include_str!("nis/NIS_Scaler.h");
const FFX_A: &str = include_str!("cas/ffx_a.h");
const FFX_CAS: &str = include_str!("cas/ffx_cas.h");

/// CAS's tile: 16 by 16 pixels to a group of 64 threads (four pixels each).
const CAS_BLOCK: u32 = 16;

/// `NISOptimizer` (`NIS_Config.h`) for sharpening alone on NVIDIA's cards:
/// 32 by 32 pixels to a group of 128 threads.
const BLOCK: u32 = 32;
const THREADS: u32 = 128;

/// Views in our heap, used as a ring: a pass writes two (our texture's
/// shader view, the output's unordered access view), which last until its
/// list has run.
const VIEWS: u32 = 64;

/// The first subresource, as a barrier's range.
const FIRST: [u32; 6] = [0; 6];

/// Transfer/color-space mode for sharpening shaders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum ColorMode {
    /// Gamma / display-referred SDR `[0, 1]` (`NIS_HDR_MODE_NONE = 0`).
    Sdr = 0,
    /// Linear scene-referred / scRGB HDR (`NIS_HDR_MODE_LINEAR = 1`).
    LinearHdr = 1,
    /// HDR10 PQ / BT.2020 `[0, 1]` (`NIS_HDR_MODE_PQ = 2`).
    PqHdr = 2,
}

impl ColorMode {
    fn index(self) -> usize {
        self as usize
    }

    fn label(self) -> &'static str {
        match self {
            ColorMode::Sdr => "SDR",
            ColorMode::LinearHdr => "linear HDR",
            ColorMode::PqHdr => "HDR10 PQ",
        }
    }
}

/// The state a present-time sharpened output rests in while consumed by `CopyResource` / `planes`.
pub(crate) const PRESENT_OUT_AFTER: D3D12_RESOURCE_STATES =
    D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_COPY_SOURCE.0 | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0);

/// Why the pass was given up for the run.
static GIVEN_UP: OnceLock<String> = OnceLock::new();
/// The frame of the last DLSS evaluation ([`record`]; 0: none yet) and its color mode.
static LAST_DLSS: AtomicU64 = AtomicU64::new(0);
/// The frame of the last present-time native-TAAU sharpening pass (`record_present`).
static LAST_PRESENT: AtomicU64 = AtomicU64::new(0);
static LAST_COLOR_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
/// Passes recorded since the last report; copies of the output made since
/// the start.
static PASSES: AtomicU64 = AtomicU64::new(0);
static MADE: AtomicU64 = AtomicU64::new(0);

fn give_up(why: String) {
    if GIVEN_UP.set(why.clone()).is_ok() {
        tracing::warn!("sharpening: {} given up for the run; DLSS's picture is not sharpened: {why}", mode().name());
    }
}

/// `NISConfig` (`NIS_Config.h`), the shader's constants in their order
/// (read by the shader alone, from the bytes).
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct Config {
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

/// The constants' 32-bit values.
const CONSTANTS: u32 = (size_of::<Config>() / 4) as u32;
const _: () = assert!(CONSTANTS == 28);

/// `NVSharpenUpdateConfig` (`NIS_Config.h`) for the whole of a `width` x
/// `height` texture, sharpness `sharpness`, linear HDR or SDR/PQ `[0, 1]`.
fn config(sharpness: f32, width: u32, height: u32, color: ColorMode) -> Config {
    let linear_hdr = color == ColorMode::LinearHdr;
    let slider = sharpness.clamp(0.0, 1.0) - 0.5;
    // Different scales below and above the middle: 0 sharpens nothing, 1
    // not too much.
    let (max_scale, min_scale, limit_scale) = if slider >= 0.0 { (1.25, 1.25, 1.25) } else { (1.75, 1.0, 1.0) };
    let (detect_thres, min_contrast, max_contrast, start_y, end_y) =
        if linear_hdr { (32.0 / 1024.0, 1.5, 5.0, 0.3, 0.5) } else { (64.0 / 1024.0, 2.0, 10.0, 0.45, 0.9) };
    let (strength_min, strength_max, limit_min, limit_max) = if linear_hdr {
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
    let norm = [1.0 / width as f32, 1.0 / height as f32];
    Config {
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

/// The shader's source: NIS's options ahead of its main file, its header
/// in the place the main file includes it.
fn source(color: ColorMode) -> String {
    let clamp = u8::from(color != ColorMode::LinearHdr);
    let options = format!(
        "#define NIS_SCALER 0\n#define NIS_HDR_MODE {}\n#define NIS_CLAMP_OUTPUT {clamp}\n#define NIS_BLOCK_WIDTH {BLOCK}\n\
         #define NIS_BLOCK_HEIGHT {BLOCK}\n#define NIS_THREAD_GROUP_SIZE {THREADS}\n",
        color as u8
    );
    options + &NIS_MAIN.replacen("#include \"NIS_Scaler.h\"", NIS_SCALER, 1)
}

/// `CasSetup` (`ffx_cas.h`) for sharpening alone (an input of the
/// output's size), sharpness `sharpness`, then the picture's last pixel
/// for the loads at its edges: the shader's constants.
fn cas_config(sharpness: f32, width: u32, height: u32) -> [u32; CONSTANTS as usize] {
    let mut c = [0u32; CONSTANTS as usize];
    // const0: the scale (1) and offset (0.5 * 1 - 0.5) of input to output.
    c[0] = 1f32.to_bits();
    c[1] = 1f32.to_bits();
    // const1: the peak, -1 / lerp(8, 5, sharpness); [1] holds it as two
    // halves for the packed path alone, which is not compiled; [2] is 8 x
    // the scale.
    c[4] = (-1.0 / (8.0 - 3.0 * sharpness.clamp(0.0, 1.0))).to_bits();
    c[6] = 8f32.to_bits();
    c[8] = width.saturating_sub(1);
    c[9] = height.saturating_sub(1);
    c
}

/// The CAS shader's source: AMD's headers, inlined, around our loads and
/// our main (module comment), for linear HDR (`hdr`) or SDR.
fn cas_source(hdr: bool) -> String {
    let ours = r#"
cbuffer Constants : register(b0) { uint4 const0; uint4 const1; uint2 last; };
Texture2D<float4> input : register(t0);
RWTexture2D<float4> output : register(u0);
float3 cas_read(int2 p) { return input.Load(int3(clamp(p, int2(0, 0), int2(last)), 0)).rgb; }
#if CAS_HDR
// The tone mapped proxy x / (1 + x), undone by y / (1 - y).
AF3 CasLoad(ASU2 p) { AF3 c = max(cas_read(p), 0.0); return c / (1.0 + c); }
AF3 cas_out(AF3 c) { return c / max(1.0 - c, 1.0 / 1024.0); }
#else
AF3 CasLoad(ASU2 p) { return cas_read(p); }
AF3 cas_out(AF3 c) { return c; }
#endif
void CasInput(inout AF1 r, inout AF1 g, inout AF1 b) {}
"#;
    let main = r#"
void cas_pixel(AU2 p) {
    if (any(p > last)) return;
    AF3 c;
    CasFilter(c.r, c.g, c.b, p, const0, const1, true);
    output[p] = float4(cas_out(c), input.Load(int3(p, 0)).a);
}
[numthreads(64, 1, 1)]
void main(uint3 local : SV_GroupThreadID, uint3 group : SV_GroupID) {
    AU2 p = ARmp8x8(local.x) + AU2(group.x << 4u, group.y << 4u);
    cas_pixel(p);
    p.x += 8u;
    cas_pixel(p);
    p.y += 8u;
    cas_pixel(p);
    p.x -= 8u;
    cas_pixel(p);
}
"#;
    format!("#define A_GPU 1\n#define A_HLSL 1\n#define CAS_HDR {}\n{FFX_A}\n{ours}\n{FFX_CAS}\n{main}", u8::from(hdr))
}

/// What the pass records with: the heap of its views, the root signature,
/// a pipeline for each sharpener and mode (NIS SDR, NIS linear HDR, CAS
/// SDR, CAS HDR; made at its first pass, None if it could not be), and our
/// texture.
struct Pass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
    root: ID3D12RootSignature,
    /// Indexed as `usize::from(mode == Mode::Cas) * 3 + color.index()`.
    pipelines: [OnceLock<Option<ID3D12PipelineState>>; 6],
    copy: Mutex<Option<ID3D12Resource>>,
    present_out: Mutex<Option<ID3D12Resource>>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn pass(device: &ID3D12Device) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| Pass::new(device).map_err(|e| give_up(format!("its heap or root signature ({e})"))).ok())
        .as_ref()
}

impl Pass {
    fn new(device: &ID3D12Device) -> windows::core::Result<Pass> {
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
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
            NumStaticSamplers: 1,
            pStaticSamplers: &sampler,
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        // SAFETY: the description points at the live parameters, ranges and
        // sampler; the blob's bytes are used before it is dropped; plain
        // heap creation and queries.
        unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
            let blob = blob.ok_or_else(windows::core::Error::empty)?;
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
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
                next: AtomicU32::new(0),
                root,
                pipelines: [const { OnceLock::new() }; 6],
                copy: Mutex::new(None),
                present_out: Mutex::new(None),
            })
        }
    }

    /// The pipeline for `mode` and `color` (`Sdr`, `LinearHdr`, or `PqHdr`).
    fn pipeline(&self, device: &ID3D12Device, mode: Mode, color: ColorMode) -> Option<&ID3D12PipelineState> {
        self.pipelines[usize::from(mode == Mode::Cas) * 3 + color.index()]
            .get_or_init(|| {
                let made = self.make(device, mode, color);
                made.map_err(|e| give_up(format!("its pipeline, {:?} ({e})", color))).ok()
            })
            .as_ref()
    }

    fn make(&self, device: &ID3D12Device, mode: Mode, color: ColorMode) -> windows::core::Result<ID3D12PipelineState> {
        use windows::core::s;
        let source = if mode == Mode::Cas {
            // PQ values are already perceptually bounded in [0, 1]; CAS only needs
            // the unbounded tone-mapped proxy for linear scene-referred HDR.
            cas_source(color == ColorMode::LinearHdr)
        } else {
            source(color)
        };
        let code = crate::host::compile(&source, s!("main"), s!("cs_5_1"))?;
        // SAFETY: the description points at the live code and root
        // signature through the call.
        unsafe {
            device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&self.root),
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
        color: ColorMode,
    ) -> Option<ID3D12Resource> {
        let mut slot = self.present_out.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(c) = slot.as_ref() {
            // SAFETY: a live resource.
            let d = unsafe { c.GetDesc() };
            if (d.Width, d.Height, d.Format) == (width, height, format) {
                return Some(c.clone());
            }
        }
        if !usable(device, format) {
            give_up(format!("the present picture's format {} cannot be sampled and stored by shaders on this host", format.0));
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
                give_up(format!("a sharpen output texture ({width}x{height}, format {}: {result:?})", format.0));
                return None;
            }
        };
        crate::hostmem::committed(crate::hostmem::Pool::Sharpen, &heap, &made);
        MADE.fetch_add(1, Relaxed);
        tracing::info!(
            size = format_args!("{width}x{height}"),
            format = format.0,
            mode = color.label(),
            strength = strength(),
            "sharpening: {} on the title's picture (native TAAU); output texture made",
            self::mode().name()
        );
        *slot = Some(made.clone());
        Some(made)
    }

    /// Our texture for an output of `desc`: the one there is if it has the
    /// output's size and format, else a new one in the common layout.
    fn copy(&self, device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC, color: ColorMode) -> Option<ID3D12Resource> {
        let mut copy = self.copy.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(c) = copy.as_ref() {
            // SAFETY: a live resource.
            let d = unsafe { c.GetDesc() };
            if (d.Width, d.Height, d.Format) == (desc.Width, desc.Height, desc.Format) {
                return Some(c.clone());
            }
        }
        if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.DepthOrArraySize != 1 || desc.SampleDesc.Count != 1 {
            give_up(format!("the output is no plain 2D texture ({desc:?})"));
            return None;
        }
        if !usable(device, desc.Format) {
            give_up(format!("the output's format {} cannot be sampled and stored by shaders on this host", desc.Format.0));
            return None;
        }
        let made_desc = D3D12_RESOURCE_DESC {
            MipLevels: 1,
            Alignment: 0,
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..*desc
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a texture; the common state is the
        // common layout.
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
                give_up(format!("a copy of the output ({}x{}, format {}: {result:?})", desc.Width, desc.Height, desc.Format.0));
                return None;
            }
        };
        crate::hostmem::committed(crate::hostmem::Pool::Sharpen, &heap, &made);
        MADE.fetch_add(1, Relaxed);
        tracing::info!(
            size = format_args!("{}x{}", desc.Width, desc.Height),
            format = desc.Format.0,
            mode = color.label(),
            strength = strength(),
            "sharpening: {} on DLSS's picture; a copy of the output made for its size and format",
            self::mode().name()
        );
        *copy = Some(made.clone());
        Some(made)
    }
}

/// Whether shaders on the host can sample `format` and store to it through
/// a typed unordered access view.
fn usable(device: &ID3D12Device, format: DXGI_FORMAT) -> bool {
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: format, ..Default::default() };
    // SAFETY: a plain query into a struct of its size.
    let asked = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, (&raw mut support).cast(), size_of_val(&support) as u32)
    };
    asked.is_ok()
        && support.Support1.0 & D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE.0 != 0
        && support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
        && support.Support2.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0 != 0
}

/// A DLSS evaluation was recorded into `list` (`crate::dlss` `dispatch`),
/// writing `output` (the host texture of the title's output) in linear HDR
/// (`hdr`, the context's FFX_HDR) or not: where a strength is asked, the
/// pass is recorded behind it (module comment), and the title's state is
/// set again by its next draw or dispatch.
pub(crate) fn record(list: &HostList, state: &mut crate::draw::State, output: *mut c_void, hdr: bool) {
    let color = if hdr { ColorMode::LinearHdr } else { ColorMode::Sdr };
    LAST_DLSS.store(crate::frame::current().max(1), Relaxed);
    LAST_COLOR_MODE.store(color as u8, Relaxed);
    let strength = strength();
    if strength <= 0.0 || GIVEN_UP.get().is_some() {
        return;
    }
    // SAFETY: the host texture of the title's output, alive while the
    // title's resource is, through this call.
    let Some(output) = (unsafe { ID3D12Resource::from_raw_borrowed(&output) }) else { return };
    let Some(host) = crate::host::host() else { return };
    let Some(pass) = pass(&host.device) else { return };
    let mode = mode();
    let Some(pipeline) = pass.pipeline(&host.device, mode, color) else { return };
    // SAFETY: a live resource.
    let desc = unsafe { output.GetDesc() };
    let Some(copy) = pass.copy(&host.device, &desc, color) else { return };
    let (width, height) = (desc.Width as u32, desc.Height);
    let (nis, cas) = (config(strength, width, height, color), cas_config(strength, width, height));
    let (constants, block): (*const c_void, u32) =
        if mode == Mode::Cas { (cas.as_ptr().cast(), CAS_BLOCK) } else { ((&raw const nis).cast(), BLOCK) };
    let slot = pass.next.fetch_add(1, Relaxed) % (VIEWS / 2) * 2;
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
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    let [output_there, output_back] = crate::barriers::around(output, FIRST, LAYOUT_UNORDERED_ACCESS, ACCESS_COPY_SOURCE);
    let [copy_there, copy_back] = crate::barriers::around(&copy, FIRST, LAYOUT_COMMON, ACCESS_COPY_DEST);
    crate::cardzones::own(
        list,
        if mode == Mode::Cas { "layer: CAS sharpening of DLSS's picture" } else { "layer: NIS sharpening of DLSS's picture" },
    );
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("{} sharpening (ours): DLSS's output copied, sharpened back into it", mode.name()));
    let l = &list.list;
    // SAFETY: an open list; slots of our heap; the output, live, and our
    // texture, which the list keeps; our heap, root signature and pipeline,
    // live as long as the process; constants of the root signature's count.
    unsafe {
        host.device.CreateShaderResourceView(&copy, Some(&read), cpu(0));
        crate::shows::wrote(cpu(0), Some(&copy), "as the sharpener's view of its copy of the upscaled picture");
        host.device.CreateUnorderedAccessView(output, None::<&ID3D12Resource>, Some(&write), cpu(1));
        crate::shows::wrote(cpu(1), Some(output), "as the sharpener's view of the upscaled picture");
        crate::barriers::record_textures(l, &[output_there, copy_there]);
        l.CopyTextureRegion(&location(&copy), 0, 0, 0, &location(output), None);
        crate::barriers::record_textures(l, &[output_back, copy_back]);
        l.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        l.SetComputeRootSignature(&pass.root);
        l.SetPipelineState(pipeline);
        l.SetComputeRoot32BitConstants(0, CONSTANTS, constants, 0);
        l.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pass.gpu + u64::from(slot * pass.step) });
        l.Dispatch(width.div_ceil(block), height.div_ceil(block), 1);
    }
    list.keep(&copy);
    state.after_foreign(list);
    PASSES.fetch_add(1, Relaxed);
}

/// Present-time sharpening for the title's own TAAU (`upscaler = off`): reads
/// `source` directly as SRV (`NON_PIXEL_SHADER_RESOURCE`, zero extra input copy),
/// dispatches NIS/CAS (`Sdr`, `LinearHdr`, or `PqHdr`) into a sharpen-owned UAV
/// texture, and transitions the output to [`PRESENT_OUT_AFTER`] so `CopyResource`
/// or `planes` can consume it before HUD compositing. Caller must hold the returned
/// texture on the command list and transition it back to `COMMON` before closing.
pub(crate) fn record_present(
    host: &crate::host::Host,
    list: &ID3D12GraphicsCommandList,
    source: &ID3D12Resource,
    format: DXGI_FORMAT,
    color: ColorMode,
) -> Option<ID3D12Resource> {
    let strength = strength();
    if strength <= 0.0 || GIVEN_UP.get().is_some() {
        return None;
    }
    // SAFETY: live resource.
    let desc = unsafe { source.GetDesc() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.DepthOrArraySize != 1 || desc.SampleDesc.Count != 1 {
        return None;
    }
    let pass = pass(&host.device)?;
    let mode = mode();
    let pipeline = pass.pipeline(&host.device, mode, color)?;
    let out = pass.present_out(&host.device, desc.Width, desc.Height, format, color)?;
    let (width, height) = (desc.Width as u32, desc.Height);
    let (nis, cas) = (config(strength, width, height, color), cas_config(strength, width, height));
    let (constants, block): (*const c_void, u32) =
        if mode == Mode::Cas { (cas.as_ptr().cast(), CAS_BLOCK) } else { ((&raw const nis).cast(), BLOCK) };
    let slot = pass.next.fetch_add(1, Relaxed) % (VIEWS / 2) * 2;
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
        list.ResourceBarrier(&[crate::host::transition(
            &out,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
        list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        list.SetComputeRootSignature(&pass.root);
        list.SetPipelineState(pipeline);
        list.SetComputeRoot32BitConstants(0, CONSTANTS, constants, 0);
        list.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pass.gpu + u64::from(slot * pass.step) });
        list.Dispatch(width.div_ceil(block), height.div_ceil(block), 1);
        list.ResourceBarrier(&[crate::host::transition(
            &out,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            PRESENT_OUT_AFTER,
        )]);
    }
    LAST_PRESENT.store(crate::frame::current().max(1), Relaxed);
    LAST_COLOR_MODE.store(color as u8, Relaxed);
    PASSES.fetch_add(1, Relaxed);
    Some(out)
}

/// For the settings menu: which sharpener runs, or why none.
pub fn status() -> String {
    if strength() <= 0.0 {
        return larp_core::i18n::text("status.sharpen_off").to_owned();
    }
    let mode_kind = mode();
    if let Some(why) = GIVEN_UP.get() {
        return match mode_kind {
            Mode::Cas => format!("{} failed: {why}.", mode_kind.name()),
            Mode::Nis => larp_core::i18n::format("status.sharpen_nis_failed", &[why]),
        };
    }
    let color = match LAST_COLOR_MODE.load(Relaxed) {
        1 => ColorMode::LinearHdr,
        2 => ColorMode::PqHdr,
        _ => ColorMode::Sdr,
    };
    match crate::dlss::upscaler() {
        crate::dlss::DLSS | crate::dlss::DLSS_RR if LAST_DLSS.load(Relaxed) != 0 => match mode_kind {
            Mode::Cas => format!("{} on DLSS's picture ({}).", mode_kind.name(), color.label()),
            Mode::Nis => {
                let label = match color {
                    ColorMode::LinearHdr => larp_core::i18n::text("status.sharpen_mode_hdr").to_owned(),
                    _ => color.label().to_owned(),
                };
                larp_core::i18n::format("status.sharpen_nis_mode", &[&label])
            }
        },
        crate::dlss::DLSS | crate::dlss::DLSS_RR => match mode_kind {
            Mode::Cas => format!("{} on DLSS's picture.", mode_kind.name()),
            Mode::Nis => larp_core::i18n::text("status.sharpen_nis").to_owned(),
        },
        crate::dlss::FSR | crate::dlss::DITTO => larp_core::i18n::text("status.sharpen_fsr").to_owned(),
        _ => {
            if LAST_PRESENT.load(Relaxed) != 0 {
                format!("{} on the title's picture ({}).", mode_kind.name(), color.label())
            } else {
                format!("{} on the title's picture (before HUD).", mode_kind.name())
            }
        }
    }
}

/// The report's line (diagnostics builds), once DLSS has evaluated.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    if LAST_DLSS.load(Relaxed) == 0 {
        return;
    }
    tracing::debug!(
        "  sharpening ({} on DLSS's picture) per frame: {:.2} passes; strength {:.2}; since the start {} copies of the \
         output made{}",
        mode().name(),
        PASSES.swap(0, Relaxed) as f64 / frames,
        strength(),
        MADE.load(Relaxed),
        GIVEN_UP.get().map_or(String::new(), |why| format!("; given up: {why}")),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_takes_nis_or_cas() {
        assert_eq!(parse_mode(None), (Mode::Nis, true));
        assert_eq!(parse_mode(Some("")), (Mode::Nis, true));
        assert_eq!(parse_mode(Some("nis")), (Mode::Nis, true));
        assert_eq!(parse_mode(Some(" CAS ")), (Mode::Cas, true));
        assert_eq!(parse_mode(Some("rcas")), (Mode::Nis, false));
    }

    /// `CasSetup`'s peak: -1/8 at sharpness 0, -1/5 at 1; no scaling.
    #[test]
    fn cas_constants_are_cas_setups() {
        let f = f32::from_bits;
        let soft = cas_config(0.0, 2560, 1440);
        assert_eq!((f(soft[0]), f(soft[1]), f(soft[2]), f(soft[3])), (1.0, 1.0, 0.0, 0.0));
        assert_eq!(f(soft[4]), -0.125);
        assert_eq!(f(soft[6]), 8.0);
        assert_eq!((soft[8], soft[9]), (2559, 1439));
        assert_eq!(f(cas_config(1.0, 8, 8)[4]), -0.2);
        assert_eq!(f(cas_config(7.0, 8, 8)[4]), -0.2, "sharpness clamped to 1");
    }

    /// Both sharpeners' shaders compile in all modes (SDR, linear HDR, HDR10 PQ).
    #[test]
    fn shaders_compile() {
        use windows::core::s;
        for color in [ColorMode::Sdr, ColorMode::LinearHdr, ColorMode::PqHdr] {
            crate::host::compile(&source(color), s!("main"), s!("cs_5_1")).expect("NIS compiles");
        }
        for hdr in [false, true] {
            crate::host::compile(&cas_source(hdr), s!("main"), s!("cs_5_1")).expect("CAS compiles");
        }
    }
}
