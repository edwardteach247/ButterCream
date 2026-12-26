//! Compute pass that converts the title's G-buffer targets into the linear guides
//! expected by Ray Reconstruction / Ray Regeneration:
//! - Diffuse albedo (`RGBA16F`, linearized via sRGB SRV when the backing is typeless)
//! - Specular albedo (`RGBA16F`, integrated with `EnvBRDFApprox2` from F0 and N·V)
//! - Normals + packed roughness (`RGBA16F`, `oct24` decoded + normalized, `1 - gloss`)
//! - Optional hit distance (`R16F`, resampled with 3x3 hole fill when `hit_far` is active)
//! - Optional water surface overlay (`01-vodka` `b97d1a94`, turn-stamped, GPL-3.0-or-later)
//! - Uses D3D12 Enhanced Barriers (`barriers::srv_to_uav_around` + `record_textures7`) and
//!   bitwise IEEE-754 finite checks (zero SM 6 finite intrinsic, zero legacy `ResourceBarrier`).

use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{Map, Normals, Roughness, Specular};
use crate::barriers::{Texture, record_textures7, srv_to_uav_around};
use crate::host::HostList;

pub(super) const NOV: f32 = 0.5;
pub(super) const UNWRITTEN: f32 = 0.5;
const FORMAT: DXGI_FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;
const HIT_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R16_FLOAT;
const REACTIVE_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R8_UNORM;
const GROUP: u32 = 8;

/// Turn count encoded in the upper 2 bits of water surface alpha (`0..=3`).
pub(super) const TURNS: u32 = 4;

const FLAG_HIT: u32 = 1 << 0;
const FLAG_REACTIVE: u32 = 1 << 1;
const FLAG_HIT_FAR: u32 = 1 << 2;
const FLAG_ROUGH_SHARED: u32 = 1 << 3;
const FLAG_WATER: u32 = 1 << 4;
const FLAG_WATER_TURN_SHIFT: u32 = 6;
const FLAG_SPARK: u32 = 1 << 8;

/// Enables neighborhood spark-contrast weighting on the reactive guide
/// (`LARP_RR_SPARK`, default ON unless `0|off|false|no`).
pub(super) fn spark_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_RR_SPARK")
            .ok()
            .is_none_or(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Kinds {
    pub oct24: bool,
    pub rough_channel: u32,
    pub gloss: bool,
    pub specular: u32,
}

impl Kinds {
    pub(super) fn of(map: &Map) -> Kinds {
        Kinds {
            oct24: map.normals_kind == Normals::Oct24,
            rough_channel: if map.roughness == Roughness::Packed { 3 } else { 0 },
            gloss: matches!(map.roughness, Roughness::Gloss(_)),
            specular: match map.specular_kind {
                Specular::Albedo => 0,
                Specular::F0 => 1,
                Specular::F0Squared => 2,
            },
        }
    }

    fn defines(&self) -> String {
        format!(
            "#define OCT24 {}\n#define ROUGH_CHANNEL {}\n#define GLOSS {}\n#define SPECULAR {}\n#define UNWRITTEN {:?}\n",
            u32::from(self.oct24),
            self.rough_channel,
            u32::from(self.gloss),
            self.specular,
            UNWRITTEN
        )
    }
}

// Root signature is built in code ([`root_signature`]) rather than embedded via HLSL attribute
// so Wine's `vkd3d-shader` compiler preserves it cleanly.
const SOURCE: &str = r#"
cbuffer Constants : register(b0) {
    uint width;
    uint height;
    float nov;
    uint camera;
    float3 right;
    float scale_x;
    float3 up;
    float scale_y;
    float3 back;
    uint flags;
};
Texture2D<float4> albedo_in : register(t0);
Texture2D<float4> normals_in : register(t1);
Texture2D<float4> rough_in : register(t2);
Texture2D<float4> specular_in : register(t3);
Texture2D<float> hit_in : register(t4);
Texture2D<float4> color_in : register(t5);
Texture2D<float> reactive_in : register(t6);
Texture2D<float> transparency_in : register(t7);
Texture2D<float4> water_in : register(t8);
Texture2D<float> water_depth_in : register(t9);
Texture2D<float> depth_in : register(t10);
Texture2D<float> water_hit_in : register(t11);
RWTexture2D<float4> albedo_out : register(u0);
RWTexture2D<float4> specular_out : register(u1);
RWTexture2D<float4> normals_out : register(u2);
RWTexture2D<float> hit_out : register(u3);
RWTexture2D<unorm float> reactive_out : register(u4);
RWTexture2D<float4> color_out : register(u5);
RWTexture2D<float> water_depth_out : register(u6);
RWTexture2D<unorm float4> water_out : register(u7);

// Bitwise IEEE-754 finite checks (SM 5 under Wine/vkd3d-shader lacks SM 6 finite intrinsic).
bool finite1(float x) {
    return (asuint(x) & 0x7f800000u) != 0x7f800000u;
}

bool3 finite3(float3 v) {
    return (asuint(v) & 0x7f800000u) != 0x7f800000u;
}

float3 clean(float3 c) {
    return float3(
        finite1(c.r) && c.r > 0.0 ? min(c.r, 65000.0) : 0.0,
        finite1(c.g) && c.g > 0.0 ? min(c.g, 65000.0) : 0.0,
        finite1(c.b) && c.b > 0.0 ? min(c.b, 65000.0) : 0.0
    );
}

float light_at(int2 at) {
    return dot(clean(color_in.Load(int3(at, 0)).rgb), float3(0.2126, 0.7152, 0.0722));
}

float spark(int2 id) {
    float here = light_at(id);
    if (here <= 4.0) {
        return 0.0;
    }
    float sum = 0.0;
    float count = 0.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            int2 q = id + int2(x, y);
            if ((x == 0 && y == 0) || any(q < 0) || q.x >= int(width) || q.y >= int(height)) {
                continue;
            }
            sum += light_at(q);
            count += 1.0;
        }
    }
    float contrast = saturate((here / max(sum / max(count, 1.0), 0.25) - 2.5) / 1.5);
    return saturate((here - 4.0) / 12.0) * 0.85 * contrast;
}

float3 oct24(float3 gba) {
    uint3 b = (uint3)round(saturate(gba) * 255.0);
    uint p = b.x | (b.y << 8) | (b.z << 16);
    float2 e = float2((float)(p & 0xfff), (float)((p >> 12) & 0xfff)) / 2047.5 - 1.0;
    float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
    float t = saturate(-n.z);
    n.x -= n.x >= 0.0 ? t : -t;
    n.y -= n.y >= 0.0 ? t : -t;
    return n;
}

float3 EnvBRDFApprox2(float3 SpecularColor, float alpha, float NoV) {
    NoV = saturate(abs(NoV));
    float4 X;
    X.x = 1.f;
    X.y = NoV;
    X.z = NoV * NoV;
    X.w = NoV * X.z;
    float4 Y;
    Y.x = 1.f;
    Y.y = alpha;
    Y.z = alpha * alpha;
    Y.w = alpha * Y.z;
    float2x2 M1 = float2x2(0.99044f, -1.28514f, 1.29678f, -0.755907f);
    float3x3 M2 = float3x3(1.f, 2.92338f, 59.4188f, 20.3225f, -27.0302f, 222.592f, 121.563f, 626.13f, 316.627f);
    float2x2 M3 = float2x2(0.0365463f, 3.32707f, 9.0632f, -9.04756f);
    float3x3 M4 = float3x3(1.f, 3.59685f, -1.36772f, 9.04401f, -16.3174f, 9.22949f, 5.56589f, 19.7886f, -20.2123f);
    float bias = dot(mul(M1, X.xy), Y.xy) * rcp(dot(mul(M2, X.xyw), Y.xyw));
    float scale = dot(mul(M3, X.xy), Y.xy) * rcp(dot(mul(M4, X.xzw), Y.xyw));
    bias *= saturate(SpecularColor.g * 50);
    return mad(SpecularColor, max(0, scale), max(0, bias));
}

float3 view_ray(uint2 pixel) {
    float2 ndc = float2(((float)pixel.x + 0.5) / width * 2.0 - 1.0, 1.0 - ((float)pixel.y + 0.5) / height * 2.0);
    return normalize(ndc.x / scale_x * right + ndc.y / scale_y * up - back);
}

float distance_guide(Texture2D<float> rays, uint2 pixel) {
    uint2 size;
    rays.GetDimensions(size.x, size.y);
    if (any(size == 0u)) {
        return 0.0;
    }
    int2 p = int2(pixel * size / uint2(width, height));
    float d = rays[p];
    if ((flags & 4u) == 0u) {
        return (d < 0.0 || !finite1(d)) ? 0.0 : d;
    }
    if (!(finite1(d) && d != 0.0)) {
        static const int2 offsets[8] = {
            int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1),
            int2(-1, -1), int2(1, -1), int2(-1, 1), int2(1, 1)
        };
        [loop] for (int i = 0; i < 8; ++i) {
            d = rays[p + offsets[i]];
            if (finite1(d) && d != 0.0) {
                break;
            }
        }
    }
    if (!finite1(d) || d == 0.0) {
        return 0.0;
    }
    return d < 0.0 ? 65504.0 : min(d, 65504.0);
}

void scene(uint3 id) {
    if ((flags & 2u) != 0u) {
        float bias;
        if ((flags & 256u) != 0u) {
            bias = spark(int2(id.xy));
            color_out[id.xy] = float4(clean(color_in[id.xy].rgb), 1.0);
        } else {
            float3 c = color_in[id.xy].rgb;
            float3 safe = all(finite3(c)) ? max(c, 0.0) : float3(0.0, 0.0, 0.0);
            float luma = dot(safe, float3(0.2126, 0.7152, 0.0722));
            bias = saturate((luma - 4.0) / 12.0) * 0.85;
        }
        reactive_out[id.xy] = bias;
    }
    float4 normal_texel = normals_in[id.xy];
    float3 albedo = albedo_in[id.xy].rgb;
    float3 specular = specular_in[id.xy].rgb;
#if OCT24
    // Under OCT24, normal_texel.r holds gloss and .gba holds the 24-bit octahedral normal
    // (`02-larpcity` `eb913cc48` #746, GPL-3.0-or-later).
    bool unwritten = !any(normal_texel.gba) && !any(albedo.rgb) && !any(specular.rgb);
#else
    bool unwritten = !any(normal_texel.rgb) && !any(albedo.rgb) && !any(specular.rgb);
#endif
    if ((flags & 1u) != 0u) {
        // Preserve the title's sparse ray repair and use a finite FP16 miss for sky
        // (`01-vodka` `01a10509` #34, GPL-3.0-or-later).
        hit_out[id.xy] = unwritten ? 65504.0 : min(distance_guide(hit_in, id.xy), 65504.0);
    }
    if (unwritten) {
        albedo_out[id.xy] = float4(UNWRITTEN, UNWRITTEN, UNWRITTEN, 1.0);
        specular_out[id.xy] = float4(0.0, 0.0, 0.0, 1.0);
        normals_out[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }
#if OCT24
    float3 n = oct24(normal_texel.gba);
#else
    float3 n = normal_texel.rgb;
#endif
    float length_squared = dot(n, n);
    n = length_squared > 1e-12 ? n * rsqrt(length_squared) : float3(0.0, 0.0, 1.0);
    float roughness = saturate(((flags & 8u) != 0u) ? normal_texel[ROUGH_CHANNEL] : rough_in[id.xy][ROUGH_CHANNEL]);
#if GLOSS
    roughness = 1.0 - roughness;
#endif
#if SPECULAR == 2
    float3 x2 = specular * specular;
    // Match the title's F0 decode in f0c91b4d2578f5bf (`01-vodka 2d46a58`, `#4265`/`#4684`).
    specular = x2 * (2.0 - specular);
#endif
    float n_dot_v = nov;
    if (camera != 0) {
        n_dot_v = dot(n, -view_ray(id.xy));
    }
#if SPECULAR != 0
    specular = EnvBRDFApprox2(specular, roughness * roughness, n_dot_v);
#endif
    albedo_out[id.xy] = float4(albedo, 1.0);
    specular_out[id.xy] = float4(specular, 1.0);
    normals_out[id.xy] = float4(n, roughness);
}

// Overlay turn-stamped water surface guides where water lies in front of scene depth.
void water(uint2 pixel) {
    float4 texel = water_in[pixel];
    uint bits = (uint)round(saturate(texel.a) * 255.0);
    uint gloss = bits & 63u;
    float depth = water_depth_in[pixel];
    float behind = depth_in[pixel];
    bool there = (bits >> 6) == ((flags >> 6) & 3u) && any(texel.rgb) && gloss != 0u && depth > 0.0 && depth <= 1.0;
    if (!there || !(behind >= 0.0 && depth >= behind * 0.999)) {
        return;
    }
    float3 n = normalize(oct24(texel.rgb));
    float roughness = (float)gloss / 63.0;
    float n_dot_v = camera != 0 ? saturate(dot(n, -view_ray(pixel))) : nov;
    albedo_out[pixel] = float4(0.0, 0.0, 0.0, 1.0);
    specular_out[pixel] = float4(EnvBRDFApprox2(float3(0.02, 0.02, 0.02), roughness * roughness, n_dot_v), 1.0);
    normals_out[pixel] = float4(n, roughness);
    if ((flags & 1u) != 0u) {
        hit_out[pixel] = (flags & 4u) != 0u ? distance_guide(water_hit_in, pixel) : 0.0;
    }
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height) {
        return;
    }
    scene(id);
    if ((flags & 16u) != 0u) {
        water(id.xy);
    }
}

[numthreads(8, 8, 1)]
void keep_water(uint3 id : SV_DispatchThreadID) {
    if (id.x < width && id.y < height) {
        float4 texel = water_in[id.xy];
        uint gloss = (uint)round(saturate(texel.a) * 255.0) & 63u;
        water_out[id.xy] = float4(texel.rgb, (float)((flags & 192u) | gloss) / 255.0);
        water_depth_out[id.xy] = water_depth_in[id.xy];
    }
}
"#;

/// The 32-bit root constants at `b0` (shared with `motion.hlsl`).
const ROOT_WORDS: u32 = 24;
/// The table's shader resource views, `t0..t11`.
const SRVS: u32 = 12;
/// The table's unordered access views, `u0..u7`.
const UAVS: u32 = 8;
/// Total descriptors per ring slot.
const VIEWS: u32 = SRVS + UAVS;

fn ranges() -> [D3D12_DESCRIPTOR_RANGE; 2] {
    let range = |kind, count, at| D3D12_DESCRIPTOR_RANGE {
        RangeType: kind,
        NumDescriptors: count,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: at,
    };
    [
        range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, SRVS, 0),
        range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, UAVS, SRVS),
    ]
}

fn params(ranges: &[D3D12_DESCRIPTOR_RANGE; 2]) -> [D3D12_ROOT_PARAMETER; 2] {
    [
        crate::host::root_param_constants(0, ROOT_WORDS),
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

pub(super) struct Made {
    pub(super) root: ID3D12RootSignature,
    pub(super) motion: Result<ID3D12PipelineState, String>,
    pso: ID3D12PipelineState,
    keep: Result<ID3D12PipelineState, String>,
}

unsafe impl Send for Made {}
unsafe impl Sync for Made {}

impl Made {
    fn new(device: &ID3D12Device, kinds: Kinds) -> Result<Made, String> {
        let source = format!("{}{SOURCE}", kinds.defines());
        let root = root_signature(device).map_err(|e| format!("root signature: {e}"))?;
        let pipeline = |src: &str, entry| -> Result<ID3D12PipelineState, String> {
            let code = crate::host::compile(src, entry, windows::core::s!("cs_5_1"))
                .map_err(|e| format!("HLSL compile: {e}"))?;
            // SAFETY: valid compiled DXBC blob; the root signature is live.
            unsafe {
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                })
            }
            .map_err(|e| format!("CreateComputePipelineState: {e}"))
        };
        let pso = pipeline(&source, windows::core::s!("main"))?;
        let keep = pipeline(&source, windows::core::s!("keep_water"));
        let motion = if super::motion::asked() {
            let shader = format!("#define RR_CHECK {}\n{}", u32::from(super::checking()), super::motion::SOURCE);
            pipeline(&shader, windows::core::s!("main"))
        } else {
            Err("disabled".to_owned())
        };
        Ok(Made { root, pso, keep, motion })
    }
}

fn made(device: &ID3D12Device, kinds: Kinds) -> Result<&'static Made, String> {
    static MADE: OnceLock<Result<(Kinds, Made), String>> = OnceLock::new();
    let entry = MADE.get_or_init(|| {
        let res = Made::new(device, kinds).map(|m| (kinds, m));
        match &res {
            Ok(_) => tracing::info!(?kinds, "Ray Reconstruction: G-buffer conversion pass ready"),
            Err(why) => tracing::warn!("Ray Reconstruction: conversion pass failed: {why}"),
        }
        res
    });
    match entry {
        Ok((k, m)) if *k == kinds => Ok(m),
        Ok((k, _)) => Err(format!("compiled for {k:?}, asked for {kinds:?}")),
        Err(why) => Err(why.clone()),
    }
}

pub(super) fn made_for_map(device: &ID3D12Device) -> Result<&'static Made, String> {
    match super::map() {
        Some(Ok(map)) if map.converts() => made(device, Kinds::of(map)),
        _ => Err("the G-buffer is not converted".to_owned()),
    }
}

pub(super) struct Input<'a> {
    pub texture: &'a ID3D12Resource,
    pub view_format: u32,
}

/// Kept water surface + depth paired with scene depth for occlusion testing.
pub(super) struct Water {
    pub surface: ID3D12Resource,
    pub depth: ID3D12Resource,
    pub turn: u32,
    pub scene_depth: (ID3D12Resource, DXGI_FORMAT),
}

pub(super) fn view_format(input: &Input<'_>) -> DXGI_FORMAT {
    // SAFETY: live D3D12 resource.
    let own = unsafe { input.texture.GetDesc() }.Format;
    if super::typeless(own.0 as u32) { DXGI_FORMAT(input.view_format as i32) } else { own }
}

const RING_SLOTS: usize = 6;
const RING_MOST: usize = 48;

struct Ring<H> {
    heap: H,
    tokens: Vec<Arc<()>>,
    next: usize,
}

impl<H> Ring<H> {
    fn new(heap: H, slots: usize) -> Ring<H> {
        Ring { heap, tokens: (0..slots).map(|_| Arc::new(())).collect(), next: 0 }
    }

    fn take(&mut self) -> Option<(usize, Arc<()>)> {
        let len = self.tokens.len();
        let slot = (0..len).map(|i| (self.next + i) % len).find(|&s| Arc::strong_count(&self.tokens[s]) == 1)?;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        self.next = (slot + 1) % len;
        Some((slot, self.tokens[slot].clone()))
    }
}

fn ring_descriptors(slots: usize) -> u32 {
    VIEWS * slots as u32
}

fn slot_offset(slot: usize, step: usize) -> usize {
    slot * VIEWS as usize * step
}

fn ring_slot<H: Clone, E>(
    ring: &mut Option<Ring<H>>,
    make: impl FnOnce(usize) -> Result<H, E>,
) -> Result<Option<(H, usize, Arc<()>)>, E> {
    if let Some(r) = ring.as_mut()
        && let Some((slot, token)) = r.take()
    {
        return Ok(Some((r.heap.clone(), slot, token)));
    }
    let slots = ring.as_ref().map_or(RING_SLOTS, |r| r.tokens.len() * 2);
    if slots > RING_MOST {
        return Ok(None);
    }
    let r = ring.insert(Ring::new(make(slots)?, slots));
    Ok(r.take().map(|(slot, token)| (r.heap.clone(), slot, token)))
}

struct HeldRing(Option<Ring<ID3D12DescriptorHeap>>);
// SAFETY: D3D12 descriptor heaps are free-threaded; accessed under `RING`.
unsafe impl Send for HeldRing {}
static RING: Mutex<HeldRing> = Mutex::new(HeldRing(None));

fn view_heap(device: &ID3D12Device, descriptors: u32) -> windows::core::Result<ID3D12DescriptorHeap> {
    // SAFETY: plain creation of a shader-visible heap.
    unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: descriptors,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            ..Default::default()
        })
    }
}

fn views_slot(list: &HostList, device: &ID3D12Device) -> windows::core::Result<(ID3D12DescriptorHeap, usize)> {
    let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
    let mut grown = None;
    let taken = ring_slot(&mut ring.0, |slots| {
        grown = Some(slots);
        view_heap(device, ring_descriptors(slots))
    })?;
    if let Some(slots) = grown {
        tracing::info!(slots, "Ray Reconstruction: a ring of {} guide views made", ring_descriptors(slots));
    }
    if let Some((heap, slot, token)) = taken {
        list.hold(Box::new(token));
        return Ok((heap, slot));
    }
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
        tracing::warn!("Ray Reconstruction: all {RING_MOST} guide view slots are held by lists; a heap of their own (said once)");
    }
    Ok((view_heap(device, VIEWS)?, 0))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Guide {
    Albedo,
    Specular,
    Normals,
    Hit,
    Reactive,
}

impl Guide {
    fn format(self) -> DXGI_FORMAT {
        match self {
            Guide::Albedo | Guide::Specular | Guide::Normals => FORMAT,
            Guide::Hit => HIT_FORMAT,
            Guide::Reactive => REACTIVE_FORMAT,
        }
    }
}

struct Targets<T> {
    size: [u32; 2],
    guides: [T; 3],
    hit: Option<T>,
    reactive: Option<T>,
}

pub(super) struct Outputs<T = ID3D12Resource> {
    pub albedo: T,
    pub specular: T,
    pub normals: T,
    pub hit: Option<T>,
    pub reactive: Option<T>,
}

fn fill<T: Clone, E>(
    held: &mut Option<Targets<T>>,
    size: [u32; 2],
    want: [bool; 2],
    mut make: impl FnMut(Guide) -> Result<T, E>,
) -> Result<Outputs<T>, E> {
    let t = match held.take().filter(|t| t.size == size) {
        Some(t) => held.insert(t),
        None => {
            let guides = [make(Guide::Albedo)?, make(Guide::Specular)?, make(Guide::Normals)?];
            held.insert(Targets { size, guides, hit: None, reactive: None })
        }
    };
    if want[0] && t.hit.is_none() {
        t.hit = Some(make(Guide::Hit)?);
    }
    if want[1] && t.reactive.is_none() {
        t.reactive = Some(make(Guide::Reactive)?);
    }
    let [albedo, specular, normals] = t.guides.clone();
    Ok(Outputs {
        albedo,
        specular,
        normals,
        hit: t.hit.clone().filter(|_| want[0]),
        reactive: t.reactive.clone().filter(|_| want[1]),
    })
}

struct HeldTargets(Option<Targets<ID3D12Resource>>);
// SAFETY: D3D12 resources are free-threaded; accessed under `TARGETS`.
unsafe impl Send for HeldTargets {}
static TARGETS: Mutex<HeldTargets> = Mutex::new(HeldTargets(None));
static RAW_HIT_TARGET: Mutex<Option<([u32; 2], ID3D12Resource)>> = Mutex::new(None);

/// Dedicated `DXGI_FORMAT_R16_FLOAT` hit-distance guide target for Beer raw reflections
/// (`W17D-1`), avoiding allocating duplicate albedo/specular/normal targets when `rrdecode`
/// owns those guides.
pub(super) fn hit_target(size: [u32; 2]) -> Option<ID3D12Resource> {
    if size[0] == 0 || size[1] == 0 {
        return None;
    }
    let mut held = RAW_HIT_TARGET.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((made, tex)) = held.as_ref()
        && *made == size
    {
        return Some(tex.clone());
    }
    let host = crate::host::host()?;
    let tex = create_texture(&host.device, size, HIT_FORMAT).ok()?;
    *held = Some((size, tex.clone()));
    Some(tex)
}

/// Returns the last converted `albedo`/`specular`/`normals` guides matching `render`
/// so nearby-frame stand-in never allocates extra VRAM or reads pre-cut targets.
pub(super) fn last_outputs(render: [u32; 2]) -> Option<Outputs> {
    let held = TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    let t = held.0.as_ref().filter(|t| t.size == render)?;
    let [albedo, specular, normals] = t.guides.clone();
    Some(Outputs { albedo, specular, normals, hit: None, reactive: None })
}

pub(super) fn release_targets() {
    let targets = TARGETS.lock().unwrap_or_else(|e| e.into_inner()).0.take();
    drop(targets);
    let raw_hit = RAW_HIT_TARGET.lock().unwrap_or_else(|e| e.into_inner()).take();
    drop(raw_hit);
    let ring = RING.lock().unwrap_or_else(|e| e.into_inner()).0.take();
    drop(ring);
}

pub(super) const DEFAULT_HEAP: D3D12_HEAP_PROPERTIES = D3D12_HEAP_PROPERTIES {
    Type: D3D12_HEAP_TYPE_DEFAULT,
    CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
    MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
    CreationNodeMask: 0,
    VisibleNodeMask: 0,
};

pub(super) fn create_texture(device: &ID3D12Device, size: [u32; 2], format: DXGI_FORMAT) -> windows::core::Result<ID3D12Resource> {
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: committed texture created in `ALL_SHADER_RESOURCE` (`LAYOUT_SHADER_RESOURCE`).
    unsafe {
        device.CreateCommittedResource(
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
            &mut texture,
        )?;
    }
    let texture = texture.ok_or_else(|| windows::core::Error::from(windows::Win32::Foundation::E_FAIL))?;
    crate::hostmem::committed(crate::hostmem::Pool::RayReconstruction, &DEFAULT_HEAP, &texture);
    Ok(texture)
}

fn targets(device: &ID3D12Device, size: [u32; 2], want: [bool; 2]) -> Result<Outputs, String> {
    let mut held = TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    fill(&mut held.0, size, want, |guide| {
        let made = create_texture(device, size, guide.format());
        if made.is_ok() {
            tracing::info!(?size, ?guide, "Ray Reconstruction: guide texture made");
        }
        made
    })
    .map_err(|e| format!("failed creating {}x{} RR guide textures: {e}", size[0], size[1]))
}

pub(super) struct Table {
    device: ID3D12Device,
    heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
    gpu: D3D12_GPU_DESCRIPTOR_HANDLE,
}

impl Table {
    pub(super) fn new(list: &HostList, device: &ID3D12Device) -> windows::core::Result<Table> {
        let (heap, slot) = views_slot(list, device)?;
        // SAFETY: plain reads of a live heap.
        let (step, cpu, gpu) = unsafe {
            (
                device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize,
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                heap.GetGPUDescriptorHandleForHeapStart().ptr,
            )
        };
        let offset = slot_offset(slot, step);
        Ok(Table {
            device: device.clone(),
            heap,
            start: cpu + offset,
            step,
            gpu: D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu + offset as u64 },
        })
    }

    fn at(&self, view: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        debug_assert!(view < VIEWS);
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.start + view as usize * self.step }
    }

    pub(super) fn srv(&self, register: u32, texture: Option<&ID3D12Resource>, format: DXGI_FORMAT) {
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
        };
        // SAFETY: live view into leased slot.
        unsafe { self.device.CreateShaderResourceView(texture, Some(&desc), self.at(register)) };
    }

    pub(super) fn uav(&self, register: u32, texture: Option<&ID3D12Resource>, format: DXGI_FORMAT) {
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV::default() },
        };
        // SAFETY: live view into leased slot.
        unsafe { self.device.CreateUnorderedAccessView(texture, None, Some(&desc), self.at(SRVS + register)) };
    }
}

fn constants(
    render: [u32; 2],
    view: Option<super::View>,
    hit: bool,
    reactive: bool,
    hit_far: bool,
    rough_shared: bool,
    water_turn: Option<u32>,
    spark: bool,
) -> [u32; 16] {
    let camera = view.filter(|v| v.scale[0] > 0.0 && v.scale[1] > 0.0);
    let mut flags = 0u32;
    if hit {
        flags |= FLAG_HIT;
    }
    if reactive {
        flags |= FLAG_REACTIVE;
        if spark {
            flags |= FLAG_SPARK;
        }
    }
    if hit_far {
        flags |= FLAG_HIT_FAR;
    }
    if rough_shared {
        flags |= FLAG_ROUGH_SHARED;
    }
    if let Some(turn) = water_turn {
        flags |= FLAG_WATER | ((turn % TURNS) << FLAG_WATER_TURN_SHIFT);
    }
    let mut words = [render[0], render[1], NOV.to_bits(), u32::from(camera.is_some()), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, flags];
    if let Some(v) = camera {
        for (row, axis) in v.view_to_world.iter().take(3).enumerate() {
            words[4 + row * 4..7 + row * 4].copy_from_slice(&[axis[0], axis[1], axis[2]].map(f32::to_bits));
        }
        (words[7], words[11]) = (v.scale[0].to_bits(), v.scale[1].to_bits());
    }
    words
}

/// Records compute pass `pso` using D3D12 Enhanced Barriers (`srv_to_uav_around` + `record_textures7`).
pub(super) fn run(
    list: &HostList,
    (root, pso): (&ID3D12RootSignature, &ID3D12PipelineState),
    table: &Table,
    words: &[u32],
    writes: &[&ID3D12Resource],
) {
    for texture in writes {
        list.keep(*texture);
    }
    list.keep(&table.heap);
    list.mark_gpu_work();
    let record_dispatch = || {
        // SAFETY: open command list, leased shader-visible heap, live root signature & PSO.
        unsafe {
            list.list.SetDescriptorHeaps(&[Some(table.heap.clone())]);
            list.list.SetComputeRootSignature(root);
            list.list.SetPipelineState(pso);
            list.list.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
            list.list.SetComputeRootDescriptorTable(1, table.gpu);
            list.list.Dispatch(words[0].div_ceil(GROUP), words[1].div_ceil(GROUP), 1);
        }
    };
    // Stack-buffer Enhanced Barrier pairs for <=8 RR guide targets (zero per-frame heap allocs).
    match writes.first() {
        Some(&first) if writes.len() <= 8 => {
            let [seed_uav, seed_srv] = srv_to_uav_around(first);
            let mut to_uav = [seed_uav; 8];
            let mut to_srv = [seed_srv; 8];
            for (i, t) in writes.iter().enumerate().skip(1) {
                let [u, s] = srv_to_uav_around(t);
                to_uav[i] = u;
                to_srv[i] = s;
            }
            let n = writes.len();
            record_textures7(&list.list7, &to_uav[..n]);
            record_dispatch();
            record_textures7(&list.list7, &to_srv[..n]);
        }
        Some(_) => {
            let (to_uav, to_srv): (Vec<Texture>, Vec<Texture>) =
                writes.iter().map(|t| srv_to_uav_around(t)).map(|[a, b]| (a, b)).unzip();
            record_textures7(&list.list7, &to_uav);
            record_dispatch();
            record_textures7(&list.list7, &to_srv);
        }
        None => record_dispatch(),
    }
}

/// Copies the title's water surface and depth into turn-stamped guide textures.
pub(super) fn record_keep(
    list: &HostList,
    device: &ID3D12Device,
    made: &Made,
    size: [u32; 2],
    turn: u32,
    from: [(&ID3D12Resource, DXGI_FORMAT); 2],
    [surface, depth]: [&ID3D12Resource; 2],
) -> Result<(), String> {
    let pso = made.keep.as_ref().map_err(String::clone)?;
    let table = Table::new(list, device).map_err(|e| format!("no views for it: {e}"))?;
    for (register, (texture, view)) in (8..).zip(from) {
        list.keep(texture);
        table.srv(register, Some(texture), view);
    }
    table.uav(6, Some(depth), super::water::DEPTH);
    table.uav(7, Some(surface), super::water::SURFACE);
    let words = constants(size, None, false, false, false, false, Some(turn), false);
    run(list, (&made.root, pso), &table, &words, &[depth, surface]);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn record(
    list: &HostList,
    render: [u32; 2],
    kinds: Kinds,
    inputs: &[Input<'_>; 4],
    hit: Option<&ID3D12Resource>,
    color: Option<&ID3D12Resource>,
    view: Option<super::View>,
    water: Option<&Water>,
) -> Result<Outputs, String> {
    let Some(host) = crate::host::host() else {
        return Err("host device unavailable".to_owned());
    };
    let made = made(&host.device, kinds)?;
    let outputs = targets(&host.device, render, [hit.is_some(), color.is_some()])?;
    let present = [
        Some(&outputs.albedo),
        Some(&outputs.specular),
        Some(&outputs.normals),
        outputs.hit.as_ref(),
        outputs.reactive.as_ref(),
    ];
    let table = Table::new(list, &host.device)
        .map_err(|e| format!("failed creating RR guide descriptor heap: {e}"))?;
    // SAFETY: live resources.
    let own = |t: Option<&ID3D12Resource>, or| t.map_or(or, |t| unsafe { t.GetDesc() }.Format);
    for (i, input) in (0u32..).zip(inputs) {
        table.srv(i, Some(input.texture), view_format(input));
    }
    table.srv(4, hit, own(hit, DXGI_FORMAT_R32_FLOAT));
    table.srv(5, color, own(color, FORMAT));
    table.srv(6, None, REACTIVE_FORMAT);
    table.srv(7, None, REACTIVE_FORMAT);
    table.srv(8, water.map(|w| &w.surface), super::water::SURFACE);
    table.srv(9, water.map(|w| &w.depth), super::water::DEPTH);
    let scene_d = water.map(|w| &w.scene_depth);
    table.srv(10, scene_d.map(|(d, _)| d), scene_d.map_or(super::water::DEPTH, |(_, f)| *f));
    table.srv(11, None, HIT_FORMAT);
    for (i, (output, guide)) in (0u32..).zip(present.iter().zip(GUIDES)) {
        table.uav(i, *output, guide.format());
    }
    table.uav(5, None, FORMAT);
    table.uav(6, None, super::water::DEPTH);
    table.uav(7, None, super::water::SURFACE);
    for tex in water.iter().flat_map(|w| [&w.surface, &w.depth, &w.scene_depth.0]) {
        list.keep(tex);
    }

    use windows::core::Interface;
    let rough_shared = super::lean::pass() && inputs[2].texture.as_raw() == inputs[1].texture.as_raw();
    let words = constants(
        render,
        view,
        hit.is_some(),
        color.is_some(),
        super::sources::far(),
        rough_shared,
        water.map(|w| w.turn),
        spark_enabled(),
    );
    let writes: Vec<&ID3D12Resource> = present.into_iter().flatten().collect();
    run(list, (&made.root, &made.pso), &table, &words, &writes);
    drop(writes);
    Ok(outputs)
}

const GUIDES: [Guide; 5] = [Guide::Albedo, Guide::Specular, Guide::Normals, Guide::Hit, Guide::Reactive];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convert_hlsl_compiles_for_default_kinds() {
        let map = Map::parse(super::super::BUILT_IN).unwrap();
        let source = format!("{}{SOURCE}", Kinds::of(&map).defines());
        for entry in [windows::core::s!("main"), windows::core::s!("keep_water")] {
            let code = crate::host::compile(&source, entry, windows::core::s!("cs_5_1"))
                .expect("RR convert HLSL must compile under FXC cs_5_1");
            assert!(!code.is_empty());
        }
    }

    fn block_after(header: &str) -> &'static str {
        let start = SOURCE.find(header).unwrap_or_else(|| panic!("no `{header}` in the shader")) + header.len();
        let mut depth = 1;
        for (i, c) in SOURCE[start..].char_indices() {
            match c {
                '{' => depth += 1,
                '}' if depth == 1 => return &SOURCE[start..start + i],
                '}' => depth -= 1,
                _ => {}
            }
        }
        panic!("`{header}` block never closes")
    }

    #[test]
    fn optional_guides_are_written_only_when_their_input_is_there() {
        for (flag, write) in [
            ("if ((flags & 1u) != 0u) {", "hit_out[id.xy] ="),
            ("if ((flags & 2u) != 0u) {", "reactive_out[id.xy] ="),
        ] {
            assert_eq!(SOURCE.matches(write).count(), 1, "`{write}` once in the shader");
            assert!(block_after(flag).contains(write), "`{write}` sits under `{flag}`");
        }
    }

    #[test]
    fn water_overlay_and_turn_flags_match_shader() {
        let water_block = block_after("void water(uint2 pixel) {");
        let (before, after) = water_block.split_once("return;").unwrap();
        assert!(before.contains("(bits >> 6) == ((flags >> 6) & 3u)"));
        assert!(!before.contains("_out["));
        assert_eq!(after.matches("_out[pixel] =").count(), 4);
        assert_eq!(constants([1280, 720], None, true, true, true, true, Some(2), true)[15], 1 | 2 | 4 | 8 | 16 | (2 << 6) | FLAG_SPARK);
        assert_eq!(constants([1280, 720], None, false, false, false, false, Some(5), true)[15], 16 | (1 << 6));
        assert_eq!(constants([1280, 720], None, false, true, false, false, None, false)[15], FLAG_REACTIVE);
        assert_eq!(constants([1280, 720], None, false, true, false, false, None, true)[15], FLAG_REACTIVE | FLAG_SPARK);
    }

    #[test]
    fn oct24_extracts_x_from_low_12_bits_and_y_from_high_12_bits() {
        assert!(SOURCE.contains("float2((float)(p & 0xfff), (float)((p >> 12) & 0xfff))"));
        let decode = |gba: [u8; 3]| -> [f32; 3] {
            let p = u32::from(gba[0]) | (u32::from(gba[1]) << 8) | (u32::from(gba[2]) << 16);
            let ex = (p & 0xfff) as f32 / 2047.5 - 1.0;
            let ey = ((p >> 12) & 0xfff) as f32 / 2047.5 - 1.0;
            let mut n = [ex, ey, 1.0 - ex.abs() - ey.abs()];
            let t = (-n[2]).clamp(0.0, 1.0);
            n[0] -= if n[0] >= 0.0 { t } else { -t };
            n[1] -= if n[1] >= 0.0 { t } else { -t };
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            [n[0] / len, n[1] / len, n[2] / len]
        };
        let xq = 3071u32;
        let yq = 1024u32;
        let p = xq | (yq << 12);
        let gba = [(p & 0xff) as u8, ((p >> 8) & 0xff) as u8, ((p >> 16) & 0xff) as u8];
        let n = decode(gba);
        assert!(n[0] > 0.4 && n[1] < -0.4 && n[2] < 0.1);
    }

    fn slot(ring: &mut Option<Ring<(u32, usize)>>, made: &mut u32) -> Option<((u32, usize), usize, Arc<()>)> {
        ring_slot(ring, |slots| {
            *made += 1;
            Ok::<_, ()>((*made, slots))
        })
        .unwrap()
    }

    #[test]
    fn ring_holds_all_twenty_views_a_slot() {
        assert_eq!(VIEWS, 20);
        assert_eq!(ring_descriptors(RING_SLOTS), 20 * RING_SLOTS as u32);
        assert_eq!(ring_descriptors(2 * RING_SLOTS), 40 * RING_SLOTS as u32);
    }

    #[test]
    fn a_slot_starts_a_whole_slot_of_views_after_the_one_before() {
        let step = 32;
        assert_eq!(slot_offset(0, step), 0);
        assert_eq!(slot_offset(1, step), 20 * 32);
        assert_eq!(slot_offset(RING_SLOTS - 1, step), (RING_SLOTS - 1) * 20 * 32);
    }

    #[test]
    fn one_heap_serves_every_frame_once_each_list_has_run() {
        let (mut ring, mut made) = (None, 0);
        let mut slots = Vec::new();
        for _ in 0..40 {
            let (heap, at, token) = slot(&mut ring, &mut made).expect("a slot");
            assert_eq!(heap, (1, RING_SLOTS));
            slots.push(at);
            drop(token);
        }
        assert_eq!(made, 1);
        let walk: Vec<usize> = (0..40).map(|i| i % RING_SLOTS).collect();
        assert_eq!(slots, walk);
    }

    #[test]
    fn a_slot_a_list_still_holds_is_never_handed_out() {
        let (mut ring, mut made) = (None, 0);
        let mut flying: Vec<(usize, Arc<()>)> = Vec::new();
        for _ in 0..RING_SLOTS * 4 {
            let (_, at, token) = slot(&mut ring, &mut made).expect("a slot");
            assert!(flying.iter().all(|(s, _)| *s != at));
            flying.push((at, token));
            if flying.len() > 3 {
                flying.remove(0);
            }
        }
        assert_eq!(made, 1);
    }

    #[test]
    fn every_slot_held_grows_the_ring_into_a_new_heap() {
        let (mut ring, mut made) = (None, 0);
        let held: Vec<_> = (0..RING_SLOTS).map(|_| slot(&mut ring, &mut made).expect("a slot")).collect();
        assert!(held.iter().all(|(heap, _, _)| *heap == (1, RING_SLOTS)));
        let (heap, at, _token) = slot(&mut ring, &mut made).expect("a slot of a grown ring");
        assert_eq!(heap, (2, 2 * RING_SLOTS));
        assert_eq!(at, 0);
        assert!(held.iter().all(|(_, _, token)| Arc::strong_count(token) == 1));
    }

    #[test]
    fn the_ring_stops_growing_at_its_most() {
        let (mut ring, mut made) = (None, 0);
        let mut held = Vec::new();
        while let Some(taken) = slot(&mut ring, &mut made) {
            held.push(taken);
            assert!(held.len() <= 2 * RING_MOST);
        }
        let largest = held.iter().map(|((_, slots), _, _)| *slots).max();
        assert_eq!(largest, Some(RING_MOST));
    }

    fn fill_counted(
        held: &mut Option<Targets<(Guide, u32)>>,
        size: [u32; 2],
        want: [bool; 2],
        made: &mut Vec<Guide>,
    ) -> Outputs<(Guide, u32)> {
        fill(held, size, want, |g| {
            made.push(g);
            Ok::<_, ()>((g, made.len() as u32))
        })
        .unwrap()
    }

    #[test]
    fn no_hit_distance_or_colour_makes_only_the_three_guides() {
        let (mut held, mut made) = (None, Vec::new());
        let out = fill_counted(&mut held, [1920, 1080], [false, false], &mut made);
        assert_eq!(made, [Guide::Albedo, Guide::Specular, Guide::Normals]);
        assert!(out.hit.is_none() && out.reactive.is_none());
    }

    #[test]
    fn an_optional_target_is_made_when_first_asked_and_kept_while_unasked() {
        let (mut held, mut made) = (None, Vec::new());
        fill_counted(&mut held, [1920, 1080], [false, false], &mut made);
        let asked = fill_counted(&mut held, [1920, 1080], [true, true], &mut made);
        assert_eq!(made[3..], [Guide::Hit, Guide::Reactive]);
        let unasked = fill_counted(&mut held, [1920, 1080], [false, false], &mut made);
        assert!(unasked.hit.is_none() && unasked.reactive.is_none());
        let again = fill_counted(&mut held, [1920, 1080], [true, false], &mut made);
        assert_eq!(made.len(), 5);
        assert_eq!(again.hit, asked.hit);
        assert!(again.reactive.is_none());
    }

    #[test]
    fn a_new_render_size_makes_the_targets_again() {
        let (mut held, mut made) = (None, Vec::new());
        let first = fill_counted(&mut held, [1920, 1080], [true, false], &mut made);
        let second = fill_counted(&mut held, [2560, 1440], [false, false], &mut made);
        assert_eq!(made[4..], [Guide::Albedo, Guide::Specular, Guide::Normals]);
        assert_ne!(first.albedo, second.albedo);
        let third = fill_counted(&mut held, [2560, 1440], [true, false], &mut made);
        assert_eq!(made.last(), Some(&Guide::Hit));
        assert_ne!(third.hit, first.hit);
    }

    #[test]
    fn shader_avoids_sm5_isfinite_and_embedded_root_signature() {
        let code: String = super::SOURCE.lines().filter(|l| !l.trim_start().starts_with("//")).collect();
        assert!(!code.contains("isfinite("));
        assert!(!code.contains("[RootSignature("));
        assert!(!include_str!("convert.rs").split("#[cfg(test)]").next().unwrap().contains("record_legacy_transitions"));
        assert!(!include_str!("convert.rs").split("#[cfg(test)]").next().unwrap().contains(".ResourceBarrier("));
        assert!(code.contains("specular = x2 * (2.0 - specular);"));
        assert!(!code.contains("specular = x2 * (2.0 - x2);"));
        let unwritten_at = code.find("!any(normal_texel.gba) && !any(albedo.rgb) && !any(specular.rgb)")
            .expect("OCT24 sky check must inspect normal_texel.gba");
        let hit_at = code.find("hit_out[id.xy] = unwritten ? 65504.0 : min(distance_guide(hit_in, id.xy), 65504.0);")
            .expect("hit_out must clamp to 65504.0 for unwritten sky");
        assert!(hit_at > unwritten_at, "hit_out write must run after computing unwritten");
    }

    #[test]
    fn convert_hlsl_compiles_for_non_oct24_as_well() {
        let mut kinds = Kinds::of(&Map::parse(super::super::BUILT_IN).unwrap());
        kinds.oct24 = false;
        let source = format!("{}{SOURCE}", kinds.defines());
        let code = crate::host::compile(&source, windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .expect("non-OCT24 RR convert HLSL must compile under FXC cs_5_1");
        assert!(!code.is_empty());
    }

    #[test]
    fn host_root_signature_matches_constants_srvs_and_uavs() {
        let r = ranges();
        assert_eq!(r[0].RangeType, D3D12_DESCRIPTOR_RANGE_TYPE_SRV);
        assert_eq!(r[0].NumDescriptors, SRVS);
        assert_eq!(r[0].OffsetInDescriptorsFromTableStart, 0);
        assert_eq!(r[1].RangeType, D3D12_DESCRIPTOR_RANGE_TYPE_UAV);
        assert_eq!(r[1].NumDescriptors, UAVS);
        assert_eq!(r[1].OffsetInDescriptorsFromTableStart, SRVS);
        let p = params(&r);
        assert_eq!(p.len(), 2);
        assert_eq!(p[0].ParameterType, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS);
        // SAFETY: parameter 0 is initialized as `Constants`.
        assert_eq!(unsafe { p[0].Anonymous.Constants.Num32BitValues }, ROOT_WORDS);
        assert_eq!(p[1].ParameterType, D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE);
    }
}
