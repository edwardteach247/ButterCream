//! The decode pass of DLSS Ray Reconstruction's guides (`crate::gbuffer`):
//! the title's G-buffer holds its albedo as sRGB, its normal as 24-bit
//! octahedral bytes beside smoothness, and its specular albedo encoded; ray
//! reconstruction takes linear albedo (no sRGB formats), world normals in
//! `[-1, 1]` with roughness in their alpha (packed) and linear specular
//! albedo. A compute shader of ours, recorded on the host list just before
//! the evaluation, writes the three into textures of ours (RGBA16F, the
//! G-buffer's size), which are handed over in place of the targets. Ported
//! from DropItLikeItsHot (`dilih-gpu` `streamline/rr_decode.rs`), the albedo
//! copy added.
//!
//! The math is here twice: in the shader, and in Rust (test only) to check
//! it against the title's encoding as its pixel shaders do it. Keep the two
//! alike.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, s};

/// A side of the square of pixels a thread group decodes.
const GROUP: u32 = 8;
/// Descriptor heaps in turn: one per evaluation, none rewritten while a
/// frame in flight may still read it.
const HEAPS: usize = 16;
/// Views in a heap: the three targets, then the three outputs.
const VIEWS: u32 = 6;

/// The state the outputs are in between passes and when handed over.
pub(crate) const READ: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATES(
    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0,
);

const ROOT: &str = "RootConstants(num32BitConstants=2, b0), DescriptorTable(SRV(t0, numDescriptors=3), UAV(u0, numDescriptors=3))";

const SOURCE: &str = r#"
cbuffer Constants : register(b0)
{
    uint width;
    uint height;
};
Texture2D<float4> albedo_in : register(t0);
Texture2D<float4> normals_in : register(t1);
Texture2D<float4> specular_in : register(t2);
RWTexture2D<float4> albedo_out : register(u0);
RWTexture2D<float4> normal_roughness_out : register(u1);
RWTexture2D<float4> specular_out : register(u2);

// The title's 24-bit octahedral normal: green, blue, alpha bytes; 12 bits
// of u, then 12 of v, low byte first.
float3 oct24(float4 t)
{
    uint3 b = (uint3)round(saturate(t.yzw) * 255.0);
    uint u = b.x | ((b.y & 15u) << 8);
    uint v = (b.y >> 4) | (b.z << 4);
    float2 e = float2(u, v) * (2.0 / 4095.0) - 1.0;
    float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
    float f = saturate(-n.z);
    n.x += n.x >= 0.0 ? -f : f;
    n.y += n.y >= 0.0 ? -f : f;
    return normalize(n);
}

[RootSignature(LARP_RR_ROOT)]
[numthreads(8, 8, 1)]
void larp_rr_decode(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= width || id.y >= height)
        return;
    albedo_out[id.xy] = float4(max(albedo_in[id.xy].rgb, 0.0), 1.0);
    float4 t = normals_in[id.xy];
    // Red holds smoothness.
    normal_roughness_out[id.xy] = float4(oct24(t), saturate(1.0 - t.x));
    float3 s = saturate(specular_in[id.xy].rgb);
    float3 a = 1.0 - s * s;
    specular_out[id.xy] = float4(1.0 - a * a, 1.0);
}
"#;

fn source() -> String {
    format!("#define LARP_RR_ROOT \"{ROOT}\"\n{SOURCE}")
}

/// The compiled pass.
struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

/// The pass once it is made; the first ask starts making it on a thread of
/// its own (until then the upscaling falls back to Super Resolution), and a
/// pass that fails to make stays absent (said once).
fn pass() -> Option<&'static Pass> {
    static MADE: OnceLock<Option<Pass>> = OnceLock::new();
    static STARTED: AtomicBool = AtomicBool::new(false);
    if let Some(made) = MADE.get() {
        return made.as_ref();
    }
    if !STARTED.swap(true, Ordering::AcqRel) {
        let spawned = std::thread::Builder::new()
            .name("larp-rr-decode-compile".into())
            .spawn(|| {
                let _ = MADE.set(make());
            });
        if spawned.is_err() {
            let _ = MADE.set(None);
        }
    }
    None
}

/// Starts making the pass (the upscaler was set to ray reconstruction).
pub(crate) fn prepare() {
    let _ = pass();
}

/// Whether the pass is made.
pub(crate) fn ready() -> bool {
    pass().is_some()
}

fn make() -> Option<Pass> {
    let host = crate::host::host()?;
    let code = match crate::host::compile(&source(), s!("larp_rr_decode"), s!("cs_5_1")) {
        Ok(code) => code,
        Err(e) => {
            tracing::warn!(error = %e, "DLSS Ray Reconstruction: the guide decode shader did not compile");
            return None;
        }
    };
    // SAFETY: the code's own bytes, the root signature inside it; plain creations.
    let made = unsafe {
        host.device
            .CreateRootSignature::<ID3D12RootSignature>(0, &code)
            .and_then(|root| {
                let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                };
                let pso = host
                    .device
                    .CreateComputePipelineState::<ID3D12PipelineState>(&desc)?;
                Ok(Pass { root, pso })
            })
    };
    match made {
        Ok(pass) => {
            tracing::info!("DLSS Ray Reconstruction: the guide decode pass is made");
            Some(pass)
        }
        Err(e) => {
            tracing::warn!(error = %e, "DLSS Ray Reconstruction: the guide decode pass was not made");
            None
        }
    }
}

/// Our outputs at a size: albedo, normals with roughness, specular albedo.
/// Every list that names them holds a share until it has run.
pub(crate) struct Outputs {
    size: [u32; 2],
    /// Format used for `albedo` and `specular` (`R11G11B10_FLOAT` when enabled & supported).
    guide_format: DXGI_FORMAT,
    pub albedo: ID3D12Resource,
    pub normal_roughness: ID3D12Resource,
    pub specular: ID3D12Resource,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Outputs {}
// SAFETY: as above.
unsafe impl Sync for Outputs {}

static OUTPUTS: Mutex<Option<Arc<Outputs>>> = Mutex::new(None);

/// Pooled 6-view descriptor heap keyed by its exact bound resources (`50-larp-nerr d0d2777`):
/// reuses views without per-frame `GetDesc()` or `Create*View()` while holding `ID3D12Resource`
/// refs so COM pointers cannot ABA-alias freed textures.
#[derive(Clone)]
struct HeapKey {
    inputs: [ID3D12Resource; 3],
    outputs: [ID3D12Resource; 3],
    albedo_srgb: bool,
}

impl HeapKey {
    fn same(&self, other: &HeapKey) -> bool {
        self.albedo_srgb == other.albedo_srgb
            && self.inputs.iter().zip(&other.inputs).all(|(a, b)| a.as_raw() == b.as_raw())
            && self.outputs.iter().zip(&other.outputs).all(|(a, b)| a.as_raw() == b.as_raw())
    }
}

struct GuideHeap {
    heap: ID3D12DescriptorHeap,
    key: Option<HeapKey>,
}

// SAFETY: D3D12 descriptor heaps and resources are free-threaded.
unsafe impl Send for GuideHeap {}

static FREE_HEAPS: Mutex<Vec<GuideHeap>> = Mutex::new(Vec::new());

impl GuideHeap {
    fn take(device: &ID3D12Device, key: &HeapKey) -> Result<(Self, bool), &'static str> {
        let mut free = FREE_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(at) = free.iter().position(|g| g.key.as_ref().is_some_and(|k| k.same(key))) {
            return Ok((free.swap_remove(at), true));
        }
        if let Some(g) = free.pop() {
            return Ok((g, false));
        }
        // SAFETY: plain shader-visible descriptor heap creation.
        let heap = unsafe {
            device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: VIEWS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
        }
        .map_err(|_| "no descriptor heap for the guide decode")?;
        Ok((GuideHeap { heap, key: None }, false))
    }
}

impl Drop for GuideHeap {
    fn drop(&mut self) {
        let mut free = FREE_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
        if free.len() < HEAPS {
            free.push(GuideHeap { heap: self.heap.clone(), key: self.key.clone() });
        }
    }
}

/// Drops cached outputs and pooled descriptor heaps on upscaler context replacement (`50-larp-nerr 0e8c2d3`).
pub(crate) fn reset() {
    let old_out = OUTPUTS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let old_heaps = std::mem::take(&mut *FREE_HEAPS.lock().unwrap_or_else(|e| e.into_inner()));
    drop(old_out);
    drop(old_heaps);
    crate::rr::hit::release();
}

pub(crate) fn output(
    device: &ID3D12Device,
    size: [u32; 2],
    format: DXGI_FORMAT,
) -> Result<ID3D12Resource, &'static str> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0]),
        Height: size[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation into our own out value.
    unsafe {
        device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, READ, None, &mut made)
    }
    .map_err(|_| "no texture for the decoded guides")?;
    let made = made.ok_or("no texture for the decoded guides")?;
    crate::hostmem::committed(crate::hostmem::Pool::Sharpen, &heap, &made);
    Ok(made)
}

fn parse_r11g11b10(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Whether `LARP_RR_DECODE_R11G11B10` permits compact `R11G11B10_FLOAT` for linear
/// `albedo` and `specular` outputs (default ON; `=0` restores `R16G16B16A16_FLOAT`).
fn want_r11g11b10() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_r11g11b10(std::env::var("LARP_RR_DECODE_R11G11B10").ok().as_deref()))
}

fn r11g11b10_uav_supported(device: &ID3D12Device) -> bool {
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: DXGI_FORMAT_R11G11B10_FLOAT,
        ..Default::default()
    };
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

fn albedo_specular_format(enabled: bool, supported: bool) -> DXGI_FORMAT {
    if enabled && supported {
        DXGI_FORMAT_R11G11B10_FLOAT
    } else {
        DXGI_FORMAT_R16G16B16A16_FLOAT
    }
}

/// Last decoded guide outputs matching `size`, if any (`crate::rrhold`).
pub(crate) fn last(size: [u32; 2]) -> Option<Arc<Outputs>> {
    OUTPUTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .filter(|o| o.size == size)
        .cloned()
}

/// A G-buffer target's format as the pass views it: its bytes as they are,
/// or decoded from sRGB for `srgb` (the albedo bound sRGB).
fn view_format(format: DXGI_FORMAT, srgb: bool) -> DXGI_FORMAT {
    match format {
        // (A UNORM texture cannot be viewed sRGB, nor bound so.)
        DXGI_FORMAT_R8G8B8A8_TYPELESS | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB if srgb => {
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        }
        DXGI_FORMAT_R8G8B8A8_TYPELESS | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => {
            DXGI_FORMAT_R8G8B8A8_UNORM
        }
        other => other,
    }
}

/// Validates that a G-buffer input texture is a plain non-MSAA 2D texture at
/// least as large as `size` with a non-unknown format before creating an SRV.
fn valid_input_desc(d: &D3D12_RESOURCE_DESC, size: [u32; 2]) -> bool {
    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && d.SampleDesc.Count == 1
        && d.Format != DXGI_FORMAT_UNKNOWN
        && d.Width >= u64::from(size[0])
        && d.Height >= size[1]
}

/// Records the decode of `inputs` (host textures of the albedo, normals and
/// specular targets, in a state a compute shader reads) into `list` for a
/// `size` scene. Leaves the list's heaps, root signature and pipeline
/// changed: the caller restores the title's state. The outputs are in
/// [`READ`] and held by `list`.
pub(crate) fn record(
    list: &crate::host::HostList,
    inputs: [&ID3D12Resource; 3],
    albedo_srgb: bool,
    size: [u32; 2],
) -> Result<Arc<Outputs>, &'static str> {
    if size[0] == 0 || size[1] == 0 {
        return Err("zero guide decode size");
    }
    let pass = pass().ok_or("the guide decode pass is not made (yet)")?;
    let host = crate::host::host().ok_or("no host device")?;
    let device = &host.device;
    let outputs = {
        let mut slot = OUTPUTS.lock().unwrap_or_else(|e| e.into_inner());
        match slot.as_ref().filter(|o| o.size == size) {
            Some(o) => o.clone(),
            None => {
                let guide_format = albedo_specular_format(want_r11g11b10(), r11g11b10_uav_supported(device));
                let made = Arc::new(Outputs {
                    size,
                    guide_format,
                    albedo: output(device, size, guide_format)?,
                    normal_roughness: output(device, size, DXGI_FORMAT_R16G16B16A16_FLOAT)?,
                    specular: output(device, size, guide_format)?,
                });
                static SAID_FMT: AtomicBool = AtomicBool::new(false);
                if !SAID_FMT.swap(true, Ordering::Relaxed) {
                    let bpp = if guide_format == DXGI_FORMAT_R11G11B10_FLOAT { 4u64 } else { 8u64 };
                    let pixels = u64::from(size[0]) * u64::from(size[1]);
                    let bytes_kb = (pixels * bpp * 2) >> 10;
                    let saved_kb = if bpp == 4 { (pixels * 4 * 2) >> 10 } else { 0 };
                    tracing::info!(
                        albedo_specular_format = if bpp == 4 { "R11G11B10_FLOAT" } else { "R16G16B16A16_FLOAT" },
                        width = size[0],
                        height = size[1],
                        bytes_kb,
                        saved_kb,
                        rr_decode_r11g11b10 = bpp == 4,
                        "DLSS Ray Reconstruction: guide decode albedo/specular targets allocated (LARP_RR_DECODE_R11G11B10=0 restores RGBA16F)"
                    );
                }
                // The old ones go once the lists that named them have run.
                *slot = Some(made.clone());
                made
            }
        }
    };
    let key = HeapKey {
        inputs: [inputs[0].clone(), inputs[1].clone(), inputs[2].clone()],
        outputs: [outputs.albedo.clone(), outputs.normal_roughness.clone(), outputs.specular.clone()],
        albedo_srgb,
    };
    let (mut heap, views_fit) = GuideHeap::take(device, &key)?;
    let input_formats = if !views_fit {
        let mut fmts = [DXGI_FORMAT_UNKNOWN; 3];
        for (i, input) in inputs.iter().enumerate() {
            // SAFETY: live D3D12 texture resource.
            let d = unsafe { input.GetDesc() };
            if !valid_input_desc(&d, size) {
                return Err("a G-buffer target is not a valid 2D guide texture");
            }
            fmts[i] = view_format(d.Format, i == 0 && albedo_srgb);
        }
        Some(fmts)
    } else {
        None
    };
    let words = size;
    let outs = [
        &outputs.albedo,
        &outputs.normal_roughness,
        &outputs.specular,
    ];
    let l = &list.list;
    // SAFETY: an open list; views of live textures in a pooled heap returned
    // only after command-list retirement (`list.hold(Box::new(heap))`); the
    // outputs go from READ to unordered access and back around the dispatch.
    unsafe {
        if let Some(fmts) = input_formats {
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                as usize;
            let cpu = heap.heap.GetCPUDescriptorHandleForHeapStart();
            let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: cpu.ptr + i * step,
            };
            for (i, input) in inputs.iter().enumerate() {
                let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: fmts[i],
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV {
                            MipLevels: 1,
                            ..Default::default()
                        },
                    },
                };
                device.CreateShaderResourceView(Some(*input), Some(&desc), at(i));
            }
            let out_formats = [
                outputs.guide_format,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                outputs.guide_format,
            ];
            for (i, out) in outs.iter().enumerate() {
                let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: out_formats[i],
                    ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_UAV {
                            MipSlice: 0,
                            PlaneSlice: 0,
                        },
                    },
                };
                device.CreateUnorderedAccessView(
                    Some(*out),
                    None::<&ID3D12Resource>,
                    Some(&desc),
                    at(3 + i),
                );
            }
            heap.key = Some(key);
        }
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let pre = outs.map(|o| (o, READ, uav));
        crate::barriers::record_state_transitions7(&list.list7, &pre);
        l.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
        l.SetComputeRootSignature(&pass.root);
        l.SetPipelineState(&pass.pso);
        l.SetComputeRoot32BitConstants(0, 2, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, heap.heap.GetGPUDescriptorHandleForHeapStart());
        l.Dispatch(size[0].div_ceil(GROUP), size[1].div_ceil(GROUP), 1);
        let post = outs.map(|o| (o, uav, READ));
        crate::barriers::record_state_transitions7(&list.list7, &post);
    }
    list.hold(Box::new(heap));
    list.hold(Box::new(outputs.clone()));
    if crate::rr::hit::wanted()
        && let Some(snap) = crate::rr::hit::newest()
        && snap.size[0] > 0
        && snap.size[1] > 0
    {
        list.keep(&snap.texture);
        list.hold(Box::new(snap.lease));
    }
    Ok(outputs)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shader's normal decode, in Rust.
    fn oct24(t: [f32; 4]) -> [f32; 3] {
        let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u32;
        let (b0, b1, b2) = (byte(t[1]), byte(t[2]), byte(t[3]));
        let u = b0 | ((b1 & 15) << 8);
        let v = (b1 >> 4) | (b2 << 4);
        let (mut x, mut y) = (
            u as f32 * (2.0 / 4095.0) - 1.0,
            v as f32 * (2.0 / 4095.0) - 1.0,
        );
        let z = 1.0 - x.abs() - y.abs();
        let f = (-z).clamp(0.0, 1.0);
        x += if x >= 0.0 { -f } else { f };
        y += if y >= 0.0 { -f } else { f };
        let l = (x * x + y * y + z * z).sqrt();
        [x / l, y / l, z / l]
    }

    /// The shader's specular decode of one channel.
    fn specular(t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        let a = 1.0 - t * t;
        1.0 - a * a
    }

    /// The title's encoding of a unit normal: octahedral, 12 bits an axis
    /// (`2047.5 * o + 2047.5`, truncated), as UNORM green, blue, alpha.
    fn title_oct24(n: [f32; 3]) -> [f32; 4] {
        let l1 = n[0].abs() + n[1].abs() + n[2].abs();
        let (x, y, z) = (n[0] / l1, n[1] / l1, n[2] / l1);
        let sign = |v: f32| if v >= 0.0 { 1.0 } else { -1.0 };
        let (ox, oy) = if z >= 0.0 {
            (x, y)
        } else {
            ((1.0 - y.abs()) * sign(x), (1.0 - x.abs()) * sign(y))
        };
        let bits = (2047.5 * ox + 2047.5) as u32 | ((2047.5 * oy + 2047.5) as u32) << 12;
        let byte = |shift: u32| ((bits >> shift) & 255) as f32 / 255.0;
        [0.0, byte(0), byte(8), byte(16)]
    }

    #[test]
    fn the_title_normals_come_back() {
        let n = 4000;
        let mut worst = 0.0f32;
        for i in 0..n {
            let z = 1.0 - 2.0 * (i as f32 + 0.5) / n as f32;
            let r = (1.0 - z * z).sqrt();
            let phi = i as f32 * 2.399_963;
            let d = [r * phi.cos(), r * phi.sin(), z];
            let back = oct24(title_oct24(d));
            let dot = (d[0] * back[0] + d[1] * back[1] + d[2] * back[2]).clamp(-1.0, 1.0);
            worst = worst.max(dot.acos());
        }
        // 12 bits an axis, truncated: within a fifth of a degree.
        assert!(worst < 0.003, "worst {worst} rad");
        assert!(oct24(title_oct24([0.0, 0.0, 1.0]))[2] > 0.9999);
        assert!(oct24(title_oct24([0.0, 0.0, -1.0]))[2] < -0.9999);
        // A cleared target decodes to a unit normal (straight down).
        assert!(oct24([0.0; 4])[2] < -0.9999);
    }

    #[test]
    fn specular_albedo_comes_back() {
        for i in 0..=100 {
            let f0 = i as f32 / 100.0;
            let stored = (1.0 - (1.0 - f0).sqrt()).sqrt();
            assert!((specular(stored) - f0).abs() < 1e-5, "{f0}");
        }
    }

    #[test]
    fn the_shader_matches_and_views_decode_srgb_albedo_only() {
        let s = source();
        assert!(s.contains(&format!("#define LARP_RR_ROOT \"{ROOT}\"")));
        assert!(
            s.contains("2.0 / 4095.0")
                && s.contains("(b.y & 15u) << 8")
                && s.contains("(b.z << 4)")
        );
        assert!(s.contains(&format!("[numthreads({GROUP}, {GROUP}, 1)]")));
        assert_eq!(
            view_format(DXGI_FORMAT_R8G8B8A8_TYPELESS, true),
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        );
        assert_eq!(
            view_format(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, false),
            DXGI_FORMAT_R8G8B8A8_UNORM
        );
        assert_eq!(
            view_format(DXGI_FORMAT_R8G8B8A8_TYPELESS, false),
            DXGI_FORMAT_R8G8B8A8_UNORM
        );
        assert_eq!(
            view_format(DXGI_FORMAT_R8G8B8A8_UNORM, true),
            DXGI_FORMAT_R8G8B8A8_UNORM
        );
        let mut d = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 640,
            Height: 368,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        assert!(valid_input_desc(&d, [640, 368]));
        assert!(!valid_input_desc(&d, [641, 368]));
        d.SampleDesc.Count = 4;
        assert!(!valid_input_desc(&d, [640, 368]));
        d.SampleDesc.Count = 1;
        d.Format = DXGI_FORMAT_UNKNOWN;
        assert!(!valid_input_desc(&d, [640, 368]));
        assert!(!s.contains("isfinite("));
        assert!(s.contains("max(albedo_in[id.xy].rgb, 0.0)"));
        assert!(parse_r11g11b10(None) && parse_r11g11b10(Some("")) && parse_r11g11b10(Some("1")) && parse_r11g11b10(Some("on")));
        assert!(!parse_r11g11b10(Some("0")) && !parse_r11g11b10(Some("off")) && !parse_r11g11b10(Some("FALSE")));
        assert_eq!(albedo_specular_format(true, true), DXGI_FORMAT_R11G11B10_FLOAT);
        assert_eq!(albedo_specular_format(true, false), DXGI_FORMAT_R16G16B16A16_FLOAT);
        assert_eq!(albedo_specular_format(false, true), DXGI_FORMAT_R16G16B16A16_FLOAT);
    }
}
