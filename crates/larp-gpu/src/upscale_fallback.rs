//! Bilinear fallback upscaler (ported from `darner`, GPL-3.0-or-later):
//! when DLSS / NGX refuses a feature for the requested render/output sizes,
//! stretches the render subrect bilinearly into the output texture so the
//! 3D picture keeps moving instead of freezing behind moving UI.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::s;

use crate::host::Host;

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=8, b0), DescriptorTable(SRV(t0), UAV(u0))"
Texture2D<float4> source : register(t0);
RWTexture2D<float4> output : register(u0);
cbuffer Sizes : register(b0) {
    float2 scale;
    uint2 size;
    float2 low;
    float2 high;
};
float4 clean_tap(int2 p, int2 hi) {
    int2 q = clamp(p, int2(0, 0), hi);
    float4 c = source.Load(int3(q, 0));
    // Bitwise IEEE-754 finite check (`A-21`, `20-tequila @ 7d757965`): zero NaN/Inf and
    // non-positive RGB, and cap finite RGB at 65000.0 so +Inf never turns into bloom-washing
    // light and never poisons neighboring bilinear taps into black holes.
    uint4 bad = (asuint(c) & 0x7F800000u) == 0x7F800000u;
    return float4(
        (bad.x == 0u && c.x > 0.0) ? min(c.x, 65000.0) : 0.0,
        (bad.y == 0u && c.y > 0.0) ? min(c.y, 65000.0) : 0.0,
        (bad.z == 0u && c.z > 0.0) ? min(c.z, 65000.0) : 0.0,
        (bad.w == 0u) ? saturate(c.w) : 0.0
    );
}
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void cs(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= size)) return;
    uint src_w, src_h;
    source.GetDimensions(src_w, src_h);
    float2 dim = float2(src_w, src_h);
    float2 uv = clamp((float2(id.xy) + 0.5) / float2(size) * scale, low, high);
    float2 texel = uv * dim - 0.5;
    int2 p0 = (int2)floor(texel);
    float2 f = texel - floor(texel);
    int2 hi = clamp((int2)floor(high * dim), int2(0, 0), int2((int)src_w - 1, (int)src_h - 1));
    float4 c00 = clean_tap(p0, hi);
    float4 c10 = clean_tap(p0 + int2(1, 0), hi);
    float4 c01 = clean_tap(p0 + int2(0, 1), hi);
    float4 c11 = clean_tap(p0 + int2(1, 1), hi);
    output[id.xy] = lerp(lerp(c00, c10, f.x), lerp(c01, c11, f.x), f.y);
}
"#;

const RING: u32 = 32;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    views: ID3D12DescriptorHeap,
    step: u32,
    next: u32,
}
// SAFETY: D3D12 objects are free-threaded; `next` is behind the mutex.
unsafe impl Send for Pass {}

static PASS: Mutex<Option<Pass>> = Mutex::new(None);
static RAN: AtomicU64 = AtomicU64::new(0);

/// Whether the bilinear fallback pass is enabled (`LARP_UPSCALE_FALLBACK!=0`).
pub(crate) fn enabled() -> bool {
    std::env::var_os("LARP_UPSCALE_FALLBACK").is_none_or(|v| v != "0")
}

/// Records the bilinear fallback pass in place of a refused DLSS dispatch.
pub(crate) fn instead_of_dlss(
    list: &ID3D12GraphicsCommandList,
    colour: &ID3D12Resource,
    render: [u32; 2],
    output: &ID3D12Resource,
    size: [u32; 2],
) -> bool {
    if render.contains(&0) || size.contains(&0) || !enabled() {
        return false;
    }
    let Some(host) = crate::host::host() else { return false };
    if !record(host, list, colour, render, output, size) {
        return false;
    }
    let n = RAN.fetch_add(1, Relaxed) + 1;
    if n == 1 || n.is_power_of_two() {
        tracing::info!(
            n,
            ?render,
            ?size,
            "fallback upscaling (bilinear): DLSS took none at these sizes (LARP_UPSCALE_FALLBACK=0 off)"
        );
    }
    true
}

fn compile() -> windows::core::Result<ID3DBlob> {
    let mut code: Option<ID3DBlob> = None;
    // SAFETY: source and entry names live through the call.
    unsafe {
        D3DCompile(
            SOURCE.as_ptr().cast(),
            SOURCE.len(),
            s!("upscale_fallback"),
            None,
            None,
            s!("cs"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            None,
        )?;
    }
    code.ok_or_else(windows::core::Error::empty)
}

impl Pass {
    fn new(host: &Host) -> windows::core::Result<Pass> {
        let cs = compile()?;
        // SAFETY: compiled blob bytes alive through D3D12 creation calls.
        unsafe {
            let bytes = std::slice::from_raw_parts(cs.GetBufferPointer().cast::<u8>(), cs.GetBufferSize());
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, bytes)?;
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: cs.GetBufferPointer(),
                    BytecodeLength: cs.GetBufferSize(),
                },
                ..Default::default()
            };
            let pso = host.device.CreateComputePipelineState(&desc)?;
            let views = host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 2 * RING,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
            let step = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            Ok(Pass { root, pso, views, step, next: 0 })
        }
    }
}

pub(crate) fn store_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format.0 {
        1 | 2 => DXGI_FORMAT_R32G32B32A32_FLOAT,
        9 | 10 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        23 | 24 => DXGI_FORMAT_R10G10B10A2_UNORM,
        26 => DXGI_FORMAT_R11G11B10_FLOAT,
        27 | 28 => DXGI_FORMAT_R8G8B8A8_UNORM,
        _ => return None,
    })
}

pub(crate) fn read_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    store_format(format).or(match format.0 {
        29 | 87 | 91 => Some(format),
        90 => Some(DXGI_FORMAT_B8G8R8A8_UNORM),
        _ => None,
    })
}

pub(crate) fn record(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    source: &ID3D12Resource,
    render: [u32; 2],
    output: &ID3D12Resource,
    size: [u32; 2],
) -> bool {
    // SAFETY: live resources.
    let (s, o) = unsafe { (source.GetDesc(), output.GetDesc()) };
    let (Some(read), Some(store)) = (read_format(s.Format), store_format(o.Format)) else {
        return false;
    };
    if s.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || o.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS != D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
    {
        return false;
    }
    let mut pass = PASS.lock().unwrap_or_else(|e| e.into_inner());
    if pass.is_none() {
        match Pass::new(host) {
            Ok(p) => *pass = Some(p),
            Err(e) => {
                tracing::warn!(error = %e, "fallback upscaling: the pass was not made");
                return false;
            }
        }
    }
    let Some(p) = pass.as_mut() else { return false };
    let slot = p.next % RING;
    p.next = p.next.wrapping_add(1);
    let size = [size[0].min(o.Width as u32), size[1].min(o.Height)];
    let scale = [render[0] as f32 / s.Width as f32, render[1] as f32 / s.Height as f32].map(|v| v.clamp(0.0, 1.0));
    let texels = [s.Width as f32, s.Height as f32];
    let low = texels.map(|t| 0.5 / t);
    let high = [0, 1].map(|i| ((render[i] as f32 - 0.5) / texels[i]).max(low[i]));
    let constants = [
        scale[0].to_bits(),
        scale[1].to_bits(),
        size[0],
        size[1],
        low[0].to_bits(),
        low[1].to_bits(),
        high[0].to_bits(),
        high[1].to_bits(),
    ];
    // SAFETY: open list, live resources, uncontended ring descriptor slot.
    unsafe {
        let cpu = p.views.GetCPUDescriptorHandleForHeapStart();
        let gpu = p.views.GetGPUDescriptorHandleForHeapStart();
        let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + ((2 * slot + i) * p.step) as usize };
        let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: read,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
            },
        };
        host.device.CreateShaderResourceView(source, Some(&srv), at(0));
        let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: store,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV::default() },
        };
        host.device.CreateUnorderedAccessView(output, None, Some(&uav), at(1));
        list.SetDescriptorHeaps(&[Some(p.views.clone())]);
        list.SetComputeRootSignature(&p.root);
        list.SetPipelineState(&p.pso);
        list.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
        list.SetComputeRootDescriptorTable(
            1,
            D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu.ptr + u64::from(2 * slot * p.step) },
        );
        list.Dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        crate::barriers::uav_enhanced(list, None, crate::barriers::SYNC_ALL_SHADING);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_map_typeless_and_reject_srgb_uav() {
        assert_eq!(store_format(DXGI_FORMAT_R16G16B16A16_TYPELESS), Some(DXGI_FORMAT_R16G16B16A16_FLOAT));
        assert_eq!(store_format(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB), None);
        assert_eq!(read_format(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB), Some(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB));
        assert_eq!(read_format(DXGI_FORMAT_B8G8R8A8_TYPELESS), Some(DXGI_FORMAT_B8G8R8A8_UNORM));
    }

    #[test]
    fn shader_uses_bitwise_finite_check_and_per_tap_load() {
        assert!(!SOURCE.contains("isfinite("));
        assert!(!SOURCE.contains("isnan("));
        assert!(!SOURCE.contains("isinf("));
        assert!(!SOURCE.contains("SampleLevel("));
        assert!(SOURCE.contains("0x7F800000u"));
        assert!(SOURCE.contains("65000.0"));
        assert!(SOURCE.contains("source.Load("));
    }

    #[test]
    fn shader_compiles_cs_5_1() {
        let blob = compile().expect("upscale_fallback cs_5_1 must compile");
        // SAFETY: `D3DCompile` returned a live `ID3DBlob`.
        assert!(unsafe { blob.GetBufferSize() } > 64);
    }
}
