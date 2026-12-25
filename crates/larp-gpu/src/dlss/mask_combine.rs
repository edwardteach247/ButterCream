//! Internal D3D12 compute combiner for `DLSS.Input.Bias.Current.Color.Mask` from the title's
//! `reactive` (`0xD8`) and/or `transparency_and_composition` (`0x108`) in
//! `FfxApiDispatchDescUpscale`. Writes the DLSS Programming Guide §3.15 binary mask
//! (`max(reactive, transparency_and_composition) >= 0.5 ? 1.0 : 0.0`) into a
//! pooled ring of `R8_UNORM` textures with proper `NON_PIXEL_SHADER_RESOURCE <-> UNORDERED_ACCESS`
//! barriers (zero `larp-shader` edits).
//!
//! Ported from `57-larp-more-better` `v0.7.0-experimental` (`862f596`, GPL-3.0-or-later),
//! gated strictly opt-in behind `LARP_DLSS_MASK_COMBINE=1` (default OFF).

use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, s};

const GROUP: u32 = 8;
const RING: usize = 3;
const HEAPS: usize = 8;
const VIEWS: u32 = 3;
const REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
const TRANSPARENCY_ALPHA: u32 = 1;
const NO_REACTIVE: u32 = 2;
const NO_TRANSPARENCY: u32 = 4;

const ROOT: &str = "RootConstants(num32BitConstants=7, b0), DescriptorTable(SRV(t0, numDescriptors=2), UAV(u0, numDescriptors=1))";

const SOURCE: &str = r#"
cbuffer Constants : register(b0)
{
    uint width;
    uint height;
    uint r_max_x;
    uint r_max_y;
    uint t_max_x;
    uint t_max_y;
    uint flags;
};
static const uint TRANSPARENCY_ALPHA = 1u;
static const uint NO_REACTIVE = 2u;
static const uint NO_TRANSPARENCY = 4u;
Texture2D<float4> reactive_in : register(t0);
Texture2D<float4> transparency_in : register(t1);
RWTexture2D<unorm float> mask_out : register(u0);

float clean_mask(float v)
{
    // Bitwise IEEE-754 finite check (SM 5 under Wine/vkd3d-shader lacks SM 6 isfinite).
    return ((asuint(v) & 0x7f800000u) != 0x7f800000u) ? saturate(v) : 0.0;
}

[RootSignature(LARP_MASK_ROOT)]
[numthreads(8, 8, 1)]
void larp_dlss_mask_combine(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= width || id.y >= height)
        return;
    uint2 rq = min(id.xy, uint2(r_max_x, r_max_y));
    uint2 tq = min(id.xy, uint2(t_max_x, t_max_y));
    float r = (flags & NO_REACTIVE) != 0u ? 0.0 : clean_mask(reactive_in.Load(int3(rq, 0)).x);
    float4 ts = transparency_in.Load(int3(tq, 0));
    float t = (flags & NO_TRANSPARENCY) != 0u ? 0.0 : clean_mask(ts.x);
    if ((flags & (TRANSPARENCY_ALPHA | NO_TRANSPARENCY)) == TRANSPARENCY_ALPHA)
        t = max(t, clean_mask(ts.w));
    mask_out[id.xy] = max(r, t) >= 0.5 ? 1.0 : 0.0;
}
"#;

/// `LARP_DLSS_MASK_COMBINE` (default OFF; `1`/`on`/`true`/`yes` enables the
/// DLSS §3.15 reactive/transparency binary mask combiner).
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_enabled(std::env::var("LARP_DLSS_MASK_COMBINE").ok().as_deref())
    })
}

fn parse_enabled(raw: Option<&str>) -> bool {
    matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true" | "yes")
    )
}

pub(super) fn source() -> String {
    format!("#define LARP_MASK_ROOT \"{ROOT}\"\n{SOURCE}")
}

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

static MADE: OnceLock<Option<Pass>> = OnceLock::new();

struct RingPool {
    size: [u32; 2],
    next: usize,
    textures: [ID3D12Resource; RING],
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for RingPool {}
// SAFETY: as above.
unsafe impl Sync for RingPool {}

static POOL: Mutex<Option<Arc<RingPool>>> = Mutex::new(None);
struct Heaps(Vec<ID3D12DescriptorHeap>);
// SAFETY: D3D12 descriptor heaps are free-threaded when indexed round-robin.
unsafe impl Send for Heaps {}
static HEAP_LIST: Mutex<Heaps> = Mutex::new(Heaps(Vec::new()));
static NEXT_HEAP: AtomicUsize = AtomicUsize::new(0);

/// Retires pooled `R8_UNORM` mask textures via the host GPU fence when upscaler contexts drop.
pub(super) fn clear() {
    if let Some(old) = POOL.lock().unwrap_or_else(|e| e.into_inner()).take() {
        crate::host::retire(old);
    }
}

fn make_for_device(device: &ID3D12Device) -> Option<Pass> {
    let code = match crate::host::compile(&source(), s!("larp_dlss_mask_combine"), s!("cs_5_1")) {
        Ok(code) => code,
        Err(e) => {
            tracing::warn!(error = %e, "DLSS: reactive/transparency mask combiner shader did not compile");
            return None;
        }
    };
    // SAFETY: bytecode contains embedded root signature.
    let made = unsafe {
        device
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
                let pso = device.CreateComputePipelineState::<ID3D12PipelineState>(&desc)?;
                Ok(Pass { root, pso })
            })
    };
    match made {
        Ok(pass) => Some(pass),
        Err(e) => {
            tracing::warn!(error = %e, "DLSS: reactive/transparency mask combiner PSO was not made");
            None
        }
    }
}

fn pass(device: &ID3D12Device) -> Option<&'static Pass> {
    MADE.get_or_init(|| make_for_device(device)).as_ref()
}

/// Maps a mask texture's `DXGI_FORMAT` to `(srv_format, has_alpha_channel)`.
pub(super) fn srv_format_and_alpha(format: DXGI_FORMAT) -> Option<(DXGI_FORMAT, bool)> {
    Some(match format {
        DXGI_FORMAT_R8_TYPELESS | DXGI_FORMAT_R8_UNORM => (DXGI_FORMAT_R8_UNORM, false),
        DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_R16_FLOAT => (DXGI_FORMAT_R16_FLOAT, false),
        DXGI_FORMAT_R16_UNORM => (DXGI_FORMAT_R16_UNORM, false),
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_R32_FLOAT => (DXGI_FORMAT_R32_FLOAT, false),
        DXGI_FORMAT_R8G8_TYPELESS | DXGI_FORMAT_R8G8_UNORM => (DXGI_FORMAT_R8G8_UNORM, false),
        DXGI_FORMAT_R16G16_TYPELESS | DXGI_FORMAT_R16G16_FLOAT => (DXGI_FORMAT_R16G16_FLOAT, false),
        DXGI_FORMAT_R16G16_UNORM => (DXGI_FORMAT_R16G16_UNORM, false),
        DXGI_FORMAT_R32G32_TYPELESS | DXGI_FORMAT_R32G32_FLOAT => (DXGI_FORMAT_R32G32_FLOAT, false),
        DXGI_FORMAT_R11G11B10_FLOAT => (DXGI_FORMAT_R11G11B10_FLOAT, false),
        DXGI_FORMAT_R8G8B8A8_TYPELESS
        | DXGI_FORMAT_R8G8B8A8_UNORM
        | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => (DXGI_FORMAT_R8G8B8A8_UNORM, true),
        DXGI_FORMAT_B8G8R8A8_TYPELESS
        | DXGI_FORMAT_B8G8R8A8_UNORM
        | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => (DXGI_FORMAT_B8G8R8A8_UNORM, true),
        DXGI_FORMAT_R10G10B10A2_TYPELESS | DXGI_FORMAT_R10G10B10A2_UNORM => {
            (DXGI_FORMAT_R10G10B10A2_UNORM, true)
        }
        DXGI_FORMAT_R16G16B16A16_TYPELESS | DXGI_FORMAT_R16G16B16A16_FLOAT => {
            (DXGI_FORMAT_R16G16B16A16_FLOAT, true)
        }
        DXGI_FORMAT_R16G16B16A16_UNORM => (DXGI_FORMAT_R16G16B16A16_UNORM, true),
        DXGI_FORMAT_R32G32B32A32_TYPELESS | DXGI_FORMAT_R32G32B32A32_FLOAT => {
            (DXGI_FORMAT_R32G32B32A32_FLOAT, true)
        }
        _ => return None,
    })
}

fn valid_mask_desc(desc: &D3D12_RESOURCE_DESC) -> Option<(DXGI_FORMAT, bool, [u32; 2])> {
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.DepthOrArraySize == 0
        || desc.SampleDesc.Count != 1
        || (desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) != D3D12_RESOURCE_FLAG_NONE
        || desc.Width == 0
        || desc.Width > u64::from(u32::MAX)
        || desc.Height == 0
    {
        return None;
    }
    let (fmt, has_alpha) = srv_format_and_alpha(desc.Format)?;
    Some((fmt, has_alpha, [desc.Width as u32, desc.Height]))
}

fn make_mask_texture(device: &ID3D12Device, size: [u32; 2], track_hostmem: bool) -> Option<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0]),
        Height: size[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain committed resource creation in REST (`NON_PIXEL_SHADER_RESOURCE`).
    unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, REST, None, &mut made) }.ok()?;
    let made = made?;
    if track_hostmem {
        crate::hostmem::committed(crate::hostmem::Pool::Sharpen, &heap, &made);
        crate::residency::set_resource(device, &made, crate::residency::Priority::Critical);
    }
    Some(made)
}

fn acquire_output(device: &ID3D12Device, alloc_size: [u32; 2]) -> Option<(ID3D12Resource, Option<Arc<RingPool>>)> {
    let mut guard = POOL.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = guard.as_mut()
        && existing.size[0] >= alloc_size[0]
        && existing.size[1] >= alloc_size[1]
    {
        let idx = existing.next % RING;
        if let Some(inner) = Arc::get_mut(existing) {
            inner.next = inner.next.wrapping_add(1);
            return Some((inner.textures[idx].clone(), None));
        }
        let tex = existing.textures[idx].clone();
        let next_idx = existing.next.wrapping_add(1);
        let updated = Arc::new(RingPool {
            size: existing.size,
            next: next_idx,
            textures: existing.textures.clone(),
        });
        *guard = Some(updated);
        return Some((tex, None));
    }
    drop(guard);

    let t0 = make_mask_texture(device, alloc_size, true)?;
    let t1 = make_mask_texture(device, alloc_size, true)?;
    let t2 = make_mask_texture(device, alloc_size, true)?;
    let fresh = Arc::new(RingPool {
        size: alloc_size,
        next: 1,
        textures: [t0.clone(), t1, t2],
    });
    let mut guard = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let retired = guard.replace(fresh);
    Some((t0, retired))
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
    Some(heaps.0[NEXT_HEAP.fetch_add(1, Ordering::Relaxed) % HEAPS].clone())
}

/// Dispatches the binary `max(reactive, transparency) >= 0.5` mask onto `raw_list` into `out_tex`
/// (assumed in `REST` on entry and returned to `REST` via UAV->SRV barrier on exit).
unsafe fn dispatch_into(
    device: &ID3D12Device,
    raw_list: &ID3D12GraphicsCommandList,
    list7: &ID3D12GraphicsCommandList7,
    pass: &Pass,
    heap: &ID3D12DescriptorHeap,
    reactive: Option<&ID3D12Resource>,
    transparency: Option<&ID3D12Resource>,
    out_tex: &ID3D12Resource,
    render: [u32; 2],
) -> bool {
    if render[0] == 0 || render[1] == 0 {
        return false;
    }
    let Some(present) = reactive.or(transparency) else { return false };
    let (reactive_in, transparency_in) = (reactive.unwrap_or(present), transparency.unwrap_or(present));
    // SAFETY: live D3D12 resources provided by caller.
    let (r_desc, t_desc) = unsafe { (reactive_in.GetDesc(), transparency_in.GetDesc()) };
    let Some((r_fmt, _, r_size)) = valid_mask_desc(&r_desc) else { return false };
    let Some((t_fmt, t_has_alpha, t_size)) = valid_mask_desc(&t_desc) else { return false };
    let flags = if t_has_alpha { TRANSPARENCY_ALPHA } else { 0 }
        | if reactive.is_none() { NO_REACTIVE } else { 0 }
        | if transparency.is_none() { NO_TRANSPARENCY } else { 0 };

    let words: [u32; 7] = [
        render[0],
        render[1],
        r_size[0] - 1,
        r_size[1] - 1,
        t_size[0] - 1,
        t_size[1] - 1,
        flags,
    ];

    // SAFETY: writing views into an exclusive round-robin descriptor heap slot and recording CS + barriers.
    unsafe {
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let cpu = heap.GetCPUDescriptorHandleForHeapStart();
        let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + i * step };
        let srv_desc = |format: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
            },
        };
        device.CreateShaderResourceView(Some(reactive_in), Some(&srv_desc(r_fmt)), at(0));
        device.CreateShaderResourceView(Some(transparency_in), Some(&srv_desc(t_fmt)), at(1));
        let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R8_UNORM,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
            },
        };
        device.CreateUnorderedAccessView(Some(out_tex), None::<&ID3D12Resource>, Some(&uav_desc), at(2));

        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        crate::barriers::record_state_transitions7(list7, &[(out_tex, REST, uav)]);
        raw_list.SetDescriptorHeaps(&[Some(heap.clone())]);
        raw_list.SetComputeRootSignature(&pass.root);
        raw_list.SetPipelineState(&pass.pso);
        raw_list.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
        raw_list.SetComputeRootDescriptorTable(1, heap.GetGPUDescriptorHandleForHeapStart());
        raw_list.Dispatch(render[0].div_ceil(GROUP), render[1].div_ceil(GROUP), 1);
        crate::barriers::record_state_transitions7(list7, &[(out_tex, uav, REST)]);
    }
    true
}

/// Combines `reactive` (`0xD8`) and/or `transparency` (`0x108`) into a pooled binary `R8_UNORM` mask
/// texture on `list`, restoring title recording state afterwards and keeping the texture & heap alive on `list`.
pub(super) fn record(
    list: &crate::host::HostList,
    state: &mut crate::draw::State,
    reactive: Option<&ID3D12Resource>,
    transparency: Option<&ID3D12Resource>,
    render: [u32; 2],
    alloc_render: [u32; 2],
) -> Option<*mut c_void> {
    if render[0] == 0 || render[1] == 0 || (reactive.is_none() && transparency.is_none()) {
        return None;
    }
    let host = crate::host::host()?;
    let device = &host.device;
    let pass = pass(device)?;
    let alloc_size = [alloc_render[0].max(render[0]), alloc_render[1].max(render[1])];
    let (out_tex, retired) = acquire_output(device, alloc_size)?;
    if let Some(old) = retired {
        crate::host::retire(old);
    }
    let heap = acquire_heap(device)?;
    crate::barriers::loom_work(list);
    list.mark_gpu_work();
    list.materialize_pod_prefix(crate::host::frame_compiler::PodFallbackReason::Other);
    crate::cardzones::own(list, "layer: DLSS mask combine");
    // SAFETY: `list` is open; `reactive` and `transparency` are already in `NON_PIXEL_SHADER_RESOURCE`.
    let ok = unsafe {
        dispatch_into(device, &list.list, &list.list7, pass, &heap, reactive, transparency, &out_tex, render)
    };
    state.after_foreign(list);
    if !ok {
        return None;
    }
    let raw = out_tex.as_raw();
    list.keep(&out_tex);
    list.keep(&heap);
    Some(raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_combiner_defaults_off_compiles_and_maps_formats() {
        assert!(!parse_enabled(None));
        assert!(!parse_enabled(Some("")));
        assert!(!parse_enabled(Some("0")));
        assert!(!parse_enabled(Some("off")));
        assert!(parse_enabled(Some("1")));
        assert!(parse_enabled(Some(" on ")));
        assert!(parse_enabled(Some("TRUE")));

        let code = crate::host::compile(&source(), s!("larp_dlss_mask_combine"), s!("cs_5_1"))
            .expect("mask combiner HLSL must compile");
        assert!(!code.is_empty());
        assert!(!SOURCE.contains("isfinite("));
        assert_eq!(srv_format_and_alpha(DXGI_FORMAT_R8_UNORM), Some((DXGI_FORMAT_R8_UNORM, false)));
        assert_eq!(srv_format_and_alpha(DXGI_FORMAT_R8_TYPELESS), Some((DXGI_FORMAT_R8_UNORM, false)));
        assert_eq!(srv_format_and_alpha(DXGI_FORMAT_R16_FLOAT), Some((DXGI_FORMAT_R16_FLOAT, false)));
        assert_eq!(
            srv_format_and_alpha(DXGI_FORMAT_R8G8B8A8_TYPELESS),
            Some((DXGI_FORMAT_R8G8B8A8_UNORM, true))
        );
        assert_eq!(srv_format_and_alpha(DXGI_FORMAT_UNKNOWN), None);
    }
}
