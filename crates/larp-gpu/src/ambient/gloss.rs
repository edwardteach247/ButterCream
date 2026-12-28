use super::*;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Layout {
    pub targets: [u32; 2],
    pub depth: u32,
}

pub(crate) fn layout(hash: &str, bytes: &[u8]) -> Option<Layout> {
    let has = |name: &[u8]| bytes.windows(name.len()).any(|s| s == name);
    match hash {
        "5053352ac4370ca1" | "3b4f6eb5edb79848" | "cf76630573822d04" | "2bed88a03a2f5558"
        | "34fb51b8a0312e82" | "2fc5d11ece80c884"
            if has(b"CS_ScreenProbes_TemporalResolve") =>
        {
            let at = if has(b"CS_ScreenProbes_TemporalResolve_CB") {
                168
            } else {
                160
            };
            Some(Layout {
                targets: [at, at],
                depth: 688,
            })
        }
        "0ffd3b911e35e7d0" | "6547aeeef562cc81" | "71883e40620a567a" | "3c9d23fa83d63d43"
        | "81c535cf85fd9fd5" | "4031c6c05fa7ec48" => {
            let targets = if has(b"CS_TemporalResolve2_Opaque") {
                [128, 144]
            } else if has(b"CS_TemporalResolve1_Opaque") {
                [136, 152]
            } else if has(b"CS_TemporalResolveOpaque") {
                [120, 136]
            } else {
                return None;
            };
            Some(Layout {
                targets,
                depth: 752,
            })
        }
        _ => None,
    }
}

/// Bit 1: rough-specular GI (`CS_ScreenProbes_TemporalResolve*`); bit 2: smooth
/// opaque reflections (`CS_TemporalResolve*Opaque*`). Off by default; `1` turns
/// both on, `rough` or `smooth` only that one.
fn parse(raw: Option<&str>) -> u8 {
    match raw.map(str::trim) {
        Some("0") | Some("off") => 0,
        Some("1") => 3,
        Some("rough") => 1,
        Some("smooth") => 2,
        // The smooth pass by default: it clears the sky sheen on glass objects
        // and leaves the outdoors seen through windows as it is; the rough pass
        // dimmed them and flickered near them, and alone does not fix glass.
        _ => 2,
    }
}
fn mode() -> u8 {
    static ON: OnceLock<u8> = OnceLock::new();
    *ON.get_or_init(|| parse(std::env::var("LARP_RT_OFF_GLOSS").ok().as_deref()))
}

/// Returns `(run_cache, run_clamp)` for a gloss layout (`is_rough` = `depth == 688`,
/// which carries the interior stencil SRV `(0, 464)`). In default `smooth` mode (`2`),
/// `depth == 688` still MUST run `cache_interior` so `mask[160*90]` is populated for
/// the smooth `depth == 752` pass (`GH #65/#67`).
fn pass_actions_for(rt_active: bool, mode: u8, is_rough: bool) -> (bool, bool) {
    if rt_active || mode == 0 {
        return (false, false);
    }
    if is_rough {
        (true, (mode & 1) != 0)
    } else {
        (false, (mode & 2) != 0)
    }
}

pub(crate) fn pass_actions(is_rough: bool) -> (bool, bool) {
    pass_actions_for(crate::rt::active(), mode(), is_rough)
}

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=4,b0),DescriptorTable(SRV(t0)),DescriptorTable(SRV(t1)),DescriptorTable(UAV(u0)),UAV(u1),UAV(u2)"
cbuffer Params : register(b0) { uint2 size; uint frame; uint rough; };
Texture2D<float> depth : register(t0);
Texture2D<uint2> stencil_tex : register(t1);
RWTexture2D<uint> target : register(u0);
RWStructuredBuffer<uint2> mask : register(u1);
RWStructuredBuffer<float4> room : register(u2);
static const uint2 grid = uint2(160,90);

float z_at(uint2 p) { return 0.1 / max(depth.Load(int3(p,0)),1e-7); }
bool inside(uint2 p) { return (stencil_tex.Load(int3(p,0)).g & 8u) != 0; }

[RootSignature(RS)]
[numthreads(8,8,1)]
void cache_interior(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= grid)) return;
    uint2 p = (id.xy*2+1)*size/(grid*2);
    float z = z_at(p);
    uint2 delta = max(size/(grid*3),1u);
    bool ok = z < 900 && inside(p) && inside(min(p+delta,size-1)) && inside(max(p,delta)-delta);
    mask[id.y*160+id.x] = uint2(asuint(z),ok ? frame : 0u);
}

float3 unpack(uint v) {
    return float3(v & 511, (v >> 9) & 511, (v >> 18) & 511) * exp2(float(v >> 27) - 24.0);
}
uint pack(float3 c) {
    c = clamp(c,0.0,65408.0);
    float peak = max(c.r,max(c.g,c.b));
    int e = clamp(int(floor(log2(max(peak,1e-9))))+16,0,31);
    if (peak*exp2(24.0-e)>=511.5) e=min(e+1,31);
    uint3 m=min(uint3(c*exp2(24.0-e)+0.5),511u);
    return m.r | (m.g<<9) | (m.b<<18) | (uint(e)<<27);
}

[RootSignature(RS)]
[numthreads(8,8,1)]
void clamp_spec(uint3 id : SV_DispatchThreadID) {
    uint2 p=id.xy;
    if (any(p>=size)) return;
    float z=z_at(p);
    if (z>=900) return;
    if (rough) {
        if (!inside(p)) return;
    } else {
        uint2 q=(p*2+1)*grid/(size*2);
        uint2 cell=mask[q.y*160+q.x];
        if (cell.y!=frame || abs(asfloat(cell.x)-z)>0.08*z) return;
    }
    float3 light=room[0].rgb;
    if (any((asuint(light)&0x7f800000u)==0x7f800000u)) return;
    light=max(light,0.0);
    float3 c=unpack(target[p]);
    float3 weights=float3(0.2126,0.7152,0.0722);
    float l=dot(c,weights), local=dot(light,weights);
    if (local<1e-6) return;
    float cap=max(0.04,local*(rough ? 1.7 : 2.0));
    bool sky=l>0.03 && c.b>1.22*max(c.r,c.g);
    if (!sky && l<=cap) return;
    float k=min(l,cap);
    target[p]=pack(lerp(c*(k/l),light*(k/local),sky ? 0.85 : 0.35));
}
"#;

struct Passes {
    root: ID3D12RootSignature,
    cache: ID3D12PipelineState,
    clamp: ID3D12PipelineState,
    mask: ID3D12Resource,
}
fn make() -> Option<Passes> {
    let h = host()?;
    let cache = crate::host::compile(SOURCE, s!("cache_interior"), s!("cs_5_1")).ok()?;
    let clamp = crate::host::compile(SOURCE, s!("clamp_spec"), s!("cs_5_1")).ok()?;
    let mask = h.uav_buffer(crate::hostmem::Pool::Bind, 160 * 90 * 8)?;
    // SAFETY: both entry points embed the same signature. Code and root live through creation.
    unsafe {
        let root: ID3D12RootSignature = h.device.CreateRootSignature(0, &cache).ok()?;
        let build = |code: &[u8]| {
            h.device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .ok()
        };
        Some(Passes {
            cache: build(&cache)?,
            clamp: build(&clamp)?,
            root,
            mask,
        })
    }
}

pub(crate) fn record(
    list: &HostList,
    size: [u32; 2],
    depth: D3D12_GPU_DESCRIPTOR_HANDLE,
    stencil: Option<D3D12_GPU_DESCRIPTOR_HANDLE>,
    target: Option<D3D12_GPU_DESCRIPTOR_HANDLE>,
    run_clamp: bool,
) -> bool {
    static PASS: OnceLock<Option<Passes>> = OnceLock::new();
    if !KEPT.load(AtomicOrdering::Relaxed) || (stencil.is_none() && (!run_clamp || target.is_none())) {
        return false;
    }
    let (Some(p), Some(ambient)) = (PASS.get_or_init(make), super::pass()) else {
        return false;
    };
    // Stamp with the recording frame counter (`frame::current()`), NOT `queue::presented()`,
    // so async presentation between `depth == 688` (`cache_interior`) and `depth == 752`
    // (`clamp_spec`) can never mismatch `cell.y != frame` mid-frame.
    let frame_tag = (crate::frame::current() as u32).wrapping_add(1).max(1);
    let words = [
        size[0],
        size[1],
        frame_tag,
        u32::from(stencil.is_some()),
    ];
    crate::cardzones::own(
        list,
        if stencil.is_some() {
            "layer: RT-off gloss cache"
        } else {
            "layer: RT-off gloss clamp"
        },
    );
    crate::barriers::compute_uav_sync(list);
    // Live descriptors from this dispatch, persistent buffers. The smooth
    // path never loads t1, and cache-only rough passes never touch u0; bind valid
    // descriptors in unused slots to satisfy D3D12 descriptor-table validation.
    let mut rec = crate::host::cmd_sink::ListRecorder::new(list);
    // SAFETY: `p.mask` and `ambient.cells` are process-lifetime buffers.
    let mask_va = unsafe { p.mask.GetGPUVirtualAddress() };
    let cells_va = unsafe { ambient.cells.GetGPUVirtualAddress() } + INT_META_AT - 16;
    rec.set_compute_root_signature(&p.root);
    rec.set_compute_root_32bit_constants(0, &words, 0);
    rec.set_compute_root_descriptor_table(1, depth);
    rec.set_compute_root_descriptor_table(2, stencil.unwrap_or(depth));
    rec.set_compute_root_descriptor_table(3, target.unwrap_or(depth));
    rec.set_compute_root_uav(4, mask_va);
    rec.set_compute_root_uav(5, cells_va);
    if stencil.is_some() {
        rec.set_pipeline_state(&p.cache);
        rec.dispatch(20, 12, 1);
        crate::barriers::compute_uav_sync(list);
        rec.refresh();
    }
    if run_clamp && target.is_some() {
        crate::cardzones::own(list, "layer: RT-off gloss clamp");
        rec.set_pipeline_state(&p.clamp);
        rec.dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        crate::barriers::compute_uav_sync(list);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn settings() {
        assert_eq!([parse(None), parse(Some("1")), parse(Some(""))], [2, 3, 2]);
        assert_eq!([parse(Some(" 0 ")), parse(Some("off")), parse(Some("rough")), parse(Some(" smooth "))], [0, 0, 1, 2]);
    }
    #[test]
    fn pass_actions_populate_stencil_mask_in_default_smooth_mode() {
        // RT active or mode=0: never runs.
        assert_eq!(pass_actions_for(true, 2, true), (false, false));
        assert_eq!(pass_actions_for(true, 3, false), (false, false));
        assert_eq!(pass_actions_for(false, 0, true), (false, false));
        assert_eq!(pass_actions_for(false, 0, false), (false, false));
        // Default smooth mode (2): rough pass (depth=688) caches stencil mask ONLY; smooth pass (depth=752) clamps.
        assert_eq!(pass_actions_for(false, 2, true), (true, false));
        assert_eq!(pass_actions_for(false, 2, false), (false, true));
        // Rough-only (1): caches + clamps on rough; skips smooth.
        assert_eq!(pass_actions_for(false, 1, true), (true, true));
        assert_eq!(pass_actions_for(false, 1, false), (false, false));
        // Both (3): caches + clamps on rough; clamps on smooth.
        assert_eq!(pass_actions_for(false, 3, true), (true, true));
        assert_eq!(pass_actions_for(false, 3, false), (false, true));
    }
    #[test]
    fn shaders_compile() {
        for entry in [s!("cache_interior"), s!("clamp_spec")] {
            crate::host::compile(SOURCE, entry, s!("cs_5_1")).unwrap();
        }
    }
    #[test]
    fn rgb9e5_round_trip() {
        for c in [
            [0.0f32; 3],
            [0.125, 0.5, 1.0],
            [65408.0, 128.0, 0.0],
            [0.9999, 0.03, 0.11],
            [2f32.powi(-24); 3],
        ] {
            let peak = c.into_iter().fold(0.0, f32::max);
            let mut e = ((peak.max(1e-9).log2().floor() as i32) + 16).clamp(0, 31);
            if peak * 2f32.powi(24 - e) >= 511.5 {
                e = (e + 1).min(31)
            }
            let [r, g, b] = c.map(|x| (x * 2f32.powi(24 - e)).round() as u32);
            let packed = r | (g << 9) | (b << 18) | ((e as u32) << 27);
            let step = 2f32.powi((packed >> 27) as i32 - 24);
            for (i, x) in c.into_iter().enumerate() {
                let decoded = ((packed >> (9 * i)) & 511) as f32 * step;
                assert!((decoded - x).abs() <= step * 0.5);
            }
        }
    }
}
