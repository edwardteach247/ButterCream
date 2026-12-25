//! The reflections' hit distance for DLSS Ray Reconstruction
//! (`LARP_RR_SPECULAR=hitdist`, default ON; `=0`/`off` disables).
//! Ported from `DropItLikeItsHot` (GPL-3.0-or-later).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::s;

use crate::object::This;

const TRACES: [&str; 2] = ["41d9434155880e8a", "6d7fe7745ab9c6d8"];
const HIT_ENTRY: u32 = 18;
const DEFAULT_FRESH_FRAMES: u64 = 4;
const MAX_FRESH_FRAMES: u64 = 12;
const GROUP: u32 = 8;

/// Maximum age in frames of the reflections hit-distance UAV (`LARP_RR_FRESH_FRAMES`,
/// default `4`, clamped `1..=12`, Whiskey / Tequila). Prevents single-frame SR fallback
/// flickers during camera cuts or frame-pacing jitter without reusing ancient targets.
fn fresh_frames() -> u64 {
    static LIMIT: OnceLock<u64> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("LARP_RR_FRESH_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(|n| n.clamp(1, MAX_FRESH_FRAMES))
            .unwrap_or(DEFAULT_FRESH_FRAMES)
    })
}
const HEAPS: usize = 16;

const ROOT: &str = "RootConstants(num32BitConstants=6, b0), DescriptorTable(SRV(t0), UAV(u0))";

const SOURCE: &str = r#"
cbuffer Constants : register(b0)
{
    uint width;
    uint height;
    float2 scale;
    uint2 last;
};
Texture2D<float4> hit_in : register(t0);
RWTexture2D<float> hit_out : register(u0);

[RootSignature(LARP_RR_HIT_ROOT)]
[numthreads(8, 8, 1)]
void larp_rr_hit(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= width || id.y >= height)
        return;
    uint2 at = min(uint2((float2(id.xy) + 0.5) * scale), last);
    float t = hit_in[at].x;
    hit_out[id.xy] = t > 0.0 ? min(t, 65504.0) : 65504.0;
}
"#;

fn source() -> String {
    format!("#define LARP_RR_HIT_ROOT \"{ROOT}\"\n{SOURCE}")
}

fn parse(value: Option<&str>) -> bool {
    matches!(value.map(|v| v.trim().to_ascii_lowercase()).as_deref(), None | Some("" | "hitdist" | "1"))
}

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let value = std::env::var("LARP_RR_SPECULAR").ok();
        let on = parse(value.as_deref());
        if !on
            && let Some(v) = value
                .as_deref()
                .map(str::trim)
                .filter(|v| !matches!(v.to_ascii_lowercase().as_str(), "" | "0" | "off"))
        {
            tracing::warn!(value = v, "LARP_RR_SPECULAR: only `hitdist` is supported; off");
        }
        on
    })
}

pub(crate) fn trace_of(p: &crate::pipeline::host::HostPipeline) -> Option<usize> {
    if !on() || !crate::gbuffer::watching() {
        return None;
    }
    p.stages.iter().find_map(|s| TRACES.iter().position(|t| *t == s.shader.hash))
}

static SEEN: Mutex<[Option<(usize, u64)>; TRACES.len()]> = Mutex::new([None; TRACES.len()]);

fn hit_texture(uavs: &[(u8, u32, usize)]) -> Option<usize> {
    let has = |slot: u8, entry: u32| uavs.iter().any(|&(s, e, _)| s == slot && e == entry);
    uavs.iter()
        .find(|&&(s, e, _)| e == HIT_ENTRY && has(s, HIT_ENTRY - 1) && has(s, HIT_ENTRY + 1))
        .map(|&(_, _, r)| r)
}

pub(crate) fn traced(i: usize, views: &[crate::descriptor::TableView]) {
    let uavs: Vec<(u8, u32, usize)> = views
        .iter()
        .filter_map(|n| match crate::descriptor::texture_of(&n.view) {
            Some((r, true)) => Some((n.slot, n.entry, r)),
            _ => None,
        })
        .collect();
    let Some(found) = hit_texture(&uavs) else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            let named: Vec<String> = uavs.iter().map(|(s, e, _)| format!("{s}/{e}")).collect();
            tracing::warn!(
                trace = TRACES[i],
                uav_textures = named.join(" "),
                "LARP_RR_SPECULAR: reflection trace missing hit distance texture at entry {HIT_ENTRY} (said once)"
            );
        }
        return;
    };
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let mut said = SAID_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    if said.recent(i, found)
        && let Some(t) = crate::resource::host_resource(found as This)
    {
        // SAFETY: live texture resource.
        let d = unsafe { t.GetDesc() };
        if said.first(i, d.Width, d.Height, d.Format.0) {
            tracing::info!(
                trace = TRACES[i],
                size = format_args!("{}x{}", d.Width, d.Height),
                format = d.Format.0,
                "LARP_RR_SPECULAR: reflections hit distance texture found (once per trace/size/format)"
            );
        }
    }
    drop(said);
    seen[i] = Some((found, crate::frame::current()));
}

struct Said {
    recent: [[usize; RECENT]; TRACES.len()],
    next: [usize; TRACES.len()],
    kinds: Vec<(usize, u64, u32, i32)>,
}

const RECENT: usize = 4;
const KINDS: usize = 32;

impl Said {
    const fn new() -> Self {
        Self { recent: [[0; RECENT]; TRACES.len()], next: [0; TRACES.len()], kinds: Vec::new() }
    }

    fn recent(&mut self, i: usize, texture: usize) -> bool {
        if texture == 0 || self.recent[i].contains(&texture) {
            return false;
        }
        self.recent[i][self.next[i] % RECENT] = texture;
        self.next[i] = self.next[i].wrapping_add(1);
        true
    }

    fn first(&mut self, i: usize, width: u64, height: u32, format: i32) -> bool {
        let kind = (i, width, height, format);
        if self.kinds.len() >= KINDS || self.kinds.contains(&kind) {
            return false;
        }
        self.kinds.push(kind);
        true
    }
}

static SAID_TEXTURES: Mutex<Said> = Mutex::new(Said::new());

fn fresh(seen: &[Option<(usize, u64)>], now: u64) -> Option<usize> {
    fresh_within(seen, now, fresh_frames())
}

fn fresh_within(seen: &[Option<(usize, u64)>], now: u64, limit: u64) -> Option<usize> {
    seen.iter()
        .flatten()
        .filter(|(_, f)| *f <= now && now - *f <= limit)
        .max_by_key(|(_, f)| *f)
        .map(|&(r, _)| r)
}

fn view_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    match format {
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_R32_FLOAT => Some(DXGI_FORMAT_R32_FLOAT),
        DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_R16_FLOAT => Some(DXGI_FORMAT_R16_FLOAT),
        DXGI_FORMAT_R32G32_TYPELESS | DXGI_FORMAT_R32G32_FLOAT => Some(DXGI_FORMAT_R32G32_FLOAT),
        DXGI_FORMAT_R16G16_TYPELESS | DXGI_FORMAT_R16G16_FLOAT => Some(DXGI_FORMAT_R16G16_FLOAT),
        DXGI_FORMAT_R32G32B32A32_TYPELESS | DXGI_FORMAT_R32G32B32A32_FLOAT => Some(DXGI_FORMAT_R32G32B32A32_FLOAT),
        DXGI_FORMAT_R16G16B16A16_TYPELESS | DXGI_FORMAT_R16G16B16A16_FLOAT => Some(DXGI_FORMAT_R16G16B16A16_FLOAT),
        DXGI_FORMAT_R11G11B10_FLOAT => Some(DXGI_FORMAT_R11G11B10_FLOAT),
        _ => None,
    }
}

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
unsafe impl Sync for Pass {}

fn pass() -> Option<&'static Pass> {
    static MADE: OnceLock<Option<Pass>> = OnceLock::new();
    static STARTED: AtomicBool = AtomicBool::new(false);
    if let Some(made) = MADE.get() {
        return made.as_ref();
    }
    if !STARTED.swap(true, Relaxed) {
        let spawned = std::thread::Builder::new().name("larp-rr-hit-compile".into()).spawn(|| {
            let _ = MADE.set(make());
        });
        if spawned.is_err() {
            let _ = MADE.set(None);
        }
    }
    None
}

fn make() -> Option<Pass> {
    let host = crate::host::host()?;
    let code = match crate::host::compile(&source(), s!("larp_rr_hit"), s!("cs_5_1")) {
        Ok(code) => code,
        Err(e) => {
            tracing::warn!(error = %e, "LARP_RR_SPECULAR: hit distance shader did not compile");
            return None;
        }
    };
    // SAFETY: compiled DXBC with embedded root signature.
    let made = unsafe {
        host.device.CreateRootSignature::<ID3D12RootSignature>(0, &code).and_then(|root| {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            let pso = host.device.CreateComputePipelineState::<ID3D12PipelineState>(&desc)?;
            Ok(Pass { root, pso })
        })
    };
    match made {
        Ok(pass) => Some(pass),
        Err(e) => {
            tracing::warn!(error = %e, "LARP_RR_SPECULAR: hit distance pass was not made");
            None
        }
    }
}

pub(crate) struct Output {
    size: [u32; 2],
    pub texture: ID3D12Resource,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Output {}
unsafe impl Sync for Output {}

/// Output format for `LARP_RR_SPECULAR` hit distance (`LARP_RR_SPEC_FP16=0|1`,
/// default `1` -> `R16_FLOAT`, matching `hlsl` `min(t, 65504.0)` clamp and `rrraw`
/// `-50%` VRAM/bandwidth). `=0` restores legacy `R32_FLOAT` for A/B bisection.
fn parse_fp16(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

fn spec_fp16_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_fp16(std::env::var("LARP_RR_SPEC_FP16").ok().as_deref()))
}

fn hit_output_format(fp16: bool) -> DXGI_FORMAT {
    if fp16 { DXGI_FORMAT_R16_FLOAT } else { DXGI_FORMAT_R32_FLOAT }
}

static OUTPUT: Mutex<Option<Arc<Output>>> = Mutex::new(None);
struct Heaps(Vec<ID3D12DescriptorHeap>);
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Heaps {}
static HEAP_LIST: Mutex<Heaps> = Mutex::new(Heaps(Vec::new()));
static NEXT_HEAP: AtomicUsize = AtomicUsize::new(0);
static LAST_WHY: Mutex<Option<&'static str>> = Mutex::new(Some(""));

/// Clears cached hit-distance detections and output texture on upscaler context reset.
pub(crate) fn reset() {
    *SEEN.lock().unwrap_or_else(|e| e.into_inner()) = [None; TRACES.len()];
    let old_out = OUTPUT.lock().unwrap_or_else(|e| e.into_inner()).take();
    drop(old_out);
}

pub(crate) fn record(list: &crate::host::HostList, gbuffer: [u32; 2], render: [u32; 2]) -> Option<Arc<Output>> {
    let made = make_on(list, gbuffer, render);
    let why = made.as_ref().err().copied();
    let mut last = LAST_WHY.lock().unwrap_or_else(|e| e.into_inner());
    if *last != why {
        *last = why;
        match why {
            Some(why) => tracing::info!("LARP_RR_SPECULAR: no hit distance for ray reconstruction ({why})"),
            None => tracing::info!("LARP_RR_SPECULAR: ray reconstruction gets the reflections' hit distance"),
        }
    }
    made.ok()
}

fn make_on(list: &crate::host::HostList, gbuffer: [u32; 2], render: [u32; 2]) -> Result<Arc<Output>, &'static str> {
    if render[0] == 0 || render[1] == 0 || gbuffer[0] == 0 || gbuffer[1] == 0 {
        return Err("zero hit distance size");
    }
    let pass = pass().ok_or("the hit distance pass is not made (yet)")?;
    let host = crate::host::host().ok_or("no host device")?;
    let device = &host.device;
    let found = {
        let seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        fresh(&*seen, crate::frame::current()).ok_or("no reflection trace in the last frame")?
    };
    if !crate::resource::is_resource(found as This) {
        return Err("the hit distance texture is gone");
    }
    let input = crate::dlss::input_resource(list, found as This).ok_or("the hit distance texture has no host copy")?;
    // SAFETY: live texture resource.
    let d = unsafe { input.GetDesc() };
    if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.SampleDesc.Count > 1 || d.Width == 0 || d.Height == 0 {
        return Err("the hit distance texture is not a plain 2D texture");
    }
    let format = view_format(d.Format).ok_or("the hit distance texture's format is not a float one")?;
    let size = [d.Width as u32, d.Height];
    let scale = [size[0] as f32 / gbuffer[0].max(1) as f32, size[1] as f32 / gbuffer[1].max(1) as f32];
    let out_format = hit_output_format(spec_fp16_enabled());
    let output = {
        let mut slot = OUTPUT.lock().unwrap_or_else(|e| e.into_inner());
        match slot.as_ref().filter(|o| o.size == render) {
            Some(o) => o.clone(),
            None => {
                let made = Arc::new(Output {
                    size: render,
                    texture: crate::rrdecode::output(device, render, out_format)?,
                });
                let bytes_kb = (u64::from(render[0]) * u64::from(render[1])
                    * if out_format == DXGI_FORMAT_R16_FLOAT { 2 } else { 4 })
                    / 1024;
                tracing::info!(
                    size = format_args!("{}x{}", render[0], render[1]),
                    format = if out_format == DXGI_FORMAT_R16_FLOAT { "R16_FLOAT" } else { "R32_FLOAT" },
                    bytes_kb,
                    rr_spec_fp16 = out_format == DXGI_FORMAT_R16_FLOAT,
                    "LARP_RR_SPECULAR: hit distance output allocated (LARP_RR_SPEC_FP16=0 restores R32_FLOAT)"
                );
                *slot = Some(made.clone());
                made
            }
        }
    };
    let heap = {
        let mut heaps = HEAP_LIST.lock().unwrap_or_else(|e| e.into_inner());
        while heaps.0.len() < HEAPS {
            // SAFETY: plain descriptor heap creation.
            let made = unsafe {
                device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
            };
            heaps.0.push(made.map_err(|_| "no descriptor heap for the hit distance")?);
        }
        heaps.0[NEXT_HEAP.fetch_add(1, Relaxed) % HEAPS].clone()
    };
    let words: [u32; 6] = [
        render[0],
        render[1],
        scale[0].to_bits(),
        scale[1].to_bits(),
        size[0].saturating_sub(1),
        size[1].saturating_sub(1),
    ];
    let read = crate::rrdecode::READ;
    let l = &list.list;
    // SAFETY: open list, live resources, round-robin descriptor heap.
    unsafe {
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let cpu = heap.GetCPUDescriptorHandleForHeapStart();
        let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
            },
        };
        device.CreateShaderResourceView(Some(input), Some(&srv), cpu);
        let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: out_format,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
            },
        };
        device.CreateUnorderedAccessView(
            Some(&output.texture),
            None::<&ID3D12Resource>,
            Some(&uav),
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + step },
        );
        let unordered = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        crate::barriers::record_state_transitions7(&list.list7, &[(&output.texture, read, unordered)]);
        l.SetDescriptorHeaps(&[Some(heap.clone())]);
        l.SetComputeRootSignature(&pass.root);
        l.SetPipelineState(&pass.pso);
        l.SetComputeRoot32BitConstants(0, 6, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, heap.GetGPUDescriptorHandleForHeapStart());
        l.Dispatch(render[0].div_ceil(GROUP), render[1].div_ceil(GROUP), 1);
        crate::barriers::record_state_transitions7(&list.list7, &[(&output.texture, unordered, read)]);
    }
    list.keep(&heap);
    list.hold(Box::new(output.clone()));
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_and_table_matching_work() {
        assert!(parse(Some("hitdist")) && parse(Some(" HitDist ")) && parse(Some("1")));
        assert!(parse(None) && parse(Some("")));
        assert!(!parse(Some("0")) && !parse(Some("off")) && !parse(Some("mvec")));
        let uavs = [(2, 18, 0xB), (1, 17, 0xA1), (1, 18, 0xA2), (1, 19, 0xA3)];
        assert_eq!(hit_texture(&uavs), Some(0xA2));
        assert_eq!(hit_texture(&[(1, 17, 1), (1, 18, 2)]), None);
        assert_eq!(fresh_within(&[Some((1, 10)), Some((2, 12))], 11, DEFAULT_FRESH_FRAMES), Some(1));
        assert_eq!(fresh_within(&[Some((1, 10)), Some((2, 12))], 12, DEFAULT_FRESH_FRAMES), Some(2));
        assert_eq!(fresh_within(&[Some((1, 10)), Some((2, 12))], 16, DEFAULT_FRESH_FRAMES), Some(2));
        assert_eq!(fresh_within(&[Some((1, 10)), Some((2, 12))], 17, DEFAULT_FRESH_FRAMES), None);
        assert_eq!(view_format(DXGI_FORMAT_R32_TYPELESS), Some(DXGI_FORMAT_R32_FLOAT));
        assert_eq!(view_format(DXGI_FORMAT_R32_UINT), None);
        assert!(source().contains("65504.0"));
        assert!(parse_fp16(None) && parse_fp16(Some("1")) && parse_fp16(Some("on")));
        assert!(!parse_fp16(Some("0")) && !parse_fp16(Some("off")) && !parse_fp16(Some("false")));
        assert_eq!(hit_output_format(true), DXGI_FORMAT_R16_FLOAT);
        assert_eq!(hit_output_format(false), DXGI_FORMAT_R32_FLOAT);
        {
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            seen[0] = Some((0xDEAD, 42));
        }
        reset();
        assert!(SEEN.lock().unwrap_or_else(|e| e.into_inner()).iter().all(Option::is_none));
    }
}
