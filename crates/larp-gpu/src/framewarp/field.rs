//! DLSS-G bidirectional distortion field for a rotation about the camera center.
//! Adapted from `01-vodka` `b97d1a94` / `tomk134/vodka-fw` fw4 (GPL-3.0-or-later)
//! using BC Enhanced Barriers (`barriers::record_state_transitions`).
//! With no translation, the two clip transforms give both mappings directly at
//! any depth: no depth SRV, inverse search, or per-frame descriptor edit.

use std::mem::ManuallyDrop;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::s;

use super::{View, to_f32_16};
use crate::host;

pub(crate) const REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
const FORMAT: DXGI_FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;

const SOURCE: &str = r#"
cbuffer Constants : register(b0) {
    row_major float4x4 target_to_rendered;
    row_major float4x4 rendered_to_target;
    uint2 size;
    uint identity;
    uint padding;
};
RWTexture2D<float4> field : register(u0);

float2 offsetUV(float4 clip, float2 uv) {
    return (clip.xy / clip.w) * float2(0.5, -0.5) + 0.5 - uv;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= size.x || id.y >= size.y) return;
    if (identity != 0u) {
        field[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }
    float2 uv = (float2(id.xy) + 0.5) / float2(size);
    float4 clip = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    float2 rg = offsetUV(mul(clip, target_to_rendered), uv);
    float2 ba = offsetUV(mul(clip, rendered_to_target), uv);
    field[id.xy] = float4(rg, ba);
}
"#;

#[repr(C)]
struct Constants {
    target_to_rendered: [f32; 16],
    rendered_to_target: [f32; 16],
    size: [u32; 2],
    identity: u32,
    padding: u32,
}

const WORDS: u32 = (size_of::<Constants>() / 4) as u32;

fn projection(from: &View, to: &View) -> Option<[f32; 16]> {
    let m = to_f32_16(&from.clip_to_clip_of(to));
    if !m.iter().all(|v| v.is_finite()) {
        return None;
    }
    // w is affine over the screen: with positive w the extrema of x/w and y/w lie at corners.
    for x in [-1.0_f32, 1.0] {
        for y in [-1.0_f32, 1.0] {
            let component = |i: usize| x * m[i] + y * m[i + 4] + m[i + 12];
            let w = component(3);
            if !w.is_finite()
                || w <= 1e-6
                || ![0, 1].into_iter().all(|i| (component(i) / w).abs() <= 65504.0)
            {
                return None;
            }
        }
    }
    Some(m)
}

fn constants(rendered: &View, target: &View, size: [u32; 2], mvec_scale: [f32; 2]) -> Option<Constants> {
    if rendered.to_world[3] != target.to_world[3]
        || rendered.to_clip != target.to_clip
        || rendered.from_clip != target.from_clip
        || !mvec_scale.into_iter().all(f32::is_normal)
    {
        return None;
    }
    Some(Constants {
        target_to_rendered: projection(target, rendered)?,
        rendered_to_target: projection(rendered, target)?,
        size,
        identity: u32::from(rendered.to_world == target.to_world),
        padding: 0,
    })
}

fn field_size(window: [u32; 2]) -> Option<[u32; 2]> {
    window
        .iter()
        .all(|n| (1..=D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION).contains(n))
        .then(|| window.map(|n| n.div_ceil(2)))
}

/// Presenter-owned half-res bidirectional UV distortion field texture (`RGBA16F`).
#[derive(Clone)]
pub struct Field {
    pub texture: ID3D12Resource,
    pub size: [u32; 2],
    heap: ID3D12DescriptorHeap,
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
}

impl Field {
    pub fn ensure(slot: &mut Option<Self>, device: &ID3D12Device, window: [u32; 2]) -> Result<(), String> {
        let size = field_size(window).ok_or_else(|| format!("invalid window {window:?}"))?;
        if slot.as_ref().is_some_and(|field| field.size == size) {
            return Ok(());
        }
        *slot = Some(Self::new(device, size)?);
        Ok(())
    }

    fn new(device: &ID3D12Device, size: [u32; 2]) -> Result<Self, String> {
        let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
            Format: FORMAT,
            ..Default::default()
        };
        // SAFETY: output buffer matches `D3D12_FEATURE_DATA_FORMAT_SUPPORT`.
        unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut support).cast(),
                size_of_val(&support) as u32,
            )
        }
        .map_err(|e| format!("query RGBA16F support: {e}"))?;
        if !support.Support1.contains(
            D3D12_FORMAT_SUPPORT1_TEXTURE2D
                | D3D12_FORMAT_SUPPORT1_SHADER_LOAD
                | D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE
                | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW,
        ) || !support.Support2.contains(D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE)
        {
            return Err("RGBA16F field sampling or typed stores unsupported".into());
        }

        let range = D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
            NumDescriptors: 1,
            ..Default::default()
        };
        let table = D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: &range,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let root = host::root_signature_from_params(device, &[host::root_param_constants(0, WORDS), table])
            .map_err(|e| format!("field root signature: {e}"))?;
        let code = host::compile(SOURCE, s!("main"), s!("cs_5_1")).map_err(|e| format!("field shader: {e}"))?;
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(root.clone())),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        };
        // SAFETY: shader bytecode and root signature live for the call.
        let pipeline = unsafe { device.CreateComputePipelineState(&desc) };
        drop(ManuallyDrop::into_inner(desc.pRootSignature));
        let pipeline = pipeline.map_err(|e| format!("field pipeline: {e}"))?;

        let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: FORMAT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: single-sampled typed texture with private shader-visible descriptor heap.
        unsafe {
            device
                .CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, REST, None, &mut texture)
                .map_err(|e| format!("field texture {size:?}: {e}"))?;
            let texture = texture.ok_or("missing field texture")?;
            crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &props, &texture);
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| format!("field descriptor heap: {e}"))?;
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: FORMAT,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV::default() },
            };
            device.CreateUnorderedAccessView(&texture, None, Some(&uav), heap.GetCPUDescriptorHandleForHeapStart());
            Ok(Self { texture, size, heap, root, pipeline })
        }
    }

    /// Records the distortion field using Enhanced Barriers (`record_state_transitions`).
    /// Only tag the field texture when this returns `true`.
    pub fn record(
        &self,
        list: &ID3D12GraphicsCommandList,
        rendered: &View,
        target: &View,
        mvec_scale: [f32; 2],
    ) -> bool {
        let Some(cb) = constants(rendered, target, self.size, mvec_scale) else {
            return false;
        };
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        crate::barriers::record_state_transitions(list, &[(&self.texture, REST, uav)]);
        // SAFETY: open command list, live heap/root/PSO; resource restored to `REST` below.
        unsafe {
            list.SetDescriptorHeaps(&[Some(self.heap.clone())]);
            list.SetComputeRootSignature(&self.root);
            list.SetComputeRoot32BitConstants(0, WORDS, (&raw const cb).cast(), 0);
            list.SetComputeRootDescriptorTable(1, self.heap.GetGPUDescriptorHandleForHeapStart());
            list.SetPipelineState(&self.pipeline);
            list.Dispatch(self.size[0].div_ceil(8), self.size[1].div_ceil(8), 1);
        }
        crate::barriers::record_state_transitions(list, &[(&self.texture, uav, REST)]);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_shader_compiles_without_isfinite_or_legacy_barriers() {
        assert!(!SOURCE.contains("isfinite("));
        assert!(!include_str!("field.rs").split("#[cfg(test)]").next().unwrap().contains(".ResourceBarrier("));
        let code = host::compile(SOURCE, s!("main"), s!("cs_5_1")).expect("field HLSL must compile");
        assert!(!code.is_empty());
    }

    #[test]
    fn field_validates_rotation_only_and_rejects_translation_or_poles() {
        assert_eq!(field_size([1921, 1081]), Some([961, 541]));
        assert_eq!(field_size([0, 1080]), None);
        let v0 = super::super::tests::test_view([10.0, 20.0, 1.8], 0.0, 0.0);
        let rotated = super::super::tests::test_view([10.0, 20.0, 1.8], 0.02, -0.01);
        let translated = super::super::tests::test_view([10.5, 20.0, 1.8], 0.0, 0.0);

        let id = constants(&v0, &v0, [960, 540], [1.0, 1.0]).expect("identity constants");
        assert_eq!(id.identity, 1);
        let rot = constants(&v0, &rotated, [960, 540], [1.0, 1.0]).expect("rotation constants");
        assert_eq!(rot.identity, 0);
        assert!(constants(&v0, &translated, [960, 540], [1.0, 1.0]).is_none());
        assert!(constants(&v0, &rotated, [960, 540], [0.0, 1.0]).is_none());
        let flip = super::super::tests::test_view([10.0, 20.0, 1.8], std::f64::consts::PI, 0.0);
        assert!(constants(&v0, &flip, [960, 540], [1.0, 1.0]).is_none());
    }
}
