// SPDX-License-Identifier: GPL-3.0-or-later
//! Runtime `DrawInstanced(3, 1, 0, 0)` `SV_Depth` pass helper (`W23D-6`,
//! `134-doomsday` `t2_depth_upscale`) for replacing `CS_DEPTH_UPSCALE`
//! (`8785ab1537cc04cc83b8a66b1f90de1a`) with a full-screen raster depth pass.
//!
//! Connected directly to the pure-Rust SM 6.6 emitter in
//! `larp_shader::emit::t2_depth_upscale` (zero `.hlsl`, zero `.dxil`, zero `dxc.exe`).

use larp_shader::emit::t2_depth_upscale as shd;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_BLEND_DESC, D3D12_COLOR_WRITE_ENABLE_ALL, D3D12_COMPARISON_FUNC,
    D3D12_COMPARISON_FUNC_ALWAYS, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CULL_MODE_NONE,
    D3D12_DEPTH_STENCIL_DESC, D3D12_DEPTH_WRITE_MASK_ALL, D3D12_DESCRIPTOR_RANGE,
    D3D12_DESCRIPTOR_RANGE_TYPE_SRV, D3D12_FILL_MODE_SOLID, D3D12_FILTER,
    D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_GRAPHICS_PIPELINE_STATE_DESC, D3D12_RASTERIZER_DESC,
    D3D12_ROOT_PARAMETER, D3D12_ROOT_PARAMETER_0, D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
    D3D12_ROOT_SIGNATURE_DESC, D3D12_ROOT_SIGNATURE_FLAG_NONE, D3D12_SHADER_BYTECODE,
    D3D12_SHADER_VISIBILITY_PIXEL, D3D12_STATIC_BORDER_COLOR, D3D12_STATIC_SAMPLER_DESC,
    D3D12_TEXTURE_ADDRESS_MODE, D3D12_VIEWPORT, D3D12_VERSIONED_ROOT_SIGNATURE_DESC,
    D3D_ROOT_SIGNATURE_VERSION_1_0, D3D12SerializeVersionedRootSignature, ID3D12Device,
    ID3D12GraphicsCommandList, ID3D12PipelineState, ID3D12RootSignature,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
use windows::core::Result as WinResult;

/// Canonical hex hash of the title's compute depth-upscale shader (`W23D-6`).
pub const CS_DEPTH_UPSCALE_HASH: &str = "8785ab1537cc04cc83b8a66b1f90de1a";
/// Canonical 64-bit container hash from `larp_shader::emit::t2_depth_upscale`.
pub const CS_DEPTH_UPSCALE_HASH_U64: u64 = shd::CS_DEPTH_UPSCALE_HASH;

/// Returns `true` when `hash` matches [`CS_DEPTH_UPSCALE_HASH`].
#[inline]
pub fn is_cs_depth_upscale_hash(hash: &str) -> bool {
    hash.eq_ignore_ascii_case(CS_DEPTH_UPSCALE_HASH)
        || u64::from_str_radix(hash, 16).is_ok_and(shd::is_cs_depth_upscale)
}

/// Canonical point-clamp static sampler matching `larp_shader::emit::t2_depth_upscale`.
#[inline]
pub const fn point_clamp_sampler() -> D3D12_STATIC_SAMPLER_DESC {
    let s = shd::POINT_CLAMP_SAMPLER;
    D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER(s.filter as i32),
        AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
        AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
        AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
        MipLODBias: s.mip_lod_bias,
        MaxAnisotropy: s.max_anisotropy,
        ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
        BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
        MinLOD: s.min_lod,
        MaxLOD: s.max_lod,
        ShaderRegister: 0,
        RegisterSpace: 0,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
    }
}

/// Builds the fullscreen `SV_Depth` PSO directly from `larp_shader::emit::t2_depth_upscale::emit_ps()`.
pub fn create_depth_upscale_pso_emitted(
    device: &ID3D12Device,
    vs_dxil: &[u8],
    dsv_format: DXGI_FORMAT,
) -> WinResult<DepthUpscalePass> {
    let ps = shd::emit_ps();
    let cfg = DepthUpscaleConfig {
        vs_dxil,
        ps_dxil: &ps.dxil,
        dsv_format,
        static_sampler: point_clamp_sampler(),
    };
    create_depth_upscale_pso(device, &cfg)
}

/// Precompiled root signature + graphics PSO for fullscreen `SV_Depth` upscale.
pub struct DepthUpscalePass {
    pub root: ID3D12RootSignature,
    pub pso: ID3D12PipelineState,
    pub dsv_format: DXGI_FORMAT,
}

/// Parameters supplied from `larp_shader::emit::t2_depth_upscale` once merged.
pub struct DepthUpscaleConfig<'a> {
    pub vs_dxil: &'a [u8],
    pub ps_dxil: &'a [u8],
    pub dsv_format: DXGI_FORMAT,
    pub static_sampler: D3D12_STATIC_SAMPLER_DESC,
}

/// Validates minimum non-empty DXIL slices and valid DSV format before creating D3D12 objects.
#[inline]
pub const fn config_valid(vs_len: usize, ps_len: usize, dsv_format: i32) -> bool {
    vs_len >= 4 && ps_len >= 4 && dsv_format != 0
}

/// Builds the single-SRV + static-sampler root signature and `SV_Depth` graphics PSO.
pub fn create_depth_upscale_pso(
    device: &ID3D12Device,
    cfg: &DepthUpscaleConfig<'_>,
) -> WinResult<DepthUpscalePass> {
    debug_assert!(config_valid(cfg.vs_dxil.len(), cfg.ps_dxil.len(), cfg.dsv_format.0));
    let range = D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        NumDescriptors: 1,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: 0,
    };
    let param = D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            DescriptorTable: windows::Win32::Graphics::Direct3D12::D3D12_ROOT_DESCRIPTOR_TABLE {
                NumDescriptorRanges: 1,
                pDescriptorRanges: &range,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
    };
    let rs_desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_0,
        Anonymous: windows::Win32::Graphics::Direct3D12::D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_0: D3D12_ROOT_SIGNATURE_DESC {
                NumParameters: 1,
                pParameters: &param,
                NumStaticSamplers: 1,
                pStaticSamplers: &cfg.static_sampler,
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            },
        },
    };
    let mut blob = None;
    let mut err = None;
    // SAFETY: descriptors live for the duration of serialization.
    unsafe { D3D12SerializeVersionedRootSignature(&rs_desc, &mut blob, Some(&mut err))? };
    let blob = blob.expect("serialized root signature blob");
    // SAFETY: valid serialized root signature blob.
    let root: ID3D12RootSignature = unsafe {
        device.CreateRootSignature(
            0,
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()),
        )?
    };
    let mut blend = D3D12_BLEND_DESC::default();
    blend.RenderTarget[0].RenderTargetWriteMask = 0; // depth-only write
    let _ = D3D12_COLOR_WRITE_ENABLE_ALL;
    let raster = D3D12_RASTERIZER_DESC {
        FillMode: D3D12_FILL_MODE_SOLID,
        CullMode: D3D12_CULL_MODE_NONE,
        ..Default::default()
    };
    let ds = D3D12_DEPTH_STENCIL_DESC {
        DepthEnable: true.into(),
        DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
        DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        ..Default::default()
    };
    let pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
        VS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: cfg.vs_dxil.as_ptr().cast(),
            BytecodeLength: cfg.vs_dxil.len(),
        },
        PS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: cfg.ps_dxil.as_ptr().cast(),
            BytecodeLength: cfg.ps_dxil.len(),
        },
        BlendState: blend,
        SampleMask: u32::MAX,
        RasterizerState: raster,
        DepthStencilState: ds,
        PrimitiveTopologyType: windows::Win32::Graphics::Direct3D12::D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        NumRenderTargets: 0,
        DSVFormat: cfg.dsv_format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    // SAFETY: valid root signature and DXIL slices live throughout call.
    let pso = unsafe { device.CreateGraphicsPipelineState(&pso_desc)? };
    // Release the ManuallyDrop clone inside pso_desc only via normal drop of `root` ownership:
    // CreateGraphicsPipelineState AddRefs internally, so drop the extra clone cleanly.
    unsafe {
        let mut p = pso_desc.pRootSignature;
        std::mem::ManuallyDrop::drop(&mut p);
    }
    Ok(DepthUpscalePass {
        root,
        pso,
        dsv_format: cfg.dsv_format,
    })
}

/// Records the fullscreen `DrawInstanced(3, 1, 0, 0)` `SV_Depth` upscale pass.
///
/// # Safety
/// `list` must be open with the shader-visible SRV descriptor heap bound,
/// `src_srv` pointing to the source depth SRV, and `dst_dsv` valid for writing.
pub unsafe fn record_depth_upscale(
    list: &ID3D12GraphicsCommandList,
    pass: &DepthUpscalePass,
    src_srv: D3D12_GPU_DESCRIPTOR_HANDLE,
    dst_dsv: D3D12_CPU_DESCRIPTOR_HANDLE,
    width: u32,
    height: u32,
) {
    let vp = D3D12_VIEWPORT {
        TopLeftX: 0.0,
        TopLeftY: 0.0,
        Width: width as f32,
        Height: height as f32,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    };
    let scissor = RECT {
        left: 0,
        top: 0,
        right: width as i32,
        bottom: height as i32,
    };
    unsafe {
        list.SetGraphicsRootSignature(&pass.root);
        list.SetPipelineState(&pass.pso);
        list.SetGraphicsRootDescriptorTable(0, src_srv);
        list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list.RSSetViewports(&[vp]);
        list.RSSetScissorRects(&[scissor]);
        list.OMSetRenderTargets(0, None, false, Some(&dst_dsv));
        list.DrawInstanced(3, 1, 0, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_depth_upscale_hash_and_validates_config() {
        assert!(is_cs_depth_upscale_hash("8785ab1537cc04cc83b8a66b1f90de1a"));
        assert!(is_cs_depth_upscale_hash("8785AB1537CC04CC83B8A66B1F90DE1A"));
        assert!(is_cs_depth_upscale_hash(&format!("{CS_DEPTH_UPSCALE_HASH_U64:016x}")));
        assert!(!is_cs_depth_upscale_hash("00000000000000000000000000000000"));
        assert!(config_valid(64, 64, 40));
        assert!(!config_valid(0, 64, 40));
        assert!(!config_valid(64, 3, 40));
        assert!(!config_valid(64, 64, 0));

        // Verify live pure-Rust SM 6.6 emit_ps() + POINT_CLAMP_SAMPLER integration (`W23D-6`).
        let ps = shd::emit_ps();
        assert_eq!(ps.static_samplers, vec![shd::POINT_CLAMP_SAMPLER]);
        assert!(config_valid(64, ps.dxil.len(), 40));
        let samp = point_clamp_sampler();
        assert_eq!(samp.Filter.0, shd::POINT_CLAMP_SAMPLER.filter as i32);
        assert_eq!(samp.AddressU.0, shd::POINT_CLAMP_SAMPLER.address[0] as i32);
        assert_eq!(samp.ShaderVisibility, D3D12_SHADER_VISIBILITY_PIXEL);
    }
}
