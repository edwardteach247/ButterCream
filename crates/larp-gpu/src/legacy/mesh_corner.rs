//! Tier-A single-pass Corner `vs_6_6` mesh emulation (`MeshCorner`, ~99.85% of world draws).
//!
//! Clean-room design after `DanShag/deVIant` (`e55e973`, GPL-3.0-or-later):
//! - Zero compute shader pass, zero UAV scratch VRAM, zero CS->VS barriers, zero extra root params.
//! - Direct `DispatchMesh(gx, 1, 1)` becomes `DrawInstanced(vertices_per_group, gx, 0, 0)` on
//!   `D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST`.
//! - Indirect `ExecuteIndirect` mesh draws rewrite 3-dword `[gx, gy, gz]` records into 4-dword
//!   `D3D12_DRAW_ARGUMENTS` `[verts_per_group, clamped_gx, 0, 0]` via `crate::indirect`'s
//!   `cs_5_1` clamp shader (`CORNER_MESH_EXPAND`), preserving `count_buf` and budget limits.

use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};

use crate::host::HostList;

/// Root-signature binding surface compared for parity between the original mesh shader
/// and its lowered Corner `vs_6_6` shader so the existing root signature binds verbatim
/// (changing only `D3D12_SHADER_VISIBILITY_MESH -> D3D12_SHADER_VISIBILITY_VERTEX`).
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct BindingParity {
    pub user_data_dwords: u32,
    pub static_sampler_count: usize,
    pub root_cbvs: Vec<u8>,
    pub root_srvs: Vec<u8>,
    pub root_uavs: Vec<u8>,
}

/// Lowered Tier-A Corner `vs_6_6` artifact produced by `larp_shader::emit::legacy::mesh_corner`.
#[derive(Clone, Debug)]
pub struct CornerMeshArtifact {
    pub vs_dxil: Vec<u8>,
    pub ps_dxil: Option<Vec<u8>>,
    pub vertices_per_group: u32,
    pub bindings: BindingParity,
}

/// Verifies strict binding parity between the original mesh shader and the lowered Corner VS.
pub fn check_binding_parity(orig: &BindingParity, corner: &BindingParity) -> Result<(), String> {
    if orig.user_data_dwords != corner.user_data_dwords {
        return Err(format!(
            "user_data mismatch: mesh={} dwords, corner_vs={} dwords",
            orig.user_data_dwords, corner.user_data_dwords
        ));
    }
    if orig.static_sampler_count != corner.static_sampler_count {
        return Err(format!(
            "static_samplers mismatch: mesh={}, corner_vs={}",
            orig.static_sampler_count, corner.static_sampler_count
        ));
    }
    if orig.root_cbvs != corner.root_cbvs {
        return Err(format!(
            "root_cbvs mismatch: mesh={:?}, corner_vs={:?}",
            orig.root_cbvs, corner.root_cbvs
        ));
    }
    if orig.root_srvs != corner.root_srvs {
        return Err(format!(
            "root_srvs mismatch: mesh={:?}, corner_vs={:?}",
            orig.root_srvs, corner.root_srvs
        ));
    }
    if orig.root_uavs != corner.root_uavs {
        return Err(format!(
            "root_uavs mismatch: mesh={:?}, corner_vs={:?}",
            orig.root_uavs, corner.root_uavs
        ));
    }
    Ok(())
}

/// Parameters required to compile a Tier-A Corner `vs_6_6` graphics PSO with an empty
/// input layout and `IBStripCutValue = DISABLED`, honoring `depth_bounds`.
pub(crate) struct CornerPsoDesc<'a> {
    pub root: &'a ID3D12RootSignature,
    pub vs: &'a [u8],
    pub ps: &'a [u8],
    pub blend: D3D12_BLEND_DESC,
    pub sample_mask: u32,
    pub raster: D3D12_RASTERIZER_DESC,
    pub depth: D3D12_DEPTH_STENCIL_DESC,
    pub depth1: D3D12_DEPTH_STENCIL_DESC1,
    pub depth_bounds: bool,
    pub targets: D3D12_RT_FORMAT_ARRAY,
    pub depth_format: DXGI_FORMAT,
    pub samples: DXGI_SAMPLE_DESC,
    pub flags: D3D12_PIPELINE_STATE_FLAGS,
    pub name: &'a str,
    pub cache: bool,
}

/// Builds a standard `D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE` graphics PSO descriptor
/// for a Corner `vs_6_6` pipeline (empty `InputLayout`, `IBStripCutValue = DISABLED`).
pub(crate) fn corner_graphics_desc(p: &CornerPsoDesc<'_>) -> D3D12_GRAPHICS_PIPELINE_STATE_DESC {
    D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        // SAFETY: borrowed reference outlives the creation call; D3D12 never releases it.
        pRootSignature: unsafe { std::mem::transmute_copy(p.root) },
        VS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: p.vs.as_ptr().cast(),
            BytecodeLength: p.vs.len(),
        },
        PS: if p.ps.is_empty() {
            D3D12_SHADER_BYTECODE::default()
        } else {
            D3D12_SHADER_BYTECODE {
                pShaderBytecode: p.ps.as_ptr().cast(),
                BytecodeLength: p.ps.len(),
            }
        },
        BlendState: p.blend,
        SampleMask: p.sample_mask,
        RasterizerState: p.raster,
        DepthStencilState: p.depth,
        InputLayout: D3D12_INPUT_LAYOUT_DESC::default(),
        IBStripCutValue: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        NumRenderTargets: p.targets.NumRenderTargets,
        RTVFormats: p.targets.RTFormats,
        DSVFormat: p.depth_format,
        SampleDesc: p.samples,
        Flags: p.flags,
        ..Default::default()
    }
}

/// Compiles a Tier-A Corner `vs_6_6` graphics PSO via `pipeline::host`'s cached
/// pipeline builders (supports `depth_bounds` stream PSOs and `-compatXX` cache shards).
pub(crate) fn build_corner_mesh_pso<F>(
    orig_bindings: &BindingParity,
    artifact: &CornerMeshArtifact,
    create_pso: F,
) -> Result<(ID3D12PipelineState, u32), String>
where
    F: FnOnce(&[u8], &[u8]) -> windows::core::Result<ID3D12PipelineState>,
{
    if artifact.vs_dxil.is_empty() {
        return Err("corner mesh artifact has empty VS DXIL".to_owned());
    }
    if artifact.vertices_per_group == 0 || !artifact.vertices_per_group.is_multiple_of(3) {
        return Err(format!(
            "corner mesh vertices_per_group ({}) must be a positive multiple of 3",
            artifact.vertices_per_group
        ));
    }
    check_binding_parity(orig_bindings, &artifact.bindings)?;
    let ps = artifact.ps_dxil.as_deref().unwrap_or(&[]);
    let pso = create_pso(&artifact.vs_dxil, ps)
        .map_err(|e| format!("corner mesh graphics PSO refused: {e}"))?;
    Ok((pso, artifact.vertices_per_group))
}

/// Emits a direct Corner `vs_6_6` mesh draw (`DrawInstanced(vertices_per_group, gx, 0, 0)`).
pub(crate) fn dispatch_corner_mesh(list: &HostList, vertices_per_group: u32, group_count_x: u32) {
    if vertices_per_group == 0 || group_count_x == 0 {
        return;
    }
    // SAFETY: live open graphics command list with Corner VS PSO bound.
    unsafe {
        list.list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list.list.DrawInstanced(vertices_per_group, group_count_x, 0, 0);
    }
}

/// Executes an indirect Corner `vs_6_6` mesh draw via `crate::indirect`'s `cs_5_1` clamp
/// shader (`CORNER_MESH_EXPAND` 3-dword -> 4-dword rewrite with full `count_buf` support)
/// and the cached 1-argument `D3D12_INDIRECT_ARGUMENT_TYPE_DRAW` signature (`stride = 16`).
pub(crate) fn execute_indirect_mesh_corner(
    list: &HostList,
    vertices_per_group: u32,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    stride: u32,
    max_records: u32,
) -> bool {
    if vertices_per_group == 0 || max_records == 0 {
        return true;
    }
    let Some((dst, dst_at)) =
        crate::indirect::expand_corner_mesh_draw(list, src, count, stride, max_records, vertices_per_group)
    else {
        return false;
    };
    let Some(sig) = crate::indirect::corner_mesh_draw_signature() else {
        return false;
    };
    // SAFETY: `dst` holds `max_records * 16` bytes written by `expand_corner_mesh_draw`
    // and ordered by `Wait::ClampAfter`; `sig` is an immortal 1-arg `DRAW` signature.
    unsafe {
        list.list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list.list.ExecuteIndirect(
            sig,
            max_records,
            &dst,
            dst_at,
            count.map(|(buf, _)| buf),
            count.map_or(0, |(_, off)| off),
        );
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_parity() -> BindingParity {
        BindingParity {
            user_data_dwords: 16,
            static_sampler_count: 3,
            root_cbvs: vec![0, 1],
            root_srvs: vec![2, 3, 252, 253],
            root_uavs: vec![0],
        }
    }

    #[test]
    fn binding_parity_checks_every_root_surface() {
        let orig = sample_parity();
        assert!(check_binding_parity(&orig, &orig).is_ok());

        let mut bad = orig.clone();
        bad.user_data_dwords = 20;
        assert!(check_binding_parity(&orig, &bad).unwrap_err().contains("user_data"));

        let mut bad = orig.clone();
        bad.static_sampler_count = 2;
        assert!(check_binding_parity(&orig, &bad).unwrap_err().contains("static_samplers"));

        let mut bad = orig.clone();
        bad.root_cbvs.push(4);
        assert!(check_binding_parity(&orig, &bad).unwrap_err().contains("root_cbvs"));

        let mut bad = orig.clone();
        bad.root_srvs.pop();
        assert!(check_binding_parity(&orig, &bad).unwrap_err().contains("root_srvs"));

        let mut bad = orig.clone();
        bad.root_uavs.push(5);
        assert!(check_binding_parity(&orig, &bad).unwrap_err().contains("root_uavs"));
    }

    #[test]
    fn corner_pso_rejects_invalid_vertex_multiples_before_driver_call() {
        let orig = sample_parity();
        let bad = CornerMeshArtifact {
            vs_dxil: vec![1, 2, 3, 4],
            ps_dxil: None,
            vertices_per_group: 10,
            bindings: orig.clone(),
        };
        let err = build_corner_mesh_pso(&orig, &bad, |_, _| unreachable!()).unwrap_err();
        assert!(err.contains("multiple of 3"));

        let empty = CornerMeshArtifact {
            vs_dxil: Vec::new(),
            ps_dxil: None,
            vertices_per_group: 384,
            bindings: orig.clone(),
        };
        let err = build_corner_mesh_pso(&orig, &empty, |_, _| unreachable!()).unwrap_err();
        assert!(err.contains("empty VS DXIL"));
    }
}
