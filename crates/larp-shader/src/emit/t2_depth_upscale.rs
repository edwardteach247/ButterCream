//! Pure-Rust SM 6.6 `PS_DepthUpscale` emitter (`W23D-6`, after `134-doomsday` `6b21ecf` /
//! `runtime/native/src/cmdlist.rs:2868-3165`, GPL-3.0-or-later; ZERO `.hlsl`, ZERO `.dxil`,
//! ZERO `dxc.exe`).
//!
//! Replaces `postfx:CS_DepthUpscale_ba568097_Wrapped` (`8785ab1537cc04cc83b8a66b1f90de1a`, UAV
//! compute pass requiring `D32_FLOAT` `DSV|UAV`) with a full-screen `DrawInstanced(3, 1, 0, 0)`
//! pixel shader writing `SV_Depth` directly into a native writable `D32_FLOAT` DSV.
//!
//! ## Contract with `larp-gpu` (coordinator runtime glue)
//! - Root signature:
//!   - Root parameter 0: 4 x 32-bit root constants at `b0, space0`:
//!     `[src_depth_srv_heap_slot, (1.0 / dst_w).to_bits(), (1.0 / dst_h).to_bits(), 0]`.
//!   - Static sampler `s0, space0`: point-clamp (`D3D12_FILTER_MIN_MAG_MIP_POINT`,
//!     `ADDRESS_CLAMP` on U/V/W, `MaxLOD = 12.0`).
//!   - Flag: `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED`.
//! - Pipeline state: `VS` = full-screen triangle (`SV_Position` in `[0..dst_w, 0..dst_h]`),
//!   `PS` = [`emit_ps`], `NumRenderTargets = 0`, `DSVFormat = DXGI_FORMAT_D32_FLOAT` (or matching
//!   destination depth format), `DepthEnable = TRUE`, `DepthWriteMask = ALL`, `DepthFunc = ALWAYS`.
//! - Draw: `IASetPrimitiveTopology(TRIANGLELIST)`, `OMSetRenderTargets(0, None, false, Some(&dsv))`,
//!   `DrawInstanced(3, 1, 0, 0)`.

use super::bitcode::{Attr, Bin, Cast, Term};
use super::container::SigElement;
use super::sampler::StaticSampler;
use super::shader::Shader;
use super::{HostShader, StoreProvenance, UserData};
use crate::native::{HwStage, RootType};

/// Container hash of `postfx:CS_DepthUpscale_ba568097_Wrapped` replaced by [`emit_ps`].
pub const CS_DEPTH_UPSCALE_HASH: u64 = 0x8785_ab15_37cc_04cc;

/// Point-clamp static sampler bound at `s0, space0` matching `CANONICAL_SAMPLERS[2]`.
pub const POINT_CLAMP_SAMPLER: StaticSampler = StaticSampler {
    filter: 0, // D3D12_FILTER_MIN_MAG_MIP_POINT
    address: [3, 3, 3], // D3D12_TEXTURE_ADDRESS_MODE_CLAMP
    mip_lod_bias: 0.0,
    max_anisotropy: 1,
    comparison: 1, // D3D12_COMPARISON_FUNC_NEVER
    border: 0, // D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK
    min_lod: 0.0,
    max_lod: 12.0,
};

/// Returns whether `hash` is `postfx:CS_DepthUpscale_ba568097_Wrapped`.
#[inline]
pub fn is_cs_depth_upscale(hash: u64) -> bool {
    hash == CS_DEPTH_UPSCALE_HASH
}

/// Emits the pure-Rust SM 6.6 `ps_6_6` depth-upscale shader writing `SV_Depth` directly from
/// `ResourceDescriptorHeap[b0.x]` sampled at `SV_Position.xy * b0.yz` (LOD 0).
pub fn emit_ps() -> HostShader {
    let mut s = Shader::new(true);
    s.inputs = vec![SigElement {
        name: "SV_Position".into(),
        index: 0,
        kind: 3, // SV_Position
        comp: 9, // f32
        interp: 4, // noperspective
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 3, // .xy read
        half: false,
    }];
    s.outputs = vec![SigElement {
        name: "SV_Depth".into(),
        index: 0,
        kind: 17, // SV_Depth
        comp: 9, // f32
        interp: 0,
        row: None,
        col: 0,
        cols: 1,
        usage: 1,
        half: false,
    }];
    s.user_data = 4;
    s.samplers = 1;

    let b = s.entry;
    let ud_h = s.user_data_handle();
    let samp_h = s.sampler_handle(b, 0);

    let zero_i = s.m.i32(0);
    let i32_undef = s.m.undef(s.t.i32);
    let f32_undef = s.m.undef(s.t.f32);
    let f32_zero = s.m.f32(0.0f32.to_bits());
    let col0_i8 = s.m.i8(0);
    let col1_i8 = s.m.i8(1);

    // b0[0] = (src_slot, inv_dst_w, inv_dst_h, 0)
    let ud = s.op(
        b,
        "cbufferLoadLegacy.i32",
        Attr::ReadOnly,
        s.t.cbuf_ret,
        59,
        &[ud_h, zero_i],
    );
    let src_slot = s.m.extract(b, ud, 0);
    let inv_w_bits = s.m.extract(b, ud, 1);
    let inv_h_bits = s.m.extract(b, ud, 2);
    let inv_w = s.m.cast(b, Cast::Bitcast, inv_w_bits, s.t.f32);
    let inv_h = s.m.cast(b, Cast::Bitcast, inv_h_bits, s.t.f32);

    // SV_Position.xy (already at pixel centers x+0.5, y+0.5).
    let pos_x = s.op(
        b,
        "loadInput.f32",
        Attr::ReadNone,
        s.t.f32,
        4,
        &[zero_i, zero_i, col0_i8, i32_undef],
    );
    let pos_y = s.op(
        b,
        "loadInput.f32",
        Attr::ReadNone,
        s.t.f32,
        4,
        &[zero_i, zero_i, col1_i8, i32_undef],
    );
    let uv_x = s.m.bin(b, Bin::Mul, pos_x, inv_w);
    let uv_y = s.m.bin(b, Bin::Mul, pos_y, inv_h);

    // ResourceDescriptorHeap[src_slot] as Texture2D<float4> SRV (kind = 2, f32 = 0x409).
    let tex_h = s.heap_handle(b, src_slot, false, false, (2, 0x409));
    let sampled = s.op(
        b,
        "sampleLevel.f32",
        Attr::ReadOnly,
        s.t.res_ret,
        62,
        &[
            tex_h, samp_h, uv_x, uv_y, f32_undef, f32_undef, i32_undef, i32_undef, i32_undef,
            f32_zero,
        ],
    );
    let depth = s.m.extract(b, sampled, 0);

    // Store SV_Depth (output sig 0, row 0, col 0).
    s.op(
        b,
        "storeOutput.f32",
        Attr::NoUnwind,
        s.t.void,
        5,
        &[zero_i, zero_i, col0_i8, depth],
    );
    s.m.terminate(b, Term::Ret);

    let ud_reg = s.user_data_reg() as u8;
    let mut stores = StoreProvenance::no_stores();
    let dxil = s.finish_with_stores(&mut stores);

    HostShader {
        stage: HwStage::Ps,
        dxil,
        user_data: vec![
            UserData { index: 0, slot: 0, root: RootType::Constants, dword: 0 },
            UserData { index: 1, slot: 0, root: RootType::Constants, dword: 1 },
            UserData { index: 2, slot: 0, root: RootType::Constants, dword: 2 },
            UserData { index: 3, slot: 0, root: RootType::Constants, dword: 3 },
        ],
        samplers: vec![[0; 4]],
        static_samplers: vec![POINT_CLAMP_SAMPLER],
        global_samplers_mask: 0,
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
        user_data_reg: ud_reg,
        packed_t252: false,
        direct_constants: Vec::new(),
        direct_manifest: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dxbc::{Container, FourCC};

    #[test]
    fn emits_valid_ps_6_6_container_with_sv_depth_and_point_sampler() {
        assert!(is_cs_depth_upscale(CS_DEPTH_UPSCALE_HASH));
        assert!(!is_cs_depth_upscale(CS_DEPTH_UPSCALE_HASH ^ 1));

        let shader = emit_ps();
        assert_eq!(shader.stage, HwStage::Ps);
        assert_eq!(shader.user_data.len(), 4);
        assert_eq!(shader.static_samplers, vec![POINT_CLAMP_SAMPLER]);
        assert!(!shader.dxil.is_empty());

        let container = Container::parse(&shader.dxil).expect("valid DXBC container");
        assert!(container.part(FourCC::DXIL).is_some(), "missing DXIL part");
        let isg = container.part(FourCC::ISG1).expect("missing ISG1 part");
        let osg = container.part(FourCC::OSG1).expect("missing OSG1 part");
        assert!(
            isg.data.windows(b"SV_Position".len()).any(|w| w == b"SV_Position"),
            "ISG1 must declare SV_Position"
        );
        assert!(
            osg.data.windows(b"SV_Depth".len()).any(|w| w == b"SV_Depth"),
            "OSG1 must declare SV_Depth"
        );
    }
}
