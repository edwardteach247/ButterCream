//! Indirect `DispatchRays` argument converter (`V5-B2`) for DXR 1.2 RayGen SER.
//!
//! Converts a title's 12-byte indirect compute dispatch buffer
//! (`D3D12_DISPATCH_ARGUMENTS { ThreadGroupCountX, ThreadGroupCountY, ThreadGroupCountZ }`)
//! into a 104-byte `D3D12_DISPATCH_RAYS_DESC` on the GPU via a 1-thread SM 6.6
//! compute pass (`[numthreads(1, 1, 1)]`), preserving all Shader Binding Table
//! (`RayGenerationShaderRecord`, `MissShaderTable`, `HitGroupTable`,
//! `CallableShaderTable`) addresses/sizes/strides while scaling group counts by
//! `threads_per_group` and clamping total ray threads to D3D12's `2^30` limit.
//!
//! Zero descriptor-heap bindings are touched (root constants `b0` + root SRV `t0`
//! + root UAV `u0` = 32 DWORDs), so callers can dispatch this converter right
//! before `ExecuteIndirect` without disturbing the active shader-visible heap.

#![allow(dead_code)]

use std::mem::{align_of, offset_of, size_of};
use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_SIGNATURE_DESC, D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_DISPATCH_RAYS_DESC,
    D3D12_GPU_VIRTUAL_ADDRESS_RANGE, D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE,
    D3D12_INDIRECT_ARGUMENT_DESC, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS,
    D3D12_PIPELINE_STATE_FLAG_NONE, D3D12_RAYTRACING_SHADER_RECORD_BYTE_ALIGNMENT,
    D3D12_RAYTRACING_SHADER_TABLE_BYTE_ALIGNMENT, D3D12_ROOT_CONSTANTS, D3D12_ROOT_DESCRIPTOR,
    D3D12_ROOT_PARAMETER, D3D12_ROOT_PARAMETER_0, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
    D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_ROOT_SIGNATURE_DESC,
    D3D12_ROOT_SIGNATURE_FLAG_NONE, D3D12_SHADER_BYTECODE, D3D12_SHADER_VISIBILITY_ALL,
    D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES, D3D_ROOT_SIGNATURE_VERSION_1_0,
    D3D12SerializeRootSignature, ID3D12CommandSignature, ID3D12Device, ID3D12GraphicsCommandList,
    ID3D12PipelineState, ID3D12RootSignature,
};

/// Architectural guardrail (`V5-B2`): ButterCream preserves **hint-only** DXR 1.2
/// SER (`dx::MaybeReorderThread` in RayGen, zero `HitObject`) to prevent the
/// `0x887A0006` Blackwell TDR observed with `HitObject` pipelines.
pub(crate) const SER_HINT_ONLY: bool = true;

/// Required GPU virtual-address alignment for every non-null DXR Shader Binding Table
/// (`D3D12_RAYTRACING_SHADER_TABLE_BYTE_ALIGNMENT` = 64 bytes).
pub(crate) const SBT_TABLE_ALIGNMENT: u64 = D3D12_RAYTRACING_SHADER_TABLE_BYTE_ALIGNMENT as u64;

/// Required byte alignment for every non-zero DXR Shader Binding Table record stride
/// (`D3D12_RAYTRACING_SHADER_RECORD_BYTE_ALIGNMENT` = 32 bytes).
pub(crate) const SBT_RECORD_ALIGNMENT: u64 = D3D12_RAYTRACING_SHADER_RECORD_BYTE_ALIGNMENT as u64;

/// Size of a single DXR shader identifier (`D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES` = 32 bytes).
pub(crate) const SHADER_IDENTIFIER_BYTES: u64 = D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES as u64;

/// Exact byte size of `D3D12_DISPATCH_RAYS_DESC` (104 bytes, 8-byte aligned).
pub(crate) const DISPATCH_RAYS_DESC_BYTES: usize = 104;

/// D3D12 DXR architectural cap on total ray threads per `DispatchRays` call
/// (`Width * Height * Depth <= 2^30`).
pub(crate) const MAX_DISPATCH_RAYS_THREADS: u32 = 1u32 << 30;

/// Number of 32-bit root constants in `cbuffer Constants : register(b0)`.
pub(crate) const ARG_CONVERTER_ROOT_CONSTANTS: usize = 28;

/// Layout-identical mirror of `D3D12_GPU_VIRTUAL_ADDRESS_RANGE` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GpuAddressRange {
    pub start_address: u64,
    pub size_in_bytes: u64,
}

impl GpuAddressRange {
    #[inline]
    pub(crate) const fn to_d3d12(self) -> D3D12_GPU_VIRTUAL_ADDRESS_RANGE {
        D3D12_GPU_VIRTUAL_ADDRESS_RANGE {
            StartAddress: self.start_address,
            SizeInBytes: self.size_in_bytes,
        }
    }
}

/// Layout-identical mirror of `D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GpuAddressRangeAndStride {
    pub start_address: u64,
    pub size_in_bytes: u64,
    pub stride_in_bytes: u64,
}

impl GpuAddressRangeAndStride {
    #[inline]
    pub(crate) const fn to_d3d12(self) -> D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE {
        D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE {
            StartAddress: self.start_address,
            SizeInBytes: self.size_in_bytes,
            StrideInBytes: self.stride_in_bytes,
        }
    }
}

/// Byte-exact `#[repr(C)]` layout of `D3D12_DISPATCH_RAYS_DESC` (104 bytes, 26 DWORDs)
/// written by the GPU indirect arg converter and consumed by
/// `D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DispatchRaysDescLayout {
    pub ray_generation_shader_record: GpuAddressRange,
    pub miss_shader_table: GpuAddressRangeAndStride,
    pub hit_group_table: GpuAddressRangeAndStride,
    pub callable_shader_table: GpuAddressRangeAndStride,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub _pad: u32,
}

const _: () = {
    assert!(size_of::<GpuAddressRange>() == 16);
    assert!(size_of::<GpuAddressRange>() == size_of::<D3D12_GPU_VIRTUAL_ADDRESS_RANGE>());
    assert!(size_of::<GpuAddressRangeAndStride>() == 24);
    assert!(
        size_of::<GpuAddressRangeAndStride>() == size_of::<D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE>()
    );
    assert!(size_of::<DispatchRaysDescLayout>() == DISPATCH_RAYS_DESC_BYTES);
    assert!(size_of::<DispatchRaysDescLayout>() == size_of::<D3D12_DISPATCH_RAYS_DESC>());
    assert!(align_of::<DispatchRaysDescLayout>() == align_of::<D3D12_DISPATCH_RAYS_DESC>());

    assert!(
        offset_of!(DispatchRaysDescLayout, ray_generation_shader_record)
            == offset_of!(D3D12_DISPATCH_RAYS_DESC, RayGenerationShaderRecord)
    );
    assert!(
        offset_of!(DispatchRaysDescLayout, miss_shader_table)
            == offset_of!(D3D12_DISPATCH_RAYS_DESC, MissShaderTable)
    );
    assert!(
        offset_of!(DispatchRaysDescLayout, hit_group_table)
            == offset_of!(D3D12_DISPATCH_RAYS_DESC, HitGroupTable)
    );
    assert!(
        offset_of!(DispatchRaysDescLayout, callable_shader_table)
            == offset_of!(D3D12_DISPATCH_RAYS_DESC, CallableShaderTable)
    );
    assert!(
        offset_of!(DispatchRaysDescLayout, width) == offset_of!(D3D12_DISPATCH_RAYS_DESC, Width)
    );
    assert!(
        offset_of!(DispatchRaysDescLayout, height) == offset_of!(D3D12_DISPATCH_RAYS_DESC, Height)
    );
    assert!(
        offset_of!(DispatchRaysDescLayout, depth) == offset_of!(D3D12_DISPATCH_RAYS_DESC, Depth)
    );
};

impl DispatchRaysDescLayout {
    /// Converts this layout into the Windows D3D12 `D3D12_DISPATCH_RAYS_DESC`.
    #[inline]
    pub(crate) const fn to_d3d12(self) -> D3D12_DISPATCH_RAYS_DESC {
        D3D12_DISPATCH_RAYS_DESC {
            RayGenerationShaderRecord: self.ray_generation_shader_record.to_d3d12(),
            MissShaderTable: self.miss_shader_table.to_d3d12(),
            HitGroupTable: self.hit_group_table.to_d3d12(),
            CallableShaderTable: self.callable_shader_table.to_d3d12(),
            Width: self.width,
            Height: self.height,
            Depth: self.depth,
        }
    }

    /// Serializes the 104-byte descriptor into little-endian bytes matching the GPU UAV write.
    pub(crate) fn to_le_bytes(self) -> [u8; DISPATCH_RAYS_DESC_BYTES] {
        let mut out = [0u8; DISPATCH_RAYS_DESC_BYTES];
        out[0..8].copy_from_slice(&self.ray_generation_shader_record.start_address.to_le_bytes());
        out[8..16].copy_from_slice(&self.ray_generation_shader_record.size_in_bytes.to_le_bytes());
        out[16..24].copy_from_slice(&self.miss_shader_table.start_address.to_le_bytes());
        out[24..32].copy_from_slice(&self.miss_shader_table.size_in_bytes.to_le_bytes());
        out[32..40].copy_from_slice(&self.miss_shader_table.stride_in_bytes.to_le_bytes());
        out[40..48].copy_from_slice(&self.hit_group_table.start_address.to_le_bytes());
        out[48..56].copy_from_slice(&self.hit_group_table.size_in_bytes.to_le_bytes());
        out[56..64].copy_from_slice(&self.hit_group_table.stride_in_bytes.to_le_bytes());
        out[64..72].copy_from_slice(&self.callable_shader_table.start_address.to_le_bytes());
        out[72..80].copy_from_slice(&self.callable_shader_table.size_in_bytes.to_le_bytes());
        out[80..88].copy_from_slice(&self.callable_shader_table.stride_in_bytes.to_le_bytes());
        out[88..92].copy_from_slice(&self.width.to_le_bytes());
        out[92..96].copy_from_slice(&self.height.to_le_bytes());
        out[96..100].copy_from_slice(&self.depth.to_le_bytes());
        out[100..104].copy_from_slice(&self._pad.to_le_bytes());
        out
    }
}

/// Static SBT & workgroup template used to synthesize a 104-byte
/// `D3D12_DISPATCH_RAYS_DESC` from an indirect compute `[gx, gy, gz]` triplet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IndirectDispatchRaysTemplate {
    pub ray_generation_shader_record: GpuAddressRange,
    pub miss_shader_table: GpuAddressRangeAndStride,
    pub hit_group_table: GpuAddressRangeAndStride,
    pub callable_shader_table: GpuAddressRangeAndStride,
    pub threads_per_group: [u32; 3],
    pub max_total_rays: u32,
}

impl IndirectDispatchRaysTemplate {
    /// Builds a RayGen-only template (e.g., for `larp_ser_group_id_32()` shaders
    /// using inline `RayQuery` + hint-only `dx::MaybeReorderThread`) with empty
    /// Miss/HitGroup/Callable tables and the D3D12 `2^30` ray-thread ceiling.
    #[inline]
    pub(crate) const fn raygen_only(
        sbt_gpu_va: u64,
        raygen_record_bytes: u64,
        threads_per_group: [u32; 3],
    ) -> Self {
        Self {
            ray_generation_shader_record: GpuAddressRange {
                start_address: sbt_gpu_va,
                size_in_bytes: raygen_record_bytes,
            },
            miss_shader_table: GpuAddressRangeAndStride {
                start_address: 0,
                size_in_bytes: 0,
                stride_in_bytes: 0,
            },
            hit_group_table: GpuAddressRangeAndStride {
                start_address: 0,
                size_in_bytes: 0,
                stride_in_bytes: 0,
            },
            callable_shader_table: GpuAddressRangeAndStride {
                start_address: 0,
                size_in_bytes: 0,
                stride_in_bytes: 0,
            },
            threads_per_group,
            max_total_rays: MAX_DISPATCH_RAYS_THREADS,
        }
    }

    /// Validates all D3D12 DXR alignment and sizing requirements for the SBT fields.
    pub(crate) fn validate_sbt(&self) -> Result<(), &'static str> {
        let rg = self.ray_generation_shader_record;
        if rg.start_address == 0 {
            return Err("RayGenerationShaderRecord.StartAddress must be non-zero");
        }
        if rg.start_address % SBT_TABLE_ALIGNMENT != 0 {
            return Err("RayGenerationShaderRecord.StartAddress must be 64-byte aligned");
        }
        if rg.size_in_bytes < SHADER_IDENTIFIER_BYTES {
            return Err("RayGenerationShaderRecord.SizeInBytes must be >= 32 bytes");
        }
        for tbl in [self.miss_shader_table, self.hit_group_table, self.callable_shader_table] {
            if tbl.start_address != 0 {
                if tbl.start_address % SBT_TABLE_ALIGNMENT != 0 {
                    return Err("SBT table StartAddress must be 64-byte aligned");
                }
                if tbl.stride_in_bytes % SBT_RECORD_ALIGNMENT != 0 {
                    return Err("SBT table StrideInBytes must be 32-byte aligned");
                }
                if tbl.size_in_bytes == 0 {
                    return Err("Non-null SBT table must have non-zero SizeInBytes");
                }
            } else if tbl.size_in_bytes != 0 || tbl.stride_in_bytes != 0 {
                return Err("Null SBT table must have zero SizeInBytes and StrideInBytes");
            }
        }
        Ok(())
    }

    /// Packs root constants (`b0`, 28 DWORDs) for [`INDIRECT_DISPATCH_RAYS_ARG_CS_DXIL`].
    #[inline]
    pub(crate) const fn root_constants(
        &self,
        src_byte_offset: u32,
        dst_byte_offset: u32,
    ) -> IndirectRaysArgConstants {
        IndirectRaysArgConstants {
            raygen_addr_lo: self.ray_generation_shader_record.start_address as u32,
            raygen_addr_hi: (self.ray_generation_shader_record.start_address >> 32) as u32,
            raygen_size_lo: self.ray_generation_shader_record.size_in_bytes as u32,
            raygen_size_hi: (self.ray_generation_shader_record.size_in_bytes >> 32) as u32,
            miss_addr_lo: self.miss_shader_table.start_address as u32,
            miss_addr_hi: (self.miss_shader_table.start_address >> 32) as u32,
            miss_size_lo: self.miss_shader_table.size_in_bytes as u32,
            miss_size_hi: (self.miss_shader_table.size_in_bytes >> 32) as u32,
            miss_stride_lo: self.miss_shader_table.stride_in_bytes as u32,
            miss_stride_hi: (self.miss_shader_table.stride_in_bytes >> 32) as u32,
            hit_addr_lo: self.hit_group_table.start_address as u32,
            hit_addr_hi: (self.hit_group_table.start_address >> 32) as u32,
            hit_size_lo: self.hit_group_table.size_in_bytes as u32,
            hit_size_hi: (self.hit_group_table.size_in_bytes >> 32) as u32,
            hit_stride_lo: self.hit_group_table.stride_in_bytes as u32,
            hit_stride_hi: (self.hit_group_table.stride_in_bytes >> 32) as u32,
            call_addr_lo: self.callable_shader_table.start_address as u32,
            call_addr_hi: (self.callable_shader_table.start_address >> 32) as u32,
            call_size_lo: self.callable_shader_table.size_in_bytes as u32,
            call_size_hi: (self.callable_shader_table.size_in_bytes >> 32) as u32,
            call_stride_lo: self.callable_shader_table.stride_in_bytes as u32,
            call_stride_hi: (self.callable_shader_table.stride_in_bytes >> 32) as u32,
            threads_x: self.threads_per_group[0],
            threads_y: self.threads_per_group[1],
            threads_z: self.threads_per_group[2],
            src_byte_offset,
            dst_byte_offset,
            max_total_rays: self.max_total_rays,
        }
    }
}

/// 28-DWORD root constant block (`cbuffer Constants : register(b0)`) matching
/// [`INDIRECT_DISPATCH_RAYS_ARG_CS_HLSL`] field-for-field.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IndirectRaysArgConstants {
    pub raygen_addr_lo: u32,
    pub raygen_addr_hi: u32,
    pub raygen_size_lo: u32,
    pub raygen_size_hi: u32,
    pub miss_addr_lo: u32,
    pub miss_addr_hi: u32,
    pub miss_size_lo: u32,
    pub miss_size_hi: u32,
    pub miss_stride_lo: u32,
    pub miss_stride_hi: u32,
    pub hit_addr_lo: u32,
    pub hit_addr_hi: u32,
    pub hit_size_lo: u32,
    pub hit_size_hi: u32,
    pub hit_stride_lo: u32,
    pub hit_stride_hi: u32,
    pub call_addr_lo: u32,
    pub call_addr_hi: u32,
    pub call_size_lo: u32,
    pub call_size_hi: u32,
    pub call_stride_lo: u32,
    pub call_stride_hi: u32,
    pub threads_x: u32,
    pub threads_y: u32,
    pub threads_z: u32,
    pub src_byte_offset: u32,
    pub dst_byte_offset: u32,
    pub max_total_rays: u32,
}

const _: () = {
    assert!(size_of::<IndirectRaysArgConstants>() == ARG_CONVERTER_ROOT_CONSTANTS * 4);
};

impl IndirectRaysArgConstants {
    #[inline]
    pub(crate) const fn as_dwords(&self) -> [u32; ARG_CONVERTER_ROOT_CONSTANTS] {
        [
            self.raygen_addr_lo,
            self.raygen_addr_hi,
            self.raygen_size_lo,
            self.raygen_size_hi,
            self.miss_addr_lo,
            self.miss_addr_hi,
            self.miss_size_lo,
            self.miss_size_hi,
            self.miss_stride_lo,
            self.miss_stride_hi,
            self.hit_addr_lo,
            self.hit_addr_hi,
            self.hit_size_lo,
            self.hit_size_hi,
            self.hit_stride_lo,
            self.hit_stride_hi,
            self.call_addr_lo,
            self.call_addr_hi,
            self.call_size_lo,
            self.call_size_hi,
            self.call_stride_lo,
            self.call_stride_hi,
            self.threads_x,
            self.threads_y,
            self.threads_z,
            self.src_byte_offset,
            self.dst_byte_offset,
            self.max_total_rays,
        ]
    }
}

/// Exact CPU reference model of [`INDIRECT_DISPATCH_RAYS_ARG_CS_HLSL`], producing the
/// bit-identical 104-byte [`DispatchRaysDescLayout`] from indirect `[gx, gy, gz]` counts.
pub(crate) const fn patch_dispatch_rays_desc_cpu(
    template: &IndirectDispatchRaysTemplate,
    groups: [u32; 3],
) -> DispatchRaysDescLayout {
    let limit = if template.max_total_rays != 0 && template.max_total_rays <= MAX_DISPATCH_RAYS_THREADS {
        template.max_total_rays
    } else {
        MAX_DISPATCH_RAYS_THREADS
    };
    let tx = template.threads_per_group[0];
    let ty = template.threads_per_group[1];
    let tz = template.threads_per_group[2];
    let mut w = 0u32;
    let mut h = 0u32;
    let mut d = 0u32;
    if groups[0] != 0 && groups[1] != 0 && groups[2] != 0 && tx != 0 && ty != 0 && tz != 0 {
        let max_gx = limit / tx;
        let cx = if groups[0] < max_gx { groups[0] } else { max_gx };
        w = cx * tx;
        if w != 0 {
            let max_gy = (limit / w) / ty;
            let cy = if groups[1] < max_gy { groups[1] } else { max_gy };
            h = cy * ty;
            if h != 0 {
                let max_gz = (limit / (w * h)) / tz;
                let cz = if groups[2] < max_gz { groups[2] } else { max_gz };
                d = cz * tz;
            }
        }
        if w == 0 || h == 0 || d == 0 {
            w = 0;
            h = 0;
            d = 0;
        }
    }
    DispatchRaysDescLayout {
        ray_generation_shader_record: template.ray_generation_shader_record,
        miss_shader_table: template.miss_shader_table,
        hit_group_table: template.hit_group_table,
        callable_shader_table: template.callable_shader_table,
        width: w,
        height: h,
        depth: d,
        _pad: 0,
    }
}

/// Source HLSL (`cs_6_6`, entry `main`, zero `Int64ShaderOps`) compiled into
/// [`INDIRECT_DISPATCH_RAYS_ARG_CS_DXIL`].
pub(crate) const INDIRECT_DISPATCH_RAYS_ARG_CS_HLSL: &str = r#"
cbuffer Constants : register(b0) {
    uint raygen_addr_lo;
    uint raygen_addr_hi;
    uint raygen_size_lo;
    uint raygen_size_hi;
    uint miss_addr_lo;
    uint miss_addr_hi;
    uint miss_size_lo;
    uint miss_size_hi;
    uint miss_stride_lo;
    uint miss_stride_hi;
    uint hit_addr_lo;
    uint hit_addr_hi;
    uint hit_size_lo;
    uint hit_size_hi;
    uint hit_stride_lo;
    uint hit_stride_hi;
    uint call_addr_lo;
    uint call_addr_hi;
    uint call_size_lo;
    uint call_size_hi;
    uint call_stride_lo;
    uint call_stride_hi;
    uint threads_x;
    uint threads_y;
    uint threads_z;
    uint src_byte_offset;
    uint dst_byte_offset;
    uint max_total_rays;
};

ByteAddressBuffer src_dispatch_args : register(t0);
RWByteAddressBuffer dst_rays_desc : register(u0);

[numthreads(1, 1, 1)]
void main() {
    uint3 g = src_dispatch_args.Load3(src_byte_offset);
    uint limit = (max_total_rays != 0u && max_total_rays <= 0x40000000u)
        ? max_total_rays
        : 0x40000000u;

    uint w = 0u;
    uint h = 0u;
    uint d = 0u;
    if (g.x != 0u && g.y != 0u && g.z != 0u
        && threads_x != 0u && threads_y != 0u && threads_z != 0u) {
        uint max_gx = limit / threads_x;
        w = min(g.x, max_gx) * threads_x;
        if (w != 0u) {
            uint max_gy = (limit / w) / threads_y;
            h = min(g.y, max_gy) * threads_y;
            if (h != 0u) {
                uint max_gz = (limit / (w * h)) / threads_z;
                d = min(g.z, max_gz) * threads_z;
            }
        }
        if (w == 0u || h == 0u || d == 0u) {
            w = 0u;
            h = 0u;
            d = 0u;
        }
    }

    uint o = dst_byte_offset;
    dst_rays_desc.Store4(o + 0u,  uint4(raygen_addr_lo, raygen_addr_hi, raygen_size_lo, raygen_size_hi));
    dst_rays_desc.Store4(o + 16u, uint4(miss_addr_lo, miss_addr_hi, miss_size_lo, miss_size_hi));
    dst_rays_desc.Store4(o + 32u, uint4(miss_stride_lo, miss_stride_hi, hit_addr_lo, hit_addr_hi));
    dst_rays_desc.Store4(o + 48u, uint4(hit_size_lo, hit_size_hi, hit_stride_lo, hit_stride_hi));
    dst_rays_desc.Store4(o + 64u, uint4(call_addr_lo, call_addr_hi, call_size_lo, call_size_hi));
    dst_rays_desc.Store4(o + 80u, uint4(call_stride_lo, call_stride_hi, w, h));
    dst_rays_desc.Store2(o + 96u, uint2(d, 0u));
}
"#;

/// Precompiled, signed SM 6.6 DXIL (`dxc -T cs_6_6 -E main -HV 2021 -O3 -Qstrip_debug -Qstrip_reflect`)
/// for [`INDIRECT_DISPATCH_RAYS_ARG_CS_HLSL`].
#[rustfmt::skip]
pub(crate) const INDIRECT_DISPATCH_RAYS_ARG_CS_DXIL: &[u8] = &[
    0x44, 0x58, 0x42, 0x43, 0x2A, 0x59, 0x73, 0x78, 0x12, 0x82, 0xF8, 0x46, 0xE3, 0x60, 0xC7, 0xC5,
    0x8E, 0xCD, 0xA7, 0x84, 0x01, 0x00, 0x00, 0x00, 0x4C, 0x0A, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00,
    0x38, 0x00, 0x00, 0x00, 0x48, 0x00, 0x00, 0x00, 0x58, 0x00, 0x00, 0x00, 0x68, 0x00, 0x00, 0x00,
    0x08, 0x01, 0x00, 0x00, 0x24, 0x01, 0x00, 0x00, 0x53, 0x46, 0x49, 0x30, 0x08, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x49, 0x53, 0x47, 0x31, 0x08, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x4F, 0x53, 0x47, 0x31, 0x08, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x50, 0x53, 0x56, 0x30, 0x98, 0x00, 0x00, 0x00,
    0x34, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0x05, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00,
    0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x0D, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0B, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x0B, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x6D, 0x61, 0x69,
    0x6E, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x48, 0x41, 0x53, 0x48, 0x14, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x8E, 0xC2, 0xAD, 0xDA, 0x8F, 0xBA, 0xFD, 0x68, 0x7D, 0x3F, 0xA0, 0xBB,
    0x7C, 0x24, 0x2F, 0x4C, 0x44, 0x58, 0x49, 0x4C, 0x20, 0x09, 0x00, 0x00, 0x66, 0x00, 0x05, 0x00,
    0x48, 0x02, 0x00, 0x00, 0x44, 0x58, 0x49, 0x4C, 0x06, 0x01, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00,
    0x08, 0x09, 0x00, 0x00, 0x42, 0x43, 0xC0, 0xDE, 0x21, 0x0C, 0x00, 0x00, 0x3F, 0x02, 0x00, 0x00,
    0x0B, 0x82, 0x20, 0x00, 0x02, 0x00, 0x00, 0x00, 0x13, 0x00, 0x00, 0x00, 0x07, 0x81, 0x23, 0x91,
    0x41, 0xC8, 0x04, 0x49, 0x06, 0x10, 0x32, 0x39, 0x92, 0x01, 0x84, 0x0C, 0x25, 0x05, 0x08, 0x19,
    0x1E, 0x04, 0x8B, 0x62, 0x80, 0x18, 0x45, 0x02, 0x42, 0x92, 0x0B, 0x42, 0xC4, 0x10, 0x32, 0x14,
    0x38, 0x08, 0x18, 0x4B, 0x0A, 0x32, 0x62, 0x88, 0x48, 0x90, 0x14, 0x20, 0x43, 0x46, 0x88, 0xA5,
    0x00, 0x19, 0x32, 0x42, 0xE4, 0x48, 0x0E, 0x90, 0x11, 0x23, 0xC4, 0x50, 0x41, 0x51, 0x81, 0x8C,
    0xE1, 0x83, 0xE5, 0x8A, 0x04, 0x31, 0x46, 0x06, 0x51, 0x18, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00,
    0x1B, 0x8C, 0xE0, 0xFF, 0xFF, 0xFF, 0xFF, 0x07, 0x40, 0x02, 0xAA, 0x0D, 0x86, 0xF0, 0xFF, 0xFF,
    0xFF, 0xFF, 0x03, 0x20, 0x01, 0xD4, 0x06, 0x62, 0xF8, 0xFF, 0xFF, 0xFF, 0xFF, 0x01, 0x90, 0x00,
    0x49, 0x18, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x13, 0x82, 0x60, 0x42, 0x20, 0x4C, 0x08, 0x06,
    0x00, 0x00, 0x00, 0x00, 0x89, 0x20, 0x00, 0x00, 0x45, 0x00, 0x00, 0x00, 0x32, 0x22, 0x88, 0x09,
    0x20, 0x64, 0x85, 0x04, 0x13, 0x23, 0xA4, 0x84, 0x04, 0x13, 0x23, 0xE3, 0x84, 0xA1, 0x90, 0x14,
    0x12, 0x4C, 0x8C, 0x8C, 0x0B, 0x84, 0xC4, 0x4C, 0x10, 0x84, 0xC1, 0x08, 0x40, 0x09, 0x00, 0x0A,
    0xE6, 0x08, 0xC0, 0xE0, 0xA6, 0xE1, 0xF2, 0x27, 0xEC, 0x21, 0x24, 0x7F, 0x25, 0xA4, 0x95, 0x98,
    0x7C, 0xE4, 0xB6, 0x51, 0x31, 0x0C, 0xC3, 0x30, 0xCC, 0x11, 0x20, 0x54, 0xDC, 0x33, 0x5C, 0xFE,
    0x84, 0x3D, 0x84, 0xE4, 0x87, 0x40, 0x33, 0x2C, 0x04, 0x0A, 0x8C, 0x72, 0x10, 0xC3, 0x31, 0x0C,
    0xC5, 0x40, 0x48, 0x21, 0x86, 0x61, 0x18, 0x48, 0x29, 0x0B, 0x30, 0x1C, 0xC3, 0x30, 0x0C, 0xC3,
    0x50, 0x0C, 0xC4, 0x1C, 0x35, 0x5C, 0xFE, 0x84, 0x3D, 0x84, 0xE4, 0x73, 0x1B, 0x55, 0xAC, 0xC4,
    0xE4, 0x23, 0xB7, 0x8D, 0x88, 0x61, 0x18, 0x86, 0x42, 0x38, 0xC3, 0x31, 0xD0, 0x73, 0xDB, 0x70,
    0xF9, 0x13, 0xF6, 0x10, 0x92, 0xBF, 0x12, 0x92, 0x43, 0x45, 0x02, 0x91, 0x46, 0xCE, 0x43, 0x44,
    0x13, 0x42, 0x48, 0x48, 0x18, 0x86, 0x42, 0x1C, 0xC3, 0x11, 0x91, 0x74, 0xD0, 0x70, 0xF9, 0x13,
    0xF6, 0x10, 0x92, 0xBF, 0x12, 0xD2, 0x86, 0x34, 0x03, 0x22, 0x86, 0x61, 0x28, 0xE6, 0x08, 0x82,
    0x52, 0x1C, 0x03, 0x35, 0x54, 0x64, 0x0D, 0x04, 0x1C, 0x26, 0x4D, 0x11, 0x25, 0x4C, 0xFE, 0x86,
    0x4D, 0x84, 0x36, 0x0C, 0x11, 0x21, 0x49, 0x1B, 0x55, 0x14, 0x44, 0x84, 0x82, 0x81, 0xB2, 0xD3,
    0xA4, 0x29, 0xA2, 0x84, 0xC9, 0x5F, 0xE1, 0x0D, 0x9B, 0x08, 0x6D, 0x18, 0x22, 0x42, 0x92, 0x36,
    0xAA, 0x28, 0x88, 0x08, 0x05, 0x03, 0x6D, 0x97, 0x70, 0x4E, 0x23, 0x4D, 0x40, 0x33, 0x49, 0x88,
    0x1B, 0x86, 0x61, 0x18, 0x86, 0x61, 0x18, 0x86, 0x61, 0x18, 0x86, 0x61, 0x18, 0x86, 0x61, 0x18,
    0x86, 0x61, 0x18, 0x86, 0x61, 0xA0, 0x6E, 0x8E, 0x00, 0x14, 0xA6, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x13, 0x14, 0x72, 0xC0, 0x87, 0x74, 0x60, 0x87, 0x36, 0x68, 0x87, 0x79, 0x68, 0x03, 0x72, 0xC0,
    0x87, 0x0D, 0xAF, 0x50, 0x0E, 0x6D, 0xD0, 0x0E, 0x7A, 0x50, 0x0E, 0x6D, 0x00, 0x0F, 0x7A, 0x30,
    0x07, 0x72, 0xA0, 0x07, 0x73, 0x20, 0x07, 0x6D, 0x90, 0x0E, 0x71, 0xA0, 0x07, 0x73, 0x20, 0x07,
    0x6D, 0x90, 0x0E, 0x78, 0xA0, 0x07, 0x73, 0x20, 0x07, 0x6D, 0x90, 0x0E, 0x71, 0x60, 0x07, 0x7A,
    0x30, 0x07, 0x72, 0xD0, 0x06, 0xE9, 0x30, 0x07, 0x72, 0xA0, 0x07, 0x73, 0x20, 0x07, 0x6D, 0x90,
    0x0E, 0x76, 0x40, 0x07, 0x7A, 0x60, 0x07, 0x74, 0xD0, 0x06, 0xE6, 0x10, 0x07, 0x76, 0xA0, 0x07,
    0x73, 0x20, 0x07, 0x6D, 0x60, 0x0E, 0x73, 0x20, 0x07, 0x7A, 0x30, 0x07, 0x72, 0xD0, 0x06, 0xE6,
    0x60, 0x07, 0x74, 0xA0, 0x07, 0x76, 0x40, 0x07, 0x6D, 0xE0, 0x0E, 0x78, 0xA0, 0x07, 0x71, 0x60,
    0x07, 0x7A, 0x30, 0x07, 0x72, 0xA0, 0x07, 0x76, 0x40, 0x07, 0x43, 0x9E, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x86, 0x3C, 0x08, 0x10, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x0C, 0x79, 0x14, 0x20, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x18, 0xF2, 0x30, 0x40, 0x00, 0x0C, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x30, 0xE4,
    0x79, 0x80, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x60, 0xC8, 0x23, 0x01, 0x01,
    0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xC0, 0x90, 0xC7, 0x02, 0x02, 0x40, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x2C, 0x10, 0x0C, 0x00, 0x00, 0x00, 0x32, 0x1E, 0x98, 0x14,
    0x19, 0x11, 0x4C, 0x90, 0x8C, 0x09, 0x26, 0x47, 0xC6, 0x04, 0x43, 0x1A, 0x4A, 0xA0, 0x18, 0x4A,
    0x62, 0x04, 0xA0, 0x2C, 0x0A, 0x3C, 0xA0, 0x10, 0xA8, 0x1A, 0x01, 0xA0, 0xAF, 0x40, 0x88, 0x9B,
    0x01, 0x20, 0x6F, 0x06, 0x80, 0xB4, 0x19, 0x00, 0x00, 0x00, 0x00, 0x00, 0x79, 0x18, 0x00, 0x00,
    0x3F, 0x00, 0x00, 0x00, 0x1A, 0x03, 0x4C, 0x90, 0x46, 0x02, 0x13, 0x44, 0x8F, 0x0C, 0x6F, 0xEC,
    0xED, 0x4D, 0x0C, 0x24, 0xC6, 0x25, 0xC7, 0x45, 0xC6, 0x06, 0x46, 0xC6, 0x25, 0xE6, 0x06, 0x04,
    0x45, 0x26, 0x86, 0x4C, 0x06, 0xC7, 0xEC, 0x46, 0xE6, 0x26, 0x65, 0x43, 0x10, 0x4C, 0x10, 0x86,
    0x63, 0x82, 0x30, 0x20, 0x1B, 0x84, 0x81, 0x98, 0x20, 0x0C, 0xC9, 0x06, 0x61, 0x30, 0x28, 0x8C,
    0xCD, 0x6D, 0x18, 0x10, 0x82, 0x98, 0x20, 0x0C, 0xCA, 0x04, 0x41, 0x93, 0x08, 0x4C, 0x10, 0x86,
    0x65, 0x43, 0xA2, 0x2C, 0x8C, 0xA2, 0x0C, 0x8D, 0x02, 0x6C, 0x08, 0x9C, 0x09, 0x02, 0x07, 0x4D,
    0x10, 0x2A, 0x67, 0xC3, 0xA2, 0x40, 0x8C, 0xA2, 0x0C, 0x4D, 0x14, 0x45, 0xC0, 0x86, 0x40, 0x9A,
    0x20, 0x78, 0xD1, 0x04, 0x61, 0x60, 0x36, 0x20, 0x0A, 0xC5, 0x28, 0xCA, 0x50, 0x01, 0x1B, 0x02,
    0x6B, 0x03, 0xF1, 0x4C, 0x17, 0x30, 0x41, 0x10, 0x00, 0x12, 0x6D, 0x61, 0x69, 0x6E, 0x13, 0x84,
    0xEF, 0x99, 0x20, 0x0C, 0xCD, 0x86, 0x61, 0x18, 0x86, 0x0D, 0x84, 0xB2, 0x71, 0xDD, 0x86, 0x22,
    0xD3, 0x00, 0xCC, 0xAB, 0xC2, 0xC6, 0x66, 0xD7, 0xE6, 0x92, 0x46, 0x56, 0xE6, 0x46, 0x37, 0x25,
    0x08, 0xAA, 0x90, 0xE1, 0xB9, 0xD8, 0x95, 0xC9, 0xCD, 0xA5, 0xBD, 0xB9, 0x4D, 0x09, 0x88, 0x26,
    0x64, 0x78, 0x2E, 0x76, 0x61, 0x6C, 0x76, 0x65, 0x72, 0x53, 0x02, 0xA3, 0x0E, 0x19, 0x9E, 0xCB,
    0x1C, 0x5A, 0x18, 0x59, 0x99, 0x5C, 0xD3, 0x1B, 0x59, 0x19, 0xDB, 0x94, 0x00, 0x29, 0x43, 0x86,
    0xE7, 0x22, 0x57, 0x36, 0xF7, 0x56, 0x27, 0x37, 0x56, 0x36, 0x37, 0x25, 0xB8, 0xEA, 0x90, 0xE1,
    0xB9, 0x94, 0xB9, 0xD1, 0xC9, 0xE5, 0x41, 0xBD, 0xA5, 0xB9, 0xD1, 0xCD, 0x4D, 0x09, 0x3C, 0x00,
    0x79, 0x18, 0x00, 0x00, 0x51, 0x00, 0x00, 0x00, 0x33, 0x08, 0x80, 0x1C, 0xC4, 0xE1, 0x1C, 0x66,
    0x14, 0x01, 0x3D, 0x88, 0x43, 0x38, 0x84, 0xC3, 0x8C, 0x42, 0x80, 0x07, 0x79, 0x78, 0x07, 0x73,
    0x98, 0x71, 0x0C, 0xE6, 0x00, 0x0F, 0xED, 0x10, 0x0E, 0xF4, 0x80, 0x0E, 0x33, 0x0C, 0x42, 0x1E,
    0xC2, 0xC1, 0x1D, 0xCE, 0xA1, 0x1C, 0x66, 0x30, 0x05, 0x3D, 0x88, 0x43, 0x38, 0x84, 0x83, 0x1B,
    0xCC, 0x03, 0x3D, 0xC8, 0x43, 0x3D, 0x8C, 0x03, 0x3D, 0xCC, 0x78, 0x8C, 0x74, 0x70, 0x07, 0x7B,
    0x08, 0x07, 0x79, 0x48, 0x87, 0x70, 0x70, 0x07, 0x7A, 0x70, 0x03, 0x76, 0x78, 0x87, 0x70, 0x20,
    0x87, 0x19, 0xCC, 0x11, 0x0E, 0xEC, 0x90, 0x0E, 0xE1, 0x30, 0x0F, 0x6E, 0x30, 0x0F, 0xE3, 0xF0,
    0x0E, 0xF0, 0x50, 0x0E, 0x33, 0x10, 0xC4, 0x1D, 0xDE, 0x21, 0x1C, 0xD8, 0x21, 0x1D, 0xC2, 0x61,
    0x1E, 0x66, 0x30, 0x89, 0x3B, 0xBC, 0x83, 0x3B, 0xD0, 0x43, 0x39, 0xB4, 0x03, 0x3C, 0xBC, 0x83,
    0x3C, 0x84, 0x03, 0x3B, 0xCC, 0xF0, 0x14, 0x76, 0x60, 0x07, 0x7B, 0x68, 0x07, 0x37, 0x68, 0x87,
    0x72, 0x68, 0x07, 0x37, 0x80, 0x87, 0x70, 0x90, 0x87, 0x70, 0x60, 0x07, 0x76, 0x28, 0x07, 0x76,
    0xF8, 0x05, 0x76, 0x78, 0x87, 0x77, 0x80, 0x87, 0x5F, 0x08, 0x87, 0x71, 0x18, 0x87, 0x72, 0x98,
    0x87, 0x79, 0x98, 0x81, 0x2C, 0xEE, 0xF0, 0x0E, 0xEE, 0xE0, 0x0E, 0xF5, 0xC0, 0x0E, 0xEC, 0x30,
    0x03, 0x62, 0xC8, 0xA1, 0x1C, 0xE4, 0xA1, 0x1C, 0xCC, 0xA1, 0x1C, 0xE4, 0xA1, 0x1C, 0xDC, 0x61,
    0x1C, 0xCA, 0x21, 0x1C, 0xC4, 0x81, 0x1D, 0xCA, 0x61, 0x06, 0xD6, 0x90, 0x43, 0x39, 0xC8, 0x43,
    0x39, 0x98, 0x43, 0x39, 0xC8, 0x43, 0x39, 0xB8, 0xC3, 0x38, 0x94, 0x43, 0x38, 0x88, 0x03, 0x3B,
    0x94, 0xC3, 0x2F, 0xBC, 0x83, 0x3C, 0xFC, 0x82, 0x3B, 0xD4, 0x03, 0x3B, 0xB0, 0xC3, 0x8C, 0xC8,
    0x21, 0x07, 0x7C, 0x70, 0x03, 0x72, 0x10, 0x87, 0x73, 0x70, 0x03, 0x7B, 0x08, 0x07, 0x79, 0x60,
    0x87, 0x70, 0xC8, 0x87, 0x77, 0xA8, 0x07, 0x7A, 0x98, 0x81, 0x3C, 0xE4, 0x80, 0x0F, 0x6E, 0x40,
    0x0F, 0xE5, 0xD0, 0x0E, 0xF0, 0x30, 0x83, 0x81, 0xC8, 0x01, 0x1F, 0xDC, 0x40, 0x1C, 0xE4, 0xA1,
    0x1C, 0xC2, 0x61, 0x1D, 0xDC, 0x40, 0x1C, 0xE4, 0x01, 0x00, 0x00, 0x00, 0x71, 0x20, 0x00, 0x00,
    0x1F, 0x00, 0x00, 0x00, 0x56, 0x40, 0x0D, 0x97, 0xEF, 0x3C, 0x3E, 0xD0, 0x34, 0xCE, 0x04, 0x4C,
    0x44, 0x08, 0x34, 0xC3, 0x42, 0x98, 0x00, 0x34, 0x5C, 0xBE, 0xF3, 0xF8, 0x01, 0xD2, 0x00, 0x11,
    0xE6, 0x23, 0xB7, 0x6D, 0x04, 0xDB, 0x70, 0xF9, 0xCE, 0xE3, 0x0B, 0x01, 0x55, 0x14, 0x44, 0x54,
    0x3A, 0xC0, 0x50, 0x12, 0x06, 0x20, 0x60, 0x3E, 0x72, 0xDB, 0x66, 0xD0, 0x0D, 0x97, 0xEF, 0x3C,
    0xBE, 0x10, 0x11, 0xC0, 0x44, 0x84, 0x40, 0x33, 0x2C, 0xC4, 0x17, 0x39, 0xCC, 0x86, 0x34, 0x03,
    0xD2, 0x18, 0x16, 0x70, 0x0D, 0x97, 0xEF, 0x3C, 0x7E, 0x04, 0x58, 0x1B, 0x55, 0x14, 0x44, 0x54,
    0x3A, 0xC0, 0xE0, 0x23, 0xB7, 0x6D, 0x03, 0xD8, 0x70, 0xF9, 0xCE, 0xE3, 0x47, 0x80, 0xB5, 0x51,
    0x45, 0x41, 0x44, 0xEC, 0xE4, 0x44, 0x84, 0x8F, 0xDC, 0xB6, 0x01, 0x10, 0x0C, 0x80, 0x34, 0x00,
    0x61, 0x20, 0x00, 0x00, 0xD4, 0x00, 0x00, 0x00, 0x13, 0x04, 0x49, 0x2C, 0x10, 0x00, 0x00, 0x00,
    0x14, 0x00, 0x00, 0x00, 0x34, 0xCC, 0x00, 0x14, 0xEC, 0x40, 0xD9, 0x15, 0xA6, 0x40, 0xC9, 0x0E,
    0x14, 0x54, 0x01, 0x02, 0x02, 0x02, 0x22, 0x94, 0x42, 0x69, 0x94, 0xA5, 0x40, 0x0D, 0x94, 0x25,
    0x50, 0x81, 0x14, 0x41, 0x01, 0x95, 0x41, 0x81, 0x15, 0x60, 0x40, 0x81, 0x06, 0x14, 0x70, 0x00,
    0x15, 0xE5, 0x51, 0x02, 0x45, 0x50, 0x0E, 0x65, 0x40, 0xD1, 0x1C, 0x82, 0xA7, 0xCC, 0x21, 0x6C,
    0xCC, 0x1C, 0xC2, 0xA2, 0x10, 0x35, 0x07, 0xA1, 0x28, 0x0A, 0x1A, 0x8C, 0x00, 0xCC, 0x41, 0x28,
    0x8A, 0x92, 0x06, 0x00, 0x23, 0x06, 0x08, 0x00, 0x82, 0x60, 0x60, 0xB1, 0xC1, 0x36, 0xA0, 0x01,
    0x19, 0x8C, 0x18, 0x20, 0x00, 0x08, 0x82, 0x81, 0xD5, 0x06, 0xDC, 0x90, 0x06, 0x65, 0x30, 0x62,
    0x80, 0x00, 0x20, 0x08, 0x06, 0x96, 0x1B, 0x74, 0x83, 0x1A, 0x98, 0xC1, 0x88, 0xC1, 0x01, 0x80,
    0x20, 0x18, 0x48, 0x70, 0x10, 0x06, 0x01, 0x32, 0x62, 0x70, 0x00, 0x20, 0x08, 0x06, 0x8F, 0x1C,
    0x84, 0x41, 0xE0, 0x06, 0xA3, 0x09, 0x41, 0x30, 0x62, 0x70, 0x00, 0x20, 0x08, 0x06, 0xD2, 0x1C,
    0x90, 0x41, 0xA1, 0x8C, 0x18, 0x28, 0x00, 0x08, 0x82, 0x01, 0x82, 0x07, 0x5D, 0x20, 0x98, 0xC1,
    0xC3, 0x06, 0xA3, 0x09, 0x01, 0x30, 0x9A, 0x20, 0x04, 0xA3, 0x09, 0x83, 0x30, 0x9A, 0x70, 0x0C,
    0x15, 0x84, 0x01, 0x0C, 0x37, 0x04, 0x66, 0x40, 0x06, 0xD3, 0x0D, 0xC3, 0x19, 0x04, 0xC3, 0x0D,
    0xC7, 0x1D, 0x84, 0xC1, 0x70, 0xC3, 0x81, 0x07, 0x61, 0x50, 0x42, 0xA0, 0xC3, 0x0D, 0x88, 0x1E,
    0x84, 0x41, 0x05, 0x82, 0xCE, 0x32, 0x04, 0x48, 0x30, 0x62, 0x70, 0x00, 0x20, 0x08, 0x06, 0x8F,
    0x28, 0xC4, 0x41, 0xC4, 0x06, 0xA3, 0x09, 0x81, 0x30, 0xDC, 0x10, 0xF8, 0x01, 0x18, 0xCC, 0x32,
    0x20, 0x42, 0x30, 0x9A, 0x30, 0x0C, 0xC3, 0x0D, 0x01, 0x28, 0x80, 0xC1, 0x2C, 0x03, 0x32, 0x04,
    0xA3, 0x09, 0x15, 0x30, 0xDC, 0x10, 0x88, 0x02, 0x18, 0xCC, 0x32, 0x20, 0x44, 0x50, 0x8D, 0x31,
    0x23, 0x06, 0x07, 0x00, 0x82, 0x60, 0xA0, 0xB0, 0x82, 0x1D, 0x50, 0x41, 0x05, 0x88, 0x0C, 0x37,
    0x04, 0xA6, 0x00, 0x06, 0xB3, 0x0C, 0x47, 0x11, 0x54, 0x24, 0x4C, 0x05, 0xC9, 0x8C, 0x18, 0x1C,
    0x00, 0x08, 0x82, 0x81, 0x12, 0x0B, 0x7B, 0x80, 0x05, 0x15, 0x2C, 0x32, 0xDC, 0x10, 0xAC, 0x02,
    0x18, 0xCC, 0x32, 0x1C, 0x46, 0x50, 0xC2, 0x21, 0x75, 0x05, 0x53, 0x41, 0x33, 0x23, 0x06, 0x07,
    0x00, 0x82, 0x60, 0xA0, 0xDC, 0x42, 0x28, 0x74, 0x41, 0x05, 0x8F, 0x0C, 0x37, 0x04, 0xB1, 0x00,
    0x06, 0xB3, 0x0C, 0x07, 0x12, 0xCC, 0x12, 0x20, 0x03, 0x35, 0x03, 0x59, 0x0C, 0x64, 0x21, 0x90,
    0x45, 0x40, 0x16, 0x00, 0x59, 0x1C, 0x9A, 0x31, 0x50, 0x33, 0x98, 0xC5, 0x60, 0x16, 0x82, 0x59,
    0x04, 0x66, 0x01, 0x98, 0xC5, 0x21, 0x19, 0x03, 0x35, 0x03, 0x5A, 0x0C, 0x68, 0x21, 0xA0, 0x45,
    0x80, 0x16, 0x00, 0x5A, 0x1C, 0x88, 0x31, 0x9A, 0x90, 0x06, 0xC2, 0x88, 0xC1, 0x01, 0x80, 0x20,
    0x18, 0x3C, 0xBC, 0xB0, 0x0A, 0x6B, 0x60, 0x0B, 0xA3, 0x09, 0x01, 0x30, 0x9A, 0x20, 0x04, 0xA3,
    0x09, 0x83, 0x30, 0x9A, 0x40, 0x0C, 0x23, 0x06, 0x07, 0x00, 0x82, 0x60, 0x20, 0x81, 0x43, 0x2C,
    0xCC, 0x41, 0x1E, 0x8C, 0x18, 0x38, 0x00, 0x08, 0x82, 0x01, 0x33, 0x0E, 0xB0, 0x10, 0x1C, 0xB3,
    0x50, 0x10, 0x83, 0xF0, 0x07, 0xB9, 0x30, 0x62, 0x70, 0x00, 0x20, 0x08, 0x06, 0x8F, 0x38, 0xC4,
    0x42, 0x1C, 0xFC, 0xC2, 0x68, 0x42, 0x00, 0x8C, 0x26, 0x08, 0xC1, 0x68, 0xC2, 0x20, 0x8C, 0x26,
    0x10, 0x43, 0x31, 0xAC, 0x00, 0x23, 0x06, 0x07, 0x00, 0x82, 0x60, 0x20, 0x9D, 0x03, 0x2E, 0xE8,
    0x01, 0x28, 0x8C, 0x18, 0x38, 0x00, 0x08, 0x82, 0x01, 0xA3, 0x0E, 0xB7, 0x10, 0x08, 0xBA, 0x60,
    0x14, 0xC4, 0x60, 0x0A, 0xE0, 0x30, 0x62, 0x70, 0x00, 0x20, 0x08, 0x06, 0x4F, 0x3A, 0xE0, 0x02,
    0x1E, 0xB4, 0xC2, 0x68, 0x42, 0x00, 0x8C, 0x26, 0x08, 0xC1, 0x68, 0xC2, 0x20, 0x8C, 0x26, 0x10,
    0x43, 0x4D, 0xB1, 0x00, 0x23, 0x06, 0x07, 0x00, 0x82, 0x60, 0x20, 0xB9, 0xC3, 0x2F, 0x84, 0xC2,
    0x29, 0x8C, 0x18, 0x38, 0x00, 0x08, 0x82, 0x01, 0x13, 0x0F, 0xBE, 0x10, 0x08, 0xE1, 0x60, 0x14,
    0xC4, 0xD0, 0x0A, 0xE7, 0x30, 0x62, 0x70, 0x00, 0x20, 0x08, 0x06, 0x0F, 0x3C, 0xFC, 0xC2, 0x1F,
    0xC8, 0xC2, 0x68, 0x42, 0x00, 0x8C, 0x26, 0x08, 0xC1, 0x68, 0xC2, 0x20, 0x8C, 0x26, 0x10, 0x43,
    0x69, 0xB6, 0x00, 0x23, 0x06, 0x07, 0x00, 0x82, 0x60, 0x20, 0xD5, 0x83, 0x39, 0xA0, 0x82, 0x2B,
    0x8C, 0x18, 0x38, 0x00, 0x08, 0x82, 0x01, 0x83, 0x0F, 0xE5, 0x10, 0x08, 0xE8, 0x60, 0x14, 0xC4,
    0x40, 0x0B, 0xEE, 0x30, 0x62, 0x70, 0x00, 0x20, 0x08, 0x06, 0xCF, 0x3D, 0x98, 0x83, 0x29, 0xB8,
    0xC3, 0x68, 0x42, 0x00, 0x8C, 0x26, 0x08, 0xC1, 0x68, 0xC2, 0x20, 0x8C, 0x26, 0x10, 0x43, 0x85,
    0x01, 0x2F, 0xC0, 0x88, 0xC1, 0x01, 0x80, 0x20, 0x18, 0x48, 0xFC, 0xD0, 0x0E, 0xAF, 0x50, 0x0B,
    0x23, 0x06, 0x0E, 0x00, 0x82, 0x60, 0xC0, 0xFC, 0x03, 0x3B, 0x04, 0xC2, 0x3B, 0x18, 0x05, 0x31,
    0xEC, 0x42, 0x3D, 0x8C, 0x18, 0x1C, 0x00, 0x08, 0x82, 0xC1, 0xE3, 0x0F, 0xED, 0xD0, 0x0A, 0xE8,
    0x30, 0x9A, 0x10, 0x00, 0xA3, 0x09, 0x42, 0x50, 0x66, 0x00, 0x0E, 0x30, 0x62, 0x70, 0x00, 0x20,
    0x08, 0x06, 0x52, 0x48, 0xC8, 0x03, 0x2D, 0xE8, 0xC2, 0x88, 0x81, 0x03, 0x80, 0x20, 0x18, 0x30,
    0x24, 0x11, 0x0F, 0x81, 0x40, 0x0F, 0xC4, 0xB0, 0x06, 0x6A, 0x00, 0x0E, 0xFA, 0x50, 0x68, 0x10,
    0x0E, 0x30, 0x62, 0x70, 0x00, 0x20, 0x08, 0x06, 0xD2, 0x48, 0xD0, 0x83, 0x2D, 0xF0, 0xC2, 0x88,
    0x81, 0x03, 0x80, 0x20, 0x18, 0x30, 0x26, 0x31, 0x0F, 0x81, 0x60, 0x0F, 0x6B, 0xF0, 0x0F, 0xF6,
    0x60, 0x0F, 0xBE, 0xC0, 0x0F, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

/// Validates SBT tables, workgroup dimensions, buffer VA/offset alignments, and
/// byte-range overflow before recording [`IndirectRaysConverter::record_convert`].
///
/// Prevents `0x887A0006` device removals from misaligned `D3D12_DISPATCH_RAYS_DESC`
/// destinations (must be 8-byte aligned to match `align_of::<D3D12_DISPATCH_RAYS_DESC>()`)
/// or zero/overflowing workgroup sizes.
pub(crate) fn validate_convert_args(
    template: &IndirectDispatchRaysTemplate,
    src_gpu_va: u64,
    src_byte_offset: u32,
    dst_gpu_va: u64,
    dst_byte_offset: u32,
) -> Result<(), &'static str> {
    template.validate_sbt()?;
    let [tx, ty, tz] = template.threads_per_group;
    if tx == 0 || ty == 0 || tz == 0 {
        return Err("threads_per_group components must be non-zero");
    }
    let limit = if template.max_total_rays != 0 && template.max_total_rays <= MAX_DISPATCH_RAYS_THREADS {
        template.max_total_rays
    } else {
        MAX_DISPATCH_RAYS_THREADS
    };
    let group_threads = u64::from(tx)
        .checked_mul(u64::from(ty))
        .and_then(|xy| xy.checked_mul(u64::from(tz)))
        .ok_or("threads_per_group product overflows u64")?;
    if group_threads > u64::from(limit) {
        return Err("threads_per_group exceeds max_total_rays");
    }
    if src_gpu_va == 0 || !src_gpu_va.is_multiple_of(4) {
        return Err("src_gpu_va must be non-zero and 4-byte aligned");
    }
    if !src_byte_offset.is_multiple_of(4) {
        return Err("src_byte_offset must be 4-byte aligned");
    }
    let src_end = src_byte_offset
        .checked_add(12)
        .ok_or("src_byte_offset + 12 overflows u32")?;
    src_gpu_va
        .checked_add(u64::from(src_end))
        .ok_or("src_gpu_va + src_byte_offset + 12 overflows u64")?;
    if dst_gpu_va == 0 || !dst_gpu_va.is_multiple_of(8) {
        return Err("dst_gpu_va must be non-zero and 8-byte aligned");
    }
    if !dst_byte_offset.is_multiple_of(8) {
        return Err("dst_byte_offset must be 8-byte aligned");
    }
    let dst_end = dst_byte_offset
        .checked_add(DISPATCH_RAYS_DESC_BYTES as u32)
        .ok_or("dst_byte_offset + 104 overflows u32")?;
    dst_gpu_va
        .checked_add(u64::from(dst_end))
        .ok_or("dst_gpu_va + dst_byte_offset + 104 overflows u64")?;
    Ok(())
}

/// GPU pipeline & `ExecuteIndirect` command signature for indirect `DispatchRays`
/// argument conversion (`[gx, gy, gz] -> 104-byte D3D12_DISPATCH_RAYS_DESC`).
pub(crate) struct IndirectRaysConverter {
    root_signature: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    command_signature: ID3D12CommandSignature,
}

// SAFETY: D3D12 root signatures, compute PSOs, and command signatures are immutable
// free-threaded COM objects once created.
unsafe impl Send for IndirectRaysConverter {}
unsafe impl Sync for IndirectRaysConverter {}

static CONVERTER: OnceLock<Option<IndirectRaysConverter>> = OnceLock::new();

impl IndirectRaysConverter {
    /// Lazily creates (once per process) and returns the shared indirect `DispatchRays`
    /// argument converter, failing closed to `None` on driver refusal so indirect SER
    /// falls back cleanly to the paired compute PSO.
    pub(crate) fn get_or_init(device: &ID3D12Device) -> Option<&'static Self> {
        CONVERTER
            .get_or_init(|| match Self::create(device) {
                Ok(conv) => {
                    tracing::info!(
                        hint_only = SER_HINT_ONLY,
                        desc_bytes = DISPATCH_RAYS_DESC_BYTES,
                        "DXR 1.2 indirect DispatchRays arg converter ready (hint-only SER)"
                    );
                    Some(conv)
                }
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "DXR 1.2 indirect DispatchRays arg converter unavailable; indirect SER stays on compute fallback"
                    );
                    None
                }
            })
            .as_ref()
    }

    /// Fast non-blocking check returning `true` once [`Self::get_or_init`] succeeded.
    #[inline]
    pub(crate) fn is_ready() -> bool {
        CONVERTER.get().is_some_and(Option::is_some)
    }
    /// Creates the minimal 32-DWORD root signature (`b0` + `t0` + `u0`), compute PSO
    /// from [`INDIRECT_DISPATCH_RAYS_ARG_CS_DXIL`], and 104-byte
    /// `D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS` command signature.
    pub(crate) fn create(device: &ID3D12Device) -> Result<Self, String> {
        let params = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: 0,
                        Num32BitValues: ARG_CONVERTER_ROOT_CONSTANTS as u32,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR {
                        ShaderRegister: 0,
                        RegisterSpace: 0,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR {
                        ShaderRegister: 0,
                        RegisterSpace: 0,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 0,
            pStaticSamplers: std::ptr::null(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        let mut blob = None;
        let mut err = None;
        // SAFETY: `params` outlives `D3D12SerializeRootSignature`.
        unsafe { D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1_0, &mut blob, Some(&mut err)) }
            .map_err(|e| format!("D3D12SerializeRootSignature (indirect_rays) failed: {e}"))?;
        let blob = blob.ok_or_else(|| "serialized root signature blob was null".to_owned())?;
        // SAFETY: `blob` exposes valid contiguous serialized root-signature bytes.
        let rs_bytes = unsafe {
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
        };
        // SAFETY: `device` is live and `rs_bytes` came directly from `D3D12SerializeRootSignature`.
        let root_signature: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, rs_bytes) }
            .map_err(|e| format!("CreateRootSignature (indirect_rays) failed: {e}"))?;

        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(root_signature.clone())),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: INDIRECT_DISPATCH_RAYS_ARG_CS_DXIL.as_ptr().cast(),
                BytecodeLength: INDIRECT_DISPATCH_RAYS_ARG_CS_DXIL.len(),
            },
            NodeMask: 0,
            CachedPSO: Default::default(),
            Flags: D3D12_PIPELINE_STATE_FLAG_NONE,
        };
        // SAFETY: `pso_desc` holds a live root signature and static DXIL bytecode.
        let pso_res: windows::core::Result<ID3D12PipelineState> =
            unsafe { device.CreateComputePipelineState(&pso_desc) };
        let mut pso_desc = pso_desc;
        // SAFETY: release our cloned COM reference inside `ManuallyDrop`.
        unsafe { std::mem::ManuallyDrop::drop(&mut pso_desc.pRootSignature) };
        let pso = pso_res.map_err(|e| format!("CreateComputePipelineState (indirect_rays) failed: {e}"))?;

        let arg = D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS,
            ..Default::default()
        };
        let csig_desc = D3D12_COMMAND_SIGNATURE_DESC {
            ByteStride: DISPATCH_RAYS_DESC_BYTES as u32,
            NumArgumentDescs: 1,
            pArgumentDescs: &arg,
            NodeMask: 0,
        };
        let mut command_signature: Option<ID3D12CommandSignature> = None;
        // SAFETY: `arg` outlives `CreateCommandSignature`; DispatchRays needs no root signature.
        unsafe { device.CreateCommandSignature(&csig_desc, None, &mut command_signature) }
            .map_err(|e| format!("CreateCommandSignature (DISPATCH_RAYS) failed: {e}"))?;
        let command_signature =
            command_signature.ok_or_else(|| "DISPATCH_RAYS command signature was null".to_owned())?;

        Ok(Self { root_signature, pso, command_signature })
    }

    /// Returns the `D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS` command signature
    /// (`ByteStride = 104`) for `ExecuteIndirect`.
    #[inline]
    pub(crate) fn command_signature(&self) -> &ID3D12CommandSignature {
        &self.command_signature
    }

    /// Records the 1-thread GPU conversion pass `[gx, gy, gz] -> 104 B D3D12_DISPATCH_RAYS_DESC`.
    ///
    /// **CRITICAL ORDERING:** This replaces the active compute root signature and PSO
    /// with the converter's 32-DWORD root signature. Callers MUST invoke it inside the
    /// indirect argument preparation step *before* binding the RayGen shader's compute
    /// root signature and root arguments (invalidating `host_pipeline` / `host_roots[1]`
    /// and bumping draw state), then transition `dst` from `UNORDERED_ACCESS` to
    /// `INDIRECT_ARGUMENT`, bind the title shader's compute root arguments, bind
    /// `SetPipelineState1(ser.state_object())`, and finally call
    /// `ExecuteIndirect(self.command_signature(), 1, dst, dst_at, None, 0)`.
    ///
    /// Callers must ensure:
    /// - `src_gpu_va` is in a readable state (`SHADER_RESOURCE` / `GENERIC_READ`),
    /// - `dst_gpu_va` is in `UNORDERED_ACCESS` and 8-byte aligned,
    /// - a `COMPUTE_SHADING/UAV -> EXECUTE_INDIRECT/INDIRECT_ARGUMENT` barrier follows
    ///   before `ExecuteIndirect(self.command_signature(), ...)`, and
    /// - compute root signature / PSO cache is re-bound or invalidated afterwards.
    pub(crate) unsafe fn record_convert(
        &self,
        list: &ID3D12GraphicsCommandList,
        template: &IndirectDispatchRaysTemplate,
        src_gpu_va: u64,
        src_byte_offset: u32,
        dst_gpu_va: u64,
        dst_byte_offset: u32,
    ) {
        debug_assert!(
            validate_convert_args(template, src_gpu_va, src_byte_offset, dst_gpu_va, dst_byte_offset).is_ok(),
            "IndirectRaysConverter::record_convert called with invalid args"
        );
        let constants = template.root_constants(src_byte_offset, dst_byte_offset).as_dwords();
        // SAFETY: caller guarantees `list` is open and `src_gpu_va`/`dst_gpu_va` are live GPU VAs.
        unsafe {
            list.SetComputeRootSignature(&self.root_signature);
            list.SetPipelineState(&self.pso);
            list.SetComputeRoot32BitConstants(
                0,
                constants.len() as u32,
                constants.as_ptr().cast(),
                0,
            );
            list.SetComputeRootShaderResourceView(1, src_gpu_va);
            list.SetComputeRootUnorderedAccessView(2, dst_gpu_va);
            list.Dispatch(1, 1, 1);
        }
    }

    /// Validated wrapper around [`Self::record_convert`] returning the
    /// `D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS` command signature on success,
    /// or an error string without touching `list` if any invariant fails.
    pub(crate) unsafe fn record_convert_checked(
        &self,
        list: &ID3D12GraphicsCommandList,
        template: &IndirectDispatchRaysTemplate,
        src_gpu_va: u64,
        src_byte_offset: u32,
        dst_gpu_va: u64,
        dst_byte_offset: u32,
    ) -> Result<&ID3D12CommandSignature, &'static str> {
        validate_convert_args(template, src_gpu_va, src_byte_offset, dst_gpu_va, dst_byte_offset)?;
        // SAFETY: arguments were validated above; caller upholds open list, live VAs, and barriers.
        unsafe {
            self.record_convert(
                list,
                template,
                src_gpu_va,
                src_byte_offset,
                dst_gpu_va,
                dst_byte_offset,
            );
        }
        Ok(&self.command_signature)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatch_rays_desc_layout_matches_d3d12_abi_byte_for_byte() {
        assert_eq!(size_of::<DispatchRaysDescLayout>(), 104);
        assert_eq!(size_of::<DispatchRaysDescLayout>(), size_of::<D3D12_DISPATCH_RAYS_DESC>());
        assert_eq!(align_of::<DispatchRaysDescLayout>(), align_of::<D3D12_DISPATCH_RAYS_DESC>());

        let layout = DispatchRaysDescLayout {
            ray_generation_shader_record: GpuAddressRange {
                start_address: 0x0000_1234_5678_9A00,
                size_in_bytes: 32,
            },
            miss_shader_table: GpuAddressRangeAndStride {
                start_address: 0x0000_2222_3333_4440,
                size_in_bytes: 64,
                stride_in_bytes: 32,
            },
            hit_group_table: GpuAddressRangeAndStride {
                start_address: 0x0000_5555_6666_7780,
                size_in_bytes: 128,
                stride_in_bytes: 64,
            },
            callable_shader_table: GpuAddressRangeAndStride {
                start_address: 0x0000_8888_9999_AA00,
                size_in_bytes: 96,
                stride_in_bytes: 32,
            },
            width: 3840,
            height: 2160,
            depth: 1,
            _pad: 0,
        };
        let d3d = layout.to_d3d12();
        let bytes = layout.to_le_bytes();
        // Verify every field in the serialized 104-byte buffer matches the D3D12 struct values.
        assert_eq!(u64::from_le_bytes(bytes[0..8].try_into().unwrap()), d3d.RayGenerationShaderRecord.StartAddress);
        assert_eq!(u64::from_le_bytes(bytes[8..16].try_into().unwrap()), d3d.RayGenerationShaderRecord.SizeInBytes);
        assert_eq!(u64::from_le_bytes(bytes[16..24].try_into().unwrap()), d3d.MissShaderTable.StartAddress);
        assert_eq!(u64::from_le_bytes(bytes[24..32].try_into().unwrap()), d3d.MissShaderTable.SizeInBytes);
        assert_eq!(u64::from_le_bytes(bytes[32..40].try_into().unwrap()), d3d.MissShaderTable.StrideInBytes);
        assert_eq!(u64::from_le_bytes(bytes[40..48].try_into().unwrap()), d3d.HitGroupTable.StartAddress);
        assert_eq!(u64::from_le_bytes(bytes[48..56].try_into().unwrap()), d3d.HitGroupTable.SizeInBytes);
        assert_eq!(u64::from_le_bytes(bytes[56..64].try_into().unwrap()), d3d.HitGroupTable.StrideInBytes);
        assert_eq!(u64::from_le_bytes(bytes[64..72].try_into().unwrap()), d3d.CallableShaderTable.StartAddress);
        assert_eq!(u64::from_le_bytes(bytes[72..80].try_into().unwrap()), d3d.CallableShaderTable.SizeInBytes);
        assert_eq!(u64::from_le_bytes(bytes[80..88].try_into().unwrap()), d3d.CallableShaderTable.StrideInBytes);
        assert_eq!(u32::from_le_bytes(bytes[88..92].try_into().unwrap()), d3d.Width);
        assert_eq!(u32::from_le_bytes(bytes[92..96].try_into().unwrap()), d3d.Height);
        assert_eq!(u32::from_le_bytes(bytes[96..100].try_into().unwrap()), d3d.Depth);
        assert_eq!(u32::from_le_bytes(bytes[100..104].try_into().unwrap()), 0);
    }

    #[test]
    fn cpu_converter_preserves_sbt_and_scales_dimensions_safely() {
        let tmpl = IndirectDispatchRaysTemplate {
            ray_generation_shader_record: GpuAddressRange {
                start_address: 0x0000_ABCD_EF01_2340,
                size_in_bytes: 32,
            },
            miss_shader_table: GpuAddressRangeAndStride {
                start_address: 0x0000_0001_0000_0080,
                size_in_bytes: 64,
                stride_in_bytes: 32,
            },
            hit_group_table: GpuAddressRangeAndStride {
                start_address: 0x0000_0002_0000_00C0,
                size_in_bytes: 192,
                stride_in_bytes: 64,
            },
            callable_shader_table: GpuAddressRangeAndStride::default(),
            threads_per_group: [32, 1, 1],
            max_total_rays: MAX_DISPATCH_RAYS_THREADS,
        };
        assert!(tmpl.validate_sbt().is_ok());

        // Typical 1080p/1440p indirect dispatch (`[120, 720, 1] * [32, 1, 1]`).
        let desc = patch_dispatch_rays_desc_cpu(&tmpl, [120, 720, 1]);
        assert_eq!(desc.ray_generation_shader_record, tmpl.ray_generation_shader_record);
        assert_eq!(desc.miss_shader_table, tmpl.miss_shader_table);
        assert_eq!(desc.hit_group_table, tmpl.hit_group_table);
        assert_eq!(desc.callable_shader_table, tmpl.callable_shader_table);
        assert_eq!((desc.width, desc.height, desc.depth), (3840, 720, 1));

        // Any zero group dimension emits a clean `(0, 0, 0)` no-op DispatchRays.
        for empty in [[0, 10, 1], [10, 0, 1], [10, 10, 0]] {
            let z = patch_dispatch_rays_desc_cpu(&tmpl, empty);
            assert_eq!((z.width, z.height, z.depth), (0, 0, 0));
            assert_eq!(z.ray_generation_shader_record, tmpl.ray_generation_shader_record);
        }

        // Huge/garbage GPU indirect counts clamp cleanly under 2^30 without u32 overflow.
        let clamped = patch_dispatch_rays_desc_cpu(&tmpl, [u32::MAX, u32::MAX, u32::MAX]);
        let total = u64::from(clamped.width) * u64::from(clamped.height) * u64::from(clamped.depth);
        assert!(total <= u64::from(MAX_DISPATCH_RAYS_THREADS));
        assert_eq!(clamped.width % 32, 0);

        // 2D/3D product cap: `1024 * 32 = 32768`, leaving `2^30 / 32768 = 32768` for Y*Z.
        let capped = patch_dispatch_rays_desc_cpu(&tmpl, [1024, 65535, 8]);
        let total_2d = u64::from(capped.width) * u64::from(capped.height) * u64::from(capped.depth);
        assert_eq!(capped.width, 32_768);
        assert_eq!(capped.height, 32_768);
        assert_eq!(capped.depth, 1);
        assert_eq!(total_2d, u64::from(MAX_DISPATCH_RAYS_THREADS));

        // Root constants pack every 64-bit address/size/stride lo/hi cleanly.
        let c = tmpl.root_constants(16, 128).as_dwords();
        assert_eq!(c.len(), ARG_CONVERTER_ROOT_CONSTANTS);
        assert_eq!(u64::from(c[0]) | (u64::from(c[1]) << 32), 0x0000_ABCD_EF01_2340);
        assert_eq!(u64::from(c[2]) | (u64::from(c[3]) << 32), 32);
        assert_eq!(u64::from(c[10]) | (u64::from(c[11]) << 32), 0x0000_0002_0000_00C0);
        assert_eq!((c[22], c[23], c[24]), (32, 1, 1));
        assert_eq!((c[25], c[26], c[27]), (16, 128, MAX_DISPATCH_RAYS_THREADS));
    }

    #[test]
    fn sbt_validation_rejects_misaligned_or_malformed_tables() {
        let valid = IndirectDispatchRaysTemplate::raygen_only(0x4000, 32, [32, 1, 1]);
        assert!(valid.validate_sbt().is_ok());

        // Misaligned RayGen SBT address (32B instead of 64B).
        let bad_align = IndirectDispatchRaysTemplate::raygen_only(0x4020, 32, [32, 1, 1]);
        assert!(bad_align.validate_sbt().is_err());

        // Too-small RayGen size (< 32B shader identifier).
        let bad_size = IndirectDispatchRaysTemplate::raygen_only(0x4000, 16, [32, 1, 1]);
        assert!(bad_size.validate_sbt().is_err());

        // Null HitGroup StartAddress with non-zero SizeInBytes.
        let mut bad_null = valid;
        bad_null.hit_group_table.size_in_bytes = 64;
        assert!(bad_null.validate_sbt().is_err());

        // Misaligned Miss table StrideInBytes (16B instead of 32B).
        let mut bad_stride = valid;
        bad_stride.miss_shader_table = GpuAddressRangeAndStride {
            start_address: 0x8000,
            size_in_bytes: 32,
            stride_in_bytes: 16,
        };
        assert!(bad_stride.validate_sbt().is_err());
    }

    #[test]
    fn embedded_cs_6_6_dxil_container_is_valid_and_signed() {
        let bytes = INDIRECT_DISPATCH_RAYS_ARG_CS_DXIL;
        assert!(bytes.len() > 64);
        assert_eq!(&bytes[0..4], b"DXBC");
        // Non-zero DXBC MD5 digest (bytes 4..20) proves dxc/dxil.dll signed the container.
        assert!(bytes[4..20].iter().any(|&b| b != 0));
        // Header declared total size at bytes 24..28 must match exact slice length.
        let declared_len = u32::from_le_bytes(bytes[24..28].try_into().unwrap()) as usize;
        assert_eq!(declared_len, bytes.len());
        // Must contain a DXIL chunk (`b"DXIL"`) and a PSV0 validation chunk (`b"PSV0"`).
        assert!(bytes.windows(4).any(|w| w == b"DXIL"));
        assert!(bytes.windows(4).any(|w| w == b"PSV0"));
    }

    #[test]
    fn validate_convert_args_enforces_alignment_bounds_and_hint_only_ser() {
        assert!(SER_HINT_ONLY);
        let tmpl = IndirectDispatchRaysTemplate::raygen_only(0x8000, 64, [32, 1, 1]);
        assert!(validate_convert_args(&tmpl, 0x1000, 0, 0x2000, 0).is_ok());
        assert!(validate_convert_args(&tmpl, 0x1004, 12, 0x2008, 104).is_ok());

        // Zero / misaligned VAs and offsets fail closed.
        assert!(validate_convert_args(&tmpl, 0, 0, 0x2000, 0).is_err());
        assert!(validate_convert_args(&tmpl, 0x1002, 0, 0x2000, 0).is_err());
        assert!(validate_convert_args(&tmpl, 0x1000, 2, 0x2000, 0).is_err());
        assert!(validate_convert_args(&tmpl, 0x1000, 0, 0, 0).is_err());
        assert!(validate_convert_args(&tmpl, 0x1000, 0, 0x2004, 0).is_err());
        assert!(validate_convert_args(&tmpl, 0x1000, 0, 0x2000, 4).is_err());

        // Overflowing byte offsets / VAs fail closed.
        assert!(validate_convert_args(&tmpl, 0x1000, u32::MAX - 3, 0x2000, 0).is_err());
        assert!(validate_convert_args(&tmpl, 0x1000, 0, 0x2000, u32::MAX - 7).is_err());
        assert!(validate_convert_args(&tmpl, u64::MAX - 7, 0, 0x2000, 0).is_err());
        assert!(validate_convert_args(&tmpl, 0x1000, 0, u64::MAX - 7, 0).is_err());

        // Zero or absurd threads_per_group fail closed.
        let mut zero_tpg = tmpl;
        zero_tpg.threads_per_group = [32, 0, 1];
        assert!(validate_convert_args(&zero_tpg, 0x1000, 0, 0x2000, 0).is_err());
        let mut huge_tpg = tmpl;
        huge_tpg.threads_per_group = [2048, 2048, 512];
        assert!(validate_convert_args(&huge_tpg, 0x1000, 0, 0x2000, 0).is_err());
    }
}
