//! Binary `.bcrg` RenderGraph trace codec and `.bcpod` single-frame POD command IR codec.
//!
//! Folded from the former standalone `.bcpod` IR codec (`NS3-4.4`) so `larp-vram` -> `larp-rendergraph` ->
//! `larp-bindless` / `larp-d3d12-exec` stays strictly acyclic with zero `windows` COM deps.

#![forbid(unsafe_code)]

pub use crate::types::crc32;

use crate::FrameGraph;
use crate::types::{
    ExclusionReason, FullOverwriteSpec, PassId, PassKind, PassNode, ResourceDesc, ResourceId,
    ResourceKind, ResourceLayout, ResourceRange, ResourceUsage, SubresourceRange, ByteRange,
};

const MAGIC: &[u8; 4] = b"BCRG";
const VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TraceError {
    BadMagic,
    UnsupportedVersion(u32),
    ChecksumMismatch { expected: u32, got: u32 },
    Truncated,
    InvalidEnum(&'static str),
    InvalidUtf8,
}

/// Encodes a [`FrameGraph`] into a self-contained checksummed binary `.bcrg` byte buffer.
pub fn encode_trace(graph: &FrameGraph) -> Vec<u8> {
    let mut body = Vec::with_capacity(256 + graph.resources.len() * 64 + graph.passes.len() * 96);
    push_u32(&mut body, graph.resources.len() as u32);
    for desc in graph.resources.values() {
        push_u32(&mut body, desc.id.0);
        push_str(&mut body, &desc.name);
        body.push(desc.kind as u8);
        push_u32(&mut body, desc.dxgi_format);
        push_u64(&mut body, desc.byte_size);
        push_u64(&mut body, desc.alignment);
        push_u32(&mut body, desc.samples);
        body.push(u8::from(desc.is_transient));
        body.push(u8::from(desc.can_alias));
        body.push(desc.exclusion as u8);
        body.push(u8::from(desc.initially_initialized));
        push_u32(&mut body, desc.initial_layout as u32);
    }

    push_u32(&mut body, graph.passes.len() as u32);
    for pass in &graph.passes {
        push_u32(&mut body, pass.id.0);
        push_str(&mut body, &pass.name);
        body.push(pass.kind as u8);
        push_u64(&mut body, pass.pass_hash);
        push_u32(&mut body, pass.estimated_gpu_us);
        push_u32(&mut body, pass.dispatch_count);
        body.push(u8::from(pass.allow_async));
        body.push(u8::from(pass.has_global_barrier));

        push_u32(&mut body, pass.reads.len() as u32);
        for &r in &pass.reads {
            write_usage(&mut body, r);
        }
        push_u32(&mut body, pass.writes.len() as u32);
        for &w in &pass.writes {
            write_usage(&mut body, w);
        }
        push_u32(&mut body, pass.full_overwrite_targets.len() as u32);
        for &fo in &pass.full_overwrite_targets {
            push_u32(&mut body, fo.resource.0);
            push_sub(&mut body, fo.subresources);
            let flags = u8::from(fo.full_viewport_scissor)
                | (u8::from(fo.blend_enabled) << 1)
                | (u8::from(fo.no_depth_stencil_reject) << 2)
                | (u8::from(fo.no_shader_discard) << 3)
                | (u8::from(fo.single_sample) << 4)
                | (u8::from(fo.full_plane_coverage) << 5)
                | (u8::from(fo.no_partial_load) << 6)
                | (u8::from(fo.is_fullscreen_or_clear) << 7);
            body.push(flags);
            body.push(fo.color_write_mask);
        }
    }

    let mut out = Vec::with_capacity(12 + body.len());
    out.extend_from_slice(MAGIC);
    push_u32(&mut out, VERSION);
    push_u32(&mut out, crc32(&body));
    out.extend_from_slice(&body);
    out
}

/// Decodes and CRC32-verifies a `.bcrg` binary frame trace back into a [`FrameGraph`].
pub fn decode_trace(bytes: &[u8]) -> Result<FrameGraph, TraceError> {
    let mut cur = Cursor(bytes);
    if cur.take(4)? != MAGIC {
        return Err(TraceError::BadMagic);
    }
    let version = cur.u32()?;
    if version != VERSION {
        return Err(TraceError::UnsupportedVersion(version));
    }
    let expected_crc = cur.u32()?;
    let body = cur.0;
    let got_crc = crc32(body);
    if expected_crc != got_crc {
        return Err(TraceError::ChecksumMismatch {
            expected: expected_crc,
            got: got_crc,
        });
    }

    let mut graph = FrameGraph::new();
    let res_count = cur.u32()? as usize;
    for _ in 0..res_count {
        let id = ResourceId(cur.u32()?);
        let name = cur.string()?;
        let kind = ResourceKind::from_u8(cur.u8()?).ok_or(TraceError::InvalidEnum("ResourceKind"))?;
        let dxgi_format = cur.u32()?;
        let byte_size = cur.u64()?;
        let alignment = cur.u64()?;
        let samples = cur.u32()?;
        let is_transient = cur.u8()? != 0;
        let can_alias = cur.u8()? != 0;
        let exclusion =
            ExclusionReason::from_u8(cur.u8()?).ok_or(TraceError::InvalidEnum("ExclusionReason"))?;
        let initially_initialized = cur.u8()? != 0;
        let initial_layout = ResourceLayout::from_u32(cur.u32()?)
            .ok_or(TraceError::InvalidEnum("ResourceLayout"))?;
        graph.insert_resource(ResourceDesc {
            id,
            name,
            kind,
            dxgi_format,
            byte_size,
            alignment,
            samples,
            is_transient,
            can_alias,
            exclusion,
            initially_initialized,
            initial_layout,
        });
    }

    let pass_count = cur.u32()? as usize;
    for _ in 0..pass_count {
        let id = PassId(cur.u32()?);
        let name = cur.string()?;
        let kind = PassKind::from_u8(cur.u8()?).ok_or(TraceError::InvalidEnum("PassKind"))?;
        let pass_hash = cur.u64()?;
        let estimated_gpu_us = cur.u32()?;
        let dispatch_count = cur.u32()?;
        let allow_async = cur.u8()? != 0;
        let has_global_barrier = cur.u8()? != 0;

        let read_n = cur.u32()? as usize;
        let mut reads = Vec::with_capacity(read_n);
        for _ in 0..read_n {
            reads.push(read_usage(&mut cur)?);
        }
        let write_n = cur.u32()? as usize;
        let mut writes = Vec::with_capacity(write_n);
        for _ in 0..write_n {
            writes.push(read_usage(&mut cur)?);
        }
        let fo_n = cur.u32()? as usize;
        let mut full_overwrite_targets = Vec::with_capacity(fo_n);
        for _ in 0..fo_n {
            let resource = ResourceId(cur.u32()?);
            let subresources = read_sub(&mut cur)?;
            let flags = cur.u8()?;
            let color_write_mask = cur.u8()?;
            full_overwrite_targets.push(FullOverwriteSpec {
                resource,
                subresources,
                full_viewport_scissor: (flags & (1 << 0)) != 0,
                blend_enabled: (flags & (1 << 1)) != 0,
                no_depth_stencil_reject: (flags & (1 << 2)) != 0,
                no_shader_discard: (flags & (1 << 3)) != 0,
                single_sample: (flags & (1 << 4)) != 0,
                full_plane_coverage: (flags & (1 << 5)) != 0,
                no_partial_load: (flags & (1 << 6)) != 0,
                is_fullscreen_or_clear: (flags & (1 << 7)) != 0,
                color_write_mask,
            });
        }
        graph.insert_pass(PassNode {
            id,
            name,
            kind,
            reads,
            writes,
            full_overwrite_targets,
            pass_hash,
            estimated_gpu_us,
            dispatch_count,
            allow_async,
            has_global_barrier,
        });
    }
    Ok(graph)
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_str(out: &mut Vec<u8>, s: &str) {
    push_u32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

fn push_sub(out: &mut Vec<u8>, s: SubresourceRange) {
    out.extend_from_slice(&s.first_mip.to_le_bytes());
    out.extend_from_slice(&s.mip_count.to_le_bytes());
    out.extend_from_slice(&s.first_slice.to_le_bytes());
    out.extend_from_slice(&s.slice_count.to_le_bytes());
}

fn write_usage(out: &mut Vec<u8>, u: ResourceUsage) {
    push_u32(out, u.resource.0);
    match u.range {
        ResourceRange::Texture(sub) => {
            out.push(0);
            push_sub(out, sub);
        }
        ResourceRange::Buffer(br) => {
            out.push(1);
            push_u64(out, br.offset);
            push_u64(out, br.size);
        }
    }
    push_u32(out, u.sync);
    push_u32(out, u.access);
    push_u32(out, u.layout as u32);
    out.push(u8::from(u.discard));
    push_u64(out, u.alias_space);
}

struct Cursor<'a>(&'a [u8]);

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], TraceError> {
        if self.0.len() < n {
            return Err(TraceError::Truncated);
        }
        let (head, tail) = self.0.split_at(n);
        self.0 = tail;
        Ok(head)
    }

    fn u8(&mut self) -> Result<u8, TraceError> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, TraceError> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, TraceError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64, TraceError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }

    fn string(&mut self) -> Result<String, TraceError> {
        let len = self.u32()? as usize;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(|s| s.to_owned())
            .map_err(|_| TraceError::InvalidUtf8)
    }
}

fn read_sub(cur: &mut Cursor<'_>) -> Result<SubresourceRange, TraceError> {
    Ok(SubresourceRange {
        first_mip: cur.u16()?,
        mip_count: cur.u16()?,
        first_slice: cur.u16()?,
        slice_count: cur.u16()?,
    })
}

fn read_usage(cur: &mut Cursor<'_>) -> Result<ResourceUsage, TraceError> {
    let resource = ResourceId(cur.u32()?);
    let range = match cur.u8()? {
        0 => ResourceRange::Texture(read_sub(cur)?),
        1 => ResourceRange::Buffer(ByteRange {
            offset: cur.u64()?,
            size: cur.u64()?,
        }),
        _ => return Err(TraceError::InvalidEnum("ResourceRange")),
    };
    let sync = cur.u32()?;
    let access = cur.u32()?;
    let layout =
        ResourceLayout::from_u32(cur.u32()?).ok_or(TraceError::InvalidEnum("ResourceLayout"))?;
    let discard = cur.u8()? != 0;
    let alias_space = cur.u64()?;
    Ok(ResourceUsage {
        resource,
        range,
        sync,
        access,
        layout,
        discard,
        alias_space,
    })
}

// ---------------------------------------------------------------------------
// Canonical `.bcpod` POD command IR codec (folded into `larp-rendergraph::trace`)
// ---------------------------------------------------------------------------

use std::collections::VecDeque;
use std::fmt;
use std::io::{Read, Write};
use std::path::Path;

pub const BCPOD_MAGIC: [u8; 8] = *b"BCPOD\0\0\x01";
pub const BCPOD_VERSION: u32 = 1;
pub const POD_HANDLE_NONE: u64 = u64::MAX;
pub const MAX_RENDER_TARGETS: usize = 8;
pub const MAX_VERTEX_SLOTS: usize = 16;
pub const RING_SLOTS: usize = 3;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IrOpcode {
    Nop = 0,
    PassBoundary = 1,
    SetPso = 2,
    SetRootSig = 3,
    SetDescriptorHeaps = 4,
    BindRootTable = 5,
    BindRootCbv = 6,
    BindRootSrv = 7,
    BindRootUav = 8,
    SetRootConstants = 9,
    SetRtvDsv = 10,
    SetViewports = 11,
    SetScissors = 12,
    SetTopology = 13,
    SetVertexBuffers = 14,
    SetIndexBuffer = 15,
    SetBlendFactor = 16,
    SetStencilRef = 17,
    SetDepthBounds = 18,
    SetDepthBias = 19,
    SetShadingRate = 20,
    DrawInstanced = 21,
    DrawIndexedInstanced = 22,
    Dispatch = 23,
    DispatchMesh = 24,
    ExecuteIndirect = 25,
    ClearRtv = 26,
    ClearDsv = 27,
    ClearUavUint = 28,
    ClearUavFloat = 29,
    CopyBufferRegion = 30,
    CopyTextureRegion = 31,
    CopyResource = 32,
    DiscardResource = 33,
    Resolve = 34,
    EnhancedGlobalBarrier = 35,
    EnhancedBufferBarrier = 36,
    EnhancedTextureBarrier = 37,
    Marker = 38,
    SyncBoundary = 39,
    RtBuild = 40,
    WriteBufferImmediate = 41,
    SetShadingRateImage = 42,
    BeginQuery = 43,
    EndQuery = 44,
    ResolveQueryData = 45,
}

impl IrOpcode {
    pub const fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0 => Self::Nop,
            1 => Self::PassBoundary,
            2 => Self::SetPso,
            3 => Self::SetRootSig,
            4 => Self::SetDescriptorHeaps,
            5 => Self::BindRootTable,
            6 => Self::BindRootCbv,
            7 => Self::BindRootSrv,
            8 => Self::BindRootUav,
            9 => Self::SetRootConstants,
            10 => Self::SetRtvDsv,
            11 => Self::SetViewports,
            12 => Self::SetScissors,
            13 => Self::SetTopology,
            14 => Self::SetVertexBuffers,
            15 => Self::SetIndexBuffer,
            16 => Self::SetBlendFactor,
            17 => Self::SetStencilRef,
            18 => Self::SetDepthBounds,
            19 => Self::SetDepthBias,
            20 => Self::SetShadingRate,
            21 => Self::DrawInstanced,
            22 => Self::DrawIndexedInstanced,
            23 => Self::Dispatch,
            24 => Self::DispatchMesh,
            25 => Self::ExecuteIndirect,
            26 => Self::ClearRtv,
            27 => Self::ClearDsv,
            28 => Self::ClearUavUint,
            29 => Self::ClearUavFloat,
            30 => Self::CopyBufferRegion,
            31 => Self::CopyTextureRegion,
            32 => Self::CopyResource,
            33 => Self::DiscardResource,
            34 => Self::Resolve,
            35 => Self::EnhancedGlobalBarrier,
            36 => Self::EnhancedBufferBarrier,
            37 => Self::EnhancedTextureBarrier,
            38 => Self::Marker,
            39 => Self::SyncBoundary,
            40 => Self::RtBuild,
            41 => Self::WriteBufferImmediate,
            42 => Self::SetShadingRateImage,
            43 => Self::BeginQuery,
            44 => Self::EndQuery,
            45 => Self::ResolveQueryData,
            _ => return None,
        })
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PodPassKind {
    #[default]
    RenderPass = 0,
    ComputePass = 1,
    CopyPass = 2,
    BarrierPass = 3,
    PresentPass = 4,
}

impl PodPassKind {
    pub const fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0 => Self::RenderPass,
            1 => Self::ComputePass,
            2 => Self::CopyPass,
            3 => Self::BarrierPass,
            4 => Self::PresentPass,
            _ => return None,
        })
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PassEdge {
    Begin = 0,
    End = 1,
}

impl PassEdge {
    pub const fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0 => Self::Begin,
            1 => Self::End,
            _ => return None,
        })
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SyncKind {
    FenceWait = 1,
    FenceSignal = 2,
    Present = 3,
    UavFlush = 4,
    ExecSplit = 5,
}

impl SyncKind {
    pub const fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            1 => Self::FenceWait,
            2 => Self::FenceSignal,
            3 => Self::Present,
            4 => Self::UavFlush,
            5 => Self::ExecSplit,
            _ => return None,
        })
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IrHeader {
    pub opcode: u8,
    pub flags: u8,
    pub subkind: u16,
    pub payload_len: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RectIr {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ViewportIr {
    pub top_left_x: f32,
    pub top_left_y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VertexBufferViewIr {
    pub gpu_va: u64,
    pub size_bytes: u32,
    pub stride_bytes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct IndexBufferViewIr {
    pub gpu_va: u64,
    pub size_bytes: u32,
    pub format: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GlobalBarrierIr {
    pub sync_before: u32,
    pub sync_after: u32,
    pub access_before: u32,
    pub access_after: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BufferBarrierIr {
    pub sync_before: u32,
    pub sync_after: u32,
    pub access_before: u32,
    pub access_after: u32,
    pub resource_handle: u64,
    pub offset: u64,
    pub size: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TextureBarrierIr {
    pub sync_before: u32,
    pub sync_after: u32,
    pub access_before: u32,
    pub access_after: u32,
    pub layout_before: u32,
    pub layout_after: u32,
    pub resource_handle: u64,
    pub subresources: [u32; 6],
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DrawArgsIr {
    pub pso_id: u32,
    pub count: u32,
    pub instance_count: u32,
    pub first: u32,
    pub base_vertex: i32,
    pub first_instance: u32,
    pub pass_id: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DispatchArgsIr {
    pub pso_id: u32,
    pub groups_x: u32,
    pub groups_y: u32,
    pub groups_z: u32,
    pub pass_id: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CopyTextureRegionIr {
    pub dst_handle: u64,
    pub src_handle: u64,
    pub dst_x: u32,
    pub dst_y: u32,
    pub dst_z: u32,
    pub dst_kind: u32,
    pub src_kind: u32,
    pub has_box: u32,
    pub dst_footprint: [u8; 32],
    pub src_footprint: [u8; 32],
    pub source_box: [u32; 6],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ExecuteIndirectIr {
    pub sig_handle: u64,
    pub arg_handle: u64,
    pub arg_offset: u64,
    pub count_handle: u64,
    pub count_offset: u64,
    pub max_count: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ResolveIr {
    pub dst_handle: u64,
    pub src_handle: u64,
    pub dst_sub: u32,
    pub src_sub: u32,
    pub format: u32,
    pub has_rect: u32,
    pub rect: RectIr,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RtBuildIr {
    pub dest_gpu_va: u64,
    pub scratch_gpu_va: u64,
    pub input_gpu_va: u64,
    pub prim_or_inst_count: u32,
    pub build_kind: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WriteBufferImmediateIr {
    pub gpu_va: u64,
    pub value: u32,
    pub mode: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct QueryOpIr {
    pub query_heap_handle: u64,
    pub query_type: i32,
    pub index: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ResolveQueryDataIr {
    pub query_heap_handle: u64,
    pub dst_handle: u64,
    pub start_index: u32,
    pub num_queries: u32,
    pub query_type: i32,
    pub dst_buffer_offset: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum IrCmd {
    Nop,
    PassBoundary {
        pass_id: u32,
        kind: PodPassKind,
        edge: PassEdge,
    },
    SetPso {
        handle: u64,
        flags: u32,
    },
    SetRootSig {
        compute: bool,
        handle: u64,
    },
    SetDescriptorHeaps {
        view_heap: u64,
        sampler_heap: u64,
    },
    BindRootTable {
        compute: bool,
        root_param: u16,
        gpu_handle: u64,
    },
    BindRootCbv {
        compute: bool,
        root_param: u16,
        gpu_va: u64,
    },
    BindRootSrv {
        compute: bool,
        root_param: u16,
        gpu_va: u64,
    },
    BindRootUav {
        compute: bool,
        root_param: u16,
        gpu_va: u64,
    },
    SetRootConstants {
        compute: bool,
        root_param: u16,
        dest_offset: u16,
        words: Vec<u32>,
    },
    SetRtvDsv {
        rtvs: Vec<u64>,
        dsv: u64,
    },
    SetViewports(Vec<ViewportIr>),
    SetScissors(Vec<RectIr>),
    SetTopology(u32),
    SetVertexBuffers {
        start_slot: u16,
        views: Vec<VertexBufferViewIr>,
    },
    SetIndexBuffer(IndexBufferViewIr),
    SetBlendFactor(Option<[f32; 4]>),
    SetStencilRef(u32),
    SetDepthBounds {
        min: f32,
        max: f32,
    },
    SetDepthBias([f32; 3]),
    SetShadingRate {
        base_rate: i32,
        combiners: Option<[i32; 2]>,
    },
    DrawInstanced(DrawArgsIr),
    DrawIndexedInstanced(DrawArgsIr),
    Dispatch(DispatchArgsIr),
    DispatchMesh(DispatchArgsIr),
    ExecuteIndirect(ExecuteIndirectIr),
    ClearRtv {
        rtv_handle: u64,
        color: [f32; 4],
        rects: Vec<RectIr>,
    },
    ClearDsv {
        dsv_handle: u64,
        clear_flags: u32,
        depth: f32,
        stencil: u8,
        rects: Vec<RectIr>,
    },
    ClearUavUint {
        uav_cpu_handle: u64,
        gpu_handle: u64,
        resource_handle: u64,
        values: [u32; 4],
        rects: Vec<RectIr>,
    },
    ClearUavFloat {
        uav_cpu_handle: u64,
        gpu_handle: u64,
        resource_handle: u64,
        values: [f32; 4],
        rects: Vec<RectIr>,
    },
    CopyBufferRegion {
        dst_handle: u64,
        dst_offset: u64,
        src_handle: u64,
        src_offset: u64,
        len_bytes: u64,
    },
    CopyTextureRegion(Box<CopyTextureRegionIr>),
    CopyResource {
        dst_handle: u64,
        src_handle: u64,
    },
    DiscardResource {
        resource_handle: u64,
        region: Option<(u32, u32)>,
    },
    Resolve(ResolveIr),
    EnhancedGlobalBarrier(Vec<GlobalBarrierIr>),
    EnhancedBufferBarrier(Vec<BufferBarrierIr>),
    EnhancedTextureBarrier(Vec<TextureBarrierIr>),
    Marker {
        tag_id: u32,
        color_argb: u32,
        name: String,
    },
    SyncBoundary {
        fence_value: u64,
        queue_id: u32,
        kind: SyncKind,
    },
    RtBuild(RtBuildIr),
    WriteBufferImmediate(WriteBufferImmediateIr),
    SetShadingRateImage {
        resource_handle: u64,
    },
    BeginQuery(QueryOpIr),
    EndQuery(QueryOpIr),
    ResolveQueryData(ResolveQueryDataIr),
}

/// Read-only buffer access summary exposed to `larp-rendergraph` (Lane 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferAccessSummary {
    pub resource_handle: u64,
    pub offset: u64,
    pub size: u64,
    pub sync_before: u32,
    pub sync_after: u32,
    pub access_before: u32,
    pub access_after: u32,
}

/// Read-only texture access summary exposed to `larp-rendergraph` (Lane 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureAccessSummary {
    pub resource_handle: u64,
    pub subresources: [u32; 6],
    pub sync_before: u32,
    pub sync_after: u32,
    pub access_before: u32,
    pub access_after: u32,
    pub layout_before: u32,
    pub layout_after: u32,
    pub flags: u32,
}

/// Read-only compiled batch/pass summary consumed by Lane 3 `barriers/graph.rs`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PodPassSummary {
    pub batch_index: u32,
    pub queue_id: u32,
    pub kind: PodPassKind,
    pub op_count: u32,
    pub draw_count: u32,
    pub dispatch_count: u32,
    pub mesh_dispatch_count: u32,
    pub copy_count: u32,
    pub barrier_count: u32,
    pub rt_build_count: u32,
    pub has_global_barrier: bool,
    pub has_discard: bool,
    pub is_compute_only: bool,
    pub wait_fence: Option<u64>,
    pub signal_fence: Option<u64>,
    pub ends_with_present: bool,
    pub weight: u64,
    pub texture_accesses: Vec<TextureAccessSummary>,
    pub buffer_accesses: Vec<BufferAccessSummary>,
}

/// Pure-Rust error returned by `.bcpod` encoding/decoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BcpodError {
    BadMagic,
    UnsupportedVersion(u32),
    Truncated,
    ChecksumMismatch { expected: u32, actual: u32 },
    InvalidOpcode(u8),
    InvalidEnum(&'static str, u8),
    InvalidPayload(&'static str),
    InvalidUtf8,
    Io(String),
}

impl fmt::Display for BcpodError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadMagic => write!(f, "invalid .bcpod magic"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported .bcpod version {v}"),
            Self::Truncated => write!(f, "truncated .bcpod stream"),
            Self::ChecksumMismatch { expected, actual } => {
                write!(f, ".bcpod CRC32 mismatch: expected {expected:#010x}, got {actual:#010x}")
            }
            Self::InvalidOpcode(op) => write!(f, "invalid IR opcode {op}"),
            Self::InvalidEnum(name, v) => write!(f, "invalid {name} discriminant {v}"),
            Self::InvalidPayload(msg) => write!(f, "invalid payload: {msg}"),
            Self::InvalidUtf8 => write!(f, "invalid UTF-8 marker string"),
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
        }
    }
}

impl std::error::Error for BcpodError {}

impl From<std::io::Error> for BcpodError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e.to_string())
    }
}


#[derive(Default)]
struct BufWriter(Vec<u8>);

impl BufWriter {
    #[inline]
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    #[inline]
    fn u16(&mut self, v: u16) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    #[inline]
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    #[inline]
    fn i32(&mut self, v: i32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    #[inline]
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    #[inline]
    fn f32(&mut self, v: f32) {
        self.0.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    #[inline]
    fn bytes(&mut self, v: &[u8]) {
        self.0.extend_from_slice(v);
    }
    #[inline]
    fn rect(&mut self, r: &RectIr) {
        self.i32(r.left);
        self.i32(r.top);
        self.i32(r.right);
        self.i32(r.bottom);
    }
    #[inline]
    fn rects(&mut self, rects: &[RectIr]) {
        self.u32(rects.len() as u32);
        for r in rects {
            self.rect(r);
        }
    }
}

struct BufReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BufReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn rem(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], BcpodError> {
        let end = self.pos.checked_add(n).ok_or(BcpodError::Truncated)?;
        if end > self.data.len() {
            return Err(BcpodError::Truncated);
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, BcpodError> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, BcpodError> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> Result<u32, BcpodError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn i32(&mut self) -> Result<i32, BcpodError> {
        Ok(self.u32()? as i32)
    }
    fn u64(&mut self) -> Result<u64, BcpodError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }
    fn f32(&mut self) -> Result<f32, BcpodError> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn rect(&mut self) -> Result<RectIr, BcpodError> {
        Ok(RectIr {
            left: self.i32()?,
            top: self.i32()?,
            right: self.i32()?,
            bottom: self.i32()?,
        })
    }
    fn rects(&mut self) -> Result<Vec<RectIr>, BcpodError> {
        let n = self.u32()? as usize;
        if n > self.rem() / 16 {
            return Err(BcpodError::InvalidPayload("rect count exceeds buffer"));
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.rect()?);
        }
        Ok(out)
    }
}

/// Canonical little-endian byte stream of [`IrCmd`] records.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct IrStream {
    pub worker_id: u32,
    pub queue_id: u32,
    pub stream_seq: u64,
    pub op_count: u32,
    pub bytes: Vec<u8>,
}

impl IrStream {
    pub fn new(worker_id: u32, queue_id: u32, stream_seq: u64) -> Self {
        Self {
            worker_id,
            queue_id,
            stream_seq,
            op_count: 0,
            bytes: Vec::new(),
        }
    }

    pub fn push(&mut self, cmd: &IrCmd) {
        let mut payload = BufWriter::default();
        let (opcode, flags, subkind) = encode_cmd_payload(cmd, &mut payload);
        self.bytes.push(opcode as u8);
        self.bytes.push(flags);
        self.bytes.extend_from_slice(&subkind.to_le_bytes());
        self.bytes
            .extend_from_slice(&(payload.0.len() as u32).to_le_bytes());
        self.bytes.extend_from_slice(&payload.0);
        self.op_count = self.op_count.saturating_add(1);
    }

    pub fn decode_all(&self) -> Result<Vec<IrCmd>, BcpodError> {
        let mut r = BufReader::new(&self.bytes);
        let mut out = Vec::with_capacity(self.op_count as usize);
        while r.rem() > 0 {
            let op_u8 = r.u8()?;
            let flags = r.u8()?;
            let subkind = r.u16()?;
            let len = r.u32()? as usize;
            let body = r.take(len)?;
            let opcode = IrOpcode::from_u8(op_u8).ok_or(BcpodError::InvalidOpcode(op_u8))?;
            out.push(decode_cmd_payload(opcode, flags, subkind, body)?);
        }
        Ok(out)
    }

    pub fn is_empty(&self) -> bool {
        self.op_count == 0
    }
}

fn encode_cmd_payload(cmd: &IrCmd, w: &mut BufWriter) -> (IrOpcode, u8, u16) {
    match cmd {
        IrCmd::Nop => (IrOpcode::Nop, 0, 0),
        IrCmd::PassBoundary { pass_id, kind, edge } => {
            w.u32(*pass_id);
            (IrOpcode::PassBoundary, *edge as u8, *kind as u16)
        }
        IrCmd::SetPso { handle, flags } => {
            w.u64(*handle);
            w.u32(*flags);
            (IrOpcode::SetPso, 0, 0)
        }
        IrCmd::SetRootSig { compute, handle } => {
            w.u64(*handle);
            (IrOpcode::SetRootSig, u8::from(*compute), 0)
        }
        IrCmd::SetDescriptorHeaps { view_heap, sampler_heap } => {
            w.u64(*view_heap);
            w.u64(*sampler_heap);
            (IrOpcode::SetDescriptorHeaps, 0, 0)
        }
        IrCmd::BindRootTable { compute, root_param, gpu_handle } => {
            w.u64(*gpu_handle);
            (IrOpcode::BindRootTable, u8::from(*compute), *root_param)
        }
        IrCmd::BindRootCbv { compute, root_param, gpu_va } => {
            w.u64(*gpu_va);
            (IrOpcode::BindRootCbv, u8::from(*compute), *root_param)
        }
        IrCmd::BindRootSrv { compute, root_param, gpu_va } => {
            w.u64(*gpu_va);
            (IrOpcode::BindRootSrv, u8::from(*compute), *root_param)
        }
        IrCmd::BindRootUav { compute, root_param, gpu_va } => {
            w.u64(*gpu_va);
            (IrOpcode::BindRootUav, u8::from(*compute), *root_param)
        }
        IrCmd::SetRootConstants { compute, root_param, dest_offset, words } => {
            w.u16(*dest_offset);
            w.u16(0);
            w.u32(words.len() as u32);
            for &word in words {
                w.u32(word);
            }
            (IrOpcode::SetRootConstants, u8::from(*compute), *root_param)
        }
        IrCmd::SetRtvDsv { rtvs, dsv } => {
            w.u64(*dsv);
            w.u32(rtvs.len() as u32);
            for &rt in rtvs {
                w.u64(rt);
            }
            (IrOpcode::SetRtvDsv, 0, rtvs.len() as u16)
        }
        IrCmd::SetViewports(vps) => {
            w.u32(vps.len() as u32);
            for vp in vps {
                w.f32(vp.top_left_x);
                w.f32(vp.top_left_y);
                w.f32(vp.width);
                w.f32(vp.height);
                w.f32(vp.min_depth);
                w.f32(vp.max_depth);
            }
            (IrOpcode::SetViewports, 0, 0)
        }
        IrCmd::SetScissors(rects) => {
            w.rects(rects);
            (IrOpcode::SetScissors, 0, 0)
        }
        IrCmd::SetTopology(t) => {
            w.u32(*t);
            (IrOpcode::SetTopology, 0, 0)
        }
        IrCmd::SetVertexBuffers { start_slot, views } => {
            w.u32(views.len() as u32);
            for v in views {
                w.u64(v.gpu_va);
                w.u32(v.size_bytes);
                w.u32(v.stride_bytes);
            }
            (IrOpcode::SetVertexBuffers, 0, *start_slot)
        }
        IrCmd::SetIndexBuffer(v) => {
            w.u64(v.gpu_va);
            w.u32(v.size_bytes);
            w.u32(v.format);
            (IrOpcode::SetIndexBuffer, 0, 0)
        }
        IrCmd::SetBlendFactor(factor) => {
            if let Some(f) = factor {
                for &c in f {
                    w.f32(c);
                }
                (IrOpcode::SetBlendFactor, 1, 0)
            } else {
                (IrOpcode::SetBlendFactor, 0, 0)
            }
        }
        IrCmd::SetStencilRef(r) => {
            w.u32(*r);
            (IrOpcode::SetStencilRef, 0, 0)
        }
        IrCmd::SetDepthBounds { min, max } => {
            w.f32(*min);
            w.f32(*max);
            (IrOpcode::SetDepthBounds, 0, 0)
        }
        IrCmd::SetDepthBias(b) => {
            for &v in b {
                w.f32(v);
            }
            (IrOpcode::SetDepthBias, 0, 0)
        }
        IrCmd::SetShadingRate { base_rate, combiners } => {
            w.i32(*base_rate);
            if let Some([c0, c1]) = combiners {
                w.i32(*c0);
                w.i32(*c1);
                (IrOpcode::SetShadingRate, 1, 0)
            } else {
                (IrOpcode::SetShadingRate, 0, 0)
            }
        }
        IrCmd::DrawInstanced(d) => {
            write_draw_args(w, d);
            (IrOpcode::DrawInstanced, 0, 0)
        }
        IrCmd::DrawIndexedInstanced(d) => {
            write_draw_args(w, d);
            (IrOpcode::DrawIndexedInstanced, 1, 0)
        }
        IrCmd::Dispatch(d) => {
            write_dispatch_args(w, d);
            (IrOpcode::Dispatch, 0, 0)
        }
        IrCmd::DispatchMesh(d) => {
            write_dispatch_args(w, d);
            (IrOpcode::DispatchMesh, 1, 0)
        }
        IrCmd::ExecuteIndirect(ei) => {
            w.u64(ei.sig_handle);
            w.u64(ei.arg_handle);
            w.u64(ei.arg_offset);
            w.u64(ei.count_handle);
            w.u64(ei.count_offset);
            w.u32(ei.max_count);
            (IrOpcode::ExecuteIndirect, 0, 0)
        }
        IrCmd::ClearRtv { rtv_handle, color, rects } => {
            w.u64(*rtv_handle);
            for &c in color {
                w.f32(c);
            }
            w.rects(rects);
            (IrOpcode::ClearRtv, 0, 0)
        }
        IrCmd::ClearDsv { dsv_handle, clear_flags, depth, stencil, rects } => {
            w.u64(*dsv_handle);
            w.u32(*clear_flags);
            w.f32(*depth);
            w.u8(*stencil);
            w.rects(rects);
            (IrOpcode::ClearDsv, 0, 0)
        }
        IrCmd::ClearUavUint { uav_cpu_handle, gpu_handle, resource_handle, values, rects } => {
            w.u64(*uav_cpu_handle);
            w.u64(*gpu_handle);
            w.u64(*resource_handle);
            for &v in values {
                w.u32(v);
            }
            w.rects(rects);
            (IrOpcode::ClearUavUint, 0, 0)
        }
        IrCmd::ClearUavFloat { uav_cpu_handle, gpu_handle, resource_handle, values, rects } => {
            w.u64(*uav_cpu_handle);
            w.u64(*gpu_handle);
            w.u64(*resource_handle);
            for &v in values {
                w.f32(v);
            }
            w.rects(rects);
            (IrOpcode::ClearUavFloat, 0, 0)
        }
        IrCmd::CopyBufferRegion { dst_handle, dst_offset, src_handle, src_offset, len_bytes } => {
            w.u64(*dst_handle);
            w.u64(*dst_offset);
            w.u64(*src_handle);
            w.u64(*src_offset);
            w.u64(*len_bytes);
            (IrOpcode::CopyBufferRegion, 0, 0)
        }
        IrCmd::CopyTextureRegion(c) => {
            w.u64(c.dst_handle);
            w.u64(c.src_handle);
            w.u32(c.dst_x);
            w.u32(c.dst_y);
            w.u32(c.dst_z);
            w.u32(c.dst_kind);
            w.u32(c.src_kind);
            w.u32(c.has_box);
            w.bytes(&c.dst_footprint);
            w.bytes(&c.src_footprint);
            for &b in &c.source_box {
                w.u32(b);
            }
            (IrOpcode::CopyTextureRegion, 0, 0)
        }
        IrCmd::CopyResource { dst_handle, src_handle } => {
            w.u64(*dst_handle);
            w.u64(*src_handle);
            (IrOpcode::CopyResource, 0, 0)
        }
        IrCmd::DiscardResource { resource_handle, region } => {
            w.u64(*resource_handle);
            if let Some((first, count)) = region {
                w.u32(*first);
                w.u32(*count);
                (IrOpcode::DiscardResource, 1, 0)
            } else {
                (IrOpcode::DiscardResource, 0, 0)
            }
        }
        IrCmd::Resolve(r) => {
            w.u64(r.dst_handle);
            w.u64(r.src_handle);
            w.u32(r.dst_sub);
            w.u32(r.src_sub);
            w.u32(r.format);
            w.u32(r.has_rect);
            w.rect(&r.rect);
            (IrOpcode::Resolve, 0, 0)
        }
        IrCmd::EnhancedGlobalBarrier(items) => {
            w.u32(items.len() as u32);
            for b in items {
                w.u32(b.sync_before);
                w.u32(b.sync_after);
                w.u32(b.access_before);
                w.u32(b.access_after);
            }
            (IrOpcode::EnhancedGlobalBarrier, 0, 0)
        }
        IrCmd::EnhancedBufferBarrier(items) => {
            w.u32(items.len() as u32);
            for b in items {
                w.u32(b.sync_before);
                w.u32(b.sync_after);
                w.u32(b.access_before);
                w.u32(b.access_after);
                w.u64(b.resource_handle);
                w.u64(b.offset);
                w.u64(b.size);
            }
            (IrOpcode::EnhancedBufferBarrier, 0, 0)
        }
        IrCmd::EnhancedTextureBarrier(items) => {
            w.u32(items.len() as u32);
            for b in items {
                w.u32(b.sync_before);
                w.u32(b.sync_after);
                w.u32(b.access_before);
                w.u32(b.access_after);
                w.u32(b.layout_before);
                w.u32(b.layout_after);
                w.u64(b.resource_handle);
                for &s in &b.subresources {
                    w.u32(s);
                }
                w.u32(b.flags);
            }
            (IrOpcode::EnhancedTextureBarrier, 0, 0)
        }
        IrCmd::Marker { tag_id, color_argb, name } => {
            w.u32(*tag_id);
            w.u32(*color_argb);
            w.u32(name.len() as u32);
            w.bytes(name.as_bytes());
            (IrOpcode::Marker, 0, 0)
        }
        IrCmd::SyncBoundary { fence_value, queue_id, kind } => {
            w.u64(*fence_value);
            w.u32(*queue_id);
            (IrOpcode::SyncBoundary, 0, *kind as u16)
        }
        IrCmd::RtBuild(rb) => {
            w.u64(rb.dest_gpu_va);
            w.u64(rb.scratch_gpu_va);
            w.u64(rb.input_gpu_va);
            w.u32(rb.prim_or_inst_count);
            w.u32(rb.build_kind);
            (IrOpcode::RtBuild, 0, 0)
        }
        IrCmd::WriteBufferImmediate(wb) => {
            w.u64(wb.gpu_va);
            w.u32(wb.value);
            w.u32(wb.mode);
            (IrOpcode::WriteBufferImmediate, 0, 0)
        }
        IrCmd::SetShadingRateImage { resource_handle } => {
            w.u64(*resource_handle);
            (IrOpcode::SetShadingRateImage, 0, 0)
        }
        IrCmd::BeginQuery(q) => {
            w.u64(q.query_heap_handle);
            w.i32(q.query_type);
            w.u32(q.index);
            (IrOpcode::BeginQuery, 0, 0)
        }
        IrCmd::EndQuery(q) => {
            w.u64(q.query_heap_handle);
            w.i32(q.query_type);
            w.u32(q.index);
            (IrOpcode::EndQuery, 0, 0)
        }
        IrCmd::ResolveQueryData(rq) => {
            w.u64(rq.query_heap_handle);
            w.u64(rq.dst_handle);
            w.u32(rq.start_index);
            w.u32(rq.num_queries);
            w.i32(rq.query_type);
            w.u64(rq.dst_buffer_offset);
            (IrOpcode::ResolveQueryData, 0, 0)
        }
    }
}

fn write_draw_args(w: &mut BufWriter, d: &DrawArgsIr) {
    w.u32(d.pso_id);
    w.u32(d.count);
    w.u32(d.instance_count);
    w.u32(d.first);
    w.i32(d.base_vertex);
    w.u32(d.first_instance);
    w.u32(d.pass_id);
    w.u32(d.flags);
}

fn read_draw_args(r: &mut BufReader<'_>) -> Result<DrawArgsIr, BcpodError> {
    Ok(DrawArgsIr {
        pso_id: r.u32()?,
        count: r.u32()?,
        instance_count: r.u32()?,
        first: r.u32()?,
        base_vertex: r.i32()?,
        first_instance: r.u32()?,
        pass_id: r.u32()?,
        flags: r.u32()?,
    })
}

fn write_dispatch_args(w: &mut BufWriter, d: &DispatchArgsIr) {
    w.u32(d.pso_id);
    w.u32(d.groups_x);
    w.u32(d.groups_y);
    w.u32(d.groups_z);
    w.u32(d.pass_id);
    w.u32(d.flags);
}

fn read_dispatch_args(r: &mut BufReader<'_>) -> Result<DispatchArgsIr, BcpodError> {
    Ok(DispatchArgsIr {
        pso_id: r.u32()?,
        groups_x: r.u32()?,
        groups_y: r.u32()?,
        groups_z: r.u32()?,
        pass_id: r.u32()?,
        flags: r.u32()?,
    })
}

fn decode_cmd_payload(
    opcode: IrOpcode,
    flags: u8,
    subkind: u16,
    body: &[u8],
) -> Result<IrCmd, BcpodError> {
    let mut r = BufReader::new(body);
    let cmd = match opcode {
        IrOpcode::Nop => IrCmd::Nop,
        IrOpcode::PassBoundary => IrCmd::PassBoundary {
            pass_id: r.u32()?,
            kind: PodPassKind::from_u8(subkind as u8)
                .ok_or(BcpodError::InvalidEnum("PodPassKind", subkind as u8))?,
            edge: PassEdge::from_u8(flags).ok_or(BcpodError::InvalidEnum("PassEdge", flags))?,
        },
        IrOpcode::SetPso => IrCmd::SetPso { handle: r.u64()?, flags: r.u32()? },
        IrOpcode::SetRootSig => IrCmd::SetRootSig { compute: flags != 0, handle: r.u64()? },
        IrOpcode::SetDescriptorHeaps => IrCmd::SetDescriptorHeaps {
            view_heap: r.u64()?,
            sampler_heap: r.u64()?,
        },
        IrOpcode::BindRootTable => IrCmd::BindRootTable {
            compute: flags != 0,
            root_param: subkind,
            gpu_handle: r.u64()?,
        },
        IrOpcode::BindRootCbv => IrCmd::BindRootCbv {
            compute: flags != 0,
            root_param: subkind,
            gpu_va: r.u64()?,
        },
        IrOpcode::BindRootSrv => IrCmd::BindRootSrv {
            compute: flags != 0,
            root_param: subkind,
            gpu_va: r.u64()?,
        },
        IrOpcode::BindRootUav => IrCmd::BindRootUav {
            compute: flags != 0,
            root_param: subkind,
            gpu_va: r.u64()?,
        },
        IrOpcode::SetRootConstants => {
            let dest_offset = r.u16()?;
            let _ = r.u16()?;
            let count = r.u32()? as usize;
            if count > r.rem() / 4 {
                return Err(BcpodError::InvalidPayload("root const count exceeds payload"));
            }
            let mut words = Vec::with_capacity(count);
            for _ in 0..count {
                words.push(r.u32()?);
            }
            IrCmd::SetRootConstants {
                compute: flags != 0,
                root_param: subkind,
                dest_offset,
                words,
            }
        }
        IrOpcode::SetRtvDsv => {
            let dsv = r.u64()?;
            let count = r.u32()? as usize;
            if count > r.rem() / 8 {
                return Err(BcpodError::InvalidPayload("rtv count exceeds payload"));
            }
            let mut rtvs = Vec::with_capacity(count);
            for _ in 0..count {
                rtvs.push(r.u64()?);
            }
            IrCmd::SetRtvDsv { rtvs, dsv }
        }
        IrOpcode::SetViewports => {
            let count = r.u32()? as usize;
            if count > r.rem() / 24 {
                return Err(BcpodError::InvalidPayload("viewport count exceeds payload"));
            }
            let mut vps = Vec::with_capacity(count);
            for _ in 0..count {
                vps.push(ViewportIr {
                    top_left_x: r.f32()?,
                    top_left_y: r.f32()?,
                    width: r.f32()?,
                    height: r.f32()?,
                    min_depth: r.f32()?,
                    max_depth: r.f32()?,
                });
            }
            IrCmd::SetViewports(vps)
        }
        IrOpcode::SetScissors => IrCmd::SetScissors(r.rects()?),
        IrOpcode::SetTopology => IrCmd::SetTopology(r.u32()?),
        IrOpcode::SetVertexBuffers => {
            let count = r.u32()? as usize;
            if count > r.rem() / 16 {
                return Err(BcpodError::InvalidPayload("vb count exceeds payload"));
            }
            let mut views = Vec::with_capacity(count);
            for _ in 0..count {
                views.push(VertexBufferViewIr {
                    gpu_va: r.u64()?,
                    size_bytes: r.u32()?,
                    stride_bytes: r.u32()?,
                });
            }
            IrCmd::SetVertexBuffers { start_slot: subkind, views }
        }
        IrOpcode::SetIndexBuffer => IrCmd::SetIndexBuffer(IndexBufferViewIr {
            gpu_va: r.u64()?,
            size_bytes: r.u32()?,
            format: r.u32()?,
        }),
        IrOpcode::SetBlendFactor => {
            if flags != 0 {
                IrCmd::SetBlendFactor(Some([r.f32()?, r.f32()?, r.f32()?, r.f32()?]))
            } else {
                IrCmd::SetBlendFactor(None)
            }
        }
        IrOpcode::SetStencilRef => IrCmd::SetStencilRef(r.u32()?),
        IrOpcode::SetDepthBounds => IrCmd::SetDepthBounds { min: r.f32()?, max: r.f32()? },
        IrOpcode::SetDepthBias => IrCmd::SetDepthBias([r.f32()?, r.f32()?, r.f32()?]),
        IrOpcode::SetShadingRate => {
            let base_rate = r.i32()?;
            let combiners = if flags != 0 { Some([r.i32()?, r.i32()?]) } else { None };
            IrCmd::SetShadingRate { base_rate, combiners }
        }
        IrOpcode::DrawInstanced => IrCmd::DrawInstanced(read_draw_args(&mut r)?),
        IrOpcode::DrawIndexedInstanced => IrCmd::DrawIndexedInstanced(read_draw_args(&mut r)?),
        IrOpcode::Dispatch => IrCmd::Dispatch(read_dispatch_args(&mut r)?),
        IrOpcode::DispatchMesh => IrCmd::DispatchMesh(read_dispatch_args(&mut r)?),
        IrOpcode::ExecuteIndirect => IrCmd::ExecuteIndirect(ExecuteIndirectIr {
            sig_handle: r.u64()?,
            arg_handle: r.u64()?,
            arg_offset: r.u64()?,
            count_handle: r.u64()?,
            count_offset: r.u64()?,
            max_count: r.u32()?,
        }),
        IrOpcode::ClearRtv => IrCmd::ClearRtv {
            rtv_handle: r.u64()?,
            color: [r.f32()?, r.f32()?, r.f32()?, r.f32()?],
            rects: r.rects()?,
        },
        IrOpcode::ClearDsv => IrCmd::ClearDsv {
            dsv_handle: r.u64()?,
            clear_flags: r.u32()?,
            depth: r.f32()?,
            stencil: r.u8()?,
            rects: r.rects()?,
        },
        IrOpcode::ClearUavUint => IrCmd::ClearUavUint {
            uav_cpu_handle: r.u64()?,
            gpu_handle: r.u64()?,
            resource_handle: r.u64()?,
            values: [r.u32()?, r.u32()?, r.u32()?, r.u32()?],
            rects: r.rects()?,
        },
        IrOpcode::ClearUavFloat => IrCmd::ClearUavFloat {
            uav_cpu_handle: r.u64()?,
            gpu_handle: r.u64()?,
            resource_handle: r.u64()?,
            values: [r.f32()?, r.f32()?, r.f32()?, r.f32()?],
            rects: r.rects()?,
        },
        IrOpcode::CopyBufferRegion => IrCmd::CopyBufferRegion {
            dst_handle: r.u64()?,
            dst_offset: r.u64()?,
            src_handle: r.u64()?,
            src_offset: r.u64()?,
            len_bytes: r.u64()?,
        },
        IrOpcode::CopyTextureRegion => {
            let dst_handle = r.u64()?;
            let src_handle = r.u64()?;
            let dst_x = r.u32()?;
            let dst_y = r.u32()?;
            let dst_z = r.u32()?;
            let dst_kind = r.u32()?;
            let src_kind = r.u32()?;
            let has_box = r.u32()?;
            let mut dst_footprint = [0u8; 32];
            dst_footprint.copy_from_slice(r.take(32)?);
            let mut src_footprint = [0u8; 32];
            src_footprint.copy_from_slice(r.take(32)?);
            let source_box = [r.u32()?, r.u32()?, r.u32()?, r.u32()?, r.u32()?, r.u32()?];
            IrCmd::CopyTextureRegion(Box::new(CopyTextureRegionIr {
                dst_handle,
                src_handle,
                dst_x,
                dst_y,
                dst_z,
                dst_kind,
                src_kind,
                has_box,
                dst_footprint,
                src_footprint,
                source_box,
            }))
        }
        IrOpcode::CopyResource => IrCmd::CopyResource {
            dst_handle: r.u64()?,
            src_handle: r.u64()?,
        },
        IrOpcode::DiscardResource => {
            let resource_handle = r.u64()?;
            let region = if flags != 0 { Some((r.u32()?, r.u32()?)) } else { None };
            IrCmd::DiscardResource { resource_handle, region }
        }
        IrOpcode::Resolve => IrCmd::Resolve(ResolveIr {
            dst_handle: r.u64()?,
            src_handle: r.u64()?,
            dst_sub: r.u32()?,
            src_sub: r.u32()?,
            format: r.u32()?,
            has_rect: r.u32()?,
            rect: r.rect()?,
        }),
        IrOpcode::EnhancedGlobalBarrier => {
            let count = r.u32()? as usize;
            if count > r.rem() / 16 {
                return Err(BcpodError::InvalidPayload("global barrier count exceeds payload"));
            }
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                out.push(GlobalBarrierIr {
                    sync_before: r.u32()?,
                    sync_after: r.u32()?,
                    access_before: r.u32()?,
                    access_after: r.u32()?,
                });
            }
            IrCmd::EnhancedGlobalBarrier(out)
        }
        IrOpcode::EnhancedBufferBarrier => {
            let count = r.u32()? as usize;
            if count > r.rem() / 40 {
                return Err(BcpodError::InvalidPayload("buffer barrier count exceeds payload"));
            }
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                out.push(BufferBarrierIr {
                    sync_before: r.u32()?,
                    sync_after: r.u32()?,
                    access_before: r.u32()?,
                    access_after: r.u32()?,
                    resource_handle: r.u64()?,
                    offset: r.u64()?,
                    size: r.u64()?,
                });
            }
            IrCmd::EnhancedBufferBarrier(out)
        }
        IrOpcode::EnhancedTextureBarrier => {
            let count = r.u32()? as usize;
            if count > r.rem() / 60 {
                return Err(BcpodError::InvalidPayload("texture barrier count exceeds payload"));
            }
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                out.push(TextureBarrierIr {
                    sync_before: r.u32()?,
                    sync_after: r.u32()?,
                    access_before: r.u32()?,
                    access_after: r.u32()?,
                    layout_before: r.u32()?,
                    layout_after: r.u32()?,
                    resource_handle: r.u64()?,
                    subresources: [r.u32()?, r.u32()?, r.u32()?, r.u32()?, r.u32()?, r.u32()?],
                    flags: r.u32()?,
                });
            }
            IrCmd::EnhancedTextureBarrier(out)
        }
        IrOpcode::Marker => {
            let tag_id = r.u32()?;
            let color_argb = r.u32()?;
            let len = r.u32()? as usize;
            let raw = r.take(len)?;
            let name = std::str::from_utf8(raw)
                .map_err(|_| BcpodError::InvalidUtf8)?
                .to_owned();
            IrCmd::Marker { tag_id, color_argb, name }
        }
        IrOpcode::SyncBoundary => IrCmd::SyncBoundary {
            fence_value: r.u64()?,
            queue_id: r.u32()?,
            kind: SyncKind::from_u8(subkind as u8)
                .ok_or(BcpodError::InvalidEnum("SyncKind", subkind as u8))?,
        },
        IrOpcode::RtBuild => IrCmd::RtBuild(RtBuildIr {
            dest_gpu_va: r.u64()?,
            scratch_gpu_va: r.u64()?,
            input_gpu_va: r.u64()?,
            prim_or_inst_count: r.u32()?,
            build_kind: r.u32()?,
        }),
        IrOpcode::WriteBufferImmediate => IrCmd::WriteBufferImmediate(WriteBufferImmediateIr {
            gpu_va: r.u64()?,
            value: r.u32()?,
            mode: r.u32()?,
        }),
        IrOpcode::SetShadingRateImage => IrCmd::SetShadingRateImage {
            resource_handle: r.u64()?,
        },
        IrOpcode::BeginQuery => IrCmd::BeginQuery(QueryOpIr {
            query_heap_handle: r.u64()?,
            query_type: r.i32()?,
            index: r.u32()?,
        }),
        IrOpcode::EndQuery => IrCmd::EndQuery(QueryOpIr {
            query_heap_handle: r.u64()?,
            query_type: r.i32()?,
            index: r.u32()?,
        }),
        IrOpcode::ResolveQueryData => IrCmd::ResolveQueryData(ResolveQueryDataIr {
            query_heap_handle: r.u64()?,
            dst_handle: r.u64()?,
            start_index: r.u32()?,
            num_queries: r.u32()?,
            query_type: r.i32()?,
            dst_buffer_offset: r.u64()?,
        }),
    };
    if r.rem() != 0 {
        return Err(BcpodError::InvalidPayload("trailing unread bytes inside record"));
    }
    Ok(cmd)
}

/// Single-frame `.bcpod` trace container for deterministic offline replay.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BcpodTrace {
    pub frame_index: u64,
    pub flags: u32,
    pub streams: Vec<IrStream>,
}

impl BcpodTrace {
    pub fn total_ops(&self) -> u64 {
        self.streams.iter().map(|s| u64::from(s.op_count)).sum()
    }

    pub fn write_to<W: Write>(&self, out: &mut W) -> Result<usize, BcpodError> {
        let mut body = BufWriter::default();
        body.u64(self.frame_index);
        body.u32(self.flags);
        body.u32(self.streams.len() as u32);
        for s in &self.streams {
            body.u32(s.worker_id);
            body.u32(s.queue_id);
            body.u64(s.stream_seq);
            body.u32(s.op_count);
            body.u32(s.bytes.len() as u32);
            body.bytes(&s.bytes);
        }
        let sum = crc32(&body.0);
        out.write_all(&BCPOD_MAGIC)?;
        out.write_all(&BCPOD_VERSION.to_le_bytes())?;
        out.write_all(&(body.0.len() as u64).to_le_bytes())?;
        out.write_all(&sum.to_le_bytes())?;
        out.write_all(&body.0)?;
        Ok(8 + 4 + 8 + 4 + body.0.len())
    }

    pub fn read_from<R: Read>(input: &mut R) -> Result<Self, BcpodError> {
        let mut header = [0u8; 24];
        input
            .read_exact(&mut header)
            .map_err(|_| BcpodError::Truncated)?;
        if header[0..8] != BCPOD_MAGIC {
            return Err(BcpodError::BadMagic);
        }
        let version = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);
        if version != BCPOD_VERSION {
            return Err(BcpodError::UnsupportedVersion(version));
        }
        let body_len = u64::from_le_bytes([
            header[12], header[13], header[14], header[15], header[16], header[17], header[18],
            header[19],
        ]) as usize;
        let expected_crc = u32::from_le_bytes([header[20], header[21], header[22], header[23]]);
        let mut body = vec![0u8; body_len];
        input
            .read_exact(&mut body)
            .map_err(|_| BcpodError::Truncated)?;
        let actual_crc = crc32(&body);
        if actual_crc != expected_crc {
            return Err(BcpodError::ChecksumMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }
        let mut r = BufReader::new(&body);
        let frame_index = r.u64()?;
        let flags = r.u32()?;
        let stream_count = r.u32()? as usize;
        if stream_count > r.rem() / 24 {
            return Err(BcpodError::InvalidPayload("stream count exceeds trace body"));
        }
        let mut streams = Vec::with_capacity(stream_count);
        for _ in 0..stream_count {
            let worker_id = r.u32()?;
            let queue_id = r.u32()?;
            let stream_seq = r.u64()?;
            let op_count = r.u32()?;
            let byte_len = r.u32()? as usize;
            let bytes = r.take(byte_len)?.to_vec();
            streams.push(IrStream {
                worker_id,
                queue_id,
                stream_seq,
                op_count,
                bytes,
            });
        }
        if r.rem() != 0 {
            return Err(BcpodError::InvalidPayload("trailing bytes in .bcpod body"));
        }
        Ok(Self {
            frame_index,
            flags,
            streams,
        })
    }

    pub fn write_file_atomic(&self, path: &Path) -> Result<usize, BcpodError> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("bcpod.tmp");
        let mut f = std::fs::File::create(&tmp)?;
        let bytes = self.write_to(&mut f)?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp, path)?;
        Ok(bytes)
    }

    pub fn read_file(path: &Path) -> Result<Self, BcpodError> {
        let mut f = std::fs::File::open(path)?;
        Self::read_from(&mut f)
    }
}

/// Zero-lock 3-ring fence-gated byte arena for pure-Rust IR recording.
pub struct CmdRingArena {
    slots: [Vec<u8>; RING_SLOTS],
    sealed: [Option<u64>; RING_SLOTS],
    active: usize,
    slot_cap: usize,
    spill: VecDeque<(u64, Vec<u8>)>,
    pub wraps: u64,
    pub recycles: u64,
}

impl CmdRingArena {
    pub fn new(slot_cap: usize) -> Self {
        let cap = slot_cap.max(64);
        Self {
            slots: [Vec::with_capacity(cap), Vec::with_capacity(cap), Vec::with_capacity(cap)],
            sealed: [None; RING_SLOTS],
            active: 0,
            slot_cap: cap,
            spill: VecDeque::new(),
            wraps: 0,
            recycles: 0,
        }
    }

    pub fn active_slot(&self) -> usize {
        self.active
    }

    pub fn sealed_count(&self) -> usize {
        self.sealed.iter().filter(|s| s.is_some()).count()
    }

    pub fn spill_count(&self) -> usize {
        self.spill.len()
    }

    pub fn recycle_completed(&mut self, completed_fence: u64) -> usize {
        let mut n = 0usize;
        for i in 0..RING_SLOTS {
            if let Some(fence) = self.sealed[i]
                && fence <= completed_fence
            {
                self.slots[i].clear();
                self.sealed[i] = None;
                n += 1;
            }
        }
        let mut i = 0usize;
        while i < self.spill.len() {
            if self.spill[i].0 <= completed_fence {
                self.spill.swap_remove_back(i);
                n += 1;
            } else {
                i += 1;
            }
        }
        self.recycles += n as u64;
        n
    }

    pub fn write_and_seal(&mut self, bytes: &[u8], fence: u64) -> usize {
        if self.sealed[self.active].is_some() {
            for step in 1..RING_SLOTS {
                let cand = (self.active + step) % RING_SLOTS;
                if self.sealed[cand].is_none() {
                    if cand < self.active {
                        self.wraps += 1;
                    }
                    self.active = cand;
                    break;
                }
            }
        }
        if self.sealed[self.active].is_none() && bytes.len() <= self.slot_cap {
            let slot = self.active;
            self.slots[slot].clear();
            self.slots[slot].extend_from_slice(bytes);
            self.sealed[slot] = Some(fence);
            for step in 1..=RING_SLOTS {
                let next = (slot + step) % RING_SLOTS;
                if self.sealed[next].is_none() {
                    if next <= slot {
                        self.wraps += 1;
                    }
                    self.active = next;
                    break;
                }
            }
            return slot;
        }
        self.wraps += 1;
        self.spill.push_back((fence, bytes.to_vec()));
        usize::MAX
    }
}

/// Pure-Rust cross-list pipeline state elision tracker mirroring `PhysicalPipelineState`.
#[derive(Debug, Clone)]
pub struct StateElisionTracker {
    last_pso: u64,
    last_gfx_root: u64,
    last_cmp_root: u64,
    last_view_heap: u64,
    last_samp_heap: u64,
    last_topology: u32,
    last_rts: [u64; MAX_RENDER_TARGETS],
    last_rt_count: u8,
    last_dsv: u64,
    rts_valid: bool,
    last_ib: Option<IndexBufferViewIr>,
    last_vbs: [Option<VertexBufferViewIr>; MAX_VERTEX_SLOTS],
    last_blend: Option<Option<[u32; 4]>>,
    last_stencil: Option<u32>,
    last_depth_bounds: Option<[u32; 2]>,
    last_depth_bias: Option<[u32; 3]>,
    last_shading_rate: Option<(i32, Option<[i32; 2]>)>,
    pub elided: u64,
    pub emitted: u64,
}

impl Default for StateElisionTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl StateElisionTracker {
    pub const fn new() -> Self {
        Self {
            last_pso: POD_HANDLE_NONE,
            last_gfx_root: POD_HANDLE_NONE,
            last_cmp_root: POD_HANDLE_NONE,
            last_view_heap: POD_HANDLE_NONE,
            last_samp_heap: POD_HANDLE_NONE,
            last_topology: u32::MAX,
            last_rts: [0; MAX_RENDER_TARGETS],
            last_rt_count: 0,
            last_dsv: 0,
            rts_valid: false,
            last_ib: None,
            last_vbs: [None; MAX_VERTEX_SLOTS],
            last_blend: None,
            last_stencil: None,
            last_depth_bounds: None,
            last_depth_bias: None,
            last_shading_rate: None,
            elided: 0,
            emitted: 0,
        }
    }

    pub fn reset(&mut self) {
        let elided = self.elided;
        let emitted = self.emitted;
        *self = Self::new();
        self.elided = elided;
        self.emitted = emitted;
    }

    pub fn should_bind_pso(&mut self, pso: u64) -> bool {
        if pso != POD_HANDLE_NONE && self.last_pso == pso {
            self.elided += 1;
            return false;
        }
        self.last_pso = pso;
        self.emitted += 1;
        true
    }

    pub fn should_bind_root(&mut self, compute: bool, root: u64) -> bool {
        let slot = if compute { &mut self.last_cmp_root } else { &mut self.last_gfx_root };
        if root != POD_HANDLE_NONE && *slot == root {
            self.elided += 1;
            return false;
        }
        *slot = root;
        self.emitted += 1;
        true
    }

    pub fn should_bind_heaps(&mut self, view: u64, samp: u64) -> bool {
        if (view != POD_HANDLE_NONE || samp != POD_HANDLE_NONE)
            && self.last_view_heap == view
            && self.last_samp_heap == samp
        {
            self.elided += 1;
            return false;
        }
        self.last_view_heap = view;
        self.last_samp_heap = samp;
        self.emitted += 1;
        true
    }

    pub fn should_bind_topology(&mut self, topo: u32) -> bool {
        if self.last_topology == topo {
            self.elided += 1;
            return false;
        }
        self.last_topology = topo;
        self.emitted += 1;
        true
    }

    pub fn should_bind_rts_dsv(&mut self, rts: &[u64], dsv: u64) -> bool {
        let count = rts.len().min(MAX_RENDER_TARGETS);
        if self.rts_valid
            && self.last_rt_count as usize == count
            && self.last_dsv == dsv
            && self.last_rts[..count] == rts[..count]
        {
            self.elided += 1;
            return false;
        }
        self.last_rts = [0; MAX_RENDER_TARGETS];
        self.last_rts[..count].copy_from_slice(&rts[..count]);
        self.last_rt_count = count as u8;
        self.last_dsv = dsv;
        self.rts_valid = true;
        self.emitted += 1;
        true
    }

    pub fn should_bind_ib(&mut self, ib: IndexBufferViewIr) -> bool {
        if self.last_ib == Some(ib) {
            self.elided += 1;
            return false;
        }
        self.last_ib = Some(ib);
        self.emitted += 1;
        true
    }

    pub fn should_bind_vbs(&mut self, start_slot: usize, views: &[VertexBufferViewIr]) -> bool {
        if views.is_empty() || start_slot + views.len() > MAX_VERTEX_SLOTS {
            self.emitted += 1;
            return true;
        }
        if views
            .iter()
            .enumerate()
            .all(|(i, v)| self.last_vbs[start_slot + i] == Some(*v))
        {
            self.elided += 1;
            return false;
        }
        for (i, &v) in views.iter().enumerate() {
            self.last_vbs[start_slot + i] = Some(v);
        }
        self.emitted += 1;
        true
    }

    pub fn should_bind_blend(&mut self, factor: Option<[f32; 4]>) -> bool {
        let bits = factor.map(|f| f.map(f32::to_bits));
        if self.last_blend == Some(bits) {
            self.elided += 1;
            return false;
        }
        self.last_blend = Some(bits);
        self.emitted += 1;
        true
    }

    pub fn should_bind_stencil(&mut self, s: u32) -> bool {
        if self.last_stencil == Some(s) {
            self.elided += 1;
            return false;
        }
        self.last_stencil = Some(s);
        self.emitted += 1;
        true
    }

    pub fn should_bind_depth_bounds(&mut self, min: f32, max: f32) -> bool {
        let bits = [min.to_bits(), max.to_bits()];
        if self.last_depth_bounds == Some(bits) {
            self.elided += 1;
            return false;
        }
        self.last_depth_bounds = Some(bits);
        self.emitted += 1;
        true
    }

    pub fn should_bind_depth_bias(&mut self, bias: [f32; 3]) -> bool {
        let bits = bias.map(f32::to_bits);
        if self.last_depth_bias == Some(bits) {
            self.elided += 1;
            return false;
        }
        self.last_depth_bias = Some(bits);
        self.emitted += 1;
        true
    }

    pub fn should_bind_shading_rate(&mut self, base: i32, combiners: Option<[i32; 2]>) -> bool {
        let key = (base, combiners);
        if self.last_shading_rate == Some(key) {
            self.elided += 1;
            return false;
        }
        self.last_shading_rate = Some(key);
        self.emitted += 1;
        true
    }
}

/// Extracts read-only [`PodPassSummary`] nodes from a decoded [`IrStream`],
/// letting `larp-rendergraph` analyze real `.bcpod` captures offline.
pub fn summarize_ir_stream(batch_index: u32, stream: &IrStream) -> Result<PodPassSummary, BcpodError> {
    let cmds = stream.decode_all()?;
    let mut s = PodPassSummary {
        batch_index,
        queue_id: stream.queue_id,
        op_count: cmds.len() as u32,
        ..Default::default()
    };
    let mut saw_non_compute = false;
    for cmd in cmds {
        match cmd {
            IrCmd::DrawInstanced(_) | IrCmd::DrawIndexedInstanced(_) => {
                s.draw_count += 1;
                s.weight += 1;
                saw_non_compute = true;
            }
            IrCmd::Dispatch(_) => {
                s.dispatch_count += 1;
                s.weight += 2;
            }
            IrCmd::DispatchMesh(_) => {
                s.mesh_dispatch_count += 1;
                s.weight += 2;
                saw_non_compute = true;
            }
            IrCmd::ExecuteIndirect(_) => {
                s.draw_count += 1;
                s.weight += 2;
                saw_non_compute = true;
            }
            IrCmd::CopyBufferRegion { .. }
            | IrCmd::CopyTextureRegion(_)
            | IrCmd::CopyResource { .. }
            | IrCmd::Resolve(_) => {
                s.copy_count += 1;
                s.weight += 1;
                saw_non_compute = true;
            }
            IrCmd::ClearRtv { .. } | IrCmd::ClearDsv { .. } => {
                s.copy_count += 1;
                s.weight += 1;
                saw_non_compute = true;
            }
            IrCmd::ClearUavUint { .. } | IrCmd::ClearUavFloat { .. } => {
                s.copy_count += 1;
                s.weight += 1;
            }
            IrCmd::DiscardResource { .. } => {
                s.has_discard = true;
                s.copy_count += 1;
            }
            IrCmd::EnhancedGlobalBarrier(_) => {
                s.barrier_count += 1;
                s.has_global_barrier = true;
                s.weight += 1;
            }
            IrCmd::EnhancedBufferBarrier(items) => {
                s.barrier_count += 1;
                s.weight += 1;
                for b in items {
                    s.buffer_accesses.push(BufferAccessSummary {
                        resource_handle: b.resource_handle,
                        offset: b.offset,
                        size: b.size,
                        sync_before: b.sync_before,
                        sync_after: b.sync_after,
                        access_before: b.access_before,
                        access_after: b.access_after,
                    });
                }
            }
            IrCmd::EnhancedTextureBarrier(items) => {
                s.barrier_count += 1;
                s.weight += 1;
                for t in items {
                    s.texture_accesses.push(TextureAccessSummary {
                        resource_handle: t.resource_handle,
                        subresources: t.subresources,
                        sync_before: t.sync_before,
                        sync_after: t.sync_after,
                        access_before: t.access_before,
                        access_after: t.access_after,
                        layout_before: t.layout_before,
                        layout_after: t.layout_after,
                        flags: t.flags,
                    });
                }
            }
            IrCmd::RtBuild(_) => {
                s.rt_build_count += 1;
                s.weight += 16;
            }
            IrCmd::WriteBufferImmediate(_) | IrCmd::ResolveQueryData(_) => {
                s.copy_count += 1;
                s.weight += 1;
            }
            IrCmd::BeginQuery(_) | IrCmd::EndQuery(_) => {
                s.weight += 1;
            }
            IrCmd::SyncBoundary { fence_value, kind, .. } => match kind {
                SyncKind::FenceWait => s.wait_fence = Some(fence_value),
                SyncKind::FenceSignal => s.signal_fence = Some(fence_value),
                SyncKind::Present => s.ends_with_present = true,
                SyncKind::UavFlush | SyncKind::ExecSplit => {}
            },
            IrCmd::SetRtvDsv { .. }
            | IrCmd::SetViewports(_)
            | IrCmd::SetScissors(_)
            | IrCmd::SetTopology(_)
            | IrCmd::SetVertexBuffers { .. }
            | IrCmd::SetIndexBuffer(_)
            | IrCmd::SetBlendFactor(_)
            | IrCmd::SetStencilRef(_)
            | IrCmd::SetDepthBounds { .. }
            | IrCmd::SetDepthBias(_)
            | IrCmd::SetShadingRate { .. }
            | IrCmd::SetShadingRateImage { .. }
            | IrCmd::SetRootSig { compute: false, .. }
            | IrCmd::BindRootTable { compute: false, .. }
            | IrCmd::BindRootCbv { compute: false, .. }
            | IrCmd::BindRootSrv { compute: false, .. }
            | IrCmd::BindRootUav { compute: false, .. }
            | IrCmd::SetRootConstants { compute: false, .. } => {
                saw_non_compute = true;
            }
            _ => {}
        }
    }
    s.is_compute_only = s.dispatch_count > 0
        && s.draw_count == 0
        && s.mesh_dispatch_count == 0
        && s.copy_count == 0
        && !s.has_global_barrier
        && !s.has_discard
        && !saw_non_compute;
    s.kind = if s.ends_with_present {
        PodPassKind::PresentPass
    } else if s.draw_count > 0 || s.mesh_dispatch_count > 0 {
        PodPassKind::RenderPass
    } else if s.dispatch_count > 0 {
        PodPassKind::ComputePass
    } else if s.copy_count > 0 {
        PodPassKind::CopyPass
    } else {
        PodPassKind::BarrierPass
    };
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all_opcodes_sample() -> Vec<IrCmd> {
        vec![
            IrCmd::Nop,
            IrCmd::PassBoundary { pass_id: 1, kind: PodPassKind::RenderPass, edge: PassEdge::Begin },
            IrCmd::SetPso { handle: 10, flags: 2 },
            IrCmd::SetRootSig { compute: false, handle: 11 },
            IrCmd::SetDescriptorHeaps { view_heap: 12, sampler_heap: 13 },
            IrCmd::BindRootTable { compute: false, root_param: 1, gpu_handle: 0x1000 },
            IrCmd::BindRootCbv { compute: true, root_param: 2, gpu_va: 0x2000 },
            IrCmd::BindRootSrv { compute: false, root_param: 3, gpu_va: 0x3000 },
            IrCmd::BindRootUav { compute: true, root_param: 4, gpu_va: 0x4000 },
            IrCmd::SetRootConstants { compute: false, root_param: 5, dest_offset: 2, words: vec![1, 2, 3, 4] },
            IrCmd::SetRtvDsv { rtvs: vec![0, 1], dsv: 2 },
            IrCmd::SetViewports(vec![ViewportIr {
                top_left_x: 0.0,
                top_left_y: 0.0,
                width: 2560.0,
                height: 1440.0,
                min_depth: 0.0,
                max_depth: 1.0,
            }]),
            IrCmd::SetScissors(vec![RectIr { left: 0, top: 0, right: 2560, bottom: 1440 }]),
            IrCmd::SetTopology(4),
            IrCmd::SetVertexBuffers {
                start_slot: 0,
                views: vec![VertexBufferViewIr { gpu_va: 0x5000, size_bytes: 1024, stride_bytes: 32 }],
            },
            IrCmd::SetIndexBuffer(IndexBufferViewIr { gpu_va: 0x6000, size_bytes: 256, format: 57 }),
            IrCmd::SetBlendFactor(Some([1.0, 0.5, 0.25, 1.0])),
            IrCmd::SetStencilRef(7),
            IrCmd::SetDepthBounds { min: 0.1, max: 0.9 },
            IrCmd::SetDepthBias([1.0, 0.0, 2.0]),
            IrCmd::SetShadingRate { base_rate: 5, combiners: Some([1, 2]) },
            IrCmd::SetShadingRateImage { resource_handle: 14 },
            IrCmd::BeginQuery(QueryOpIr { query_heap_handle: 15, query_type: 0, index: 3 }),
            IrCmd::DrawInstanced(DrawArgsIr {
                pso_id: 1,
                count: 3,
                instance_count: 1,
                first: 0,
                base_vertex: 0,
                first_instance: 0,
                pass_id: 1,
                flags: 0,
            }),
            IrCmd::DrawIndexedInstanced(DrawArgsIr {
                pso_id: 1,
                count: 36,
                instance_count: 4,
                first: 6,
                base_vertex: -2,
                first_instance: 1,
                pass_id: 1,
                flags: 1,
            }),
            IrCmd::Dispatch(DispatchArgsIr {
                pso_id: 2,
                groups_x: 8,
                groups_y: 4,
                groups_z: 1,
                pass_id: 2,
                flags: 0,
            }),
            IrCmd::DispatchMesh(DispatchArgsIr {
                pso_id: 3,
                groups_x: 16,
                groups_y: 1,
                groups_z: 1,
                pass_id: 3,
                flags: 1,
            }),
            IrCmd::ExecuteIndirect(ExecuteIndirectIr {
                sig_handle: 20,
                arg_handle: 21,
                arg_offset: 64,
                count_handle: 22,
                count_offset: 128,
                max_count: 32,
            }),
            IrCmd::ClearRtv {
                rtv_handle: 0,
                color: [0.0, 0.25, 0.5, 1.0],
                rects: vec![RectIr { left: 1, top: 2, right: 3, bottom: 4 }],
            },
            IrCmd::ClearDsv {
                dsv_handle: 1,
                clear_flags: 3,
                depth: 1.0,
                stencil: 9,
                rects: vec![],
            },
            IrCmd::ClearUavUint {
                uav_cpu_handle: 2,
                gpu_handle: 0x7000,
                resource_handle: 30,
                values: [1, 2, 3, 4],
                rects: vec![],
            },
            IrCmd::ClearUavFloat {
                uav_cpu_handle: 3,
                gpu_handle: 0x8000,
                resource_handle: 31,
                values: [0.5, 1.0, 2.0, 4.0],
                rects: vec![RectIr { left: 0, top: 0, right: 16, bottom: 16 }],
            },
            IrCmd::CopyBufferRegion {
                dst_handle: 40,
                dst_offset: 128,
                src_handle: 41,
                src_offset: 256,
                len_bytes: 512,
            },
            IrCmd::CopyTextureRegion(Box::new(CopyTextureRegionIr {
                dst_handle: 42,
                src_handle: 43,
                dst_x: 1,
                dst_y: 2,
                dst_z: 0,
                dst_kind: 0,
                src_kind: 1,
                has_box: 1,
                dst_footprint: [7; 32],
                src_footprint: [9; 32],
                source_box: [0, 0, 0, 64, 64, 1],
            })),
            IrCmd::CopyResource { dst_handle: 44, src_handle: 45 },
            IrCmd::DiscardResource { resource_handle: 46, region: Some((2, 3)) },
            IrCmd::Resolve(ResolveIr {
                dst_handle: 47,
                src_handle: 48,
                dst_sub: 0,
                src_sub: 1,
                format: 28,
                has_rect: 1,
                rect: RectIr { left: 0, top: 0, right: 1280, bottom: 720 },
            }),
            IrCmd::EnhancedGlobalBarrier(vec![GlobalBarrierIr {
                sync_before: 1,
                sync_after: 2,
                access_before: 4,
                access_after: 8,
            }]),
            IrCmd::EnhancedBufferBarrier(vec![BufferBarrierIr {
                sync_before: 1,
                sync_after: 2,
                access_before: 4,
                access_after: 8,
                resource_handle: 50,
                offset: 0,
                size: u64::MAX,
            }]),
            IrCmd::EnhancedTextureBarrier(vec![TextureBarrierIr {
                sync_before: 1,
                sync_after: 2,
                access_before: 4,
                access_after: 8,
                layout_before: 10,
                layout_after: 11,
                resource_handle: 51,
                subresources: [u32::MAX, 0, 0, 0, 0, 0],
                flags: 0,
            }]),
            IrCmd::Marker { tag_id: 99, color_argb: 0xFFF4_C97A, name: "ButterCreamPass".into() },
            IrCmd::SyncBoundary { fence_value: 777, queue_id: 0, kind: SyncKind::ExecSplit },
            IrCmd::RtBuild(RtBuildIr {
                dest_gpu_va: 0xA000,
                scratch_gpu_va: 0xB000,
                input_gpu_va: 0xC000,
                prim_or_inst_count: 512,
                build_kind: 1,
            }),
            IrCmd::WriteBufferImmediate(WriteBufferImmediateIr {
                gpu_va: 0xD000,
                value: 0xCAFE_BABE,
                mode: 2,
            }),
            IrCmd::EndQuery(QueryOpIr { query_heap_handle: 15, query_type: 0, index: 3 }),
            IrCmd::ResolveQueryData(ResolveQueryDataIr {
                query_heap_handle: 15,
                dst_handle: 52,
                start_index: 0,
                num_queries: 4,
                query_type: 0,
                dst_buffer_offset: 64,
            }),
            IrCmd::PassBoundary { pass_id: 1, kind: PodPassKind::RenderPass, edge: PassEdge::End },
        ]
    }

    #[test]
    fn bcpod_roundtrip_all_opcodes_and_integrity_checks() {
        let cmds = all_opcodes_sample();
        let mut s = IrStream::new(3, 0, 42);
        for cmd in &cmds {
            s.push(cmd);
        }
        assert_eq!(s.op_count as usize, cmds.len());
        assert_eq!(s.decode_all().unwrap(), cmds);

        let trace = BcpodTrace {
            frame_index: 1234,
            flags: 0,
            streams: vec![s],
        };
        let mut wire = Vec::new();
        let written = trace.write_to(&mut wire).unwrap();
        assert_eq!(written, wire.len());
        let decoded = BcpodTrace::read_from(&mut wire.as_slice()).unwrap();
        assert_eq!(decoded, trace);
        assert_eq!(decoded.total_ops() as usize, cmds.len());

        // Atomic file roundtrip in temp dir.
        let path = std::env::temp_dir().join(format!("larp-rendergraph-bcpod-test-{}.bcpod", std::process::id()));
        trace.write_file_atomic(&path).unwrap();
        let from_disk = BcpodTrace::read_file(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(from_disk, trace);

        // Corrupt a byte -> CRC mismatch.
        let mut bad = wire.clone();
        *bad.last_mut().unwrap() ^= 0x01;
        assert!(matches!(
            BcpodTrace::read_from(&mut bad.as_slice()),
            Err(BcpodError::ChecksumMismatch { .. })
        ));

        // Corrupt magic -> BadMagic.
        let mut bad_magic = wire.clone();
        bad_magic[0] = b'X';
        assert_eq!(
            BcpodTrace::read_from(&mut bad_magic.as_slice()),
            Err(BcpodError::BadMagic)
        );

        // Truncate -> Truncated.
        assert_eq!(
            BcpodTrace::read_from(&mut &wire[..10]),
            Err(BcpodError::Truncated)
        );
    }

    #[test]
    fn arena_ring_wraparound_and_spill_safety() {
        let mut arena = CmdRingArena::new(128);
        assert_eq!(arena.write_and_seal(&[1; 64], 10), 0);
        assert_eq!(arena.write_and_seal(&[2; 64], 20), 1);
        assert_eq!(arena.write_and_seal(&[3; 64], 30), 2);
        assert_eq!(arena.sealed_count(), 3);
        // All 3 ring slots sealed -> spill safely.
        assert_eq!(arena.write_and_seal(&[4; 64], 40), usize::MAX);
        assert_eq!(arena.spill_count(), 1);
        assert!(arena.wraps >= 1);

        assert_eq!(arena.recycle_completed(9), 0);
        assert_eq!(arena.recycle_completed(10), 1);
        assert_eq!(arena.sealed_count(), 2);
        assert_eq!(arena.write_and_seal(&[5; 64], 50), 0);
        assert_eq!(arena.recycle_completed(50), 4);
        assert_eq!(arena.sealed_count(), 0);
        assert_eq!(arena.spill_count(), 0);
    }

    #[test]
    fn state_elision_and_pass_summary_invariants() {
        let mut st = StateElisionTracker::new();
        assert!(st.should_bind_pso(0));
        assert!(!st.should_bind_pso(0));
        assert!(st.should_bind_root(false, 1));
        assert!(!st.should_bind_root(false, 1));
        assert!(st.should_bind_root(true, 1));
        assert!(st.should_bind_heaps(2, 3));
        assert!(!st.should_bind_heaps(2, 3));
        assert!(st.should_bind_rts_dsv(&[10, 11], 12));
        assert!(!st.should_bind_rts_dsv(&[10, 11], 12));
        assert!(st.should_bind_topology(4));
        assert!(!st.should_bind_topology(4));
        assert!(st.should_bind_stencil(9));
        assert!(!st.should_bind_stencil(9));
        assert!(st.should_bind_blend(Some([1.0, 0.0, 0.0, 1.0])));
        assert!(!st.should_bind_blend(Some([1.0, 0.0, 0.0, 1.0])));
        assert!(st.should_bind_depth_bounds(0.0, 1.0));
        assert!(!st.should_bind_depth_bounds(0.0, 1.0));
        assert!(st.should_bind_depth_bias([0.5, 1.0, 2.0]));
        assert!(!st.should_bind_depth_bias([0.5, 1.0, 2.0]));
        assert!(st.should_bind_shading_rate(0, None));
        assert!(!st.should_bind_shading_rate(0, None));
        assert_eq!(st.emitted, 11);
        assert_eq!(st.elided, 10);
        st.reset();
        assert!(st.should_bind_pso(0));
        assert_eq!(st.emitted, 12);

        let mut cmp = IrStream::new(0, 1, 1);
        cmp.push(&IrCmd::SetRootSig { compute: true, handle: 0 });
        cmp.push(&IrCmd::Dispatch(DispatchArgsIr {
            pso_id: 0,
            groups_x: 4,
            groups_y: 2,
            groups_z: 1,
            pass_id: 0,
            flags: 0,
        }));
        let summary = summarize_ir_stream(0, &cmp).unwrap();
        assert_eq!(summary.kind, PodPassKind::ComputePass);
        assert!(summary.is_compute_only);
        assert_eq!(summary.dispatch_count, 1);

        let mut lbl = IrStream::new(0, 0, 2);
        lbl.push(&IrCmd::WriteBufferImmediate(WriteBufferImmediateIr {
            gpu_va: 0x0000_0001_2345_6780,
            value: 0xCAFE_BABE,
            mode: 2,
        }));
        let decoded = lbl.decode_all().unwrap();
        assert_eq!(
            decoded,
            vec![IrCmd::WriteBufferImmediate(WriteBufferImmediateIr {
                gpu_va: 0x0000_0001_2345_6780,
                value: 0xCAFE_BABE,
                mode: 2,
            })]
        );
        let trace = BcpodTrace { frame_index: 7, flags: 0, streams: vec![lbl] };
        let mut wire = Vec::new();
        trace.write_to(&mut wire).unwrap();
        let rt = BcpodTrace::read_from(&mut &wire[..]).unwrap();
        assert_eq!(rt.streams[0].decode_all().unwrap(), decoded);
        let lbl_sum = summarize_ir_stream(1, &rt.streams[0]).unwrap();
        assert_eq!(lbl_sum.copy_count, 1);

        let mut qry = IrStream::new(0, 0, 3);
        qry.push(&IrCmd::SetShadingRateImage { resource_handle: 77 });
        qry.push(&IrCmd::BeginQuery(QueryOpIr { query_heap_handle: 88, query_type: 0, index: 1 }));
        qry.push(&IrCmd::EndQuery(QueryOpIr { query_heap_handle: 88, query_type: 0, index: 1 }));
        qry.push(&IrCmd::ResolveQueryData(ResolveQueryDataIr {
            query_heap_handle: 88,
            dst_handle: 99,
            start_index: 1,
            num_queries: 2,
            query_type: 0,
            dst_buffer_offset: 16,
        }));
        let qry_sum = summarize_ir_stream(2, &qry).unwrap();
        assert_eq!(qry_sum.copy_count, 1);
        assert!(qry_sum.weight >= 3);
    }
}
