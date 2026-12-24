//! Binary `.bcrg` frame-trace serializer/deserializer for offline RenderGraph CI replay.

use crate::FrameGraph;
use crate::types::{
    ExclusionReason, FullOverwriteSpec, PassId, PassKind, PassNode, ResourceDesc, ResourceId,
    ResourceKind, ResourceLayout, ResourceRange, ResourceUsage, SubresourceRange, ByteRange, crc32,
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
