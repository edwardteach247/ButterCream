//! Core data model and pure-Rust Enhanced Barrier constants for `larp-rendergraph`.
//!
//! Zero `windows` COM dependencies: D3D12 Enhanced Barrier bit flags are represented
//! as plain `u32` constants matching the D3D12 specification so offline CI runs in
//! `<50 ms` on any platform without a GPU or game dump.

/// D3D12 Enhanced Barrier sync bit flags (`D3D12_BARRIER_SYNC`).
pub mod sync {
    pub const NONE: u32 = 0x0;
    pub const ALL: u32 = 0x1;
    pub const DRAW: u32 = 0x2;
    pub const INDEX_INPUT: u32 = 0x4;
    pub const VERTEX_SHADING: u32 = 0x8;
    pub const PIXEL_SHADING: u32 = 0x10;
    pub const DEPTH_STENCIL: u32 = 0x20;
    pub const RENDER_TARGET: u32 = 0x40;
    pub const COMPUTE_SHADING: u32 = 0x80;
    pub const COPY: u32 = 0x100;
    pub const RESOLVE: u32 = 0x200;
    pub const EXECUTE_INDIRECT: u32 = 0x400;
    pub const ALL_SHADING: u32 = 0x800;
    pub const NON_PIXEL_SHADING: u32 = 0x1000;
    pub const CLEAR_UAV: u32 = 0x2000;
    pub const BUILD_RTAS: u32 = 0x10_0000;
    pub const COPY_RTAS: u32 = 0x20_0000;
    pub const RAYTRACING: u32 = 0x40_0000;
    pub const SPLIT: u32 = 0x8000_0000;

    #[inline]
    pub(crate) const fn normalize_all(mask: u32) -> u32 {
        if (mask & SPLIT) != 0 {
            SPLIT
        } else if (mask & ALL) != 0 {
            ALL
        } else {
            mask
        }
    }

    #[inline]
    pub(crate) const fn is_split(mask: u32) -> bool {
        (mask & SPLIT) != 0
    }

    /// True when `have` covers all synchronization scopes requested by `need`.
    #[inline]
    pub(crate) const fn covers(have: u32, need: u32) -> bool {
        if need == NONE {
            return true;
        }
        if (have & ALL) != 0 {
            return true;
        }
        let expanded_have = expand(have);
        let expanded_need = expand(need);
        (expanded_have & expanded_need) == expanded_need
    }

    #[inline]
    const fn expand(mut s: u32) -> u32 {
        if (s & ALL_SHADING) != 0 {
            s |= VERTEX_SHADING | PIXEL_SHADING | COMPUTE_SHADING | NON_PIXEL_SHADING | RAYTRACING;
        }
        if (s & NON_PIXEL_SHADING) != 0 {
            s |= VERTEX_SHADING | COMPUTE_SHADING;
        }
        if (s & DRAW) != 0 {
            s |= INDEX_INPUT | VERTEX_SHADING | PIXEL_SHADING | DEPTH_STENCIL | RENDER_TARGET;
        }
        s
    }
}

/// D3D12 Enhanced Barrier access bit flags (`D3D12_BARRIER_ACCESS`).
pub mod access {
    pub const COMMON: u32 = 0x0;
    pub const VERTEX_BUFFER: u32 = 0x1;
    pub const CONSTANT_BUFFER: u32 = 0x2;
    pub const INDEX_BUFFER: u32 = 0x4;
    pub const RENDER_TARGET: u32 = 0x8;
    pub const UNORDERED_ACCESS: u32 = 0x10;
    pub const DEPTH_STENCIL_WRITE: u32 = 0x20;
    pub const DEPTH_STENCIL_READ: u32 = 0x40;
    pub const SHADER_RESOURCE: u32 = 0x80;
    pub const INDIRECT_ARGUMENT: u32 = 0x200;
    pub const COPY_DEST: u32 = 0x400;
    pub const COPY_SOURCE: u32 = 0x800;
    pub const RESOLVE_DEST: u32 = 0x1000;
    pub const RESOLVE_SOURCE: u32 = 0x2000;
    pub const RTAS_READ: u32 = 0x4000;
    pub const RTAS_WRITE: u32 = 0x8000;
    pub const SHADING_RATE_SOURCE: u32 = 0x1_0000;
    pub const NO_ACCESS: u32 = 0x8000_0000;

    const WRITE_MASK: u32 =
        RENDER_TARGET | UNORDERED_ACCESS | DEPTH_STENCIL_WRITE | COPY_DEST | RESOLVE_DEST | RTAS_WRITE;

    #[inline]
    pub(crate) const fn is_write(bits: u32) -> bool {
        (bits & WRITE_MASK) != 0
    }

    #[inline]
    pub(crate) const fn covers(have: u32, need: u32) -> bool {
        if need == NO_ACCESS {
            return true;
        }
        if have == NO_ACCESS {
            return false;
        }
        if have == COMMON {
            return true;
        }
        if need == COMMON {
            return false;
        }
        (have & need) == need
    }
}

/// D3D12 Enhanced Barrier texture layout enum (`D3D12_BARRIER_LAYOUT`).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResourceLayout {
    Undefined = 0,
    Common = 1,
    GenericRead = 2,
    RenderTarget = 3,
    UnorderedAccess = 4,
    DepthStencilWrite = 5,
    DepthStencilRead = 6,
    ShaderResource = 7,
    CopySource = 8,
    CopyDest = 9,
    ResolveSource = 10,
    ResolveDest = 11,
    Present = 12,
}

impl ResourceLayout {
    #[inline]
    pub(crate) const fn from_u32(v: u32) -> Option<Self> {
        Some(match v {
            0 => Self::Undefined,
            1 => Self::Common,
            2 => Self::GenericRead,
            3 => Self::RenderTarget,
            4 => Self::UnorderedAccess,
            5 => Self::DepthStencilWrite,
            6 => Self::DepthStencilRead,
            7 => Self::ShaderResource,
            8 => Self::CopySource,
            9 => Self::CopyDest,
            10 => Self::ResolveSource,
            11 => Self::ResolveDest,
            12 => Self::Present,
            _ => return None,
        })
    }
}

/// Execution queue / engine class for a RenderGraph pass.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PassKind {
    #[default]
    Graphics = 0,
    Compute = 1,
    Copy = 2,
}

impl PassKind {
    #[inline]
    pub(crate) const fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0 => Self::Graphics,
            1 => Self::Compute,
            2 => Self::Copy,
            _ => return None,
        })
    }
}

/// Stable identifier of a pass within a [`crate::FrameGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PassId(pub u32);

/// Stable identifier of a logical resource within a [`crate::FrameGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ResourceId(pub u32);

/// Physical resource category governing heap compatibility & aliasing.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResourceKind {
    Buffer = 0,
    TextureRtDs = 1,
    TextureNonRtDs = 2,
}

impl ResourceKind {
    #[inline]
    pub(crate) const fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0 => Self::Buffer,
            1 => Self::TextureRtDs,
            2 => Self::TextureNonRtDs,
            _ => return None,
        })
    }
}

/// Explicit reason why a transient resource is excluded from heap aliasing.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExclusionReason {
    None = 0,
    Persistent = 1,
    External = 2,
    /// Preserves `W18A-6` DLSS-RR `R8G8B8A8` G-buffer exclusion when RR is active.
    DlssRrGbuffer = 3,
    PackedFloat = 4,
    RawReflection = 5,
    UserPinned = 6,
}

impl ExclusionReason {
    #[inline]
    pub(crate) const fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0 => Self::None,
            1 => Self::Persistent,
            2 => Self::External,
            3 => Self::DlssRrGbuffer,
            4 => Self::PackedFloat,
            5 => Self::RawReflection,
            6 => Self::UserPinned,
            _ => return None,
        })
    }
}

/// DXGI-like format class constants used for `W18A-6` DLSS-RR G-buffer exclusion.
pub mod dxgi_fmt {
    pub const R8G8B8A8_UNORM: u32 = 28;
    pub const R11G11B10_FLOAT: u32 = 26;
    pub const R16G16B16A16_FLOAT: u32 = 10;
    pub const D32_FLOAT: u32 = 40;

    #[inline]
    pub(crate) const fn is_dlss_rr_gbuffer_rgba8(fmt: u32) -> bool {
        larp_vram::is_dlss_rr_gbuffer_rgba8(fmt)
    }
}

/// Subresource rectangle inside a texture resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SubresourceRange {
    pub first_mip: u16,
    pub mip_count: u16,
    pub first_slice: u16,
    pub slice_count: u16,
}

impl SubresourceRange {
    pub const ALL: Self = Self {
        first_mip: 0,
        mip_count: u16::MAX,
        first_slice: 0,
        slice_count: u16::MAX,
    };

    #[inline]
    pub const fn single(mip: u16, slice: u16) -> Self {
        Self { first_mip: mip, mip_count: 1, first_slice: slice, slice_count: 1 }
    }

    #[inline]
    pub fn overlaps(self, other: Self) -> bool {
        let a_m1 = u32::from(self.first_mip).saturating_add(u32::from(self.mip_count));
        let b_m1 = u32::from(other.first_mip).saturating_add(u32::from(other.mip_count));
        let a_s1 = u32::from(self.first_slice).saturating_add(u32::from(self.slice_count));
        let b_s1 = u32::from(other.first_slice).saturating_add(u32::from(other.slice_count));
        u32::from(self.first_mip) < b_m1
            && u32::from(other.first_mip) < a_m1
            && u32::from(self.first_slice) < b_s1
            && u32::from(other.first_slice) < a_s1
    }

    #[inline]
    pub fn covers(self, other: Self) -> bool {
        let a_m1 = u32::from(self.first_mip).saturating_add(u32::from(self.mip_count));
        let b_m1 = u32::from(other.first_mip).saturating_add(u32::from(other.mip_count));
        let a_s1 = u32::from(self.first_slice).saturating_add(u32::from(self.slice_count));
        let b_s1 = u32::from(other.first_slice).saturating_add(u32::from(other.slice_count));
        self.first_mip <= other.first_mip
            && a_m1 >= b_m1
            && self.first_slice <= other.first_slice
            && a_s1 >= b_s1
    }
}

/// Byte interval inside a buffer resource (`size == u64::MAX` means whole buffer).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ByteRange {
    pub offset: u64,
    pub size: u64,
}

impl ByteRange {
    pub const ALL: Self = Self { offset: 0, size: u64::MAX };

    #[inline]
    const fn end(self) -> u64 {
        self.offset.saturating_add(self.size)
    }

    #[inline]
    pub(crate) const fn overlaps(self, other: Self) -> bool {
        self.offset < other.end() && other.offset < self.end()
    }
}

/// Resource sub-range touched by one pass edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResourceRange {
    Texture(SubresourceRange),
    Buffer(ByteRange),
}

impl ResourceRange {
    #[inline]
    pub(crate) fn overlaps(self, other: Self) -> bool {
        match (self, other) {
            (Self::Texture(a), Self::Texture(b)) => a.overlaps(b),
            (Self::Buffer(a), Self::Buffer(b)) => a.overlaps(b),
            _ => true,
        }
    }
}

/// Resource description registered into a [`crate::FrameGraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResourceDesc {
    pub id: ResourceId,
    pub name: String,
    pub kind: ResourceKind,
    pub dxgi_format: u32,
    pub byte_size: u64,
    pub alignment: u64,
    pub samples: u32,
    pub is_transient: bool,
    pub can_alias: bool,
    pub exclusion: ExclusionReason,
    /// Persistent / imported resources start initialized at frame start.
    pub initially_initialized: bool,
    pub initial_layout: ResourceLayout,
}

impl ResourceDesc {
    /// Creates a transient alias-eligible resource description (`64 KiB` aligned).
    pub(crate) fn transient(
        id: ResourceId,
        name: impl Into<String>,
        kind: ResourceKind,
        dxgi_format: u32,
        byte_size: u64,
        alignment: u64,
    ) -> Self {
        Self {
            id,
            name: name.into(),
            kind,
            dxgi_format,
            byte_size,
            alignment: alignment.max(64 << 10),
            samples: 1,
            is_transient: true,
            can_alias: true,
            exclusion: ExclusionReason::None,
            initially_initialized: false,
            initial_layout: ResourceLayout::Undefined,
        }
    }

    /// Creates a persistent/external resource excluded from transient aliasing.
    pub(crate) fn persistent(
        id: ResourceId,
        name: impl Into<String>,
        kind: ResourceKind,
        dxgi_format: u32,
        byte_size: u64,
        initial_layout: ResourceLayout,
    ) -> Self {
        Self {
            id,
            name: name.into(),
            kind,
            dxgi_format,
            byte_size,
            alignment: 64 << 10,
            samples: 1,
            is_transient: false,
            can_alias: false,
            exclusion: ExclusionReason::Persistent,
            initially_initialized: true,
            initial_layout,
        }
    }

    /// Whether this resource may share transient heap memory under `dlss_rr_active`.
    #[inline]
    pub(crate) fn alias_eligible(&self, dlss_rr_active: bool) -> bool {
        if !self.is_transient || !self.can_alias || self.exclusion != ExclusionReason::None {
            return false;
        }
        if dlss_rr_active
            && self.kind != ResourceKind::Buffer
            && dxgi_fmt::is_dlss_rr_gbuffer_rgba8(self.dxgi_format)
        {
            return false;
        }
        self.byte_size > 0
    }
}

/// One resource read or write performed by a [`PassNode`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceUsage {
    pub resource: ResourceId,
    pub range: ResourceRange,
    pub sync: u32,
    pub access: u32,
    pub layout: ResourceLayout,
    /// Marks a write that discards previous contents (e.g. alias activation).
    pub discard: bool,
    /// Optional explicit backing alias-space identifier (0 = derived from resource / heap).
    pub alias_space: u64,
}

impl ResourceUsage {
    pub const fn texture(
        resource: ResourceId,
        sync: u32,
        access: u32,
        layout: ResourceLayout,
    ) -> Self {
        Self {
            resource,
            range: ResourceRange::Texture(SubresourceRange::ALL),
            sync,
            access,
            layout,
            discard: false,
            alias_space: 0,
        }
    }

    pub const fn buffer(resource: ResourceId, sync: u32, access: u32) -> Self {
        Self {
            resource,
            range: ResourceRange::Buffer(ByteRange::ALL),
            sync,
            access,
            layout: ResourceLayout::Common,
            discard: false,
            alias_space: 0,
        }
    }

    #[inline]
    pub const fn with_discard(mut self) -> Self {
        self.discard = true;
        self
    }

    #[inline]
    pub const fn with_byte_range(mut self, offset: u64, size: u64) -> Self {
        self.range = ResourceRange::Buffer(ByteRange { offset, size });
        self
    }

    #[inline]
    pub const fn with_subresources(mut self, sub: SubresourceRange) -> Self {
        self.range = ResourceRange::Texture(sub);
        self
    }

    #[inline]
    pub(crate) const fn is_write(self) -> bool {
        self.discard || access::is_write(self.access)
    }
}

/// Fail-closed proof that a pass completely overwrites `resource` without reading prior contents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FullOverwriteSpec {
    pub resource: ResourceId,
    pub subresources: SubresourceRange,
    pub full_viewport_scissor: bool,
    pub blend_enabled: bool,
    pub color_write_mask: u8,
    pub no_depth_stencil_reject: bool,
    pub no_shader_discard: bool,
    pub single_sample: bool,
    pub full_plane_coverage: bool,
    pub no_partial_load: bool,
    /// True for explicit full-target clear or proven fullscreen opaque draw.
    pub is_fullscreen_or_clear: bool,
}

impl FullOverwriteSpec {
    /// Strict constructor for a proven fullscreen opaque draw overwriting all texels.
    pub const fn fullscreen_opaque(resource: ResourceId) -> Self {
        Self {
            resource,
            subresources: SubresourceRange::ALL,
            full_viewport_scissor: true,
            blend_enabled: false,
            color_write_mask: 0xF,
            no_depth_stencil_reject: true,
            no_shader_discard: true,
            single_sample: true,
            full_plane_coverage: true,
            no_partial_load: true,
            is_fullscreen_or_clear: true,
        }
    }

    /// Fail-closed validation: every single safety condition must hold.
    #[inline]
    pub(crate) const fn proves_full_overwrite(&self) -> bool {
        self.full_viewport_scissor
            && !self.blend_enabled
            && self.color_write_mask == 0xF
            && self.no_depth_stencil_reject
            && self.no_shader_discard
            && self.single_sample
            && self.full_plane_coverage
            && self.no_partial_load
            && self.is_fullscreen_or_clear
    }
}

/// Logical RenderGraph pass node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassNode {
    pub id: PassId,
    pub name: String,
    pub kind: PassKind,
    pub reads: Vec<ResourceUsage>,
    pub writes: Vec<ResourceUsage>,
    pub full_overwrite_targets: Vec<FullOverwriteSpec>,
    pub pass_hash: u64,
    pub estimated_gpu_us: u32,
    pub dispatch_count: u32,
    pub allow_async: bool,
    pub has_global_barrier: bool,
}

impl PassNode {
    pub fn new(id: PassId, name: impl Into<String>, kind: PassKind) -> Self {
        let name = name.into();
        let pass_hash = fnv1a_64(name.as_bytes());
        Self {
            id,
            name,
            kind,
            reads: Vec::new(),
            writes: Vec::new(),
            full_overwrite_targets: Vec::new(),
            pass_hash,
            estimated_gpu_us: 100,
            dispatch_count: if kind == PassKind::Compute { 1 } else { 0 },
            allow_async: kind == PassKind::Compute,
            has_global_barrier: false,
        }
    }

    pub(crate) fn clear_for_reuse(&mut self) {
        self.name.clear();
        self.reads.clear();
        self.writes.clear();
        self.full_overwrite_targets.clear();
        if self.reads.capacity() > 256 {
            self.reads.shrink_to(64);
        }
        if self.writes.capacity() > 256 {
            self.writes.shrink_to(64);
        }
        if self.full_overwrite_targets.capacity() > 64 {
            self.full_overwrite_targets.shrink_to(16);
        }
        if self.name.capacity() > 128 {
            self.name.shrink_to(0);
        }
        self.pass_hash = 0;
        self.estimated_gpu_us = 100;
        self.dispatch_count = 0;
        self.allow_async = false;
        self.has_global_barrier = false;
    }

    pub(crate) fn reinit(&mut self, id: PassId, name: &str, kind: PassKind) {
        self.clear_for_reuse();
        self.id = id;
        if !name.is_empty() {
            self.name.push_str(name);
        }
        self.kind = kind;
        self.pass_hash = fnv1a_64(name.as_bytes());
        self.dispatch_count = if kind == PassKind::Compute { 1 } else { 0 };
        self.allow_async = kind == PassKind::Compute;
    }

    /// Resets and reinitializes a recycled [`PassNode`] for insertion via
    /// [`crate::FrameGraph::add_pass`] without freeing `reads`/`writes` allocations.
    #[inline]
    pub fn reinit_for_reuse(&mut self, name: &str, kind: PassKind) {
        self.reinit(PassId(0), name, kind);
    }

    pub(crate) fn is_full_overwrite(&self, resource: ResourceId, required: SubresourceRange) -> bool {
        self.full_overwrite_targets.iter().any(|spec| {
            spec.resource == resource
                && spec.proves_full_overwrite()
                && spec.subresources.covers(required)
        })
    }

    pub(crate) fn touches_resource(&self, resource: ResourceId) -> bool {
        self.reads.iter().any(|r| r.resource == resource)
            || self.writes.iter().any(|w| w.resource == resource)
    }
}

/// FNV-1a 64-bit stable hash used for pass hashes and trace integrity checks.
#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Pure IEEE CRC32 (reversed polynomial `0xEDB8_8320`) for `.bcrg` trace validation.
pub(crate) fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = 0u32.wrapping_sub(crc & 1);
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

/// Enhanced buffer barrier emitted by the RenderGraph solver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferBarrierOp {
    pub resource: ResourceId,
    pub range: ByteRange,
    pub sync_before: u32,
    pub sync_after: u32,
    pub access_before: u32,
    pub access_after: u32,
}

/// Enhanced texture barrier emitted by the RenderGraph solver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureBarrierOp {
    pub resource: ResourceId,
    pub range: SubresourceRange,
    pub sync_before: u32,
    pub sync_after: u32,
    pub access_before: u32,
    pub access_after: u32,
    pub layout_before: ResourceLayout,
    pub layout_after: ResourceLayout,
    pub discard: bool,
    pub is_split_begin: bool,
    pub is_split_end: bool,
}

/// Aliasing barrier transition when a transient heap offset changes owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AliasingBarrierOp {
    pub heap_index: u32,
    pub offset: u64,
    pub size: u64,
    pub evicted_resource: ResourceId,
    pub acquired_resource: ResourceId,
}

/// Enhanced global barrier emitted for null-resource UAV or explicit global sync groups.
/// Clean-room D3D12 Enhanced Barriers rule: never merge across `SYNC_COPY` + `ACCESS_COMMON`
/// (NVIDIA driver quirk) and never fabricate `sync::ALL` drains for ordinary layout transitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlobalBarrierOp {
    pub sync_before: u32,
    pub sync_after: u32,
    pub access_before: u32,
    pub access_after: u32,
}

/// Union of emitted barrier operations executed before or after a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BarrierOp {
    Global(GlobalBarrierOp),
    Buffer(BufferBarrierOp),
    Texture(TextureBarrierOp),
    Aliasing(AliasingBarrierOp),
}

/// Per-segment first/final touch summary feeding [`crate::bridge::solve_segment_bridges`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SegmentResourceTouch {
    pub resource: ResourceId,
    pub kind: ResourceKind,
    pub range: SubresourceRange,
    pub byte_range: ByteRange,
    pub sync: u32,
    pub access: u32,
    pub layout: ResourceLayout,
    pub is_write: bool,
    pub discard: bool,
}

/// Segment boundary header (`~64 B` conceptually) summarizing first and final
/// subresource touches of a recorded worker command-list segment.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SegmentBoundary {
    pub segment_id: u32,
    pub kind: PassKind,
    pub has_global_barrier: bool,
    pub global_barrier: Option<GlobalBarrierOp>,
    pub has_aliasing_barrier: bool,
    pub first_touches: Vec<SegmentResourceTouch>,
    pub final_touches: Vec<SegmentResourceTouch>,
}

impl SegmentBoundary {
    #[inline]
    pub fn clear_for_reuse(&mut self) {
        self.segment_id = 0;
        self.kind = PassKind::Graphics;
        self.has_global_barrier = false;
        self.global_barrier = None;
        self.has_aliasing_barrier = false;
        self.first_touches.clear();
        self.final_touches.clear();
        if self.first_touches.capacity() > 512 {
            self.first_touches.shrink_to(128);
        }
        if self.final_touches.capacity() > 512 {
            self.final_touches.shrink_to(128);
        }
    }
}

/// Minimal 1..4 barrier bridge command list descriptor spliced between
/// `[Seg_K, Bridge_K, Seg_{K+1}]` strictly where cross-segment layout mismatches,
/// pending hazards, `SYNC_SPLIT` end-halves, aliasing invalidations, or global
/// barrier boundaries require synchronization (`NS3-3.2`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BoundaryBridgePlan {
    pub after_segment: usize,
    pub before_segment: usize,
    pub globals: Vec<GlobalBarrierOp>,
    pub aliasing: Vec<AliasingBarrierOp>,
    pub buffers: Vec<BufferBarrierOp>,
    pub textures: Vec<TextureBarrierOp>,
    pub split_end_count: usize,
}

impl BoundaryBridgePlan {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.globals.is_empty()
            && self.aliasing.is_empty()
            && self.buffers.is_empty()
            && self.textures.is_empty()
    }

    #[inline]
    pub fn barrier_count(&self) -> usize {
        self.globals.len() + self.aliasing.len() + self.buffers.len() + self.textures.len()
    }

    /// True iff any barrier in this bridge carries a broad `sync::ALL` drain.
    #[inline]
    pub fn has_sync_all_drain(&self) -> bool {
        self.globals
            .iter()
            .any(|g| (g.sync_before & sync::ALL) != 0 || (g.sync_after & sync::ALL) != 0)
            || self
                .buffers
                .iter()
                .any(|b| (b.sync_before & sync::ALL) != 0 || (b.sync_after & sync::ALL) != 0)
            || self
                .textures
                .iter()
                .any(|t| (t.sync_before & sync::ALL) != 0 || (t.sync_after & sync::ALL) != 0)
    }
}

/// Cross-queue fence edge connecting `DIRECT` and `COMPUTE` queues.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FenceOp {
    pub fence_id: u32,
    pub signal_queue: PassKind,
    pub wait_queue: PassKind,
    pub is_signal: bool,
}

/// Contiguous window of graphics-independent compute passes scheduled on `COMPUTE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AsyncComputeWindow {
    pub window_id: u32,
    pub fork_fence_id: u32,
    pub join_fence_id: u32,
    /// First and last scheduled positions (inclusive).
    pub first_slot: usize,
    pub last_slot: usize,
    /// First and last overlapped graphics slots (inclusive), if any.
    pub overlap_start: usize,
    pub overlap_end: usize,
    pub dispatch_count: u32,
    pub estimated_gpu_us: u32,
}

/// Assigned heap interval for a transient resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AliasPlacement {
    pub resource: ResourceId,
    pub heap_index: u32,
    pub offset: u64,
    pub size: u64,
    pub alignment: u64,
    pub first_slot: usize,
    pub last_slot: usize,
    pub effective_first_slot: usize,
    pub effective_last_slot: usize,
    pub excluded_reason: ExclusionReason,
}

/// One pass inside the final compiled schedule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScheduledPass {
    pub slot: usize,
    pub pass_id: PassId,
    pub name: String,
    pub kind: PassKind,
    pub queue: PassKind,
    pub async_window: Option<u32>,
    pub pre_barriers: Vec<BarrierOp>,
    pub post_barriers: Vec<BarrierOp>,
    pub pre_fences: Vec<FenceOp>,
    pub post_fences: Vec<FenceOp>,
    /// Transient resources that require an explicit discard/zero clear before this pass.
    pub clears_required: Vec<ResourceId>,
    /// Transient resources whose alias-activation clear was elided via proven full overwrite.
    pub clears_elided: Vec<ResourceId>,
}
