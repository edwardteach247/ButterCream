//! `V3-6.3`: D3D12 Work Graphs 1.0 (+ Agility 1.620+ Tier 1.1 Mesh Nodes) runtime.
//!
//! Unifies GPU-driven command/geometry preparation into a single executable
//! `ID3D12StateObject` (`D3D12_STATE_OBJECT_TYPE_EXECUTABLE`) dispatched via
//! `ID3D12GraphicsCommandList10::SetProgram` + `DispatchGraph`:
//! - **MDEI gather -> Indirect clamp chain** (`MdeiGatherNode` ->
//!   `IndirectClampSplitNode`): compacts per-draw root prefixes + source
//!   indirect args into dense `ExecuteIndirect` command records without per-batch
//!   root-constant churn, optionally chaining a companion clamp record via
//!   `NodeOutput<IndirectClampRecord>` (`MDEI_FLAG_CHAIN_CLAMP`).
//! - **Indirect clamp / split** (`IndirectClampSplitNode`): validates, budgets
//!   (overflow-safe group-level saturating charge), honors
//!   `hostcaps::max_1d_dispatch_size()` for 1D compute dispatches, and optionally
//!   splits indirect dispatch records or expands `TOPO(19)` rect-list draws.
//! - **Compute -> Mesh culling bridge** (`CullMeshBridgeNode` + Tier 1.1
//!   `MeshNodeSpec` `GENERIC_PROGRAM` descriptor): compacts surviving meshlet
//!   counts into bounded 1D mesh launch args (and enables direct GPU mesh-node
//!   subobjects strictly when `WorkGraphsTier >= 11`).
//! - **RT input preparation chain** (`RtPrepEntryNode` -> `RtDecodeNode` /
//!   `RtPositionsNode` -> `RtTrianglesNode`): thread-launch fan-out entry node
//!   spawning batched format-53 index decode, format-16 quantised position decode
//!   (32 B header + 24-24-16 + swizzle), and 12-format triangle position-pool
//!   writes via `NodeOutput<RtBatchRecord>` edges (while keeping every node a
//!   program entrypoint for single-stage dispatch).
//!
//! Strictly gated on `hostcaps::work_graphs_tier() >= 1` and controlled by
//! `LARP_WORK_GRAPHS=auto|on|off` (default `off` until validated on real
//! Blackwell RTX 5060/5090 hardware; pass `auto` for Blackwell SM 6.9+ or `on`
//! for any GPU with `WorkGraphsTier >= 1`, with graceful fail-closed fallback
//! to standard `ExecuteIndirect` / `indirect::Clamp` / `rt::megakernel`
//! everywhere else).

use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use windows::Win32::Foundation::{CloseHandle, E_FAIL, HANDLE};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{Interface, PCWSTR};

use super::HostList;

/// Program name registered in `D3D12_WORK_GRAPH_DESC` and queried via
/// `ID3D12StateObjectProperties1::GetProgramIdentifier`.
pub(crate) const PROGRAM_NAME: &str = "LarpUnifiedWorkGraph";

/// Agility SDK 1.620+ SM 6.9 minimum shader model for `LARP_WORK_GRAPHS=auto` on Blackwell.
pub(crate) const AUTO_MIN_SHADER_MODEL: i32 = 0x69;

/// Maximum per-lane Work Graph backing memory requested when `MaxSizeInBytes` is
/// huge (still honoring `MinSizeInBytes` whenever `MinSizeInBytes` is larger).
pub(crate) const BACKING_SOFT_CAP_BYTES: u64 = 16 << 20;

/// Maximum records packed into a single `NODE_CPU_INPUT` / `MULTI_NODE_CPU_INPUT` call.
const MAX_INLINE_RECORDS: usize = 32;

/// Parsed `LARP_WORK_GRAPHS` mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Auto,
    On,
    Off,
}

/// Logical nodes inside [`PROGRAM_NAME`].
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum NodeKind {
    MdeiGather = 0,
    IndirectClampSplit = 1,
    CullMeshBridge = 2,
    RtDecode = 3,
    RtPositions = 4,
    RtTriangles = 5,
    RtPrepEntry = 6,
}

pub(crate) const NODE_COUNT: usize = NodeKind::ALL.len();

impl NodeKind {
    pub(crate) const ALL: [Self; 7] = [
        Self::MdeiGather,
        Self::IndirectClampSplit,
        Self::CullMeshBridge,
        Self::RtDecode,
        Self::RtPositions,
        Self::RtTriangles,
        Self::RtPrepEntry,
    ];

    pub(crate) const fn export_name(self) -> &'static str {
        match self {
            Self::MdeiGather => "MdeiGatherNode",
            Self::IndirectClampSplit => "IndirectClampSplitNode",
            Self::CullMeshBridge => "CullMeshBridgeNode",
            Self::RtDecode => "RtDecodeNode",
            Self::RtPositions => "RtPositionsNode",
            Self::RtTriangles => "RtTrianglesNode",
            Self::RtPrepEntry => "RtPrepEntryNode",
        }
    }

    pub(crate) const fn expected_record_bytes(self) -> u32 {
        match self {
            Self::MdeiGather => size_of::<MdeiGatherRecord>() as u32,
            Self::IndirectClampSplit => size_of::<IndirectClampRecord>() as u32,
            Self::CullMeshBridge => size_of::<CullMeshRecord>() as u32,
            Self::RtDecode | Self::RtPositions | Self::RtTriangles => size_of::<RtBatchRecord>() as u32,
            Self::RtPrepEntry => size_of::<RtPrepEntryRecord>() as u32,
        }
    }
}

/// Queue lane owning an independent Work Graph backing memory buffer so
/// concurrent `GRAPHICS` and `COMPUTE` (`rt::buildq`) dispatches never alias.
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QueueLane {
    Graphics = 0,
    Compute = 1,
}

impl QueueLane {
    #[inline]
    pub(crate) const fn from_compute(is_compute: bool) -> Self {
        if is_compute {
            Self::Compute
        } else {
            Self::Graphics
        }
    }
}

/// Flag bits on [`MdeiGatherRecord::flags`].
/// When set, `MdeiGatherNode` group 0 reads a 12-dword [`IndirectClampRecord`]
/// from `g_src1` at `clamp_record_off_dw * 4` and emits it to `IndirectClampSplitNode`.
pub(crate) const MDEI_FLAG_CHAIN_CLAMP: u32 = 1 << 0;

/// Input record for `MdeiGatherNode` (32 bytes, `SV_DispatchGrid` at offset 0).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MdeiGatherRecord {
    pub dispatch_grid: [u32; 3],
    pub job_count: u32,
    pub jobs_offset_dw: u32,
    pub flags: u32,
    pub clamp_record_off_dw: u32,
    pub _pad: u32,
}

impl MdeiGatherRecord {
    /// Attaches a chained `IndirectClampSplitNode` record stored at
    /// `clamp_record_off_dw` inside the `g_src1` upload buffer.
    #[inline]
    pub(crate) const fn with_chained_clamp(mut self, clamp_record_off_dw: u32) -> Self {
        self.flags |= MDEI_FLAG_CHAIN_CLAMP;
        self.clamp_record_off_dw = clamp_record_off_dw;
        self
    }
}

/// Companion `IndirectClampSplitNode` payload chained directly from `MdeiGatherNode`
/// inside a single `DispatchGraph` via [`MDEI_FLAG_CHAIN_CLAMP`] (`V5-B3`).
///
/// The caller packs `clamp.to_dwords()` at 16-byte-aligned dword offset
/// `clamp_record_off_dw` inside `batch.upload_buf` (`g_src1`) via
/// [`crate::indirect::mdei_pack_chained_clamp`], ensures `clamp` reads `batch.src_buf`
/// (`g_src0`) and writes a disjoint region at offset 0 of `batch.dst_buf` (`g_dst0`),
/// and provides a 4-byte-aligned `budget_gpu` (`g_dst1`) whenever
/// [`crate::indirect::clamp_uses_budget`] is true.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MdeiChainedClampSpec {
    pub clamp_record_off_dw: u32,
    pub clamp: IndirectClampRecord,
    pub budget_gpu: u64,
}

/// Builds and validates a [`MdeiGatherRecord`], optionally chaining a companion
/// `IndirectClampSplitNode` dispatch via [`MDEI_FLAG_CHAIN_CLAMP`].
pub(crate) fn build_mdei_gather_record(
    job_count: u32,
    jobs_offset_dw: u32,
    chained: Option<&MdeiChainedClampSpec>,
) -> Option<MdeiGatherRecord> {
    if job_count == 0 {
        return None;
    }
    let groups_x = job_count.div_ceil(64);
    if groups_x > crate::indirect::PART {
        return None;
    }
    let mut rec = MdeiGatherRecord {
        dispatch_grid: [groups_x, 1, 1],
        job_count,
        jobs_offset_dw,
        flags: 0,
        clamp_record_off_dw: 0,
        _pad: 0,
    };
    if let Some(ch) = chained {
        let clamp = ch.clamp;
        if clamp.records == 0 {
            return None;
        }
        let clamp_groups = clamp.dispatch_grid[0];
        if clamp_groups == 0 || clamp_groups > crate::indirect::PART {
            return None;
        }
        if clamp.records.div_ceil(64) > crate::indirect::PART {
            return None;
        }
        // `g_src1` holds the MDEI upload buffer, so a chained clamp cannot bind a
        // separate count buffer (bit 0) or run diagnostic checks (bit 3).
        if (clamp.has_count & 1) != 0 || !crate::indirect::workgraph_clamp_eligible(clamp.has_count) {
            return None;
        }
        if !ch.clamp_record_off_dw.is_multiple_of(4) {
            return None;
        }
        // Ensure `clamp_record_off_dw * 4 + 48` fits in u32 for `g_src1.Load4(cb + 32)`.
        ch.clamp_record_off_dw.checked_mul(4)?.checked_add(48)?;
        if crate::indirect::clamp_uses_budget(clamp.has_count)
            && (ch.budget_gpu == 0 || !ch.budget_gpu.is_multiple_of(4))
        {
            return None;
        }
        if ch.budget_gpu != 0 && !ch.budget_gpu.is_multiple_of(4) {
            return None;
        }
        rec = rec.with_chained_clamp(ch.clamp_record_off_dw);
    }
    Some(rec)
}

const _: () = {
    assert!(size_of::<MdeiGatherRecord>() == 32);
    assert!(std::mem::offset_of!(MdeiGatherRecord, dispatch_grid) == 0);
    assert!(std::mem::offset_of!(MdeiGatherRecord, job_count) == 12);
    assert!(std::mem::offset_of!(MdeiGatherRecord, jobs_offset_dw) == 16);
    assert!(std::mem::offset_of!(MdeiGatherRecord, flags) == 20);
    assert!(std::mem::offset_of!(MdeiGatherRecord, clamp_record_off_dw) == 24);
    assert!(std::mem::offset_of!(MdeiGatherRecord, _pad) == 28);
};

/// Input record for `IndirectClampSplitNode` (48 bytes, `SV_DispatchGrid` at offset 0).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct IndirectClampRecord {
    pub dispatch_grid: [u32; 3],
    pub kind: u32,
    pub stride: u32,
    pub records: u32,
    pub args_offset: u32,
    pub has_count: u32,
    pub count_offset: u32,
    pub max_mesh_1d: u32,
    pub budget_limit: u32,
    pub max_1d_dispatch_x: u32,
}

const _: () = {
    assert!(size_of::<IndirectClampRecord>() == 48);
    assert!(std::mem::offset_of!(IndirectClampRecord, dispatch_grid) == 0);
    assert!(std::mem::offset_of!(IndirectClampRecord, kind) == 12);
    assert!(std::mem::offset_of!(IndirectClampRecord, stride) == 16);
    assert!(std::mem::offset_of!(IndirectClampRecord, records) == 20);
    assert!(std::mem::offset_of!(IndirectClampRecord, args_offset) == 24);
    assert!(std::mem::offset_of!(IndirectClampRecord, has_count) == 28);
    assert!(std::mem::offset_of!(IndirectClampRecord, count_offset) == 32);
    assert!(std::mem::offset_of!(IndirectClampRecord, max_mesh_1d) == 36);
    assert!(std::mem::offset_of!(IndirectClampRecord, budget_limit) == 40);
    assert!(std::mem::offset_of!(IndirectClampRecord, max_1d_dispatch_x) == 44);
};

impl IndirectClampRecord {
    /// Builds a validated [`IndirectClampRecord`], clamping both 1D limits to at
    /// least `crate::indirect::PART` (65,535).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) const fn new(
        kind: u32,
        stride: u32,
        records: u32,
        args_offset: u32,
        has_count: u32,
        count_offset: u32,
        max_mesh_1d: u32,
        max_1d_dispatch_x: u32,
    ) -> Self {
        let part = crate::indirect::PART;
        let groups_x = records.div_ceil(64);
        Self {
            dispatch_grid: [if groups_x == 0 { 1 } else { groups_x }, 1, 1],
            kind,
            stride,
            records,
            args_offset,
            has_count,
            count_offset,
            max_mesh_1d: if max_mesh_1d < part { part } else { max_mesh_1d },
            budget_limit: 1u32 << 29,
            max_1d_dispatch_x: if max_1d_dispatch_x < part {
                part
            } else {
                max_1d_dispatch_x
            },
        }
    }

    /// Packs this record into 12 dwords matching `MdeiGatherNode`'s `Load4`
    /// unpacking when chaining into `IndirectClampSplitNode`.
    #[allow(dead_code)]
    #[inline]
    pub(crate) const fn to_dwords(self) -> [u32; 12] {
        [
            self.dispatch_grid[0],
            self.dispatch_grid[1],
            self.dispatch_grid[2],
            self.kind,
            self.stride,
            self.records,
            self.args_offset,
            self.has_count,
            self.count_offset,
            self.max_mesh_1d,
            self.budget_limit,
            self.max_1d_dispatch_x,
        ]
    }
}

/// Input record for `CullMeshBridgeNode` (32 bytes, `SV_DispatchGrid` at offset 0).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CullMeshRecord {
    pub dispatch_grid: [u32; 3],
    pub meshlet_count: u32,
    pub max_mesh_1d: u32,
    pub dst_offset_dw: u32,
    pub src_offset_dw: u32,
    pub flags: u32,
}

const _: () = {
    assert!(size_of::<CullMeshRecord>() == 32);
    assert!(std::mem::offset_of!(CullMeshRecord, dispatch_grid) == 0);
    assert!(std::mem::offset_of!(CullMeshRecord, meshlet_count) == 12);
};

/// Flag bits on [`CullMeshRecord::flags`] / [`CullMeshProducerRecord::flags`].
pub(crate) const CULL_FLAG_READ_GPU_COUNT: u32 = 1 << 0;
pub(crate) const CULL_FLAG_MESH_NODE_HANDOFF: u32 = 1 << 1;
pub(crate) const CULL_MESH_FLAG_WRITE_ARGS: u32 = 1 << 2;
pub(crate) const CULL_MESH_FLAG_HAS_VIEWPROJ: u32 = 1 << 3;
// Reserved Tier 1.1 cull ABI bits matching `CM_FLAG_FRUSTUM_CULL` / `CM_FLAG_DISTANCE_CULL`
// in `TIER_1_1_MESH_NODE_HLSL`.
#[allow(dead_code)]
pub(crate) const CULL_MESH_FLAG_FRUSTUM_CULL: u32 = 1 << 4;
#[allow(dead_code)]
pub(crate) const CULL_MESH_FLAG_DISTANCE_CULL: u32 = 1 << 5;

/// Export name of the Tier 1.1 broadcasting producer node feeding `CullMeshDraw`.
pub(crate) const CULL_MESH_PRODUCER_NODE: &str = "CullMeshProducerNode";

/// Input record for Tier 1.1 `CullMeshProducerNode` (48 bytes, `SV_DispatchGrid` at offset 0).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CullMeshProducerRecord {
    pub dispatch_grid: [u32; 3],
    pub meshlet_count: u32,
    pub max_mesh_1d: u32,
    pub src_offset_dw: u32,
    pub dst_offset_dw: u32,
    pub meshlet_table_off_dw: u32,
    pub vertex_stride_bytes: u32,
    pub flags: u32,
    pub color_packed: u32,
    pub meshlet_offset: u32,
}

/// Internal `NodeOutput` record forwarded from `CullMeshProducerNode` to the
/// Tier 1.1 Mesh Node `CullMeshDraw` (48 bytes, `SV_DispatchGrid` at offset 0).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CullMeshDrawRecord {
    pub dispatch_grid: [u32; 3],
    pub meshlet_count: u32,
    pub meshlet_table_off_dw: u32,
    pub vertex_stride_bytes: u32,
    pub flags: u32,
    pub color_packed: u32,
    pub meshlet_offset: u32,
    pub _pad: [u32; 3],
}

const _: () = {
    assert!(size_of::<CullMeshProducerRecord>() == 48);
    assert!(std::mem::offset_of!(CullMeshProducerRecord, dispatch_grid) == 0);
    assert!(std::mem::offset_of!(CullMeshProducerRecord, meshlet_count) == 12);
    assert!(std::mem::offset_of!(CullMeshProducerRecord, max_mesh_1d) == 16);
    assert!(std::mem::offset_of!(CullMeshProducerRecord, src_offset_dw) == 20);
    assert!(std::mem::offset_of!(CullMeshProducerRecord, dst_offset_dw) == 24);
    assert!(std::mem::offset_of!(CullMeshProducerRecord, meshlet_table_off_dw) == 28);
    assert!(std::mem::offset_of!(CullMeshProducerRecord, vertex_stride_bytes) == 32);
    assert!(std::mem::offset_of!(CullMeshProducerRecord, flags) == 36);
    assert!(std::mem::offset_of!(CullMeshProducerRecord, color_packed) == 40);
    assert!(std::mem::offset_of!(CullMeshProducerRecord, meshlet_offset) == 44);

    assert!(size_of::<CullMeshDrawRecord>() == 48);
    assert!(std::mem::offset_of!(CullMeshDrawRecord, dispatch_grid) == 0);
    assert!(std::mem::offset_of!(CullMeshDrawRecord, meshlet_count) == 12);
    assert!(std::mem::offset_of!(CullMeshDrawRecord, meshlet_table_off_dw) == 16);
    assert!(std::mem::offset_of!(CullMeshDrawRecord, vertex_stride_bytes) == 20);
    assert!(std::mem::offset_of!(CullMeshDrawRecord, flags) == 24);
    assert!(std::mem::offset_of!(CullMeshDrawRecord, color_packed) == 28);
    assert!(std::mem::offset_of!(CullMeshDrawRecord, meshlet_offset) == 32);
};

/// Parameters for dispatching the Tier 1.1 `CullMeshProducerNode -> CullMeshDraw`
/// graphics Work Graph (`DIRECT` queue only).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CullMeshDrawDispatch {
    pub meshlet_count: u32,
    /// `t0`: optional surviving count (at `src_offset_dw`) + `CullMeshletHeader` array
    /// (`uint4(vert_offset_dw, vert_count, prim_offset_dw, prim_count)`) at `meshlet_table_off_dw`.
    pub src_count_table_gpu: u64,
    /// `t1`: mesh vertex buffer (`float3` position at offset 0 of each vertex).
    pub vertices_gpu: u64,
    /// `t2`: triangle index buffer (`uint3` triples per triangle).
    pub indices_gpu: u64,
    /// `t3`: optional 4x4 row-major view-projection matrix (`0` = identity).
    pub viewproj_gpu: u64,
    /// `u0`: optional indirect mesh-args fallback destination (`0` = omit).
    pub dst_args_gpu: u64,
    pub src_offset_dw: u32,
    pub dst_offset_dw: u32,
    pub meshlet_table_off_dw: u32,
    pub vertex_stride_bytes: u32,
    pub color_packed: u32,
    pub meshlet_offset: u32,
    pub read_gpu_count: bool,
    pub write_args_fallback: bool,
}

/// Validates and builds a [`CullMeshProducerRecord`] for [`dispatch_cull_mesh_draw`].
pub(crate) fn build_cull_mesh_producer_record(
    spec: &CullMeshDrawDispatch,
    max_mesh_1d: u32,
) -> Option<CullMeshProducerRecord> {
    if spec.src_count_table_gpu == 0 || spec.vertices_gpu == 0 || spec.indices_gpu == 0 {
        return None;
    }
    if !spec.src_count_table_gpu.is_multiple_of(4)
        || !spec.vertices_gpu.is_multiple_of(4)
        || !spec.indices_gpu.is_multiple_of(4)
    {
        return None;
    }
    if spec.viewproj_gpu != 0 && !spec.viewproj_gpu.is_multiple_of(4) {
        return None;
    }
    if spec.write_args_fallback && (spec.dst_args_gpu == 0 || !spec.dst_args_gpu.is_multiple_of(4)) {
        return None;
    }
    if spec.vertex_stride_bytes < 12 || !spec.vertex_stride_bytes.is_multiple_of(4) {
        return None;
    }
    if spec.src_offset_dw > 0x3FFF_FFFF || spec.dst_offset_dw > 0x3FFF_FFFD {
        return None;
    }
    if spec.meshlet_table_off_dw > 0x3FFF_FFFB {
        return None;
    }
    if !spec.read_gpu_count && spec.meshlet_count > crate::indirect::PART {
        return None;
    }
    let mut flags = CULL_FLAG_MESH_NODE_HANDOFF;
    if spec.read_gpu_count {
        flags |= CULL_FLAG_READ_GPU_COUNT;
    }
    if spec.write_args_fallback {
        flags |= CULL_MESH_FLAG_WRITE_ARGS;
    }
    if spec.viewproj_gpu != 0 {
        flags |= CULL_MESH_FLAG_HAS_VIEWPROJ;
    }
    Some(CullMeshProducerRecord {
        dispatch_grid: [1, 1, 1],
        meshlet_count: spec.meshlet_count,
        max_mesh_1d: max_mesh_1d.max(crate::indirect::PART),
        src_offset_dw: spec.src_offset_dw,
        dst_offset_dw: spec.dst_offset_dw,
        meshlet_table_off_dw: spec.meshlet_table_off_dw,
        vertex_stride_bytes: spec.vertex_stride_bytes,
        flags,
        color_packed: spec.color_packed,
        meshlet_offset: spec.meshlet_offset,
    })
}

/// Flag bits on [`RtBatchRecord::flags`].
/// When set on a single-group `RtDecodeNode` or `RtPositionsNode` dispatch,
/// group 0 executes `Barrier(UAV_MEMORY, DEVICE_SCOPE | GROUP_SYNC)` and emits
/// a chained 32-byte `RtBatchRecord` read from `g_src0` at `chain_offset_bytes`
/// to `RtTrianglesNode` (caller must guarantee `g_src1..g_src3` are readable and
/// do not alias `g_dst0`).
pub(crate) const RT_BATCH_FLAG_CHAIN_TRIANGLES: u32 = 1 << 0;

/// Flag bits on [`RtPrepEntryRecord::flags`].
pub(crate) const RT_PREP_FLAG_DECODE: u32 = 1 << 0;
pub(crate) const RT_PREP_FLAG_POSITIONS: u32 = 1 << 1;
#[allow(dead_code)]
pub(crate) const RT_PREP_FLAG_TRIANGLES: u32 = 1 << 2;

/// Input record for `RtDecodeNode`, `RtPositionsNode`, and `RtTrianglesNode`
/// (32 bytes, `SV_DispatchGrid` at offset 0).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RtBatchRecord {
    pub dispatch_grid: [u32; 3],
    pub item_count: u32,
    pub item_offset_bytes: u32,
    pub kind: u32,
    pub flags: u32,
    pub chain_offset_bytes: u32,
}

impl RtBatchRecord {
    /// Packs this 32-byte record into 8 dwords matching `wg_load_chained_batch`
    /// (`g_src0.Load4(byte_off)` + `Load4(byte_off + 16)`).
    #[allow(dead_code)]
    #[inline]
    pub(crate) const fn to_dwords(self) -> [u32; 8] {
        [
            self.dispatch_grid[0],
            self.dispatch_grid[1],
            self.dispatch_grid[2],
            self.item_count,
            self.item_offset_bytes,
            self.kind,
            self.flags,
            self.chain_offset_bytes,
        ]
    }

    /// Builds an `RtTrianglesNode` batch record (`kind = 2`).
    #[allow(dead_code)]
    #[inline]
    pub(crate) const fn for_triangles(
        total_groups: u32,
        item_count: u32,
        item_offset_bytes: u32,
    ) -> Self {
        Self {
            dispatch_grid: [if total_groups == 0 { 1 } else { total_groups }, 1, 1],
            item_count,
            item_offset_bytes,
            kind: 2,
            flags: 0,
            chain_offset_bytes: 0,
        }
    }

    /// Marks this single-group `RtDecodeNode` or `RtPositionsNode` record to chain
    /// directly into `RtTrianglesNode` via [`RT_BATCH_FLAG_CHAIN_TRIANGLES`].
    #[allow(dead_code)]
    #[inline]
    pub(crate) const fn with_chained_triangles(mut self, chain_offset_bytes: u32) -> Self {
        self.flags |= RT_BATCH_FLAG_CHAIN_TRIANGLES;
        self.chain_offset_bytes = chain_offset_bytes;
        self
    }
}

const _: () = {
    assert!(size_of::<RtBatchRecord>() == 32);
    assert!(std::mem::offset_of!(RtBatchRecord, dispatch_grid) == 0);
    assert!(std::mem::offset_of!(RtBatchRecord, item_count) == 12);
    assert!(std::mem::offset_of!(RtBatchRecord, item_offset_bytes) == 16);
    assert!(std::mem::offset_of!(RtBatchRecord, kind) == 20);
    assert!(std::mem::offset_of!(RtBatchRecord, flags) == 24);
    assert!(std::mem::offset_of!(RtBatchRecord, chain_offset_bytes) == 28);
};

/// Plain (non-semantic) 32-byte RT stage descriptor embedded inside
/// [`RtPrepEntryRecord`] and forwarded to `RtDecodeNode`, `RtPositionsNode`, or
/// `RtTrianglesNode` via `NodeOutput<RtBatchRecord>`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RtStageDesc {
    pub dispatch_grid: [u32; 3],
    pub item_count: u32,
    pub item_offset_bytes: u32,
    pub kind: u32,
    pub flags: u32,
    pub chain_offset_bytes: u32,
}

impl RtStageDesc {
    #[inline]
    pub(crate) const fn from_io(batch: RtIoDispatch, kind: u32) -> Self {
        let groups = if batch.total_groups == 0 {
            1
        } else {
            batch.total_groups
        };
        Self {
            dispatch_grid: [groups, 1, 1],
            item_count: batch.item_count,
            item_offset_bytes: batch.item_offset_bytes,
            kind,
            flags: 0,
            chain_offset_bytes: 0,
        }
    }
}

const _: () = {
    assert!(size_of::<RtStageDesc>() == 32);
    assert!(std::mem::offset_of!(RtStageDesc, dispatch_grid) == 0);
    assert!(std::mem::offset_of!(RtStageDesc, item_count) == 12);
    assert!(std::mem::offset_of!(RtStageDesc, item_offset_bytes) == 16);
    assert!(std::mem::offset_of!(RtStageDesc, kind) == 20);
    assert!(std::mem::offset_of!(RtStageDesc, flags) == 24);
    assert!(std::mem::offset_of!(RtStageDesc, chain_offset_bytes) == 28);
};

/// Input record for `RtPrepEntryNode` (112 bytes, thread-launch fan-out).
/// All-zero default executes as a zero-memory no-op for backing-slot priming.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RtPrepEntryRecord {
    pub flags: u32,
    pub _pad: [u32; 3],
    pub decode: RtStageDesc,
    pub positions: RtStageDesc,
    pub triangles: RtStageDesc,
}

impl RtPrepEntryRecord {
    /// Builds a fan-out record spawning `RtDecodeNode` and `RtPositionsNode`
    /// together from a matched `(items_va, src_base, dst_base)` pair.
    #[inline]
    pub(crate) const fn for_io_pair(decode: RtIoDispatch, positions: RtIoDispatch) -> Self {
        let mut flags = 0u32;
        if decode.item_count > 0 {
            flags |= RT_PREP_FLAG_DECODE;
        }
        if positions.item_count > 0 {
            flags |= RT_PREP_FLAG_POSITIONS;
        }
        Self {
            flags,
            _pad: [0; 3],
            decode: RtStageDesc::from_io(decode, 0),
            positions: RtStageDesc::from_io(positions, 1),
            triangles: RtStageDesc {
                dispatch_grid: [0; 3],
                item_count: 0,
                item_offset_bytes: 0,
                kind: 2,
                flags: 0,
                chain_offset_bytes: 0,
            },
        }
    }
}

const _: () = {
    assert!(size_of::<RtPrepEntryRecord>() == 112);
    assert!(std::mem::offset_of!(RtPrepEntryRecord, flags) == 0);
    assert!(std::mem::offset_of!(RtPrepEntryRecord, decode) == 16);
    assert!(std::mem::offset_of!(RtPrepEntryRecord, positions) == 48);
    assert!(std::mem::offset_of!(RtPrepEntryRecord, triangles) == 80);
};

/// Descriptor for an Agility 1.620+ Work Graphs Tier 1.1 (`>= 11`) GenericProgram
/// Mesh Node paired with [`CullMeshBridgeNode`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MeshNodeSpec {
    pub program_name: String,
    pub mesh_export: String,
    pub pixel_export: Option<String>,
}

impl MeshNodeSpec {
    /// Canonical Tier 1.1 Generic Program Mesh Node paired with `CullMeshBridgeNode`.
    pub(crate) fn cull_mesh_node() -> Self {
        Self {
            program_name: "CullMeshDraw".to_owned(),
            mesh_export: "CullMeshDrawMesh".to_owned(),
            pixel_export: Some("CullMeshDrawPixel".to_owned()),
        }
    }

    /// Returns `true` iff `program_name` and `mesh_export` are non-empty and
    /// any optional `pixel_export` is also non-empty.
    #[inline]
    pub(crate) fn is_valid(&self) -> bool {
        !self.program_name.is_empty()
            && !self.mesh_export.is_empty()
            && self.pixel_export.as_deref().is_none_or(|p| !p.is_empty())
    }

    /// Returns the ordered DXIL shader export names attached to this `GENERIC_PROGRAM`.
    pub(crate) fn export_names(&self) -> Vec<&str> {
        let mut out = Vec::with_capacity(1 + usize::from(self.pixel_export.is_some()));
        out.push(self.mesh_export.as_str());
        if let Some(ref ps) = self.pixel_export {
            out.push(ps.as_str());
        }
        out
    }
}

/// Offline-verifiable descriptor blueprint for assembling the executable
/// `ID3D12StateObject` (`D3D12_STATE_OBJECT_TYPE_EXECUTABLE`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StateObjectBlueprint {
    pub program_name: String,
    pub work_graphs_tier: i32,
    pub include_all_nodes: bool,
    pub entrypoints: Vec<NodeKind>,
    pub mesh_nodes: Vec<MeshNodeSpec>,
}

impl StateObjectBlueprint {
    /// Builds the canonical unified Work Graph blueprint for a device reporting
    /// `work_graphs_tier` (without automatically attaching mesh nodes).
    pub(crate) fn unified(work_graphs_tier: i32) -> Self {
        Self {
            program_name: PROGRAM_NAME.to_owned(),
            work_graphs_tier,
            include_all_nodes: true,
            entrypoints: NodeKind::ALL.to_vec(),
            mesh_nodes: Vec::new(),
        }
    }

    /// Builds the live runtime blueprint for `work_graphs_tier`:
    /// - Tier 1.0 (`< 11`): compute-only unified graph (zero `GENERIC_PROGRAM` subobjects).
    /// - Tier 1.1 (`>= 11`): attaches [`MeshNodeSpec::cull_mesh_node`] via [`Self::with_mesh_node`].
    pub(crate) fn for_tier(work_graphs_tier: i32) -> Self {
        let bp = Self::unified(work_graphs_tier);
        if mesh_nodes_supported(work_graphs_tier) {
            bp.with_mesh_node(MeshNodeSpec::cull_mesh_node())
        } else {
            bp
        }
    }

    /// Attaches a validated Tier 1.1 Mesh Node (`D3D12_GENERIC_PROGRAM_DESC`)
    /// only when the target device reports `WorkGraphsTier >= 11`
    /// (`WORK_GRAPHS_TIER_1_1`). Invalid specs and Tier 1.0 devices fail closed.
    pub(crate) fn with_mesh_node(mut self, spec: MeshNodeSpec) -> Self {
        if mesh_nodes_supported(self.work_graphs_tier) && spec.is_valid() {
            self.mesh_nodes.push(spec);
        }
        self
    }

    /// Valid Tier 1.1 mesh nodes eligible for emission. Always empty when
    /// `work_graphs_tier < WORK_GRAPHS_TIER_1_1` (even if `mesh_nodes` was
    /// populated directly), guaranteeing Tier 1.0 devices never receive
    /// `D3D12_STATE_SUBOBJECT_TYPE_GENERIC_PROGRAM`.
    pub(crate) fn effective_mesh_nodes(&self) -> Vec<&MeshNodeSpec> {
        if !mesh_nodes_supported(self.work_graphs_tier) {
            return Vec::new();
        }
        self.mesh_nodes.iter().filter(|s| s.is_valid()).collect()
    }

    /// Number of `D3D12_STATE_SUBOBJECT` records emitted by [`Self::subobject_types`].
    #[allow(dead_code)]
    pub(crate) fn subobject_count(&self) -> usize {
        // DXIL_LIBRARY + GLOBAL_ROOT_SIGNATURE + N * GENERIC_PROGRAM + WORK_GRAPH
        3 + self.effective_mesh_nodes().len()
    }

    /// Ordered `D3D12_STATE_SUBOBJECT_TYPE` summary for the high-level blueprint.
    #[allow(dead_code)]
    pub(crate) fn subobject_types(&self) -> Vec<D3D12_STATE_SUBOBJECT_TYPE> {
        let mesh_count = self.effective_mesh_nodes().len();
        let mut out = Vec::with_capacity(3 + mesh_count);
        out.push(D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY);
        out.push(D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE);
        for _ in 0..mesh_count {
            out.push(D3D12_STATE_SUBOBJECT_TYPE_GENERIC_PROGRAM);
        }
        out.push(D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH);
        out
    }

    /// Exact ordered `D3D12_STATE_SUBOBJECT_TYPE` sequence emitted to
    /// `CreateStateObject` (including optional extra Tier 1.1 Mesh Node DXIL library
    /// plus `PRIMITIVE_TOPOLOGY` and `RENDER_TARGET_FORMATS` pipeline state subobjects).
    #[cfg(test)]
    pub(crate) fn subobject_types_for_executable(&self, has_extra_dxil: bool) -> Vec<D3D12_STATE_SUBOBJECT_TYPE> {
        let mesh_count = self.effective_mesh_nodes().len();
        let mut out = Vec::with_capacity(
            3 + usize::from(has_extra_dxil) + if mesh_count == 0 { 0 } else { 1 + 2 * mesh_count },
        );
        out.push(D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY);
        if has_extra_dxil {
            out.push(D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY);
        }
        out.push(D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE);
        if mesh_count > 0 {
            out.push(D3D12_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY);
            for _ in 0..mesh_count {
                out.push(D3D12_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS);
            }
            for _ in 0..mesh_count {
                out.push(D3D12_STATE_SUBOBJECT_TYPE_GENERIC_PROGRAM);
            }
        }
        out.push(D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH);
        out
    }
}

/// Parses `LARP_WORK_GRAPHS=auto|on|off` (default `Mode::Off` until validated
/// on real Blackwell RTX 5060/5090 hardware; pass `auto` or `on` explicitly to
/// test).
pub(crate) fn parse_mode(raw: Option<&str>) -> Mode {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("off" | "0" | "false" | "no" | "") | None => Mode::Off,
        Some("on" | "1" | "true" | "yes" | "force") => Mode::On,
        Some("auto") => Mode::Auto,
        Some(other) => {
            tracing::warn!(value = other, "LARP_WORK_GRAPHS: expected auto|on|off; using off");
            Mode::Off
        }
    }
}

/// Active `LARP_WORK_GRAPHS` mode.
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| parse_mode(std::env::var("LARP_WORK_GRAPHS").ok().as_deref()))
}

/// Pure hardware + policy gate for activating Work Graphs 1.0:
/// - Never activates when `wg_tier < 1` (`D3D12_WORK_GRAPHS_TIER_NOT_SUPPORTED == 0`).
/// - `Mode::Off` always returns `false`.
/// - `Mode::On` activates on any GPU with `wg_tier >= 1`.
/// - `Mode::Auto` activates on NVIDIA Blackwell GPUs with SM 6.9+ (`>= 0x69`) and `wg_tier >= 1`.
#[inline]
pub(crate) const fn should_activate(mode: Mode, wg_tier: i32, shader_model: i32, is_blackwell: bool) -> bool {
    if wg_tier < 1 {
        return false;
    }
    match mode {
        Mode::Off => false,
        Mode::On => true,
        Mode::Auto => is_blackwell && shader_model >= AUTO_MIN_SHADER_MODEL,
    }
}

/// Whether Work Graphs 1.1 Mesh Nodes are supported by `wg_tier`.
#[inline]
pub(crate) const fn mesh_nodes_supported(wg_tier: i32) -> bool {
    wg_tier >= crate::hostcaps::WORK_GRAPHS_TIER_1_1
}

/// Returns `true` when `Host.queues[GRAPHICS]` and `Host.queues[COMPUTE]` are
/// two independent concurrent `DIRECT` queues (`LARP_COMPUTE_QUEUE=direct` with
/// `LARP_ONE_QUEUE=0`). Both report `HostList::is_compute_list() == false` and
/// would otherwise alias `backing[QueueLane::Graphics]` concurrently.
#[inline]
pub(crate) const fn queues_alias_direct_lane(compute_queue: bool, one_queue: bool) -> bool {
    !compute_queue && !one_queue
}

/// Enhanced Barrier sync scope for Work Graph backing-memory UAV barriers on `lane`.
/// Compute command lists must strictly use `SYNC_COMPUTE_SHADING` (never `ALL_SHADING`).
#[inline]
pub(crate) const fn backing_sync_for_lane(lane: QueueLane, mesh_nodes_ready: bool) -> D3D12_BARRIER_SYNC {
    match lane {
        QueueLane::Compute => D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        QueueLane::Graphics => {
            if mesh_nodes_ready {
                D3D12_BARRIER_SYNC_ALL_SHADING
            } else {
                D3D12_BARRIER_SYNC_COMPUTE_SHADING
            }
        }
    }
}

/// Computes an aligned Work Graph backing-memory byte size honoring D3D12
/// `D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS` (`MinSizeInBytes`, `MaxSizeInBytes`,
/// `SizeGranularityInBytes`) while capping opportunistic over-allocation at
/// [`BACKING_SOFT_CAP_BYTES`] unless `MinSizeInBytes` requires more.
pub(crate) fn align_backing_size(min_bytes: u64, max_bytes: u64, granularity: u32) -> u64 {
    if min_bytes == 0 && max_bytes == 0 {
        return 0;
    }
    let gran = u64::from(granularity).max(256);
    let upper = max_bytes.max(min_bytes);
    let desired = upper.min(BACKING_SOFT_CAP_BYTES).max(min_bytes);
    let aligned = desired.next_multiple_of(gran);
    if max_bytes >= min_bytes && aligned > max_bytes {
        // Stay within MaxSizeInBytes if rounding would overshoot.
        let floored = (max_bytes / gran) * gran;
        floored.max(min_bytes)
    } else {
        aligned
    }
}

/// Builds a `D3D12_SET_PROGRAM_DESC` targeting Work Graph `program_id` with
/// backing memory `(backing_gpu, backing_size)` and `initialize` flag.
pub(crate) fn build_set_program_desc(
    program_id: D3D12_PROGRAM_IDENTIFIER,
    backing_gpu: u64,
    backing_size: u64,
    initialize: bool,
) -> D3D12_SET_PROGRAM_DESC {
    let flags = if initialize {
        D3D12_SET_WORK_GRAPH_FLAG_INITIALIZE
    } else {
        D3D12_SET_WORK_GRAPH_FLAG_NONE
    };
    D3D12_SET_PROGRAM_DESC {
        Type: D3D12_PROGRAM_TYPE_WORK_GRAPH,
        Anonymous: D3D12_SET_PROGRAM_DESC_0 {
            WorkGraph: D3D12_SET_WORK_GRAPH_DESC {
                ProgramIdentifier: program_id,
                Flags: flags,
                BackingMemory: D3D12_GPU_VIRTUAL_ADDRESS_RANGE {
                    StartAddress: backing_gpu,
                    SizeInBytes: backing_size,
                },
                NodeLocalRootArgumentsTable: D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE::default(),
            },
        },
    }
}

/// Builds a `D3D12_DISPATCH_GRAPH_DESC` (`D3D12_DISPATCH_MODE_NODE_CPU_INPUT`)
/// for a contiguous slice of records `records` aimed at `entrypoint_index`.
pub(crate) fn build_single_node_dispatch<T>(entrypoint_index: u32, records: &[T]) -> D3D12_DISPATCH_GRAPH_DESC {
    D3D12_DISPATCH_GRAPH_DESC {
        Mode: D3D12_DISPATCH_MODE_NODE_CPU_INPUT,
        Anonymous: D3D12_DISPATCH_GRAPH_DESC_0 {
            NodeCPUInput: D3D12_NODE_CPU_INPUT {
                EntrypointIndex: entrypoint_index,
                NumRecords: records.len() as u32,
                pRecords: if records.is_empty() {
                    std::ptr::null()
                } else {
                    records.as_ptr().cast()
                },
                RecordStrideInBytes: size_of::<T>() as u64,
            },
        },
    }
}

/// Builds a `D3D12_DISPATCH_GRAPH_DESC` (`D3D12_DISPATCH_MODE_MULTI_NODE_CPU_INPUT`)
/// co-launching multiple entrypoints in a single GPU graph invocation.
pub(crate) fn build_multi_node_dispatch(inputs: &[D3D12_NODE_CPU_INPUT]) -> D3D12_DISPATCH_GRAPH_DESC {
    D3D12_DISPATCH_GRAPH_DESC {
        Mode: D3D12_DISPATCH_MODE_MULTI_NODE_CPU_INPUT,
        Anonymous: D3D12_DISPATCH_GRAPH_DESC_0 {
            MultiNodeCPUInput: D3D12_MULTI_NODE_CPU_INPUT {
                NumNodeInputs: inputs.len() as u32,
                pNodeInputs: if inputs.is_empty() {
                    std::ptr::null()
                } else {
                    inputs.as_ptr()
                },
                NodeInputStrideInBytes: size_of::<D3D12_NODE_CPU_INPUT>() as u64,
            },
        },
    }
}

// --- Live D3D12 Work Graph runtime state ---

#[derive(Clone, Copy, Debug, Default)]
struct EntrypointInfo {
    index: u32,
    _record_bytes: u32,
    valid: bool,
}

struct OwnedEvent(HANDLE);

impl Drop for OwnedEvent {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            // SAFETY: owns the Win32 event created by `CreateEventW`.
            let _ = unsafe { CloseHandle(self.0) };
        }
    }
}

/// Timeout (ms) when waiting for the one-shot Work Graph backing-memory init fence.
const BACKING_INIT_TIMEOUT_MS: u32 = 5_000;

/// Per-lane Work Graph backing memory with strictly race-free initialization.
///
/// `confirmed_initialized` is monotonic (`false -> true`) and is **never**
/// mutated during command-list recording. It transitions to `true` only via
/// [`BackingSlot::mark_initialized`] after a GPU fence confirms a
/// `D3D12_SET_WORK_GRAPH_FLAG_INITIALIZE` submission has completed.
struct BackingSlot {
    resource: Option<ID3D12Resource>,
    gpu_va: u64,
    size_bytes: u64,
    confirmed_initialized: AtomicBool,
}

impl BackingSlot {
    #[cfg(test)]
    fn empty() -> Self {
        Self::new_unbacked(0)
    }

    fn new_unbacked(size_bytes: u64) -> Self {
        Self {
            resource: None,
            gpu_va: 0,
            size_bytes,
            confirmed_initialized: AtomicBool::new(size_bytes == 0),
        }
    }

    fn allocate(device: &ID3D12Device, size_bytes: u64) -> windows::core::Result<Self> {
        if size_bytes == 0 {
            return Ok(Self::new_unbacked(0));
        }
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size_bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut res: Option<ID3D12Resource> = None;
        // Allocate zeroed (`D3D12_HEAP_FLAG_NONE`, never `CREATE_NOT_ZEROED`) and still
        // execute `D3D12_SET_WORK_GRAPH_FLAG_INITIALIZE` because driver metadata is opaque.
        // SAFETY: valid default-heap UAV buffer descriptor for Work Graph backing memory.
        unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut res,
            )?;
        }
        let resource = res.ok_or_else(windows::core::Error::empty)?;
        // SAFETY: live D3D12 buffer resource.
        let gpu_va = unsafe { resource.GetGPUVirtualAddress() };
        Ok(Self {
            resource: Some(resource),
            gpu_va,
            size_bytes,
            confirmed_initialized: AtomicBool::new(false),
        })
    }

    /// Read-only check returning whether a `SetProgram` on this slot must carry
    /// `D3D12_SET_WORK_GRAPH_FLAG_INITIALIZE`.
    ///
    /// Never clears the bit on read: if multiple command lists are recorded in
    /// parallel before [`Self::mark_initialized`] runs, *every* recording emits
    /// `INITIALIZE`, so arbitrary out-of-order GPU execution is strictly safe.
    #[inline]
    fn needs_initialize(&self) -> bool {
        self.size_bytes > 0 && !self.confirmed_initialized.load(Ordering::Acquire)
    }

    /// Publishes that a GPU fence has confirmed `D3D12_SET_WORK_GRAPH_FLAG_INITIALIZE`
    /// completed for this slot so subsequent recordings may pass `FLAG_NONE`.
    #[inline]
    fn mark_initialized(&self) {
        self.confirmed_initialized.store(true, Ordering::Release);
    }

    /// Emits a zero-alloc borrowed Enhanced Buffer UAV barrier on this backing
    /// buffer (`UNORDERED_ACCESS -> UNORDERED_ACCESS`, full buffer) so sequential
    /// `DispatchGraph` calls reusing the same backing memory (in one command list
    /// or across adjacent submissions on the same queue lane) never overlap on GPU.
    unsafe fn emit_enhanced_uav_barrier(
        &self,
        list7: &ID3D12GraphicsCommandList7,
        sync: D3D12_BARRIER_SYNC,
    ) {
        let Some(ref res) = self.resource else {
            return;
        };
        // SAFETY: `self.resource` stays live for the lifetime of `WorkGraphRuntime`
        // (or `prime_backing_slot`); `ManuallyDrop` ensures the borrowed ref is not released.
        let borrowed = unsafe { ID3D12Resource::from_raw(res.as_raw()) };
        let barrier = D3D12_BUFFER_BARRIER {
            SyncBefore: sync,
            SyncAfter: sync,
            AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            pResource: std::mem::ManuallyDrop::new(Some(borrowed)),
            Offset: 0,
            Size: u64::MAX,
        };
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pBufferBarriers: &barrier,
            },
        };
        // SAFETY: open command list; `barrier` outlives `Barrier()`.
        unsafe {
            list7.Barrier(&[group]);
        }
    }
}

/// Allocates a tiny 256-byte default-heap buffer in `COMMON` state (optionally
/// `ALLOW_UNORDERED_ACCESS`) for one-shot backing-memory priming and default
/// root-descriptor binding so every global root SRV/UAV is valid for D3D12.
fn alloc_dummy_buffer(device: &ID3D12Device, uav: bool) -> windows::core::Result<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 256,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if uav {
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
        } else {
            D3D12_RESOURCE_FLAG_NONE
        },
        ..Default::default()
    };
    let mut res: Option<ID3D12Resource> = None;
    // SAFETY: valid 256-byte default-heap buffer descriptor.
    unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut res,
        )?;
    }
    res.ok_or_else(windows::core::Error::empty)
}

/// Executes a one-shot `SetProgram(INITIALIZE)` + zero-work `DispatchGraph` on
/// a temporary queue matching `list_type`, waits for the GPU fence, and marks
/// `slot` initialized strictly after completion (prior to publishing `READY_FLAG`).
#[allow(clippy::too_many_arguments)]
fn prime_backing_slot<T>(
    device: &ID3D12Device,
    list_type: D3D12_COMMAND_LIST_TYPE,
    state_object: &ID3D12StateObject,
    root_sig: &ID3D12RootSignature,
    program_id: D3D12_PROGRAM_IDENTIFIER,
    noop_entrypoint: u32,
    noop_record: &T,
    slot: &BackingSlot,
    dummy_srv: &ID3D12Resource,
    dummy_uav: &ID3D12Resource,
) -> windows::core::Result<()> {
    if slot.size_bytes == 0 {
        slot.mark_initialized();
        return Ok(());
    }
    // SAFETY: all created D3D12 objects stay alive until the fence completes (or are
    // intentionally leaked on timeout / device loss while still in-flight to prevent GPU UAF).
    unsafe {
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: list_type,
            ..Default::default()
        })?;
        let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(list_type)?;
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, list_type, &alloc, None)?;
        let list10: ID3D12GraphicsCommandList10 = list.cast()?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let event = OwnedEvent(CreateEventW(None, false, false, None)?);

        let srv_va = dummy_srv.GetGPUVirtualAddress();
        let uav_va = dummy_uav.GetGPUVirtualAddress();
        list.SetComputeRootSignature(root_sig);
        list.SetComputeRootShaderResourceView(1, srv_va);
        list.SetComputeRootShaderResourceView(2, srv_va);
        list.SetComputeRootShaderResourceView(3, srv_va);
        list.SetComputeRootShaderResourceView(4, srv_va);
        list.SetComputeRootUnorderedAccessView(5, uav_va);
        list.SetComputeRootUnorderedAccessView(6, uav_va);

        let set_desc = build_set_program_desc(program_id, slot.gpu_va, slot.size_bytes, true);
        list10.SetProgram(&set_desc);
        let dispatch_desc = build_single_node_dispatch(noop_entrypoint, std::slice::from_ref(noop_record));
        list10.DispatchGraph(&dispatch_desc);
        slot.emit_enhanced_uav_barrier(&list10, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        list.Close()?;

        let cmd_list: ID3D12CommandList = list.cast()?;
        queue.ExecuteCommandLists(&[Some(cmd_list)]);
        queue.Signal(&fence, 1)?;
        if crate::host::fence_completed_value(&fence) < 1 {
            fence.SetEventOnCompletion(1, event.0)?;
            let _ = WaitForSingleObject(event.0, BACKING_INIT_TIMEOUT_MS);
        }
        let completed = crate::host::fence_completed_value(&fence);
        if completed < 1 {
            // GPU work may still be in flight after timeout (or device was removed,
            // mapped to `0` by `fence_completed_value`); avoid dropping live objects.
            if let Some(ref res) = slot.resource {
                std::mem::forget(res.clone());
            }
            std::mem::forget((
                state_object.clone(),
                root_sig.clone(),
                dummy_srv.clone(),
                dummy_uav.clone(),
                list10,
                list,
                alloc,
                queue,
                fence,
            ));
            return Err(windows::core::Error::from(E_FAIL));
        }
    }
    slot.mark_initialized();
    Ok(())
}

/// Companion Agility SDK 1.620+ Tier 1.1 executable state object owning the
/// validated `CullMeshProducerNode -> CullMeshDraw` (`GENERIC_PROGRAM`) Mesh Node
/// (`DIRECT` queue only, never breaking `COMPUTE` queue priming of the unified graph).
struct Tier11MeshRuntime {
    _state_object: ID3D12StateObject,
    program_id: D3D12_PROGRAM_IDENTIFIER,
    backing_gfx: BackingSlot,
    cull_mesh_producer_ep: Option<u32>,
}

pub(crate) struct WorkGraphRuntime {
    _state_object: ID3D12StateObject,
    root_sig: ID3D12RootSignature,
    program_id: D3D12_PROGRAM_IDENTIFIER,
    entrypoints: [EntrypointInfo; NodeKind::ALL.len()],
    backing: [BackingSlot; 2],
    _dummy_srv: ID3D12Resource,
    dummy_srv_va: u64,
    _dummy_uav: ID3D12Resource,
    dummy_uav_va: u64,
    tier11_mesh: Option<Tier11MeshRuntime>,
    mesh_nodes_ready: bool,
}

// SAFETY: D3D12 state objects, root signatures, and committed buffers are free-threaded;
// per-lane `BackingSlot` isolates `GRAPHICS` and `COMPUTE` queue access without locks.
unsafe impl Send for WorkGraphRuntime {}
unsafe impl Sync for WorkGraphRuntime {}

static READY_FLAG: AtomicBool = AtomicBool::new(false);
static RUNTIME: OnceLock<Option<WorkGraphRuntime>> = OnceLock::new();

/// Lock-free telemetry counters indexed by `NodeKind as usize`.
static WG_DISPATCHES: [AtomicU64; NODE_COUNT] = [const { AtomicU64::new(0) }; NODE_COUNT];
static WG_RECORDS: [AtomicU64; NODE_COUNT] = [const { AtomicU64::new(0) }; NODE_COUNT];
static WG_FALLBACKS: [AtomicU64; NODE_COUNT] = [const { AtomicU64::new(0) }; NODE_COUNT];

/// Ultra-fast 1-load hot-path gate: `false` on all GPUs where Work Graphs are
/// disabled or not initialized (zero `OnceLock`/mutex overhead on hot paths).
#[inline(always)]
pub(crate) fn ready() -> bool {
    READY_FLAG.load(Ordering::Relaxed)
}

/// Returns whether the live runtime supports Tier 1.1 Mesh Nodes.
#[inline]
#[allow(dead_code)]
pub(crate) fn mesh_nodes_ready() -> bool {
    ready()
        && crate::hostcaps::work_graphs_mesh_nodes()
        && RUNTIME.get().and_then(|o| o.as_ref()).is_some_and(|r| r.mesh_nodes_ready)
}

/// Records a fallback event when a Work Graph path declines and hands off to
/// standard `ExecuteIndirect` / `indirect::Clamp` / `rt::megakernel`.
#[inline]
pub(crate) fn note_fallback(kind: NodeKind) {
    WG_FALLBACKS[kind as usize].fetch_add(1, Ordering::Relaxed);
}

/// Snapshot of `(dispatches, records, fallbacks)` for `kind` (for diagnostics and tests).
#[allow(dead_code)]
pub(crate) fn stats_for(kind: NodeKind) -> (u64, u64, u64) {
    let i = kind as usize;
    (
        WG_DISPATCHES[i].load(Ordering::Relaxed),
        WG_RECORDS[i].load(Ordering::Relaxed),
        WG_FALLBACKS[i].load(Ordering::Relaxed),
    )
}

/// Formats and resets per-frame Work Graph telemetry when any dispatches occurred.
pub(crate) fn log_line(frames: f64) {
    if !ready() {
        return;
    }
    let total_d: u64 = WG_DISPATCHES.iter().map(|c| c.load(Ordering::Relaxed)).sum();
    if total_d == 0 {
        return;
    }
    let d: [f64; NODE_COUNT] = std::array::from_fn(|i| WG_DISPATCHES[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let r: [f64; NODE_COUNT] = std::array::from_fn(|i| WG_RECORDS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::debug!(
        "work graphs per frame: mdei {:.1} ({:.1} rec), clamp {:.1} ({:.1} rec), cull-mesh {:.1} ({:.1} rec), rt-prep {:.1}, rt-dec {:.1} ({:.1} items), rt-pos {:.1} ({:.1} items), rt-tri {:.1} ({:.1} items)",
        d[NodeKind::MdeiGather as usize],
        r[NodeKind::MdeiGather as usize],
        d[NodeKind::IndirectClampSplit as usize],
        r[NodeKind::IndirectClampSplit as usize],
        d[NodeKind::CullMeshBridge as usize],
        r[NodeKind::CullMeshBridge as usize],
        d[NodeKind::RtPrepEntry as usize],
        d[NodeKind::RtDecode as usize],
        r[NodeKind::RtDecode as usize],
        d[NodeKind::RtPositions as usize],
        r[NodeKind::RtPositions as usize],
        d[NodeKind::RtTriangles as usize],
        r[NodeKind::RtTriangles as usize],
    );
}

fn to_wide_nul(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Creates the shared Work Graph global root signature (`b0` 8 dwords, `t0..t3`, `u0..u1`).
fn create_global_root_signature(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    super::root_signature_from_params(
        device,
        &[
            super::root_param_constants(0, 8),
            super::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            super::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
            super::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 2),
            super::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 3),
            super::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            super::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
        ],
    )
}

/// Locates `dxc.exe` strictly from explicit env vars (`LARP_PC_DXC`, `CLANCY_PC_DXC`,
/// `DXC`) or beside `larp.exe` (never loading system-PATH `dxcompiler.dll` in-process).
fn find_dxc_exe() -> Option<PathBuf> {
    for var in ["LARP_PC_DXC", "CLANCY_PC_DXC", "DXC"] {
        if let Some(p) = std::env::var_os(var).map(PathBuf::from).filter(|p| p.is_file()) {
            return Some(p);
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let beside = dir.join("dxc.exe");
        if beside.is_file() {
            return Some(beside);
        }
    }
    None
}

mod precompiled {
    include!(concat!(env!("OUT_DIR"), "/workgraphs_dxil.rs"));
}

/// Returns the build-time compiled SM 6.8 DXIL library for `workgraphs.hlsl`
/// when available.
#[inline]
fn precompiled_lib_dxil() -> Option<&'static [u8]> {
    precompiled::PRECOMPILED_LIB_6_8
}

/// Compiles [`WORK_GRAPH_HLSL`] to SM 6.8 DXIL library bytecode (`lib_6_8`) via `dxc.exe`.
fn compile_work_graph_dxil(dxc: &Path) -> Option<Vec<u8>> {
    let dir = std::env::temp_dir().join("larp-workgraphs");
    std::fs::create_dir_all(&dir).ok()?;
    let pid = std::process::id();
    let hlsl = dir.join(format!("unified_wg_{pid}.hlsl"));
    let dxil = dir.join(format!("unified_wg_{pid}.dxil"));
    std::fs::write(&hlsl, WORK_GRAPH_HLSL).ok()?;
    let output = std::process::Command::new(dxc)
        .args([
            "-nologo",
            "-T",
            "lib_6_8",
            "-HV",
            "2021",
            "-O3",
            "-Qstrip_reflect",
            "-Qstrip_debug",
            "-Fo",
        ])
        .arg(&dxil)
        .arg(&hlsl)
        .output()
        .ok()?;
    let _ = std::fs::remove_file(&hlsl);
    if !output.status.success() {
        let _ = std::fs::remove_file(&dxil);
        tracing::info!(
            stderr = %String::from_utf8_lossy(&output.stderr),
            "work graphs: dxc lib_6_8 compilation failed; falling back to ExecuteIndirect / Megakernel"
        );
        return None;
    }
    let bytes = std::fs::read(&dxil).ok();
    let _ = std::fs::remove_file(&dxil);
    bytes.filter(|b| !b.is_empty())
}

/// Compiles [`TIER_1_1_MESH_NODE_HLSL`] to DXIL library bytecode (`lib_6_9`, falling
/// back to `lib_6_8` on older DXC builds) via `dxc.exe`. Invoked strictly on Tier 1.1+
/// devices (`WorkGraphsTier >= 11`); never invoked on Tier 1.0 or older GPUs.
fn compile_mesh_node_dxil(dxc: &Path) -> Option<Vec<u8>> {
    let dir = std::env::temp_dir().join("larp-workgraphs");
    std::fs::create_dir_all(&dir).ok()?;
    let pid = std::process::id();
    for target in ["lib_6_9", "lib_6_8"] {
        let hlsl = dir.join(format!("mesh_node_{pid}_{target}.hlsl"));
        let dxil = dir.join(format!("mesh_node_{pid}_{target}.dxil"));
        if std::fs::write(&hlsl, TIER_1_1_MESH_NODE_HLSL).is_err() {
            continue;
        }
        let output = std::process::Command::new(dxc)
            .args([
                "-nologo",
                "-T",
                target,
                "-HV",
                "2021",
                "-O3",
                "-Qstrip_reflect",
                "-Qstrip_debug",
                "-Fo",
            ])
            .arg(&dxil)
            .arg(&hlsl)
            .output();
        let _ = std::fs::remove_file(&hlsl);
        let Ok(output) = output else {
            let _ = std::fs::remove_file(&dxil);
            continue;
        };
        if !output.status.success() {
            let _ = std::fs::remove_file(&dxil);
            tracing::debug!(
                target,
                stderr = %String::from_utf8_lossy(&output.stderr),
                "work graphs: Tier 1.1 Mesh Node dxc compile declined"
            );
            continue;
        }
        let bytes = std::fs::read(&dxil).ok();
        let _ = std::fs::remove_file(&dxil);
        if let Some(b) = bytes.filter(|b| !b.is_empty()) {
            return Some(b);
        }
    }
    None
}

/// Initializes the unified D3D12 Work Graph runtime once if enabled and supported
/// by hardware (`hostcaps::work_graphs_tier() >= 1`). Fails closed cleanly on any
/// driver/compiler absence so standard `ExecuteIndirect` / `Megakernel` stay active.
pub(crate) fn init(device: &ID3D12Device, is_blackwell: bool) -> bool {
    let runtime_opt = RUNTIME.get_or_init(|| {
        let cfg_mode = mode();
        let tier = crate::hostcaps::work_graphs_tier();
        let sm = crate::hostcaps::shader_model();
        if !should_activate(cfg_mode, tier, sm, is_blackwell) {
            tracing::info!(
                mode = ?cfg_mode,
                work_graphs_tier = tier,
                shader_model = format_args!("{sm:#x}"),
                is_blackwell,
                "work graphs: inactive (LARP_WORK_GRAPHS=auto|on|off; standard ExecuteIndirect / Megakernel active)"
            );
            return None;
        }
        let one_queue = crate::queues::for_kind(2) == crate::queues::GRAPHICS;
        if queues_alias_direct_lane(crate::queues::compute_queue(), one_queue) {
            tracing::warn!(
                "work graphs: inactive under dual-DIRECT queue mode (LARP_COMPUTE_QUEUE=direct with LARP_ONE_QUEUE=0) to prevent concurrent backing-memory aliasing"
            );
            return None;
        }
        let Ok(device5) = device.cast::<ID3D12Device5>() else {
            tracing::warn!("work graphs: ID3D12Device5 unavailable; falling back cleanly");
            return None;
        };
        let (dxil, dxil_source): (Cow<'static, [u8]>, &'static str) =
            if let Some(embedded) = precompiled_lib_dxil().filter(|b| !b.is_empty()) {
                (Cow::Borrowed(embedded), "precompiled")
            } else {
                let Some(dxc) = find_dxc_exe() else {
                    tracing::info!(
                        "work graphs: precompiled DXIL absent and dxc.exe (lib_6_8) not found via LARP_PC_DXC / beside exe; falling back to ExecuteIndirect / Megakernel"
                    );
                    return None;
                };
                (Cow::Owned(compile_work_graph_dxil(&dxc)?), "runtime-dxc")
            };
        match build_runtime(device, &device5, &dxil, tier) {
            Ok(rt) => {
                READY_FLAG.store(true, Ordering::Release);
                tracing::info!(
                    work_graphs_tier = tier,
                    dxil_source,
                    dxil_bytes = dxil.len(),
                    mesh_nodes = rt.mesh_nodes_ready,
                    backing_gfx_kb = rt.backing[0].size_bytes >> 10,
                    backing_cmp_kb = rt.backing[1].size_bytes >> 10,
                    "work graphs: D3D12 Work Graphs executable state object ready (LARP_WORK_GRAPHS)"
                );
                Some(rt)
            }
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    work_graphs_tier = tier,
                    "work graphs: CreateStateObject / backing init failed; falling back to ExecuteIndirect / Megakernel"
                );
                None
            }
        }
    });
    runtime_opt.is_some()
}

fn build_runtime(
    device: &ID3D12Device,
    device5: &ID3D12Device5,
    dxil: &[u8],
    tier: i32,
) -> windows::core::Result<WorkGraphRuntime> {
    let effective_tier = if crate::hostcaps::work_graphs_mesh_nodes() {
        tier
    } else {
        tier.min(crate::hostcaps::WORK_GRAPHS_TIER_1_0)
    };
    build_runtime_with_blueprint(device, device5, dxil, &StateObjectBlueprint::for_tier(effective_tier))
}

#[allow(clippy::too_many_arguments)]
fn create_work_graph_state_object(
    device5: &ID3D12Device5,
    root_sig: &ID3D12RootSignature,
    dxil: &[u8],
    extra_dxil: Option<&[u8]>,
    program_name_w: &[u16],
    ep_ids: &[D3D12_NODE_ID],
    include_all_nodes: bool,
    mesh_nodes: &[&MeshNodeSpec],
) -> windows::core::Result<ID3D12StateObject> {
    struct GenericProgramBacking {
        program_name_w: Vec<u16>,
        _export_names_w: Vec<Vec<u16>>,
        export_ptrs: Vec<PCWSTR>,
        subobject_ptrs: [*const D3D12_STATE_SUBOBJECT; 2],
    }

    let dxil_desc = D3D12_DXIL_LIBRARY_DESC {
        DXILLibrary: D3D12_SHADER_BYTECODE {
            pShaderBytecode: dxil.as_ptr().cast(),
            BytecodeLength: dxil.len(),
        },
        NumExports: 0,
        pExports: std::ptr::null(),
    };
    let extra_dxil_desc = extra_dxil.map(|bytes| D3D12_DXIL_LIBRARY_DESC {
        DXILLibrary: D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        },
        NumExports: 0,
        pExports: std::ptr::null(),
    });
    let global_rs_desc = D3D12_GLOBAL_ROOT_SIGNATURE {
        pGlobalRootSignature: std::mem::ManuallyDrop::new(Some(root_sig.clone())),
    };
    let prim_topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    let rt_format_descs: Vec<D3D12_RT_FORMAT_ARRAY> = mesh_nodes
        .iter()
        .map(|spec| {
            let mut arr = D3D12_RT_FORMAT_ARRAY::default();
            if spec.pixel_export.is_some() {
                arr.NumRenderTargets = 1;
                arr.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
            }
            arr
        })
        .collect();
    let wg_desc = D3D12_WORK_GRAPH_DESC {
        ProgramName: PCWSTR(program_name_w.as_ptr()),
        Flags: if include_all_nodes {
            D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES
        } else {
            D3D12_WORK_GRAPH_FLAG_NONE
        },
        NumEntrypoints: ep_ids.len() as u32,
        pEntrypoints: ep_ids.as_ptr(),
        NumExplicitlyDefinedNodes: 0,
        pExplicitlyDefinedNodes: std::ptr::null(),
    };

    let mesh_count = mesh_nodes.len();
    let total_cap = 3 + usize::from(extra_dxil_desc.is_some()) + if mesh_count == 0 { 0 } else { 1 + 2 * mesh_count };
    // Pre-size `subobjects` to exact final length so pointers into `subobjects`
    // referenced by `D3D12_GENERIC_PROGRAM_DESC::ppSubobjects` never move.
    let mut subobjects = Vec::with_capacity(total_cap);
    subobjects.push(D3D12_STATE_SUBOBJECT {
        Type: D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY,
        pDesc: (&raw const dxil_desc).cast(),
    });
    if let Some(ref extra_desc) = extra_dxil_desc {
        subobjects.push(D3D12_STATE_SUBOBJECT {
            Type: D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY,
            pDesc: (extra_desc as *const D3D12_DXIL_LIBRARY_DESC).cast(),
        });
    }
    subobjects.push(D3D12_STATE_SUBOBJECT {
        Type: D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE,
        pDesc: (&raw const global_rs_desc).cast(),
    });

    let mut generic_backings: Vec<GenericProgramBacking> = Vec::with_capacity(mesh_count);
    let mut generic_descs: Vec<D3D12_GENERIC_PROGRAM_DESC> = Vec::with_capacity(mesh_count);
    if mesh_count > 0 {
        let topo_idx = subobjects.len();
        subobjects.push(D3D12_STATE_SUBOBJECT {
            Type: D3D12_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
            pDesc: (&raw const prim_topology).cast(),
        });
        let rtv_base_idx = subobjects.len();
        for rt_arr in &rt_format_descs {
            subobjects.push(D3D12_STATE_SUBOBJECT {
                Type: D3D12_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
                pDesc: (rt_arr as *const D3D12_RT_FORMAT_ARRAY).cast(),
            });
        }
        let sub_base = subobjects.as_ptr();
        for (i, spec) in mesh_nodes.iter().enumerate() {
            let export_names_w: Vec<Vec<u16>> = spec.export_names().into_iter().map(to_wide_nul).collect();
            let export_ptrs: Vec<PCWSTR> = export_names_w.iter().map(|w| PCWSTR(w.as_ptr())).collect();
            // SAFETY: `subobjects` has exact capacity `total_cap` and will not reallocate.
            let topo_ptr = unsafe { sub_base.add(topo_idx) };
            let rtv_ptr = unsafe { sub_base.add(rtv_base_idx + i) };
            generic_backings.push(GenericProgramBacking {
                program_name_w: to_wide_nul(&spec.program_name),
                _export_names_w: export_names_w,
                export_ptrs,
                subobject_ptrs: [topo_ptr, rtv_ptr],
            });
        }
        for b in &generic_backings {
            generic_descs.push(D3D12_GENERIC_PROGRAM_DESC {
                ProgramName: PCWSTR(b.program_name_w.as_ptr()),
                NumExports: b.export_ptrs.len() as u32,
                pExports: b.export_ptrs.as_ptr(),
                NumSubobjects: b.subobject_ptrs.len() as u32,
                ppSubobjects: b.subobject_ptrs.as_ptr(),
            });
        }
        for desc in &generic_descs {
            subobjects.push(D3D12_STATE_SUBOBJECT {
                Type: D3D12_STATE_SUBOBJECT_TYPE_GENERIC_PROGRAM,
                pDesc: (desc as *const D3D12_GENERIC_PROGRAM_DESC).cast(),
            });
        }
    }
    subobjects.push(D3D12_STATE_SUBOBJECT {
        Type: D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH,
        pDesc: (&raw const wg_desc).cast(),
    });
    debug_assert_eq!(subobjects.len(), total_cap);
    debug_assert_eq!(subobjects.capacity(), total_cap);
    let so_desc = D3D12_STATE_OBJECT_DESC {
        Type: D3D12_STATE_OBJECT_TYPE_EXECUTABLE,
        NumSubobjects: subobjects.len() as u32,
        pSubobjects: subobjects.as_ptr(),
    };

    // SAFETY: all descriptor pointers, subobject arrays, and backing UTF-16 buffers stay live across `CreateStateObject`.
    let state_object: windows::core::Result<ID3D12StateObject> = unsafe { device5.CreateStateObject(&so_desc) };
    let mut global_rs_desc = global_rs_desc;
    // SAFETY: drops the cloned `ID3D12RootSignature` reference created above.
    unsafe { std::mem::ManuallyDrop::drop(&mut global_rs_desc.pGlobalRootSignature) };
    state_object
}

/// Attempts to build the Tier 1.1 Mesh Node executable state object strictly when
/// `mesh_nodes_supported(tier)` and `has_mesh_nodes` are true, failing closed
/// cleanly to Tier 1.0 (`mesh_nodes_ready = false`) whenever Mesh Node DXIL is
/// unavailable or driver creation/priming fails.
fn resolve_tier11_mesh_runtime<M, E, F>(
    tier: i32,
    has_mesh_nodes: bool,
    extra_dxil: Option<&[u8]>,
    try_build_tier11: F,
) -> (Option<M>, bool)
where
    F: FnOnce(&[u8]) -> Result<M, E>,
    E: std::fmt::Display,
{
    if !mesh_nodes_supported(tier) || !has_mesh_nodes {
        return (None, false);
    }
    let Some(mesh_dxil) = extra_dxil.filter(|b| !b.is_empty()) else {
        tracing::info!(
            work_graphs_tier = tier,
            "work graphs: Tier 1.1 Mesh Node DXIL unavailable (no lib_6_9 dxc.exe); continuing with Tier 1.0 graph"
        );
        return (None, false);
    };
    match try_build_tier11(mesh_dxil) {
        Ok(mesh_rt) => (Some(mesh_rt), true),
        Err(e) => {
            tracing::warn!(
                error = %e,
                work_graphs_tier = tier,
                "work graphs: Tier 1.1 GENERIC_PROGRAM Mesh Node state object failed; falling back to Tier 1.0 graph"
            );
            (None, false)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_tier11_mesh_runtime(
    device: &ID3D12Device,
    device5: &ID3D12Device5,
    root_sig: &ID3D12RootSignature,
    base_dxil: &[u8],
    mesh_dxil: &[u8],
    program_name_w: &[u16],
    ep_names_w: &[Vec<u16>],
    ep_ids: &[D3D12_NODE_ID],
    include_all_nodes: bool,
    mesh_nodes: &[&MeshNodeSpec],
    dummy_srv: &ID3D12Resource,
    dummy_uav: &ID3D12Resource,
) -> windows::core::Result<Tier11MeshRuntime> {
    let producer_name_w = to_wide_nul(CULL_MESH_PRODUCER_NODE);
    let mut tier11_ep_ids = Vec::with_capacity(ep_ids.len() + 1);
    tier11_ep_ids.extend_from_slice(ep_ids);
    tier11_ep_ids.push(D3D12_NODE_ID {
        Name: PCWSTR(producer_name_w.as_ptr()),
        ArrayIndex: 0,
    });
    let state_object = create_work_graph_state_object(
        device5,
        root_sig,
        base_dxil,
        Some(mesh_dxil),
        program_name_w,
        &tier11_ep_ids,
        include_all_nodes,
        mesh_nodes,
    )?;
    let props1: ID3D12StateObjectProperties1 = state_object.cast()?;
    let wg_props: ID3D12WorkGraphProperties = state_object.cast()?;
    // SAFETY: live executable state object with NUL-terminated UTF-16 program name.
    let program_id = unsafe { props1.GetProgramIdentifier(PCWSTR(program_name_w.as_ptr())) };
    let wg_index = unsafe { wg_props.GetWorkGraphIndex(PCWSTR(program_name_w.as_ptr())) };
    if wg_index == u32::MAX {
        return Err(windows::core::Error::from(E_FAIL));
    }
    let producer_id = D3D12_NODE_ID {
        Name: PCWSTR(producer_name_w.as_ptr()),
        ArrayIndex: 0,
    };
    // SAFETY: live `wg_props`, valid `wg_index`, NUL-terminated node name.
    let producer_ep = unsafe { wg_props.GetEntrypointIndex(wg_index, producer_id) };
    let cull_mesh_producer_ep = (producer_ep != u32::MAX).then(|| {
        let rec_bytes = unsafe { wg_props.GetEntrypointRecordSizeInBytes(wg_index, producer_ep) };
        let expected = size_of::<CullMeshProducerRecord>() as u32;
        if rec_bytes == expected {
            Some(producer_ep)
        } else {
            tracing::warn!(
                node = CULL_MESH_PRODUCER_NODE,
                rec_bytes,
                expected,
                "work graphs: Tier 1.1 CullMeshProducerNode record size mismatch"
            );
            None
        }
    }).flatten();
    let mut mem_reqs = D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS::default();
    // SAFETY: valid work graph index and output pointer.
    unsafe { wg_props.GetWorkGraphMemoryRequirements(wg_index, &mut mem_reqs) };
    let backing_bytes = align_backing_size(
        mem_reqs.MinSizeInBytes,
        mem_reqs.MaxSizeInBytes,
        mem_reqs.SizeGranularityInBytes,
    );
    let backing_gfx = BackingSlot::allocate(device, backing_bytes)?;
    if backing_bytes > 0 {
        let prep_id = D3D12_NODE_ID {
            Name: PCWSTR(ep_names_w[NodeKind::RtPrepEntry as usize].as_ptr()),
            ArrayIndex: 0,
        };
        let prep_idx = unsafe { wg_props.GetEntrypointIndex(wg_index, prep_id) };
        if prep_idx != u32::MAX {
            let noop = RtPrepEntryRecord::default();
            prime_backing_slot(
                device,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &state_object,
                root_sig,
                program_id,
                prep_idx,
                &noop,
                &backing_gfx,
                dummy_srv,
                dummy_uav,
            )?;
        } else {
            let mdei_id = D3D12_NODE_ID {
                Name: PCWSTR(ep_names_w[NodeKind::MdeiGather as usize].as_ptr()),
                ArrayIndex: 0,
            };
            let mdei_idx = unsafe { wg_props.GetEntrypointIndex(wg_index, mdei_id) };
            if mdei_idx == u32::MAX {
                return Err(windows::core::Error::from(E_FAIL));
            }
            let noop = MdeiGatherRecord {
                dispatch_grid: [1, 1, 1],
                ..MdeiGatherRecord::default()
            };
            prime_backing_slot(
                device,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &state_object,
                root_sig,
                program_id,
                mdei_idx,
                &noop,
                &backing_gfx,
                dummy_srv,
                dummy_uav,
            )?;
        }
    }
    Ok(Tier11MeshRuntime {
        _state_object: state_object,
        program_id,
        backing_gfx,
        cull_mesh_producer_ep,
    })
}

fn build_runtime_with_blueprint(
    device: &ID3D12Device,
    device5: &ID3D12Device5,
    dxil: &[u8],
    blueprint: &StateObjectBlueprint,
) -> windows::core::Result<WorkGraphRuntime> {
    let tier = blueprint.work_graphs_tier;
    let root_sig = create_global_root_signature(device)?;
    let dummy_srv = alloc_dummy_buffer(device, false)?;
    let dummy_uav = alloc_dummy_buffer(device, true)?;
    // SAFETY: live committed default-heap dummy buffers.
    let (dummy_srv_va, dummy_uav_va) = unsafe { (dummy_srv.GetGPUVirtualAddress(), dummy_uav.GetGPUVirtualAddress()) };
    let program_name_w = to_wide_nul(&blueprint.program_name);
    let ep_names_w: Vec<Vec<u16>> = blueprint
        .entrypoints
        .iter()
        .map(|k| to_wide_nul(k.export_name()))
        .collect();
    let ep_ids: Vec<D3D12_NODE_ID> = ep_names_w
        .iter()
        .map(|w| D3D12_NODE_ID {
            Name: PCWSTR(w.as_ptr()),
            ArrayIndex: 0,
        })
        .collect();

    // Always build the Tier 1.0 compute-compatible unified Work Graph first so both
    // `DIRECT` and `COMPUTE` queue priming stay 100% D3D12-spec-valid.
    let state_object = create_work_graph_state_object(
        device5,
        &root_sig,
        dxil,
        None,
        &program_name_w,
        &ep_ids,
        blueprint.include_all_nodes,
        &[],
    )?;

    let props1: ID3D12StateObjectProperties1 = state_object.cast()?;
    let wg_props: ID3D12WorkGraphProperties = state_object.cast()?;
    // SAFETY: live executable state object with NUL-terminated UTF-16 program name.
    let program_id = unsafe { props1.GetProgramIdentifier(PCWSTR(program_name_w.as_ptr())) };
    let wg_index = unsafe { wg_props.GetWorkGraphIndex(PCWSTR(program_name_w.as_ptr())) };
    let mut mem_reqs = D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS::default();
    // SAFETY: valid work graph index and output pointer.
    unsafe { wg_props.GetWorkGraphMemoryRequirements(wg_index, &mut mem_reqs) };
    let backing_bytes = align_backing_size(
        mem_reqs.MinSizeInBytes,
        mem_reqs.MaxSizeInBytes,
        mem_reqs.SizeGranularityInBytes,
    );

    let mut entrypoints = [EntrypointInfo::default(); NodeKind::ALL.len()];
    for (i, kind) in NodeKind::ALL.iter().enumerate() {
        let ep_id = D3D12_NODE_ID {
            Name: PCWSTR(ep_names_w[i].as_ptr()),
            ArrayIndex: 0,
        };
        // SAFETY: live `wg_props`, valid `wg_index`, NUL-terminated node name.
        let idx = unsafe { wg_props.GetEntrypointIndex(wg_index, ep_id) };
        if idx != u32::MAX {
            let rec_bytes = unsafe { wg_props.GetEntrypointRecordSizeInBytes(wg_index, idx) };
            let ok = rec_bytes == kind.expected_record_bytes();
            tracing::debug!(
                node = kind.export_name(),
                entrypoint = idx,
                record_bytes = rec_bytes,
                valid = ok,
                "work graphs: resolved node entrypoint"
            );
            entrypoints[i] = EntrypointInfo {
                index: idx,
                _record_bytes: rec_bytes,
                valid: ok,
            };
        }
    }

    let backing_gfx = BackingSlot::allocate(device, backing_bytes)?;
    let backing_cmp = BackingSlot::allocate(device, backing_bytes)?;
    if backing_bytes > 0 {
        let prep_ep = entrypoints[NodeKind::RtPrepEntry as usize];
        let mdei_ep = entrypoints[NodeKind::MdeiGather as usize];
        if prep_ep.valid {
            let noop = RtPrepEntryRecord::default();
            prime_backing_slot(
                device,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &state_object,
                &root_sig,
                program_id,
                prep_ep.index,
                &noop,
                &backing_gfx,
                &dummy_srv,
                &dummy_uav,
            )?;
            prime_backing_slot(
                device,
                crate::queues::compute_type(),
                &state_object,
                &root_sig,
                program_id,
                prep_ep.index,
                &noop,
                &backing_cmp,
                &dummy_srv,
                &dummy_uav,
            )?;
        } else if mdei_ep.valid {
            let noop = MdeiGatherRecord {
                dispatch_grid: [1, 1, 1],
                ..MdeiGatherRecord::default()
            };
            prime_backing_slot(
                device,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &state_object,
                &root_sig,
                program_id,
                mdei_ep.index,
                &noop,
                &backing_gfx,
                &dummy_srv,
                &dummy_uav,
            )?;
            prime_backing_slot(
                device,
                crate::queues::compute_type(),
                &state_object,
                &root_sig,
                program_id,
                mdei_ep.index,
                &noop,
                &backing_cmp,
                &dummy_srv,
                &dummy_uav,
            )?;
        } else {
            return Err(windows::core::Error::from(E_FAIL));
        }
    }

    // Never emit `GENERIC_PROGRAM` subobjects when `tier < WORK_GRAPHS_TIER_1_1`.
    let effective_mesh = blueprint.effective_mesh_nodes();
    let mesh_dxil = if mesh_nodes_supported(tier) && !effective_mesh.is_empty() {
        find_dxc_exe().and_then(|dxc| compile_mesh_node_dxil(&dxc))
    } else {
        None
    };
    let (tier11_mesh, mesh_nodes_ready) =
        resolve_tier11_mesh_runtime(tier, !effective_mesh.is_empty(), mesh_dxil.as_deref(), |mdx| {
            build_tier11_mesh_runtime(
                device,
                device5,
                &root_sig,
                dxil,
                mdx,
                &program_name_w,
                &ep_names_w,
                &ep_ids,
                blueprint.include_all_nodes,
                &effective_mesh,
                &dummy_srv,
                &dummy_uav,
            )
        });

    Ok(WorkGraphRuntime {
        _state_object: state_object,
        root_sig,
        program_id,
        entrypoints,
        backing: [backing_gfx, backing_cmp],
        _dummy_srv: dummy_srv,
        dummy_srv_va,
        _dummy_uav: dummy_uav,
        dummy_uav_va,
        tier11_mesh,
        mesh_nodes_ready,
    })
}

impl WorkGraphRuntime {
    #[inline]
    fn get() -> Option<&'static Self> {
        if !ready() {
            return None;
        }
        RUNTIME.get()?.as_ref()
    }

    #[inline]
    fn entrypoint(&self, kind: NodeKind) -> Option<u32> {
        let ep = self.entrypoints[kind as usize];
        ep.valid.then_some(ep.index)
    }

    /// Binds the global root signature, initializes all 6 global root SRV/UAV slots
    /// (`t0..t3`, `u0..u1`) with valid dummy descriptors so statically-reachable
    /// downstream nodes never observe undefined bindings, and sets the Work Graph
    /// executable program on `list` / `list10`.
    unsafe fn bind_program(
        &self,
        list: &ID3D12GraphicsCommandList,
        list10: &ID3D12GraphicsCommandList10,
        lane: QueueLane,
    ) {
        let slot = &self.backing[lane as usize];
        let needs_init = slot.needs_initialize();
        let set_desc = build_set_program_desc(self.program_id, slot.gpu_va, slot.size_bytes, needs_init);
        unsafe {
            if needs_init {
                slot.emit_enhanced_uav_barrier(list10, backing_sync_for_lane(lane, self.mesh_nodes_ready));
            }
            list.SetComputeRootSignature(&self.root_sig);
            list.SetComputeRootShaderResourceView(1, self.dummy_srv_va);
            list.SetComputeRootShaderResourceView(2, self.dummy_srv_va);
            list.SetComputeRootShaderResourceView(3, self.dummy_srv_va);
            list.SetComputeRootShaderResourceView(4, self.dummy_srv_va);
            list.SetComputeRootUnorderedAccessView(5, self.dummy_uav_va);
            list.SetComputeRootUnorderedAccessView(6, self.dummy_uav_va);
            list10.SetProgram(&set_desc);
        }
    }

    /// Executes `DispatchGraph` immediately followed by a backing-memory Enhanced
    /// UAV barrier so consecutive dispatches sharing `backing[lane]` (within one
    /// list or across adjacent lists on the same queue) never overlap on the GPU.
    #[inline]
    unsafe fn dispatch_graph(
        &self,
        list10: &ID3D12GraphicsCommandList10,
        lane: QueueLane,
        desc: &D3D12_DISPATCH_GRAPH_DESC,
    ) {
        let slot = &self.backing[lane as usize];
        let sync = backing_sync_for_lane(lane, self.mesh_nodes_ready);
        unsafe {
            list10.DispatchGraph(desc);
            slot.emit_enhanced_uav_barrier(list10, sync);
        }
    }
}

// --- Dispatch integration entrypoints ---

/// Dispatches batched MDEI gather jobs via `MdeiGatherNode` on `list` / `list10`.
/// Returns `false` (leaving caller to fall back cleanly to `mdei_gather` CS) if
/// Work Graphs are inactive, `list10` is unavailable, or `batches` is empty.
pub(crate) fn dispatch_mdei_gather(
    list: &ID3D12GraphicsCommandList,
    list10: Option<&ID3D12GraphicsCommandList10>,
    is_compute_queue: bool,
    batches: &[crate::indirect::MdeiDispatchBatch],
) -> bool {
    let Some(rt) = WorkGraphRuntime::get() else {
        return false;
    };
    let (Some(list10), Some(ep_idx)) = (list10, rt.entrypoint(NodeKind::MdeiGather)) else {
        note_fallback(NodeKind::MdeiGather);
        return false;
    };
    if batches.is_empty() {
        return true;
    }
    if batches.iter().any(|b| b.job_count.div_ceil(64) > crate::indirect::PART) {
        note_fallback(NodeKind::MdeiGather);
        return false;
    }
    let lane = QueueLane::from_compute(is_compute_queue);
    let mut dispatches = 0u64;
    let mut records_sent = 0u64;
    // SAFETY: open command list, immortal `rt`, live resources held inside `batches`.
    unsafe {
        rt.bind_program(list, list10, lane);
        let mut last_src = u64::MAX;
        let mut last_upload = u64::MAX;
        let mut last_dst = u64::MAX;
        let mut chunk = [MdeiGatherRecord::default(); MAX_INLINE_RECORDS];
        let mut chunk_len = 0usize;
        let flush = |chunk: &[MdeiGatherRecord], dispatches: &mut u64, records_sent: &mut u64| {
            if chunk.is_empty() {
                return;
            }
            let desc = build_single_node_dispatch(ep_idx, chunk);
            rt.dispatch_graph(list10, lane, &desc);
            *dispatches += 1;
            *records_sent += chunk.len() as u64;
        };
        for b in batches {
            if b.job_count == 0 {
                continue;
            }
            let src_gpu = b.src_buf.GetGPUVirtualAddress();
            let dst_gpu = b.dst_buf.GetGPUVirtualAddress();
            let upload_gpu = b.upload_gpu;
            if (src_gpu != last_src || upload_gpu != last_upload || dst_gpu != last_dst) && chunk_len > 0 {
                flush(&chunk[..chunk_len], &mut dispatches, &mut records_sent);
                chunk_len = 0;
            }
            if src_gpu != last_src {
                list.SetComputeRootShaderResourceView(1, src_gpu);
                last_src = src_gpu;
            }
            if upload_gpu != last_upload {
                list.SetComputeRootShaderResourceView(2, upload_gpu);
                last_upload = upload_gpu;
            }
            if dst_gpu != last_dst {
                list.SetComputeRootUnorderedAccessView(5, dst_gpu);
                last_dst = dst_gpu;
            }
            chunk[chunk_len] = MdeiGatherRecord {
                dispatch_grid: [b.job_count.div_ceil(64).max(1), 1, 1],
                job_count: b.job_count,
                jobs_offset_dw: b.jobs_offset_dw,
                flags: 0,
                clamp_record_off_dw: 0,
                _pad: 0,
            };
            chunk_len += 1;
            if chunk_len == MAX_INLINE_RECORDS {
                flush(&chunk[..chunk_len], &mut dispatches, &mut records_sent);
                chunk_len = 0;
            }
        }
        flush(&chunk[..chunk_len], &mut dispatches, &mut records_sent);
    }
    if dispatches > 0 {
        WG_DISPATCHES[NodeKind::MdeiGather as usize].fetch_add(dispatches, Ordering::Relaxed);
        WG_RECORDS[NodeKind::MdeiGather as usize].fetch_add(records_sent, Ordering::Relaxed);
    }
    true
}

/// Dispatches `MdeiGatherNode` chained directly into `IndirectClampSplitNode`
/// inside a single `DispatchGraph` (`MDEI_FLAG_CHAIN_CLAMP`, `V5-B3`).
/// Returns `false` cleanly so the caller can fall back to unchained gather + CS clamp.
pub(crate) fn dispatch_mdei_gather_chained(
    list: &ID3D12GraphicsCommandList,
    list10: Option<&ID3D12GraphicsCommandList10>,
    is_compute_queue: bool,
    batch: &crate::indirect::MdeiDispatchBatch,
    chained: &MdeiChainedClampSpec,
) -> bool {
    let Some(rt) = WorkGraphRuntime::get() else {
        return false;
    };
    let (Some(list10), Some(ep_mdei), Some(_ep_clamp)) = (
        list10,
        rt.entrypoint(NodeKind::MdeiGather),
        rt.entrypoint(NodeKind::IndirectClampSplit),
    ) else {
        note_fallback(NodeKind::MdeiGather);
        note_fallback(NodeKind::IndirectClampSplit);
        return false;
    };
    let Some(rec) = build_mdei_gather_record(batch.job_count, batch.jobs_offset_dw, Some(chained)) else {
        note_fallback(NodeKind::MdeiGather);
        return false;
    };
    let lane = QueueLane::from_compute(is_compute_queue);
    // SAFETY: open command list, immortal `rt`, live resources held inside `batch` and `chained`.
    unsafe {
        let src_gpu = batch.src_buf.GetGPUVirtualAddress();
        let dst_gpu = batch.dst_buf.GetGPUVirtualAddress();
        if src_gpu == 0 || dst_gpu == 0 || batch.upload_gpu == 0 {
            note_fallback(NodeKind::MdeiGather);
            return false;
        }
        rt.bind_program(list, list10, lane);
        list.SetComputeRootShaderResourceView(1, src_gpu);
        list.SetComputeRootShaderResourceView(2, batch.upload_gpu);
        list.SetComputeRootUnorderedAccessView(5, dst_gpu);
        if chained.budget_gpu != 0 {
            list.SetComputeRootUnorderedAccessView(6, chained.budget_gpu);
        }
        let desc = build_single_node_dispatch(ep_mdei, std::slice::from_ref(&rec));
        rt.dispatch_graph(list10, lane, &desc);
    }
    WG_DISPATCHES[NodeKind::MdeiGather as usize].fetch_add(1, Ordering::Relaxed);
    WG_RECORDS[NodeKind::MdeiGather as usize].fetch_add(1, Ordering::Relaxed);
    WG_DISPATCHES[NodeKind::IndirectClampSplit as usize].fetch_add(1, Ordering::Relaxed);
    WG_RECORDS[NodeKind::IndirectClampSplit as usize].fetch_add(1, Ordering::Relaxed);
    true
}

/// Dispatches an indirect-argument clamp/split/rect-expand via
/// `IndirectClampSplitNode`. Returns `false` to fall back cleanly to `indirect::Clamp`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_indirect_clamp(
    list: &HostList,
    kind: u32,
    stride: u32,
    records: u32,
    args_offset: u32,
    has_count: u32,
    count_offset: u32,
    max_1d_dispatch_x: u32,
    src_gpu: u64,
    count_gpu: u64,
    dst_gpu: u64,
    budget_gpu: u64,
) -> bool {
    let Some(rt) = WorkGraphRuntime::get() else {
        return false;
    };
    let groups_x = records.div_ceil(64).max(1);
    if groups_x > crate::indirect::PART {
        note_fallback(NodeKind::IndirectClampSplit);
        return false;
    }
    let (Some(list10), Some(ep_idx)) = (list.list10.as_ref(), rt.entrypoint(NodeKind::IndirectClampSplit)) else {
        note_fallback(NodeKind::IndirectClampSplit);
        return false;
    };
    let max_mesh_1d = crate::hostcaps::max_1d_dispatch_mesh_size().max(crate::indirect::PART);
    let rec = IndirectClampRecord::new(
        kind,
        stride,
        records,
        args_offset,
        has_count,
        count_offset,
        max_mesh_1d,
        max_1d_dispatch_x,
    );
    let lane = QueueLane::from_compute(list.is_compute_list());
    // SAFETY: open list, immortal `rt`, live caller buffers kept on `list`.
    unsafe {
        rt.bind_program(&list.list, list10, lane);
        list.list.SetComputeRootShaderResourceView(1, src_gpu);
        list.list.SetComputeRootShaderResourceView(
            2,
            if count_gpu != 0 { count_gpu } else { rt.dummy_srv_va },
        );
        list.list.SetComputeRootUnorderedAccessView(5, dst_gpu);
        list.list.SetComputeRootUnorderedAccessView(
            6,
            if budget_gpu != 0 { budget_gpu } else { rt.dummy_uav_va },
        );
        let desc = build_single_node_dispatch(ep_idx, std::slice::from_ref(&rec));
        rt.dispatch_graph(list10, lane, &desc);
    }
    WG_DISPATCHES[NodeKind::IndirectClampSplit as usize].fetch_add(1, Ordering::Relaxed);
    WG_RECORDS[NodeKind::IndirectClampSplit as usize].fetch_add(1, Ordering::Relaxed);
    true
}

/// Dispatches the compute -> mesh culling bridge node (`CullMeshBridgeNode`),
/// compacting surviving meshlet counts into bounded 1D mesh launch arguments.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_cull_mesh_bridge(
    list: &HostList,
    meshlet_count: u32,
    src_count_gpu: u64,
    dst_args_gpu: u64,
    src_offset_dw: u32,
    dst_offset_dw: u32,
    read_gpu_count: bool,
) -> bool {
    let Some(rt) = WorkGraphRuntime::get() else {
        return false;
    };
    let (Some(list10), Some(ep_idx)) = (list.list10.as_ref(), rt.entrypoint(NodeKind::CullMeshBridge)) else {
        note_fallback(NodeKind::CullMeshBridge);
        return false;
    };
    if (read_gpu_count && src_count_gpu == 0) || dst_args_gpu == 0 {
        note_fallback(NodeKind::CullMeshBridge);
        return false;
    }
    let mut flags = 0u32;
    if read_gpu_count {
        flags |= CULL_FLAG_READ_GPU_COUNT;
    }
    if rt.mesh_nodes_ready {
        flags |= CULL_FLAG_MESH_NODE_HANDOFF;
    }
    let rec = CullMeshRecord {
        dispatch_grid: [1, 1, 1],
        meshlet_count,
        max_mesh_1d: crate::hostcaps::max_1d_dispatch_mesh_size().max(crate::indirect::PART),
        dst_offset_dw,
        src_offset_dw,
        flags,
    };
    let lane = QueueLane::from_compute(list.is_compute_list());
    // SAFETY: open list, immortal `rt`, live caller buffers.
    unsafe {
        rt.bind_program(&list.list, list10, lane);
        if src_count_gpu != 0 {
            list.list.SetComputeRootShaderResourceView(1, src_count_gpu);
        }
        list.list.SetComputeRootUnorderedAccessView(5, dst_args_gpu);
        let desc = build_single_node_dispatch(ep_idx, std::slice::from_ref(&rec));
        rt.dispatch_graph(list10, lane, &desc);
    }
    WG_DISPATCHES[NodeKind::CullMeshBridge as usize].fetch_add(1, Ordering::Relaxed);
    WG_RECORDS[NodeKind::CullMeshBridge as usize].fetch_add(1, Ordering::Relaxed);
    true
}

/// Dispatches the Tier 1.1 `CullMeshProducerNode -> CullMeshDraw` (`GENERIC_PROGRAM`)
/// graphics Work Graph directly on a `DIRECT` command list (`WorkGraphsTier >= 11`).
///
/// Caller must have an `R8G8B8A8_UNORM` render target bound on `list` and keep all
/// GPU buffers referenced in `spec` live for the submission. Fails closed (`false`)
/// on Tier 1.0, compute queues, missing `list10`, or invalid inputs.
#[allow(dead_code)]
pub(crate) fn dispatch_cull_mesh_draw(list: &HostList, spec: &CullMeshDrawDispatch) -> bool {
    if list.is_compute_list() || !mesh_nodes_ready() {
        note_fallback(NodeKind::CullMeshBridge);
        return false;
    }
    let Some(rt) = WorkGraphRuntime::get() else {
        return false;
    };
    let (Some(list10), Some(tier11)) = (list.list10.as_ref(), rt.tier11_mesh.as_ref()) else {
        note_fallback(NodeKind::CullMeshBridge);
        return false;
    };
    let Some(producer_ep) = tier11.cull_mesh_producer_ep else {
        note_fallback(NodeKind::CullMeshBridge);
        return false;
    };
    let max_mesh_1d = crate::hostcaps::max_1d_dispatch_mesh_size().max(crate::indirect::PART);
    let Some(rec) = build_cull_mesh_producer_record(spec, max_mesh_1d) else {
        note_fallback(NodeKind::CullMeshBridge);
        return false;
    };
    let needs_init = tier11.backing_gfx.needs_initialize();
    let set_desc = build_set_program_desc(
        tier11.program_id,
        tier11.backing_gfx.gpu_va,
        tier11.backing_gfx.size_bytes,
        needs_init,
    );
    let vp_va = if spec.viewproj_gpu != 0 { spec.viewproj_gpu } else { rt.dummy_srv_va };
    let dst_va = if spec.dst_args_gpu != 0 { spec.dst_args_gpu } else { rt.dummy_uav_va };
    // SAFETY: open `DIRECT` list, immortal `rt`/`tier11`, caller holds live SRV/UAV buffers.
    unsafe {
        if needs_init {
            tier11
                .backing_gfx
                .emit_enhanced_uav_barrier(list10, D3D12_BARRIER_SYNC_ALL_SHADING);
        }
        list.list.SetComputeRootSignature(&rt.root_sig);
        list.list.SetComputeRootShaderResourceView(1, spec.src_count_table_gpu);
        list.list.SetComputeRootShaderResourceView(2, spec.vertices_gpu);
        list.list.SetComputeRootShaderResourceView(3, spec.indices_gpu);
        list.list.SetComputeRootShaderResourceView(4, vp_va);
        list.list.SetComputeRootUnorderedAccessView(5, dst_va);
        list.list.SetComputeRootUnorderedAccessView(6, rt.dummy_uav_va);
        list10.SetProgram(&set_desc);
        let desc = build_single_node_dispatch(producer_ep, std::slice::from_ref(&rec));
        list10.DispatchGraph(&desc);
        tier11
            .backing_gfx
            .emit_enhanced_uav_barrier(list10, D3D12_BARRIER_SYNC_ALL_SHADING);
    }
    WG_DISPATCHES[NodeKind::CullMeshBridge as usize].fetch_add(1, Ordering::Relaxed);
    WG_RECORDS[NodeKind::CullMeshBridge as usize].fetch_add(1, Ordering::Relaxed);
    true
}

/// One pre-grouped RT decode or positions batch descriptor passed from `rt.rs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RtIoDispatch {
    pub items_va: u64,
    pub item_offset_bytes: u32,
    pub src_base: u64,
    pub dst_base: u64,
    pub item_count: u32,
    pub total_groups: u32,
}

/// Dispatches batched RT `DECODE` and/or `POSITIONS` via Work Graphs 1.0, using
/// `D3D12_DISPATCH_MODE_MULTI_NODE_CPU_INPUT` whenever a decode batch and a
/// positions batch share `(src_base, dst_base)` (and single-node `NODE_CPU_INPUT`
/// otherwise). Returns `false` to fall back cleanly to `rt::megakernel`.
pub(crate) fn dispatch_rt_decode_and_positions(
    list: &HostList,
    decode_batches: &[RtIoDispatch],
    pos_batches: &[RtIoDispatch],
) -> bool {
    let Some(rt) = WorkGraphRuntime::get() else {
        return false;
    };
    let Some(list10) = list.list10.as_ref() else {
        if !decode_batches.is_empty() {
            note_fallback(NodeKind::RtDecode);
        }
        if !pos_batches.is_empty() {
            note_fallback(NodeKind::RtPositions);
        }
        return false;
    };
    let ep_decode = if decode_batches.is_empty() {
        None
    } else {
        let Some(ep) = rt.entrypoint(NodeKind::RtDecode) else {
            note_fallback(NodeKind::RtDecode);
            return false;
        };
        Some(ep)
    };
    let ep_pos = if pos_batches.is_empty() {
        None
    } else {
        let Some(ep) = rt.entrypoint(NodeKind::RtPositions) else {
            note_fallback(NodeKind::RtPositions);
            return false;
        };
        Some(ep)
    };
    if decode_batches.is_empty() && pos_batches.is_empty() {
        return true;
    }
    if decode_batches.iter().any(|b| b.total_groups > crate::indirect::PART)
        || pos_batches.iter().any(|b| b.total_groups > crate::indirect::PART)
    {
        if !decode_batches.is_empty() {
            note_fallback(NodeKind::RtDecode);
        }
        if !pos_batches.is_empty() {
            note_fallback(NodeKind::RtPositions);
        }
        return false;
    }

    let lane = QueueLane::from_compute(list.is_compute_list());
    // SAFETY: open list, immortal `rt`, live scratch & buffer addresses kept by `list`.
    unsafe {
        rt.bind_program(&list.list, list10, lane);
        let mut last_t0 = u64::MAX;
        let mut last_t1 = u64::MAX;
        let mut last_u0 = u64::MAX;
        let mut bind_io = |t0: u64, t1: u64, u0: u64| {
            if t0 != last_t0 {
                list.list.SetComputeRootShaderResourceView(1, t0);
                last_t0 = t0;
            }
            if t1 != last_t1 {
                list.list.SetComputeRootShaderResourceView(2, t1);
                last_t1 = t1;
            }
            if u0 != last_u0 {
                list.list.SetComputeRootUnorderedAccessView(5, u0);
                last_u0 = u0;
            }
        };

        // Co-launch matching `(items_va, src_base, dst_base)` decode+positions pairs via
        // `RtPrepEntryNode`'s `NodeOutput<RtBatchRecord>` edges (falling back to
        // `MULTI_NODE_CPU_INPUT` if `RtPrepEntry` is unavailable).
        let ep_prep = rt.entrypoint(NodeKind::RtPrepEntry);
        let mut pos_done = vec![false; pos_batches.len()];
        if let Some(ep_d) = ep_decode {
            for d in decode_batches {
                if d.item_count == 0 {
                    continue;
                }
                let d_rec = RtBatchRecord {
                    dispatch_grid: [d.total_groups.max(1), 1, 1],
                    item_count: d.item_count,
                    item_offset_bytes: d.item_offset_bytes,
                    kind: 0,
                    flags: 0,
                    chain_offset_bytes: 0,
                };
                if let Some(ep_p) = ep_pos
                    && let Some((pi, p)) = pos_batches
                        .iter()
                        .enumerate()
                        .find(|(idx, p)| {
                            !pos_done[*idx]
                                && p.item_count > 0
                                && p.items_va == d.items_va
                                && p.src_base == d.src_base
                                && p.dst_base == d.dst_base
                        })
                {
                    pos_done[pi] = true;
                    bind_io(d.items_va, d.src_base, d.dst_base);
                    if let Some(prep_idx) = ep_prep {
                        let prep = RtPrepEntryRecord::for_io_pair(*d, *p);
                        let desc = build_single_node_dispatch(prep_idx, std::slice::from_ref(&prep));
                        rt.dispatch_graph(list10, lane, &desc);
                        WG_DISPATCHES[NodeKind::RtPrepEntry as usize].fetch_add(1, Ordering::Relaxed);
                        WG_RECORDS[NodeKind::RtPrepEntry as usize].fetch_add(1, Ordering::Relaxed);
                    } else {
                        let p_rec = RtBatchRecord {
                            dispatch_grid: [p.total_groups.max(1), 1, 1],
                            item_count: p.item_count,
                            item_offset_bytes: p.item_offset_bytes,
                            kind: 1,
                            flags: 0,
                            chain_offset_bytes: 0,
                        };
                        let multi = [
                            D3D12_NODE_CPU_INPUT {
                                EntrypointIndex: ep_d,
                                NumRecords: 1,
                                pRecords: (&raw const d_rec).cast(),
                                RecordStrideInBytes: size_of::<RtBatchRecord>() as u64,
                            },
                            D3D12_NODE_CPU_INPUT {
                                EntrypointIndex: ep_p,
                                NumRecords: 1,
                                pRecords: (&raw const p_rec).cast(),
                                RecordStrideInBytes: size_of::<RtBatchRecord>() as u64,
                            },
                        ];
                        let desc = build_multi_node_dispatch(&multi);
                        rt.dispatch_graph(list10, lane, &desc);
                        WG_DISPATCHES[NodeKind::RtDecode as usize].fetch_add(1, Ordering::Relaxed);
                        WG_DISPATCHES[NodeKind::RtPositions as usize].fetch_add(1, Ordering::Relaxed);
                    }
                    WG_RECORDS[NodeKind::RtDecode as usize].fetch_add(u64::from(d.item_count), Ordering::Relaxed);
                    WG_RECORDS[NodeKind::RtPositions as usize].fetch_add(u64::from(p.item_count), Ordering::Relaxed);
                } else {
                    bind_io(d.items_va, d.src_base, d.dst_base);
                    let desc = build_single_node_dispatch(ep_d, std::slice::from_ref(&d_rec));
                    rt.dispatch_graph(list10, lane, &desc);
                    WG_DISPATCHES[NodeKind::RtDecode as usize].fetch_add(1, Ordering::Relaxed);
                    WG_RECORDS[NodeKind::RtDecode as usize].fetch_add(u64::from(d.item_count), Ordering::Relaxed);
                }
            }
        }
        if let Some(ep_p) = ep_pos {
            for (pi, p) in pos_batches.iter().enumerate() {
                if pos_done[pi] || p.item_count == 0 {
                    continue;
                }
                let p_rec = RtBatchRecord {
                    dispatch_grid: [p.total_groups.max(1), 1, 1],
                    item_count: p.item_count,
                    item_offset_bytes: p.item_offset_bytes,
                    kind: 1,
                    flags: 0,
                    chain_offset_bytes: 0,
                };
                bind_io(p.items_va, p.src_base, p.dst_base);
                let desc = build_single_node_dispatch(ep_p, std::slice::from_ref(&p_rec));
                rt.dispatch_graph(list10, lane, &desc);
                WG_DISPATCHES[NodeKind::RtPositions as usize].fetch_add(1, Ordering::Relaxed);
                WG_RECORDS[NodeKind::RtPositions as usize].fetch_add(u64::from(p.item_count), Ordering::Relaxed);
            }
        }
    }
    true
}

/// One pre-grouped RT `TRIANGLES` batch descriptor passed from `rt.rs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RtTrianglesDispatch {
    pub items_va: u64,
    pub vb_base: u64,
    pub ib_base: u64,
    pub tf_base: u64,
    pub uav_base: u64,
    pub item_count: u32,
    pub total_groups: u32,
}

/// Producer node stage for [`dispatch_rt_chained_batch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum RtProducerStage {
    Decode,
    Positions,
}

/// Single-group RT producer (`RtDecodeNode` or `RtPositionsNode`) chained directly
/// into `RtTrianglesNode` inside a single `DispatchGraph` (`RT_BATCH_FLAG_CHAIN_TRIANGLES`).
///
/// Matches `workgraphs.hlsl`'s producer-consumer ABI:
/// - `producer.total_groups == 1` (single-group `Barrier(UAV_MEMORY, DEVICE_SCOPE | GROUP_SYNC)` handoff),
/// - `producer.items_va == triangles.items_va` (shared `g_src0` item + chained record buffer),
/// - `producer.src_base == triangles.vb_base` (shared `g_src1`),
/// - `producer.dst_base == triangles.uav_base` (shared `g_dst0`; caller guarantees disjoint UAV ranges),
/// - `chain_record_offset_bytes` is 16-byte-aligned inside `g_src0` and holds the 8-dword
///   [`RtBatchRecord::for_triangles`] payload read by `wg_load_chained_batch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) struct RtChainedBatch {
    pub stage: RtProducerStage,
    pub producer: RtIoDispatch,
    pub triangles: RtTrianglesDispatch,
    pub triangles_item_offset_bytes: u32,
    pub chain_record_offset_bytes: u32,
}

/// Validates `batch` against `workgraphs.hlsl`'s `RT_BATCH_FLAG_CHAIN_TRIANGLES`
/// ABI and returns `(producer_node, producer_record, triangles_record)`.
#[allow(dead_code)]
pub(crate) fn build_rt_chained_records(batch: &RtChainedBatch) -> Option<(NodeKind, RtBatchRecord, RtBatchRecord)> {
    let p = batch.producer;
    let t = batch.triangles;
    if p.item_count == 0 || t.item_count == 0 {
        return None;
    }
    if p.total_groups != 1 {
        return None;
    }
    if t.total_groups == 0 || t.total_groups > crate::indirect::PART {
        return None;
    }
    if p.items_va == 0 || p.src_base == 0 || p.dst_base == 0 {
        return None;
    }
    if p.items_va != t.items_va || p.src_base != t.vb_base || p.dst_base != t.uav_base {
        return None;
    }
    if !batch.chain_record_offset_bytes.is_multiple_of(16)
        || !batch.triangles_item_offset_bytes.is_multiple_of(16)
        || !p.item_offset_bytes.is_multiple_of(16)
    {
        return None;
    }
    batch.chain_record_offset_bytes.checked_add(size_of::<RtBatchRecord>() as u32)?;
    let (node, kind) = match batch.stage {
        RtProducerStage::Decode => (NodeKind::RtDecode, 0u32),
        RtProducerStage::Positions => (NodeKind::RtPositions, 1u32),
    };
    let producer_rec = RtBatchRecord {
        dispatch_grid: [1, 1, 1],
        item_count: p.item_count,
        item_offset_bytes: p.item_offset_bytes,
        kind,
        flags: 0,
        chain_offset_bytes: 0,
    }
    .with_chained_triangles(batch.chain_record_offset_bytes);
    let tri_rec = RtBatchRecord::for_triangles(t.total_groups, t.item_count, batch.triangles_item_offset_bytes);
    Some((node, producer_rec, tri_rec))
}

/// Dispatches a single-group RT producer (`RtDecodeNode` or `RtPositionsNode`)
/// chained directly into `RtTrianglesNode` inside a single `DispatchGraph`
/// (`RT_BATCH_FLAG_CHAIN_TRIANGLES`, `V5-B3`).
///
/// Caller must pack `tri_rec.to_dwords()` at `batch.chain_record_offset_bytes`
/// inside `batch.producer.items_va` (`g_src0`). Returns `false` cleanly so caller
/// can fall back to separate dispatches or `rt::megakernel`.
#[allow(dead_code)]
pub(crate) fn dispatch_rt_chained_batch(list: &HostList, batch: &RtChainedBatch) -> bool {
    let Some(rt) = WorkGraphRuntime::get() else {
        return false;
    };
    let Some((producer_node, producer_rec, _tri_rec)) = build_rt_chained_records(batch) else {
        let fallback_node = match batch.stage {
            RtProducerStage::Decode => NodeKind::RtDecode,
            RtProducerStage::Positions => NodeKind::RtPositions,
        };
        note_fallback(fallback_node);
        note_fallback(NodeKind::RtTriangles);
        return false;
    };
    let (Some(list10), Some(ep_prod), Some(_ep_tri)) = (
        list.list10.as_ref(),
        rt.entrypoint(producer_node),
        rt.entrypoint(NodeKind::RtTriangles),
    ) else {
        note_fallback(producer_node);
        note_fallback(NodeKind::RtTriangles);
        return false;
    };
    let lane = QueueLane::from_compute(list.is_compute_list());
    let p = batch.producer;
    let t = batch.triangles;
    let ib = if t.ib_base != 0 { t.ib_base } else { rt.dummy_srv_va };
    let tf = if t.tf_base != 0 { t.tf_base } else { rt.dummy_srv_va };
    // SAFETY: open list, immortal `rt`, live scratch & geometry buffers kept by `list`.
    unsafe {
        rt.bind_program(&list.list, list10, lane);
        list.list.SetComputeRootShaderResourceView(1, p.items_va);
        list.list.SetComputeRootShaderResourceView(2, p.src_base);
        list.list.SetComputeRootShaderResourceView(3, ib);
        list.list.SetComputeRootShaderResourceView(4, tf);
        list.list.SetComputeRootUnorderedAccessView(5, p.dst_base);
        let desc = build_single_node_dispatch(ep_prod, std::slice::from_ref(&producer_rec));
        rt.dispatch_graph(list10, lane, &desc);
    }
    WG_DISPATCHES[producer_node as usize].fetch_add(1, Ordering::Relaxed);
    WG_RECORDS[producer_node as usize].fetch_add(u64::from(p.item_count), Ordering::Relaxed);
    WG_DISPATCHES[NodeKind::RtTriangles as usize].fetch_add(1, Ordering::Relaxed);
    WG_RECORDS[NodeKind::RtTriangles as usize].fetch_add(u64::from(t.item_count), Ordering::Relaxed);
    true
}

/// Dispatches batched RT `TRIANGLES` position-pool writes via `RtTrianglesNode`.
/// Returns `false` to fall back cleanly to `rt::megakernel`.
pub(crate) fn dispatch_rt_triangles(list: &HostList, batches: &[RtTrianglesDispatch]) -> bool {
    let Some(rt) = WorkGraphRuntime::get() else {
        return false;
    };
    let (Some(list10), Some(ep_idx)) = (list.list10.as_ref(), rt.entrypoint(NodeKind::RtTriangles)) else {
        note_fallback(NodeKind::RtTriangles);
        return false;
    };
    if batches.is_empty() {
        return true;
    }
    if batches.iter().any(|b| b.total_groups > crate::indirect::PART) {
        note_fallback(NodeKind::RtTriangles);
        return false;
    }
    let lane = QueueLane::from_compute(list.is_compute_list());
    // SAFETY: open list, immortal `rt`, live geometry & position-pool buffers kept by `list`.
    unsafe {
        rt.bind_program(&list.list, list10, lane);
        let mut last_vb = rt.dummy_srv_va;
        let mut last_ib = rt.dummy_srv_va;
        let mut last_tf = rt.dummy_srv_va;
        let mut last_uav = rt.dummy_uav_va;
        for b in batches {
            list.list.SetComputeRootShaderResourceView(1, b.items_va);
            let vb = if b.vb_base != 0 { b.vb_base } else { rt.dummy_srv_va };
            let ib = if b.ib_base != 0 { b.ib_base } else { rt.dummy_srv_va };
            let tf = if b.tf_base != 0 { b.tf_base } else { rt.dummy_srv_va };
            if vb != last_vb {
                list.list.SetComputeRootShaderResourceView(2, vb);
                last_vb = vb;
            }
            if ib != last_ib {
                list.list.SetComputeRootShaderResourceView(3, ib);
                last_ib = ib;
            }
            if tf != last_tf {
                list.list.SetComputeRootShaderResourceView(4, tf);
                last_tf = tf;
            }
            if b.uav_base != last_uav {
                list.list.SetComputeRootUnorderedAccessView(5, b.uav_base);
                last_uav = b.uav_base;
            }
            let rec = RtBatchRecord {
                dispatch_grid: [b.total_groups.max(1), 1, 1],
                item_count: b.item_count,
                item_offset_bytes: 0,
                kind: 2,
                flags: 0,
                chain_offset_bytes: 0,
            };
            let desc = build_single_node_dispatch(ep_idx, std::slice::from_ref(&rec));
            rt.dispatch_graph(list10, lane, &desc);
            WG_DISPATCHES[NodeKind::RtTriangles as usize].fetch_add(1, Ordering::Relaxed);
            WG_RECORDS[NodeKind::RtTriangles as usize].fetch_add(u64::from(b.item_count), Ordering::Relaxed);
        }
    }
    true
}

/// SM 6.8 HLSL Work Graph 1.0 library defining all 7 nodes (including
/// `RtPrepEntryNode` and `NodeOutput` producer-consumer edges).
/// Precompiled at build time into `OUT_DIR/workgraphs_dxil.rs` (when wired) or
/// compiled via `dxc.exe -T lib_6_8 -HV 2021 -O3 -Qstrip_reflect -Qstrip_debug`
/// when `LARP_WORK_GRAPHS` activates on a Tier 1.0+ GPU; never invoked on older GPUs.
pub(crate) const WORK_GRAPH_HLSL: &str = include_str!("workgraphs.hlsl");

/// Agility SDK 1.620+ SM 6.9 Work Graphs Tier 1.1 `Cull -> MeshNode` library paired
/// with [`MeshNodeSpec::cull_mesh_node`]. Compiled strictly on Tier 1.1+ devices
/// (`WorkGraphsTier >= 11`); fails closed to Tier 1.0 on any compiler/driver error.
///
/// Shares the unified global root signature (`b0` 8 dwords, `t0..t3`, `u0..u1`):
/// - `t0`: optional surviving count (`src_offset_dw`) + `CullMeshletHeader` table at
///   `meshlet_table_off_dw`. Entry stride is 4 dwords (`uint4(vert_offset_dw, vert_count,
///   prim_offset_dw, prim_count)`) when unculled, or 8 dwords (+ `float4(center.xyz, radius)`
///   bounding sphere) when `CULL_MESH_FLAG_FRUSTUM_CULL` / `CULL_MESH_FLAG_DISTANCE_CULL`
///   is set.
/// - `t1`: vertex positions (`float3` at offset 0 of each `vertex_stride_bytes`-strided vertex).
/// - `t2`: triangle index triples (`uint3` per primitive).
/// - `t3`: optional 4x4 row-major view-projection matrix (`CULL_MESH_FLAG_HAS_VIEWPROJ`,
///   bytes `0..64`) and optional `float4(camera_pos.xyz, max_distance)`
///   (`CULL_MESH_FLAG_DISTANCE_CULL`, bytes `64..80`).
/// - `u0`: optional indirect mesh-args fallback (`CULL_MESH_FLAG_WRITE_ARGS`).
pub(crate) const TIER_1_1_MESH_NODE_HLSL: &str = r#"
static const uint CM_WG_PART = 65535u;
static const uint CM_FLAG_READ_GPU_COUNT = 1u;
static const uint CM_FLAG_WRITE_ARGS = 4u;
static const uint CM_FLAG_HAS_VIEWPROJ = 8u;
static const uint CM_FLAG_FRUSTUM_CULL = 16u;
static const uint CM_FLAG_DISTANCE_CULL = 32u;
static const uint CM_MAX_VERTS = 64u;
static const uint CM_MAX_PRIMS = 64u;

ByteAddressBuffer g_cm_src0 : register(t0);
ByteAddressBuffer g_cm_src1 : register(t1);
ByteAddressBuffer g_cm_src2 : register(t2);
ByteAddressBuffer g_cm_src3 : register(t3);
RWByteAddressBuffer g_cm_dst0 : register(u0);

struct CullMeshProducerRecord {
    uint3 dispatch_grid : SV_DispatchGrid;
    uint meshlet_count;
    uint max_mesh_1d;
    uint src_offset_dw;
    uint dst_offset_dw;
    uint meshlet_table_off_dw;
    uint vertex_stride_bytes;
    uint flags;
    uint color_packed;
    uint meshlet_offset;
};

struct CullMeshDrawRecord {
    uint3 dispatch_grid : SV_DispatchGrid;
    uint meshlet_count;
    uint meshlet_table_off_dw;
    uint vertex_stride_bytes;
    uint flags;
    uint color_packed;
    uint meshlet_offset;
    uint meshlet_stride_dw;
    uint2 _pad;
};

struct CullMeshVertex {
    float4 pos : SV_Position;
    float4 color : COLOR0;
};

float4 cm_unpack_rgba8(uint packed) {
    return float4(
        float(packed & 0xFFu),
        float((packed >> 8u) & 0xFFu),
        float((packed >> 16u) & 0xFFu),
        float((packed >> 24u) & 0xFFu)
    ) * (1.0f / 255.0f);
}

// Normalizes a plane equation `dot(n, p) + d >= 0` safely (degenerate planes stay permissive).
float4 cm_normalize_plane(float4 p) {
    float len_sq = dot(p.xyz, p.xyz);
    if (len_sq <= 1e-12f) {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    return p * rsqrt(len_sq);
}

// Tests bounding sphere `(center.xyz, radius)` against D3D clip-space frustum planes
// (`-w <= x <= w`, `-w <= y <= w`, `0 <= z <= w`) extracted via Gribb-Hartmann from
// row-major view-projection rows `r0..r3`.
bool cm_sphere_in_frustum(float4 sphere, float4 r0, float4 r1, float4 r2, float4 r3) {
    float3 c = sphere.xyz;
    float neg_r = -max(sphere.w, 0.0f);
    float4 p_left   = cm_normalize_plane(r3 + r0);
    float4 p_right  = cm_normalize_plane(r3 - r0);
    float4 p_bottom = cm_normalize_plane(r3 + r1);
    float4 p_top    = cm_normalize_plane(r3 - r1);
    float4 p_near   = cm_normalize_plane(r2);
    float4 p_far    = cm_normalize_plane(r3 - r2);
    if (dot(p_left.xyz, c)   + p_left.w   < neg_r) return false;
    if (dot(p_right.xyz, c)  + p_right.w  < neg_r) return false;
    if (dot(p_bottom.xyz, c) + p_bottom.w < neg_r) return false;
    if (dot(p_top.xyz, c)    + p_top.w    < neg_r) return false;
    if (dot(p_near.xyz, c)   + p_near.w   < neg_r) return false;
    if (dot(p_far.xyz, c)    + p_far.w    < neg_r) return false;
    return true;
}

bool cm_sphere_within_distance(float4 sphere, float4 cam_pos_max_dist) {
    float max_d = cam_pos_max_dist.w;
    if (max_d <= 0.0f) {
        return true;
    }
    float limit = max_d + max(sphere.w, 0.0f);
    float3 d = sphere.xyz - cam_pos_max_dist.xyz;
    return dot(d, d) <= limit * limit;
}

[Shader("node")]
[NodeIsProgramEntry]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(65535, 1, 1)]
[NumThreads(64, 1, 1)]
void CullMeshProducerNode(
    DispatchNodeInputRecord<CullMeshProducerRecord> input,
    [MaxRecords(64)] [NodeId("CullMeshDraw")] NodeOutput<CullMeshDrawRecord> draw_out,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID,
    uint3 tid : SV_DispatchThreadID)
{
    CullMeshProducerRecord rec = input.Get();
    uint max_mesh_1d = max(rec.max_mesh_1d, CM_WG_PART);
    uint count = rec.meshlet_count;
    if ((rec.flags & CM_FLAG_READ_GPU_COUNT) != 0u) {
        count = (rec.src_offset_dw <= 0x3FFFFFFFu) ? g_cm_src0.Load(rec.src_offset_dw * 4u) : 0u;
    }
    if (count > max_mesh_1d || count > CM_WG_PART) {
        count = 0u;
    }

    bool do_frustum = (rec.flags & CM_FLAG_FRUSTUM_CULL) != 0u
        && (rec.flags & CM_FLAG_HAS_VIEWPROJ) != 0u;
    bool do_distance = (rec.flags & CM_FLAG_DISTANCE_CULL) != 0u;
    bool has_cull = do_frustum || do_distance;
    uint stride_dw = has_cull ? 8u : 4u;

    bool emit = false;
    uint emit_grid_x = 1u;
    uint emit_meshlet_offset = rec.meshlet_offset;
    uint emit_count = count;

    if (!has_cull) {
        // Legacy pass-through mode: group 0 thread 0 forwards the full meshlet range.
        if (gid.x == 0u && gtid.x == 0u) {
            if ((rec.flags & CM_FLAG_WRITE_ARGS) != 0u && rec.dst_offset_dw <= 0x3FFFFFFDu) {
                g_cm_dst0.Store3(rec.dst_offset_dw * 4u, uint3(count, 1u, 1u));
            }
            emit = count > 0u && rec.vertex_stride_bytes >= 12u;
            emit_grid_x = count;
            emit_meshlet_offset = rec.meshlet_offset;
            emit_count = count;
        }
    } else if (tid.x < count && rec.vertex_stride_bytes >= 12u) {
        uint table_idx = rec.meshlet_offset + tid.x;
        if (table_idx >= rec.meshlet_offset && table_idx <= 0x07FFFFFFu) {
            uint hdr_off_dw = rec.meshlet_table_off_dw + table_idx * stride_dw;
            if (hdr_off_dw >= rec.meshlet_table_off_dw && hdr_off_dw <= 0x3FFFFFF7u) {
                float4 sphere = asfloat(g_cm_src0.Load4((hdr_off_dw + 4u) * 4u));
                bool visible = sphere.w >= 0.0f;
                if (visible && do_frustum) {
                    float4 r0 = asfloat(g_cm_src3.Load4(0u));
                    float4 r1 = asfloat(g_cm_src3.Load4(16u));
                    float4 r2 = asfloat(g_cm_src3.Load4(32u));
                    float4 r3 = asfloat(g_cm_src3.Load4(48u));
                    visible = cm_sphere_in_frustum(sphere, r0, r1, r2, r3);
                }
                if (visible && do_distance) {
                    float4 cam_max_d = asfloat(g_cm_src3.Load4(64u));
                    visible = cm_sphere_within_distance(sphere, cam_max_d);
                }
                if (visible) {
                    if ((rec.flags & CM_FLAG_WRITE_ARGS) != 0u && rec.dst_offset_dw <= 0x3FFFFFFDu) {
                        uint prev = 0u;
                        g_cm_dst0.InterlockedAdd(rec.dst_offset_dw * 4u, 1u, prev);
                    }
                    emit = true;
                    emit_grid_x = 1u;
                    emit_meshlet_offset = table_idx;
                    emit_count = 1u;
                }
            }
        }
    }

    ThreadNodeOutputRecords<CullMeshDrawRecord> out_rec =
        draw_out.GetThreadNodeOutputRecords(emit ? 1u : 0u);
    if (emit) {
        CullMeshDrawRecord dst;
        dst.dispatch_grid = uint3(emit_grid_x, 1u, 1u);
        dst.meshlet_count = emit_count;
        dst.meshlet_table_off_dw = rec.meshlet_table_off_dw;
        dst.vertex_stride_bytes = rec.vertex_stride_bytes;
        dst.flags = rec.flags;
        dst.color_packed = rec.color_packed;
        dst.meshlet_offset = emit_meshlet_offset;
        dst.meshlet_stride_dw = stride_dw;
        dst._pad = uint2(0u, 0u);
        out_rec.Get() = dst;
    }
    out_rec.OutputComplete();
}

[Shader("node")]
[NodeLaunch("mesh")]
[NodeId("CullMeshDraw")]
[NodeMaxDispatchGrid(65535, 1, 1)]
[NumThreads(32, 1, 1)]
[OutputTopology("triangle")]
void CullMeshDrawMesh(
    DispatchNodeInputRecord<CullMeshDrawRecord> input,
    out vertices CullMeshVertex verts[CM_MAX_VERTS],
    out indices uint3 tris[CM_MAX_PRIMS],
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    CullMeshDrawRecord rec = input.Get();
    bool valid = (gid.x < rec.meshlet_count) && (rec.vertex_stride_bytes >= 12u);
    uint stride_dw = (rec.meshlet_stride_dw == 8u) ? 8u : 4u;
    uint table_idx = rec.meshlet_offset + gid.x;
    valid = valid && (table_idx >= rec.meshlet_offset) && (table_idx <= 0x07FFFFFFu);
    uint hdr_off_dw = rec.meshlet_table_off_dw + table_idx * stride_dw;
    valid = valid && (hdr_off_dw >= rec.meshlet_table_off_dw) && (hdr_off_dw <= 0x3FFFFFFBu);
    // Meshlet header (16 bytes): (vert_offset_dw, vert_count, prim_offset_dw, prim_count).
    uint4 hdr = valid ? g_cm_src0.Load4(hdr_off_dw * 4u) : uint4(0u, 0u, 0u, 0u);
    uint vcount = min(hdr.y, CM_MAX_VERTS);
    uint pcount = min(hdr.w, CM_MAX_PRIMS);
    valid = valid && (vcount > 0u) && (pcount > 0u) && (hdr.x <= 0x3FFFFFFFu) && (hdr.z <= 0x3FFFFFFFu);
    vcount = valid ? vcount : 0u;
    pcount = valid ? pcount : 0u;
    // Keep `SetMeshOutputCounts` in the entry block for DXIL validation under `-O3`.
    SetMeshOutputCounts(vcount, pcount);
    if (vcount == 0u || pcount == 0u) {
        return;
    }

    float4 r0 = float4(1.0f, 0.0f, 0.0f, 0.0f);
    float4 r1 = float4(0.0f, 1.0f, 0.0f, 0.0f);
    float4 r2 = float4(0.0f, 0.0f, 1.0f, 0.0f);
    float4 r3 = float4(0.0f, 0.0f, 0.0f, 1.0f);
    if ((rec.flags & CM_FLAG_HAS_VIEWPROJ) != 0u) {
        r0 = asfloat(g_cm_src3.Load4(0u));
        r1 = asfloat(g_cm_src3.Load4(16u));
        r2 = asfloat(g_cm_src3.Load4(32u));
        r3 = asfloat(g_cm_src3.Load4(48u));
    }
    float4 color = cm_unpack_rgba8(rec.color_packed);
    uint vbase_bytes = hdr.x * 4u;
    [loop]
    for (uint v = gtid.x; v < vcount; v += 32u) {
        float3 p = asfloat(g_cm_src1.Load3(vbase_bytes + v * rec.vertex_stride_bytes));
        float4 p4 = float4(p, 1.0f);
        CullMeshVertex out_v;
        out_v.pos = float4(dot(r0, p4), dot(r1, p4), dot(r2, p4), dot(r3, p4));
        out_v.color = color;
        verts[v] = out_v;
    }
    uint max_idx = vcount - 1u;
    [loop]
    for (uint t = gtid.x; t < pcount; t += 32u) {
        uint3 idx = g_cm_src2.Load3((hdr.z + t * 3u) * 4u);
        tris[t] = min(idx, uint3(max_idx, max_idx, max_idx));
    }
}

[Shader("pixel")]
float4 CullMeshDrawPixel(CullMeshVertex input) : SV_Target0
{
    return input.color;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_mode_and_hardware_gating_respect_tier_blackwell_and_sm() {
        assert_eq!(parse_mode(None), Mode::Off);
        assert_eq!(parse_mode(Some("")), Mode::Off);
        assert_eq!(parse_mode(Some("auto")), Mode::Auto);
        assert_eq!(parse_mode(Some("ON")), Mode::On);
        assert_eq!(parse_mode(Some("1")), Mode::On);
        assert_eq!(parse_mode(Some("off")), Mode::Off);
        assert_eq!(parse_mode(Some("0")), Mode::Off);
        assert_eq!(parse_mode(Some("bogus")), Mode::Off);

        // Tier 0 never activates even under Mode::On.
        assert!(!should_activate(Mode::Auto, 0, 0x6a, true));
        assert!(!should_activate(Mode::On, 0, 0x6a, true));
        assert!(!should_activate(Mode::Off, 10, 0x6a, true));

        // Auto requires Blackwell + SM 6.9+ + Tier >= 1.
        assert!(!should_activate(Mode::Auto, 10, 0x68, true));
        assert!(!should_activate(Mode::Auto, 10, 0x69, false));
        assert!(should_activate(Mode::Auto, 10, 0x69, true));
        assert!(should_activate(Mode::Auto, 11, 0x6a, true));

        // Mode::On activates on any Tier >= 1 card (e.g. Ada / RDNA 3/4).
        assert!(should_activate(Mode::On, 10, 0x68, false));
        assert!(should_activate(Mode::On, 1, 0x66, false));

        // Mesh nodes strictly require Tier 1.1 (>= 11).
        assert!(!mesh_nodes_supported(0));
        assert!(!mesh_nodes_supported(10));
        assert!(mesh_nodes_supported(11));
    }

    #[test]
    fn backing_memory_alignment_and_soft_cap_honor_d3d12_requirements() {
        assert_eq!(align_backing_size(0, 0, 0), 0);
        assert_eq!(align_backing_size(1024, 4096, 256), 4096);
        // Oversized MaxSizeInBytes caps cleanly at BACKING_SOFT_CAP_BYTES.
        assert_eq!(
            align_backing_size(64 << 10, 256 << 20, 4096),
            BACKING_SOFT_CAP_BYTES
        );
        // MinSizeInBytes larger than soft cap is always honored and aligned.
        assert_eq!(
            align_backing_size((20 << 20) + 13, 64 << 20, 4096),
            (20 << 20) + 4096
        );
        // Never overshoots MaxSizeInBytes when rounding up.
        assert_eq!(align_backing_size(500, 1000, 512), 512);
        assert_eq!(align_backing_size(900, 1000, 512), 900);
    }

    #[test]
    fn blueprint_and_program_descriptors_match_d3d12_work_graph_abi() {
        let bp_1_0 = StateObjectBlueprint::unified(crate::hostcaps::WORK_GRAPHS_TIER_1_0).with_mesh_node(
            MeshNodeSpec {
                program_name: "CullMeshDraw".into(),
                mesh_export: "MeshMain".into(),
                pixel_export: Some("PixelMain".into()),
            },
        );
        // Tier 1.0 ignores Tier 1.1 Mesh Nodes gracefully (even if pushed directly).
        assert!(bp_1_0.mesh_nodes.is_empty());
        assert_eq!(bp_1_0.subobject_count(), 3);
        let mut bp_1_0_direct = StateObjectBlueprint::unified(crate::hostcaps::WORK_GRAPHS_TIER_1_0);
        bp_1_0_direct.mesh_nodes.push(MeshNodeSpec {
            program_name: "Injected".into(),
            mesh_export: "MeshMain".into(),
            pixel_export: None,
        });
        assert!(bp_1_0_direct.effective_mesh_nodes().is_empty());
        assert_eq!(bp_1_0_direct.subobject_count(), 3);
        assert!(
            !bp_1_0_direct
                .subobject_types()
                .contains(&D3D12_STATE_SUBOBJECT_TYPE_GENERIC_PROGRAM)
        );
        assert_eq!(
            bp_1_0.subobject_types(),
            vec![
                D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY,
                D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE,
                D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH,
            ]
        );
        assert_eq!(bp_1_0.entrypoints.len(), NODE_COUNT);

        let bp_1_1 = StateObjectBlueprint::unified(crate::hostcaps::WORK_GRAPHS_TIER_1_1)
            .with_mesh_node(MeshNodeSpec {
                program_name: "CullMeshDraw".into(),
                mesh_export: "MeshMain".into(),
                pixel_export: Some("PixelMain".into()),
            })
            .with_mesh_node(MeshNodeSpec {
                program_name: String::new(),
                mesh_export: "MeshMain".into(),
                pixel_export: None,
            })
            .with_mesh_node(MeshNodeSpec {
                program_name: "EmptyMesh".into(),
                mesh_export: String::new(),
                pixel_export: None,
            })
            .with_mesh_node(MeshNodeSpec {
                program_name: "EmptyPixel".into(),
                mesh_export: "MeshMain".into(),
                pixel_export: Some(String::new()),
            });
        assert_eq!(bp_1_1.mesh_nodes.len(), 1);
        assert_eq!(bp_1_1.effective_mesh_nodes().len(), 1);
        assert_eq!(bp_1_1.subobject_count(), 4);
        assert_eq!(
            bp_1_1.subobject_types(),
            vec![
                D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY,
                D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE,
                D3D12_STATE_SUBOBJECT_TYPE_GENERIC_PROGRAM,
                D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH,
            ]
        );

        let id = D3D12_PROGRAM_IDENTIFIER {
            OpaqueData: [1, 2, 3, 4],
        };
        let init_desc = build_set_program_desc(id, 0x1000_0000, 65_536, true);
        assert_eq!(init_desc.Type, D3D12_PROGRAM_TYPE_WORK_GRAPH);
        let wg_init = unsafe { init_desc.Anonymous.WorkGraph };
        assert_eq!(wg_init.Flags, D3D12_SET_WORK_GRAPH_FLAG_INITIALIZE);
        assert_eq!(wg_init.BackingMemory.StartAddress, 0x1000_0000);
        assert_eq!(wg_init.BackingMemory.SizeInBytes, 65_536);

        let reuse_desc = build_set_program_desc(id, 0x1000_0000, 65_536, false);
        let wg_reuse = unsafe { reuse_desc.Anonymous.WorkGraph };
        assert_eq!(wg_reuse.Flags, D3D12_SET_WORK_GRAPH_FLAG_NONE);
    }

    #[test]
    fn single_and_multi_node_dispatch_descriptors_encode_records_and_strides() {
        let recs = [
            MdeiGatherRecord {
                dispatch_grid: [4, 1, 1],
                job_count: 200,
                jobs_offset_dw: 16,
                flags: 0,
                clamp_record_off_dw: 0,
                _pad: 0,
            },
            MdeiGatherRecord {
                dispatch_grid: [2, 1, 1],
                job_count: 100,
                jobs_offset_dw: 1016,
                flags: 0,
                clamp_record_off_dw: 0,
                _pad: 0,
            },
        ];
        let single = build_single_node_dispatch(0, &recs);
        assert_eq!(single.Mode, D3D12_DISPATCH_MODE_NODE_CPU_INPUT);
        let cpu = unsafe { single.Anonymous.NodeCPUInput };
        assert_eq!(cpu.EntrypointIndex, 0);
        assert_eq!(cpu.NumRecords, 2);
        assert_eq!(cpu.RecordStrideInBytes, 32);
        assert_eq!(cpu.pRecords, recs.as_ptr().cast());

        let rt_dec = RtBatchRecord {
            dispatch_grid: [8, 1, 1],
            item_count: 5,
            item_offset_bytes: 0,
            kind: 0,
            flags: 0,
            chain_offset_bytes: 0,
        };
        let rt_pos = RtBatchRecord {
            dispatch_grid: [12, 1, 1],
            item_count: 9,
            item_offset_bytes: 0,
            kind: 1,
            flags: 0,
            chain_offset_bytes: 0,
        };
        let inputs = [
            D3D12_NODE_CPU_INPUT {
                EntrypointIndex: 3,
                NumRecords: 1,
                pRecords: (&raw const rt_dec).cast(),
                RecordStrideInBytes: size_of::<RtBatchRecord>() as u64,
            },
            D3D12_NODE_CPU_INPUT {
                EntrypointIndex: 4,
                NumRecords: 1,
                pRecords: (&raw const rt_pos).cast(),
                RecordStrideInBytes: size_of::<RtBatchRecord>() as u64,
            },
        ];
        let multi = build_multi_node_dispatch(&inputs);
        assert_eq!(multi.Mode, D3D12_DISPATCH_MODE_MULTI_NODE_CPU_INPUT);
        let m = unsafe { multi.Anonymous.MultiNodeCPUInput };
        assert_eq!(m.NumNodeInputs, 2);
        assert_eq!(m.NodeInputStrideInBytes, size_of::<D3D12_NODE_CPU_INPUT>() as u64);
        assert_eq!(m.pNodeInputs, inputs.as_ptr());
    }

    #[test]
    fn backing_slot_is_race_free_under_parallel_recording_and_hlsl_declares_all_nodes() {
        let empty = BackingSlot::empty();
        assert!(!empty.needs_initialize());

        let slot = std::sync::Arc::new(BackingSlot::new_unbacked(65_536));
        // Before `mark_initialized()`, every parallel recording thread must observe `true`.
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..8)
                .map(|_| {
                    let slot = std::sync::Arc::clone(&slot);
                    s.spawn(move || (0..64).all(|_| slot.needs_initialize()))
                })
                .collect();
            for h in handles {
                assert!(h.join().unwrap());
            }
        });
        assert!(slot.needs_initialize());

        // Only after fence-confirmed `mark_initialized()` do recordings switch to `FLAG_NONE`.
        slot.mark_initialized();
        assert!(!slot.needs_initialize());

        for kind in NodeKind::ALL {
            assert!(
                WORK_GRAPH_HLSL.contains(kind.export_name()),
                "WORK_GRAPH_HLSL missing node {}",
                kind.export_name()
            );
            assert!(kind.expected_record_bytes() >= 32);
        }
        assert_eq!(QueueLane::from_compute(false), QueueLane::Graphics);
        assert_eq!(QueueLane::from_compute(true), QueueLane::Compute);
    }

    #[test]
    fn record_layouts_and_chained_helpers_match_dxil_abi() {
        if let Some(bytes) = precompiled_lib_dxil() {
            assert!(
                bytes.len() > 20 && &bytes[..4] == b"DXBC" && bytes[4..20].iter().any(|&b| b != 0),
                "precompiled Work Graphs lib_6_8 DXIL must be a signed DXBC container (len={})",
                bytes.len()
            );
        }
        assert_eq!(NodeKind::MdeiGather.expected_record_bytes(), 32);
        assert_eq!(NodeKind::IndirectClampSplit.expected_record_bytes(), 48);
        assert_eq!(NodeKind::CullMeshBridge.expected_record_bytes(), 32);
        assert_eq!(NodeKind::RtDecode.expected_record_bytes(), 32);
        assert_eq!(NodeKind::RtPositions.expected_record_bytes(), 32);
        assert_eq!(NodeKind::RtTriangles.expected_record_bytes(), 32);
        assert_eq!(NodeKind::RtPrepEntry.expected_record_bytes(), 112);

        // `IndirectClampRecord` clamps both 1D limits up to `PART` and packs `max_1d_dispatch_x` at dword 11 (offset 44).
        let clamp = IndirectClampRecord::new(2, 12, 130, 16, 1, 4, 128, 16_777_215);
        assert_eq!(clamp.dispatch_grid, [3, 1, 1]);
        assert_eq!(clamp.max_mesh_1d, crate::indirect::PART);
        assert_eq!(clamp.max_1d_dispatch_x, 16_777_215);
        let dw = clamp.to_dwords();
        assert_eq!(dw[0], 3);
        assert_eq!(dw[3], 2);
        assert_eq!(dw[9], crate::indirect::PART);
        assert_eq!(dw[10], 1u32 << 29);
        assert_eq!(dw[11], 16_777_215);

        let clamp_floor = IndirectClampRecord::new(2, 12, 0, 0, 0, 0, 1, 1);
        assert_eq!(clamp_floor.dispatch_grid, [1, 1, 1]);
        assert_eq!(clamp_floor.max_1d_dispatch_x, crate::indirect::PART);

        // `MdeiGatherRecord::with_chained_clamp` sets flag + offset.
        let mdei = MdeiGatherRecord {
            dispatch_grid: [2, 1, 1],
            job_count: 80,
            jobs_offset_dw: 4,
            ..MdeiGatherRecord::default()
        }
        .with_chained_clamp(512);
        assert_eq!(mdei.flags, MDEI_FLAG_CHAIN_CLAMP);
        assert_eq!(mdei.clamp_record_off_dw, 512);

        // `RtPrepEntryRecord::for_io_pair` encodes both stages into the 112-byte fan-out record.
        let dec = RtIoDispatch {
            items_va: 0x1000,
            item_offset_bytes: 0,
            src_base: 0x2000,
            dst_base: 0x3000,
            item_count: 4,
            total_groups: 9,
        };
        let pos = RtIoDispatch {
            items_va: 0x1000,
            item_offset_bytes: 128,
            src_base: 0x2000,
            dst_base: 0x3000,
            item_count: 7,
            total_groups: 15,
        };
        let prep = RtPrepEntryRecord::for_io_pair(dec, pos);
        assert_eq!(prep.flags, RT_PREP_FLAG_DECODE | RT_PREP_FLAG_POSITIONS);
        assert_eq!(prep.decode.dispatch_grid, [9, 1, 1]);
        assert_eq!(prep.decode.item_count, 4);
        assert_eq!(prep.positions.item_offset_bytes, 128);
        assert_eq!(prep.positions.dispatch_grid, [15, 1, 1]);
        assert_eq!(prep.positions.item_count, 7);
        assert_eq!(prep.triangles.item_count, 0);

        // Verify HLSL declares true `NodeOutput` producer-consumer edges and all 12 RT vertex formats.
        for edge in [
            r#"[NodeId("IndirectClampSplitNode")]"#,
            r#"[NodeId("RtDecodeNode")]"#,
            r#"[NodeId("RtPositionsNode")]"#,
            r#"[NodeId("RtTrianglesNode")]"#,
            "NodeOutput<IndirectClampRecord>",
            "NodeOutput<RtBatchRecord>",
            "Barrier(UAV_MEMORY, DEVICE_SCOPE | GROUP_SYNC)",
            "max_1d_dispatch_x",
        ] {
            assert!(WORK_GRAPH_HLSL.contains(edge), "WORK_GRAPH_HLSL missing {edge}");
        }
        for fmt in [6u32, 10, 11, 13, 24, 28, 31, 34, 35, 37, 49, 51] {
            let needle = format!("fmt == {fmt}u");
            assert!(WORK_GRAPH_HLSL.contains(&needle), "WORK_GRAPH_HLSL missing {needle}");
        }
    }

    #[test]
    fn mdei_chained_clamp_record_builder_validates_flags_alignment_and_budget() {
        let plain = build_mdei_gather_record(129, 32, None).expect("valid unchained MDEI");
        assert_eq!(plain.dispatch_grid, [3, 1, 1]);
        assert_eq!(plain.job_count, 129);
        assert_eq!(plain.jobs_offset_dw, 32);
        assert_eq!(plain.flags, 0);
        assert_eq!(plain.clamp_record_off_dw, 0);
        assert!(build_mdei_gather_record(0, 0, None).is_none());
        assert!(build_mdei_gather_record(crate::indirect::PART * 64 + 1, 0, None).is_none());

        let clamp = IndirectClampRecord::new(2, 12, 65, 0, 0, 0, crate::indirect::PART, 16_777_215);
        let valid_spec = MdeiChainedClampSpec {
            clamp_record_off_dw: 16,
            clamp,
            budget_gpu: 0x1000_0000,
        };
        let chained = build_mdei_gather_record(64, 0, Some(&valid_spec)).expect("valid chained clamp");
        assert_eq!(chained.flags, MDEI_FLAG_CHAIN_CLAMP);
        assert_eq!(chained.clamp_record_off_dw, 16);

        // Rect-expand (bit 4/5) does not consume budget, so budget_gpu == 0 is allowed.
        let rect_clamp = IndirectClampRecord::new(0, 16, 4, 0, 16, 0, crate::indirect::PART, crate::indirect::PART);
        let rect_spec = MdeiChainedClampSpec {
            clamp_record_off_dw: 20,
            clamp: rect_clamp,
            budget_gpu: 0,
        };
        let rect_rec = build_mdei_gather_record(8, 0, Some(&rect_spec)).expect("rect-expand without budget");
        assert_eq!(rect_rec.flags, MDEI_FLAG_CHAIN_CLAMP);
        assert_eq!(rect_rec.clamp_record_off_dw, 20);

        // Rejects count-buffer bit (g_src1 holds MDEI upload buffer) and diag-check bit (bit 3).
        let with_count = MdeiChainedClampSpec {
            clamp: IndirectClampRecord::new(2, 12, 8, 0, 1, 0, crate::indirect::PART, crate::indirect::PART),
            ..valid_spec
        };
        assert!(build_mdei_gather_record(8, 0, Some(&with_count)).is_none());
        let with_check = MdeiChainedClampSpec {
            clamp: IndirectClampRecord::new(2, 12, 8, 0, 8, 0, crate::indirect::PART, crate::indirect::PART),
            ..valid_spec
        };
        assert!(build_mdei_gather_record(8, 0, Some(&with_check)).is_none());

        // Rejects misaligned clamp_record_off_dw, u32 byte-offset overflow, and missing/unaligned budget.
        assert!(
            build_mdei_gather_record(8, 0, Some(&MdeiChainedClampSpec { clamp_record_off_dw: 6, ..valid_spec }))
                .is_none()
        );
        assert!(
            build_mdei_gather_record(
                8,
                0,
                Some(&MdeiChainedClampSpec {
                    clamp_record_off_dw: u32::MAX & !3,
                    ..valid_spec
                })
            )
            .is_none()
        );
        assert!(
            build_mdei_gather_record(8, 0, Some(&MdeiChainedClampSpec { budget_gpu: 0, ..valid_spec })).is_none()
        );
        assert!(
            build_mdei_gather_record(8, 0, Some(&MdeiChainedClampSpec { budget_gpu: 0x1002, ..valid_spec })).is_none()
        );
    }

    #[test]
    fn rt_chained_batch_records_encode_decode_and_positions_handoff_and_reject_invalid() {
        let base_batch = RtChainedBatch {
            stage: RtProducerStage::Decode,
            producer: RtIoDispatch {
                items_va: 0x1000_0000,
                item_offset_bytes: 0,
                src_base: 0x2000_0000,
                dst_base: 0x3000_0000,
                item_count: 3,
                total_groups: 1,
            },
            triangles: RtTrianglesDispatch {
                items_va: 0x1000_0000,
                vb_base: 0x2000_0000,
                ib_base: 0x4000_0000,
                tf_base: 0x5000_0000,
                uav_base: 0x3000_0000,
                item_count: 5,
                total_groups: 12,
            },
            triangles_item_offset_bytes: 128,
            chain_record_offset_bytes: 512,
        };
        let (node, prod, tri) = build_rt_chained_records(&base_batch).expect("valid decode->triangles chain");
        assert_eq!(node, NodeKind::RtDecode);
        assert_eq!(prod.dispatch_grid, [1, 1, 1]);
        assert_eq!(prod.kind, 0);
        assert_eq!(prod.flags, RT_BATCH_FLAG_CHAIN_TRIANGLES);
        assert_eq!(prod.chain_offset_bytes, 512);
        assert_eq!(tri.dispatch_grid, [12, 1, 1]);
        assert_eq!(tri.item_count, 5);
        assert_eq!(tri.item_offset_bytes, 128);
        assert_eq!(tri.kind, 2);
        assert_eq!(tri.to_dwords(), [12, 1, 1, 5, 128, 2, 0, 0]);

        let pos_batch = RtChainedBatch {
            stage: RtProducerStage::Positions,
            ..base_batch
        };
        let (pos_node, pos_prod, _) = build_rt_chained_records(&pos_batch).expect("valid positions->triangles chain");
        assert_eq!(pos_node, NodeKind::RtPositions);
        assert_eq!(pos_prod.kind, 1);
        assert_eq!(pos_prod.flags, RT_BATCH_FLAG_CHAIN_TRIANGLES);

        // Rejects multi-group producer (HLSL only chains when dispatch_grid.x == 1).
        let mut multi_group = base_batch;
        multi_group.producer.total_groups = 2;
        assert!(build_rt_chained_records(&multi_group).is_none());

        // Rejects mismatched shared root bases.
        let mut bad_items = base_batch;
        bad_items.triangles.items_va += 256;
        assert!(build_rt_chained_records(&bad_items).is_none());
        let mut bad_vb = base_batch;
        bad_vb.triangles.vb_base += 256;
        assert!(build_rt_chained_records(&bad_vb).is_none());
        let mut bad_uav = base_batch;
        bad_uav.triangles.uav_base += 256;
        assert!(build_rt_chained_records(&bad_uav).is_none());

        // Rejects misaligned offsets and u32 overflow.
        let mut bad_align = base_batch;
        bad_align.chain_record_offset_bytes = 516;
        assert!(build_rt_chained_records(&bad_align).is_none());
        let mut bad_overflow = base_batch;
        bad_overflow.chain_record_offset_bytes = u32::MAX & !15;
        assert!(build_rt_chained_records(&bad_overflow).is_none());
    }

    #[test]
    fn tier11_mesh_node_blueprint_and_fallback_behavior() {
        let bp_10 = StateObjectBlueprint::for_tier(crate::hostcaps::WORK_GRAPHS_TIER_1_0);
        assert!(bp_10.effective_mesh_nodes().is_empty());
        assert_eq!(
            bp_10.subobject_types_for_executable(false),
            vec![
                D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY,
                D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE,
                D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH,
            ]
        );

        let bp_11 = StateObjectBlueprint::for_tier(crate::hostcaps::WORK_GRAPHS_TIER_1_1);
        assert_eq!(bp_11.effective_mesh_nodes().len(), 1);
        assert_eq!(bp_11.effective_mesh_nodes()[0], &MeshNodeSpec::cull_mesh_node());
        assert_eq!(
            bp_11.subobject_types_for_executable(true),
            vec![
                D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY,
                D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY,
                D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE,
                D3D12_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
                D3D12_STATE_SUBOBJECT_TYPE_GENERIC_PROGRAM,
                D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH,
            ]
        );
        for needle in [
            r#"[NodeLaunch("mesh")]"#,
            r#"[NodeId("CullMeshDraw")]"#,
            "CullMeshProducerNode",
            "CullMeshDrawMesh",
            "CullMeshDrawPixel",
            "cm_sphere_in_frustum",
            "cm_sphere_within_distance",
            "CM_FLAG_FRUSTUM_CULL",
            "CM_FLAG_DISTANCE_CULL",
            "GetThreadNodeOutputRecords",
            "SetMeshOutputCounts(vcount, pcount)",
        ] {
            assert!(
                TIER_1_1_MESH_NODE_HLSL.contains(needle),
                "TIER_1_1_MESH_NODE_HLSL missing {needle}"
            );
        }
        assert!(!TIER_1_1_MESH_NODE_HLSL.contains("SetMeshOutputCounts(0, 0);"));

        let valid_draw = CullMeshDrawDispatch {
            meshlet_count: 8,
            src_count_table_gpu: 0x1000,
            vertices_gpu: 0x2000,
            indices_gpu: 0x3000,
            viewproj_gpu: 0x4000,
            dst_args_gpu: 0x5000,
            src_offset_dw: 0,
            dst_offset_dw: 0,
            meshlet_table_off_dw: 4,
            vertex_stride_bytes: 16,
            color_packed: 0xFF9C_6EF0,
            meshlet_offset: 0,
            read_gpu_count: true,
            write_args_fallback: true,
        };
        let rec = build_cull_mesh_producer_record(&valid_draw, 65_535).expect("valid producer record");
        assert_eq!(rec.dispatch_grid, [1, 1, 1]);
        assert_eq!(
            rec.flags,
            CULL_FLAG_MESH_NODE_HANDOFF
                | CULL_FLAG_READ_GPU_COUNT
                | CULL_MESH_FLAG_WRITE_ARGS
                | CULL_MESH_FLAG_HAS_VIEWPROJ
        );
        assert!(build_cull_mesh_producer_record(&CullMeshDrawDispatch { vertex_stride_bytes: 8, ..valid_draw }, 65_535).is_none());
        assert!(build_cull_mesh_producer_record(&CullMeshDrawDispatch { dst_args_gpu: 0, ..valid_draw }, 65_535).is_none());
        assert!(build_cull_mesh_producer_record(&CullMeshDrawDispatch { read_gpu_count: false, meshlet_count: 70_000, ..valid_draw }, 65_535).is_none());
        assert!(build_cull_mesh_producer_record(&CullMeshDrawDispatch { meshlet_table_off_dw: u32::MAX, ..valid_draw }, 65_535).is_none());

        // Tier 1.0 never invokes Tier 1.1 builder and keeps mesh_nodes_ready = false.
        let mut called = false;
        let (rt_10, ready_10) = resolve_tier11_mesh_runtime(
            crate::hostcaps::WORK_GRAPHS_TIER_1_0,
            true,
            Some(b"DXBC"),
            |_| -> Result<u32, &'static str> {
                called = true;
                Ok(1)
            },
        );
        assert!(!called);
        assert_eq!(rt_10, None);
        assert!(!ready_10);

        // Tier 1.1 with missing or empty DXIL fails closed to Tier 1.0.
        let (rt_no_dxil, ready_no_dxil) = resolve_tier11_mesh_runtime(
            crate::hostcaps::WORK_GRAPHS_TIER_1_1,
            true,
            None,
            |_| -> Result<u32, &'static str> { Ok(1) },
        );
        assert_eq!(rt_no_dxil, None);
        assert!(!ready_no_dxil);

        // Tier 1.1 driver/CreateStateObject error fails closed cleanly to Tier 1.0.
        let (rt_err, ready_err) = resolve_tier11_mesh_runtime(
            crate::hostcaps::WORK_GRAPHS_TIER_1_1,
            true,
            Some(b"DXBC"),
            |_| -> Result<u32, &'static str> { Err("E_INVALIDARG") },
        );
        assert_eq!(rt_err, None);
        assert!(!ready_err);

        // Tier 1.1 sets mesh_nodes_ready = true strictly when state object creation succeeds.
        let (rt_ok, ready_ok) = resolve_tier11_mesh_runtime(
            crate::hostcaps::WORK_GRAPHS_TIER_1_1,
            true,
            Some(b"DXBC"),
            |bytes| -> Result<usize, &'static str> { Ok(bytes.len()) },
        );
        assert_eq!(rt_ok, Some(4));
        assert!(ready_ok);
    }

    #[test]
    fn workgraph_queue_aliasing_guard_and_backing_barrier_sync_scope() {
        // Only dual-DIRECT (`compute_queue == false && one_queue == false`) aliases Graphics backing.
        assert!(queues_alias_direct_lane(false, false));
        assert!(!queues_alias_direct_lane(true, false));
        assert!(!queues_alias_direct_lane(false, true));
        assert!(!queues_alias_direct_lane(true, true));

        // Compute queue lists strictly use COMPUTE_SHADING even when Tier 1.1 Mesh Nodes are active.
        assert_eq!(
            backing_sync_for_lane(QueueLane::Compute, false),
            D3D12_BARRIER_SYNC_COMPUTE_SHADING
        );
        assert_eq!(
            backing_sync_for_lane(QueueLane::Compute, true),
            D3D12_BARRIER_SYNC_COMPUTE_SHADING
        );
        assert_eq!(
            backing_sync_for_lane(QueueLane::Graphics, false),
            D3D12_BARRIER_SYNC_COMPUTE_SHADING
        );
        assert_eq!(
            backing_sync_for_lane(QueueLane::Graphics, true),
            D3D12_BARRIER_SYNC_ALL_SHADING
        );
    }
}
