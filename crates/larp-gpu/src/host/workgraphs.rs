//! `V3-6.3`: D3D12 Work Graphs 1.0 (+ Agility 1.620+ Tier 1.1 Mesh Nodes) runtime.
//!
//! Unifies GPU-driven command/geometry preparation into a single executable
//! `ID3D12StateObject` (`D3D12_STATE_OBJECT_TYPE_EXECUTABLE`) dispatched via
//! `ID3D12GraphicsCommandList10::SetProgram` + `DispatchGraph`:
//! - **MDEI gather** (`MdeiGatherNode`): compacts per-draw root prefixes + source
//!   indirect args into dense `ExecuteIndirect` command records without per-batch
//!   root-constant churn.
//! - **Indirect clamp / split** (`IndirectClampSplitNode`): validates, budgets,
//!   and optionally splits indirect draw/dispatch/mesh records.
//! - **Compute -> Mesh culling bridge** (`CullMeshBridgeNode` + Tier 1.1
//!   `MeshNodeSpec` `GENERIC_PROGRAM` descriptor): compacts surviving meshlet
//!   counts into bounded mesh launch args (and enables direct GPU mesh-node
//!   launch when `WorkGraphsTier >= 11`).
//! - **RT input preparation** (`RtDecodeNode`, `RtPositionsNode`, `RtTrianglesNode`):
//!   batched format-53 index decode, format-16 quantised position decode, and
//!   triangle position-pool writes (including `MULTI_NODE_CPU_INPUT` co-launch
//!   when both `DECODE` and `POSITIONS` are present).
//!
//! Strictly gated on `hostcaps::work_graphs_tier() >= 1` and controlled by
//! `LARP_WORK_GRAPHS=auto|on|off` (default `auto`: active on Blackwell SM 6.9+
//! with `WorkGraphsTier >= 1`, graceful fail-closed fallback to standard
//! `ExecuteIndirect` / `indirect::Clamp` / `rt::megakernel` everywhere else).

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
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
}

impl NodeKind {
    pub(crate) const ALL: [Self; 6] = [
        Self::MdeiGather,
        Self::IndirectClampSplit,
        Self::CullMeshBridge,
        Self::RtDecode,
        Self::RtPositions,
        Self::RtTriangles,
    ];

    pub(crate) const fn export_name(self) -> &'static str {
        match self {
            Self::MdeiGather => "MdeiGatherNode",
            Self::IndirectClampSplit => "IndirectClampSplitNode",
            Self::CullMeshBridge => "CullMeshBridgeNode",
            Self::RtDecode => "RtDecodeNode",
            Self::RtPositions => "RtPositionsNode",
            Self::RtTriangles => "RtTrianglesNode",
        }
    }

    pub(crate) const fn expected_record_bytes(self) -> u32 {
        match self {
            Self::MdeiGather => size_of::<MdeiGatherRecord>() as u32,
            Self::IndirectClampSplit => size_of::<IndirectClampRecord>() as u32,
            Self::CullMeshBridge => size_of::<CullMeshRecord>() as u32,
            Self::RtDecode | Self::RtPositions | Self::RtTriangles => size_of::<RtBatchRecord>() as u32,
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

/// Input record for `MdeiGatherNode` (32 bytes, `SV_DispatchGrid` at offset 0).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MdeiGatherRecord {
    pub dispatch_grid: [u32; 3],
    pub job_count: u32,
    pub jobs_offset_dw: u32,
    pub flags: u32,
    pub _pad: [u32; 2],
}

const _: () = {
    assert!(size_of::<MdeiGatherRecord>() == 32);
    assert!(std::mem::offset_of!(MdeiGatherRecord, dispatch_grid) == 0);
    assert!(std::mem::offset_of!(MdeiGatherRecord, job_count) == 12);
    assert!(std::mem::offset_of!(MdeiGatherRecord, jobs_offset_dw) == 16);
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
    pub _pad: u32,
}

const _: () = {
    assert!(size_of::<IndirectClampRecord>() == 48);
    assert!(std::mem::offset_of!(IndirectClampRecord, dispatch_grid) == 0);
    assert!(std::mem::offset_of!(IndirectClampRecord, kind) == 12);
    assert!(std::mem::offset_of!(IndirectClampRecord, max_mesh_1d) == 36);
};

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

/// Flag bits on [`CullMeshRecord::flags`].
pub(crate) const CULL_FLAG_READ_GPU_COUNT: u32 = 1 << 0;
pub(crate) const CULL_FLAG_MESH_NODE_HANDOFF: u32 = 1 << 1;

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
    pub _pad: u32,
}

const _: () = {
    assert!(size_of::<RtBatchRecord>() == 32);
    assert!(std::mem::offset_of!(RtBatchRecord, dispatch_grid) == 0);
    assert!(std::mem::offset_of!(RtBatchRecord, item_count) == 12);
};

/// Descriptor for an Agility 1.620+ Work Graphs Tier 1.1 (`>= 11`) GenericProgram
/// Mesh Node paired with [`CullMeshBridgeNode`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MeshNodeSpec {
    pub program_name: String,
    pub mesh_export: String,
    pub pixel_export: Option<String>,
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
    /// `work_graphs_tier`.
    pub(crate) fn unified(work_graphs_tier: i32) -> Self {
        Self {
            program_name: PROGRAM_NAME.to_owned(),
            work_graphs_tier,
            include_all_nodes: true,
            entrypoints: NodeKind::ALL.to_vec(),
            mesh_nodes: Vec::new(),
        }
    }

    /// Attaches a Tier 1.1 Mesh Node (`D3D12_GENERIC_PROGRAM_DESC`) only when the
    /// target device reports `WorkGraphsTier >= 11` (`WORK_GRAPHS_TIER_1_1`).
    #[allow(dead_code)]
    pub(crate) fn with_mesh_node(mut self, spec: MeshNodeSpec) -> Self {
        if mesh_nodes_supported(self.work_graphs_tier) {
            self.mesh_nodes.push(spec);
        }
        self
    }

    /// Number of `D3D12_STATE_SUBOBJECT` records emitted by [`build_subobject_types`].
    #[allow(dead_code)]
    pub(crate) fn subobject_count(&self) -> usize {
        // DXIL_LIBRARY + GLOBAL_ROOT_SIGNATURE + WORK_GRAPH + N * GENERIC_PROGRAM
        3 + self.mesh_nodes.len()
    }

    /// Ordered `D3D12_STATE_SUBOBJECT_TYPE` sequence matching the live creation path.
    #[allow(dead_code)]
    pub(crate) fn subobject_types(&self) -> Vec<D3D12_STATE_SUBOBJECT_TYPE> {
        let mut out = Vec::with_capacity(self.subobject_count());
        out.push(D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY);
        out.push(D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE);
        for _ in &self.mesh_nodes {
            out.push(D3D12_STATE_SUBOBJECT_TYPE_GENERIC_PROGRAM);
        }
        out.push(D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH);
        out
    }
}

/// Parses `LARP_WORK_GRAPHS=auto|on|off` (default `Mode::Off` until Wave D
/// fixes `RtPositionsNode`/`RtTrianglesNode`/`RtDecodeNode` & `BackingSlot` init
/// race, `V4-A8`; pass `auto` or `on` explicitly to test).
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

struct BackingSlot {
    _resource: Option<ID3D12Resource>,
    gpu_va: u64,
    size_bytes: u64,
    initialized: AtomicBool,
}

impl BackingSlot {
    fn empty() -> Self {
        Self {
            _resource: None,
            gpu_va: 0,
            size_bytes: 0,
            initialized: AtomicBool::new(false),
        }
    }

    fn allocate(device: &ID3D12Device, size_bytes: u64) -> windows::core::Result<Self> {
        if size_bytes == 0 {
            return Ok(Self::empty());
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
        // SAFETY: valid default-heap UAV buffer descriptor for Work Graph backing memory.
        unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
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
            _resource: Some(resource),
            gpu_va,
            size_bytes,
            initialized: AtomicBool::new(false),
        })
    }

    /// Consumes the first-time `INITIALIZE` bit atomically; subsequent binds on
    /// the same queue lane omit `D3D12_SET_WORK_GRAPH_FLAG_INITIALIZE`.
    #[inline]
    fn take_needs_initialize(&self) -> bool {
        !self.initialized.swap(true, Ordering::AcqRel)
    }
}

pub(crate) struct WorkGraphRuntime {
    _state_object: ID3D12StateObject,
    root_sig: ID3D12RootSignature,
    program_id: D3D12_PROGRAM_IDENTIFIER,
    entrypoints: [EntrypointInfo; NodeKind::ALL.len()],
    backing: [BackingSlot; 2],
    mesh_nodes_ready: bool,
}

// SAFETY: D3D12 state objects, root signatures, and committed buffers are free-threaded;
// per-lane `BackingSlot` isolates `GRAPHICS` and `COMPUTE` queue access without locks.
unsafe impl Send for WorkGraphRuntime {}
unsafe impl Sync for WorkGraphRuntime {}

static READY_FLAG: AtomicBool = AtomicBool::new(false);
static RUNTIME: OnceLock<Option<WorkGraphRuntime>> = OnceLock::new();

/// Lock-free telemetry counters indexed by `NodeKind as usize`.
static WG_DISPATCHES: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static WG_RECORDS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static WG_FALLBACKS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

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
    let d: [f64; 6] = std::array::from_fn(|i| WG_DISPATCHES[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let r: [f64; 6] = std::array::from_fn(|i| WG_RECORDS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::debug!(
        "work graphs per frame: mdei {:.1} ({:.1} rec), clamp {:.1} ({:.1} rec), cull-mesh {:.1} ({:.1} rec), rt-dec {:.1}, rt-pos {:.1}, rt-tri {:.1}",
        d[0],
        r[0],
        d[1],
        r[1],
        d[2],
        r[2],
        d[3],
        d[4],
        d[5],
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

/// Compiles [`WORK_GRAPH_HLSL`] to SM 6.8 DXIL library bytecode (`lib_6_8`) via `dxc.exe`.
fn compile_work_graph_dxil(dxc: &Path) -> Option<Vec<u8>> {
    let dir = std::env::temp_dir().join("larp-workgraphs");
    std::fs::create_dir_all(&dir).ok()?;
    let pid = std::process::id();
    let hlsl = dir.join(format!("unified_wg_{pid}.hlsl"));
    let dxil = dir.join(format!("unified_wg_{pid}.dxil"));
    std::fs::write(&hlsl, WORK_GRAPH_HLSL).ok()?;
    let output = std::process::Command::new(dxc)
        .args(["-nologo", "-T", "lib_6_8", "-O3", "-Fo"])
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
        let Ok(device5) = device.cast::<ID3D12Device5>() else {
            tracing::warn!("work graphs: ID3D12Device5 unavailable; falling back cleanly");
            return None;
        };
        let Some(dxc) = find_dxc_exe() else {
            tracing::info!(
                "work graphs: dxc.exe (lib_6_8) not found via LARP_PC_DXC / beside exe; falling back to ExecuteIndirect / Megakernel"
            );
            return None;
        };
        let dxil = compile_work_graph_dxil(&dxc)?;
        match build_runtime(device, &device5, &dxil, tier) {
            Ok(rt) => {
                READY_FLAG.store(true, Ordering::Release);
                tracing::info!(
                    work_graphs_tier = tier,
                    mesh_nodes = rt.mesh_nodes_ready,
                    backing_gfx_kb = rt.backing[0].size_bytes >> 10,
                    backing_cmp_kb = rt.backing[1].size_bytes >> 10,
                    "work graphs: D3D12 Work Graphs 1.0 executable state object ready (LARP_WORK_GRAPHS)"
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
    let blueprint = StateObjectBlueprint::unified(tier);
    let root_sig = create_global_root_signature(device)?;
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

    let dxil_desc = D3D12_DXIL_LIBRARY_DESC {
        DXILLibrary: D3D12_SHADER_BYTECODE {
            pShaderBytecode: dxil.as_ptr().cast(),
            BytecodeLength: dxil.len(),
        },
        NumExports: 0,
        pExports: std::ptr::null(),
    };
    let global_rs_desc = D3D12_GLOBAL_ROOT_SIGNATURE {
        pGlobalRootSignature: std::mem::ManuallyDrop::new(Some(root_sig.clone())),
    };
    let wg_desc = D3D12_WORK_GRAPH_DESC {
        ProgramName: PCWSTR(program_name_w.as_ptr()),
        Flags: if blueprint.include_all_nodes {
            D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES
        } else {
            D3D12_WORK_GRAPH_FLAG_NONE
        },
        NumEntrypoints: ep_ids.len() as u32,
        pEntrypoints: ep_ids.as_ptr(),
        NumExplicitlyDefinedNodes: 0,
        pExplicitlyDefinedNodes: std::ptr::null(),
    };

    let subobjects = [
        D3D12_STATE_SUBOBJECT {
            Type: D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY,
            pDesc: (&raw const dxil_desc).cast(),
        },
        D3D12_STATE_SUBOBJECT {
            Type: D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE,
            pDesc: (&raw const global_rs_desc).cast(),
        },
        D3D12_STATE_SUBOBJECT {
            Type: D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH,
            pDesc: (&raw const wg_desc).cast(),
        },
    ];
    let so_desc = D3D12_STATE_OBJECT_DESC {
        Type: D3D12_STATE_OBJECT_TYPE_EXECUTABLE,
        NumSubobjects: subobjects.len() as u32,
        pSubobjects: subobjects.as_ptr(),
    };

    // SAFETY: all descriptor pointers inside `subobjects` stay live across `CreateStateObject`.
    let state_object: windows::core::Result<ID3D12StateObject> = unsafe { device5.CreateStateObject(&so_desc) };
    // Always release the cloned root signature COM reference held in ManuallyDrop.
    let mut global_rs_desc = global_rs_desc;
    // SAFETY: drops the cloned `ID3D12RootSignature` reference created above.
    unsafe { std::mem::ManuallyDrop::drop(&mut global_rs_desc.pGlobalRootSignature) };
    let state_object = state_object?;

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
            let ok = rec_bytes == 0 || rec_bytes == kind.expected_record_bytes();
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

    Ok(WorkGraphRuntime {
        _state_object: state_object,
        root_sig,
        program_id,
        entrypoints,
        backing: [backing_gfx, backing_cmp],
        mesh_nodes_ready: mesh_nodes_supported(tier),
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

    /// Binds the global root signature and sets the Work Graph executable program
    /// on `list` / `list10`, automatically attaching `INITIALIZE` on the first
    /// execution for `lane`.
    unsafe fn bind_program(
        &self,
        list: &ID3D12GraphicsCommandList,
        list10: &ID3D12GraphicsCommandList10,
        lane: QueueLane,
    ) {
        let slot = &self.backing[lane as usize];
        let set_desc = build_set_program_desc(
            self.program_id,
            slot.gpu_va,
            slot.size_bytes,
            slot.take_needs_initialize(),
        );
        unsafe {
            list.SetComputeRootSignature(&self.root_sig);
            list10.SetProgram(&set_desc);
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
            list10.DispatchGraph(&desc);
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
                _pad: [0; 2],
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
    src_gpu: u64,
    count_gpu: u64,
    dst_gpu: u64,
    budget_gpu: u64,
) -> bool {
    let Some(rt) = WorkGraphRuntime::get() else {
        return false;
    };
    let (Some(list10), Some(ep_idx)) = (list.list10.as_ref(), rt.entrypoint(NodeKind::IndirectClampSplit)) else {
        note_fallback(NodeKind::IndirectClampSplit);
        return false;
    };
    let max_mesh_1d = crate::hostcaps::max_1d_dispatch_mesh_size().max(crate::indirect::PART);
    let rec = IndirectClampRecord {
        dispatch_grid: [records.div_ceil(64).max(1), 1, 1],
        kind,
        stride,
        records,
        args_offset,
        has_count,
        count_offset,
        max_mesh_1d,
        budget_limit: 1u32 << 29,
        _pad: 0,
    };
    let lane = QueueLane::from_compute(list.is_compute_list());
    // SAFETY: open list, immortal `rt`, live caller buffers kept on `list`.
    unsafe {
        rt.bind_program(&list.list, list10, lane);
        list.list.SetComputeRootShaderResourceView(1, src_gpu);
        list.list.SetComputeRootShaderResourceView(2, count_gpu);
        list.list.SetComputeRootUnorderedAccessView(5, dst_gpu);
        list.list.SetComputeRootUnorderedAccessView(6, budget_gpu);
        let desc = build_single_node_dispatch(ep_idx, std::slice::from_ref(&rec));
        list10.DispatchGraph(&desc);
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
        list.list.SetComputeRootShaderResourceView(1, src_count_gpu);
        list.list.SetComputeRootUnorderedAccessView(5, dst_args_gpu);
        let desc = build_single_node_dispatch(ep_idx, std::slice::from_ref(&rec));
        list10.DispatchGraph(&desc);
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

        // Co-launch matching `(items_va, src_base, dst_base)` decode+positions pairs in one multi-node call.
        let mut pos_done = vec![false; pos_batches.len()];
        if let Some(ep_d) = ep_decode {
            for d in decode_batches {
                let d_rec = RtBatchRecord {
                    dispatch_grid: [d.total_groups.max(1), 1, 1],
                    item_count: d.item_count,
                    item_offset_bytes: d.item_offset_bytes,
                    kind: 0,
                    flags: 0,
                    _pad: 0,
                };
                if let Some(ep_p) = ep_pos
                    && let Some((pi, p)) = pos_batches
                        .iter()
                        .enumerate()
                        .find(|(idx, p)| {
                            !pos_done[*idx]
                                && p.items_va == d.items_va
                                && p.src_base == d.src_base
                                && p.dst_base == d.dst_base
                        })
                {
                    pos_done[pi] = true;
                    let p_rec = RtBatchRecord {
                        dispatch_grid: [p.total_groups.max(1), 1, 1],
                        item_count: p.item_count,
                        item_offset_bytes: p.item_offset_bytes,
                        kind: 1,
                        flags: 0,
                        _pad: 0,
                    };
                    bind_io(d.items_va, d.src_base, d.dst_base);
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
                    list10.DispatchGraph(&desc);
                    WG_DISPATCHES[NodeKind::RtDecode as usize].fetch_add(1, Ordering::Relaxed);
                    WG_RECORDS[NodeKind::RtDecode as usize].fetch_add(u64::from(d.item_count), Ordering::Relaxed);
                    WG_DISPATCHES[NodeKind::RtPositions as usize].fetch_add(1, Ordering::Relaxed);
                    WG_RECORDS[NodeKind::RtPositions as usize].fetch_add(u64::from(p.item_count), Ordering::Relaxed);
                } else {
                    bind_io(d.items_va, d.src_base, d.dst_base);
                    let desc = build_single_node_dispatch(ep_d, std::slice::from_ref(&d_rec));
                    list10.DispatchGraph(&desc);
                    WG_DISPATCHES[NodeKind::RtDecode as usize].fetch_add(1, Ordering::Relaxed);
                    WG_RECORDS[NodeKind::RtDecode as usize].fetch_add(u64::from(d.item_count), Ordering::Relaxed);
                }
            }
        }
        if let Some(ep_p) = ep_pos {
            for (pi, p) in pos_batches.iter().enumerate() {
                if pos_done[pi] {
                    continue;
                }
                let p_rec = RtBatchRecord {
                    dispatch_grid: [p.total_groups.max(1), 1, 1],
                    item_count: p.item_count,
                    item_offset_bytes: p.item_offset_bytes,
                    kind: 1,
                    flags: 0,
                    _pad: 0,
                };
                bind_io(p.items_va, p.src_base, p.dst_base);
                let desc = build_single_node_dispatch(ep_p, std::slice::from_ref(&p_rec));
                list10.DispatchGraph(&desc);
                WG_DISPATCHES[NodeKind::RtPositions as usize].fetch_add(1, Ordering::Relaxed);
                WG_RECORDS[NodeKind::RtPositions as usize].fetch_add(u64::from(p.item_count), Ordering::Relaxed);
            }
        }
    }
    true
}

/// One pre-grouped RT `TRIANGLES` batch descriptor passed from `rt.rs`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RtTrianglesDispatch {
    pub items_va: u64,
    pub vb_base: u64,
    pub ib_base: u64,
    pub tf_base: u64,
    pub uav_base: u64,
    pub item_count: u32,
    pub total_groups: u32,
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
    let lane = QueueLane::from_compute(list.is_compute_list());
    // SAFETY: open list, immortal `rt`, live geometry & position-pool buffers kept by `list`.
    unsafe {
        rt.bind_program(&list.list, list10, lane);
        let mut last_vb = u64::MAX;
        let mut last_ib = u64::MAX;
        let mut last_tf = u64::MAX;
        let mut last_uav = u64::MAX;
        for b in batches {
            list.list.SetComputeRootShaderResourceView(1, b.items_va);
            if b.vb_base != last_vb {
                list.list.SetComputeRootShaderResourceView(2, b.vb_base);
                last_vb = b.vb_base;
            }
            if b.ib_base != last_ib {
                list.list.SetComputeRootShaderResourceView(3, b.ib_base);
                last_ib = b.ib_base;
            }
            if b.tf_base != last_tf {
                list.list.SetComputeRootShaderResourceView(4, b.tf_base);
                last_tf = b.tf_base;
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
                _pad: 0,
            };
            let desc = build_single_node_dispatch(ep_idx, std::slice::from_ref(&rec));
            list10.DispatchGraph(&desc);
            WG_DISPATCHES[NodeKind::RtTriangles as usize].fetch_add(1, Ordering::Relaxed);
            WG_RECORDS[NodeKind::RtTriangles as usize].fetch_add(u64::from(b.item_count), Ordering::Relaxed);
        }
    }
    true
}

/// SM 6.8 HLSL Work Graph 1.0 library defining all 6 broadcasting nodes.
/// Compiled via `dxc.exe -T lib_6_8 -O3` when `LARP_WORK_GRAPHS` activates on a
/// Tier 1.0+ GPU; never invoked on older GPUs.
pub(crate) const WORK_GRAPH_HLSL: &str = r#"
// Unified ButterCreme D3D12 Work Graphs 1.0 library (`V3-6.3`).
// Global root signature: b0 (8 dwords), t0..t3 (root SRVs), u0..u1 (root UAVs).

ByteAddressBuffer g_src0 : register(t0);
ByteAddressBuffer g_src1 : register(t1);
ByteAddressBuffer g_src2 : register(t2);
ByteAddressBuffer g_src3 : register(t3);
RWByteAddressBuffer g_dst0 : register(u0);
RWByteAddressBuffer g_dst1 : register(u1);

struct MdeiGatherRecord {
    uint3 dispatch_grid : SV_DispatchGrid;
    uint job_count;
    uint jobs_offset_dw;
    uint flags;
    uint2 _pad;
};

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(65535, 1, 1)]
[NumThreads(64, 1, 1)]
void MdeiGatherNode(
    DispatchNodeInputRecord<MdeiGatherRecord> input,
    uint3 tid : SV_DispatchThreadID)
{
    MdeiGatherRecord rec = input.Get();
    if (tid.x >= rec.job_count) return;
    uint jb = (rec.jobs_offset_dw + tid.x * 5u) * 4u;
    uint dst_dw = g_src1.Load(jb);
    uint src_dw = g_src1.Load(jb + 4u);
    uint prefix_dw = g_src1.Load(jb + 8u);
    uint prefix_len = g_src1.Load(jb + 12u);
    uint args_len = g_src1.Load(jb + 16u);
    uint i;
    for (i = 0u; i < prefix_len; ++i) {
        g_dst0.Store((dst_dw + i) * 4u, g_src1.Load((prefix_dw + i) * 4u));
    }
    for (i = 0u; i < args_len; ++i) {
        g_dst0.Store((dst_dw + prefix_len + i) * 4u, g_src0.Load((src_dw + i) * 4u));
    }
}

struct IndirectClampRecord {
    uint3 dispatch_grid : SV_DispatchGrid;
    uint kind;
    uint stride;
    uint records;
    uint args_offset;
    uint has_count;
    uint count_offset;
    uint max_mesh_1d;
    uint budget_limit;
    uint _pad;
};

static const uint WG_SPLIT = 8u;
static const uint WG_PART = 65535u;

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(65535, 1, 1)]
[NumThreads(64, 1, 1)]
void IndirectClampSplitNode(
    DispatchNodeInputRecord<IndirectClampRecord> input,
    uint3 id : SV_DispatchThreadID)
{
    IndirectClampRecord rec = input.Get();
    uint eff_count = rec.records;
    if ((rec.has_count & 1u) != 0u) {
        eff_count = min(eff_count, g_src1.Load(rec.count_offset));
    }
    if (id.x >= eff_count) return;
    uint stride_words = rec.stride / 4u;
    uint src_at = (rec.args_offset / 4u) + id.x * stride_words;
    uint dst_at = id.x * stride_words;

    // Zero-GS TOPO(19) rect expansion fast path.
    if ((rec.has_count & 48u) != 0u) {
        uint vcount = (g_src0.Load(src_at * 4u) / 3u) * 6u;
        uint icount = g_src0.Load((src_at + 1u) * 4u);
        uint svert = (g_src0.Load((src_at + 2u) * 4u) / 3u) * 6u;
        if ((rec.has_count & 32u) != 0u) {
            uint d4 = id.x * 4u;
            g_dst0.Store(d4 * 4u, vcount);
            g_dst0.Store((d4 + 1u) * 4u, icount);
            g_dst0.Store((d4 + 2u) * 4u, svert);
            g_dst0.Store((d4 + 3u) * 4u, g_src0.Load((src_at + 4u) * 4u));
        } else {
            g_dst0.Store(dst_at * 4u, vcount);
            g_dst0.Store((dst_at + 1u) * 4u, icount);
            g_dst0.Store((dst_at + 2u) * 4u, svert);
            g_dst0.Store((dst_at + 3u) * 4u, g_src0.Load((src_at + 3u) * 4u));
            for (uint off = 4u; off < stride_words; ++off) {
                g_dst0.Store((dst_at + off) * 4u, g_src0.Load((src_at + off) * 4u));
            }
        }
        return;
    }

    uint budget = rec.budget_limit;
    if (rec.kind <= 1u) {
        uint count = g_src0.Load(src_at * 4u);
        uint instances = min(g_src0.Load((src_at + 1u) * 4u), (1u << 26) / max(count, 1u));
        uint cost = count * instances;
        uint before = 0u;
        g_dst1.InterlockedAdd(0u, cost, before);
        bool over = (before >= budget) || (cost > budget - before);
        g_dst0.Store(dst_at * 4u, over ? 0u : count);
        g_dst0.Store((dst_at + 1u) * 4u, over ? 0u : instances);
        for (uint off = 2u; off < stride_words; ++off) {
            g_dst0.Store((dst_at + off) * 4u, g_src0.Load((src_at + off) * 4u));
        }
    } else if (rec.kind == 2u) {
        uint3 given = g_src0.Load3(src_at * 4u);
        uint3 g = uint3(0u, 0u, 0u);
        bool split = (rec.has_count & 4u) != 0u;
        if (given.y <= WG_PART && given.z <= WG_PART) {
            g = uint3(min(given.x, WG_PART), given.y, given.z);
            if (split && g.y <= 1u && g.z <= 1u && given.x <= WG_SPLIT * WG_PART) {
                g.x = given.x;
            }
        }
        uint cost = (g.x == 0u || g.y == 0u || g.z == 0u) ? 0u : min(g.x * g.y * g.z * 64u, budget + 1u);
        uint before = 0u;
        g_dst1.InterlockedAdd(0u, cost, before);
        if (before >= budget || cost > budget - before) g = uint3(0u, 0u, 0u);
        if (split) {
            for (uint p = 0u; p < WG_SPLIT; ++p) {
                uint lo = p * WG_PART;
                uint x = g.x > lo ? min(g.x - lo, WG_PART) : 0u;
                g_dst0.Store3((dst_at + p * 3u) * 4u, uint3(x, g.y, g.z));
            }
            return;
        }
        g_dst0.Store3(dst_at * 4u, g);
        for (uint off = 3u; off < stride_words; ++off) {
            g_dst0.Store((dst_at + off) * 4u, g_src0.Load((src_at + off) * 4u));
        }
    } else {
        uint3 g = g_src0.Load3(src_at * 4u);
        if (g.x > rec.max_mesh_1d) g = uint3(0u, 0u, 0u);
        g = uint3(g.x, min(g.y, 1u), min(g.z, 1u));
        uint cost = g.x * g.y * g.z * 128u;
        uint before = 0u;
        g_dst1.InterlockedAdd(0u, cost, before);
        if (before >= budget || cost > budget - before) g = uint3(0u, 0u, 0u);
        g_dst0.Store3(dst_at * 4u, g);
        for (uint off = 3u; off < stride_words; ++off) {
            g_dst0.Store((dst_at + off) * 4u, g_src0.Load((src_at + off) * 4u));
        }
    }
}

struct CullMeshRecord {
    uint3 dispatch_grid : SV_DispatchGrid;
    uint meshlet_count;
    uint max_mesh_1d;
    uint dst_offset_dw;
    uint src_offset_dw;
    uint flags;
};

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(65535, 1, 1)]
[NumThreads(1, 1, 1)]
void CullMeshBridgeNode(DispatchNodeInputRecord<CullMeshRecord> input)
{
    CullMeshRecord rec = input.Get();
    uint count = ((rec.flags & 1u) != 0u) ? g_src0.Load(rec.src_offset_dw * 4u) : rec.meshlet_count;
    if (count > rec.max_mesh_1d) count = 0u;
    g_dst0.Store3(rec.dst_offset_dw * 4u, uint3(count, 1u, 1u));
}

struct RtBatchRecord {
    uint3 dispatch_grid : SV_DispatchGrid;
    uint item_count;
    uint item_offset_bytes;
    uint kind;
    uint flags;
    uint _pad;
};

uint wg_u16at(uint o, uint bias, uint src_bytes) {
    if (o + 2u > src_bytes) return 0u;
    uint a = bias + o;
    uint w = g_src1.Load(a & ~3u);
    return (w >> ((a & 2u) * 8u)) & 0xFFFFu;
}

uint3 wg_corners(uint t, uint triangles, uint bias, uint limit, uint first, uint words, uint blocks, uint swap, uint src_bytes) {
    if (t >= triangles || t >= words) return uint3(0u, 0u, 0u);
    if (first + 4u * t + 4u > src_bytes) return uint3(0u, 0u, 0u);
    uint tri = g_src1.Load(bias + first + 4u * t);
    uint mid = tri >> 21;
    if (mid >= blocks || 12u + 16u * mid + 8u > src_bytes) return uint3(0u, 0u, 0u);
    uint2 rec = g_src1.Load2(bias + 12u + 16u * mid);
    uint base = (((rec.x >> 14) & 1u) << 16) | (rec.y & 0xFFFFu);
    uint at = first + 4u * words;
    if (at > src_bytes) return uint3(0u, 0u, 0u);
    uint c0 = tri & 0x7Fu;
    uint c1 = (tri >> 7) & 0x7Fu;
    uint c2 = (tri >> 14) & 0x7Fu;
    if (swap != 0u) { uint c = c0; c0 = c2; c2 = c; }
    uint3 v = uint3(
        wg_u16at(at + 2u * (base + c0), bias, src_bytes),
        wg_u16at(at + 2u * (base + c1), bias, src_bytes),
        wg_u16at(at + 2u * (base + c2), bias, src_bytes)
    );
    if (limit != 0u && (v.x >= limit || v.y >= limit || v.z >= limit)) return uint3(0u, 0u, 0u);
    return v;
}

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(65535, 1, 1)]
[NumThreads(64, 1, 1)]
void RtDecodeNode(
    DispatchNodeInputRecord<RtBatchRecord> input,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    RtBatchRecord rec = input.Get();
    uint lo = 0u;
    uint hi = rec.item_count;
    while (lo + 1u < hi) {
        uint mid = (lo + hi) >> 1;
        uint gs = g_src0.Load(rec.item_offset_bytes + mid * 32u + 20u);
        if (gs <= gid.x) lo = mid; else hi = mid;
    }
    uint4 a = g_src0.Load4(rec.item_offset_bytes + lo * 32u);
    uint4 b = g_src0.Load4(rec.item_offset_bytes + lo * 32u + 16u);
    if (gid.x < b.y || gid.x >= b.z) return;
    uint t0 = ((gid.x - b.y) * 64u + gtid.x) * 2u;
    uint triangles = a.x;
    if (t0 >= triangles) return;
    uint swap = a.y & 1u;
    uint src_bytes = a.y >> 1;
    uint bias = a.z;
    uint limit = a.w;
    uint dst_off = b.x;
    if (src_bytes < 12u) return;
    uint3 h = g_src1.Load3(bias);
    uint words = h.x;
    uint blocks = h.y;
    uint first = 12u + 16u * blocks;
    uint3 p0 = wg_corners(t0, triangles, bias, limit, first, words, blocks, swap, src_bytes);
    uint3 p1 = wg_corners(t0 + 1u, triangles, bias, limit, first, words, blocks, swap, src_bytes);
    uint3 packed = uint3(p0.x | (p0.y << 16), p0.z | (p1.x << 16), p1.y | (p1.z << 16));
    uint out_at = dst_off + 6u * t0;
    if (t0 + 1u < triangles) {
        g_dst0.Store3(out_at, packed);
    } else {
        g_dst0.Store(out_at, packed.x);
        g_dst0.Store(out_at + 4u, p0.z);
    }
}

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(65535, 1, 1)]
[NumThreads(64, 1, 1)]
void RtPositionsNode(
    DispatchNodeInputRecord<RtBatchRecord> input,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    RtBatchRecord rec = input.Get();
    uint lo = 0u;
    uint hi = rec.item_count;
    while (lo + 1u < hi) {
        uint mid = (lo + hi) >> 1;
        uint gs = g_src0.Load(rec.item_offset_bytes + mid * 32u + 20u);
        if (gs <= gid.x) lo = mid; else hi = mid;
    }
    uint4 a = g_src0.Load4(rec.item_offset_bytes + lo * 32u);
    uint4 b = g_src0.Load4(rec.item_offset_bytes + lo * 32u + 16u);
    if (gid.x < b.y || gid.x >= b.z) return;
    uint vi = (gid.x - b.y) * 64u + gtid.x;
    if (vi >= a.x) return;
    uint off = a.z + vi * a.y;
    uint2 q = g_src1.Load2(off);
    float3 p = float3(
        (float)((int)(q.x << 16) >> 16) * (1.0f / 32767.0f),
        (float)((int)q.x >> 16) * (1.0f / 32767.0f),
        (float)((int)(q.y << 16) >> 16) * (1.0f / 32767.0f)
    );
    if (a.w != 0u && any(!isfinite(p))) p = float3(0.0f, 0.0f, 0.0f);
    g_dst0.Store3(b.x + vi * 12u, asuint(p));
}

float3 wg_vertex_pos(uint i, uint fmt, uint stride, uint vertices, uint vbias) {
    if (i >= vertices) return float3(0.0f, 0.0f, 0.0f);
    uint at = vbias + i * stride;
    if (fmt == 6u) {
        return asfloat(g_src1.Load3(at));
    }
    if (fmt == 10u || fmt == 13u) {
        uint2 h = g_src1.Load2(at);
        return float3(f16tof32(h.x), f16tof32(h.x >> 16), f16tof32(h.y));
    }
    uint2 q = g_src1.Load2(at);
    return float3(
        (float)((int)(q.x << 16) >> 16) * (1.0f / 32767.0f),
        (float)((int)q.x >> 16) * (1.0f / 32767.0f),
        (float)((int)(q.y << 16) >> 16) * (1.0f / 32767.0f)
    );
}

uint wg_index_at(uint i, uint idx_size, uint ibias) {
    if (idx_size == 0u) return i;
    if (idx_size == 4u) return g_src2.Load(ibias + i * 4u);
    uint a = ibias + i * 2u;
    uint w = g_src2.Load(a & ~3u);
    return (w >> ((a & 2u) * 8u)) & 0xFFFFu;
}

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(65535, 1, 1)]
[NumThreads(64, 1, 1)]
void RtTrianglesNode(
    DispatchNodeInputRecord<RtBatchRecord> input,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    RtBatchRecord rec = input.Get();
    uint lo = 0u;
    uint hi = rec.item_count;
    while (lo + 1u < hi) {
        uint mid = (lo + hi) >> 1;
        uint gs = g_src0.Load(rec.item_offset_bytes + mid * 64u + 52u);
        if (gs <= gid.x) lo = mid; else hi = mid;
    }
    uint base = rec.item_offset_bytes + lo * 64u;
    uint4 a = g_src0.Load4(base);
    uint4 b = g_src0.Load4(base + 16u);
    uint4 c = g_src0.Load4(base + 32u);
    uint4 d = g_src0.Load4(base + 48u);
    if (gid.x < d.y || gid.x >= d.z) return;
    uint local_tid = (gid.x - d.y) * 64u + gtid.x;
    uint triangles = a.x;
    uint first = a.y;
    uint geometry = a.z;
    uint geometries = a.w;
    uint uav_off = d.x;
    if (local_tid == 0u) {
        if (geometry == 0u) g_dst0.Store(uav_off, geometries);
        g_dst0.Store(uav_off + 4u * (geometry + 1u), first);
        if (geometry + 1u == geometries) g_dst0.Store(uav_off + 4u * (geometries + 1u), first + triangles);
    }
    float4 r0 = float4(1, 0, 0, 0), r1 = float4(0, 1, 0, 0), r2 = float4(0, 0, 1, 0);
    if (c.z != 0u) {
        r0 = asfloat(g_src3.Load4(c.w));
        r1 = asfloat(g_src3.Load4(c.w + 16u));
        r2 = asfloat(g_src3.Load4(c.w + 32u));
    }
    uint header = 4u * (geometries + 2u);
    for (uint t = local_tid; t < triangles; t += d.w) {
        uint i0 = wg_index_at(t * 3u, c.x, c.y);
        uint i1 = wg_index_at(t * 3u + 1u, c.x, c.y);
        uint i2 = wg_index_at(t * 3u + 2u, c.x, c.y);
        float3 v0 = wg_vertex_pos(i0, b.x, b.y, b.z, b.w);
        float3 v1 = wg_vertex_pos(i1, b.x, b.y, b.z, b.w);
        float3 v2 = wg_vertex_pos(i2, b.x, b.y, b.z, b.w);
        if (c.z != 0u) {
            v0 = float3(dot(r0, float4(v0, 1)), dot(r1, float4(v0, 1)), dot(r2, float4(v0, 1)));
            v1 = float3(dot(r0, float4(v1, 1)), dot(r1, float4(v1, 1)), dot(r2, float4(v1, 1)));
            v2 = float3(dot(r0, float4(v2, 1)), dot(r1, float4(v2, 1)), dot(r2, float4(v2, 1)));
        }
        uint out_at = uav_off + header + 36u * (first + t);
        g_dst0.Store3(out_at, asuint(v0));
        g_dst0.Store3(out_at + 12u, asuint(v1));
        g_dst0.Store3(out_at + 24u, asuint(v2));
    }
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
        // Tier 1.0 ignores Tier 1.1 Mesh Nodes gracefully.
        assert!(bp_1_0.mesh_nodes.is_empty());
        assert_eq!(bp_1_0.subobject_count(), 3);
        assert_eq!(
            bp_1_0.subobject_types(),
            vec![
                D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY,
                D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE,
                D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH,
            ]
        );
        assert_eq!(bp_1_0.entrypoints.len(), 6);

        let bp_1_1 = StateObjectBlueprint::unified(crate::hostcaps::WORK_GRAPHS_TIER_1_1).with_mesh_node(
            MeshNodeSpec {
                program_name: "CullMeshDraw".into(),
                mesh_export: "MeshMain".into(),
                pixel_export: Some("PixelMain".into()),
            },
        );
        assert_eq!(bp_1_1.mesh_nodes.len(), 1);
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
                _pad: [0; 2],
            },
            MdeiGatherRecord {
                dispatch_grid: [2, 1, 1],
                job_count: 100,
                jobs_offset_dw: 1016,
                flags: 0,
                _pad: [0; 2],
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
            _pad: 0,
        };
        let rt_pos = RtBatchRecord {
            dispatch_grid: [12, 1, 1],
            item_count: 9,
            item_offset_bytes: 0,
            kind: 1,
            flags: 0,
            _pad: 0,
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
    fn backing_slot_initializes_once_and_hlsl_declares_all_six_nodes() {
        let slot = BackingSlot::empty();
        assert!(slot.take_needs_initialize());
        assert!(!slot.take_needs_initialize());
        assert!(!slot.take_needs_initialize());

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
}
