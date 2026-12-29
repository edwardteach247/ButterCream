//! Tier-B lazy SoA compute mesh expansion -> pull VS fallback (`<0.2%` of title shaders:
//! LDS / `PSG1` per-primitive outputs / `>256` prims).
//!
//! ## Zero-Cost Modern GPU Guarantee
//! [`MeshExpandRing`] lives inside a lazy [`OnceLock`]: **0 bytes allocated** on every
//! RTX 20–50 / RDNA 2–4 / Intel Arc GPU, and 0 bytes even on Pascal when Tier-A
//! (`MeshCorner`) covers 100% of active scene shaders!
//!
//! ## Clean-Room GPL-3.0-or-Later Design
//! - `gabztoo/LumeGX-RDNA1`: SoA coalesced vertex/primitive/index ping-pong planes.
//! - `BluTiger/larp-amd-rdna1` (`e51ce75`): 256-byte aligned indirect command slots and
//!   stage-scoped Enhanced Global Barriers (`SYNC_COMPUTE_SHADING -> SYNC_VERTEX_SHADING`).
//! - `bymsec/victory-rx580`: `mesh_emu_meta` atomic counter (`[verts, prims, indices, overflow]`).
//! - `balci3/Vice-Pascal` (`[CLEAN-ROOM ONLY]`): VRAM-scaled ping-pong halves (`32 MiB`
//!   total on `<= 4.5 GiB`, `80 MiB` total on `<= 8.5 GiB`, `160 MiB` total on `>= 10 GiB`)
//!   and **per-command-list epoch reset** (`MeshListEpoch`) so concurrent recording lists
//!   never share mutable cursors (prevents NVIDIA `560-59x` `nvwgf2umx.dll+0x6c0aea` AVs).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
use windows::Win32::Graphics::Direct3D12::*;

use crate::host::HostList;

/// VRAM threshold (`<= 4.5 GiB`) selecting `2 x 16 MiB = 32 MiB` ping-pong halves.
pub const ULTRA_LOW_VRAM_THRESHOLD_MB: u32 = 4_608;
/// VRAM threshold (`<= 8.5 GiB`) selecting `2 x 40 MiB = 80 MiB` ping-pong halves.
pub const LOW_VRAM_THRESHOLD_MB: u32 = 8_704;
/// VRAM threshold (`>= 10 GiB`) selecting `2 x 80 MiB = 160 MiB` ping-pong halves.
pub const HIGH_VRAM_THRESHOLD_MB: u32 = 10_240;

pub const RING_HALF_BYTES_ULTRA_LOW_VRAM: u64 = 16 << 20;
pub const RING_HALF_BYTES_LOW_VRAM: u64 = 40 << 20;
pub const RING_HALF_BYTES_HIGH_VRAM: u64 = 80 << 20;

/// 256-byte alignment for indirect command slots (`73-larp-amd-rdna1 e51ce75`).
pub const INDIRECT_CMD_ALIGN: u64 = 256;
/// Indirect command ring per ping-pong half (`512 KiB = 2,048 x 256B` slots).
pub const INDIRECT_CMD_HALF_BYTES: u64 = 2_048 * INDIRECT_CMD_ALIGN;

/// `mesh_emu_meta` atomic counter words per draw slot (`[verts, prims, indices, overflow]`).
pub const META_WORDS_PER_SLOT: u32 = 4;
pub const META_SLOT_BYTES: u64 = (META_WORDS_PER_SLOT as u64) * 4;
pub const META_HALF_BYTES: u64 = 2_048 * META_SLOT_BYTES;

/// Pure sizing rule: `16 MiB` per half (`32 MiB` total) on `1..=4.5 GiB` VRAM,
/// `40 MiB` per half (`80 MiB` total) on `4.5..10 GiB` (or unknown `0`), and
/// `80 MiB` per half (`160 MiB` total) on `>= 10 GiB` VRAM.
#[inline]
pub const fn ring_half_bytes_for_vram_mb(vram_mb: u32) -> u64 {
    if vram_mb >= HIGH_VRAM_THRESHOLD_MB {
        RING_HALF_BYTES_HIGH_VRAM
    } else if vram_mb > 0 && vram_mb <= ULTRA_LOW_VRAM_THRESHOLD_MB {
        RING_HALF_BYTES_ULTRA_LOW_VRAM
    } else {
        let _ = LOW_VRAM_THRESHOLD_MB;
        RING_HALF_BYTES_LOW_VRAM
    }
}

/// Stage-scoped Enhanced Global Barrier ordering Tier-B compute expansion writes
/// before pull-VS SRV reads and indirect argument fetch.
#[inline]
pub const fn cs_to_vs_global_barrier() -> D3D12_GLOBAL_BARRIER {
    D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        SyncAfter: D3D12_BARRIER_SYNC(
            D3D12_BARRIER_SYNC_VERTEX_SHADING.0 | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0,
        ),
        AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        AccessAfter: D3D12_BARRIER_ACCESS(
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0,
        ),
    }
}

/// Stage-scoped Enhanced Global Barrier ordering a prior pull-VS read (or prior
/// CS write on a reused ping-pong half) before the first Tier-B compute expansion
/// write on a command list.
#[inline]
pub const fn vs_to_cs_reuse_barrier() -> D3D12_GLOBAL_BARRIER {
    D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC(
            D3D12_BARRIER_SYNC_VERTEX_SHADING.0 | D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
        ),
        SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        AccessBefore: D3D12_BARRIER_ACCESS(
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
        ),
        AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
    }
}

/// Records a single global Enhanced Barrier onto `list7`.
fn emit_global_barrier(list7: &ID3D12GraphicsCommandList7, barrier: D3D12_GLOBAL_BARRIER) {
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_GLOBAL,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 {
            pGlobalBarriers: &barrier,
        },
    };
    // SAFETY: `barrier` lives on the stack for the duration of `Barrier`.
    unsafe {
        list7.Barrier(&[group]);
    }
}

/// Records the stage-scoped `SYNC_COMPUTE_SHADING -> SYNC_VERTEX_SHADING | EXECUTE_INDIRECT`
/// Enhanced Global Barrier onto `list7`.
pub fn emit_cs_to_vs_barrier(list7: &ID3D12GraphicsCommandList7) {
    emit_global_barrier(list7, cs_to_vs_global_barrier());
}

/// Root-signature binding surface for the lowered Tier-B `cs_6_6` expansion shader
/// (in `space1`, before appending `space2` `u0`/`u1` scratch UAVs).
#[derive(Clone, Debug, Default)]
pub struct ExpandedCsBindings {
    pub user_data_dwords: u32,
    pub user_data_reg: u8,
    pub user_data: Vec<larp_shader::emit::UserData>,
    pub root_cbvs: Vec<u8>,
    pub root_srvs: Vec<u8>,
    pub root_uavs: Vec<u8>,
    pub static_samplers: Vec<larp_shader::emit::StaticSampler>,
    pub global_samplers_mask: u32,
}

/// Lowered Tier-B artifact produced by `larp_shader::emit::legacy::mesh_expand`.
#[derive(Clone, Debug)]
pub struct ExpandedMeshArtifact {
    pub cs_dxil: Vec<u8>,
    pub vs_dxil: Vec<u8>,
    pub ps_dxil: Option<Vec<u8>>,
    pub cs_bindings: ExpandedCsBindings,
    pub max_vertices: u32,
    pub max_primitives: u32,
    pub threads_per_group: u32,
    pub record_bytes_per_group: u32,
}

/// Compiled Tier-B compute-expansion + pull-VS pipeline pair stored in `MeshExec::ExpandedCs`.
///
/// ABI (`larp_shader::emit::legacy::mesh_expand`):
/// - `cs_root`: original mesh-stage bindings (`space1`, `VISIBILITY_ALL`) +
///   `u0, space2` (`SLOT_MESH_RECORDS`, root UAV) at `cs_records_param` +
///   `u1, space2` (`SLOT_MESH_META`, root UAV, zeroed `base_dword = 0`) at `cs_meta_param`.
/// - `root` (also stored in `HostPipeline::root`):
///   `t0, space2` (`SLOT_MESH_SRV`, root SRV, `VISIBILITY_VERTEX`) at `vs_srv_param` +
///   optional pixel-stage bindings (`space1`, `VISIBILITY_PIXEL`).
pub struct ExpandedMeshPipe {
    pub cs_pso: ID3D12PipelineState,
    pub vs_pso: ID3D12PipelineState,
    pub cs_root: ID3D12RootSignature,
    pub root: ID3D12RootSignature,
    pub cs_records_param: u32,
    pub cs_meta_param: u32,
    pub vs_srv_param: u32,
    pub cs_user_data: Vec<larp_shader::emit::UserData>,
    pub cs_biased: [u64; 4],
    pub max_vertices: u32,
    pub max_primitives: u32,
    pub threads_per_group: u32,
    pub record_bytes_per_group: u32,
}

// SAFETY: D3D12 COM objects are free-threaded; all metadata fields are immutable.
unsafe impl Send for ExpandedMeshPipe {}
// SAFETY: as above.
unsafe impl Sync for ExpandedMeshPipe {}

/// Stage 0 counters for Tier-B (`ExpandedCs`) draws and ring-reuse barrier elision.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TierBStats {
    pub draws: u64,
    pub indirect_draws: u64,
    pub barriers_saved: u64,
    pub wraps: u64,
    pub direct_batches: u64,
    pub direct_batched_draws: u64,
    pub direct_cs_to_vs_saved: u64,
    pub indirect_batches: u64,
    pub indirect_batched_draws: u64,
    pub indirect_cs_to_vs_saved: u64,
    pub indirect_solo_fast: u64,
}

static TIER_B_DRAWS: AtomicU64 = AtomicU64::new(0);
static TIER_B_INDIRECT_DRAWS: AtomicU64 = AtomicU64::new(0);
static TIER_B_BARRIERS_SAVED: AtomicU64 = AtomicU64::new(0);
static TIER_B_WRAPS: AtomicU64 = AtomicU64::new(0);
static TIER_B_DIRECT_BATCHES: AtomicU64 = AtomicU64::new(0);
static TIER_B_DIRECT_BATCHED_DRAWS: AtomicU64 = AtomicU64::new(0);
static TIER_B_DIRECT_CS_TO_VS_SAVED: AtomicU64 = AtomicU64::new(0);
static TIER_B_INDIRECT_BATCHES: AtomicU64 = AtomicU64::new(0);
static TIER_B_INDIRECT_BATCHED_DRAWS: AtomicU64 = AtomicU64::new(0);
static TIER_B_INDIRECT_CS_TO_VS_SAVED: AtomicU64 = AtomicU64::new(0);
static TIER_B_INDIRECT_SOLO_FAST: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(crate) fn note_tier_b_direct_batch(draws: u64, saved_cs_to_vs: u64) {
    TIER_B_DIRECT_BATCHES.fetch_add(1, Ordering::Relaxed);
    TIER_B_DIRECT_BATCHED_DRAWS.fetch_add(draws, Ordering::Relaxed);
    TIER_B_DIRECT_CS_TO_VS_SAVED.fetch_add(saved_cs_to_vs, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_tier_b_indirect_batch(draws: u64, saved_cs_to_vs: u64) {
    TIER_B_INDIRECT_BATCHES.fetch_add(1, Ordering::Relaxed);
    TIER_B_INDIRECT_BATCHED_DRAWS.fetch_add(draws, Ordering::Relaxed);
    TIER_B_INDIRECT_CS_TO_VS_SAVED.fetch_add(saved_cs_to_vs, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_tier_b_indirect_solo() {
    TIER_B_INDIRECT_SOLO_FAST.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_tier_b_draw(indirect: bool, saved_reuse_barrier: bool, wrapped: bool) {
    let draws = TIER_B_DRAWS.fetch_add(1, Ordering::Relaxed) + 1;
    if indirect {
        TIER_B_INDIRECT_DRAWS.fetch_add(1, Ordering::Relaxed);
    }
    if saved_reuse_barrier {
        TIER_B_BARRIERS_SAVED.fetch_add(1, Ordering::Relaxed);
    }
    if wrapped {
        TIER_B_WRAPS.fetch_add(1, Ordering::Relaxed);
    }
    if draws.is_multiple_of(50_000) {
        let s = tier_b_stats();
        let (ta, tb) = crate::legacy::tier_counts();
        tracing::info!(
            tier_a_built = ta,
            tier_b_built = tb,
            draws = s.draws,
            indirect = s.indirect_draws,
            barriers_saved = s.barriers_saved,
            wraps = s.wraps,
            direct_batches = s.direct_batches,
            direct_batched_draws = s.direct_batched_draws,
            direct_cs_to_vs_saved = s.direct_cs_to_vs_saved,
            indirect_batches = s.indirect_batches,
            indirect_batched_draws = s.indirect_batched_draws,
            indirect_cs_to_vs_saved = s.indirect_cs_to_vs_saved,
            indirect_solo_fast = s.indirect_solo_fast,
            "legacy Tier-B ExpandedCs stats"
        );
    }
}

/// Snapshot of live Tier-B dispatch and reuse-barrier elision counters.
#[inline]
pub fn tier_b_stats() -> TierBStats {
    TierBStats {
        draws: TIER_B_DRAWS.load(Ordering::Relaxed),
        indirect_draws: TIER_B_INDIRECT_DRAWS.load(Ordering::Relaxed),
        barriers_saved: TIER_B_BARRIERS_SAVED.load(Ordering::Relaxed),
        wraps: TIER_B_WRAPS.load(Ordering::Relaxed),
        direct_batches: TIER_B_DIRECT_BATCHES.load(Ordering::Relaxed),
        direct_batched_draws: TIER_B_DIRECT_BATCHED_DRAWS.load(Ordering::Relaxed),
        direct_cs_to_vs_saved: TIER_B_DIRECT_CS_TO_VS_SAVED.load(Ordering::Relaxed),
        indirect_batches: TIER_B_INDIRECT_BATCHES.load(Ordering::Relaxed),
        indirect_batched_draws: TIER_B_INDIRECT_BATCHED_DRAWS.load(Ordering::Relaxed),
        indirect_cs_to_vs_saved: TIER_B_INDIRECT_CS_TO_VS_SAVED.load(Ordering::Relaxed),
        indirect_solo_fast: TIER_B_INDIRECT_SOLO_FAST.load(Ordering::Relaxed),
    }
}

/// Slot reservation returned by [`MeshListEpoch::alloc_direct_slot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectSlot {
    pub rec_off: u64,
    pub meta_off: u64,
    pub needs_reuse_barrier: bool,
    pub wrapped: bool,
}

/// Per-command-list epoch allocator state (S37 safety rule).
///
/// MUST be owned per recording command list and reset on list begin/reset — NEVER
/// share mutable epoch pointers/cursors across concurrent recording lists, which causes
/// deterministic `nvwgf2umx.dll+0x6c0aea` AVs on NVIDIA `560-59x` drivers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshListEpoch {
    active_half: usize,
    record_cursor: u64,
    cmd_cursor: u64,
    meta_cursor: u64,
    record_cap: u64,
    cmd_cap: u64,
    meta_cap: u64,
    epoch: u64,
    needs_reuse_barrier: bool,
}

impl MeshListEpoch {
    pub const fn new(half_bytes: u64) -> Self {
        Self {
            active_half: 0,
            record_cursor: 0,
            cmd_cursor: 0,
            meta_cursor: 0,
            record_cap: half_bytes,
            cmd_cap: INDIRECT_CMD_HALF_BYTES,
            meta_cap: META_HALF_BYTES,
            epoch: 0,
            needs_reuse_barrier: true,
        }
    }

    /// Resets cursors for a new command list recording on ping-pong half `half & 1`.
    pub fn reset(&mut self, half: usize) {
        self.active_half = half & 1;
        self.record_cursor = 0;
        self.cmd_cursor = 0;
        self.meta_cursor = 0;
        self.epoch = self.epoch.wrapping_add(1);
        self.needs_reuse_barrier = true;
    }

    #[inline]
    pub const fn active_half(&self) -> usize {
        self.active_half
    }

    #[inline]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    #[inline]
    pub const fn needs_reuse_barrier(&self) -> bool {
        self.needs_reuse_barrier
    }

    #[inline]
    pub const fn cursors(&self) -> (u64, u64, u64) {
        (self.record_cursor, self.cmd_cursor, self.meta_cursor)
    }

    /// Allocates a 256-byte-aligned SoA record slice within the active ping-pong half.
    pub fn alloc_record(&mut self, bytes: u64) -> Option<u64> {
        let aligned_len = bytes.max(INDIRECT_CMD_ALIGN).next_multiple_of(INDIRECT_CMD_ALIGN);
        let next = self.record_cursor.checked_add(aligned_len)?;
        if next > self.record_cap {
            return None;
        }
        let off = self.record_cursor;
        self.record_cursor = next;
        Some(off)
    }

    /// Allocates one 256-byte-aligned indirect command slot (`SINGLE_CMD_BYTES = 256`).
    pub fn alloc_cmd_slot(&mut self) -> Option<u64> {
        let next = self.cmd_cursor.checked_add(INDIRECT_CMD_ALIGN)?;
        if next > self.cmd_cap {
            return None;
        }
        let off = self.cmd_cursor;
        self.cmd_cursor = next;
        Some(off)
    }

    /// Allocates one 16-byte-aligned `mesh_emu_meta` atomic counter slot.
    pub fn alloc_meta_slot(&mut self) -> Option<u64> {
        let next = self.meta_cursor.checked_add(META_SLOT_BYTES)?;
        if next > self.meta_cap {
            return None;
        }
        let off = self.meta_cursor;
        self.meta_cursor = next;
        Some(off)
    }

    /// Returns `true` iff a direct draw of `bytes` fits in the current ring half
    /// WITHOUT wrapping over offset `0` (so a pending batched `ExpandedCs` run can
    /// safely dispatch into disjoint memory before a single shared `cs_to_vs` barrier).
    #[inline]
    pub fn direct_slot_fits(&self, bytes: u64) -> bool {
        let aligned_len = bytes.max(INDIRECT_CMD_ALIGN).next_multiple_of(INDIRECT_CMD_ALIGN);
        aligned_len <= self.record_cap
            && META_SLOT_BYTES <= self.meta_cap
            && self
                .record_cursor
                .checked_add(aligned_len)
                .is_some_and(|next| next <= self.record_cap)
            && self
                .meta_cursor
                .checked_add(META_SLOT_BYTES)
                .is_some_and(|next| next <= self.meta_cap)
    }

    /// Reserves a disjoint 256 B record slice and 16 B meta slot for a direct Tier-B draw.
    ///
    /// Advances `record_cursor` and `meta_cursor` without issuing `vs_to_cs_reuse_barrier()`
    /// across consecutive direct draws on the same command list. When either cursor would
    /// overflow the per-list ring half, all three cursors reset to `0`, `epoch` advances,
    /// and `needs_reuse_barrier = true` is returned so the caller drains prior reads/writes
    /// before reusing offset `0`. Returns `None` only if a single draw exceeds `record_cap`
    /// or `meta_cap`.
    pub fn alloc_direct_slot(&mut self, bytes: u64) -> Option<DirectSlot> {
        let aligned_len = bytes.max(INDIRECT_CMD_ALIGN).next_multiple_of(INDIRECT_CMD_ALIGN);
        if aligned_len > self.record_cap || META_SLOT_BYTES > self.meta_cap {
            return None;
        }
        let record_fits = self
            .record_cursor
            .checked_add(aligned_len)
            .is_some_and(|next| next <= self.record_cap);
        let meta_fits = self
            .meta_cursor
            .checked_add(META_SLOT_BYTES)
            .is_some_and(|next| next <= self.meta_cap);
        let mut wrapped = false;
        if !record_fits || !meta_fits {
            self.record_cursor = 0;
            self.cmd_cursor = 0;
            self.meta_cursor = 0;
            self.epoch = self.epoch.wrapping_add(1);
            self.needs_reuse_barrier = true;
            wrapped = true;
        }
        let rec_off = self.alloc_record(aligned_len)?;
        let meta_off = self.alloc_meta_slot()?;
        let needs_reuse_barrier = self.needs_reuse_barrier;
        self.needs_reuse_barrier = false;
        Some(DirectSlot {
            rec_off,
            meta_off,
            needs_reuse_barrier,
            wrapped,
        })
    }

    /// Transitions the per-list epoch for an indirect Tier-B draw that occupies the full
    /// active ping-pong half at offset `0` (CPU cannot observe GPU-side `gx`, so slicing
    /// `half_bytes` before `V7-D2` adds an atomic ring cursor inside `cs_dxil` would risk
    /// silent geometry drops).
    ///
    /// Resets `record_cursor`, `cmd_cursor`, and `meta_cursor` to `0`, bumps `epoch` if any
    /// cursor was non-zero, and sets `needs_reuse_barrier = true` so the next Tier-B draw
    /// on this list emits `vs_to_cs_reuse_barrier()` before writing offset `0`.
    pub fn reset_for_full_half_indirect(&mut self, aligned_group_bytes: u64) -> Option<u32> {
        if aligned_group_bytes == 0 || self.cmd_cap < INDIRECT_CMD_ALIGN || self.meta_cap < META_SLOT_BYTES {
            return None;
        }
        let max_groups = (self.record_cap / aligned_group_bytes).min(u64::from(u32::MAX)) as u32;
        if max_groups == 0 {
            return None;
        }
        if self.record_cursor != 0 || self.cmd_cursor != 0 || self.meta_cursor != 0 {
            self.epoch = self.epoch.wrapping_add(1);
        }
        self.record_cursor = 0;
        self.cmd_cursor = 0;
        self.meta_cursor = 0;
        self.needs_reuse_barrier = true;
        Some(max_groups)
    }
}

/// Lazy VRAM-scaled ping-pong scratch vault for Tier-B compute mesh expansion.
pub struct MeshExpandRing {
    pub records: [ID3D12Resource; 2],
    pub records_gpu: [u64; 2],
    pub indirect_cmds: [ID3D12Resource; 2],
    pub meta: [ID3D12Resource; 2],
    pub meta_gpu: [u64; 2],
    pub half_bytes: u64,
    pub cmd_bytes: u64,
    pub meta_bytes: u64,
}

// SAFETY: D3D12 resources are free-threaded and immutable handles after creation.
unsafe impl Send for MeshExpandRing {}
// SAFETY: as above.
unsafe impl Sync for MeshExpandRing {}

static RING: OnceLock<Option<MeshExpandRing>> = OnceLock::new();

/// True if the lazy Tier-B ring has actually allocated VRAM (always `false` on modern GPUs).
pub fn ring_is_allocated() -> bool {
    RING.get().is_some_and(Option::is_some)
}

fn create_uav_buffer(device: &ID3D12Device, bytes: u64, label: &str) -> windows::core::Result<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: valid default-heap buffer description in `COMMON` for Enhanced Barriers.
    unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut out,
        )?;
    }
    let res = out.ok_or_else(windows::core::Error::empty)?;
    crate::hostmem::committed(crate::hostmem::Pool::Bind, &heap, &res);
    crate::host::name(&res, || label.to_owned());
    Ok(res)
}

/// Initializes the lazy Tier-B ring on first Tier-B mesh shader use (0 B otherwise).
pub(crate) fn ring() -> Option<&'static MeshExpandRing> {
    RING.get_or_init(|| {
        let host = crate::host::host()?;
        let vram_mb = crate::vendor::own_mb();
        let half_bytes = ring_half_bytes_for_vram_mb(vram_mb);
        let init = || -> windows::core::Result<MeshExpandRing> {
            let r0 = create_uav_buffer(&host.device, half_bytes, "mesh_expand_records_0")?;
            let r1 = create_uav_buffer(&host.device, half_bytes, "mesh_expand_records_1")?;
            let c0 = create_uav_buffer(&host.device, INDIRECT_CMD_HALF_BYTES, "mesh_expand_cmd_0")?;
            let c1 = create_uav_buffer(&host.device, INDIRECT_CMD_HALF_BYTES, "mesh_expand_cmd_1")?;
            let m0 = create_uav_buffer(&host.device, META_HALF_BYTES, "mesh_emu_meta_0")?;
            let m1 = create_uav_buffer(&host.device, META_HALF_BYTES, "mesh_emu_meta_1")?;
            // SAFETY: live default-heap buffers; addresses stay valid for process lifetime.
            let records_gpu = unsafe { [r0.GetGPUVirtualAddress(), r1.GetGPUVirtualAddress()] };
            let meta_gpu = unsafe { [m0.GetGPUVirtualAddress(), m1.GetGPUVirtualAddress()] };
            Ok(MeshExpandRing {
                records: [r0, r1],
                records_gpu,
                indirect_cmds: [c0, c1],
                meta: [m0, m1],
                meta_gpu,
                half_bytes,
                cmd_bytes: INDIRECT_CMD_HALF_BYTES,
                meta_bytes: META_HALF_BYTES,
            })
        };
        match init() {
            Ok(r) => {
                tracing::info!(
                    vram_mb,
                    half_mib = half_bytes >> 20,
                    total_mib = (half_bytes * 2) >> 20,
                    cmd_slots_per_half = INDIRECT_CMD_HALF_BYTES / INDIRECT_CMD_ALIGN,
                    "legacy Tier-B MeshExpandRing allocated lazily"
                );
                Some(r)
            }
            Err(e) => {
                tracing::warn!(error = %e, vram_mb, "legacy Tier-B MeshExpandRing allocation failed");
                None
            }
        }
    })
    .as_ref()
}

/// Direct Tier-B fallback: CS expand -> stage-scoped Enhanced Global Barrier -> Pull VS draw.
///
/// Uses the caller's per-command-list [`MeshListEpoch`] (S37 safety rule preventing
/// NVIDIA `560-59x` `nvwgf2umx.dll+0x6c0aea` AVs). Both `u0, space2` (CS write) and
/// `t0, space2` (pull-VS read) bind at `ring.records_gpu[half] + rec_off` so `meta`
/// (`u1, space2`) always carries `base_dword = 0`, matching `build_pull_vs`.
pub(crate) fn dispatch_expanded_mesh_with_epoch(
    list: &HostList,
    pipe: &ExpandedMeshPipe,
    epoch: &mut MeshListEpoch,
    group_count_x: u32,
    bind_cs_stage: impl FnOnce(&HostList) -> bool,
) -> bool {
    if group_count_x == 0 || pipe.max_primitives == 0 {
        return true;
    }
    let Some(ring) = ring() else {
        return false;
    };
    let bytes = u64::from(pipe.record_bytes_per_group).saturating_mul(u64::from(group_count_x));
    let Some(slot) = epoch.alloc_direct_slot(bytes) else {
        static WARNED: AtomicU64 = AtomicU64::new(0);
        let n = WARNED.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 16 || n.is_power_of_two() {
            tracing::warn!(
                group_count_x,
                bytes,
                half_bytes = ring.half_bytes,
                dropped_total = n,
                "legacy Tier-B record exceeds command list ring half"
            );
        }
        return false;
    };
    let half = epoch.active_half();
    let records_va = ring.records_gpu[half] + slot.rec_off;
    let meta_va = ring.meta_gpu[half] + slot.meta_off;
    let verts = pipe.max_primitives.saturating_mul(3);
    let mut rec = crate::host::cmd_sink::ListRecorder::new(list);
    if slot.needs_reuse_barrier {
        rec.global_barrier(vs_to_cs_reuse_barrier());
    }
    rec.set_compute_root_signature(&pipe.cs_root);
    rec.set_pipeline_state(&pipe.cs_pso);
    if !bind_cs_stage(list) {
        rec.refresh();
        rec.set_graphics_root_signature(&pipe.root);
        rec.set_pipeline_state(&pipe.vs_pso);
        return false;
    }
    rec.refresh();
    rec.set_compute_root_uav(pipe.cs_records_param, records_va);
    rec.set_compute_root_uav(pipe.cs_meta_param, meta_va);
    rec.dispatch(group_count_x, 1, 1);
    rec.global_barrier(cs_to_vs_global_barrier());
    rec.set_graphics_root_signature(&pipe.root);
    rec.set_pipeline_state(&pipe.vs_pso);
    rec.set_graphics_root_srv(pipe.vs_srv_param, records_va);
    rec.set_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    rec.draw_instanced(verts, group_count_x, 0, 0);
    note_tier_b_draw(false, !slot.needs_reuse_barrier, slot.wrapped);
    true
}

/// Queues the compute expansion phase of a direct Tier-B `ExpandedCs` draw into a
/// caller-owned batch without emitting `cs_to_vs_global_barrier()` or the pull-VS draw.
///
/// The caller MUST flush any prior pending batch before calling this if
/// `!epoch.direct_slot_fits(record_bytes_per_group * group_count_x)` so wrapping to
/// offset `0` never overwrites an in-flight queued draw's record slice.
/// Returns `Some((records_va, verts))` on success, or `None` if allocation or binding fails.
pub(crate) fn queue_expanded_mesh_cs_with_epoch(
    list: &HostList,
    pipe: &ExpandedMeshPipe,
    epoch: &mut MeshListEpoch,
    group_count_x: u32,
    bind_cs_stage: impl FnOnce(&HostList) -> bool,
) -> Option<(u64, u32)> {
    if group_count_x == 0 || pipe.max_primitives == 0 {
        return None;
    }
    let ring = ring()?;
    let bytes = u64::from(pipe.record_bytes_per_group).saturating_mul(u64::from(group_count_x));
    let slot = epoch.alloc_direct_slot(bytes)?;
    let half = epoch.active_half();
    let records_va = ring.records_gpu[half] + slot.rec_off;
    let meta_va = ring.meta_gpu[half] + slot.meta_off;
    let verts = pipe.max_primitives.saturating_mul(3);
    let mut rec = crate::host::cmd_sink::ListRecorder::new(list);
    if slot.needs_reuse_barrier {
        rec.global_barrier(vs_to_cs_reuse_barrier());
    }
    rec.set_compute_root_signature(&pipe.cs_root);
    rec.set_pipeline_state(&pipe.cs_pso);
    if !bind_cs_stage(list) {
        return None;
    }
    rec.refresh();
    rec.set_compute_root_uav(pipe.cs_records_param, records_va);
    rec.set_compute_root_uav(pipe.cs_meta_param, meta_va);
    rec.dispatch(group_count_x, 1, 1);
    note_tier_b_draw(false, !slot.needs_reuse_barrier, slot.wrapped);
    Some((records_va, verts))
}

/// Indirect Tier-B fallback (`GH #36`): clamps `[gx, gy, gz]` (and optional `count_buf`)
/// on the GPU to `max_groups = ring.half_bytes / aligned_rec_bytes`, fuses `clamp_after`
/// and `vs_to_cs_reuse_barrier` into a single `list7.Barrier(&[buf, global])` call
/// (`c7643d40` / `NM-4`), then runs `ExecuteIndirect(DISPATCH)` -> `cs_to_vs_barrier` ->
/// `ExecuteIndirect(DRAW)`.
///
/// NOTE: Full N-draw ring-offset advancing across indirect draws without capping
/// `max_groups` (risking silent geometry drops when GPU `gx` exceeds a fixed slice)
/// requires an atomic ring cursor inside `cs_dxil` (`V7-D2` coordinated shader bump)
/// and an optional reuse-barrier argument in `indirect::expand_tier_b_mesh_args_with_barrier`.
///
/// Caller MUST have already called `prepare_with_pipeline(list, p, false)` so `&pipe.root`,
/// RTV/DSV/viewports, and pixel-stage descriptor bindings are live.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_expanded_mesh_indirect_with_epoch(
    list: &HostList,
    pipe: &ExpandedMeshPipe,
    epoch: &mut MeshListEpoch,
    src_args: (&ID3D12Resource, u64),
    count_arg: Option<(&ID3D12Resource, u64)>,
    stride: u32,
    bind_cs_stage: impl FnOnce(&HostList) -> bool,
) -> bool {
    if pipe.max_primitives == 0 || pipe.record_bytes_per_group == 0 {
        return true;
    }
    let Some(ring) = ring() else {
        return false;
    };
    let Some(dispatch_sig) = crate::indirect::expanded_mesh_dispatch_signature() else {
        return false;
    };
    let Some(draw_sig) = crate::indirect::corner_mesh_draw_signature() else {
        return false;
    };
    let aligned_group_bytes = u64::from(pipe.record_bytes_per_group)
        .max(INDIRECT_CMD_ALIGN)
        .next_multiple_of(INDIRECT_CMD_ALIGN);
    let max_groups = (ring.half_bytes / aligned_group_bytes).min(u64::from(u32::MAX)) as u32;
    if max_groups == 0 {
        return false;
    }
    let verts = pipe.max_primitives.saturating_mul(3);
    // Run the indirect clamp BEFORE binding `pipe.cs_root`/`pipe.cs_pso` so the clamp CS
    // does not clobber our compute bindings. Fuse `clamp_after` and `vs_to_cs_reuse_barrier`
    // into a single `list7.Barrier(&[buf, global])` call (`NM-4`).
    let Some((dst, dst_at)) = crate::indirect::expand_tier_b_mesh_args_with_barrier(
        list,
        src_args,
        count_arg,
        stride,
        verts,
        max_groups,
        vs_to_cs_reuse_barrier(),
    ) else {
        return false;
    };
    let half = epoch.active_half();
    // Reuse offset 0 after the fused `vs_to_cs_reuse_barrier` so every indirect Tier-B draw
    // gets the entire ping-pong half (16 MiB / 40 MiB / 80 MiB) without dropping geometry.
    let records_va = ring.records_gpu[half];
    // `ring.meta` is zero-initialized and read-only (`base_dword = 0`).
    let meta_va = ring.meta_gpu[half];
    // Reset all three cursors and latch `needs_reuse_barrier = true` so a following direct
    // Tier-B draw emits `vs_to_cs_reuse_barrier()` before writing offset 0.
    let _ = epoch.reset_for_full_half_indirect(aligned_group_bytes);
    // Open graphics command list with `&pipe.root` + pixel bindings already set;
    // `dst` holds 32 B (`DISPATCH` at `dst_at`, `DRAW` at `dst_at + 16`) ordered by the
    // fused buffer+global barrier emitted inside `expand_tier_b_mesh_args_with_barrier`.
    let mut rec = crate::host::cmd_sink::ListRecorder::new(list);
    rec.set_compute_root_signature(&pipe.cs_root);
    rec.set_pipeline_state(&pipe.cs_pso);
    if !bind_cs_stage(list) {
        rec.refresh();
        rec.set_pipeline_state(&pipe.vs_pso);
        return false;
    }
    rec.refresh();
    rec.set_compute_root_uav(pipe.cs_records_param, records_va);
    rec.set_compute_root_uav(pipe.cs_meta_param, meta_va);
    rec.execute_indirect(dispatch_sig, 1, &dst, dst_at);
    rec.global_barrier(cs_to_vs_global_barrier());
    rec.set_pipeline_state(&pipe.vs_pso);
    rec.set_graphics_root_srv(pipe.vs_srv_param, records_va);
    rec.set_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    rec.execute_indirect(draw_sig, 1, &dst, dst_at + 16);
    note_tier_b_draw(true, false, false);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vram_scaled_ping_pong_ring_sizing() {
        assert_eq!(ring_half_bytes_for_vram_mb(3_017), 16 << 20);
        assert_eq!(ring_half_bytes_for_vram_mb(4_096), 16 << 20);
        assert_eq!(ring_half_bytes_for_vram_mb(4_608), 16 << 20);
        assert_eq!(ring_half_bytes_for_vram_mb(4_609), 40 << 20);
        assert_eq!(ring_half_bytes_for_vram_mb(0), 40 << 20);
        assert_eq!(ring_half_bytes_for_vram_mb(6_144), 40 << 20);
        assert_eq!(ring_half_bytes_for_vram_mb(8_059), 40 << 20);
        assert_eq!(ring_half_bytes_for_vram_mb(8_704), 40 << 20);
        assert_eq!(ring_half_bytes_for_vram_mb(10_240), 80 << 20);
        assert_eq!(ring_half_bytes_for_vram_mb(11_264), 80 << 20);
        assert_eq!(ring_half_bytes_for_vram_mb(12_288), 80 << 20);
        assert_eq!(ring_half_bytes_for_vram_mb(24_576), 80 << 20);
        assert!(!ring_is_allocated(), "ring must remain unallocated until first Tier-B draw");
    }

    #[test]
    fn ultra_low_vram_16mib_direct_slot_wraps_cleanly() {
        let mut ep = MeshListEpoch::new(RING_HALF_BYTES_ULTRA_LOW_VRAM);
        ep.reset(0);
        assert!(ep.needs_reuse_barrier());
        let first = ep.alloc_direct_slot(10 << 20).expect("10 MiB fits in 16 MiB half");
        assert_eq!(first.rec_off, 0);
        assert_eq!(first.meta_off, 0);
        assert!(first.needs_reuse_barrier);
        assert!(!first.wrapped);

        let second = ep.alloc_direct_slot(4 << 20).expect("4 MiB fits after 10 MiB");
        assert_eq!(second.rec_off, 10 << 20);
        assert_eq!(second.meta_off, META_SLOT_BYTES);
        assert!(!second.needs_reuse_barrier);
        assert!(!second.wrapped);

        // Next 4 MiB exceeds 16 MiB -> wraps to offset 0 and re-latches reuse barrier.
        let prev_epoch = ep.epoch();
        let third = ep.alloc_direct_slot(4 << 20).expect("wraps cleanly at 16 MiB");
        assert_eq!(third.rec_off, 0);
        assert_eq!(third.meta_off, 0);
        assert!(third.needs_reuse_barrier);
        assert!(third.wrapped);
        assert_eq!(ep.epoch(), prev_epoch + 1);

        // Full-half indirect computes max_groups from 16 MiB and re-latches barrier.
        assert_eq!(ep.reset_for_full_half_indirect(256), Some(65_536));
        assert_eq!(ep.cursors(), (0, 0, 0));
        assert!(ep.needs_reuse_barrier());
        assert_eq!(ep.alloc_direct_slot(17 << 20), None);
    }

    #[test]
    fn per_list_epoch_resets_cleanly_and_aligns_256b() {
        let mut a = MeshListEpoch::new(1024);
        let mut b = MeshListEpoch::new(1024);
        a.reset(0);
        b.reset(1);
        assert_eq!(a.active_half(), 0);
        assert_eq!(b.active_half(), 1);
        assert_eq!(a.alloc_record(100), Some(0));
        assert_eq!(a.alloc_record(100), Some(256));
        assert_eq!(b.alloc_record(300), Some(0)); // isolated per command list (S37)
        assert_eq!(b.alloc_record(512), Some(512));
        assert_eq!(a.alloc_cmd_slot(), Some(0));
        assert_eq!(a.alloc_cmd_slot(), Some(256));
        assert_eq!(a.alloc_meta_slot(), Some(0));
        assert_eq!(a.alloc_meta_slot(), Some(16));
        let prev_epoch = a.epoch();
        a.reset(1);
        assert_eq!(a.epoch(), prev_epoch + 1);
        assert_eq!(a.alloc_record(64), Some(0));
        assert_eq!(a.alloc_cmd_slot(), Some(0));
        assert_eq!(a.alloc_meta_slot(), Some(0));
        assert_eq!(a.alloc_record(2048), None);
    }

    #[test]
    fn direct_slot_advances_wraps_and_indirect_relatches_reuse_barrier() {
        let mut a = MeshListEpoch::new(1024);
        let mut b = MeshListEpoch::new(1024);
        a.reset(0);
        b.reset(1);
        assert!(a.needs_reuse_barrier());
        assert!(b.needs_reuse_barrier());

        let d0 = a.alloc_direct_slot(100).expect("d0");
        assert_eq!(d0.rec_off, 0);
        assert_eq!(d0.meta_off, 0);
        assert!(d0.needs_reuse_barrier);
        assert!(!d0.wrapped);

        let d1 = a.alloc_direct_slot(300).expect("d1");
        assert_eq!(d1.rec_off, 256);
        assert_eq!(d1.meta_off, 16);
        assert!(!d1.needs_reuse_barrier);
        assert!(!d1.wrapped);

        // List B stays completely isolated (S37).
        let b0 = b.alloc_direct_slot(256).expect("b0");
        assert_eq!(b0.rec_off, 0);
        assert_eq!(b0.meta_off, 0);
        assert!(b0.needs_reuse_barrier);
        assert_eq!(a.cursors(), (768, 0, 32));
        assert_eq!(b.cursors(), (256, 0, 16));

        // Next 512 B allocation wraps cleanly instead of dropping.
        let prev_epoch = a.epoch();
        let d2 = a.alloc_direct_slot(512).expect("d2 wrap");
        assert_eq!(d2.rec_off, 0);
        assert_eq!(d2.meta_off, 0);
        assert!(d2.needs_reuse_barrier);
        assert!(d2.wrapped);
        assert_eq!(a.epoch(), prev_epoch + 1);

        // Oversized single draw larger than half_bytes still refuses cleanly.
        assert_eq!(a.alloc_direct_slot(2048), None);

        // Full-half indirect resets all three cursors and latches reuse barrier.
        let _ = a.alloc_cmd_slot().expect("cmd0");
        assert_eq!(a.cursors(), (512, 256, 16));
        let pre_ind = a.epoch();
        assert_eq!(a.reset_for_full_half_indirect(256), Some(4));
        assert_eq!(a.cursors(), (0, 0, 0));
        assert_eq!(a.epoch(), pre_ind + 1);
        assert!(a.needs_reuse_barrier());

        // Following direct draw sees needs_reuse_barrier == true.
        let d3 = a.alloc_direct_slot(64).expect("d3 after indirect");
        assert_eq!(d3.rec_off, 0);
        assert!(d3.needs_reuse_barrier);
        assert!(!d3.wrapped);
    }

    #[test]
    fn tier_b_stage0_counters_accumulate() {
        let before = tier_b_stats();
        note_tier_b_draw(false, false, false);
        note_tier_b_draw(false, true, false);
        note_tier_b_draw(false, false, true);
        note_tier_b_draw(true, false, false);
        let after = tier_b_stats();
        assert_eq!(after.draws, before.draws + 4);
        assert_eq!(after.indirect_draws, before.indirect_draws + 1);
        assert_eq!(after.barriers_saved, before.barriers_saved + 1);
        assert_eq!(after.wraps, before.wraps + 1);
    }

    #[test]
    fn direct_slot_fits_guards_wrap_and_batch_counters_accumulate() {
        let mut ep = MeshListEpoch::new(1024);
        ep.reset(0);
        assert!(ep.direct_slot_fits(512));
        let _ = ep.alloc_direct_slot(512).expect("first 512B");
        assert!(ep.direct_slot_fits(512));
        assert!(!ep.direct_slot_fits(513), "would wrap over offset 0 and clobber in-flight batch");
        assert!(!ep.direct_slot_fits(2048), "exceeds ring half");
        let _ = ep.alloc_direct_slot(512).expect("second 512B fills half");
        assert!(!ep.direct_slot_fits(1), "ring half full -> caller must flush before wrap");

        let before = tier_b_stats();
        note_tier_b_direct_batch(5, 4);
        note_tier_b_indirect_batch(8, 7);
        note_tier_b_indirect_solo();
        let after = tier_b_stats();
        assert_eq!(after.direct_batches, before.direct_batches + 1);
        assert_eq!(after.direct_batched_draws, before.direct_batched_draws + 5);
        assert_eq!(after.direct_cs_to_vs_saved, before.direct_cs_to_vs_saved + 4);
        assert_eq!(after.indirect_batches, before.indirect_batches + 1);
        assert_eq!(after.indirect_batched_draws, before.indirect_batched_draws + 8);
        assert_eq!(after.indirect_cs_to_vs_saved, before.indirect_cs_to_vs_saved + 7);
        assert_eq!(after.indirect_solo_fast, before.indirect_solo_fast + 1);
    }

    #[test]
    fn cs_to_vs_barrier_is_stage_scoped() {
        let b = cs_to_vs_global_barrier();
        assert_eq!(b.SyncBefore, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert_eq!(
            b.SyncAfter.0,
            D3D12_BARRIER_SYNC_VERTEX_SHADING.0 | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0
        );
        assert_eq!(b.AccessBefore, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
        assert_eq!(
            b.AccessAfter.0,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0
        );
        let reuse = vs_to_cs_reuse_barrier();
        assert_eq!(
            reuse.SyncBefore.0,
            D3D12_BARRIER_SYNC_VERTEX_SHADING.0 | D3D12_BARRIER_SYNC_COMPUTE_SHADING.0
        );
        assert_eq!(reuse.SyncAfter, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert_eq!(reuse.AccessAfter, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
    }
}
