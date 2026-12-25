//! `V7-E1` Real D3D12 Physical Command-List Coalescing & POD Replay Engine.
//!
//! When `LARP_POD_FRAME_COMPILER=1`:
//! - [`PhysicalBatchPool`] pools reusable `(ID3D12CommandAllocator, ID3D12GraphicsCommandList7)`
//!   pairs per queue kind (`DIRECT = 0`, `COMPUTE = 1`), retired behind the global
//!   submission watermark and reset/reclaimed strictly inside [`on_fence_land`] (called
//!   from `Host::bury(finished)`).
//! - [`D3d12ReplaySink`] implements [`super::frame_compiler::ReplaySink`] directly
//!   on pooled `ID3D12GraphicsCommandList7` objects with real Enhanced `.Barrier(...)`
//!   calls, cross-list pipeline-state elision, and `Arc<PodReplayResources>` COM
//!   lifetime pinning until GPU fence completion.
//! - [`record_coalesced_batch`] lets `Host::submit` physically merge contiguous
//!   same-queue barrier/prelude/read-bridge/`solo` work into minimal physical
//!   `ID3D12CommandList` batches recycled cleanly on `on_fence_land`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use super::frame_arena::{
    BindTableOp, CompiledBatch, CompiledFrame, CopyOp, DispatchOp, DrawOp, FrameCompilerConfig,
    MarkerOp, PodStream,
};
use super::frame_compiler::{
    self, BIND_CMP_CBV, BIND_CMP_SRV, BIND_CMP_TABLE, BIND_CMP_UAV, BIND_GFX_CBV, BIND_GFX_SRV,
    BIND_GFX_TABLE, BIND_GFX_UAV, COPY_KIND_BEGIN_QUERY, COPY_KIND_BUFFER_REGION,
    COPY_KIND_CLEAR_DSV, COPY_KIND_CLEAR_RTV, COPY_KIND_CLEAR_UAV_FLOAT, COPY_KIND_CLEAR_UAV_UINT,
    COPY_KIND_DISCARD_RESOURCE, COPY_KIND_END_QUERY, COPY_KIND_EXECUTE_INDIRECT, COPY_KIND_RESOLVE,
    COPY_KIND_RESOLVE_QUERY_DATA, COPY_KIND_RESOURCE, COPY_KIND_TEXTURE_REGION,
    COPY_KIND_WRITE_BUFFER_IMMEDIATE, CopyTextureRegionPod, DISPATCH_FLAG_MESH, ExecuteIndirectPod,
    HandleRemapper, IndexBufferViewPod, POD_HANDLE_NONE, QueryOpPod, ROOT_STAGE_CMP, ReplaySink,
    ResolvePod, ResolveQueryDataPod, ScissorPod, VertexBufferViewPod, ViewSnapshotKey, ViewportPod,
    WriteBufferImmediatePod, dsv_snapshot_key, rtv_snapshot_key, uav_snapshot_key,
};
use super::FastMap;

/// Maximum idle pooled physical command-list batches retained per queue kind.
pub(crate) const MAX_IDLE_PER_KIND: usize = 64;

/// `sync_scope` tags emitted for [`ReplaySink::barrier`] Enhanced Barrier payloads.
pub(crate) const BARRIER_SCOPE_GLOBAL: u32 = 0;
pub(crate) const BARRIER_SCOPE_BUFFER: u32 = 1;
pub(crate) const BARRIER_SCOPE_TEXTURE: u32 = 2;

/// Immutable `(ID3D12Resource, RTV desc)` snapshot pinned until GPU fence land.
#[derive(Clone)]
pub(crate) struct RtvSnapshot {
    pub(crate) resource: Option<ID3D12Resource>,
    pub(crate) desc: Option<D3D12_RENDER_TARGET_VIEW_DESC>,
}

/// Immutable `(ID3D12Resource, DSV desc)` snapshot pinned until GPU fence land.
#[derive(Clone)]
pub(crate) struct DsvSnapshot {
    pub(crate) resource: ID3D12Resource,
    pub(crate) desc: Option<D3D12_DEPTH_STENCIL_VIEW_DESC>,
}

/// Immutable `(ID3D12Resource, UAV desc)` snapshot materialized into a dedicated
/// non-shader-visible CPU CBV/SRV/UAV heap pinned until GPU fence land (never
/// reusing per-thread scratch descriptor slots across deferred replay!).
#[derive(Clone)]
pub(crate) struct UavSnapshot {
    pub(crate) resource: ID3D12Resource,
    pub(crate) desc: Option<D3D12_UNORDERED_ACCESS_VIEW_DESC>,
}

/// Strong COM side-table keeping every pipeline state, root signature, heap,
/// resource, command signature, and immutable CPU RTV/DSV/UAV heap alive until its
/// retired physical batch lands on the GPU (`on_fence_land`).
#[derive(Default)]
pub(crate) struct PodReplayResources {
    pub(crate) psos: Vec<ID3D12PipelineState>,
    pub(crate) root_sigs: Vec<ID3D12RootSignature>,
    pub(crate) heaps: Vec<ID3D12DescriptorHeap>,
    pub(crate) resources: Vec<ID3D12Resource>,
    pub(crate) cmd_sigs: Vec<ID3D12CommandSignature>,
    pub(crate) query_heaps: Vec<ID3D12QueryHeap>,
    pub(crate) rtv_snapshots: Vec<RtvSnapshot>,
    pub(crate) dsv_snapshots: Vec<DsvSnapshot>,
    pub(crate) uav_snapshots: Vec<UavSnapshot>,
    pub(crate) rtv_heap: Option<ID3D12DescriptorHeap>,
    pub(crate) rtv_handle_ptrs: Vec<usize>,
    pub(crate) dsv_heap: Option<ID3D12DescriptorHeap>,
    pub(crate) dsv_handle_ptrs: Vec<usize>,
    pub(crate) uav_heap: Option<ID3D12DescriptorHeap>,
    pub(crate) uav_handle_ptrs: Vec<usize>,
}

/// Immortal lock-free ring buffers of non-shader-visible CPU descriptor heaps
/// shared across all `PodReplay` / `cmd_sink` materializations.
///
/// D3D12 copies non-shader-visible CPU descriptors into the command list during
/// recording (`OMSetRenderTargets`, `ClearRenderTargetView`, `ClearDepthStencilView`,
/// `ClearUnorderedAccessView*`); only the underlying `ID3D12Resource` COM refs
/// (pinned in `Arc<PodReplayResources>`) must remain live until GPU fence landing.
/// Reusing 3 permanent 65,536-slot CPU rings eliminates per-batch
/// `CreateDescriptorHeap` driver/kernel allocations and prevents `E_OUTOFMEMORY`
/// handle exhaustion under `LARP_POD_SKIP_WORKER_COM=1`.
const POD_CPU_DESC_RING_CAP: usize = 262_144;
const POD_CPU_DESC_RING_MASK: usize = POD_CPU_DESC_RING_CAP - 1;

struct PodCpuDescRing {
    _heap: ID3D12DescriptorHeap,
    base: usize,
    inc: usize,
    cursor: AtomicUsize,
}

// SAFETY: `ID3D12DescriptorHeap` is thread-safe for concurrent non-overlapping
// `Create*View` writes into distinct slots assigned by `cursor.fetch_add`.
unsafe impl Send for PodCpuDescRing {}
unsafe impl Sync for PodCpuDescRing {}

impl PodCpuDescRing {
    fn new(
        device: &ID3D12Device,
        ty: D3D12_DESCRIPTOR_HEAP_TYPE,
    ) -> windows::core::Result<Self> {
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: ty,
            NumDescriptors: POD_CPU_DESC_RING_CAP as u32,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        };
        // SAFETY: live D3D12 device; non-shader-visible CPU descriptor heap.
        let heap: ID3D12DescriptorHeap = unsafe { device.CreateDescriptorHeap(&desc)? };
        let inc = unsafe { device.GetDescriptorHandleIncrementSize(ty) } as usize;
        let base = unsafe { heap.GetCPUDescriptorHandleForHeapStart() }.ptr;
        Ok(Self {
            _heap: heap,
            base,
            inc,
            cursor: AtomicUsize::new(0),
        })
    }

    #[inline(always)]
    fn alloc(&self, count: usize) -> usize {
        self.cursor.fetch_add(count, Ordering::Relaxed)
    }

    #[inline(always)]
    fn handle_at(&self, slot: usize) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.base + (slot & POD_CPU_DESC_RING_MASK) * self.inc,
        }
    }
}

struct PodCpuDescRings {
    device_raw: usize,
    rtv: PodCpuDescRing,
    dsv: PodCpuDescRing,
    uav: PodCpuDescRing,
}

static POD_CPU_DESC_RINGS: OnceLock<PodCpuDescRings> = OnceLock::new();

fn pod_cpu_desc_rings(device: &ID3D12Device) -> Option<&'static PodCpuDescRings> {
    let dev_raw = device.as_raw() as usize;
    if let Some(rings) = POD_CPU_DESC_RINGS.get() {
        return (rings.device_raw == dev_raw).then_some(rings);
    }
    let rtv = PodCpuDescRing::new(device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV).ok()?;
    let dsv = PodCpuDescRing::new(device, D3D12_DESCRIPTOR_HEAP_TYPE_DSV).ok()?;
    let uav = PodCpuDescRing::new(device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV).ok()?;
    let _ = POD_CPU_DESC_RINGS.set(PodCpuDescRings {
        device_raw: dev_raw,
        rtv,
        dsv,
        uav,
    });
    POD_CPU_DESC_RINGS
        .get()
        .filter(|rings| rings.device_raw == dev_raw)
}

/// Materializes CPU RTV/DSV/UAV descriptor handles for all snapshotted views in
/// `res` using the immortal lock-free [`POD_CPU_DESC_RINGS`] (falling back to a
/// per-batch CPU heap only if ring init fails or on a mismatched test device).
pub(crate) fn materialize_descriptor_heaps(
    device: &ID3D12Device,
    res: &mut PodReplayResources,
) -> windows::core::Result<()> {
    let need_rtv = !res.rtv_snapshots.is_empty() && res.rtv_handle_ptrs.len() != res.rtv_snapshots.len();
    let need_dsv = !res.dsv_snapshots.is_empty() && res.dsv_handle_ptrs.len() != res.dsv_snapshots.len();
    let need_uav = !res.uav_snapshots.is_empty() && res.uav_handle_ptrs.len() != res.uav_snapshots.len();
    if !(need_rtv || need_dsv || need_uav) {
        return Ok(());
    }
    if let Some(rings) = pod_cpu_desc_rings(device) {
        if need_rtv {
            let start = rings.rtv.alloc(res.rtv_snapshots.len());
            res.rtv_handle_ptrs.clear();
            res.rtv_handle_ptrs.reserve(res.rtv_snapshots.len());
            for (i, snap) in res.rtv_snapshots.iter().enumerate() {
                let handle = rings.rtv.handle_at(start.wrapping_add(i));
                unsafe {
                    device.CreateRenderTargetView(
                        snap.resource.as_ref(),
                        snap.desc.as_ref().map(|d| d as *const _),
                        handle,
                    );
                }
                res.rtv_handle_ptrs.push(handle.ptr);
            }
        }
        if need_dsv {
            let start = rings.dsv.alloc(res.dsv_snapshots.len());
            res.dsv_handle_ptrs.clear();
            res.dsv_handle_ptrs.reserve(res.dsv_snapshots.len());
            for (i, snap) in res.dsv_snapshots.iter().enumerate() {
                let handle = rings.dsv.handle_at(start.wrapping_add(i));
                unsafe {
                    device.CreateDepthStencilView(
                        &snap.resource,
                        snap.desc.as_ref().map(|d| d as *const _),
                        handle,
                    );
                }
                res.dsv_handle_ptrs.push(handle.ptr);
            }
        }
        if need_uav {
            let start = rings.uav.alloc(res.uav_snapshots.len());
            res.uav_handle_ptrs.clear();
            res.uav_handle_ptrs.reserve(res.uav_snapshots.len());
            for (i, snap) in res.uav_snapshots.iter().enumerate() {
                let handle = rings.uav.handle_at(start.wrapping_add(i));
                unsafe {
                    device.CreateUnorderedAccessView(
                        &snap.resource,
                        None::<&ID3D12Resource>,
                        snap.desc.as_ref().map(|d| d as *const _),
                        handle,
                    );
                }
                res.uav_handle_ptrs.push(handle.ptr);
            }
        }
        return Ok(());
    }
    if need_rtv && res.rtv_heap.is_none() {
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            NumDescriptors: res.rtv_snapshots.len() as u32,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        };
        // SAFETY: live device; CPU-only RTV heap stays pinned inside `Arc<PodReplayResources>`.
        let heap: ID3D12DescriptorHeap = unsafe { device.CreateDescriptorHeap(&desc)? };
        let inc = unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) }
            as usize;
        let base = unsafe { heap.GetCPUDescriptorHandleForHeapStart() }.ptr;
        res.rtv_handle_ptrs.clear();
        res.rtv_handle_ptrs.reserve(res.rtv_snapshots.len());
        for (i, snap) in res.rtv_snapshots.iter().enumerate() {
            let handle = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base + i * inc };
            unsafe {
                device.CreateRenderTargetView(
                    snap.resource.as_ref(),
                    snap.desc.as_ref().map(|d| d as *const _),
                    handle,
                );
            }
            res.rtv_handle_ptrs.push(handle.ptr);
        }
        res.rtv_heap = Some(heap);
    }
    if need_dsv && res.dsv_heap.is_none() {
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
            NumDescriptors: res.dsv_snapshots.len() as u32,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        };
        // SAFETY: live device; CPU-only DSV heap stays pinned inside `Arc<PodReplayResources>`.
        let heap: ID3D12DescriptorHeap = unsafe { device.CreateDescriptorHeap(&desc)? };
        let inc = unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV) }
            as usize;
        let base = unsafe { heap.GetCPUDescriptorHandleForHeapStart() }.ptr;
        res.dsv_handle_ptrs.clear();
        res.dsv_handle_ptrs.reserve(res.dsv_snapshots.len());
        for (i, snap) in res.dsv_snapshots.iter().enumerate() {
            let handle = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base + i * inc };
            unsafe {
                device.CreateDepthStencilView(
                    &snap.resource,
                    snap.desc.as_ref().map(|d| d as *const _),
                    handle,
                );
            }
            res.dsv_handle_ptrs.push(handle.ptr);
        }
        res.dsv_heap = Some(heap);
    }
    if need_uav && res.uav_heap.is_none() {
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: res.uav_snapshots.len() as u32,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        };
        // SAFETY: live device; CPU-only CBV/SRV/UAV heap stays pinned inside `Arc<PodReplayResources>`.
        let heap: ID3D12DescriptorHeap = unsafe { device.CreateDescriptorHeap(&desc)? };
        let inc = unsafe {
            device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
        } as usize;
        let base = unsafe { heap.GetCPUDescriptorHandleForHeapStart() }.ptr;
        res.uav_handle_ptrs.clear();
        res.uav_handle_ptrs.reserve(res.uav_snapshots.len());
        for (i, snap) in res.uav_snapshots.iter().enumerate() {
            let handle = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base + i * inc };
            unsafe {
                device.CreateUnorderedAccessView(
                    &snap.resource,
                    None::<&ID3D12Resource>,
                    snap.desc.as_ref().map(|d| d as *const _),
                    handle,
                );
            }
            res.uav_handle_ptrs.push(handle.ptr);
        }
        res.uav_heap = Some(heap);
    }
    Ok(())
}

/// Coalescing `FrameCompilerConfig` merging any contiguous run of `2..=N`
/// eligible same-queue lists into `1` physical command list (unless interrupted
/// by an explicit hard `SYNC_EXEC_SPLIT`/fence/queue/present boundary).
#[inline]
pub(crate) fn coalesce_run_config(span_len: usize) -> FrameCompilerConfig {
    FrameCompilerConfig {
        target_min_batches: 1,
        target_max_batches: span_len.saturating_sub(1).max(1),
        min_ops_for_split: u32::MAX,
        min_weight_for_split: u64::MAX,
        max_weight_per_batch: 0,
    }
}

/// Snapshot of [`PhysicalBatchPool`] reuse & retirement counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct PoolStats {
    pub(crate) created: u64,
    pub(crate) reused: u64,
    pub(crate) reclaimed: u64,
    pub(crate) recycled_unsubmitted: u64,
    pub(crate) dropped_over_cap: u64,
    pub(crate) in_flight: usize,
    pub(crate) idle_total: usize,
}

/// Maps `alloc_kind` (`DIRECT = 0`, `COMPUTE = 2`) into `FenceRetirementQueue`'s
/// 2-element idle array (`0 = DIRECT`, `1 = COMPUTE`).
#[inline(always)]
fn pool_bucket(alloc_kind: usize) -> usize {
    usize::from(alloc_kind == crate::allocators::COMPUTE)
}

/// Pure fence-gated retirement queue shared by [`PhysicalBatchPool`] and unit tests.
pub(crate) struct FenceRetirementQueue<T> {
    idle: [Vec<T>; 2],
    retired: VecDeque<(u64, usize, T)>,
    max_idle_per_kind: usize,
    created: u64,
    reused: u64,
    reclaimed: u64,
    recycled_unsubmitted: u64,
    dropped_over_cap: u64,
}

impl<T> FenceRetirementQueue<T> {
    pub(crate) const fn new(max_idle_per_kind: usize) -> Self {
        Self {
            idle: [Vec::new(), Vec::new()],
            retired: VecDeque::new(),
            max_idle_per_kind,
            created: 0,
            reused: 0,
            reclaimed: 0,
            recycled_unsubmitted: 0,
            dropped_over_cap: 0,
        }
    }

    #[inline]
    pub(crate) fn pop_idle(&mut self, kind: usize) -> Option<T> {
        let q = kind.min(1);
        let item = self.idle[q].pop();
        if item.is_some() {
            self.reused += 1;
        }
        item
    }

    #[inline]
    pub(crate) fn note_created(&mut self) {
        self.created += 1;
    }

    #[inline]
    pub(crate) fn retire(&mut self, submission: u64, kind: usize, item: T) {
        self.retired.push_back((submission, kind.min(1), item));
    }

    /// Returns a closed, never-submitted entry straight into the idle pool
    /// (preventing failed replay runs from leaking allocator/list pairs!).
    #[inline]
    pub(crate) fn return_idle(&mut self, kind: usize, mut item: T, mut on_recycle: impl FnMut(&mut T)) {
        let q = kind.min(1);
        on_recycle(&mut item);
        if self.idle[q].len() < self.max_idle_per_kind {
            self.idle[q].push(item);
        } else {
            self.dropped_over_cap += 1;
        }
        self.reclaimed += 1;
        self.recycled_unsubmitted += 1;
    }

    /// Reclaims every entry with `submission <= finished`, tolerating out-of-order
    /// submission retirement without stalling behind higher-numbered items.
    pub(crate) fn reclaim(&mut self, finished: u64, mut on_recycle: impl FnMut(&mut T)) -> usize {
        let mut count = 0usize;
        let mut i = 0usize;
        while i < self.retired.len() {
            if self.retired[i].0 <= finished {
                if let Some((_, kind, mut item)) = self.retired.swap_remove_back(i) {
                    on_recycle(&mut item);
                    if self.idle[kind].len() < self.max_idle_per_kind {
                        self.idle[kind].push(item);
                    } else {
                        self.dropped_over_cap += 1;
                    }
                    self.reclaimed += 1;
                    count += 1;
                }
            } else {
                i += 1;
            }
        }
        count
    }

    pub(crate) fn stats(&self) -> PoolStats {
        PoolStats {
            created: self.created,
            reused: self.reused,
            reclaimed: self.reclaimed,
            recycled_unsubmitted: self.recycled_unsubmitted,
            dropped_over_cap: self.dropped_over_cap,
            in_flight: self.retired.len(),
            idle_total: self.idle[0].len() + self.idle[1].len(),
        }
    }
}

/// Reusable physical D3D12 command list + allocator pair retired behind a GPU
/// submission number and reset strictly after `Host::bury(finished)` passes it.
pub(crate) struct PhysicalCmdBatch {
    pub(crate) allocator: ID3D12CommandAllocator,
    pub(crate) list: ID3D12GraphicsCommandList,
    pub(crate) list7: ID3D12GraphicsCommandList7,
    pub(crate) alloc_kind: usize,
    pinned_resources: Option<Arc<PodReplayResources>>,
}

// SAFETY: `PhysicalCmdBatch` transfers exclusive ownership between the submit
// thread (recording + close) and `PhysicalBatchPool` (idle / post-fence reset).
unsafe impl Send for PhysicalCmdBatch {}

impl PhysicalCmdBatch {
    fn create(device: &ID3D12Device, alloc_kind: usize) -> windows::core::Result<Self> {
        let list_type = if alloc_kind == crate::allocators::COMPUTE {
            D3D12_COMMAND_LIST_TYPE_COMPUTE
        } else {
            D3D12_COMMAND_LIST_TYPE_DIRECT
        };
        // SAFETY: live device; list is created open on its dedicated allocator.
        unsafe {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(list_type)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, list_type, &allocator, None)?;
            let list7: ID3D12GraphicsCommandList7 = list.cast()?;
            Ok(Self {
                allocator,
                list,
                list7,
                alloc_kind,
                pinned_resources: None,
            })
        }
    }

    fn reset_open(&mut self) -> windows::core::Result<()> {
        self.pinned_resources = None;
        // SAFETY: called only after GPU completion (`finished >= submission`) or
        // immediately after popping an idle closed batch.
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None)?;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn close_into(&mut self) -> windows::core::Result<ID3D12CommandList> {
        // SAFETY: caller exclusively owns this open command list.
        unsafe { self.list.Close()? };
        self.list.cast()
    }
}

static PHYSICAL_POOL: Mutex<FenceRetirementQueue<PhysicalCmdBatch>> =
    Mutex::new(FenceRetirementQueue::new(MAX_IDLE_PER_KIND));

/// Acquires an open physical `ID3D12GraphicsCommandList7` batch for `alloc_kind`.
pub(crate) fn acquire_batch(
    device: &ID3D12Device,
    alloc_kind: usize,
) -> windows::core::Result<PhysicalCmdBatch> {
    let reused = PHYSICAL_POOL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pop_idle(pool_bucket(alloc_kind));
    if let Some(mut batch) = reused {
        if batch.reset_open().is_ok() {
            return Ok(batch);
        }
        // Drop poisoned allocator/list and recreate fresh below.
    }
    let batch = PhysicalCmdBatch::create(device, alloc_kind)?;
    PHYSICAL_POOL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .note_created();
    Ok(batch)
}

/// Retires a closed physical batch behind global submission number `submission`.
pub(crate) fn retire_batch(submission: u64, batch: PhysicalCmdBatch) {
    let bucket = pool_bucket(batch.alloc_kind);
    PHYSICAL_POOL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retire(submission, bucket, batch);
}

/// Immediately returns a **closed, never-submitted** physical batch to the idle
/// pool (called when replay aborts before submitting `ID3D12CommandList`s).
#[inline]
fn return_closed_idle_batch(batch: PhysicalCmdBatch) {
    let bucket = pool_bucket(batch.alloc_kind);
    PHYSICAL_POOL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .return_idle(bucket, batch, |b| {
            b.pinned_resources = None;
        });
}

/// Closes an open, never-submitted physical batch and returns it to the idle
/// pool if `Close()` succeeds. Never resets the allocator if `Close()` fails.
#[inline]
fn recycle_unsubmitted_batch(mut batch: PhysicalCmdBatch) {
    if batch.close_into().is_ok() {
        return_closed_idle_batch(batch);
    }
}

/// Reclaims all retired physical command-list batches completed by `finished`
/// (`Host::bury(finished)`).
pub(crate) fn on_fence_land(finished: u64) -> usize {
    let mut pool = PHYSICAL_POOL.lock().unwrap_or_else(|e| e.into_inner());
    if pool.retired.is_empty() {
        return 0;
    }
    pool.reclaim(finished, |batch| {
        batch.pinned_resources = None;
    })
}

/// Lock-free-friendly snapshot of [`PhysicalBatchPool`] counters for telemetry.
pub(crate) fn pool_stats() -> PoolStats {
    PHYSICAL_POOL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .stats()
}

/// Physically records contiguous coalesced work (e.g. merged `PreludeWork` +
/// `ReadBridges` + `solo` barrier lists) into one pooled `ID3D12GraphicsCommandList7`,
/// closing and retiring it behind `submission`.
pub(crate) fn record_coalesced_batch(
    device: &ID3D12Device,
    alloc_kind: usize,
    submission: u64,
    record: impl FnOnce(&ID3D12GraphicsCommandList, &ID3D12GraphicsCommandList7),
) -> windows::core::Result<ID3D12CommandList> {
    let mut batch = acquire_batch(device, alloc_kind)?;
    record(&batch.list, &batch.list7);
    let cmd = batch.close_into()?;
    retire_batch(submission, batch);
    Ok(cmd)
}

/// Cross-batch `SYNC_SPLIT` hoist rewrite plan produced by
/// [`plan_pod_batch_split_hoists`] over compiled POD batches (`V7-E2`).
#[derive(Default)]
pub(crate) struct PodSplitPlan {
    /// Split `Begin` texture barriers emitted at the end of `begin_batch`.
    pub(crate) hoisted_begins: FastMap<usize, Vec<crate::barriers::Texture>>,
    /// Consumer barrier element rewrites keyed by `(stream_idx, op_idx, elem_idx)`.
    pub(crate) rewritten_ends: FastMap<(usize, usize, usize), crate::barriers::Texture>,
    pub(crate) hoisted_count: u64,
    pub(crate) blocked_count: u64,
}

impl PodSplitPlan {
    #[inline]
    fn is_empty(&self) -> bool {
        self.hoisted_begins.is_empty() && self.rewritten_ends.is_empty()
    }
}

/// Exact stage tag classifying `rej_err` D3D12/compile failures (`V7-E1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReplayErrStage {
    MaterializeHeaps,
    AcquireBatch,
    SetRtsOob,
    SetDsvOob,
    SetDepthBiasCast,
    CopyInvalid,
    CloseD3d,
}

impl ReplayErrStage {
    #[inline]
    pub(crate) const fn is_compile(self) -> bool {
        matches!(self, Self::MaterializeHeaps | Self::AcquireBatch)
    }

    #[inline]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::MaterializeHeaps => "materialize_heaps",
            Self::AcquireBatch => "acquire_batch",
            Self::SetRtsOob => "set_rts_oob",
            Self::SetDsvOob => "set_dsv_oob",
            Self::SetDepthBiasCast => "set_depth_bias_cast",
            Self::CopyInvalid => "copy_invalid",
            Self::CloseD3d => "close_d3d",
        }
    }
}

pub(crate) struct PodReplayError {
    pub(crate) stage: ReplayErrStage,
    pub(crate) err: windows::core::Error,
    pub(crate) last_op: &'static str,
    pub(crate) ops: u32,
}

impl PodReplayError {
    #[inline]
    pub(crate) const fn is_compile(&self) -> bool {
        self.stage.is_compile()
    }
}

static REPLAY_ERR_LOGS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[cold]
#[inline(never)]
fn log_replay_err_limited(e: &PodReplayError, span_len: usize, alloc_kind: usize) {
    let n = REPLAY_ERR_LOGS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if n < 8 {
        tracing::warn!(
            target: "larp_gpu::frame_compiler",
            stage = e.stage.as_str(),
            hr = format_args!("{:#010x}", e.err.code().0 as u32),
            msg = %e.err.message(),
            last_op = e.last_op,
            ops = e.ops,
            span_len,
            alloc_kind,
            "pod_replay: replay failed; recycling unsubmitted batch and falling back to native lists"
        );
    }
}

/// Real D3D12 [`ReplaySink`] targeting pooled `ID3D12GraphicsCommandList7` batches.
///
/// Uses `Arc<PodReplayResources>` so COM objects stay alive until the GPU passes
/// `submission` inside [`on_fence_land`].
static HAS_MATERIALIZED_PINNED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static MATERIALIZED_PINNED: Mutex<Option<FastMap<u64, Arc<PodReplayResources>>>> =
    Mutex::new(None);

/// Pins `PodReplayResources` (COM refs + materialized CPU RTV/DSV/UAV heaps) for
/// a `PodOnly` list whose prefix was materialized onto its native D3D12 list on
/// late fallback, kept alive until `clear_list_stream(list_id)` on Reset/Drop.
#[inline]
pub(crate) fn pin_materialized_resources(list_id: u64, res: Arc<PodReplayResources>) {
    let mut guard = MATERIALIZED_PINNED.lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(FastMap::default);
    map.insert(list_id, res);
    HAS_MATERIALIZED_PINNED.store(true, std::sync::atomic::Ordering::Release);
}

/// Releases any pinned resources associated with a materialized `list_id`.
#[inline]
pub(crate) fn release_materialized_resources(list_id: u64) {
    if !HAS_MATERIALIZED_PINNED.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let mut guard = MATERIALIZED_PINNED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = guard.as_mut() {
        map.remove(&list_id);
        if map.is_empty() {
            HAS_MATERIALIZED_PINNED.store(false, std::sync::atomic::Ordering::Release);
        }
    }
}

pub(crate) struct D3d12ReplaySink {
    device: ID3D12Device,
    alloc_kind: usize,
    submission: u64,
    resources: Arc<PodReplayResources>,
    active: Option<PhysicalCmdBatch>,
    borrowed_list: Option<ID3D12GraphicsCommandList7>,
    out_lists: Vec<ID3D12CommandList>,
    pending_retire: Vec<PhysicalCmdBatch>,
    split_plan: Option<PodSplitPlan>,
    last_was_compute: bool,
    last_op_tag: &'static str,
    recorded_ops: u32,
    failed: Option<(ReplayErrStage, windows::core::Error)>,
}

impl Drop for D3d12ReplaySink {
    fn drop(&mut self) {
        self.recycle_all_unsubmitted();
    }
}

impl D3d12ReplaySink {
    pub(crate) fn new(
        device: ID3D12Device,
        alloc_kind: usize,
        submission: u64,
        resources: Arc<PodReplayResources>,
    ) -> Self {
        Self {
            device,
            alloc_kind,
            submission,
            resources,
            active: None,
            borrowed_list: None,
            out_lists: Vec::new(),
            pending_retire: Vec::new(),
            split_plan: None,
            last_was_compute: alloc_kind == crate::allocators::COMPUTE,
            last_op_tag: "none",
            recorded_ops: 0,
            failed: None,
        }
    }

    /// Creates a sink targeting an already-open borrowed worker command list
    /// for single-shot late-fallback prefix materialization (`cmd_sink`).
    /// Never closes, acquires, or retires the borrowed list into `PHYSICAL_POOL`.
    pub(crate) fn new_borrowed(
        device: ID3D12Device,
        alloc_kind: usize,
        list: ID3D12GraphicsCommandList7,
        resources: Arc<PodReplayResources>,
    ) -> Self {
        Self {
            device,
            alloc_kind,
            submission: 0,
            resources,
            active: None,
            borrowed_list: Some(list),
            out_lists: Vec::new(),
            pending_retire: Vec::new(),
            split_plan: None,
            last_was_compute: alloc_kind == crate::allocators::COMPUTE,
            last_op_tag: "none",
            recorded_ops: 0,
            failed: None,
        }
    }

    pub(crate) fn finish_borrowed(mut self) -> Result<(), PodReplayError> {
        if let Some((stage, err)) = self.failed.take() {
            return Err(PodReplayError {
                stage,
                err,
                last_op: self.last_op_tag,
                ops: self.recorded_ops,
            });
        }
        self.borrowed_list = None;
        Ok(())
    }

    pub(crate) fn with_split_plan(mut self, plan: PodSplitPlan) -> Self {
        if !plan.is_empty() {
            self.split_plan = Some(plan);
        }
        self
    }

    #[inline]
    fn fail(&mut self, stage: ReplayErrStage, err: windows::core::Error) {
        if self.failed.is_none() {
            self.failed = Some((stage, err));
        }
    }

    #[inline]
    fn note_op(&mut self, tag: &'static str) {
        self.last_op_tag = tag;
        self.recorded_ops = self.recorded_ops.saturating_add(1);
    }

    /// Returns any closed unsubmitted batches (and any open batch that closes cleanly)
    /// straight back to `PHYSICAL_POOL` idle storage so error aborts never leak pairs.
    fn recycle_all_unsubmitted(&mut self) {
        if let Some(open) = self.active.take() {
            recycle_unsubmitted_batch(open);
        }
        for batch in self.pending_retire.drain(..) {
            return_closed_idle_batch(batch);
        }
        self.out_lists.clear();
    }

    pub(crate) fn finish(mut self) -> Result<Vec<ID3D12CommandList>, PodReplayError> {
        if let Some((stage, err)) = self.failed.take() {
            let last_op = self.last_op_tag;
            let ops = self.recorded_ops;
            self.recycle_all_unsubmitted();
            return Err(PodReplayError { stage, err, last_op, ops });
        }
        if let Some(mut open) = self.active.take() {
            match open.close_into() {
                Ok(cmd) => {
                    self.out_lists.push(cmd);
                    self.pending_retire.push(open);
                }
                Err(err) => {
                    let last_op = self.last_op_tag;
                    let ops = self.recorded_ops;
                    // `open` failed `Close()`; drop poisoned pair without resetting its allocator.
                    drop(open);
                    self.recycle_all_unsubmitted();
                    return Err(PodReplayError {
                        stage: ReplayErrStage::CloseD3d,
                        err,
                        last_op,
                        ops,
                    });
                }
            }
        }
        for batch in self.pending_retire.drain(..) {
            retire_batch(self.submission, batch);
        }
        Ok(std::mem::take(&mut self.out_lists))
    }

    #[inline]
    fn list7(&self) -> Option<&ID3D12GraphicsCommandList7> {
        if self.failed.is_some() {
            return None;
        }
        self.borrowed_list
            .as_ref()
            .or_else(|| self.active.as_ref().map(|b| &b.list7))
    }
}

impl ReplaySink for D3d12ReplaySink {
    fn begin_batch(&mut self, _batch: &CompiledBatch) {
        if self.failed.is_some() || self.borrowed_list.is_some() {
            return;
        }
        self.last_op_tag = "begin_batch";
        self.recorded_ops = 0;
        // Always match the submitting queue's command-list type (`self.alloc_kind`):
        // a `DIRECT` queue submission can contain compute-only guest lists (`queue_id == COMPUTE`),
        // and submitting a `D3D12_COMMAND_LIST_TYPE_COMPUTE` list onto `DIRECT` crashes `nvwgf2umx.dll`.
        let kind = self.alloc_kind;
        match acquire_batch(&self.device, kind) {
            Ok(mut cmd) => {
                cmd.pinned_resources = Some(Arc::clone(&self.resources));
                self.last_was_compute = kind == crate::allocators::COMPUTE;
                self.active = Some(cmd);
            }
            Err(e) => self.fail(ReplayErrStage::AcquireBatch, e),
        }
    }

    fn set_pso(&mut self, pso_key: u64) {
        if self.failed.is_some() {
            return;
        }
        self.note_op("set_pso");
        let Some(list7) = self.list7() else { return };
        if let Some(pso) = self.resources.psos.get(pso_key as usize) {
            // SAFETY: open list; strong COM ref pinned inside `self.resources`.
            unsafe { list7.SetPipelineState(pso) };
        }
    }

    fn set_gfx_root_signature(&mut self, root_key: u64) {
        if self.failed.is_some() {
            return;
        }
        self.note_op("set_gfx_root_sig");
        let Some(rs) = self.resources.root_sigs.get(root_key as usize).cloned() else {
            return;
        };
        if self.failed.is_some() {
            return;
        }
        self.last_was_compute = false;
        if let Some(list7) = self.list7() {
            // SAFETY: open list; strong COM ref pinned inside `self.resources`.
            unsafe { list7.SetGraphicsRootSignature(&rs) };
        }
    }

    fn set_cmp_root_signature(&mut self, root_key: u64) {
        if self.failed.is_some() {
            return;
        }
        self.note_op("set_cmp_root_sig");
        let Some(rs) = self.resources.root_sigs.get(root_key as usize).cloned() else {
            return;
        };
        if self.failed.is_some() {
            return;
        }
        self.last_was_compute = true;
        if let Some(list7) = self.list7() {
            // SAFETY: open list; strong COM ref pinned inside `self.resources`.
            unsafe { list7.SetComputeRootSignature(&rs) };
        }
    }

    fn set_descriptor_heaps(&mut self, view_heap: u64, sampler_heap: u64) {
        if self.failed.is_some() {
            return;
        }
        self.note_op("set_descriptor_heaps");
        let Some(list7) = self.list7() else { return };
        let mut heaps: [Option<ID3D12DescriptorHeap>; 2] = [None, None];
        let mut count = 0usize;
        // Unified 0-based handle indexing matching PSO/root-sig/resource tables.
        if let Some(idx) = resolve_heap_slot(view_heap, self.resources.heaps.len()) {
            heaps[count] = Some(self.resources.heaps[idx].clone());
            count += 1;
        }
        if let Some(idx) = resolve_heap_slot(sampler_heap, self.resources.heaps.len()) {
            heaps[count] = Some(self.resources.heaps[idx].clone());
            count += 1;
        }
        if count > 0 {
            // SAFETY: open list; descriptor heaps pinned in `self.resources`.
            unsafe { list7.SetDescriptorHeaps(&heaps[..count]) };
        }
    }

    fn set_topology(&mut self, topology: u32) {
        let Some(list7) = self.list7() else { return };
        // SAFETY: plain primitive topology enum set on open graphics list.
        unsafe { list7.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(topology as i32)) };
    }

    fn set_render_targets(&mut self, rts: &[u64], dsv: u64) {
        if self.failed.is_some() {
            return;
        }
        self.note_op("set_render_targets");
        let Some(list7) = self.list7() else { return };
        let mut rtv_handles: Vec<D3D12_CPU_DESCRIPTOR_HANDLE> = Vec::with_capacity(rts.len());
        for &idx in rts {
            let Some(&ptr) = self.resources.rtv_handle_ptrs.get(idx as usize) else {
                self.fail(
                    ReplayErrStage::SetRtsOob,
                    windows::core::Error::from(windows::Win32::Foundation::E_INVALIDARG),
                );
                return;
            };
            rtv_handles.push(D3D12_CPU_DESCRIPTOR_HANDLE { ptr });
        }
        let dsv_handle = if dsv == 0 {
            None
        } else {
            let Some(&ptr) = self.resources.dsv_handle_ptrs.get((dsv - 1) as usize) else {
                self.fail(
                    ReplayErrStage::SetDsvOob,
                    windows::core::Error::from(windows::Win32::Foundation::E_INVALIDARG),
                );
                return;
            };
            Some(D3D12_CPU_DESCRIPTOR_HANDLE { ptr })
        };
        let rtv_opt = (!rtv_handles.is_empty()).then_some(rtv_handles.as_slice());
        // SAFETY: open list; CPU descriptor handles come from immutable heaps pinned in `self.resources`.
        unsafe {
            list7.OMSetRenderTargets(
                rtv_handles.len() as u32,
                rtv_opt.map(<[D3D12_CPU_DESCRIPTOR_HANDLE]>::as_ptr),
                false,
                dsv_handle.as_ref().map(|h| h as *const _),
            );
        }
    }

    fn set_vertex_buffers(&mut self, start_slot: u16, views: &[VertexBufferViewPod]) {
        let Some(list7) = self.list7() else { return };
        let vbvs: Vec<D3D12_VERTEX_BUFFER_VIEW> = views
            .iter()
            .map(|v| D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: v.gpu_va,
                SizeInBytes: v.size_bytes,
                StrideInBytes: v.stride_bytes,
            })
            .collect();
        // SAFETY: open list; plain POD GPU virtual addresses.
        unsafe { list7.IASetVertexBuffers(start_slot as u32, Some(&vbvs)) };
    }

    fn set_index_buffer(&mut self, view: IndexBufferViewPod) {
        let Some(list7) = self.list7() else { return };
        let ibv = D3D12_INDEX_BUFFER_VIEW {
            BufferLocation: view.gpu_va,
            SizeInBytes: view.size_bytes,
            Format: DXGI_FORMAT(view.format as i32),
        };
        // SAFETY: open list; plain POD GPU virtual address.
        unsafe { list7.IASetIndexBuffer(Some(&ibv)) };
    }

    fn set_viewports(&mut self, viewports: &[ViewportPod]) {
        let Some(list7) = self.list7() else { return };
        let vps: Vec<D3D12_VIEWPORT> = viewports
            .iter()
            .map(|v| D3D12_VIEWPORT {
                TopLeftX: v.top_left_x,
                TopLeftY: v.top_left_y,
                Width: v.width,
                Height: v.height,
                MinDepth: v.min_depth,
                MaxDepth: v.max_depth,
            })
            .collect();
        // SAFETY: open list; plain POD viewports.
        unsafe { list7.RSSetViewports(&vps) };
    }

    fn set_scissors(&mut self, scissors: &[ScissorPod]) {
        let Some(list7) = self.list7() else { return };
        let rects: Vec<RECT> = scissors
            .iter()
            .map(|r| RECT {
                left: r.left,
                top: r.top,
                right: r.right,
                bottom: r.bottom,
            })
            .collect();
        // SAFETY: open list; plain POD scissor rects.
        unsafe { list7.RSSetScissorRects(&rects) };
    }

    fn set_blend_factor(&mut self, factor: Option<[f32; 4]>) {
        let Some(list7) = self.list7() else { return };
        // NVIDIA's D3D12 driver (`nvwgf2umx.dll`) dereferences the blend-factor pointer
        // unconditionally (NULL -> 0xC0000005 read 0x0); always pass explicit `[1.0; 4]` for default.
        let resolved = factor.unwrap_or([1.0; 4]);
        // SAFETY: open list; non-null 4-float POD blend factor on stack.
        unsafe { list7.OMSetBlendFactor(Some(&resolved)) };
    }

    fn set_stencil_ref(&mut self, reference: u32) {
        let Some(list7) = self.list7() else { return };
        // SAFETY: open list; plain stencil ref.
        unsafe { list7.OMSetStencilRef(reference) };
    }

    fn set_depth_bounds(&mut self, min: f32, max: f32) {
        let Some(list7) = self.list7() else { return };
        // SAFETY: open list; caller only records when device supports depth bounds.
        unsafe { list7.OMSetDepthBounds(min, max) };
    }

    fn set_depth_bias(&mut self, bias: [f32; 3]) {
        if self.failed.is_some() {
            return;
        }
        self.note_op("set_depth_bias");
        let Some(list7) = self.list7() else { return };
        match list7.cast::<ID3D12GraphicsCommandList9>() {
            Ok(list9) => {
                // SAFETY: open list supporting dynamic depth bias (`ID3D12GraphicsCommandList9`).
                unsafe { list9.RSSetDepthBias(bias[0], bias[1], bias[2]) };
            }
            Err(e) => self.fail(ReplayErrStage::SetDepthBiasCast, e),
        }
    }

    fn set_shading_rate(&mut self, base_rate: i32, combiners: Option<[i32; 2]>) {
        let Some(list7) = self.list7() else { return };
        let rate = D3D12_SHADING_RATE(base_rate);
        let decoded = combiners.map(|[c0, c1]| {
            [D3D12_SHADING_RATE_COMBINER(c0), D3D12_SHADING_RATE_COMBINER(c1)]
        });
        // SAFETY: open list; caller decoded rate and combiners through `crate::vrs`.
        unsafe {
            list7.RSSetShadingRate(rate, decoded.as_ref().map(|c| c.as_ptr()));
        }
    }

    fn set_shading_rate_image(&mut self, res_idx: u64) {
        if !crate::vrs::image_active() {
            return;
        }
        let Some(list7) = self.list7() else { return };
        let res = if res_idx == POD_HANDLE_NONE {
            None
        } else {
            self.resources.resources.get(res_idx as usize)
        };
        // SAFETY: open Tier-2 VRS list; resource (if `Some`) is pinned in `self.resources`.
        unsafe { list7.RSSetShadingRateImage(res) };
    }

    fn bind_table(&mut self, op: BindTableOp) {
        if self.failed.is_some() {
            return;
        }
        self.note_op("bind_table");
        let Some(list7) = self.list7() else { return };
        let param = op.root_param as u32;
        let handle = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: op.gpu_handle };
        // SAFETY: open list; GPU handle / VA belongs to currently bound heap or live buffer.
        unsafe {
            match op.heap_kind {
                BIND_GFX_TABLE => list7.SetGraphicsRootDescriptorTable(param, handle),
                BIND_CMP_TABLE => list7.SetComputeRootDescriptorTable(param, handle),
                BIND_GFX_CBV => list7.SetGraphicsRootConstantBufferView(param, op.gpu_handle),
                BIND_CMP_CBV => list7.SetComputeRootConstantBufferView(param, op.gpu_handle),
                BIND_GFX_SRV => list7.SetGraphicsRootShaderResourceView(param, op.gpu_handle),
                BIND_CMP_SRV => list7.SetComputeRootShaderResourceView(param, op.gpu_handle),
                BIND_GFX_UAV => list7.SetGraphicsRootUnorderedAccessView(param, op.gpu_handle),
                BIND_CMP_UAV => list7.SetComputeRootUnorderedAccessView(param, op.gpu_handle),
                _ if self.last_was_compute => list7.SetComputeRootDescriptorTable(param, handle),
                _ => list7.SetGraphicsRootDescriptorTable(param, handle),
            }
        }
    }

    fn set_root_const(&mut self, root_param: u16, dest_offset: u16, words: &[u32]) {
        if self.failed.is_some() {
            return;
        }
        self.note_op("set_root_const");
        self.emit_root_const(root_param, dest_offset, self.last_was_compute, words);
    }

    fn set_root_const_staged(
        &mut self,
        root_param: u16,
        dest_offset: u16,
        stage_mask: u32,
        words: &[u32],
    ) {
        if self.failed.is_some() {
            return;
        }
        self.note_op("set_root_const_staged");
        self.emit_root_const(root_param, dest_offset, stage_mask == ROOT_STAGE_CMP, words);
    }

    fn draw(&mut self, op: DrawOp, _flags: u8) {
        if self.failed.is_some() {
            return;
        }
        self.note_op("draw");
        let Some(list7) = self.list7() else { return };
        if op.vertex_or_index_count == 0 || op.instance_count == 0 {
            return;
        }
        // SAFETY: open list with caller-recorded PSO/root/target state.
        unsafe {
            if (op.flags & 1) != 0 {
                list7.DrawIndexedInstanced(
                    op.vertex_or_index_count,
                    op.instance_count,
                    op.first_vertex_or_index,
                    op.base_vertex,
                    op.first_instance,
                );
            } else {
                list7.DrawInstanced(
                    op.vertex_or_index_count,
                    op.instance_count,
                    op.first_vertex_or_index,
                    op.first_instance,
                );
            }
        }
    }

    fn dispatch(&mut self, op: DispatchOp, _flags: u8) {
        if self.failed.is_some() {
            return;
        }
        self.note_op(if (op.flags & DISPATCH_FLAG_MESH) != 0 {
            "dispatch_mesh"
        } else {
            "dispatch"
        });
        let Some(list7) = self.list7() else { return };
        if op.groups_x == 0 || op.groups_y == 0 || op.groups_z == 0 {
            return;
        }
        if (op.flags & DISPATCH_FLAG_MESH) != 0 {
            // SAFETY: open graphics list with caller-recorded native mesh PSO/root state.
            unsafe { list7.DispatchMesh(op.groups_x, op.groups_y, op.groups_z) };
        } else {
            // SAFETY: open list with caller-recorded compute PSO/root state.
            unsafe { list7.Dispatch(op.groups_x, op.groups_y, op.groups_z) };
        }
    }

    fn copy(&mut self, op: CopyOp, flags: u8) {
        self.copy_with_payload(op, flags, &[]);
    }

    fn copy_with_payload(&mut self, op: CopyOp, _flags: u8, payload: &[u8]) {
        if self.failed.is_some() {
            return;
        }
        let op_tag = match op.kind {
            COPY_KIND_BUFFER_REGION => "copy_buffer_region",
            COPY_KIND_RESOURCE => "copy_resource",
            COPY_KIND_TEXTURE_REGION => "copy_texture_region",
            COPY_KIND_CLEAR_RTV => "clear_rtv",
            COPY_KIND_CLEAR_DSV => "clear_dsv",
            COPY_KIND_CLEAR_UAV_UINT => "clear_uav_uint",
            COPY_KIND_CLEAR_UAV_FLOAT => "clear_uav_float",
            COPY_KIND_RESOLVE => "resolve",
            COPY_KIND_EXECUTE_INDIRECT => "execute_indirect",
            COPY_KIND_DISCARD_RESOURCE => "discard_resource",
            COPY_KIND_WRITE_BUFFER_IMMEDIATE => "write_buffer_immediate",
            COPY_KIND_BEGIN_QUERY => "begin_query",
            COPY_KIND_END_QUERY => "end_query",
            COPY_KIND_RESOLVE_QUERY_DATA => "resolve_query_data",
            _ => "copy_other",
        };
        self.note_op(op_tag);
        let Some(list7) = self.list7() else { return };
        if op.len_bytes == 0 {
            return;
        }
        match op.kind {
            COPY_KIND_BUFFER_REGION => {
                let (Some(dst), Some(src)) = (
                    self.resources.resources.get(op.dst_addr as usize),
                    self.resources.resources.get(op.src_addr as usize),
                ) else {
                    self.fail(
                        ReplayErrStage::CopyInvalid,
                        windows::core::Error::from(windows::Win32::Foundation::E_INVALIDARG),
                    );
                    return;
                };
                let (dst_offset, src_offset) = decode_copy_offsets(payload);
                // SAFETY: open list; resources pinned in `self.resources`.
                unsafe { list7.CopyBufferRegion(dst, dst_offset, src, src_offset, op.len_bytes) };
            }
            COPY_KIND_RESOURCE => {
                let (Some(dst), Some(src)) = (
                    self.resources.resources.get(op.dst_addr as usize),
                    self.resources.resources.get(op.src_addr as usize),
                ) else {
                    self.fail(
                        ReplayErrStage::CopyInvalid,
                        windows::core::Error::from(windows::Win32::Foundation::E_INVALIDARG),
                    );
                    return;
                };
                // SAFETY: open list; resources pinned in `self.resources`.
                unsafe { list7.CopyResource(dst, src) };
            }
            COPY_KIND_TEXTURE_REGION => {
                let (Some(dst), Some(src)) = (
                    self.resources.resources.get(op.dst_addr as usize),
                    self.resources.resources.get(op.src_addr as usize),
                ) else {
                    self.fail(
                        ReplayErrStage::CopyInvalid,
                        windows::core::Error::from(windows::Win32::Foundation::E_INVALIDARG),
                    );
                    return;
                };
                if payload.len() < std::mem::size_of::<CopyTextureRegionPod>() {
                    self.fail(
                        ReplayErrStage::CopyInvalid,
                        windows::core::Error::from(windows::Win32::Foundation::E_INVALIDARG),
                    );
                    return;
                }
                let mut pod = CopyTextureRegionPod::default();
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        payload.as_ptr(),
                        std::ptr::from_mut(&mut pod).cast::<u8>(),
                        std::mem::size_of::<CopyTextureRegionPod>(),
                    );
                }
                let dst_loc = build_copy_location(dst, pod.dst_kind, &pod.dst_footprint_bytes);
                let src_loc = build_copy_location(src, pod.src_kind, &pod.src_footprint_bytes);
                let b = D3D12_BOX {
                    left: pod.source_box[0],
                    top: pod.source_box[1],
                    front: pod.source_box[2],
                    right: pod.source_box[3],
                    bottom: pod.source_box[4],
                    back: pod.source_box[5],
                };
                let box_ptr = (pod.has_box != 0).then_some(&b as *const _);
                // SAFETY: open list; both `dst` and `src` COM resources pinned in `self.resources`.
                unsafe {
                    list7.CopyTextureRegion(&dst_loc, pod.dst_x, pod.dst_y, pod.dst_z, &src_loc, box_ptr);
                }
            }
            COPY_KIND_CLEAR_RTV => {
                let Some(&ptr) = self.resources.rtv_handle_ptrs.get(op.dst_addr as usize) else {
                    self.fail(
                        ReplayErrStage::CopyInvalid,
                        windows::core::Error::from(windows::Win32::Foundation::E_INVALIDARG),
                    );
                    return;
                };
                let rect_count = op.src_addr as usize;
                let need_bytes = (4 + rect_count.saturating_mul(4)).saturating_mul(4);
                if payload.len() < need_bytes {
                    self.fail(
                        ReplayErrStage::CopyInvalid,
                        windows::core::Error::from(windows::Win32::Foundation::E_INVALIDARG),
                    );
                    return;
                }
                let color = [
                    f32::from_ne_bytes(payload[0..4].try_into().unwrap()),
                    f32::from_ne_bytes(payload[4..8].try_into().unwrap()),
                    f32::from_ne_bytes(payload[8..12].try_into().unwrap()),
                    f32::from_ne_bytes(payload[12..16].try_into().unwrap()),
                ];
                let mut rects = Vec::<RECT>::with_capacity(rect_count);
                for i in 0..rect_count {
                    let off = 16 + i * 16;
                    rects.push(RECT {
                        left: i32::from_ne_bytes(payload[off..off + 4].try_into().unwrap()),
                        top: i32::from_ne_bytes(payload[off + 4..off + 8].try_into().unwrap()),
                        right: i32::from_ne_bytes(payload[off + 8..off + 12].try_into().unwrap()),
                        bottom: i32::from_ne_bytes(payload[off + 12..off + 16].try_into().unwrap()),
                    });
                }
                let handle = D3D12_CPU_DESCRIPTOR_HANDLE { ptr };
                let r_opt = (!rects.is_empty()).then_some(rects.as_slice());
                // SAFETY: open list; CPU RTV handle pinned inside `self.resources`.
                unsafe { list7.ClearRenderTargetView(handle, &color, r_opt) };
            }
            COPY_KIND_CLEAR_DSV => {
                let Some(&ptr) = self.resources.dsv_handle_ptrs.get(op.dst_addr as usize) else {
                    self.fail(
                        ReplayErrStage::CopyInvalid,
                        windows::core::Error::from(windows::Win32::Foundation::E_INVALIDARG),
                    );
                    return;
                };
                let rect_count = op.src_addr as usize;
                let need_bytes = (4 + rect_count.saturating_mul(4)).saturating_mul(4);
                if payload.len() < need_bytes {
                    self.fail(
                        ReplayErrStage::CopyInvalid,
                        windows::core::Error::from(windows::Win32::Foundation::E_INVALIDARG),
                    );
                    return;
                }
                let clear_flags = u32::from_ne_bytes(payload[0..4].try_into().unwrap());
                let depth = f32::from_ne_bytes(payload[4..8].try_into().unwrap());
                let stencil = u32::from_ne_bytes(payload[8..12].try_into().unwrap()) as u8;
                let mut rects = Vec::<RECT>::with_capacity(rect_count);
                for i in 0..rect_count {
                    let off = 16 + i * 16;
                    rects.push(RECT {
                        left: i32::from_ne_bytes(payload[off..off + 4].try_into().unwrap()),
                        top: i32::from_ne_bytes(payload[off + 4..off + 8].try_into().unwrap()),
                        right: i32::from_ne_bytes(payload[off + 8..off + 12].try_into().unwrap()),
                        bottom: i32::from_ne_bytes(payload[off + 12..off + 16].try_into().unwrap()),
                    });
                }
                let handle = D3D12_CPU_DESCRIPTOR_HANDLE { ptr };
                let r_opt = (!rects.is_empty()).then_some(rects.as_slice());
                // SAFETY: open list; CPU DSV handle pinned inside `self.resources`.
                unsafe {
                    list7.ClearDepthStencilView(
                        handle,
                        D3D12_CLEAR_FLAGS(clear_flags as i32),
                        depth,
                        stencil,
                        r_opt,
                    );
                }
            }
            COPY_KIND_EXECUTE_INDIRECT => {
                if payload.len() < std::mem::size_of::<ExecuteIndirectPod>() {
                    self.fail(
                        ReplayErrStage::CopyInvalid,
                        windows::core::Error::from(windows::Win32::Foundation::E_INVALIDARG),
                    );
                    return;
                }
                let mut ei = ExecuteIndirectPod::default();
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        payload.as_ptr(),
                        std::ptr::from_mut(&mut ei).cast::<u8>(),
                        std::mem::size_of::<ExecuteIndirectPod>(),
                    );
                }
                let (Some(sig), Some(arg_buf)) = (
                    self.resources.cmd_sigs.get(ei.sig_idx as usize),
                    self.resources.resources.get(op.dst_addr as usize),
                ) else {
                    self.fail(
                        ReplayErrStage::CopyInvalid,
                        windows::core::Error::from(windows::Win32::Foundation::E_INVALIDARG),
                    );
                    return;
                };
                let cnt_buf = if op.src_addr == POD_HANDLE_NONE {
                    None
                } else {
                    let Some(buf) = self.resources.resources.get(op.src_addr as usize) else {
                        self.fail(
                            ReplayErrStage::CopyInvalid,
                            windows::core::Error::from(windows::Win32::Foundation::E_INVALIDARG),
                        );
                        return;
                    };
                    Some(buf)
                };
                // SAFETY: open list; signature, argument, and optional count buffer pinned in `self.resources`.
                unsafe {
                    list7.ExecuteIndirect(
                        sig,
                        op.len_bytes as u32,
                        arg_buf,
                        ei.arg_offset,
                        cnt_buf,
                        ei.count_offset,
                    );
                }
            }
            COPY_KIND_DISCARD_RESOURCE => {
                let Some(res) = self.resources.resources.get(op.dst_addr as usize) else {
                    self.fail(
                        ReplayErrStage::CopyInvalid,
                        windows::core::Error::from(windows::Win32::Foundation::E_INVALIDARG),
                    );
                    return;
                };
                let region = if payload.len() >= 16 {
                    let has_reg = u32::from_ne_bytes(payload[0..4].try_into().unwrap());
                    let first = u32::from_ne_bytes(payload[4..8].try_into().unwrap());
                    let count = u32::from_ne_bytes(payload[8..12].try_into().unwrap());
                    (has_reg != 0).then_some(D3D12_DISCARD_REGION {
                        NumRects: 0,
                        pRects: std::ptr::null(),
                        FirstSubresource: first,
                        NumSubresources: count,
                    })
                } else {
                    None
                };
                // SAFETY: open list; resource pinned in `self.resources`.
                unsafe { list7.DiscardResource(res, region.as_ref().map(|r| r as *const _)) };
            }
            COPY_KIND_CLEAR_UAV_UINT | COPY_KIND_CLEAR_UAV_FLOAT => {
                if payload.len() < 32 {
                    self.fail(
                        ReplayErrStage::CopyInvalid,
                        windows::core::Error::from(windows::Win32::Foundation::E_INVALIDARG),
                    );
                    return;
                }
                let (Some(&cpu_ptr), Some(res)) = (
                    self.resources.uav_handle_ptrs.get(op.dst_addr as usize),
                    self.resources.resources.get(op.src_addr as usize),
                ) else {
                    self.fail(
                        ReplayErrStage::CopyInvalid,
                        windows::core::Error::from(windows::Win32::Foundation::E_INVALIDARG),
                    );
                    return;
                };
                let gpu_ptr = u64::from_ne_bytes(payload[0..8].try_into().unwrap());
                let rect_count = u32::from_ne_bytes(payload[8..12].try_into().unwrap()) as usize;
                let need_bytes = 32usize.saturating_add(rect_count.saturating_mul(16));
                if payload.len() < need_bytes {
                    self.fail(
                        ReplayErrStage::CopyInvalid,
                        windows::core::Error::from(windows::Win32::Foundation::E_INVALIDARG),
                    );
                    return;
                }
                let mut rects = Vec::<RECT>::with_capacity(rect_count);
                for i in 0..rect_count {
                    let off = 32 + i * 16;
                    rects.push(RECT {
                        left: i32::from_ne_bytes(payload[off..off + 4].try_into().unwrap()),
                        top: i32::from_ne_bytes(payload[off + 4..off + 8].try_into().unwrap()),
                        right: i32::from_ne_bytes(payload[off + 8..off + 12].try_into().unwrap()),
                        bottom: i32::from_ne_bytes(payload[off + 12..off + 16].try_into().unwrap()),
                    });
                }
                let gpu = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu_ptr };
                let cpu = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu_ptr };
                if op.kind == COPY_KIND_CLEAR_UAV_UINT {
                    let vals = [
                        u32::from_ne_bytes(payload[16..20].try_into().unwrap()),
                        u32::from_ne_bytes(payload[20..24].try_into().unwrap()),
                        u32::from_ne_bytes(payload[24..28].try_into().unwrap()),
                        u32::from_ne_bytes(payload[28..32].try_into().unwrap()),
                    ];
                    // SAFETY: open list; CPU UAV handle & resource pinned in `self.resources`;
                    // GPU descriptor slot lives inside the currently bound shader-visible heap.
                    unsafe { list7.ClearUnorderedAccessViewUint(gpu, cpu, res, &vals, &rects) };
                } else {
                    let vals = [
                        f32::from_ne_bytes(payload[16..20].try_into().unwrap()),
                        f32::from_ne_bytes(payload[20..24].try_into().unwrap()),
                        f32::from_ne_bytes(payload[24..28].try_into().unwrap()),
                        f32::from_ne_bytes(payload[28..32].try_into().unwrap()),
                    ];
                    // SAFETY: open list; CPU UAV handle & resource pinned in `self.resources`.
                    unsafe { list7.ClearUnorderedAccessViewFloat(gpu, cpu, res, &vals, &rects) };
                }
            }
            COPY_KIND_RESOLVE => {
                let (Some(dst), Some(src)) = (
                    self.resources.resources.get(op.dst_addr as usize),
                    self.resources.resources.get(op.src_addr as usize),
                ) else {
                    self.fail(
                        ReplayErrStage::CopyInvalid,
                        windows::core::Error::from(windows::Win32::Foundation::E_INVALIDARG),
                    );
                    return;
                };
                if payload.len() < std::mem::size_of::<ResolvePod>() {
                    self.fail(
                        ReplayErrStage::CopyInvalid,
                        windows::core::Error::from(windows::Win32::Foundation::E_INVALIDARG),
                    );
                    return;
                }
                let mut rp = ResolvePod::default();
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        payload.as_ptr(),
                        std::ptr::from_mut(&mut rp).cast::<u8>(),
                        std::mem::size_of::<ResolvePod>(),
                    );
                }
                let fmt = DXGI_FORMAT(rp.format as i32);
                // SAFETY: open list; both `dst` and `src` COM resources pinned in `self.resources`.
                unsafe {
                    if rp.has_rect != 0 {
                        let rect = RECT {
                            left: rp.rect.left,
                            top: rp.rect.top,
                            right: rp.rect.right,
                            bottom: rp.rect.bottom,
                        };
                        list7.ResolveSubresourceRegion(
                            dst,
                            rp.dst_sub,
                            0,
                            0,
                            src,
                            rp.src_sub,
                            Some(&rect),
                            fmt,
                            D3D12_RESOLVE_MODE_AVERAGE,
                        );
                    } else {
                        list7.ResolveSubresource(dst, rp.dst_sub, src, rp.src_sub, fmt);
                    }
                }
            }
            COPY_KIND_WRITE_BUFFER_IMMEDIATE => {
                if payload.len() < std::mem::size_of::<WriteBufferImmediatePod>() {
                    self.fail(
                        ReplayErrStage::CopyInvalid,
                        windows::core::Error::from(windows::Win32::Foundation::E_INVALIDARG),
                    );
                    return;
                }
                let mut wb = WriteBufferImmediatePod::default();
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        payload.as_ptr(),
                        std::ptr::from_mut(&mut wb).cast::<u8>(),
                        std::mem::size_of::<WriteBufferImmediatePod>(),
                    );
                }
                if wb.dst_gpu_va == 0 {
                    return;
                }
                let param = D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
                    Dest: wb.dst_gpu_va,
                    Value: wb.value,
                };
                // Match D3D12 semantics: `0` (DEFAULT) and invalid values pass `None`;
                // `1` (MARKER_IN) and `2` (MARKER_OUT) pass explicit mode pointer.
                let mode = D3D12_WRITEBUFFERIMMEDIATE_MODE(wb.mode as i32);
                let mode_ptr = matches!(wb.mode, 1 | 2).then_some(std::ptr::from_ref(&mode));
                // SAFETY: `ID3D12GraphicsCommandList7` inherits `ID3D12GraphicsCommandList2`.
                unsafe { list7.WriteBufferImmediate(1, &param, mode_ptr) };
            }
            COPY_KIND_BEGIN_QUERY | COPY_KIND_END_QUERY => {
                if payload.len() < std::mem::size_of::<QueryOpPod>() {
                    self.fail(
                        ReplayErrStage::CopyInvalid,
                        windows::core::Error::from(windows::Win32::Foundation::E_INVALIDARG),
                    );
                    return;
                }
                let mut qp = QueryOpPod::default();
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        payload.as_ptr(),
                        std::ptr::from_mut(&mut qp).cast::<u8>(),
                        std::mem::size_of::<QueryOpPod>(),
                    );
                }
                let Some(heap) = self
                    .resources
                    .query_heaps
                    .iter()
                    .find(|qh| qh.as_raw() as u64 == qp.query_heap_raw)
                else {
                    self.fail(
                        ReplayErrStage::CopyInvalid,
                        windows::core::Error::from(windows::Win32::Foundation::E_INVALIDARG),
                    );
                    return;
                };
                let qtype = D3D12_QUERY_TYPE(qp.query_type);
                // SAFETY: open list; strong `ID3D12QueryHeap` COM ref pinned in `self.resources.query_heaps`.
                unsafe {
                    if op.kind == COPY_KIND_BEGIN_QUERY {
                        list7.BeginQuery(heap, qtype, qp.index);
                    } else {
                        list7.EndQuery(heap, qtype, qp.index);
                    }
                }
            }
            COPY_KIND_RESOLVE_QUERY_DATA => {
                if payload.len() < std::mem::size_of::<ResolveQueryDataPod>() {
                    self.fail(
                        ReplayErrStage::CopyInvalid,
                        windows::core::Error::from(windows::Win32::Foundation::E_INVALIDARG),
                    );
                    return;
                }
                let mut rq = ResolveQueryDataPod::default();
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        payload.as_ptr(),
                        std::ptr::from_mut(&mut rq).cast::<u8>(),
                        std::mem::size_of::<ResolveQueryDataPod>(),
                    );
                }
                let Some(heap) = self
                    .resources
                    .query_heaps
                    .iter()
                    .find(|qh| qh.as_raw() as u64 == rq.query_heap_raw)
                else {
                    self.fail(
                        ReplayErrStage::CopyInvalid,
                        windows::core::Error::from(windows::Win32::Foundation::E_INVALIDARG),
                    );
                    return;
                };
                let Some(dst) = self.resources.resources.get(op.dst_addr as usize) else {
                    self.fail(
                        ReplayErrStage::CopyInvalid,
                        windows::core::Error::from(windows::Win32::Foundation::E_INVALIDARG),
                    );
                    return;
                };
                // SAFETY: open list; query heap and readback buffer pinned in `self.resources`.
                unsafe {
                    list7.ResolveQueryData(
                        heap,
                        D3D12_QUERY_TYPE(rq.query_type),
                        rq.start_index,
                        rq.num_queries,
                        dst,
                        rq.dst_buffer_offset,
                    );
                }
            }
            _ => {}
        }
    }

    fn barrier(&mut self, count: u32, elem_size: u32, sync_scope: u32, raw_bytes: &[u8]) {
        self.barrier_at(usize::MAX, usize::MAX, count, elem_size, sync_scope, raw_bytes);
    }

    fn barrier_at(
        &mut self,
        stream_idx: usize,
        op_idx: usize,
        count: u32,
        elem_size: u32,
        sync_scope: u32,
        raw_bytes: &[u8],
    ) {
        if self.failed.is_some() {
            return;
        }
        self.note_op(match sync_scope {
            BARRIER_SCOPE_GLOBAL => "barrier_global",
            BARRIER_SCOPE_BUFFER => "barrier_buffer",
            BARRIER_SCOPE_TEXTURE => "barrier_texture",
            _ => "barrier_other",
        });
        let Some(list7) = self.list7() else { return };
        if count == 0 || raw_bytes.is_empty() {
            return;
        }
        let expected = (count as usize).saturating_mul(elem_size as usize);
        if raw_bytes.len() < expected {
            return;
        }
        match sync_scope {
            BARRIER_SCOPE_GLOBAL
                if elem_size as usize == std::mem::size_of::<D3D12_GLOBAL_BARRIER>() =>
            {
                let mut copied = Vec::<D3D12_GLOBAL_BARRIER>::with_capacity(count as usize);
                // SAFETY: `raw_bytes` has at least `count * size_of::<D3D12_GLOBAL_BARRIER>()` bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        raw_bytes.as_ptr(),
                        copied.as_mut_ptr().cast::<u8>(),
                        expected,
                    );
                    copied.set_len(count as usize);
                    let group = D3D12_BARRIER_GROUP {
                        Type: D3D12_BARRIER_TYPE_GLOBAL,
                        NumBarriers: count,
                        Anonymous: D3D12_BARRIER_GROUP_0 {
                            pGlobalBarriers: copied.as_ptr(),
                        },
                    };
                    list7.Barrier(&[group]);
                }
            }
            BARRIER_SCOPE_BUFFER
                if elem_size as usize == std::mem::size_of::<D3D12_BUFFER_BARRIER>() =>
            {
                let mut copied = Vec::<D3D12_BUFFER_BARRIER>::with_capacity(count as usize);
                // SAFETY: `raw_bytes` has `count * size_of::<D3D12_BUFFER_BARRIER>()` bytes;
                // `pResource` inside `D3D12_BUFFER_BARRIER` is `ManuallyDrop` so drop never releases,
                // and caller pins referenced COM objects inside `self.resources`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        raw_bytes.as_ptr(),
                        copied.as_mut_ptr().cast::<u8>(),
                        expected,
                    );
                    copied.set_len(count as usize);
                    copied.retain(|b| {
                        b.pResource.as_ref().is_none_or(|r| {
                            !crate::heapfeed::is_l0_buffer_raw(r.as_raw() as usize)
                        })
                    });
                    if copied.is_empty() {
                        return;
                    }
                    let group = D3D12_BARRIER_GROUP {
                        Type: D3D12_BARRIER_TYPE_BUFFER,
                        NumBarriers: copied.len() as u32,
                        Anonymous: D3D12_BARRIER_GROUP_0 {
                            pBufferBarriers: copied.as_ptr(),
                        },
                    };
                    list7.Barrier(&[group]);
                }
            }
            BARRIER_SCOPE_TEXTURE
                if elem_size as usize == std::mem::size_of::<D3D12_TEXTURE_BARRIER>() =>
            {
                if !validate_pod_texture_barriers(raw_bytes, count, elem_size) {
                    self.fail(
                        ReplayErrStage::CopyInvalid,
                        windows::core::Error::from(windows::Win32::Foundation::E_INVALIDARG),
                    );
                    return;
                }
                let mut copied = Vec::<D3D12_TEXTURE_BARRIER>::with_capacity(count as usize);
                // SAFETY: `raw_bytes` has `count * size_of::<D3D12_TEXTURE_BARRIER>()` bytes;
                // `pResource` is `ManuallyDrop` and pinned inside `self.resources`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        raw_bytes.as_ptr(),
                        copied.as_mut_ptr().cast::<u8>(),
                        expected,
                    );
                    copied.set_len(count as usize);
                    if let Some(plan) = self.split_plan.as_ref()
                        && !plan.rewritten_ends.is_empty()
                        && stream_idx != usize::MAX
                    {
                        for (elem_idx, b) in copied.iter_mut().enumerate() {
                            if let Some(end_tex) =
                                plan.rewritten_ends.get(&(stream_idx, op_idx, elem_idx))
                            {
                                b.SyncBefore = D3D12_BARRIER_SYNC(end_tex.sync[0] as i32);
                                b.SyncAfter = D3D12_BARRIER_SYNC(end_tex.sync[1] as i32);
                            }
                        }
                    }
                    let group = D3D12_BARRIER_GROUP {
                        Type: D3D12_BARRIER_TYPE_TEXTURE,
                        NumBarriers: count,
                        Anonymous: D3D12_BARRIER_GROUP_0 {
                            pTextureBarriers: copied.as_ptr(),
                        },
                    };
                    list7.Barrier(&[group]);
                }
            }
            _ => {}
        }
    }

    fn on_stream_boundary(&mut self, prev_had_writes: bool) {
        if !prev_had_writes
            || self.failed.is_some()
            || self.borrowed_list.is_some()
            || !frame_compiler::cross_list_barrier_enabled()
        {
            return;
        }
        let Some(list7) = self.list7() else { return };
        // On AMD RDNA2 (`amdxc64.dll`), merging two logical lists into one physical
        // `ID3D12GraphicsCommandList7` removes the driver's implicit per-list
        // RB/DB/GL2 drain; flush pending writes with a legal Enhanced Global Barrier
        // before the next coalesced logical list begins.
        let gb = D3D12_GLOBAL_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_ALL,
            SyncAfter: D3D12_BARRIER_SYNC_ALL,
            AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
            AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
        };
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pGlobalBarriers: &gb,
            },
        };
        // SAFETY: open `ID3D12GraphicsCommandList7`; `SYNC_ALL/ACCESS_COMMON` global barrier
        // is legal on both `DIRECT` and `COMPUTE` queues.
        unsafe { list7.Barrier(&[group]) };
        frame_compiler::record_cross_list_barrier();
    }

    fn marker(&mut self, _op: MarkerOp, name: &str) {
        let Some(list7) = self.list7() else { return };
        if name.is_empty() {
            return;
        }
        let mut wide: Vec<u16> = name.encode_utf16().collect();
        wide.push(0);
        // SAFETY: open list and NUL-terminated UTF-16 marker string.
        unsafe {
            list7.SetMarker(0, Some(wide.as_ptr().cast()), (wide.len() * 2) as u32);
        }
    }

    fn end_batch(&mut self, batch: &CompiledBatch) {
        if self.borrowed_list.is_some() {
            if let Some(plan) = self.split_plan.as_ref()
                && let Some(begins) = plan.hoisted_begins.get(&(batch.batch_index as usize))
                && !begins.is_empty()
                && let Some(list7) = self.list7()
            {
                crate::barriers::record_textures7(list7, begins);
            }
            return;
        }
        if self.failed.is_some() {
            if let Some(open) = self.active.take() {
                recycle_unsubmitted_batch(open);
            }
            return;
        }
        if let Some(plan) = self.split_plan.as_ref()
            && let Some(begins) = plan.hoisted_begins.get(&(batch.batch_index as usize))
            && !begins.is_empty()
            && let Some(list7) = self.active.as_ref().map(|b| &b.list7)
        {
            crate::barriers::record_textures7(list7, begins);
        }
        if let Some(mut open) = self.active.take() {
            match open.close_into() {
                Ok(cmd) => {
                    self.out_lists.push(cmd);
                    self.pending_retire.push(open);
                }
                Err(e) => {
                    // `open` failed `Close()`; drop poisoned pair without resetting its allocator.
                    drop(open);
                    self.fail(ReplayErrStage::CloseD3d, e);
                }
            }
        }
    }
}

impl D3d12ReplaySink {
    #[inline]
    fn emit_root_const(&self, root_param: u16, dest_offset: u16, compute: bool, words: &[u32]) {
        let Some(list7) = self.list7() else { return };
        if words.is_empty() {
            return;
        }
        // SAFETY: open list; plain `u32` inline root constants.
        unsafe {
            if compute {
                list7.SetComputeRoot32BitConstants(
                    root_param as u32,
                    words.len() as u32,
                    words.as_ptr().cast(),
                    dest_offset as u32,
                );
            } else {
                list7.SetGraphicsRoot32BitConstants(
                    root_param as u32,
                    words.len() as u32,
                    words.as_ptr().cast(),
                    dest_offset as u32,
                );
            }
        }
    }
}

#[inline(always)]
fn resolve_heap_slot(handle: u64, heap_count: usize) -> Option<usize> {
    if handle == POD_HANDLE_NONE {
        return None;
    }
    let idx = handle as usize;
    (idx < heap_count).then_some(idx)
}

#[inline(always)]
fn decode_copy_offsets(payload: &[u8]) -> (u64, u64) {
    if payload.len() >= 16 {
        let dst = u64::from_ne_bytes(payload[0..8].try_into().unwrap());
        let src = u64::from_ne_bytes(payload[8..16].try_into().unwrap());
        (dst, src)
    } else {
        (0, 0)
    }
}

/// Reconstructs a borrowed `D3D12_TEXTURE_COPY_LOCATION` whose `pResource` is
/// `ManuallyDrop` and stays alive via `PodReplayResources::resources`.
#[inline]
fn build_copy_location(
    res: &ID3D12Resource,
    kind: u32,
    footprint_bytes: &[u8; 32],
) -> D3D12_TEXTURE_COPY_LOCATION {
    let mut loc = D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(res) },
        Type: D3D12_TEXTURE_COPY_TYPE(kind as i32),
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    const _: () = assert!(
        std::mem::size_of::<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>() == 32
    );
    // SAFETY: `D3D12_TEXTURE_COPY_LOCATION_0` begins with the 32-byte footprint/index union.
    unsafe {
        if kind == 1 {
            std::ptr::copy_nonoverlapping(
                footprint_bytes.as_ptr(),
                std::ptr::from_mut(&mut loc.Anonymous.PlacedFootprint).cast::<u8>(),
                32,
            );
        } else {
            loc.Anonymous.SubresourceIndex =
                u64::from_ne_bytes(footprint_bytes[0..8].try_into().unwrap()) as u32;
        }
    }
    loc
}

/// One captured `HostList` POD stream paired with its strong COM side-table.
pub(crate) struct PodRunInput {
    pub(crate) stream: PodStream,
    pub(crate) resources: Arc<PodReplayResources>,
}

/// Per-stream local-to-merged 0-based handle remapping tables.
#[derive(Default)]
struct StreamRemap {
    psos: Vec<u64>,
    roots: Vec<u64>,
    heaps: Vec<u64>,
    resources: Vec<u64>,
    cmd_sigs: Vec<u64>,
    rtvs: Vec<u64>,
    dsvs: Vec<u64>,
    uavs: Vec<u64>,
}

struct MergedRemapper {
    maps: Vec<StreamRemap>,
}

impl HandleRemapper for MergedRemapper {
    #[inline(always)]
    fn map_pso(&self, stream_idx: usize, key: u64) -> u64 {
        self.maps
            .get(stream_idx)
            .and_then(|m| m.psos.get(key as usize).copied())
            .unwrap_or(POD_HANDLE_NONE)
    }
    #[inline(always)]
    fn map_root(&self, stream_idx: usize, key: u64) -> u64 {
        self.maps
            .get(stream_idx)
            .and_then(|m| m.roots.get(key as usize).copied())
            .unwrap_or(POD_HANDLE_NONE)
    }
    #[inline(always)]
    fn map_heap(&self, stream_idx: usize, key: u64) -> u64 {
        self.maps
            .get(stream_idx)
            .and_then(|m| m.heaps.get(key as usize).copied())
            .unwrap_or(POD_HANDLE_NONE)
    }
    #[inline(always)]
    fn map_resource(&self, stream_idx: usize, key: u64) -> u64 {
        self.maps
            .get(stream_idx)
            .and_then(|m| m.resources.get(key as usize).copied())
            .unwrap_or(POD_HANDLE_NONE)
    }
    #[inline(always)]
    fn map_cmd_sig(&self, stream_idx: usize, key: u64) -> u64 {
        self.maps
            .get(stream_idx)
            .and_then(|m| m.cmd_sigs.get(key as usize).copied())
            .unwrap_or(POD_HANDLE_NONE)
    }
    #[inline(always)]
    fn map_rtv(&self, stream_idx: usize, key: u64) -> u64 {
        self.maps
            .get(stream_idx)
            .and_then(|m| m.rtvs.get(key as usize).copied())
            .unwrap_or(POD_HANDLE_NONE)
    }
    #[inline(always)]
    fn map_dsv(&self, stream_idx: usize, key: u64) -> u64 {
        self.maps
            .get(stream_idx)
            .and_then(|m| m.dsvs.get(key as usize).copied())
            .unwrap_or(POD_HANDLE_NONE)
    }
    #[inline(always)]
    fn map_uav(&self, stream_idx: usize, key: u64) -> u64 {
        self.maps
            .get(stream_idx)
            .and_then(|m| m.uavs.get(key as usize).copied())
            .unwrap_or(POD_HANDLE_NONE)
    }
}

fn intern_by_key<T: Clone>(
    raw_key: usize,
    item: &T,
    out: &mut Vec<T>,
    dedup: &mut FastMap<usize, u64>,
) -> u64 {
    if let Some(&idx) = dedup.get(&raw_key) {
        return idx;
    }
    let idx = out.len() as u64;
    out.push(item.clone());
    dedup.insert(raw_key, idx);
    idx
}

fn intern_view_by_key<T: Clone>(
    key: ViewSnapshotKey,
    item: &T,
    out: &mut Vec<T>,
    dedup: &mut FastMap<ViewSnapshotKey, u64>,
) -> u64 {
    if let Some(&idx) = dedup.get(&key) {
        return idx;
    }
    let idx = out.len() as u64;
    out.push(item.clone());
    dedup.insert(key, idx);
    idx
}

fn merge_pod_resources(inputs: &[PodRunInput]) -> (PodReplayResources, MergedRemapper) {
    let mut merged = PodReplayResources::default();
    let mut pso_dedup = FastMap::<usize, u64>::default();
    let mut root_dedup = FastMap::<usize, u64>::default();
    let mut heap_dedup = FastMap::<usize, u64>::default();
    let mut res_dedup = FastMap::<usize, u64>::default();
    let mut sig_dedup = FastMap::<usize, u64>::default();
    let mut qheap_dedup = FastMap::<usize, u64>::default();
    let mut rtv_dedup = FastMap::<ViewSnapshotKey, u64>::default();
    let mut dsv_dedup = FastMap::<ViewSnapshotKey, u64>::default();
    let mut uav_dedup = FastMap::<ViewSnapshotKey, u64>::default();
    let mut maps = Vec::with_capacity(inputs.len());
    for input in inputs {
        let mut sr = StreamRemap {
            psos: Vec::with_capacity(input.resources.psos.len()),
            roots: Vec::with_capacity(input.resources.root_sigs.len()),
            heaps: Vec::with_capacity(input.resources.heaps.len()),
            resources: Vec::with_capacity(input.resources.resources.len()),
            cmd_sigs: Vec::with_capacity(input.resources.cmd_sigs.len()),
            rtvs: Vec::with_capacity(input.resources.rtv_snapshots.len()),
            dsvs: Vec::with_capacity(input.resources.dsv_snapshots.len()),
            uavs: Vec::with_capacity(input.resources.uav_snapshots.len()),
        };
        for p in &input.resources.psos {
            sr.psos.push(intern_by_key(p.as_raw() as usize, p, &mut merged.psos, &mut pso_dedup));
        }
        for r in &input.resources.root_sigs {
            sr.roots.push(intern_by_key(
                r.as_raw() as usize,
                r,
                &mut merged.root_sigs,
                &mut root_dedup,
            ));
        }
        for h in &input.resources.heaps {
            sr.heaps.push(intern_by_key(h.as_raw() as usize, h, &mut merged.heaps, &mut heap_dedup));
        }
        for res in &input.resources.resources {
            sr.resources.push(intern_by_key(
                res.as_raw() as usize,
                res,
                &mut merged.resources,
                &mut res_dedup,
            ));
        }
        for sig in &input.resources.cmd_sigs {
            sr.cmd_sigs.push(intern_by_key(
                sig.as_raw() as usize,
                sig,
                &mut merged.cmd_sigs,
                &mut sig_dedup,
            ));
        }
        for qh in &input.resources.query_heaps {
            let _ = intern_by_key(
                qh.as_raw() as usize,
                qh,
                &mut merged.query_heaps,
                &mut qheap_dedup,
            );
        }
        for rtv in &input.resources.rtv_snapshots {
            let key = rtv_snapshot_key(rtv.resource.as_ref(), rtv.desc.as_ref());
            sr.rtvs.push(intern_view_by_key(key, rtv, &mut merged.rtv_snapshots, &mut rtv_dedup));
        }
        for dsv in &input.resources.dsv_snapshots {
            let key = dsv_snapshot_key(&dsv.resource, dsv.desc.as_ref());
            sr.dsvs.push(intern_view_by_key(key, dsv, &mut merged.dsv_snapshots, &mut dsv_dedup));
        }
        for uav in &input.resources.uav_snapshots {
            let key = uav_snapshot_key(&uav.resource, uav.desc.as_ref());
            sr.uavs.push(intern_view_by_key(key, uav, &mut merged.uav_snapshots, &mut uav_dedup));
        }
        maps.push(sr);
    }
    (merged, MergedRemapper { maps })
}

/// Rejects malformed or invalid `D3D12_TEXTURE_BARRIER` payloads before they
/// can reach `ID3D12GraphicsCommandList7::Barrier` in [`D3d12ReplaySink`],
/// guaranteeing zero `NumMipLevels == 0` barriers with
/// `IndexOrFirstMipLevel != u32::MAX` are ever emitted.
pub(crate) fn validate_pod_texture_barriers(raw_bytes: &[u8], count: u32, elem_size: u32) -> bool {
    let expected_elem = std::mem::size_of::<D3D12_TEXTURE_BARRIER>();
    if elem_size as usize != expected_elem {
        return false;
    }
    let Some(expected_len) = (count as usize).checked_mul(expected_elem) else {
        return false;
    };
    if raw_bytes.len() < expected_len {
        return false;
    }
    let sub_off = std::mem::offset_of!(D3D12_TEXTURE_BARRIER, Subresources);
    for i in 0..count as usize {
        let base = i * expected_elem + sub_off;
        let idx = u32::from_ne_bytes(raw_bytes[base..base + 4].try_into().unwrap());
        let num_mips = u32::from_ne_bytes(raw_bytes[base + 4..base + 8].try_into().unwrap());
        let first_slice = u32::from_ne_bytes(raw_bytes[base + 8..base + 12].try_into().unwrap());
        let num_slices = u32::from_ne_bytes(raw_bytes[base + 12..base + 16].try_into().unwrap());
        let first_plane = u32::from_ne_bytes(raw_bytes[base + 16..base + 20].try_into().unwrap());
        let num_planes = u32::from_ne_bytes(raw_bytes[base + 20..base + 24].try_into().unwrap());
        if !frame_compiler::is_valid_pod_tex_sub([
            idx,
            num_mips,
            first_slice,
            num_slices,
            first_plane,
            num_planes,
        ]) {
            return false;
        }
    }
    true
}

/// Converts a raw `D3D12_TEXTURE_BARRIER` byte slice inside a POD stream into
/// `crate::barriers::Texture` entries for RenderGraph split-hoist analysis.
#[inline]
fn decode_pod_tex_barriers(raw: &[u8], elem_size: usize) -> Vec<crate::barriers::Texture> {
    if elem_size != std::mem::size_of::<D3D12_TEXTURE_BARRIER>() || raw.len() < elem_size {
        return Vec::new();
    }
    let count = raw.len() / elem_size;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let mut raw_b = D3D12_TEXTURE_BARRIER::default();
        // SAFETY: `raw[i*elem_size .. (i+1)*elem_size]` holds a packed `D3D12_TEXTURE_BARRIER`.
        // `pResource` is `ManuallyDrop`, so we borrow its raw pointer without changing refcount.
        unsafe {
            std::ptr::copy_nonoverlapping(
                raw.as_ptr().add(i * elem_size),
                std::ptr::from_mut(&mut raw_b).cast::<u8>(),
                elem_size,
            );
        }
        let res_ptr = raw_b
            .pResource
            .as_ref()
            .map_or(std::ptr::null_mut(), |r| r.as_raw());
        out.push(crate::barriers::graph::make_tex_barrier(
            [raw_b.SyncBefore.0 as u32, raw_b.SyncAfter.0 as u32],
            [raw_b.AccessBefore.0 as u32, raw_b.AccessAfter.0 as u32],
            [raw_b.LayoutBefore.0 as u32, raw_b.LayoutAfter.0 as u32],
            res_ptr,
            [
                raw_b.Subresources.IndexOrFirstMipLevel,
                raw_b.Subresources.NumMipLevels,
                raw_b.Subresources.FirstArraySlice,
                raw_b.Subresources.NumArraySlices,
                raw_b.Subresources.FirstPlane,
                raw_b.Subresources.NumPlanes,
            ],
            raw_b.Flags.0 as u32,
        ));
    }
    out
}

/// Evaluates cross-batch `SYNC_SPLIT` hoisting over merged POD `CompiledBatch`es
/// using `RenderGraphDag::plan_split_hoists_min_gap(1)` (`V7-E2`).
pub(crate) fn plan_pod_batch_split_hoists(
    streams: &[PodStream],
    compiled: &CompiledFrame,
    span_of: &dyn Fn(*mut core::ffi::c_void) -> crate::barriers::graph::Span,
) -> PodSplitPlan {
    use crate::barriers::graph::{
        PassAccess, PassAccessKind, PassKind, RenderGraphDag, ResourceDep, has_split,
        split_pair_legal,
    };
    let mut plan = PodSplitPlan::default();
    let n = compiled.batches().len();
    if n < 2 {
        return plan;
    }
    let mut has_global = vec![false; n];
    let mut has_discard = vec![false; n];
    let mut batch_tex_barriers: Vec<Vec<(usize, usize, usize, crate::barriers::Texture)>> =
        vec![Vec::new(); n];
    let mut dag = RenderGraphDag::default();
    let mut accs = Vec::new();

    for (b_idx, batch) in compiled.batches().iter().enumerate() {
        accs.clear();
        let mut saw_gfx = false;
        let mut saw_cmp = false;
        for &span in compiled.batch_spans(batch) {
            let s_idx = span.stream_idx as usize;
            let mut op_idx = span.op_start as usize;
            for op in streams[s_idx].iter_span(span) {
                let cur_op = op_idx;
                op_idx += 1;
                match op.kind {
                    super::frame_arena::OpcodeKind::Draw => saw_gfx = true,
                    super::frame_arena::OpcodeKind::Dispatch => saw_cmp = true,
                    super::frame_arena::OpcodeKind::Copy => {
                        if let Some(c) = op.as_copy() {
                            if c.kind == COPY_KIND_DISCARD_RESOURCE {
                                has_discard[b_idx] = true;
                            } else {
                                saw_gfx = true;
                            }
                        }
                    }
                    super::frame_arena::OpcodeKind::Barrier => {
                        if let Some(b) = op.as_barrier() {
                            match b.sync_scope {
                                BARRIER_SCOPE_GLOBAL => has_global[b_idx] = true,
                                BARRIER_SCOPE_TEXTURE => {
                                    let texs =
                                        decode_pod_tex_barriers(op.payload_bytes(), b.elem_size as usize);
                                    for (ei, t) in texs.into_iter().enumerate() {
                                        if crate::barriers::graph::tex_discards_contents(&t)
                                            || crate::barriers::graph::tex_flags(&t) != 0
                                            || t.layout[0] == crate::barriers::LAYOUT_UNDEFINED
                                            || t.layout[1] == crate::barriers::LAYOUT_UNDEFINED
                                        {
                                            has_discard[b_idx] = true;
                                        }
                                        let res = crate::barriers::graph::tex_resource(&t);
                                        let sp = span_of(res);
                                        accs.push(PassAccess {
                                            dep: ResourceDep::texture(res as usize, t.sub, sp),
                                            kind: PassAccessKind::Write,
                                        });
                                        batch_tex_barriers[b_idx].push((s_idx, cur_op, ei, t));
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        let kind = if saw_gfx {
            PassKind::RenderPass
        } else if saw_cmp {
            PassKind::ComputePass
        } else {
            PassKind::BarrierPass
        };
        dag.add_pass(kind, &accs);
    }

    let mut targets: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
    for c in 1..n {
        if has_global[c] {
            plan.blocked_count += batch_tex_barriers[c].len() as u64;
            continue;
        }
        for &(s_idx, op_idx, ei, tex) in &batch_tex_barriers[c] {
            let res = crate::barriers::graph::tex_resource(&tex);
            if has_split(tex.sync) || res.is_null() {
                plan.blocked_count += 1;
                continue;
            }
            let sp = span_of(res);
            if sp.is_none() {
                plan.blocked_count += 1;
                continue;
            }
            let dep = ResourceDep::texture(res as usize, tex.sub, sp);
            let last_conflict = (0..c).rev().find(|&j| {
                has_global[j]
                    || has_discard[j]
                    || dag.pass_accesses(j).iter().any(|a| dep.conflicts_with(a.dep))
            });
            let begin_batch = last_conflict.map_or(0, |p| p + 1);
            if begin_batch >= c || has_global[begin_batch..=c].iter().any(|&g| g) {
                plan.blocked_count += 1;
                continue;
            }
            targets.push((begin_batch, s_idx, op_idx, ei, c));
            dag.add_barrier(begin_batch, c, tex, sp);
        }
    }

    if targets.is_empty() {
        crate::barriers::graph::record_pod_split_hoist_stats(0, plan.blocked_count);
        return plan;
    }

    let mut active: Vec<(usize, usize, ResourceDep)> = Vec::new();
    for p in dag.plan_split_hoists_min_gap(1) {
        let Some(end) = p.end else {
            plan.blocked_count += 1;
            continue;
        };
        if !(p.hoisted && p.barrier_idx < targets.len() && split_pair_legal(p.begin, end)) {
            plan.blocked_count += 1;
            continue;
        }
        let (begin_batch, s_idx, op_idx, ei, consumer_batch) = targets[p.barrier_idx];
        let pb = dag.barriers[p.barrier_idx];
        let pb_res = crate::barriers::graph::tex_resource(&pb.tex);
        let dep = ResourceDep::texture(pb_res as usize, pb.tex.sub, pb.span);
        if active
            .iter()
            .any(|&(b0, e0, d0)| begin_batch <= e0 && b0 <= consumer_batch && dep.conflicts_with(d0))
        {
            plan.blocked_count += 1;
            continue;
        }
        plan.hoisted_begins.entry(begin_batch).or_default().push(p.begin);
        plan.rewritten_ends.insert((s_idx, op_idx, ei), end);
        active.push((begin_batch, consumer_batch, dep));
        plan.hoisted_count += 1;
    }
    crate::barriers::graph::record_pod_split_hoist_stats(plan.hoisted_count, plan.blocked_count);
    plan
}

const COMPUTE_SAFE_SYNC_MASK: u32 = (D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32)
    | (D3D12_BARRIER_SYNC_RAYTRACING.0 as u32)
    | (D3D12_BARRIER_SYNC_COPY.0 as u32)
    | (D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0 as u32)
    | (D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0 as u32)
    | (D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32)
    | (D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32)
    | (D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO.0 as u32)
    | (D3D12_BARRIER_SYNC_SPLIT.0 as u32);

const GFX_ONLY_ACCESS_MASK: u32 = (D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0 as u32)
    | (D3D12_BARRIER_ACCESS_INDEX_BUFFER.0 as u32)
    | (D3D12_BARRIER_ACCESS_RENDER_TARGET.0 as u32)
    | (D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0 as u32)
    | (D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0 as u32)
    | (D3D12_BARRIER_ACCESS_STREAM_OUTPUT.0 as u32)
    | (D3D12_BARRIER_ACCESS_RESOLVE_DEST.0 as u32)
    | (D3D12_BARRIER_ACCESS_RESOLVE_SOURCE.0 as u32)
    | (D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE.0 as u32);

#[inline]
const fn is_compute_queue_sync_safe(sync: u32) -> bool {
    sync == 0
        || sync == (D3D12_BARRIER_SYNC_ALL.0 as u32)
        || (sync & !COMPUTE_SAFE_SYNC_MASK) == 0
}

#[inline]
const fn is_compute_queue_access_safe(access: u32) -> bool {
    (access & GFX_ONLY_ACCESS_MASK) == 0
}

#[inline]
const fn is_compute_queue_layout_safe(layout: u32) -> bool {
    layout == (D3D12_BARRIER_LAYOUT_UNDEFINED.0 as u32)
        || layout == (D3D12_BARRIER_LAYOUT_COMMON.0 as u32)
        || layout == (D3D12_BARRIER_LAYOUT_GENERIC_READ.0 as u32)
        || layout == (D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32)
        || layout == (D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0 as u32)
        || layout == (D3D12_BARRIER_LAYOUT_COPY_SOURCE.0 as u32)
        || layout == (D3D12_BARRIER_LAYOUT_COPY_DEST.0 as u32)
        || layout == (D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON.0 as u32)
        || layout == (D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ.0 as u32)
        || layout == (D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS.0 as u32)
        || layout == (D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE.0 as u32)
        || layout == (D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE.0 as u32)
        || layout == (D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST.0 as u32)
}

/// Extracts a single [`crate::barriers::graph::PodStreamPassSpec`] from a POD
/// stream so conflict-free compute `Dispatch` segments can be identified both at
/// pre-submit planning time (`host.rs::plan_async_overlap_for_submit`) and during
/// `replay_contiguous_pod_runs_inner` (`LARP_RG_ASYNC_OVERLAP=1`, `FN2-GFX.2`).
pub(crate) fn build_pod_stream_pass_spec_one(
    stream: &PodStream,
) -> crate::barriers::graph::PodStreamPassSpec {
    use crate::barriers::graph::{
        PodStreamPassSpec, PodStreamTextureAccess, RunBufferAccessSnap,
        is_readonly_buf_barrier_access, is_readonly_tex_barrier_access,
        is_readonly_texture_layout,
    };
    let mut spec = PodStreamPassSpec::default();
    let mut saw_non_compute_state = false;
    for op in stream.iter() {
        match op.kind {
            super::frame_arena::OpcodeKind::Draw => {
                spec.has_draw = true;
                saw_non_compute_state = true;
            }
            super::frame_arena::OpcodeKind::Dispatch => {
                if let Some(d) = op.as_dispatch() {
                    if (d.flags & DISPATCH_FLAG_MESH) != 0 {
                        spec.has_draw = true;
                        saw_non_compute_state = true;
                    } else {
                        spec.has_dispatch = true;
                        spec.dispatch_count = spec.dispatch_count.saturating_add(1);
                    }
                }
            }
            super::frame_arena::OpcodeKind::Copy => {
                if let Some(c) = op.as_copy() {
                    if c.kind == COPY_KIND_DISCARD_RESOURCE {
                        spec.has_discard = true;
                    } else {
                        spec.has_copy = true;
                    }
                    if matches!(
                        c.kind,
                        COPY_KIND_CLEAR_RTV
                            | COPY_KIND_CLEAR_DSV
                            | COPY_KIND_EXECUTE_INDIRECT
                            | COPY_KIND_RESOLVE
                            | COPY_KIND_BEGIN_QUERY
                            | COPY_KIND_END_QUERY
                            | COPY_KIND_RESOLVE_QUERY_DATA
                    ) {
                        saw_non_compute_state = true;
                    }
                }
            }
            super::frame_arena::OpcodeKind::Barrier => {
                if let Some(b) = op.as_barrier() {
                    match b.sync_scope {
                        BARRIER_SCOPE_GLOBAL => spec.has_global_barrier = true,
                        BARRIER_SCOPE_BUFFER => {
                            let elem = std::mem::size_of::<D3D12_BUFFER_BARRIER>();
                            let raw = op.payload_bytes();
                            if b.elem_size as usize == elem {
                                for i in 0..(raw.len() / elem) {
                                    let mut bb = D3D12_BUFFER_BARRIER::default();
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(
                                            raw.as_ptr().add(i * elem),
                                            std::ptr::from_mut(&mut bb).cast::<u8>(),
                                            elem,
                                        );
                                    }
                                    let ab = bb.AccessBefore.0 as u32;
                                    let aa = bb.AccessAfter.0 as u32;
                                    if !is_compute_queue_sync_safe(bb.SyncBefore.0 as u32)
                                        || !is_compute_queue_sync_safe(bb.SyncAfter.0 as u32)
                                        || !is_compute_queue_access_safe(ab)
                                        || !is_compute_queue_access_safe(aa)
                                    {
                                        saw_non_compute_state = true;
                                    }
                                    let readonly = is_readonly_buf_barrier_access(ab)
                                        && is_readonly_buf_barrier_access(aa);
                                    let ptr = bb
                                        .pResource
                                        .as_ref()
                                        .map_or(std::ptr::null_mut(), |r| r.as_raw());
                                    spec.buffers.push(RunBufferAccessSnap {
                                        raw: ptr,
                                        offset: bb.Offset,
                                        size: bb.Size,
                                        readonly,
                                    });
                                }
                            }
                        }
                        BARRIER_SCOPE_TEXTURE => {
                            for t in decode_pod_tex_barriers(
                                op.payload_bytes(),
                                b.elem_size as usize,
                            ) {
                                let discard = crate::barriers::graph::tex_discards_contents(&t);
                                if discard {
                                    spec.has_discard = true;
                                }
                                if !is_compute_queue_sync_safe(t.sync[0])
                                    || !is_compute_queue_sync_safe(t.sync[1])
                                    || !is_compute_queue_access_safe(t.access[0])
                                    || !is_compute_queue_access_safe(t.access[1])
                                    || !is_compute_queue_layout_safe(t.layout[0])
                                    || !is_compute_queue_layout_safe(t.layout[1])
                                {
                                    saw_non_compute_state = true;
                                }
                                let readonly = !discard
                                    && is_readonly_texture_layout(t.layout[0])
                                    && is_readonly_texture_layout(t.layout[1])
                                    && is_readonly_tex_barrier_access(t.access[0])
                                    && is_readonly_tex_barrier_access(t.access[1]);
                                spec.textures.push(PodStreamTextureAccess {
                                    raw: crate::barriers::graph::tex_resource(&t),
                                    sub: t.sub,
                                    readonly,
                                    discard,
                                });
                            }
                        }
                        _ => {}
                    }
                }
            }
            super::frame_arena::OpcodeKind::BindTable => {
                if let Some(bt) = op.as_bind_table()
                    && matches!(
                        bt.heap_kind,
                        frame_compiler::STATE_RTS_DSV
                            | frame_compiler::STATE_GFX_ROOT
                            | frame_compiler::STATE_TOPOLOGY
                            | frame_compiler::STATE_VERTEX_BUFFERS
                            | frame_compiler::STATE_INDEX_BUFFER
                            | frame_compiler::STATE_VIEWPORTS
                            | frame_compiler::STATE_SCISSORS
                            | frame_compiler::STATE_BLEND_FACTOR
                            | frame_compiler::STATE_STENCIL_REF
                            | frame_compiler::STATE_DEPTH_BOUNDS
                            | frame_compiler::STATE_DEPTH_BIAS
                            | frame_compiler::STATE_SHADING_RATE
                            | BIND_GFX_TABLE
                            | BIND_GFX_CBV
                            | BIND_GFX_SRV
                            | BIND_GFX_UAV
                    )
                {
                    saw_non_compute_state = true;
                }
            }
            super::frame_arena::OpcodeKind::RootConst => {
                if let Some(rc) = op.as_root_const()
                    && rc.stage_mask != ROOT_STAGE_CMP
                {
                    saw_non_compute_state = true;
                }
            }
            _ => {}
        }
    }
    spec.is_compute_only = spec.has_dispatch
        && !spec.has_draw
        && !spec.has_copy
        && !spec.has_discard
        && !spec.has_global_barrier
        && !saw_non_compute_state;
    spec
}

/// Extracts [`crate::barriers::graph::PodStreamPassSpec`] summaries from POD
/// streams so conflict-free compute `Dispatch` segments can run on a `COMPUTE`-typed
/// `PhysicalCmdBatch` under `LARP_RG_ASYNC_OVERLAP=1` (`V7-E2`).
pub(crate) fn build_pod_stream_pass_specs(
    streams: &[PodStream],
) -> Vec<crate::barriers::graph::PodStreamPassSpec> {
    streams.iter().map(build_pod_stream_pass_spec_one).collect()
}

/// Result of compiling and replaying one contiguous eligible run of `HostList`s.
pub(crate) struct PodReplayResult {
    pub(crate) lists: Vec<ID3D12CommandList>,
    /// Conflict-free `COMPUTE`-typed physical lists extracted strictly for the
    /// `COMPUTE` queue (NEVER submitted on `DIRECT`!).
    pub(crate) async_compute_lists: Vec<ID3D12CommandList>,
    /// Trailing `DIRECT`-typed physical lists to run strictly after `async_compute_lists`
    /// completes via join fence.
    pub(crate) post_direct_lists: Vec<ID3D12CommandList>,
}

/// Validates an async-compute split window against `stream_count` so slicing
/// `[..first_pass]`, `[first_pass..=last_pass]`, and `[last_pass + 1..]` can
/// never panic or produce an empty compute window.
#[inline(always)]
fn validate_async_split_window(
    win: crate::barriers::graph::AsyncWindow,
    stream_count: usize,
) -> Option<crate::barriers::graph::AsyncWindow> {
    (win.pass_count > 0 && win.first_pass <= win.last_pass && win.last_pass < stream_count)
        .then_some(win)
}

/// Shifts a previously captured `async_split_out.split_slot` when an earlier
/// contiguous run (`[..abs_end)`) shrinks by `removed` lists.
#[inline(always)]
fn shift_async_split_slot(split_slot: &mut usize, abs_end: usize, removed: usize) {
    if *split_slot >= abs_end {
        *split_slot = split_slot.saturating_sub(removed);
    }
}

/// Compiles and replays a contiguous slice of eligible `HostList` POD captures
/// into minimal physical `ID3D12CommandList`s BEFORE `send_groups`, deduplicating
/// COM refs across lists by raw pointer identity, materializing immutable CPU
/// RTV/DSV descriptor heaps, and pinning `Arc<PodReplayResources>` on every
/// produced `PhysicalCmdBatch` until `on_fence_land(finished)`.
pub(crate) fn replay_contiguous_pod_runs_inner(
    device: &ID3D12Device,
    alloc_kind: usize,
    inputs: Vec<PodRunInput>,
    submission: u64,
    config: FrameCompilerConfig,
    allow_async_split: bool,
) -> Result<PodReplayResult, PodReplayError> {
    if inputs.is_empty() {
        return Ok(PodReplayResult {
            lists: Vec::new(),
            async_compute_lists: Vec::new(),
            post_direct_lists: Vec::new(),
        });
    }
    let (mut merged_res, remapper) = merge_pod_resources(&inputs);
    if let Err(err) = materialize_descriptor_heaps(device, &mut merged_res) {
        return Err(PodReplayError {
            stage: ReplayErrStage::MaterializeHeaps,
            err,
            last_op: "materialize_descriptor_heaps",
            ops: 0,
        });
    }
    let merged_res = Arc::new(merged_res);
    let streams: Vec<PodStream> = inputs.into_iter().map(|i| i.stream).collect();
    frame_compiler::maybe_dump_bcpod(&streams, crate::frame::current());

    // V7-E2: optional POD-level async-compute pass extraction onto a COMPUTE-typed
    // physical command list (`LARP_RG_ASYNC_OVERLAP=1`), never mixing queue types.
    let split_window = if allow_async_split
        && alloc_kind == crate::allocators::DIRECT
        && streams.len() >= 2
        && crate::barriers::graph::rg_async_overlap_on()
        && crate::queues::compute_queue()
    {
        let specs = build_pod_stream_pass_specs(&streams);
        let min_indep = if specs.iter().filter(|s| s.is_compute_only).count() >= 2 {
            2
        } else if specs.iter().any(|s| s.is_compute_only && s.dispatch_count >= 2) {
            1
        } else {
            2
        };
        let frame = crate::frame::current();
        crate::barriers::graph::with_cross_list_span_lookup(frame, |span_of| {
            let plan =
                crate::barriers::graph::plan_pod_async_compute_split(&specs, span_of, min_indep);
            plan.windows
                .iter()
                .copied()
                .filter_map(|w| validate_async_split_window(w, streams.len()))
                .filter(|&w| {
                    w.pass_count >= 2
                        || crate::barriers::graph::pod_async_window_dispatches(&specs, w) >= 2
                })
                .max_by_key(|w| w.pass_count)
        })
    } else {
        None
    };

    if let Some(win) = split_window {
        let mut elided_total = 0u64;
        let mut emitted_total = 0u64;
        let mut ops_total = 0u64;
        let mut batches_total = 0u64;
        let mut replay_slice =
            |kind: usize, slice: &[PodStream], s_offset: usize| -> Result<Vec<ID3D12CommandList>, PodReplayError> {
                if slice.is_empty() {
                    return Ok(Vec::new());
                }
                struct OffsetRemap<'a> {
                    inner: &'a MergedRemapper,
                    off: usize,
                }
                impl HandleRemapper for OffsetRemap<'_> {
                    fn map_pso(&self, s: usize, k: u64) -> u64 { self.inner.map_pso(s + self.off, k) }
                    fn map_root(&self, s: usize, k: u64) -> u64 { self.inner.map_root(s + self.off, k) }
                    fn map_heap(&self, s: usize, k: u64) -> u64 { self.inner.map_heap(s + self.off, k) }
                    fn map_resource(&self, s: usize, k: u64) -> u64 { self.inner.map_resource(s + self.off, k) }
                    fn map_cmd_sig(&self, s: usize, k: u64) -> u64 { self.inner.map_cmd_sig(s + self.off, k) }
                    fn map_rtv(&self, s: usize, k: u64) -> u64 { self.inner.map_rtv(s + self.off, k) }
                    fn map_dsv(&self, s: usize, k: u64) -> u64 { self.inner.map_dsv(s + self.off, k) }
                    fn map_uav(&self, s: usize, k: u64) -> u64 { self.inner.map_uav(s + self.off, k) }
                }
                let mut sink =
                    D3d12ReplaySink::new(device.clone(), kind, submission, Arc::clone(&merged_res));
                let slice_cfg = coalesce_run_config(slice.len());
                let (compiled, elided, emitted) = frame_compiler::compile_and_replay_streams_remapped(
                    slice,
                    slice_cfg,
                    &OffsetRemap { inner: &remapper, off: s_offset },
                    &mut sink,
                );
                let out = sink.finish()?;
                let st = compiled.stats();
                elided_total += elided;
                emitted_total += emitted;
                ops_total += st.input_ops;
                batches_total += st.output_batches as u64;
                Ok(out)
            };
        let pre = replay_slice(crate::allocators::DIRECT, &streams[..win.first_pass], 0)?;
        let cmp = replay_slice(
            crate::allocators::COMPUTE,
            &streams[win.first_pass..=win.last_pass],
            win.first_pass,
        )?;
        let post = replay_slice(
            crate::allocators::DIRECT,
            &streams[win.last_pass + 1..],
            win.last_pass + 1,
        )?;
        frame_compiler::record_replay_stats(elided_total, emitted_total, ops_total, batches_total);
        for s in streams {
            let _ = frame_compiler::seal_worker_stream_for_fence(s, submission);
        }
        return Ok(PodReplayResult {
            lists: pre,
            async_compute_lists: cmp,
            post_direct_lists: post,
        });
    }

    let split_plan = if crate::barriers::graph::on() {
        let mut pre_compiled = CompiledFrame::default();
        super::frame_arena::FrameCompiler::with_config(config).compile_into(&streams, &mut pre_compiled);
        if pre_compiled.batches().len() >= 2 {
            let frame = crate::frame::current();
            crate::barriers::graph::with_cross_list_span_lookup(frame, |span_of| {
                plan_pod_batch_split_hoists(&streams, &pre_compiled, span_of)
            })
        } else {
            PodSplitPlan::default()
        }
    } else {
        PodSplitPlan::default()
    };

    let mut sink = D3d12ReplaySink::new(device.clone(), alloc_kind, submission, merged_res)
        .with_split_plan(split_plan);
    let (compiled, elided, emitted) =
        frame_compiler::compile_and_replay_streams_remapped(&streams, config, &remapper, &mut sink);
    let lists = sink.finish()?;
    let stats = compiled.stats();
    frame_compiler::record_replay_stats(
        elided,
        emitted,
        stats.input_ops,
        stats.output_batches as u64,
    );
    for s in streams {
        let _ = frame_compiler::seal_worker_stream_for_fence(s, submission);
    }
    Ok(PodReplayResult {
        lists,
        async_compute_lists: Vec::new(),
        post_direct_lists: Vec::new(),
    })
}

/// Plans contiguous runs of `>= 2` eligible `HostList` indices strictly inside
/// hard `[ends, rt_at, jobs]` boundaries (offset relative to `pre_count`).
#[cfg(test)]
pub(crate) fn plan_pod_substitution_runs(
    eligible: &[bool],
    boundaries: &[usize],
) -> Vec<CoalesceRun> {
    let n = eligible.len();
    if n < 2 {
        return Vec::new();
    }
    let mut is_cut = vec![false; n + 1];
    for &b in boundaries {
        if b <= n {
            is_cut[b] = true;
        }
    }
    let mut runs = Vec::new();
    let mut start: Option<usize> = None;
    for i in 0..n {
        if i > 0 && is_cut[i] {
            if let Some(s) = start.take()
                && i - s >= 2
            {
                runs.push(CoalesceRun { start: s, end: i });
            }
        }
        if eligible[i] {
            if start.is_none() {
                start = Some(i);
            }
        } else if let Some(s) = start.take()
            && i - s >= 2
        {
            runs.push(CoalesceRun { start: s, end: i });
        }
    }
    if let Some(s) = start
        && n - s >= 2
    {
        runs.push(CoalesceRun { start: s, end: n });
    }
    runs
}

/// Planned contiguous run of `>= 2` eligible `HostList`s sitting at exact
/// adjacent slots `[slot_start..slot_end)` inside `lists`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MappedPodRun {
    pub(crate) run_start: usize,
    pub(crate) run_end: usize,
    pub(crate) slot_start: usize,
    pub(crate) slot_end: usize,
}

/// Extracted `COMPUTE`-typed physical lists split out of a `DIRECT` submission
/// (`LARP_RG_ASYNC_OVERLAP=1`), executed strictly on `queues::COMPUTE` with
/// explicit fork/join fences.
pub(crate) struct PodAsyncSplitExec {
    pub(crate) split_slot: usize,
    pub(crate) async_compute_lists: Vec<ID3D12CommandList>,
}

/// Sentinel stored in `run_to_slot[i]` when a barrier-only `HostList` was
/// intentionally folded into a prelude or `SubmissionTail::SoloBarrier` (so
/// `substitute_eligible_pod_runs_mapped` does NOT count it as `rej_slot` / `slot_none_bar`).
pub(crate) const SLOT_FOLDED: usize = usize::MAX;

/// Plans contiguous runs of eligible `HostList`s whose exact `run_to_slot`
/// mappings are `Some(slot)` (excluding [`SLOT_FOLDED`]) and strictly adjacent
/// inside `lists`, never crossing any hard `[boundaries]` cut or interleaved
/// prelude/dropped slot.
///
/// Runs containing only dual-COM lists require length `>= 2`; runs containing
/// ANY `PodOnly` list (`pod_only[i] == true`) allow length `>= 1` so a solo
/// `PodOnly` list ALWAYS replays onto a pooled physical command list instead of
/// submitting its empty native `ID3D12CommandList`.
pub(crate) fn plan_pod_substitution_runs_mapped(
    eligible: &[bool],
    pod_only: &[bool],
    run_to_slot: &[Option<usize>],
    boundaries: &[usize],
    lists_len: usize,
) -> Vec<MappedPodRun> {
    let n = eligible.len().min(run_to_slot.len()).min(pod_only.len());
    if n == 0 || lists_len == 0 {
        return Vec::new();
    }
    let mut is_cut = vec![false; lists_len + 1];
    for &b in boundaries {
        if b <= lists_len {
            is_cut[b] = true;
        }
    }
    let flush_active =
        |out: &mut Vec<MappedPodRun>, rs: usize, re: usize, ss: usize, ps: usize| {
            let len = re - rs;
            let has_pod_only = pod_only[rs..re].iter().any(|&p| p);
            if len >= 2 || (len == 1 && has_pod_only) {
                out.push(MappedPodRun { run_start: rs, run_end: re, slot_start: ss, slot_end: ps + 1 });
            }
        };
    let mut out = Vec::new();
    let mut active: Option<(usize, usize, usize)> = None; // (run_start, slot_start, prev_slot)
    for i in 0..n {
        let Some(slot) = run_to_slot[i].filter(|&s| s != SLOT_FOLDED && s < lists_len) else {
            if let Some((rs, ss, ps)) = active.take() {
                flush_active(&mut out, rs, i, ss, ps);
            }
            continue;
        };
        if !eligible[i] {
            if let Some((rs, ss, ps)) = active.take() {
                flush_active(&mut out, rs, i, ss, ps);
            }
            continue;
        }
        match active {
            Some((rs, ss, ps)) if slot == ps + 1 && !is_cut[slot] => {
                active = Some((rs, ss, slot));
            }
            Some((rs, ss, ps)) => {
                flush_active(&mut out, rs, i, ss, ps);
                active = Some((i, slot, slot));
            }
            None => active = Some((i, slot, slot)),
        }
    }
    if let Some((rs, ss, ps)) = active {
        flush_active(&mut out, rs, n, ss, ps);
    }
    out
}

/// Pre-`send_groups` submit helper substituting contiguous eligible runs using
/// exact `run_to_slot` mappings (surviving folded/dropped/interleaved preludes!).
/// Returns `(coalesced_logical_lists, physical_lists_emitted, optional_async_split)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn substitute_eligible_pod_runs_mapped<R, J>(
    device: &ID3D12Device,
    alloc_kind: usize,
    runs: &[&super::HostList],
    run_to_slot: &[Option<usize>],
    lists: &mut Vec<Option<ID3D12CommandList>>,
    ends: &mut [usize],
    rt_at: &mut [(usize, R)],
    jobs: &mut [(usize, J)],
    submission: u64,
    allow_async_split: bool,
) -> (usize, usize, Option<PodAsyncSplitExec>) {
    if runs.is_empty() || run_to_slot.len() != runs.len() {
        return (0, 0, None);
    }
    use std::sync::atomic::Ordering;
    let pod_only: Vec<bool> = runs.iter().map(|r| r.is_pod_only()).collect();
    if runs.len() < 2 && !pod_only.iter().any(|&p| p) {
        return (0, 0, None);
    }
    let eligible: Vec<bool> = runs
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let rej = &frame_compiler::STATS_POD_REJ;
            let is_po = pod_only[i];
            if run_to_slot[i] == Some(SLOT_FOLDED) {
                // Intentionally folded into a prelude or `SubmissionTail::SoloBarrier`.
                return false;
            }
            if !is_po {
                if r.has_away.load(Ordering::Relaxed) {
                    rej[0].fetch_add(1, Ordering::Relaxed);
                    return false;
                }
                if r.has_at_close.load(Ordering::Relaxed) {
                    rej[1].fetch_add(1, Ordering::Relaxed);
                    return false;
                }
            }
            if r.has_unrecorded_barriers() {
                rej[3].fetch_add(1, Ordering::Relaxed);
                if is_po {
                    tracing::error!(
                        target: "larp_gpu::frame_compiler",
                        list_id = r.id(),
                        "pod_replay: PodOnly list reached submit with unrecorded barriers"
                    );
                }
                return false;
            }
            if crate::barriers::graph::loom_has_pending_or_owed_or_rt(&r.loom) {
                rej[4].fetch_add(1, Ordering::Relaxed);
                if is_po {
                    tracing::error!(
                        target: "larp_gpu::frame_compiler",
                        list_id = r.id(),
                        "pod_replay: PodOnly list reached submit with pending Loom state"
                    );
                }
                return false;
            }
            if !is_po
                && (r.has_rt_boundary.load(Ordering::Relaxed)
                    || r.has_rt_wait.load(Ordering::Relaxed)
                    || r.has_queue_job.load(Ordering::Relaxed))
            {
                rej[5].fetch_add(1, Ordering::Relaxed);
                return false;
            }
            if !r.has_recorded_pod_stream() {
                rej[6].fetch_add(1, Ordering::Relaxed);
                return false;
            }
            let slot_ok = match run_to_slot[i] {
                None => {
                    rej[7].fetch_add(1, Ordering::Relaxed);
                    let bucket = usize::from(!r.is_barrier_only());
                    frame_compiler::STATS_POD_SLOT[bucket].fetch_add(1, Ordering::Relaxed);
                    false
                }
                Some(s) => {
                    let matched = lists
                        .get(s)
                        .and_then(Option::as_ref)
                        .is_some_and(|cmd| cmd.as_raw() == r.list.as_raw());
                    if !matched {
                        rej[7].fetch_add(1, Ordering::Relaxed);
                        frame_compiler::STATS_POD_SLOT[2].fetch_add(1, Ordering::Relaxed);
                    }
                    matched
                }
            };
            slot_ok
        })
        .collect();
    let mut bounds: Vec<usize> = Vec::with_capacity(ends.len() + rt_at.len() + jobs.len());
    bounds.extend_from_slice(ends);
    for (p, _) in rt_at.iter() {
        bounds.push(*p);
    }
    for (p, _) in jobs.iter() {
        bounds.push(*p);
    }
    let planned =
        plan_pod_substitution_runs_mapped(&eligible, &pod_only, run_to_slot, &bounds, lists.len());
    if planned.is_empty() {
        if eligible.iter().any(|&e| e) {
            frame_compiler::STATS_POD_REJ[8].fetch_add(1, Ordering::Relaxed);
        }
        return (0, 0, None);
    }

    let can_split_async = allow_async_split
        && alloc_kind == crate::allocators::DIRECT
        && rt_at.is_empty()
        && jobs.is_empty();
    let mut total_coalesced = 0usize;
    let mut total_physical = 0usize;
    let mut async_split_out: Option<PodAsyncSplitExec> = None;

    // Apply from right to left so earlier `lists` indices never shift.
    for run in planned.into_iter().rev() {
        let run_has_pod_only = pod_only[run.run_start..run.run_end].iter().any(|&p| p);
        let run_len = run.run_end - run.run_start;
        let loose_in_run = if run_len >= 2 && frame_compiler::baphomet_enabled() {
            runs[run.run_start..run.run_end]
                .iter()
                .filter(|hl| frame_compiler::is_list_baphomet_loose(hl.id()))
                .count() as u64
        } else {
            0
        };
        let mut inputs = Vec::with_capacity(run_len);
        let mut ok = true;
        for host_list in &runs[run.run_start..run.run_end] {
            if let Some((stream, resources)) = host_list.take_pod_stream() {
                inputs.push(PodRunInput { stream, resources });
            } else {
                ok = false;
                break;
            }
        }
        if !ok || inputs.is_empty() || (!run_has_pod_only && inputs.len() < 2) {
            frame_compiler::STATS_POD_REJ[9].fetch_add(1, Ordering::Relaxed);
            frame_compiler::STATS_POD_ERR[0].fetch_add(1, Ordering::Relaxed);
            if run_has_pod_only {
                tracing::error!(
                    target: "larp_gpu::frame_compiler",
                    run_start = run.run_start,
                    run_end = run.run_end,
                    "pod_replay: PodOnly run missing POD stream at replay time"
                );
            }
            for input in inputs {
                let _ = frame_compiler::seal_worker_stream_for_fence(input.stream, submission);
            }
            continue;
        }
        let abs_start = run.slot_start;
        let abs_end = run.slot_end;
        let span_len = abs_end - abs_start;
        let config = coalesce_run_config(span_len);
        // Never emit async splits inside a run carrying a solo `PodOnly` boundary list
        // when `inputs.len() < 2` (`replay_contiguous_pod_runs_inner` also guards this).
        let try_split = can_split_async && async_split_out.is_none() && inputs.len() >= 2;
        match replay_contiguous_pod_runs_inner(
            device,
            alloc_kind,
            inputs,
            submission,
            config,
            try_split,
        ) {
            Ok(result) if !result.async_compute_lists.is_empty() => {
                let pre_len = result.lists.len();
                let cmp_len = result.async_compute_lists.len();
                let post_len = result.post_direct_lists.len();
                let phys_total = pre_len + cmp_len + post_len;
                let mut direct_lists = result.lists;
                direct_lists.extend(result.post_direct_lists);
                let direct_len = direct_lists.len();
                lists.splice(abs_start..abs_end, direct_lists.into_iter().map(Some));
                if direct_len < span_len {
                    let removed = span_len - direct_len;
                    for e in ends.iter_mut() {
                        if *e >= abs_end {
                            *e -= removed;
                        }
                    }
                    for (p, _) in rt_at.iter_mut() {
                        if *p >= abs_end {
                            *p -= removed;
                        }
                    }
                    for (p, _) in jobs.iter_mut() {
                        if *p >= abs_end {
                            *p -= removed;
                        }
                    }
                } else if direct_len > span_len {
                    let added = direct_len - span_len;
                    for e in ends.iter_mut() {
                        if *e >= abs_end {
                            *e += added;
                        }
                    }
                    for (p, _) in rt_at.iter_mut() {
                        if *p >= abs_end {
                            *p += added;
                        }
                    }
                    for (p, _) in jobs.iter_mut() {
                        if *p >= abs_end {
                            *p += added;
                        }
                    }
                }
                total_coalesced += span_len.saturating_sub(phys_total);
                total_physical += phys_total;
                frame_compiler::record_pod_physical_lists_submitted(phys_total as u64);
                frame_compiler::record_baphomet_loose_merged(loose_in_run);
                async_split_out = Some(PodAsyncSplitExec {
                    split_slot: abs_start + pre_len,
                    async_compute_lists: result.async_compute_lists,
                });
            }
            Ok(result)
                if !result.lists.is_empty()
                    && (result.lists.len() < span_len
                        || (run_has_pod_only && result.lists.len() <= span_len)) =>
            {
                let phys_len = result.lists.len();
                let removed = span_len - phys_len;
                lists.splice(abs_start..abs_end, result.lists.into_iter().map(Some));
                if removed > 0 {
                    for e in ends.iter_mut() {
                        if *e >= abs_end {
                            *e -= removed;
                        }
                    }
                    for (p, _) in rt_at.iter_mut() {
                        if *p >= abs_end {
                            *p -= removed;
                        }
                    }
                    for (p, _) in jobs.iter_mut() {
                        if *p >= abs_end {
                            *p -= removed;
                        }
                    }
                    if let Some(split) = async_split_out.as_mut() {
                        shift_async_split_slot(&mut split.split_slot, abs_end, removed);
                    }
                }
                total_coalesced += removed;
                total_physical += phys_len;
                frame_compiler::record_pod_physical_lists_submitted(phys_len as u64);
                frame_compiler::record_baphomet_loose_merged(loose_in_run);
            }
            Ok(result) if result.lists.is_empty() => {
                // Fail-closed: leave original native command lists intact.
                frame_compiler::STATS_POD_REJ[9].fetch_add(1, Ordering::Relaxed);
                frame_compiler::STATS_POD_ERR[3].fetch_add(1, Ordering::Relaxed);
                if run_has_pod_only {
                    tracing::error!(
                        target: "larp_gpu::frame_compiler",
                        run_start = run.run_start,
                        run_end = run.run_end,
                        "pod_replay: PodOnly replay produced zero physical lists"
                    );
                }
            }
            Ok(_) => {
                // Fail-closed: batch did not shrink list count (`lists.len() >= span_len`).
                frame_compiler::STATS_POD_REJ[9].fetch_add(1, Ordering::Relaxed);
                frame_compiler::STATS_POD_ERR[2].fetch_add(1, Ordering::Relaxed);
            }
            Err(e) => {
                // Fail-closed: leave original native command lists intact.
                frame_compiler::STATS_POD_REJ[9].fetch_add(1, Ordering::Relaxed);
                let bucket = usize::from(!e.is_compile());
                frame_compiler::STATS_POD_ERR[bucket].fetch_add(1, Ordering::Relaxed);
                log_replay_err_limited(&e, span_len, alloc_kind);
                if run_has_pod_only {
                    tracing::error!(
                        target: "larp_gpu::frame_compiler",
                        stage = e.stage.as_str(),
                        run_start = run.run_start,
                        run_end = run.run_end,
                        "pod_replay: PodOnly replay failed; native list may be incomplete"
                    );
                }
            }
        }
    }
    (total_coalesced, total_physical, async_split_out)
}

/// Compiles `streams` into `8-16` physical `ID3D12GraphicsCommandList7` batches
/// using [`frame_compiler::compile_and_replay_streams`], eliding redundant state
/// binds across merged logical lists and retiring all batches behind `submission`.
#[allow(dead_code)] // V7-E1 opt-in single-resource replay entry point.
pub(crate) fn replay_pod_streams_to_d3d12(
    device: &ID3D12Device,
    alloc_kind: usize,
    streams: &[PodStream],
    resources: Arc<PodReplayResources>,
    submission: u64,
    config: FrameCompilerConfig,
) -> windows::core::Result<(Vec<ID3D12CommandList>, usize, u64, u64)> {
    let mut sink = D3d12ReplaySink::new(device.clone(), alloc_kind, submission, resources);
    let (compiled, elided, emitted) =
        frame_compiler::compile_and_replay_streams(streams, config, &mut sink);
    let lists = sink.finish().map_err(|e| e.err)?;
    let stats = compiled.stats();
    frame_compiler::record_replay_stats(elided, emitted, stats.input_ops, stats.output_batches as u64);
    Ok((lists, stats.output_batches, elided, emitted))
}

/// Classifies a slot inside a submission's `lists` vector so `Host::submit` can
/// physically coalesce contiguous barrier/prelude slots into pooled physical lists
/// under `LARP_POD_FRAME_COMPILER=1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlotCoalesceKind {
    /// Non-foldable guest draw/dispatch list or hard boundary.
    Hard,
    /// Foldable prelude (`TitleBarriers`, `ReadBridges`, `Fills`, `MdeiGather`, `Sync`).
    Prelude,
    /// Foldable barrier-only guest list (`HostList::is_barrier_only()`).
    #[cfg(test)]
    BarrierOnly,
}

/// Contiguous range `[start..end)` of foldable slots eligible to merge into one
/// pooled physical `ID3D12GraphicsCommandList7`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CoalesceRun {
    pub(crate) start: usize,
    pub(crate) end: usize,
}

/// Identifies runs of `>= 2` contiguous foldable slots that do not cross any
/// `Hard` slot, reducing `ExecuteCommandLists` list count directly.
pub(crate) fn plan_prelude_coalesce_runs(slots: &[SlotCoalesceKind]) -> Vec<CoalesceRun> {
    let mut runs = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, &kind) in slots.iter().enumerate() {
        if kind == SlotCoalesceKind::Hard {
            if let Some(s) = start.take()
                && idx - s >= 2
            {
                runs.push(CoalesceRun { start: s, end: idx });
            }
        } else if start.is_none() {
            start = Some(idx);
        }
    }
    if let Some(s) = start
        && slots.len() - s >= 2
    {
        runs.push(CoalesceRun { start: s, end: slots.len() });
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fence_retirement_queue_reclaims_out_of_order_and_caps_idle() {
        let mut q = FenceRetirementQueue::<u64>::new(2);
        assert!(q.pop_idle(0).is_none());
        q.note_created();
        q.note_created();
        q.note_created();
        q.retire(10, 0, 100);
        q.retire(5, 0, 50);
        q.retire(7, 1, 70);
        q.retire(6, 0, 60);

        // Reclaim up to 7: entries 5, 6, 7 reclaim out-of-order while 10 stays in flight.
        let mut recycled = 0usize;
        assert_eq!(q.reclaim(7, |_| recycled += 1), 3);
        assert_eq!(recycled, 3);
        let st = q.stats();
        assert_eq!(st.in_flight, 1);
        assert_eq!(st.reclaimed, 3);
        assert_eq!(st.idle_total, 3);

        // Exceed idle cap (2) on queue 0: third entry drops cleanly.
        q.reclaim(10, |_| {});
        let st2 = q.stats();
        assert_eq!(st2.in_flight, 0);
        assert_eq!(st2.idle_total, 3); // 2 on kind 0 + 1 on kind 1
        assert_eq!(st2.dropped_over_cap, 1);

        assert!(q.pop_idle(0).is_some());
        assert_eq!(q.stats().reused, 1);
    }

    #[test]
    fn plan_prelude_coalesce_runs_merges_only_contiguous_foldable_slots() {
        use SlotCoalesceKind::*;
        let slots = [
            Prelude,
            BarrierOnly,
            Prelude,
            Hard,
            BarrierOnly,
            Hard,
            BarrierOnly,
            BarrierOnly,
        ];
        let runs = plan_prelude_coalesce_runs(&slots);
        assert_eq!(
            runs,
            vec![CoalesceRun { start: 0, end: 3 }, CoalesceRun { start: 6, end: 8 }]
        );
    }

    #[test]
    fn heap_slot_uses_unified_zero_based_indexing_and_none_sentinel() {
        assert_eq!(resolve_heap_slot(0, 1), Some(0));
        assert_eq!(resolve_heap_slot(1, 2), Some(1));
        assert_eq!(resolve_heap_slot(2, 2), None);
        assert_eq!(resolve_heap_slot(POD_HANDLE_NONE, 4), None);
    }

    #[test]
    fn decode_copy_offsets_reads_payload_or_defaults_zero() {
        assert_eq!(decode_copy_offsets(&[]), (0, 0));
        let mut bytes = [0u8; 16];
        bytes[0..8].copy_from_slice(&0x120u64.to_ne_bytes());
        bytes[8..16].copy_from_slice(&0x340u64.to_ne_bytes());
        assert_eq!(decode_copy_offsets(&bytes), (0x120, 0x340));
    }

    #[test]
    fn plan_pod_substitution_runs_respects_boundaries_and_fallbacks() {
        let eligible = [true, true, true, false, true, true, true, true];
        let bounds = [6];
        assert_eq!(
            plan_pod_substitution_runs(&eligible, &bounds),
            vec![
                CoalesceRun { start: 0, end: 3 },
                CoalesceRun { start: 4, end: 6 },
                CoalesceRun { start: 6, end: 8 },
            ]
        );
        // Single-list isolated run must not substitute.
        let single = [true, false, true, false];
        assert!(plan_pod_substitution_runs(&single, &[]).is_empty());
        assert_eq!(pool_bucket(crate::allocators::DIRECT), 0);
        assert_eq!(pool_bucket(crate::allocators::COMPUTE), 1);
    }

    #[test]
    fn coalesce_run_config_merges_2_to_12_lists_into_one_physical_batch() {
        for n in [2usize, 5, 12] {
            let mut streams = Vec::with_capacity(n);
            for i in 0..n as u32 {
                let mut rec = frame_compiler::PodCommandListRecorder::begin(0, 0, i as u64 + 1);
                rec.set_pso(0);
                rec.draw(
                    DrawOp {
                        pso_id: i,
                        vertex_or_index_count: 3,
                        instance_count: 1,
                        first_vertex_or_index: 0,
                        base_vertex: 0,
                        first_instance: 0,
                        pass_id: i,
                        flags: 0,
                    },
                    0,
                );
                streams.push(rec.finish());
            }
            let mut out = CompiledFrame::default();
            super::super::frame_arena::FrameCompiler::with_config(coalesce_run_config(n))
                .compile_into(&streams, &mut out);
            assert_eq!(
                out.batches().len(),
                1,
                "{n}-list contiguous run must coalesce to 1 physical batch, got {}",
                out.batches().len()
            );
        }
    }

    #[test]
    fn plan_pod_substitution_runs_mapped_handles_sparse_and_interleaved_preludes() {
        // run 0 -> slot 1 (after pre_list at 0)
        // run 1 -> slot 2 (contiguous with run 0 -> MERGE [1..3))
        // run 2 -> SLOT_FOLDED (folded barrier!)
        // run 3 -> slot 4 (prelude at slot 3 separates run 3 from run 1!)
        // run 4 -> slot 5 (contiguous with run 3 -> MERGE [4..6))
        // run 5 -> slot 6 (cut at 6 splits [4..6) from [6..8)!)
        // run 6 -> slot 7
        let eligible = [true, true, true, true, true, true, true];
        let pod_only = [false; 7];
        let run_to_slot = [Some(1), Some(2), Some(SLOT_FOLDED), Some(4), Some(5), Some(6), Some(7)];
        let bounds = [6usize];
        let mapped =
            plan_pod_substitution_runs_mapped(&eligible, &pod_only, &run_to_slot, &bounds, 8);
        assert_eq!(
            mapped,
            vec![
                MappedPodRun { run_start: 0, run_end: 2, slot_start: 1, slot_end: 3 },
                MappedPodRun { run_start: 3, run_end: 5, slot_start: 4, slot_end: 6 },
                MappedPodRun { run_start: 5, run_end: 7, slot_start: 6, slot_end: 8 },
            ]
        );
    }

    #[test]
    fn plan_pod_substitution_runs_mapped_guarantees_solo_pod_only_replay() {
        // Single-list submission containing a solo PodOnly list MUST replay (`min_run = 1`).
        let eligible = [true];
        let pod_only = [true];
        let run_to_slot = [Some(0)];
        assert_eq!(
            plan_pod_substitution_runs_mapped(&eligible, &pod_only, &run_to_slot, &[], 1),
            vec![MappedPodRun { run_start: 0, run_end: 1, slot_start: 0, slot_end: 1 }]
        );

        // Solo PodOnly sandwiched between dual-COM fallback and a cut still replays solo,
        // while an isolated dual-COM list does NOT replay.
        let eligible2 = [false, true, true, false];
        let pod_only2 = [false, true, false, false];
        let slots2 = [Some(0), Some(1), Some(2), Some(3)];
        assert_eq!(
            plan_pod_substitution_runs_mapped(&eligible2, &pod_only2, &slots2, &[2], 4),
            vec![MappedPodRun { run_start: 1, run_end: 2, slot_start: 1, slot_end: 2 }]
        );

        // Dual-COM solo list still requires min_run == 2.
        assert!(plan_pod_substitution_runs_mapped(&[true], &[false], &[Some(0)], &[], 1).is_empty());
    }

    #[test]
    fn build_pod_stream_pass_spec_tracks_dispatch_count_and_readonly_barriers() {
        use super::super::frame_arena::PodStreamWriter;
        let mut s = PodStream::new(2048, 0, 0, 42);
        {
            let mut w = PodStreamWriter::new(&mut s);
            let bb_ro = D3D12_BUFFER_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                AccessBefore: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                AccessAfter: D3D12_BARRIER_ACCESS_CONSTANT_BUFFER,
                Offset: 0,
                Size: 256,
                ..Default::default()
            };
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct RawB([u8; std::mem::size_of::<D3D12_BUFFER_BARRIER>()]);
            unsafe impl super::super::frame_arena::Pod for RawB {}
            let mut raw = RawB([0; std::mem::size_of::<D3D12_BUFFER_BARRIER>()]);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    std::ptr::from_ref(&bb_ro).cast::<u8>(),
                    raw.0.as_mut_ptr(),
                    raw.0.len(),
                );
            }
            w.write_barrier_pod(BARRIER_SCOPE_BUFFER, 0, 0, &[raw]);
            w.write_dispatch(
                DispatchOp { pso_id: 0, groups_x: 4, groups_y: 1, groups_z: 1, pass_id: 0, flags: 0 },
                0,
                &[],
            );
            w.write_dispatch(
                DispatchOp { pso_id: 0, groups_x: 2, groups_y: 1, groups_z: 1, pass_id: 1, flags: 0 },
                0,
                &[],
            );
        }
        let spec = build_pod_stream_pass_spec_one(&s);
        assert!(spec.is_compute_only);
        assert_eq!(spec.dispatch_count, 2);
        assert_eq!(spec.buffers.len(), 1);
        assert!(spec.buffers[0].readonly);
    }

    #[test]
    fn pod_split_plan_hoists_legal_texture_split_and_blocks_hazards() {
        use super::super::frame_arena::{FrameCompiler, OPCODE_FLAG_HAS_PAYLOAD, PodStreamWriter};
        use crate::barriers::SYNC_SPLIT;
        let make_tex_barrier = |res: usize, la: [u32; 2], sy: [u32; 2], ac: [u32; 2]| {
            let mut b = D3D12_TEXTURE_BARRIER::default();
            b.SyncBefore = D3D12_BARRIER_SYNC(sy[0] as i32);
            b.SyncAfter = D3D12_BARRIER_SYNC(sy[1] as i32);
            b.AccessBefore = D3D12_BARRIER_ACCESS(ac[0] as i32);
            b.AccessAfter = D3D12_BARRIER_ACCESS(ac[1] as i32);
            b.LayoutBefore = D3D12_BARRIER_LAYOUT(la[0] as i32);
            b.LayoutAfter = D3D12_BARRIER_LAYOUT(la[1] as i32);
            b.Subresources.IndexOrFirstMipLevel = u32::MAX;
            let mut bytes = [0u8; std::mem::size_of::<D3D12_TEXTURE_BARRIER>()];
            unsafe {
                std::ptr::copy_nonoverlapping(
                    std::ptr::from_ref(&b).cast::<u8>(),
                    bytes.as_mut_ptr(),
                    bytes.len(),
                );
                // Patch non-null dummy `pResource` pointer directly for pure POD analysis test.
                let p_off = std::mem::offset_of!(D3D12_TEXTURE_BARRIER, pResource);
                bytes[p_off..p_off + std::mem::size_of::<usize>()]
                    .copy_from_slice(&res.to_ne_bytes());
            }
            bytes
        };

        // Stream 0: compute dispatch on unrelated resource (batch 0).
        let mut s0 = PodStream::new(4096, 0, 0, 1);
        PodStreamWriter::new(&mut s0).write_dispatch(
            DispatchOp { pso_id: 0, groups_x: 1, groups_y: 1, groups_z: 1, pass_id: 0, flags: 0 },
            0,
            &[],
        );
        // Stream 1: legal RT->SRV transition on res 0x100 (batch 1).
        let raw_ok = make_tex_barrier(
            0x100,
            [
                D3D12_BARRIER_LAYOUT_RENDER_TARGET.0 as u32,
                D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0 as u32,
            ],
            [
                D3D12_BARRIER_SYNC_RENDER_TARGET.0 as u32,
                D3D12_BARRIER_SYNC_PIXEL_SHADING.0 as u32,
            ],
            [
                D3D12_BARRIER_ACCESS_RENDER_TARGET.0 as u32,
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32,
            ],
        );
        let mut s1 = PodStream::new(4096, 0, 0, 2);
        {
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct RawT([u8; std::mem::size_of::<D3D12_TEXTURE_BARRIER>()]);
            unsafe impl super::super::frame_arena::Pod for RawT {}
            let mut v = RawT([0; std::mem::size_of::<D3D12_TEXTURE_BARRIER>()]);
            v.0.copy_from_slice(&raw_ok);
            PodStreamWriter::new(&mut s1).write_barrier_pod(BARRIER_SCOPE_TEXTURE, 0, 0, &[v]);
        }
        let mut compiled = CompiledFrame::default();
        let cfg = FrameCompilerConfig {
            target_min_batches: 2,
            target_max_batches: 2,
            min_ops_for_split: 1,
            min_weight_for_split: 1,
            max_weight_per_batch: 0,
        };
        let streams = [s0, s1];
        FrameCompiler::with_config(cfg).compile_into(&streams, &mut compiled);
        assert_eq!(compiled.batches().len(), 2);

        let known_span = |p: *mut core::ffi::c_void| (p as usize == 0x100).then_some((1, 0, 4096));
        let plan = plan_pod_batch_split_hoists(&streams, &compiled, &known_span);
        assert_eq!(plan.hoisted_count, 1);
        assert_eq!(plan.hoisted_begins[&0][0].sync[1], SYNC_SPLIT);
        assert_eq!(plan.rewritten_ends[&(1, 0, 0)].sync[0], SYNC_SPLIT);

        // Unknown span must block fail-closed.
        let unknown_span = |_: *mut core::ffi::c_void| None;
        let blocked = plan_pod_batch_split_hoists(&streams, &compiled, &unknown_span);
        assert_eq!(blocked.hoisted_count, 0);
        assert!(blocked.blocked_count >= 1);
        let _ = OPCODE_FLAG_HAS_PAYLOAD;
        // Guard against leaking fake raw COM pointer through `std::mem::forget` not needed (copied bytes).
    }

    #[test]
    fn fence_retirement_queue_multi_frame_reuse_stays_bounded() {
        let mut q = FenceRetirementQueue::<u64>::new(MAX_IDLE_PER_KIND);
        let mut next_id = 1u64;
        // Simulate 700 frames with peak 7 in-flight and 659 failed runs returned unsubmitted.
        for frame in 1u64..=700 {
            if frame > 7 {
                q.reclaim(frame - 7, |_| {});
            }
            let item = q.pop_idle(0).unwrap_or_else(|| {
                q.note_created();
                let id = next_id;
                next_id += 1;
                id
            });
            if frame <= 659 {
                q.return_idle(0, item, |_| {});
            } else {
                q.retire(frame, 0, item);
            }
        }
        let st = q.stats();
        assert!(st.created <= 8, "expected bounded pool creation, got {}", st.created);
        assert_eq!(st.recycled_unsubmitted, 659);
        assert!(st.reused >= 692, "expected high reuse, got {}", st.reused);
        assert_eq!(st.dropped_over_cap, 0);
        assert_eq!(st.in_flight, 7);
    }

    #[test]
    fn build_pod_stream_pass_specs_rejects_gfx_binds_and_barriers_from_compute() {
        use super::super::frame_arena::PodStreamWriter;
        let mut s_cmp = PodStream::new(1024, 0, 0, 1);
        PodStreamWriter::new(&mut s_cmp).write_dispatch(
            DispatchOp { pso_id: 0, groups_x: 2, groups_y: 1, groups_z: 1, pass_id: 0, flags: 0 },
            0,
            &[],
        );
        let mut s_gfx_tbl = PodStream::new(1024, 0, 0, 2);
        {
            let mut w = PodStreamWriter::new(&mut s_gfx_tbl);
            w.write_bind_table(
                BindTableOp {
                    gpu_handle: 1,
                    root_param: 0,
                    heap_kind: BIND_GFX_TABLE,
                    word_count: 0,
                    stage_mask: 0,
                    flags: 0,
                },
                0,
                &[],
            );
            w.write_dispatch(
                DispatchOp { pso_id: 0, groups_x: 1, groups_y: 1, groups_z: 1, pass_id: 0, flags: 0 },
                0,
                &[],
            );
        }
        let mut s_gfx_rc = PodStream::new(1024, 0, 0, 3);
        {
            let mut w = PodStreamWriter::new(&mut s_gfx_rc);
            w.write_root_const(0, 0, frame_compiler::ROOT_STAGE_GFX, 0, 0, &[1, 2]);
            w.write_dispatch(
                DispatchOp { pso_id: 0, groups_x: 1, groups_y: 1, groups_z: 1, pass_id: 0, flags: 0 },
                0,
                &[],
            );
        }
        let mut s_gfx_bar = PodStream::new(1024, 0, 0, 4);
        {
            let mut w = PodStreamWriter::new(&mut s_gfx_bar);
            let mut tb = D3D12_TEXTURE_BARRIER::default();
            tb.SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
            tb.SyncAfter = D3D12_BARRIER_SYNC_PIXEL_SHADING;
            tb.AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
            tb.AccessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
            tb.LayoutBefore = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
            tb.LayoutAfter = D3D12_BARRIER_LAYOUT_RENDER_TARGET;
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct RawT([u8; std::mem::size_of::<D3D12_TEXTURE_BARRIER>()]);
            unsafe impl super::super::frame_arena::Pod for RawT {}
            let mut raw = RawT([0; std::mem::size_of::<D3D12_TEXTURE_BARRIER>()]);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    std::ptr::from_ref(&tb).cast::<u8>(),
                    raw.0.as_mut_ptr(),
                    raw.0.len(),
                );
            }
            w.write_barrier_pod(BARRIER_SCOPE_TEXTURE, 0, 0, &[raw]);
            w.write_dispatch(
                DispatchOp { pso_id: 0, groups_x: 1, groups_y: 1, groups_z: 1, pass_id: 0, flags: 0 },
                0,
                &[],
            );
        }
        let specs = build_pod_stream_pass_specs(&[s_cmp, s_gfx_tbl, s_gfx_rc, s_gfx_bar]);
        assert!(specs[0].is_compute_only);
        assert!(!specs[1].is_compute_only);
        assert!(!specs[2].is_compute_only);
        assert!(!specs[3].is_compute_only);
        assert!(is_compute_queue_sync_safe(D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32));
        assert!(is_compute_queue_sync_safe(D3D12_BARRIER_SYNC_ALL.0 as u32));
        assert!(!is_compute_queue_sync_safe(D3D12_BARRIER_SYNC_PIXEL_SHADING.0 as u32));
        assert!(!is_compute_queue_layout_safe(D3D12_BARRIER_LAYOUT_RENDER_TARGET.0 as u32));
        assert!(ReplayErrStage::MaterializeHeaps.is_compile());
        assert!(ReplayErrStage::AcquireBatch.is_compile());
        assert!(!ReplayErrStage::SetRtsOob.is_compile());
        assert!(!ReplayErrStage::CloseD3d.is_compile());
    }

    #[test]
    fn build_pod_stream_pass_specs_classifies_compute_and_non_compute_streams() {
        use super::super::frame_arena::PodStreamWriter;
        let mut s_cmp = PodStream::new(1024, 0, 0, 1);
        PodStreamWriter::new(&mut s_cmp).write_dispatch(
            DispatchOp { pso_id: 0, groups_x: 2, groups_y: 1, groups_z: 1, pass_id: 0, flags: 0 },
            0,
            &[],
        );
        let mut s_mesh = PodStream::new(1024, 0, 0, 2);
        PodStreamWriter::new(&mut s_mesh).write_dispatch(
            DispatchOp {
                pso_id: 0,
                groups_x: 2,
                groups_y: 1,
                groups_z: 1,
                pass_id: 1,
                flags: DISPATCH_FLAG_MESH,
            },
            0,
            &[],
        );
        let specs = build_pod_stream_pass_specs(&[s_cmp, s_mesh]);
        assert!(specs[0].is_compute_only && specs[0].has_dispatch);
        assert!(!specs[1].is_compute_only && specs[1].has_draw);
    }

    #[test]
    fn validate_pod_texture_barriers_blocks_zero_num_mip_levels() {
        let elem = std::mem::size_of::<D3D12_TEXTURE_BARRIER>() as u32;
        let pack = |sub: D3D12_BARRIER_SUBRESOURCE_RANGE| {
            let b = D3D12_TEXTURE_BARRIER {
                Subresources: sub,
                ..Default::default()
            };
            let mut bytes = vec![0u8; elem as usize];
            unsafe {
                std::ptr::copy_nonoverlapping(
                    std::ptr::from_ref(&b).cast::<u8>(),
                    bytes.as_mut_ptr(),
                    elem as usize,
                );
            }
            bytes
        };
        let all_subs = pack(D3D12_BARRIER_SUBRESOURCE_RANGE {
            IndexOrFirstMipLevel: u32::MAX,
            NumMipLevels: 0,
            FirstArraySlice: 0,
            NumArraySlices: 0,
            FirstPlane: 0,
            NumPlanes: 0,
        });
        let explicit_mip = pack(D3D12_BARRIER_SUBRESOURCE_RANGE {
            IndexOrFirstMipLevel: 0,
            NumMipLevels: 1,
            FirstArraySlice: 0,
            NumArraySlices: 1,
            FirstPlane: 0,
            NumPlanes: 1,
        });
        let single_sub = pack(D3D12_BARRIER_SUBRESOURCE_RANGE {
            IndexOrFirstMipLevel: 3,
            NumMipLevels: 0,
            FirstArraySlice: 0,
            NumArraySlices: 0,
            FirstPlane: 0,
            NumPlanes: 0,
        });
        let bad_zero_mip_nonzero_tail = pack(D3D12_BARRIER_SUBRESOURCE_RANGE {
            IndexOrFirstMipLevel: 3,
            NumMipLevels: 0,
            FirstArraySlice: 1,
            NumArraySlices: 1,
            FirstPlane: 0,
            NumPlanes: 1,
        });
        let bad_zero_slices = pack(D3D12_BARRIER_SUBRESOURCE_RANGE {
            IndexOrFirstMipLevel: 0,
            NumMipLevels: 1,
            FirstArraySlice: 0,
            NumArraySlices: 0,
            FirstPlane: 0,
            NumPlanes: 1,
        });

        assert!(validate_pod_texture_barriers(&all_subs, 1, elem));
        assert!(validate_pod_texture_barriers(&explicit_mip, 1, elem));
        assert!(validate_pod_texture_barriers(&single_sub, 1, elem));
        assert!(!validate_pod_texture_barriers(&bad_zero_mip_nonzero_tail, 1, elem));
        assert!(!validate_pod_texture_barriers(&bad_zero_slices, 1, elem));
        // Mixed batch containing one malformed barrier must fail closed.
        let mut mixed = all_subs.clone();
        mixed.extend_from_slice(&bad_zero_mip_nonzero_tail);
        assert!(!validate_pod_texture_barriers(&mixed, 2, elem));
        assert!(!validate_pod_texture_barriers(&all_subs, 2, elem));
        assert!(!validate_pod_texture_barriers(&all_subs, 1, elem - 1));
    }

    #[test]
    fn multi_stream_async_split_window_bounds_and_shift() {
        use crate::barriers::graph::AsyncWindow;
        let valid = AsyncWindow {
            first_pass: 1,
            last_pass: 3,
            pass_count: 3,
            wait_before_fence: true,
            signal_after_fence: true,
        };
        assert_eq!(validate_async_split_window(valid, 4), Some(valid));
        assert_eq!(validate_async_split_window(valid, 3), None);
        let empty = AsyncWindow {
            first_pass: 2,
            last_pass: 1,
            pass_count: 2,
            wait_before_fence: true,
            signal_after_fence: true,
        };
        assert_eq!(validate_async_split_window(empty, 4), None);
        let zero_count = AsyncWindow {
            first_pass: 1,
            last_pass: 2,
            pass_count: 0,
            wait_before_fence: true,
            signal_after_fence: true,
        };
        assert_eq!(validate_async_split_window(zero_count, 4), None);

        // When an earlier contiguous run `[0..4)` shrinks by 3, `split_slot` at 11 shifts to 8.
        let mut split_slot = 11usize;
        shift_async_split_slot(&mut split_slot, 4, 3);
        assert_eq!(split_slot, 8);
        // Shrinking a later run does not shift an earlier split slot.
        shift_async_split_slot(&mut split_slot, 12, 2);
        assert_eq!(split_slot, 8);
    }
}
