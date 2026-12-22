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
use std::sync::{Arc, Mutex};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use super::frame_arena::{
    BindTableOp, CompiledBatch, CopyOp, DispatchOp, DrawOp, FrameCompilerConfig, MarkerOp,
    PodStream,
};
use super::frame_compiler::{
    self, BIND_CMP_CBV, BIND_CMP_SRV, BIND_CMP_TABLE, BIND_CMP_UAV, BIND_GFX_CBV, BIND_GFX_SRV,
    BIND_GFX_TABLE, BIND_GFX_UAV, HandleRemapper, IndexBufferViewPod, POD_HANDLE_NONE,
    ROOT_STAGE_CMP, ReplaySink, ScissorPod, VertexBufferViewPod, ViewportPod,
};
use super::FastMap;

/// Maximum idle pooled physical command-list batches retained per queue kind.
pub(crate) const MAX_IDLE_PER_KIND: usize = 64;

/// `sync_scope` tags emitted for [`ReplaySink::barrier`] Enhanced Barrier payloads.
pub(crate) const BARRIER_SCOPE_GLOBAL: u32 = 0;
pub(crate) const BARRIER_SCOPE_BUFFER: u32 = 1;
pub(crate) const BARRIER_SCOPE_TEXTURE: u32 = 2;

/// Strong COM side-table keeping every pipeline state, root signature, heap, and
/// resource referenced by a [`PodStream`] alive until its retired physical batch
/// lands on the GPU (`on_fence_land`).
#[derive(Default)]
pub(crate) struct PodReplayResources {
    pub(crate) psos: Vec<ID3D12PipelineState>,
    pub(crate) root_sigs: Vec<ID3D12RootSignature>,
    pub(crate) heaps: Vec<ID3D12DescriptorHeap>,
    pub(crate) resources: Vec<ID3D12Resource>,
}

/// Snapshot of [`PhysicalBatchPool`] reuse & retirement counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct PoolStats {
    pub(crate) created: u64,
    pub(crate) reused: u64,
    pub(crate) reclaimed: u64,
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

/// Real D3D12 [`ReplaySink`] targeting pooled `ID3D12GraphicsCommandList7` batches.
///
/// Uses `Arc<PodReplayResources>` so COM objects stay alive until the GPU passes
/// `submission` inside [`on_fence_land`].
pub(crate) struct D3d12ReplaySink {
    device: ID3D12Device,
    alloc_kind: usize,
    submission: u64,
    resources: Arc<PodReplayResources>,
    active: Option<PhysicalCmdBatch>,
    out_lists: Vec<ID3D12CommandList>,
    pending_retire: Vec<PhysicalCmdBatch>,
    last_was_compute: bool,
    failed: Option<windows::core::Error>,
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
            out_lists: Vec::new(),
            pending_retire: Vec::new(),
            last_was_compute: alloc_kind == crate::allocators::COMPUTE,
            failed: None,
        }
    }

    pub(crate) fn finish(mut self) -> windows::core::Result<Vec<ID3D12CommandList>> {
        if let Some(err) = self.failed.take() {
            return Err(err);
        }
        if let Some(mut open) = self.active.take() {
            let cmd = open.close_into()?;
            self.out_lists.push(cmd);
            self.pending_retire.push(open);
        }
        for batch in self.pending_retire.drain(..) {
            retire_batch(self.submission, batch);
        }
        Ok(self.out_lists)
    }

    #[inline]
    fn list7(&self) -> Option<&ID3D12GraphicsCommandList7> {
        if self.failed.is_some() {
            return None;
        }
        self.active.as_ref().map(|b| &b.list7)
    }
}

impl ReplaySink for D3d12ReplaySink {
    fn begin_batch(&mut self, _batch: &CompiledBatch) {
        if self.failed.is_some() {
            return;
        }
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
            Err(e) => self.failed = Some(e),
        }
    }

    fn set_pso(&mut self, pso_key: u64) {
        let Some(list7) = self.list7() else { return };
        if let Some(pso) = self.resources.psos.get(pso_key as usize) {
            // SAFETY: open list; strong COM ref pinned inside `self.resources`.
            unsafe { list7.SetPipelineState(pso) };
        }
    }

    fn set_gfx_root_signature(&mut self, root_key: u64) {
        let Some(rs) = self.resources.root_sigs.get(root_key as usize).cloned() else {
            return;
        };
        if self.failed.is_some() {
            return;
        }
        self.last_was_compute = false;
        if let Some(list7) = self.active.as_ref().map(|b| &b.list7) {
            // SAFETY: open list; strong COM ref pinned inside `self.resources`.
            unsafe { list7.SetGraphicsRootSignature(&rs) };
        }
    }

    fn set_cmp_root_signature(&mut self, root_key: u64) {
        let Some(rs) = self.resources.root_sigs.get(root_key as usize).cloned() else {
            return;
        };
        if self.failed.is_some() {
            return;
        }
        self.last_was_compute = true;
        if let Some(list7) = self.active.as_ref().map(|b| &b.list7) {
            // SAFETY: open list; strong COM ref pinned inside `self.resources`.
            unsafe { list7.SetComputeRootSignature(&rs) };
        }
    }

    fn set_descriptor_heaps(&mut self, view_heap: u64, sampler_heap: u64) {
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
        let Some(list7) = self.list7() else { return };
        let rtv_handles: Vec<D3D12_CPU_DESCRIPTOR_HANDLE> = rts
            .iter()
            .map(|&ptr| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: ptr as usize })
            .collect();
        let dsv_handle = (dsv != 0).then_some(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: dsv as usize });
        let rtv_opt = (!rtv_handles.is_empty()).then_some(rtv_handles.as_slice());
        // SAFETY: open list; CPU descriptor handles come from caller-pinned RT/DSV heaps.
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

    fn bind_table(&mut self, op: BindTableOp) {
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
        self.emit_root_const(root_param, dest_offset, self.last_was_compute, words);
    }

    fn set_root_const_staged(
        &mut self,
        root_param: u16,
        dest_offset: u16,
        stage_mask: u32,
        words: &[u32],
    ) {
        self.emit_root_const(root_param, dest_offset, stage_mask == ROOT_STAGE_CMP, words);
    }

    fn draw(&mut self, op: DrawOp, _flags: u8) {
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
        let Some(list7) = self.list7() else { return };
        if op.groups_x == 0 || op.groups_y == 0 || op.groups_z == 0 {
            return;
        }
        // SAFETY: open list with caller-recorded compute PSO/root state.
        unsafe { list7.Dispatch(op.groups_x, op.groups_y, op.groups_z) };
    }

    fn copy(&mut self, op: CopyOp, flags: u8) {
        self.copy_with_payload(op, flags, &[]);
    }

    fn copy_with_payload(&mut self, op: CopyOp, _flags: u8, payload: &[u8]) {
        let Some(list7) = self.list7() else { return };
        if op.len_bytes == 0 || op.kind != 0 {
            return;
        }
        let Some(dst) = self.resources.resources.get(op.dst_addr as usize) else {
            return;
        };
        let Some(src) = self.resources.resources.get(op.src_addr as usize) else {
            return;
        };
        let (dst_offset, src_offset) = decode_copy_offsets(payload);
        // SAFETY: open list; resources pinned in `self.resources`.
        unsafe { list7.CopyBufferRegion(dst, dst_offset, src, src_offset, op.len_bytes) };
    }

    fn barrier(&mut self, count: u32, elem_size: u32, sync_scope: u32, raw_bytes: &[u8]) {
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
                    let group = D3D12_BARRIER_GROUP {
                        Type: D3D12_BARRIER_TYPE_BUFFER,
                        NumBarriers: count,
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

    fn end_batch(&mut self, _batch: &CompiledBatch) {
        if self.failed.is_some() {
            self.active = None;
            return;
        }
        if let Some(mut open) = self.active.take() {
            match open.close_into() {
                Ok(cmd) => {
                    self.out_lists.push(cmd);
                    self.pending_retire.push(open);
                }
                Err(e) => self.failed = Some(e),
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

fn merge_pod_resources(inputs: &[PodRunInput]) -> (Arc<PodReplayResources>, MergedRemapper) {
    let mut merged = PodReplayResources::default();
    let mut pso_dedup = FastMap::<usize, u64>::default();
    let mut root_dedup = FastMap::<usize, u64>::default();
    let mut heap_dedup = FastMap::<usize, u64>::default();
    let mut res_dedup = FastMap::<usize, u64>::default();
    let mut maps = Vec::with_capacity(inputs.len());
    for input in inputs {
        let mut sr = StreamRemap {
            psos: Vec::with_capacity(input.resources.psos.len()),
            roots: Vec::with_capacity(input.resources.root_sigs.len()),
            heaps: Vec::with_capacity(input.resources.heaps.len()),
            resources: Vec::with_capacity(input.resources.resources.len()),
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
        maps.push(sr);
    }
    (Arc::new(merged), MergedRemapper { maps })
}

/// Result of compiling and replaying one contiguous eligible run of `HostList`s.
pub(crate) struct PodReplayResult {
    pub(crate) lists: Vec<ID3D12CommandList>,
    pub(crate) batches: usize,
    pub(crate) elided: u64,
    pub(crate) emitted: u64,
}

/// Compiles and replays a contiguous slice of eligible `HostList` POD captures
/// into minimal physical `ID3D12CommandList`s BEFORE `send_groups`, deduplicating
/// COM refs across lists by raw pointer identity and pinning `Arc<PodReplayResources>`
/// on every produced `PhysicalCmdBatch` until `on_fence_land(finished)`.
pub(crate) fn replay_contiguous_pod_runs(
    device: &ID3D12Device,
    alloc_kind: usize,
    inputs: Vec<PodRunInput>,
    submission: u64,
    config: FrameCompilerConfig,
) -> windows::core::Result<PodReplayResult> {
    if inputs.is_empty() {
        return Ok(PodReplayResult {
            lists: Vec::new(),
            batches: 0,
            elided: 0,
            emitted: 0,
        });
    }
    let (merged_res, remapper) = merge_pod_resources(&inputs);
    let streams: Vec<PodStream> = inputs.into_iter().map(|i| i.stream).collect();
    let mut sink = D3d12ReplaySink::new(device.clone(), alloc_kind, submission, merged_res);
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
        batches: stats.output_batches,
        elided,
        emitted,
    })
}

/// Plans contiguous runs of `>= 2` eligible `HostList` indices strictly inside
/// hard `[ends, rt_at, jobs]` boundaries (offset relative to `pre_count`).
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

/// Pre-`send_groups` submit helper substituting contiguous eligible runs inside
/// `runs` (located at `lists[pre_count .. pre_count + runs.len()]`) with compiled
/// physical `ID3D12CommandList`s. Returns `(coalesced_logical_lists, physical_lists_emitted)`.
///
/// Fails closed cleanly: ineligible/fallback lists, single-list runs, and any
/// replay error leave the original native `ID3D12CommandList` slots untouched.
#[allow(clippy::too_many_arguments)]
pub(crate) fn substitute_eligible_pod_runs<R, J>(
    device: &ID3D12Device,
    alloc_kind: usize,
    runs: &[&super::HostList],
    lists: &mut Vec<Option<ID3D12CommandList>>,
    pre_count: usize,
    ends: &mut [usize],
    rt_at: &mut [(usize, R)],
    jobs: &mut [(usize, J)],
    submission: u64,
) -> (usize, usize) {
    if runs.len() < 2 || pre_count + runs.len() > lists.len() {
        return (0, 0);
    }
    let eligible: Vec<bool> = runs.iter().map(|r| r.pod_submit_safe()).collect();
    let mut rel_bounds: Vec<usize> = Vec::with_capacity(ends.len() + rt_at.len() + jobs.len());
    for &e in ends.iter() {
        if e >= pre_count && e <= pre_count + runs.len() {
            rel_bounds.push(e - pre_count);
        }
    }
    for (p, _) in rt_at.iter() {
        if *p >= pre_count && *p <= pre_count + runs.len() {
            rel_bounds.push(*p - pre_count);
        }
    }
    for (p, _) in jobs.iter() {
        if *p >= pre_count && *p <= pre_count + runs.len() {
            rel_bounds.push(*p - pre_count);
        }
    }
    let planned = plan_pod_substitution_runs(&eligible, &rel_bounds);
    if planned.is_empty() {
        return (0, 0);
    }

    let mut total_coalesced = 0usize;
    let mut total_physical = 0usize;
    let config = FrameCompilerConfig::default();
    // Apply from right to left so earlier `lists` indices and splice offsets never shift.
    for run in planned.into_iter().rev() {
        let mut inputs = Vec::with_capacity(run.end - run.start);
        let mut ok = true;
        for host_list in &runs[run.start..run.end] {
            if let Some((stream, resources)) = host_list.take_pod_stream() {
                inputs.push(PodRunInput { stream, resources });
            } else {
                ok = false;
                break;
            }
        }
        if !ok || inputs.len() < 2 {
            // Seal unused streams cleanly so shards never retain unsubmitted captures.
            for input in inputs {
                let _ = frame_compiler::seal_worker_stream_for_fence(input.stream, submission);
            }
            continue;
        }
        let abs_start = pre_count + run.start;
        let abs_end = pre_count + run.end;
        let span_len = abs_end - abs_start;
        match replay_contiguous_pod_runs(device, alloc_kind, inputs, submission, config) {
            Ok(result) if !result.lists.is_empty() && result.lists.len() < span_len => {
                let phys_len = result.lists.len();
                let removed = span_len - phys_len;
                lists.splice(abs_start..abs_end, result.lists.into_iter().map(Some));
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
                total_coalesced += removed;
                total_physical += phys_len;
                frame_compiler::record_pod_physical_lists_submitted(phys_len as u64);
            }
            Ok(_) | Err(_) => {
                // Fail-closed: leave original native command lists intact.
            }
        }
    }
    (total_coalesced, total_physical)
}

/// Compiles `streams` into `8-16` physical `ID3D12GraphicsCommandList7` batches
/// using [`frame_compiler::compile_and_replay_streams`], eliding redundant state
/// binds across merged logical lists and retiring all batches behind `submission`.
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
    let lists = sink.finish()?;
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
}
