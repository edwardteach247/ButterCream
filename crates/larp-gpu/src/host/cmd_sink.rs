//! Direct D3D12 command recorder (`ListRecorder`).
//!
//! Previously routed between `PodOnly` worker recording and native COM calls
//! under `LARP_POD_FRAME_COMPILER`; following `NS3-4.4` sunset of `pod_replay.rs`,
//! `frame_arena.rs`, and `frame_compiler.rs` in favor of `DirectSegmentedRecorder`,
//! every call emits directly onto the open `HostList` with zero branching.

use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_GROUP, D3D12_BARRIER_GROUP_0, D3D12_BARRIER_TYPE_GLOBAL, D3D12_GLOBAL_BARRIER,
    D3D12_GPU_DESCRIPTOR_HANDLE, ID3D12CommandSignature, ID3D12PipelineState, ID3D12Resource,
    ID3D12RootSignature,
};

use super::HostList;

/// Zero-overhead direct D3D12 command recorder over an open [`HostList`].
pub(crate) struct ListRecorder<'a> {
    list: &'a HostList,
}

impl<'a> ListRecorder<'a> {
    #[inline(always)]
    pub(crate) fn new(list: &'a HostList) -> Self {
        Self { list }
    }

    #[inline(always)]
    pub(crate) fn refresh(&mut self) {}

    #[inline(always)]
    pub(crate) fn set_compute_root_signature(&self, root: &ID3D12RootSignature) {
        // SAFETY: caller holds an open list and live root signature.
        unsafe { self.list.list.SetComputeRootSignature(root) };
    }

    #[inline(always)]
    pub(crate) fn set_graphics_root_signature(&self, root: &ID3D12RootSignature) {
        // SAFETY: caller holds an open graphics list and live root signature.
        unsafe { self.list.list.SetGraphicsRootSignature(root) };
    }

    #[inline(always)]
    pub(crate) fn set_pipeline_state(&self, pso: &ID3D12PipelineState) {
        // SAFETY: caller holds an open list and live PSO.
        let key = windows::core::Interface::as_raw(pso) as usize;
        crate::pipeline::host::bind_pso_raw(key, || unsafe { self.list.list.SetPipelineState(pso) });
    }

    #[inline(always)]
    pub(crate) fn set_compute_root_32bit_constants(
        &self,
        param: u32,
        words: &[u32],
        dest_offset: u32,
    ) {
        if words.is_empty() {
            return;
        }
        // SAFETY: caller holds an open list with matching compute root signature.
        unsafe {
            self.list.list.SetComputeRoot32BitConstants(
                param,
                words.len() as u32,
                words.as_ptr().cast(),
                dest_offset,
            );
        }
    }

    #[inline(always)]
    pub(crate) fn set_compute_root_descriptor_table(
        &self,
        param: u32,
        handle: D3D12_GPU_DESCRIPTOR_HANDLE,
    ) {
        // SAFETY: caller holds an open list with live bound descriptor heap.
        unsafe { self.list.list.SetComputeRootDescriptorTable(param, handle) };
    }

    #[inline(always)]
    pub(crate) fn set_compute_root_cbv(&self, param: u32, gpu_va: u64) {
        // SAFETY: caller guarantees a live 256B-aligned CBV address.
        unsafe { self.list.list.SetComputeRootConstantBufferView(param, gpu_va) };
    }

    #[inline(always)]
    pub(crate) fn set_compute_root_srv(&self, param: u32, gpu_va: u64) {
        // SAFETY: caller guarantees a live SRV address.
        unsafe { self.list.list.SetComputeRootShaderResourceView(param, gpu_va) };
    }

    #[inline(always)]
    pub(crate) fn set_compute_root_uav(&self, param: u32, gpu_va: u64) {
        // SAFETY: caller guarantees a live UAV address.
        unsafe { self.list.list.SetComputeRootUnorderedAccessView(param, gpu_va) };
    }

    #[inline(always)]
    pub(crate) fn set_graphics_root_srv(&self, param: u32, gpu_va: u64) {
        // SAFETY: caller guarantees a live graphics SRV address.
        unsafe { self.list.list.SetGraphicsRootShaderResourceView(param, gpu_va) };
    }

    #[inline(always)]
    pub(crate) fn set_topology(&self, topology: D3D_PRIMITIVE_TOPOLOGY) {
        // SAFETY: caller holds an open graphics list.
        unsafe { self.list.list.IASetPrimitiveTopology(topology) };
    }

    #[inline(always)]
    pub(crate) fn dispatch(&self, x: u32, y: u32, z: u32) {
        if x == 0 || y == 0 || z == 0 {
            return;
        }
        // SAFETY: caller holds an open list with compute PSO/root state bound.
        unsafe { self.list.list.Dispatch(x, y, z) };
    }

    #[inline(always)]
    pub(crate) fn draw_instanced(
        &self,
        vertex_count: u32,
        instance_count: u32,
        start_vertex: u32,
        start_instance: u32,
    ) {
        if vertex_count == 0 || instance_count == 0 {
            return;
        }
        // SAFETY: caller holds an open graphics list with PSO/topology bound.
        unsafe {
            self.list.list.DrawInstanced(
                vertex_count,
                instance_count,
                start_vertex,
                start_instance,
            );
        }
    }

    #[inline(always)]
    pub(crate) fn execute_indirect(
        &self,
        sig: &ID3D12CommandSignature,
        max_count: u32,
        arg_buf: &ID3D12Resource,
        arg_offset: u64,
    ) {
        if max_count == 0 {
            return;
        }
        // SAFETY: caller guarantees live signature and argument buffer.
        unsafe {
            self.list.list.ExecuteIndirect(sig, max_count, arg_buf, arg_offset, None, 0);
        }
    }

    #[inline(always)]
    pub(crate) fn global_barrier(&self, barrier: D3D12_GLOBAL_BARRIER) {
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pGlobalBarriers: &barrier,
            },
        };
        // SAFETY: `barrier` lives on the stack for the duration of `Barrier`.
        unsafe { self.list.list7.Barrier(&[group]) };
    }

    #[inline(always)]
    pub(crate) fn buffer_barrier(
        &self,
        res: &ID3D12Resource,
        sync_before: u32,
        sync_after: u32,
        acc_before: u32,
        acc_after: u32,
    ) {
        crate::barriers::transition_buffer_enhanced7(
            &self.list.list7,
            res,
            sync_before,
            sync_after,
            acc_before,
            acc_after,
        );
    }

    #[inline(always)]
    pub(crate) fn copy_buffer_region(
        &self,
        dst: &ID3D12Resource,
        dst_off: u64,
        src: &ID3D12Resource,
        src_off: u64,
        len_bytes: u64,
    ) {
        if len_bytes == 0 {
            return;
        }
        // SAFETY: caller guarantees live copy-compatible buffers and valid offsets.
        unsafe { self.list.list.CopyBufferRegion(dst, dst_off, src, src_off, len_bytes) };
    }
}
