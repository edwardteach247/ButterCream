//! `FN2-GFX.1` Dual-COM Elimination Command Sink (`HostList` layout unchanged).
//!
//! Coordinates `PodOnly` worker recording with zero-mutex TLS fallback gating:
//! - [`pod_only_active`] lets `draw.rs` / `list.rs` / `barriers.rs` skip native
//!   D3D12 COM calls on clean lists when `LARP_POD_FRAME_COMPILER=1`.
//! - [`materialize_prefix_for_fallback`] runs ONCE when a `PodOnly` list hits an
//!   unsupported or late-fallback operation: it atomically flips the list to
//!   fallback + `materialized = true`, replays its prior recorded [`PodStream`]
//!   prefix onto the borrowed native `ID3D12GraphicsCommandList7` via
//!   [`super::pod_replay::D3d12ReplaySink`], pins `Arc<PodReplayResources>`
//!   until `clear_list_stream(list_id)`, and guards against double-materialization.

use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_GROUP, D3D12_BARRIER_GROUP_0, D3D12_BARRIER_TYPE_GLOBAL, D3D12_GLOBAL_BARRIER,
    D3D12_GPU_DESCRIPTOR_HANDLE, ID3D12CommandSignature, ID3D12Device,
    ID3D12GraphicsCommandList7, ID3D12PipelineState, ID3D12Resource, ID3D12RootSignature,
};

use super::HostList;
use super::frame_arena::{DispatchOp, DrawOp, PodStream};
use super::frame_compiler::{
    self, BIND_CMP_CBV, BIND_CMP_SRV, BIND_CMP_TABLE, BIND_CMP_UAV, BIND_GFX_SRV,
    IdentityRemapper, MaterializeTake,
};
use super::pod_replay::{self, D3d12ReplaySink, PodReplayResources};

pub(crate) use super::frame_compiler::PodFallbackReason as FallbackReason;

static STATS_MAT_ATTEMPTS: AtomicU64 = AtomicU64::new(0);
static STATS_MAT_REPLAYED: AtomicU64 = AtomicU64::new(0);
static STATS_MAT_OPS: AtomicU64 = AtomicU64::new(0);
static STATS_MAT_DOUBLE_SKIPPED: AtomicU64 = AtomicU64::new(0);
static STATS_MAT_EMPTY: AtomicU64 = AtomicU64::new(0);
static STATS_MAT_ERRORS: AtomicU64 = AtomicU64::new(0);

/// Snapshot of lock-free Stage 0 [`cmd_sink`] counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct CmdSinkStats {
    pub(crate) mat_attempts: u64,
    pub(crate) mat_replayed: u64,
    pub(crate) mat_ops: u64,
    pub(crate) mat_double_skipped: u64,
    pub(crate) mat_empty: u64,
    pub(crate) mat_errors: u64,
}

#[inline]
pub(crate) fn stats() -> CmdSinkStats {
    CmdSinkStats {
        mat_attempts: STATS_MAT_ATTEMPTS.load(Ordering::Relaxed),
        mat_replayed: STATS_MAT_REPLAYED.load(Ordering::Relaxed),
        mat_ops: STATS_MAT_OPS.load(Ordering::Relaxed),
        mat_double_skipped: STATS_MAT_DOUBLE_SKIPPED.load(Ordering::Relaxed),
        mat_empty: STATS_MAT_EMPTY.load(Ordering::Relaxed),
        mat_errors: STATS_MAT_ERRORS.load(Ordering::Relaxed),
    }
}

static SKIP_WORKER_COM_CACHE: OnceLock<bool> = OnceLock::new();

#[inline]
fn parse_skip_worker_com(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        Some(v)
            if v == "0"
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("false")
                || v.eq_ignore_ascii_case("no") =>
        {
            false
        }
        _ => true,
    }
}

/// Toggle `LARP_POD_SKIP_WORKER_COM=0|1` (default `1` when
/// `LARP_POD_FRAME_COMPILER=1`; `=0` keeps dual native COM recording for clean
/// dual-COM vs `PodOnly` A/B measurement).
#[inline(always)]
pub(crate) fn skip_worker_com_enabled() -> bool {
    if !frame_compiler::enabled() {
        return false;
    }
    *SKIP_WORKER_COM_CACHE.get_or_init(|| {
        let raw = std::env::var("LARP_POD_SKIP_WORKER_COM").ok();
        let on = parse_skip_worker_com(raw.as_deref());
        tracing::info!(
            on,
            "cmd_sink: worker COM skipping (LARP_POD_SKIP_WORKER_COM, default 1 when LARP_POD_FRAME_COMPILER=1)"
        );
        on
    })
}

/// Fast relaxed-load + TLS check returning `true` when `list_id` is recording
/// strictly in `PodOnly` mode (skipping dual native COM calls on workers).
#[inline(always)]
pub(crate) fn pod_only_active(list_id: u64) -> bool {
    frame_compiler::enabled()
        && skip_worker_com_enabled()
        && !frame_compiler::is_list_fallback_fast(list_id)
}

/// Lightweight dual-mode command recorder routing compute/graphics helpers
/// across `PodOnly`, dual-COM, and fallen-back/native lists with zero
/// overhead when `LARP_POD_FRAME_COMPILER=0` (1 relaxed atomic load).
pub(crate) struct ListRecorder<'a> {
    list: &'a HostList,
    list_id: u64,
    queue_id: u32,
    pod_on: bool,
    pod_only: bool,
}

/// Pure state-resolution helper for [`ListRecorder::refresh`] returning
/// `(pod_on, pod_only, should_materialize_tex_barrier)`.
#[inline(always)]
fn resolve_list_recorder_mode(
    fc_enabled: bool,
    skip_worker_com: bool,
    has_unrecorded_barriers: bool,
    list_id: u64,
) -> (bool, bool, bool) {
    if !fc_enabled {
        return (false, false, false);
    }
    let is_fb = frame_compiler::is_list_fallback_fast(list_id);
    if has_unrecorded_barriers {
        return (false, false, skip_worker_com && !is_fb);
    }
    if is_fb {
        return (false, false, false);
    }
    (true, skip_worker_com, false)
}

impl<'a> ListRecorder<'a> {
    #[inline(always)]
    pub(crate) fn new(list: &'a HostList) -> Self {
        let mut rec = Self {
            list,
            list_id: list.id(),
            queue_id: list.pod_queue_id(),
            pod_on: false,
            pod_only: false,
        };
        rec.refresh();
        rec
    }

    /// Re-evaluates `pod_on`/`pod_only` after any inner helper call (such as
    /// `barriers::compute_uav_sync` or `bind_cs_stage`) that could fail closed
    /// and materialize the list onto `list.list7`.
    #[inline(always)]
    pub(crate) fn refresh(&mut self) {
        let fc = frame_compiler::enabled();
        if !fc {
            self.pod_on = false;
            self.pod_only = false;
            return;
        }
        let (pod_on, pod_only, materialize) = resolve_list_recorder_mode(
            true,
            skip_worker_com_enabled(),
            self.list.has_unrecorded_barriers(),
            self.list_id,
        );
        if materialize {
            self.list.materialize_pod_prefix(FallbackReason::TexBarrier);
        }
        self.pod_on = pod_on;
        self.pod_only = pod_only;
    }

    #[inline(always)]
    pub(crate) fn set_compute_root_signature(&self, root: &ID3D12RootSignature) {
        if self.pod_on {
            frame_compiler::pod_record_root_sig(self.list_id, self.queue_id, true, root);
        }
        if !self.pod_only {
            // SAFETY: caller holds an open list and live root signature.
            unsafe { self.list.list.SetComputeRootSignature(root) };
        }
    }

    #[inline(always)]
    pub(crate) fn set_graphics_root_signature(&self, root: &ID3D12RootSignature) {
        if self.pod_on {
            frame_compiler::pod_record_root_sig(self.list_id, self.queue_id, false, root);
        }
        if !self.pod_only {
            // SAFETY: caller holds an open graphics list and live root signature.
            unsafe { self.list.list.SetGraphicsRootSignature(root) };
        }
    }

    #[inline(always)]
    pub(crate) fn set_pipeline_state(&self, pso: &ID3D12PipelineState) {
        if self.pod_on {
            frame_compiler::pod_record_pso(self.list_id, self.queue_id, pso);
        }
        if !self.pod_only {
            // SAFETY: caller holds an open list and live PSO.
            let key = windows::core::Interface::as_raw(pso) as usize;
            crate::pipeline::host::bind_pso_raw(key, || unsafe { self.list.list.SetPipelineState(pso) });
        }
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
        if self.pod_on {
            frame_compiler::pod_record_root_constants(
                self.list_id,
                self.queue_id,
                true,
                param as u16,
                dest_offset as u16,
                words,
            );
        }
        if !self.pod_only {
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
    }

    #[inline(always)]
    pub(crate) fn set_compute_root_descriptor_table(
        &self,
        param: u32,
        handle: D3D12_GPU_DESCRIPTOR_HANDLE,
    ) {
        if self.pod_on {
            frame_compiler::pod_record_bind_table(
                self.list_id,
                self.queue_id,
                BIND_CMP_TABLE,
                param as u16,
                handle.ptr,
            );
        }
        if !self.pod_only {
            // SAFETY: caller holds an open list with live bound descriptor heap.
            unsafe { self.list.list.SetComputeRootDescriptorTable(param, handle) };
        }
    }

    #[inline(always)]
    pub(crate) fn set_compute_root_cbv(&self, param: u32, gpu_va: u64) {
        if self.pod_on {
            frame_compiler::pod_record_bind_table(
                self.list_id,
                self.queue_id,
                BIND_CMP_CBV,
                param as u16,
                gpu_va,
            );
        }
        if !self.pod_only {
            // SAFETY: caller guarantees a live 256B-aligned CBV address.
            unsafe { self.list.list.SetComputeRootConstantBufferView(param, gpu_va) };
        }
    }

    #[inline(always)]
    pub(crate) fn set_compute_root_srv(&self, param: u32, gpu_va: u64) {
        if self.pod_on {
            frame_compiler::pod_record_bind_table(
                self.list_id,
                self.queue_id,
                BIND_CMP_SRV,
                param as u16,
                gpu_va,
            );
        }
        if !self.pod_only {
            // SAFETY: caller guarantees a live SRV address.
            unsafe { self.list.list.SetComputeRootShaderResourceView(param, gpu_va) };
        }
    }

    #[inline(always)]
    pub(crate) fn set_compute_root_uav(&self, param: u32, gpu_va: u64) {
        if self.pod_on {
            frame_compiler::pod_record_bind_table(
                self.list_id,
                self.queue_id,
                BIND_CMP_UAV,
                param as u16,
                gpu_va,
            );
        }
        if !self.pod_only {
            // SAFETY: caller guarantees a live UAV address.
            unsafe { self.list.list.SetComputeRootUnorderedAccessView(param, gpu_va) };
        }
    }

    #[inline(always)]
    pub(crate) fn set_graphics_root_srv(&self, param: u32, gpu_va: u64) {
        if self.pod_on {
            frame_compiler::pod_record_bind_table(
                self.list_id,
                self.queue_id,
                BIND_GFX_SRV,
                param as u16,
                gpu_va,
            );
        }
        if !self.pod_only {
            // SAFETY: caller guarantees a live graphics SRV address.
            unsafe { self.list.list.SetGraphicsRootShaderResourceView(param, gpu_va) };
        }
    }

    #[inline(always)]
    pub(crate) fn set_topology(&self, topology: D3D_PRIMITIVE_TOPOLOGY) {
        if self.pod_on {
            frame_compiler::pod_record_topology(self.list_id, self.queue_id, topology.0 as u32);
        }
        if !self.pod_only {
            // SAFETY: caller holds an open graphics list.
            unsafe { self.list.list.IASetPrimitiveTopology(topology) };
        }
    }

    #[inline(always)]
    pub(crate) fn dispatch(&self, x: u32, y: u32, z: u32) {
        if x == 0 || y == 0 || z == 0 {
            return;
        }
        if self.pod_on {
            frame_compiler::pod_record_dispatch(
                self.list_id,
                self.queue_id,
                DispatchOp {
                    pso_id: 0,
                    groups_x: x,
                    groups_y: y,
                    groups_z: z,
                    pass_id: 0,
                    flags: 0,
                },
            );
        }
        if !self.pod_only {
            // SAFETY: caller holds an open list with compute PSO/root state bound.
            unsafe { self.list.list.Dispatch(x, y, z) };
        }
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
        if self.pod_on {
            frame_compiler::pod_record_draw(
                self.list_id,
                self.queue_id,
                DrawOp {
                    pso_id: 0,
                    vertex_or_index_count: vertex_count,
                    instance_count,
                    first_vertex_or_index: start_vertex,
                    base_vertex: 0,
                    first_instance: start_instance,
                    pass_id: 0,
                    flags: 0,
                },
            );
        }
        if !self.pod_only {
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
        if self.pod_on {
            frame_compiler::pod_record_execute_indirect(
                self.list_id,
                self.queue_id,
                sig,
                max_count,
                arg_buf,
                arg_offset,
                None,
            );
        }
        if !self.pod_only {
            // SAFETY: caller guarantees live signature and argument buffer.
            unsafe {
                self.list.list.ExecuteIndirect(sig, max_count, arg_buf, arg_offset, None, 0);
            }
        }
    }

    #[inline(always)]
    pub(crate) fn global_barrier(&self, barrier: D3D12_GLOBAL_BARRIER) {
        if self.pod_on {
            frame_compiler::pod_record_enhanced_barriers(self.list_id, self.queue_id, &[barrier], &[]);
        }
        if !self.pod_only {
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
        if self.pod_on {
            frame_compiler::pod_record_enhanced_barriers(
                self.list_id,
                self.queue_id,
                &[],
                &[(res.clone(), sync_before, sync_after, acc_before, acc_after, 0, u64::MAX)],
            );
        }
        if !self.pod_only {
            crate::barriers::transition_buffer_enhanced7(
                &self.list.list7,
                res,
                sync_before,
                sync_after,
                acc_before,
                acc_after,
            );
        }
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
        if self.pod_on {
            frame_compiler::pod_record_copy_buffer_region(
                self.list_id,
                self.queue_id,
                dst,
                dst_off,
                src,
                src_off,
                len_bytes,
            );
        }
        if !self.pod_only {
            // SAFETY: caller guarantees live copy-compatible buffers and valid offsets.
            unsafe { self.list.list.CopyBufferRegion(dst, dst_off, src, src_off, len_bytes) };
        }
    }
}

#[cfg(test)]
#[inline(always)]
fn pod_only_active_with(fc_enabled: bool, skip_worker_com: bool, list_id: u64) -> bool {
    fc_enabled && skip_worker_com && !frame_compiler::is_list_fallback_fast(list_id)
}

/// Atomically marks `list_id` fallen back and replays its prior recorded
/// [`PodStream`] prefix onto `list` ONCE before returning so the caller can
/// safely emit the unsupported native COM op with full pipeline state fidelity.
///
/// Returns `true` if this call performed the first transition (replaying any
/// captured prefix, or transitioning an empty list with zero COM work), and
/// `false` if disabled, already fallen back/materialized (double-materialization
/// guard), already sealed, or prefix replay failed.
pub(crate) fn materialize_prefix_for_fallback(
    list_id: u64,
    queue_id: u32,
    list: &ID3D12GraphicsCommandList7,
    reason: FallbackReason,
) -> bool {
    if !frame_compiler::enabled() {
        return false;
    }
    if !skip_worker_com_enabled() {
        frame_compiler::mark_pod_fallback_reason(list_id, reason);
        return false;
    }
    let alloc_kind = if queue_id == crate::queues::COMPUTE as u32 {
        crate::allocators::COMPUTE
    } else {
        crate::allocators::DIRECT
    };
    materialize_prefix_inner(list_id, reason, |stream, mut res| {
        let needs_heaps = !res.rtv_snapshots.is_empty()
            || !res.dsv_snapshots.is_empty()
            || !res.uav_snapshots.is_empty();
        // SAFETY: live open command list queried for its owning D3D12 device.
        let mut device_opt: Option<ID3D12Device> = None;
        unsafe { list.GetDevice(&mut device_opt) }
            .map_err(|err| format!("GetDevice: {err}"))?;
        let device = device_opt.ok_or_else(|| "GetDevice returned null".to_string())?;
        if needs_heaps {
            pod_replay::materialize_descriptor_heaps(&device, &mut res)
                .map_err(|err| format!("materialize_descriptor_heaps: {err}"))?;
        }
        let res_arc = Arc::new(res);
        // Pin strong COM refs + materialized CPU descriptor heaps BEFORE replaying
        // so `ID3D12GraphicsCommandList7` borrows stay live until `clear_list_stream`.
        pod_replay::pin_materialized_resources(list_id, Arc::clone(&res_arc));
        let mut sink = D3d12ReplaySink::new_borrowed(device, alloc_kind, list.clone(), res_arc);
        let cfg = pod_replay::coalesce_run_config(1);
        let (_compiled, _elided, _emitted) =
            frame_compiler::compile_and_replay_streams_remapped(
                std::slice::from_ref(&stream),
                cfg,
                &IdentityRemapper,
                &mut sink,
            );
        sink.finish_borrowed()
            .map_err(|e| format!("borrowed replay failed at {:?} ({}): {}", e.stage, e.last_op, e.err))
    })
}

fn materialize_prefix_inner(
    list_id: u64,
    reason: FallbackReason,
    replay_fn: impl FnOnce(PodStream, PodReplayResources) -> Result<(), String>,
) -> bool {
    STATS_MAT_ATTEMPTS.fetch_add(1, Ordering::Relaxed);
    match frame_compiler::take_capture_for_materialization(list_id, reason) {
        MaterializeTake::AlreadyMaterialized | MaterializeTake::AlreadySealed => {
            STATS_MAT_DOUBLE_SKIPPED.fetch_add(1, Ordering::Relaxed);
            false
        }
        MaterializeTake::Prefix { stream: None, res: _ } => {
            STATS_MAT_EMPTY.fetch_add(1, Ordering::Relaxed);
            true
        }
        MaterializeTake::Prefix { stream: Some(stream), res } => {
            let op_count = u64::from(stream.op_count);
            if op_count == 0 {
                STATS_MAT_EMPTY.fetch_add(1, Ordering::Relaxed);
                return true;
            }
            match replay_fn(stream, res) {
                Ok(()) => {
                    STATS_MAT_REPLAYED.fetch_add(1, Ordering::Relaxed);
                    STATS_MAT_OPS.fetch_add(op_count, Ordering::Relaxed);
                    true
                }
                Err(msg) => {
                    STATS_MAT_ERRORS.fetch_add(1, Ordering::Relaxed);
                    tracing::warn!(
                        target: "larp_gpu::cmd_sink",
                        list_id,
                        reason = ?reason,
                        op_count,
                        error = %msg,
                        "cmd_sink: late-fallback prefix materialization failed"
                    );
                    false
                }
            }
        }
    }
}

/// Pure test hook exercising the exact production materialization & double-guard
/// state machine against a mock [`ReplaySink`] without requiring a live D3D12 device.
#[cfg(test)]
pub(crate) fn materialize_prefix_with_sink<S: crate::host::frame_compiler::ReplaySink>(
    list_id: u64,
    reason: FallbackReason,
    sink: &mut S,
) -> bool {
    materialize_prefix_inner(list_id, reason, |stream, _res| {
        let cfg = pod_replay::coalesce_run_config(1);
        let (_compiled, _elided, _emitted) =
            frame_compiler::compile_and_replay_streams_remapped(
                std::slice::from_ref(&stream),
                cfg,
                &IdentityRemapper,
                sink,
            );
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::frame_arena::{
        BindTableOp, CompiledBatch, CopyOp, DispatchOp, DrawOp, MarkerOp,
    };
    use crate::host::frame_compiler::{
        IndexBufferViewPod, ReplaySink, ScissorPod, StateBindOp, VertexBufferViewPod, ViewportPod,
    };

    #[derive(Default)]
    struct MockSink {
        events: Vec<String>,
    }

    impl ReplaySink for MockSink {
        fn begin_batch(&mut self, _batch: &CompiledBatch) {}
        fn set_pso(&mut self, pso_key: u64) { self.events.push(format!("pso:{pso_key}")); }
        fn set_gfx_root_signature(&mut self, root_key: u64) { self.events.push(format!("groot:{root_key}")); }
        fn set_cmp_root_signature(&mut self, root_key: u64) { self.events.push(format!("croot:{root_key}")); }
        fn set_descriptor_heaps(&mut self, vh: u64, sh: u64) { self.events.push(format!("heaps:{vh}:{sh}")); }
        fn set_topology(&mut self, t: u32) { self.events.push(format!("topo:{t}")); }
        fn set_render_targets(&mut self, _rts: &[u64], _dsv: u64) {}
        fn set_vertex_buffers(&mut self, _s: u16, _v: &[VertexBufferViewPod]) {}
        fn set_index_buffer(&mut self, _v: IndexBufferViewPod) {}
        fn set_viewports(&mut self, _v: &[ViewportPod]) {}
        fn set_scissors(&mut self, _s: &[ScissorPod]) {}
        fn bind_table(&mut self, _op: BindTableOp) {}
        fn set_root_const(&mut self, rp: u16, off: u16, w: &[u32]) {
            self.events.push(format!("rc:{rp}:{off}:{}", w.len()));
        }
        fn draw(&mut self, op: DrawOp, _flags: u8) {
            self.events.push(format!("draw:{}", op.vertex_or_index_count));
        }
        fn dispatch(&mut self, op: DispatchOp, _flags: u8) {
            self.events.push(format!("dispatch:{}", op.groups_x));
        }
        fn copy(&mut self, _op: CopyOp, _flags: u8) {}
        fn barrier(&mut self, _c: u32, _e: u32, _s: u32, _r: &[u8]) {}
        fn marker(&mut self, _op: MarkerOp, _n: &str) {}
        fn end_batch(&mut self, _batch: &CompiledBatch) {}
    }

    #[test]
    fn pod_only_active_respects_enabled_skip_toggle_and_fallback() {
        let _stats_guard = frame_compiler::TEST_POD_STATS_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let list_id = 0x51A0_0001u64;
        frame_compiler::clear_list_stream_for_test(list_id);
        assert!(!parse_skip_worker_com(Some("0")));
        assert!(!parse_skip_worker_com(Some("false")));
        assert!(!parse_skip_worker_com(Some("off")));
        assert!(parse_skip_worker_com(Some("1")));
        assert!(parse_skip_worker_com(None));
        assert!(!pod_only_active_with(false, true, list_id));
        assert!(!pod_only_active_with(true, false, list_id));
        assert!(pod_only_active_with(true, true, list_id));

        let mut sink = MockSink::default();
        assert!(materialize_prefix_with_sink(list_id, FallbackReason::Other, &mut sink));
        assert!(sink.events.is_empty());
        assert!(!pod_only_active_with(true, true, list_id));

        frame_compiler::clear_list_stream_for_test(list_id);
        assert!(pod_only_active_with(true, true, list_id));
    }

    #[test]
    fn materialize_prefix_replays_recorded_ops_and_guards_double_materialize() {
        let _stats_guard = frame_compiler::TEST_POD_STATS_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let list_id = 0x51A0_0002u64;
        frame_compiler::clear_list_stream_for_test(list_id);
        let before = stats();

        frame_compiler::record_test_prefix_ops(
            list_id,
            0,
            &[
                StateBindOp::Topology(4),
                StateBindOp::StencilRef(7),
            ],
            &[DrawOp {
                pso_id: 0,
                vertex_or_index_count: 36,
                instance_count: 1,
                first_vertex_or_index: 0,
                base_vertex: 0,
                first_instance: 0,
                pass_id: 0,
                flags: 0,
            }],
        );
        assert!(pod_only_active_with(true, true, list_id));

        let mut sink = MockSink::default();
        assert!(materialize_prefix_with_sink(
            list_id,
            FallbackReason::Indirect,
            &mut sink,
        ));
        assert_eq!(sink.events, vec!["topo:4", "draw:36"]);
        assert!(!pod_only_active_with(true, true, list_id));

        // Second call MUST NOT replay the prefix again (double-materialization guard).
        let mut sink2 = MockSink::default();
        assert!(!materialize_prefix_with_sink(
            list_id,
            FallbackReason::Other,
            &mut sink2,
        ));
        assert!(sink2.events.is_empty());
        assert!(frame_compiler::take_list_stream_for_test(list_id).is_none());

        let after = stats();
        assert!(after.mat_replayed >= before.mat_replayed + 1);
        assert!(after.mat_ops >= before.mat_ops + 3);
        assert!(after.mat_double_skipped >= before.mat_double_skipped + 1);

        frame_compiler::clear_list_stream_for_test(list_id);
    }

    #[test]
    fn materialize_prefix_after_early_fallback_is_noop() {
        let _stats_guard = frame_compiler::TEST_POD_STATS_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let list_id = 0x51A0_0003u64;
        frame_compiler::clear_list_stream_for_test(list_id);
        frame_compiler::record_test_prefix_ops(
            list_id,
            0,
            &[StateBindOp::Topology(4)],
            &[],
        );
        frame_compiler::mark_pod_fallback_for_test(list_id, FallbackReason::RtvDsv);

        let mut sink = MockSink::default();
        assert!(!materialize_prefix_with_sink(
            list_id,
            FallbackReason::Other,
            &mut sink,
        ));
        assert!(sink.events.is_empty());
        frame_compiler::clear_list_stream_for_test(list_id);
    }

    #[test]
    fn list_recorder_mode_transition_matches_fallback_and_unrecorded_barriers() {
        let _stats_guard = frame_compiler::TEST_POD_STATS_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let list_id = 0x51A0_0004u64;
        frame_compiler::clear_list_stream_for_test(list_id);

        assert_eq!(
            resolve_list_recorder_mode(false, false, false, list_id),
            (false, false, false)
        );
        assert_eq!(
            resolve_list_recorder_mode(true, true, false, list_id),
            (true, true, false)
        );
        assert_eq!(
            resolve_list_recorder_mode(true, false, false, list_id),
            (true, false, false)
        );
        // Unrecorded barriers force native fallback and request materialization iff PodOnly.
        assert_eq!(
            resolve_list_recorder_mode(true, true, true, list_id),
            (false, false, true)
        );
        assert_eq!(
            resolve_list_recorder_mode(true, false, true, list_id),
            (false, false, false)
        );
        // After a fallback transition (e.g. inside `bind_cs_stage` or `compute_uav_sync`),
        // `refresh()` disables POD recording so subsequent ops hit the materialized native list.
        frame_compiler::mark_pod_fallback_for_test(list_id, FallbackReason::TexBarrier);
        assert_eq!(
            resolve_list_recorder_mode(true, true, false, list_id),
            (false, false, false)
        );
        frame_compiler::clear_list_stream_for_test(list_id);
    }
}
