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

use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12GraphicsCommandList7};

use super::frame_arena::PodStream;
use super::frame_compiler::{
    self, IdentityRemapper, MaterializeTake, ReplaySink,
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
pub(crate) fn materialize_prefix_with_sink<S: ReplaySink>(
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
        IndexBufferViewPod, ScissorPod, StateBindOp, VertexBufferViewPod, ViewportPod,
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
}
