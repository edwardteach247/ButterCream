//! `V6-E1` Zero-Mutex POD Frame Compiler (`LARP_POD_FRAME_COMPILER=0|1`, default `0`).
//!
//! Coalesces contiguous same-queue logical command lists into minimal physical
//! `ID3D12GraphicsCommandList` / `ExecuteCommandLists` batches (targeting `8-16`
//! batches per frame across hard queue, RT, `QueueJob`, fence, present, and
//! [`frame_arena::SYNC_EXEC_SPLIT`] boundaries), while tracking live physical
//! D3D12 pipeline state across merged title lists to elide redundant state binds.
//!
//! Recording path is zero-mutex per worker: [`PodCommandListRecorder`] writes
//! compact `#[repr(C)]` opcodes directly into the calling thread's 3-ring
//! [`frame_arena::FrameEpochArena`] [`PodStream`], recycled in `O(1)` when
//! `Host::bury` observes GPU fence completion.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::time::Instant;

use super::frame_arena::{
    self, BatchSplitReason, BindTableOp, CompiledBatch, CompiledFrame, CopyOp, DispatchOp, DrawOp,
    FrameCompiler, FrameCompilerConfig, MarkerOp, OpcodeKind, Pod, PodStream, PodStreamWriter,
    SYNC_EXEC_SPLIT, SyncBoundaryOp,
};

// ---------------------------------------------------------------------------
// Feature gate (`LARP_POD_FRAME_COMPILER=0|1`, default `0`)
// ---------------------------------------------------------------------------

static POD_FRAME_COMPILER_CACHE: AtomicU8 = AtomicU8::new(0);

fn parse_enabled_flag(raw: Option<&str>) -> bool {
    matches!(
        raw.map(str::trim),
        Some(v)
            if v == "1"
                || v.eq_ignore_ascii_case("true")
                || v.eq_ignore_ascii_case("on")
                || v.eq_ignore_ascii_case("yes")
    )
}

/// Feature gate `LARP_POD_FRAME_COMPILER=0|1` (default `0` for clean Tier 1 A/B,
/// D3D12 Debug Layer, and `visual-guard` verification).
#[inline(always)]
pub(crate) fn enabled() -> bool {
    match POD_FRAME_COMPILER_CACHE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(),
    }
}

#[cold]
#[inline(never)]
fn init_enabled() -> bool {
    let raw = std::env::var("LARP_POD_FRAME_COMPILER").ok();
    let on = parse_enabled_flag(raw.as_deref());
    POD_FRAME_COMPILER_CACHE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    tracing::info!(
        on,
        "frame_compiler: zero-mutex POD FrameCompiler (LARP_POD_FRAME_COMPILER)"
    );
    on
}

/// Advances the per-worker 3-ring `FrameEpochArena` GPU fence watermark and
/// reclaims pooled physical command-list batches in [`super::pod_replay`] when
/// `LARP_POD_FRAME_COMPILER=1`.
#[inline(always)]
pub(crate) fn on_fence_land(completed_fence: u64) {
    if POD_FRAME_COMPILER_CACHE.load(Ordering::Relaxed) == 2 {
        frame_arena::advance_completed_fence(completed_fence);
        let _ = super::pod_replay::on_fence_land(completed_fence);
    }
}

// ---------------------------------------------------------------------------
// Lock-free telemetry & 5-second periodic log
// ---------------------------------------------------------------------------

const LOG_INTERVAL_MS: u64 = 5_000;

static STATS_SUBMISSIONS: AtomicU64 = AtomicU64::new(0);
static STATS_LOGICAL_LISTS: AtomicU64 = AtomicU64::new(0);
static STATS_PHYSICAL_LISTS: AtomicU64 = AtomicU64::new(0);
static STATS_COALESCED_LISTS: AtomicU64 = AtomicU64::new(0);
static STATS_EXECUTE_CALLS: AtomicU64 = AtomicU64::new(0);
static STATS_SYNC_EXEC_SPLITS: AtomicU64 = AtomicU64::new(0);
static STATS_POD_OPCODES: AtomicU64 = AtomicU64::new(0);
static STATS_POD_BATCHES: AtomicU64 = AtomicU64::new(0);
static STATS_STATE_ELIDED: AtomicU64 = AtomicU64::new(0);
static STATS_STATE_EMITTED: AtomicU64 = AtomicU64::new(0);
static STATS_STREAMS_SEALED: AtomicU64 = AtomicU64::new(0);

static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
static LAST_LOG_MS: AtomicU64 = AtomicU64::new(0);
static LAST_LOG_FRAME: AtomicU64 = AtomicU64::new(0);
static PREV_LOG_LOGICAL: AtomicU64 = AtomicU64::new(0);
static PREV_LOG_PHYSICAL: AtomicU64 = AtomicU64::new(0);
static PREV_LOG_COALESCED: AtomicU64 = AtomicU64::new(0);
static PREV_LOG_EXEC: AtomicU64 = AtomicU64::new(0);
static PREV_LOG_ELIDED: AtomicU64 = AtomicU64::new(0);
static PREV_LOG_OPCODES: AtomicU64 = AtomicU64::new(0);

/// Snapshot of lock-free [`frame_compiler`] counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct FrameCompilerStats {
    pub(crate) submissions: u64,
    pub(crate) logical_lists: u64,
    pub(crate) physical_lists: u64,
    pub(crate) coalesced_lists: u64,
    pub(crate) execute_calls: u64,
    pub(crate) sync_exec_splits: u64,
    pub(crate) pod_opcodes_recorded: u64,
    pub(crate) pod_batches_compiled: u64,
    pub(crate) state_binds_elided: u64,
    pub(crate) state_binds_emitted: u64,
    pub(crate) streams_sealed: u64,
}

pub(crate) fn frame_compiler_stats() -> FrameCompilerStats {
    FrameCompilerStats {
        submissions: STATS_SUBMISSIONS.load(Ordering::Relaxed),
        logical_lists: STATS_LOGICAL_LISTS.load(Ordering::Relaxed),
        physical_lists: STATS_PHYSICAL_LISTS.load(Ordering::Relaxed),
        coalesced_lists: STATS_COALESCED_LISTS.load(Ordering::Relaxed),
        execute_calls: STATS_EXECUTE_CALLS.load(Ordering::Relaxed),
        sync_exec_splits: STATS_SYNC_EXEC_SPLITS.load(Ordering::Relaxed),
        pod_opcodes_recorded: STATS_POD_OPCODES.load(Ordering::Relaxed),
        pod_batches_compiled: STATS_POD_BATCHES.load(Ordering::Relaxed),
        state_binds_elided: STATS_STATE_ELIDED.load(Ordering::Relaxed),
        state_binds_emitted: STATS_STATE_EMITTED.load(Ordering::Relaxed),
        streams_sealed: STATS_STREAMS_SEALED.load(Ordering::Relaxed),
    }
}

#[inline]
pub(crate) fn record_submit_telemetry(
    logical_lists: u64,
    physical_lists: u64,
    coalesced_lists: u64,
    execute_calls: u64,
    sync_exec_splits: u64,
    pod_opcodes: u64,
    pod_batches: u64,
) {
    STATS_SUBMISSIONS.fetch_add(1, Ordering::Relaxed);
    STATS_LOGICAL_LISTS.fetch_add(logical_lists, Ordering::Relaxed);
    STATS_PHYSICAL_LISTS.fetch_add(physical_lists, Ordering::Relaxed);
    STATS_COALESCED_LISTS.fetch_add(coalesced_lists, Ordering::Relaxed);
    STATS_EXECUTE_CALLS.fetch_add(execute_calls, Ordering::Relaxed);
    STATS_SYNC_EXEC_SPLITS.fetch_add(sync_exec_splits, Ordering::Relaxed);
    if pod_opcodes > 0 {
        STATS_POD_OPCODES.fetch_add(pod_opcodes, Ordering::Relaxed);
    }
    if pod_batches > 0 {
        STATS_POD_BATCHES.fetch_add(pod_batches, Ordering::Relaxed);
    }
}

/// Zero-cost-when-OFF POD recording event accepted by [`pod_record_hook`] so
/// `draw.rs` can stream draw/state/dispatch/copy ops into the calling worker's
/// 3-ring `FrameEpochArena` without touching `HostList` size or taking any lock.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy)]
pub(crate) enum PodRecordEvent<'a> {
    State(StateBindOp<'a>),
    RootConstants {
        root_param: u16,
        dest_offset: u16,
        stage_mask: u32,
        words: &'a [u32],
    },
    Draw {
        op: DrawOp,
        extra_flags: u8,
    },
    Dispatch {
        op: DispatchOp,
        extra_flags: u8,
    },
    Copy {
        op: CopyOp,
        extra_flags: u8,
    },
    SyncSplit {
        fence_value: u64,
    },
}

thread_local! {
    static TLS_LIST_STREAMS: std::cell::RefCell<std::collections::HashMap<u64, PodCommandListRecorder>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

/// Zero-mutex hook for `draw.rs` to push POD draw/state/dispatch ops into the
/// calling thread's `FrameEpochArena`-backed stream. Costs one relaxed atomic
/// load when `LARP_POD_FRAME_COMPILER=0`.
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn pod_record_hook(list_id: u64, queue_id: u32, event: PodRecordEvent<'_>) {
    if !enabled() {
        return;
    }
    pod_record_hook_slow(list_id, queue_id, event);
}

#[cold]
#[inline(never)]
fn pod_record_hook_slow(list_id: u64, queue_id: u32, event: PodRecordEvent<'_>) {
    TLS_LIST_STREAMS.with(|cell| {
        let mut map = cell.borrow_mut();
        let rec = map
            .entry(list_id)
            .or_insert_with(|| PodCommandListRecorder::begin(0, queue_id, list_id));
        match event {
            PodRecordEvent::State(s) => rec.record_state(s),
            PodRecordEvent::RootConstants { root_param, dest_offset, stage_mask, words } => {
                rec.write_root_constants(root_param, dest_offset, stage_mask, words);
            }
            PodRecordEvent::Draw { op, extra_flags } => rec.draw(op, extra_flags),
            PodRecordEvent::Dispatch { op, extra_flags } => rec.dispatch(op, extra_flags),
            PodRecordEvent::Copy { op, extra_flags } => rec.copy(op, extra_flags),
            PodRecordEvent::SyncSplit { fence_value } => rec.sync_exec_split(fence_value, queue_id),
        }
    });
}

/// Takes the calling thread's recorded [`PodStream`] for `list_id` (if any) so
/// `Host::submit` can compile and replay it via `pod_replay::replay_pod_streams_to_d3d12`.
#[inline(always)]
pub(crate) fn take_recorded_stream(list_id: u64) -> Option<PodStream> {
    if POD_FRAME_COMPILER_CACHE.load(Ordering::Relaxed) != 2 {
        return None;
    }
    TLS_LIST_STREAMS.with(|cell| cell.borrow_mut().remove(&list_id).map(PodCommandListRecorder::finish))
}

/// Publishes state-elision and replay opcode counts from `pod_replay`.
#[inline]
pub(crate) fn record_replay_stats(elided: u64, emitted: u64, opcodes: u64, batches: u64) {
    if elided > 0 {
        STATS_STATE_ELIDED.fetch_add(elided, Ordering::Relaxed);
    }
    if emitted > 0 {
        STATS_STATE_EMITTED.fetch_add(emitted, Ordering::Relaxed);
    }
    if opcodes > 0 {
        STATS_POD_OPCODES.fetch_add(opcodes, Ordering::Relaxed);
    }
    if batches > 0 {
        STATS_POD_BATCHES.fetch_add(batches, Ordering::Relaxed);
    }
}

/// Logs a compact one-line per-frame summary every 5 seconds while enabled.
pub(crate) fn maybe_log_stats() {
    if !enabled() {
        return;
    }
    let now_ms = EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64;
    let prev = LAST_LOG_MS.load(Ordering::Relaxed);
    if now_ms.saturating_sub(prev) < LOG_INTERVAL_MS {
        return;
    }
    if LAST_LOG_MS
        .compare_exchange(prev, now_ms, Ordering::Relaxed, Ordering::Relaxed)
        .is_ok()
    {
        let s = frame_compiler_stats();
        let pool = super::pod_replay::pool_stats();
        let cur_frame = crate::frame::current();
        let prev_frame = LAST_LOG_FRAME.swap(cur_frame, Ordering::Relaxed);
        let frames = cur_frame.saturating_sub(prev_frame).max(1) as f64;
        let d_logical = s.logical_lists.saturating_sub(PREV_LOG_LOGICAL.swap(s.logical_lists, Ordering::Relaxed));
        let d_physical = s.physical_lists.saturating_sub(PREV_LOG_PHYSICAL.swap(s.physical_lists, Ordering::Relaxed));
        let d_coalesced = s.coalesced_lists.saturating_sub(PREV_LOG_COALESCED.swap(s.coalesced_lists, Ordering::Relaxed));
        let d_exec = s.execute_calls.saturating_sub(PREV_LOG_EXEC.swap(s.execute_calls, Ordering::Relaxed));
        let d_elided = s.state_binds_elided.saturating_sub(PREV_LOG_ELIDED.swap(s.state_binds_elided, Ordering::Relaxed));
        let d_opcodes = s.pod_opcodes_recorded.saturating_sub(PREV_LOG_OPCODES.swap(s.pod_opcodes_recorded, Ordering::Relaxed));
        let ratio = if s.physical_lists > 0 {
            s.logical_lists as f64 / s.physical_lists as f64
        } else {
            1.0
        };
        tracing::info!(
            target: "larp_gpu::frame_compiler",
            logical_per_f = format_args!("{:.1}", d_logical as f64 / frames),
            physical_per_f = format_args!("{:.1}", d_physical as f64 / frames),
            coalesced_per_f = format_args!("{:.1}", d_coalesced as f64 / frames),
            execute_calls_per_f = format_args!("{:.1}", d_exec as f64 / frames),
            state_elided_per_f = format_args!("{:.1}", d_elided as f64 / frames),
            pod_opcodes_per_f = format_args!("{:.1}", d_opcodes as f64 / frames),
            coalesce_ratio = format_args!("{ratio:.2}x"),
            submissions = s.submissions,
            sync_exec_splits = s.sync_exec_splits,
            streams_sealed = s.streams_sealed,
            pool_created = pool.created,
            pool_reused = pool.reused,
            pool_reclaimed = pool.reclaimed,
            pool_in_flight = pool.in_flight,
            "frame_compiler: logical_lists/f physical_lists/f coalesced/f execute_calls/f state_elided/f pod_opcodes/f"
        );
    }
}

// ---------------------------------------------------------------------------
// POD State-Bind Opcodes (encoded inside `BindTableOp::heap_kind`)
// ---------------------------------------------------------------------------

pub(crate) const STATE_PSO: u16 = 0x10;
pub(crate) const STATE_GFX_ROOT: u16 = 0x11;
pub(crate) const STATE_CMP_ROOT: u16 = 0x12;
pub(crate) const STATE_DESC_HEAPS: u16 = 0x13;
pub(crate) const STATE_TOPOLOGY: u16 = 0x14;
pub(crate) const STATE_RTS_DSV: u16 = 0x15;
pub(crate) const STATE_VERTEX_BUFFERS: u16 = 0x16;
pub(crate) const STATE_INDEX_BUFFER: u16 = 0x17;
pub(crate) const STATE_VIEWPORTS: u16 = 0x18;
pub(crate) const STATE_SCISSORS: u16 = 0x19;

pub(crate) const MAX_RENDER_TARGETS: usize = 8;
pub(crate) const MAX_VERTEX_SLOTS: usize = 16;

/// POD representation of `D3D12_VERTEX_BUFFER_VIEW`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct VertexBufferViewPod {
    pub(crate) gpu_va: u64,
    pub(crate) size_bytes: u32,
    pub(crate) stride_bytes: u32,
}

/// POD representation of `D3D12_INDEX_BUFFER_VIEW`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct IndexBufferViewPod {
    pub(crate) gpu_va: u64,
    pub(crate) size_bytes: u32,
    pub(crate) format: u32,
}

/// POD representation of `D3D12_VIEWPORT`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct ViewportPod {
    pub(crate) top_left_x: f32,
    pub(crate) top_left_y: f32,
    pub(crate) width: f32,
    pub(crate) height: f32,
    pub(crate) min_depth: f32,
    pub(crate) max_depth: f32,
}

/// POD representation of `D3D12_RECT`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct ScissorPod {
    pub(crate) left: i32,
    pub(crate) top: i32,
    pub(crate) right: i32,
    pub(crate) bottom: i32,
}

/// High-level state bind opcode accepted by `HostList::record_pod_state` and
/// [`PodCommandListRecorder::record_state`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(dead_code)]
pub(crate) enum StateBindOp<'a> {
    Pso(u64),
    GraphicsRootSignature(u64),
    ComputeRootSignature(u64),
    DescriptorHeaps { view_heap: u64, sampler_heap: u64 },
    Topology(u32),
    RenderTargets { rts: &'a [u64], dsv: u64 },
    VertexBuffers { start_slot: u16, views: &'a [VertexBufferViewPod] },
    IndexBuffer(IndexBufferViewPod),
    Viewports(&'a [ViewportPod]),
    Scissors(&'a [ScissorPod]),
}

unsafe impl Pod for VertexBufferViewPod {}
unsafe impl Pod for IndexBufferViewPod {}
unsafe impl Pod for ViewportPod {}
unsafe impl Pod for ScissorPod {}

// ---------------------------------------------------------------------------
// Live Physical D3D12 Pipeline State Tracker (Cross-List Elision)
// ---------------------------------------------------------------------------

/// Tracks live D3D12 pipeline state across coalesced title lists inside a
/// single physical `ID3D12GraphicsCommandList`, eliding redundant binds.
#[derive(Debug, Clone)]
pub(crate) struct PhysicalPipelineState {
    pub(crate) last_pso: u64,
    pub(crate) last_gfx_root: u64,
    pub(crate) last_cmp_root: u64,
    pub(crate) last_view_heap: u64,
    pub(crate) last_samp_heap: u64,
    pub(crate) last_topology: u32,
    pub(crate) last_rts: [u64; MAX_RENDER_TARGETS],
    pub(crate) last_rt_count: u8,
    pub(crate) last_dsv: u64,
    pub(crate) rts_valid: bool,
    pub(crate) last_ib: Option<IndexBufferViewPod>,
    pub(crate) last_vbs: [Option<VertexBufferViewPod>; MAX_VERTEX_SLOTS],
    pub(crate) elided: u64,
    pub(crate) emitted: u64,
}

impl Default for PhysicalPipelineState {
    fn default() -> Self {
        Self::new()
    }
}

impl PhysicalPipelineState {
    pub(crate) const fn new() -> Self {
        Self {
            last_pso: 0,
            last_gfx_root: 0,
            last_cmp_root: 0,
            last_view_heap: 0,
            last_samp_heap: 0,
            last_topology: u32::MAX,
            last_rts: [0; MAX_RENDER_TARGETS],
            last_rt_count: 0,
            last_dsv: 0,
            rts_valid: false,
            last_ib: None,
            last_vbs: [None; MAX_VERTEX_SLOTS],
            elided: 0,
            emitted: 0,
        }
    }

    /// Resets cached state at physical command-list boundaries.
    pub(crate) fn reset(&mut self) {
        self.last_pso = 0;
        self.last_gfx_root = 0;
        self.last_cmp_root = 0;
        self.last_view_heap = 0;
        self.last_samp_heap = 0;
        self.last_topology = u32::MAX;
        self.last_rts = [0; MAX_RENDER_TARGETS];
        self.last_rt_count = 0;
        self.last_dsv = 0;
        self.rts_valid = false;
        self.last_ib = None;
        self.last_vbs = [None; MAX_VERTEX_SLOTS];
    }

    #[inline]
    pub(crate) fn should_bind_pso(&mut self, pso: u64) -> bool {
        if pso != 0 && self.last_pso == pso {
            self.elided += 1;
            return false;
        }
        self.last_pso = pso;
        self.emitted += 1;
        true
    }

    #[inline]
    pub(crate) fn should_bind_gfx_root(&mut self, root: u64) -> bool {
        if root != 0 && self.last_gfx_root == root {
            self.elided += 1;
            return false;
        }
        self.last_gfx_root = root;
        self.emitted += 1;
        true
    }

    #[inline]
    pub(crate) fn should_bind_cmp_root(&mut self, root: u64) -> bool {
        if root != 0 && self.last_cmp_root == root {
            self.elided += 1;
            return false;
        }
        self.last_cmp_root = root;
        self.emitted += 1;
        true
    }

    #[inline]
    pub(crate) fn should_bind_heaps(&mut self, view_heap: u64, samp_heap: u64) -> bool {
        if (view_heap != 0 || samp_heap != 0)
            && self.last_view_heap == view_heap
            && self.last_samp_heap == samp_heap
        {
            self.elided += 1;
            return false;
        }
        self.last_view_heap = view_heap;
        self.last_samp_heap = samp_heap;
        self.emitted += 1;
        true
    }

    #[inline]
    pub(crate) fn should_bind_topology(&mut self, topology: u32) -> bool {
        if self.last_topology == topology {
            self.elided += 1;
            return false;
        }
        self.last_topology = topology;
        self.emitted += 1;
        true
    }

    #[inline]
    pub(crate) fn should_bind_rts_dsv(&mut self, rts: &[u64], dsv: u64) -> bool {
        let count = rts.len().min(MAX_RENDER_TARGETS);
        if self.rts_valid
            && self.last_rt_count as usize == count
            && self.last_dsv == dsv
            && self.last_rts[..count] == rts[..count]
        {
            self.elided += 1;
            return false;
        }
        self.last_rts = [0; MAX_RENDER_TARGETS];
        self.last_rts[..count].copy_from_slice(&rts[..count]);
        self.last_rt_count = count as u8;
        self.last_dsv = dsv;
        self.rts_valid = true;
        self.emitted += 1;
        true
    }

    #[inline]
    pub(crate) fn should_bind_ib(&mut self, ib: IndexBufferViewPod) -> bool {
        if self.last_ib == Some(ib) {
            self.elided += 1;
            return false;
        }
        self.last_ib = Some(ib);
        self.emitted += 1;
        true
    }

    #[inline]
    pub(crate) fn should_bind_vbs(&mut self, start_slot: usize, views: &[VertexBufferViewPod]) -> bool {
        if views.is_empty() || start_slot + views.len() > MAX_VERTEX_SLOTS {
            self.emitted += 1;
            return true;
        }
        let same = views
            .iter()
            .enumerate()
            .all(|(i, v)| self.last_vbs[start_slot + i] == Some(*v));
        if same {
            self.elided += 1;
            return false;
        }
        for (i, &v) in views.iter().enumerate() {
            self.last_vbs[start_slot + i] = Some(v);
        }
        self.emitted += 1;
        true
    }

    /// Publishes accumulated local bind counts into global lock-free atomics.
    #[inline]
    pub(crate) fn flush_counters(&mut self) {
        if self.elided > 0 {
            STATS_STATE_ELIDED.fetch_add(self.elided, Ordering::Relaxed);
            self.elided = 0;
        }
        if self.emitted > 0 {
            STATS_STATE_EMITTED.fetch_add(self.emitted, Ordering::Relaxed);
            self.emitted = 0;
        }
    }
}

// ---------------------------------------------------------------------------
// Zero-Mutex Per-Worker POD Recorder (`draw.rs` follow-up wiring API)
// ---------------------------------------------------------------------------

#[inline]
fn pod_slice_bytes<T: Pod>(src: &[T]) -> &[u8] {
    if src.is_empty() {
        &[]
    } else {
        // SAFETY: `T: Pod` is `Copy + 'static` and all caller types here are
        // densely packed `#[repr(C)]` structs with zero uninitialized padding.
        unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), std::mem::size_of_val(src)) }
    }
}

/// Zero-mutex per-worker recorder writing logical command-list state, barrier,
/// draw, dispatch, copy, and sync-split opcodes into a 3-ring
/// [`frame_arena::FrameEpochArena`]-backed [`PodStream`].
pub(crate) struct PodCommandListRecorder {
    stream: PodStream,
}

#[allow(dead_code)]
impl PodCommandListRecorder {
    /// Checks out a warm [`PodStream`] from the calling thread's 3-ring arena
    /// (zero mutexes on the recording path).
    #[inline]
    pub(crate) fn begin(worker_id: u32, queue_id: u32, list_id: u64) -> Self {
        Self {
            stream: frame_arena::checkout_worker_stream(worker_id, queue_id, list_id),
        }
    }

    #[inline]
    pub(crate) fn queue_id(&self) -> u32 {
        self.stream.queue_id
    }

    #[inline]
    pub(crate) fn op_count(&self) -> u32 {
        self.stream.op_count
    }

    #[inline]
    pub(crate) fn record_state(&mut self, state: StateBindOp<'_>) {
        match state {
            StateBindOp::Pso(pso) => self.set_pso(pso),
            StateBindOp::GraphicsRootSignature(root) => self.set_gfx_root_signature(root),
            StateBindOp::ComputeRootSignature(root) => self.set_cmp_root_signature(root),
            StateBindOp::DescriptorHeaps { view_heap, sampler_heap } => {
                self.set_descriptor_heaps(view_heap, sampler_heap)
            }
            StateBindOp::Topology(topo) => self.set_topology(topo),
            StateBindOp::RenderTargets { rts, dsv } => self.set_render_targets(rts, dsv),
            StateBindOp::VertexBuffers { start_slot, views } => {
                self.set_vertex_buffers(start_slot, views)
            }
            StateBindOp::IndexBuffer(ib) => self.set_index_buffer(ib),
            StateBindOp::Viewports(vps) => self.set_viewports(vps),
            StateBindOp::Scissors(rects) => self.set_scissors(rects),
        }
    }

    #[inline]
    pub(crate) fn set_pso(&mut self, pso_key: u64) {
        PodStreamWriter::new(&mut self.stream).write_bind_table(
            BindTableOp {
                gpu_handle: pso_key,
                root_param: 0,
                heap_kind: STATE_PSO,
                word_count: 0,
                stage_mask: 0,
                flags: 0,
            },
            0,
            &[],
        );
    }

    #[inline]
    pub(crate) fn set_gfx_root_signature(&mut self, root_key: u64) {
        PodStreamWriter::new(&mut self.stream).write_bind_table(
            BindTableOp {
                gpu_handle: root_key,
                root_param: 0,
                heap_kind: STATE_GFX_ROOT,
                word_count: 0,
                stage_mask: 0,
                flags: 0,
            },
            0,
            &[],
        );
    }

    #[inline]
    pub(crate) fn set_cmp_root_signature(&mut self, root_key: u64) {
        PodStreamWriter::new(&mut self.stream).write_bind_table(
            BindTableOp {
                gpu_handle: root_key,
                root_param: 0,
                heap_kind: STATE_CMP_ROOT,
                word_count: 0,
                stage_mask: 0,
                flags: 0,
            },
            0,
            &[],
        );
    }

    #[inline]
    pub(crate) fn set_descriptor_heaps(&mut self, view_heap: u64, sampler_heap: u64) {
        let pair = [view_heap, sampler_heap];
        PodStreamWriter::new(&mut self.stream).write_bind_table(
            BindTableOp {
                gpu_handle: view_heap,
                root_param: 0,
                heap_kind: STATE_DESC_HEAPS,
                word_count: 2,
                stage_mask: 0,
                flags: 0,
            },
            0,
            pod_slice_bytes(&pair),
        );
    }

    #[inline]
    pub(crate) fn set_topology(&mut self, topology: u32) {
        PodStreamWriter::new(&mut self.stream).write_bind_table(
            BindTableOp {
                gpu_handle: topology as u64,
                root_param: 0,
                heap_kind: STATE_TOPOLOGY,
                word_count: 0,
                stage_mask: 0,
                flags: 0,
            },
            0,
            &[],
        );
    }

    #[inline]
    pub(crate) fn set_render_targets(&mut self, rts: &[u64], dsv: u64) {
        let count = rts.len().min(MAX_RENDER_TARGETS);
        let mut buf = [0u64; 2 + MAX_RENDER_TARGETS];
        buf[0] = count as u64;
        buf[1] = dsv;
        buf[2..2 + count].copy_from_slice(&rts[..count]);
        PodStreamWriter::new(&mut self.stream).write_bind_table(
            BindTableOp {
                gpu_handle: dsv,
                root_param: count as u16,
                heap_kind: STATE_RTS_DSV,
                word_count: (2 + count) as u32,
                stage_mask: 0,
                flags: 0,
            },
            0,
            pod_slice_bytes(&buf[..2 + count]),
        );
    }

    #[inline]
    pub(crate) fn set_vertex_buffers(&mut self, start_slot: u16, views: &[VertexBufferViewPod]) {
        PodStreamWriter::new(&mut self.stream).write_bind_table(
            BindTableOp {
                gpu_handle: 0,
                root_param: start_slot,
                heap_kind: STATE_VERTEX_BUFFERS,
                word_count: views.len() as u32,
                stage_mask: 0,
                flags: 0,
            },
            0,
            pod_slice_bytes(views),
        );
    }

    #[inline]
    pub(crate) fn set_index_buffer(&mut self, view: IndexBufferViewPod) {
        PodStreamWriter::new(&mut self.stream).write_bind_table(
            BindTableOp {
                gpu_handle: view.gpu_va,
                root_param: 0,
                heap_kind: STATE_INDEX_BUFFER,
                word_count: 1,
                stage_mask: 0,
                flags: 0,
            },
            0,
            pod_slice_bytes(std::slice::from_ref(&view)),
        );
    }

    #[inline]
    pub(crate) fn set_viewports(&mut self, viewports: &[ViewportPod]) {
        PodStreamWriter::new(&mut self.stream).write_bind_table(
            BindTableOp {
                gpu_handle: 0,
                root_param: 0,
                heap_kind: STATE_VIEWPORTS,
                word_count: viewports.len() as u32,
                stage_mask: 0,
                flags: 0,
            },
            0,
            pod_slice_bytes(viewports),
        );
    }

    #[inline]
    pub(crate) fn set_scissors(&mut self, scissors: &[ScissorPod]) {
        PodStreamWriter::new(&mut self.stream).write_bind_table(
            BindTableOp {
                gpu_handle: 0,
                root_param: 0,
                heap_kind: STATE_SCISSORS,
                word_count: scissors.len() as u32,
                stage_mask: 0,
                flags: 0,
            },
            0,
            pod_slice_bytes(scissors),
        );
    }

    #[inline]
    pub(crate) fn write_root_constants(
        &mut self,
        root_param: u16,
        dest_offset: u16,
        stage_mask: u32,
        words: &[u32],
    ) {
        PodStreamWriter::new(&mut self.stream)
            .write_root_const(root_param, dest_offset, stage_mask, 0, 0, words);
    }

    #[inline]
    pub(crate) fn draw(&mut self, op: DrawOp, extra_flags: u8) {
        PodStreamWriter::new(&mut self.stream).write_draw(op, extra_flags, &[]);
    }

    #[inline]
    pub(crate) fn dispatch(&mut self, op: DispatchOp, extra_flags: u8) {
        PodStreamWriter::new(&mut self.stream).write_dispatch(op, extra_flags, &[]);
    }

    #[inline]
    pub(crate) fn copy(&mut self, op: CopyOp, extra_flags: u8) {
        PodStreamWriter::new(&mut self.stream).write_copy(op, extra_flags, &[]);
    }

    #[inline]
    pub(crate) fn barrier_pod<T: Pod>(&mut self, sync_scope: u32, flags: u32, barriers: &[T]) {
        PodStreamWriter::new(&mut self.stream).write_barrier_pod(sync_scope, flags, 0, barriers);
    }

    #[inline]
    pub(crate) fn sync_exec_split(&mut self, fence_value: u64, queue_id: u32) {
        PodStreamWriter::new(&mut self.stream).write_sync_boundary(SyncBoundaryOp {
            fence_value,
            queue_id,
            kind: SYNC_EXEC_SPLIT,
            flags: 0,
            _pad: 0,
        });
    }

    #[inline]
    pub(crate) fn marker(&mut self, tag_id: u32, color_argb: u32, name: &str) {
        PodStreamWriter::new(&mut self.stream).write_marker(tag_id, color_argb, 0, name);
    }

    /// Consumes this recorder and returns its chunked [`PodStream`] for
    /// [`compile_and_replay_streams`].
    #[inline]
    pub(crate) fn finish(self) -> PodStream {
        self.stream
    }

    /// Returns this stream's slabs directly to the calling thread's 3-ring
    /// `FrameEpochArena` behind GPU `fence` (`O(1)` recycle after completion).
    #[inline]
    pub(crate) fn seal_for_fence(self, fence: u64) -> usize {
        let sealed = frame_arena::seal_worker_stream(self.stream, fence);
        if sealed > 0 {
            STATS_STREAMS_SEALED.fetch_add(sealed as u64, Ordering::Relaxed);
        }
        sealed
    }
}

/// Seals a finished [`PodStream`] behind GPU `fence` inside the calling worker's
/// 3-ring `FrameEpochArena`.
#[inline]
pub(crate) fn seal_worker_stream_for_fence(stream: PodStream, fence: u64) -> usize {
    let sealed = frame_arena::seal_worker_stream(stream, fence);
    if sealed > 0 {
        STATS_STREAMS_SEALED.fetch_add(sealed as u64, Ordering::Relaxed);
    }
    sealed
}

// ---------------------------------------------------------------------------
// Stream Compilation & State-Eliding Replay
// ---------------------------------------------------------------------------

/// Consumer interface receiving deduplicated opcodes for each compiled physical
/// command-list batch (implemented for real D3D12 command lists and unit-test mocks).
#[allow(dead_code)]
pub(crate) trait ReplaySink {
    fn begin_batch(&mut self, batch: &CompiledBatch);
    fn set_pso(&mut self, pso_key: u64);
    fn set_gfx_root_signature(&mut self, root_key: u64);
    fn set_cmp_root_signature(&mut self, root_key: u64);
    fn set_descriptor_heaps(&mut self, view_heap: u64, sampler_heap: u64);
    fn set_topology(&mut self, topology: u32);
    fn set_render_targets(&mut self, rts: &[u64], dsv: u64);
    fn set_vertex_buffers(&mut self, start_slot: u16, views: &[VertexBufferViewPod]);
    fn set_index_buffer(&mut self, view: IndexBufferViewPod);
    fn set_viewports(&mut self, viewports: &[ViewportPod]);
    fn set_scissors(&mut self, scissors: &[ScissorPod]);
    fn bind_table(&mut self, op: BindTableOp);
    fn set_root_const(&mut self, root_param: u16, dest_offset: u16, words: &[u32]);
    fn draw(&mut self, op: DrawOp, flags: u8);
    fn dispatch(&mut self, op: DispatchOp, flags: u8);
    fn copy(&mut self, op: CopyOp, flags: u8);
    fn barrier(&mut self, count: u32, elem_size: u32, sync_scope: u32, raw_bytes: &[u8]);
    fn marker(&mut self, op: MarkerOp, name: &str);
    fn end_batch(&mut self, batch: &CompiledBatch);
}

/// Compiles `streams` into `8-16` physical command-list batches (preserving exact
/// submit order and hard queue/fence/present/`SYNC_EXEC_SPLIT` boundaries) and
/// replays each batch into `sink` with live cross-list state-bind elision.
#[allow(dead_code)]
pub(crate) fn compile_and_replay_streams<S: ReplaySink>(
    streams: &[PodStream],
    config: FrameCompilerConfig,
    sink: &mut S,
) -> (CompiledFrame, u64, u64) {
    let _zone = larp_tracy::zone!("frame_compiler: compile_and_replay");
    let compiler = FrameCompiler::with_config(config);
    let mut out = CompiledFrame::default();
    compiler.compile_into(streams, &mut out);

    let mut state = PhysicalPipelineState::new();
    let mut total_elided = 0u64;
    let mut total_emitted = 0u64;
    let mut words_scratch: Vec<u32> = Vec::new();
    let mut u64_scratch: Vec<u64> = Vec::new();
    let mut vb_scratch: Vec<VertexBufferViewPod> = Vec::new();
    let mut ib_scratch: Vec<IndexBufferViewPod> = Vec::new();
    let mut vp_scratch: Vec<ViewportPod> = Vec::new();
    let mut sc_scratch: Vec<ScissorPod> = Vec::new();

    for batch in out.batches() {
        state.reset();
        sink.begin_batch(batch);
        for &span in out.batch_spans(batch) {
            let stream = &streams[span.stream_idx as usize];
            for op in stream.iter_span(span) {
                match op.kind {
                    OpcodeKind::BindTable => {
                        let Some(bt) = op.as_bind_table() else { continue };
                        match bt.heap_kind {
                            STATE_PSO => {
                                if state.should_bind_pso(bt.gpu_handle) {
                                    sink.set_pso(bt.gpu_handle);
                                }
                            }
                            STATE_GFX_ROOT => {
                                if state.should_bind_gfx_root(bt.gpu_handle) {
                                    sink.set_gfx_root_signature(bt.gpu_handle);
                                }
                            }
                            STATE_CMP_ROOT => {
                                if state.should_bind_cmp_root(bt.gpu_handle) {
                                    sink.set_cmp_root_signature(bt.gpu_handle);
                                }
                            }
                            STATE_DESC_HEAPS => {
                                u64_scratch.clear();
                                if op.copy_payload_pod(&mut u64_scratch) && u64_scratch.len() == 2
                                    && state.should_bind_heaps(u64_scratch[0], u64_scratch[1])
                                {
                                    sink.set_descriptor_heaps(u64_scratch[0], u64_scratch[1]);
                                }
                            }
                            STATE_TOPOLOGY => {
                                let topo = bt.gpu_handle as u32;
                                if state.should_bind_topology(topo) {
                                    sink.set_topology(topo);
                                }
                            }
                            STATE_RTS_DSV => {
                                u64_scratch.clear();
                                if op.copy_payload_pod(&mut u64_scratch) && u64_scratch.len() >= 2 {
                                    let count = (u64_scratch[0] as usize)
                                        .min(u64_scratch.len() - 2)
                                        .min(MAX_RENDER_TARGETS);
                                    let dsv = u64_scratch[1];
                                    let rts = &u64_scratch[2..2 + count];
                                    if state.should_bind_rts_dsv(rts, dsv) {
                                        sink.set_render_targets(rts, dsv);
                                    }
                                }
                            }
                            STATE_VERTEX_BUFFERS => {
                                vb_scratch.clear();
                                if op.copy_payload_pod(&mut vb_scratch)
                                    && state.should_bind_vbs(bt.root_param as usize, &vb_scratch)
                                {
                                    sink.set_vertex_buffers(bt.root_param, &vb_scratch);
                                }
                            }
                            STATE_INDEX_BUFFER => {
                                ib_scratch.clear();
                                if op.copy_payload_pod(&mut ib_scratch)
                                    && let Some(&ib) = ib_scratch.first()
                                    && state.should_bind_ib(ib)
                                {
                                    sink.set_index_buffer(ib);
                                }
                            }
                            STATE_VIEWPORTS => {
                                vp_scratch.clear();
                                if op.copy_payload_pod(&mut vp_scratch) {
                                    sink.set_viewports(&vp_scratch);
                                }
                            }
                            STATE_SCISSORS => {
                                sc_scratch.clear();
                                if op.copy_payload_pod(&mut sc_scratch) {
                                    sink.set_scissors(&sc_scratch);
                                }
                            }
                            _ => sink.bind_table(bt),
                        }
                    }
                    OpcodeKind::RootConst => {
                        if let Some(rc) = op.as_root_const() {
                            words_scratch.clear();
                            if op.copy_payload_pod(&mut words_scratch) {
                                sink.set_root_const(rc.root_param, rc.dest_offset, &words_scratch);
                            }
                        }
                    }
                    OpcodeKind::Draw => {
                        if let Some(d) = op.as_draw() {
                            sink.draw(d, op.header.flags);
                        }
                    }
                    OpcodeKind::Dispatch => {
                        if let Some(d) = op.as_dispatch() {
                            sink.dispatch(d, op.header.flags);
                        }
                    }
                    OpcodeKind::Copy => {
                        if let Some(c) = op.as_copy() {
                            sink.copy(c, op.header.flags);
                        }
                    }
                    OpcodeKind::Barrier => {
                        if let Some(b) = op.as_barrier() {
                            sink.barrier(b.count, b.elem_size, b.sync_scope, op.payload_bytes());
                        }
                    }
                    OpcodeKind::Marker => {
                        if let Some(m) = op.as_marker() {
                            sink.marker(m, op.payload_str().unwrap_or(""));
                        }
                    }
                    OpcodeKind::Nop | OpcodeKind::RtBuild | OpcodeKind::SyncBoundary => {}
                }
            }
        }
        sink.end_batch(batch);
    }

    total_elided += state.elided;
    total_emitted += state.emitted;
    state.flush_counters();
    let cs = out.stats();
    STATS_POD_OPCODES.fetch_add(cs.input_ops, Ordering::Relaxed);
    STATS_POD_BATCHES.fetch_add(cs.output_batches as u64, Ordering::Relaxed);
    (out, total_elided, total_emitted)
}

// ---------------------------------------------------------------------------
// Live `Host::submit` / `execute_late` Coalescing Plan
// ---------------------------------------------------------------------------

/// Metadata for one logical command list entering `Host::submit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) struct LogicalListMeta {
    pub(crate) queue_id: u32,
    pub(crate) is_barrier_only: bool,
    pub(crate) has_rt_boundary: bool,
    pub(crate) has_queue_job: bool,
    pub(crate) ends_at_write: bool,
}

/// Compiled physical `ExecuteCommandLists` group covering logical indices
/// `[start..end)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) struct CompiledSubmitGroup {
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) queue_id: u32,
    pub(crate) split_reason: BatchSplitReason,
}

/// Result of compiling a `Host::submit` batch list slice.
#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
pub(crate) struct CompiledSubmitPlan {
    pub(crate) groups: Vec<CompiledSubmitGroup>,
    pub(crate) coalesced_barriers: usize,
    pub(crate) sync_exec_splits: usize,
}

/// Plans physical `ExecuteCommandLists` groups for a sequence of logical lists,
/// coalescing contiguous same-queue lists (including barrier-only lists) while
/// splitting cleanly at queue changes, RT boundaries, `QueueJob`s, and explicit
/// `ends_at_write` boundaries (`SYNC_EXEC_SPLIT`).
#[allow(dead_code)]
pub(crate) fn plan_submit_groups(metas: &[LogicalListMeta]) -> CompiledSubmitPlan {
    let _zone = larp_tracy::zone_fine!("frame_compiler: plan_submit_groups");
    let mut plan = CompiledSubmitPlan::default();
    if metas.is_empty() {
        return plan;
    }
    let mut group_start = 0usize;
    let mut cur_queue = metas[0].queue_id;
    for (idx, meta) in metas.iter().enumerate() {
        if meta.queue_id != cur_queue && idx > group_start {
            plan.groups.push(CompiledSubmitGroup {
                start: group_start,
                end: idx,
                queue_id: cur_queue,
                split_reason: BatchSplitReason::QueueChange,
            });
            group_start = idx;
            cur_queue = meta.queue_id;
        }
        if meta.is_barrier_only {
            plan.coalesced_barriers += 1;
        }
        let hard_after = meta.has_queue_job || meta.has_rt_boundary || meta.ends_at_write;
        if hard_after {
            let reason = if meta.has_queue_job || meta.ends_at_write {
                BatchSplitReason::ExecSplit
            } else {
                BatchSplitReason::FenceSignal
            };
            if reason == BatchSplitReason::ExecSplit {
                plan.sync_exec_splits += 1;
            }
            plan.groups.push(CompiledSubmitGroup {
                start: group_start,
                end: idx + 1,
                queue_id: cur_queue,
                split_reason: reason,
            });
            group_start = idx + 1;
            if let Some(next) = metas.get(idx + 1) {
                cur_queue = next.queue_id;
            }
        }
    }
    if group_start < metas.len() {
        plan.groups.push(CompiledSubmitGroup {
            start: group_start,
            end: metas.len(),
            queue_id: cur_queue,
            split_reason: BatchSplitReason::EndOfFrame,
        });
    }
    plan
}

/// Compiles per-submission [`PodStream`] metadata recorded via
/// `HostList::record_submission_pod_ops` into the calling thread's cached
/// [`CompiledFrame`] and updates lock-free telemetry counters.
pub(crate) fn compile_submission_pod_stream(
    stream: &PodStream,
    logical_lists: u64,
    physical_lists: u64,
    coalesced_lists: u64,
    execute_calls: u64,
    sync_exec_splits: u64,
) {
    let _zone = larp_tracy::zone_fine!("frame_compiler: compile_pod_stream");
    let mut compiled = CompiledFrame::default();
    let compiler = FrameCompiler::new();
    compiler.compile_into(std::slice::from_ref(stream), &mut compiled);
    let cs = compiled.stats();
    record_submit_telemetry(
        logical_lists,
        physical_lists,
        coalesced_lists,
        execute_calls,
        sync_exec_splits.max(cs.sync_splits),
        cs.input_ops,
        cs.output_batches as u64,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct MockSink {
        events: Vec<String>,
        batches: usize,
        draws: usize,
        dispatches: usize,
        barriers: usize,
    }

    impl ReplaySink for MockSink {
        fn begin_batch(&mut self, batch: &CompiledBatch) {
            self.batches += 1;
            self.events.push(format!("begin:{}:q{}", batch.batch_index, batch.queue_id));
        }
        fn set_pso(&mut self, pso_key: u64) {
            self.events.push(format!("pso:{pso_key}"));
        }
        fn set_gfx_root_signature(&mut self, root_key: u64) {
            self.events.push(format!("groot:{root_key}"));
        }
        fn set_cmp_root_signature(&mut self, root_key: u64) {
            self.events.push(format!("croot:{root_key}"));
        }
        fn set_descriptor_heaps(&mut self, view_heap: u64, sampler_heap: u64) {
            self.events.push(format!("heaps:{view_heap}:{sampler_heap}"));
        }
        fn set_topology(&mut self, topology: u32) {
            self.events.push(format!("topo:{topology}"));
        }
        fn set_render_targets(&mut self, rts: &[u64], dsv: u64) {
            self.events.push(format!("rts:{:?}:dsv:{dsv}", rts));
        }
        fn set_vertex_buffers(&mut self, start_slot: u16, views: &[VertexBufferViewPod]) {
            self.events.push(format!("vb:{start_slot}:{}", views.len()));
        }
        fn set_index_buffer(&mut self, view: IndexBufferViewPod) {
            self.events.push(format!("ib:{}", view.gpu_va));
        }
        fn set_viewports(&mut self, viewports: &[ViewportPod]) {
            self.events.push(format!("vp:{}", viewports.len()));
        }
        fn set_scissors(&mut self, scissors: &[ScissorPod]) {
            self.events.push(format!("sc:{}", scissors.len()));
        }
        fn bind_table(&mut self, op: BindTableOp) {
            self.events.push(format!("tbl:{}", op.root_param));
        }
        fn set_root_const(&mut self, root_param: u16, dest_offset: u16, words: &[u32]) {
            self.events.push(format!("rc:{root_param}:{dest_offset}:{}", words.len()));
        }
        fn draw(&mut self, op: DrawOp, _flags: u8) {
            self.draws += 1;
            self.events.push(format!("draw:{}", op.pso_id));
        }
        fn dispatch(&mut self, op: DispatchOp, _flags: u8) {
            self.dispatches += 1;
            self.events.push(format!("dispatch:{}", op.pso_id));
        }
        fn copy(&mut self, op: CopyOp, _flags: u8) {
            self.events.push(format!("copy:{}", op.len_bytes));
        }
        fn barrier(&mut self, count: u32, _elem_size: u32, _sync_scope: u32, _raw_bytes: &[u8]) {
            self.barriers += 1;
            self.events.push(format!("bar:{count}"));
        }
        fn marker(&mut self, op: MarkerOp, name: &str) {
            self.events.push(format!("mk:{}:{name}", op.tag_id));
        }
        fn end_batch(&mut self, batch: &CompiledBatch) {
            self.events.push(format!("end:{}", batch.batch_index));
        }
    }

    #[test]
    fn env_flag_defaults_off_and_parses_strictly() {
        assert!(!parse_enabled_flag(None));
        assert!(!parse_enabled_flag(Some("0")));
        assert!(!parse_enabled_flag(Some("false")));
        assert!(!parse_enabled_flag(Some("off")));
        assert!(parse_enabled_flag(Some("1")));
        assert!(parse_enabled_flag(Some(" TRUE ")));
        assert!(parse_enabled_flag(Some("on")));
        assert_eq!(
            enabled(),
            parse_enabled_flag(std::env::var("LARP_POD_FRAME_COMPILER").ok().as_deref())
        );
    }

    #[test]
    fn coalesces_214_lists_elides_redundant_state_and_respects_sync_exec_split() {
        // 214 logical same-queue title lists sharing identical heaps/root/PSO/RT/DSV/topo.
        let mut streams = Vec::with_capacity(214);
        for i in 0..214u32 {
            let mut rec = PodCommandListRecorder::begin(i % 8, 0, i as u64 + 1);
            rec.set_descriptor_heaps(0x1000, 0x2000);
            rec.set_gfx_root_signature(0x3000);
            rec.set_pso(0x4000);
            rec.set_topology(4);
            rec.set_render_targets(&[0x5000, 0x5001], 0x6000);
            rec.set_index_buffer(IndexBufferViewPod { gpu_va: 0x7000, size_bytes: 256, format: 57 });
            rec.set_vertex_buffers(
                0,
                &[VertexBufferViewPod { gpu_va: 0x8000, size_bytes: 1024, stride_bytes: 32 }],
            );
            rec.barrier_pod(1, 0, &[i as u64]);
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

        let mut sink = MockSink::default();
        let (compiled, elided, emitted) =
            compile_and_replay_streams(&streams, FrameCompilerConfig::default(), &mut sink);
        assert!(
            (8..=16).contains(&compiled.batches().len()),
            "214 logical lists should compile into 8..=16 physical batches, got {}",
            compiled.batches().len()
        );
        assert_eq!(sink.batches, compiled.batches().len());
        assert_eq!(sink.draws, 214);
        assert_eq!(sink.barriers, 214);
        // Each batch resets state once (7 state binds emitted per batch), so the
        // remaining ~200 lists elide all 7 redundant binds each!
        assert_eq!(emitted, (compiled.batches().len() * 7) as u64);
        assert_eq!(elided, ((214 - compiled.batches().len()) * 7) as u64);

        // Verify exact draw submission order across all merged batches.
        let draw_order: Vec<u32> = sink
            .events
            .iter()
            .filter_map(|e| e.strip_prefix("draw:").and_then(|s| s.parse().ok()))
            .collect();
        assert_eq!(draw_order, (0..214u32).collect::<Vec<_>>());

        // Verify SYNC_EXEC_SPLIT creates a hard batch boundary and resets state.
        let mut r0 = PodCommandListRecorder::begin(0, 0, 900);
        r0.set_pso(0xAAAA);
        r0.draw(
            DrawOp {
                pso_id: 1,
                vertex_or_index_count: 3,
                instance_count: 1,
                first_vertex_or_index: 0,
                base_vertex: 0,
                first_instance: 0,
                pass_id: 0,
                flags: 0,
            },
            0,
        );
        r0.sync_exec_split(42, 0);
        r0.set_pso(0xAAAA); // Must re-emit after physical split!
        r0.dispatch(
            DispatchOp { pso_id: 2, groups_x: 1, groups_y: 1, groups_z: 1, pass_id: 1, flags: 0 },
            0,
        );
        let mut sink2 = MockSink::default();
        let (c2, elided2, emitted2) = compile_and_replay_streams(
            &[r0.finish()],
            FrameCompilerConfig { min_ops_for_split: 100, ..Default::default() },
            &mut sink2,
        );
        assert_eq!(c2.batches().len(), 2);
        assert_eq!(c2.batches()[0].split_reason, BatchSplitReason::ExecSplit);
        assert_eq!(c2.stats().sync_splits, 1);
        assert_eq!(elided2, 0);
        assert_eq!(emitted2, 2);
        assert_eq!(sink2.dispatches, 1);

        // Seal streams back into the worker 3-ring arena cleanly.
        for (idx, s) in streams.into_iter().enumerate() {
            assert!(seal_worker_stream_for_fence(s, 100 + idx as u64) >= 1);
        }
        on_fence_land(1000);
    }

    #[test]
    fn plan_submit_groups_merges_contiguous_barriers_and_splits_on_hard_boundaries() {
        let metas = [
            LogicalListMeta { queue_id: 0, is_barrier_only: true, has_rt_boundary: false, has_queue_job: false, ends_at_write: false },
            LogicalListMeta { queue_id: 0, is_barrier_only: false, has_rt_boundary: false, has_queue_job: false, ends_at_write: false },
            LogicalListMeta { queue_id: 0, is_barrier_only: false, has_rt_boundary: false, has_queue_job: true, ends_at_write: false },
            LogicalListMeta { queue_id: 0, is_barrier_only: false, has_rt_boundary: false, has_queue_job: false, ends_at_write: false },
            LogicalListMeta { queue_id: 1, is_barrier_only: false, has_rt_boundary: false, has_queue_job: false, ends_at_write: false },
            LogicalListMeta { queue_id: 1, is_barrier_only: false, has_rt_boundary: false, has_queue_job: false, ends_at_write: true },
        ];
        let plan = plan_submit_groups(&metas);
        assert_eq!(plan.coalesced_barriers, 1);
        assert_eq!(plan.sync_exec_splits, 2);
        assert_eq!(plan.groups.len(), 3);
        assert_eq!((plan.groups[0].start, plan.groups[0].end), (0, 3));
        assert_eq!(plan.groups[0].split_reason, BatchSplitReason::ExecSplit);
        assert_eq!((plan.groups[1].start, plan.groups[1].end), (3, 4));
        assert_eq!(plan.groups[1].split_reason, BatchSplitReason::QueueChange);
        assert_eq!((plan.groups[2].start, plan.groups[2].end), (4, 6));
        assert_eq!(plan.groups[2].split_reason, BatchSplitReason::ExecSplit);
    }

    #[test]
    fn physical_pipeline_state_tracks_cmp_root_and_resets_cleanly() {
        let mut st = PhysicalPipelineState::new();
        assert!(st.should_bind_cmp_root(10));
        assert!(!st.should_bind_cmp_root(10));
        assert!(st.should_bind_cmp_root(11));
        assert!(st.should_bind_heaps(1, 2));
        assert!(!st.should_bind_heaps(1, 2));
        assert!(st.should_bind_rts_dsv(&[100, 101], 200));
        assert!(!st.should_bind_rts_dsv(&[100, 101], 200));
        assert!(st.should_bind_rts_dsv(&[100], 200));
        st.reset();
        assert!(st.should_bind_cmp_root(11));
        assert!(st.should_bind_heaps(1, 2));
        assert!(st.should_bind_rts_dsv(&[100], 200));
        assert_eq!(st.elided, 3);
        assert_eq!(st.emitted, 8);
    }
}
