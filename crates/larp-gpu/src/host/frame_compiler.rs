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

use std::cell::RefCell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_ACCESS, D3D12_BARRIER_LAYOUT, D3D12_BARRIER_SUBRESOURCE_RANGE,
    D3D12_BARRIER_SYNC, D3D12_BUFFER_BARRIER, D3D12_DEPTH_STENCIL_VIEW_DESC,
    D3D12_DSV_DIMENSION_TEXTURE1D, D3D12_DSV_DIMENSION_TEXTURE1DARRAY,
    D3D12_DSV_DIMENSION_TEXTURE2D, D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
    D3D12_DSV_DIMENSION_TEXTURE2DMS, D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY,
    D3D12_GLOBAL_BARRIER, D3D12_RENDER_TARGET_VIEW_DESC, D3D12_RTV_DIMENSION_BUFFER,
    D3D12_RTV_DIMENSION_TEXTURE1D, D3D12_RTV_DIMENSION_TEXTURE1DARRAY,
    D3D12_RTV_DIMENSION_TEXTURE2D, D3D12_RTV_DIMENSION_TEXTURE2DARRAY,
    D3D12_RTV_DIMENSION_TEXTURE2DMS, D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY,
    D3D12_RTV_DIMENSION_TEXTURE3D, D3D12_TEXTURE_BARRIER, D3D12_TEXTURE_BARRIER_FLAGS,
    D3D12_UAV_DIMENSION_BUFFER, D3D12_UAV_DIMENSION_TEXTURE1D, D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
    D3D12_UAV_DIMENSION_TEXTURE2D, D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
    D3D12_UAV_DIMENSION_TEXTURE2DMS, D3D12_UAV_DIMENSION_TEXTURE2DMSARRAY,
    D3D12_UAV_DIMENSION_TEXTURE3D, D3D12_UNORDERED_ACCESS_VIEW_DESC, ID3D12CommandSignature,
    ID3D12DescriptorHeap, ID3D12PipelineState, ID3D12QueryHeap, ID3D12Resource,
    ID3D12RootSignature,
};
use windows::core::Interface;

use super::FastMap;
use super::frame_arena::{
    self, BatchSplitReason, BindTableOp, CompiledBatch, CompiledFrame, CopyOp, DispatchOp, DrawOp,
    FrameCompiler, FrameCompilerConfig, MarkerOp, OPCODE_FLAG_HAS_PAYLOAD, OpcodeKind, Pod,
    PodStream, PodStreamWriter, SYNC_EXEC_SPLIT, SyncBoundaryOp,
};
use super::pod_replay::{self, DsvSnapshot, PodReplayResources, RtvSnapshot, UavSnapshot};
pub(crate) use larp_ir_cmd::{
    BcpodTrace, IrCmd, IrStream, PodPassKind, PodPassSummary,
};

// ---------------------------------------------------------------------------
// Feature gate (`LARP_POD_FRAME_COMPILER=0|1`, default OFF — Bucket 2 prereq)
// ---------------------------------------------------------------------------
//
// Bucket 2 triage (`b668f097` Stage 1 `uProf` + `CardTimes`): TLS capture cache
// cut POD recording CPU 5.4x (`1.45% -> 0.27%`), but while dual native COM
// recording remains on workers (`CmdSink` pending) and `fb_tex`/`fb_ind` still
// reject ~73% of gameplay lists (`logical 207 -> physical 190.5`), synchronous
// submit-thread replay still costs `-4.05 FPS` on `infgpu` and `+1.41 ms`
// `between lists` on `1440p`. Kept opt-in (`LARP_POD_FRAME_COMPILER=1`, 100%
// TDR-free and `12/12` `visual-guard` PASS) until `CmdSink` removes dual-COM.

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

/// Feature gate `LARP_POD_FRAME_COMPILER=0|1` (default OFF — Bucket 2 prereq
/// parked opt-in until `CmdSink` removes dual worker COM recording; pass `=1`
/// to enable zero-mutex TLS POD capture + replay).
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
static STATS_POD_RECORDED_LISTS: AtomicU64 = AtomicU64::new(0);
static STATS_POD_FALLBACK_LISTS: AtomicU64 = AtomicU64::new(0);
static STATS_POD_PHYSICAL_LISTS_SUBMITTED: AtomicU64 = AtomicU64::new(0);
static STATS_POD_STATE_ELIDED: AtomicU64 = AtomicU64::new(0);
static STATS_FB_RTV_DSV: AtomicU64 = AtomicU64::new(0);
static STATS_FB_TEX_BARRIER: AtomicU64 = AtomicU64::new(0);
static STATS_FB_MESH_PSO: AtomicU64 = AtomicU64::new(0);
static STATS_FB_DISPATCH_MESH: AtomicU64 = AtomicU64::new(0);
static STATS_FB_COPY_CLEAR: AtomicU64 = AtomicU64::new(0);
static STATS_FB_INDIRECT: AtomicU64 = AtomicU64::new(0);
static STATS_FB_STATE: AtomicU64 = AtomicU64::new(0);
static STATS_FB_OTHER: AtomicU64 = AtomicU64::new(0);
static STATS_POD_TEX_LEGALIZED: AtomicU64 = AtomicU64::new(0);
static STATS_BAPHOMET_LOOSE_SPLITS: AtomicU64 = AtomicU64::new(0);
static STATS_BAPHOMET_INLINE_LABELS: AtomicU64 = AtomicU64::new(0);
static STATS_BAPHOMET_SUPPRESSED_SPLITS: AtomicU64 = AtomicU64::new(0);
static STATS_BAPHOMET_LOOSE_MERGED: AtomicU64 = AtomicU64::new(0);
static STATS_SPLITS_RAW_WRITE: AtomicU64 = AtomicU64::new(0);
static STATS_SPLITS_JOB: AtomicU64 = AtomicU64::new(0);
static STATS_SPLITS_RT: AtomicU64 = AtomicU64::new(0);
static STATS_CROSS_LIST_BARRIERS: AtomicU64 = AtomicU64::new(0);
static STATS_HOST_BAR_FAIL_LOGGED: AtomicU8 = AtomicU8::new(0);
static BAPHOMET_COALESCE_CACHE: AtomicU8 = AtomicU8::new(0);
static CROSS_LIST_BARRIER_CACHE: AtomicU8 = AtomicU8::new(0);

const BAPH_BIT_UNAWAITED_LABEL: u8 = 1 << 0;
const BAPH_BIT_LOOSE_SPLIT: u8 = 1 << 1;

static BAPHOMET_LIST_SHARDS: [Mutex<Option<FastMap<u64, u8>>>; POD_LIST_SHARD_COUNT] =
    [const { Mutex::new(None) }; POD_LIST_SHARD_COUNT];
static BAPHOMET_SHARD_COUNTS: [AtomicUsize; POD_LIST_SHARD_COUNT] =
    [const { AtomicUsize::new(0) }; POD_LIST_SHARD_COUNT];

#[inline]
fn baphomet_flags_insert(list_id: u64, bits: u8) {
    if bits == 0 {
        return;
    }
    let idx = pod_shard_idx(list_id);
    let mut guard = BAPHOMET_LIST_SHARDS[idx].lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(FastMap::default);
    let entry = map.entry(list_id).or_insert(0);
    *entry |= bits;
    BAPHOMET_SHARD_COUNTS[idx].store(map.len(), Ordering::Release);
}

#[inline]
fn baphomet_flags_get(list_id: u64) -> u8 {
    let idx = pod_shard_idx(list_id);
    if BAPHOMET_SHARD_COUNTS[idx].load(Ordering::Acquire) == 0 {
        return 0;
    }
    let guard = BAPHOMET_LIST_SHARDS[idx].lock().unwrap_or_else(|e| e.into_inner());
    guard.as_ref().and_then(|m| m.get(&list_id).copied()).unwrap_or(0)
}

#[inline]
fn baphomet_flags_remove(list_id: u64) {
    let idx = pod_shard_idx(list_id);
    if BAPHOMET_SHARD_COUNTS[idx].load(Ordering::Acquire) == 0 {
        return;
    }
    let mut guard = BAPHOMET_LIST_SHARDS[idx].lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = guard.as_mut()
        && map.remove(&list_id).is_some()
    {
        BAPHOMET_SHARD_COUNTS[idx].store(map.len(), Ordering::Release);
    }
}

#[inline(always)]
pub(crate) fn is_list_baphomet_unawaited(list_id: u64) -> bool {
    (baphomet_flags_get(list_id) & BAPH_BIT_UNAWAITED_LABEL) != 0
}

#[inline(always)]
pub(crate) fn is_list_baphomet_loose(list_id: u64) -> bool {
    (baphomet_flags_get(list_id) & BAPH_BIT_LOOSE_SPLIT) != 0
}

#[inline(always)]
pub(crate) fn record_split_kind(baphomet_suppressed: bool, has_job: bool, has_rt: bool) {
    STATS_SPLITS_RAW_WRITE.fetch_add(1, Ordering::Relaxed);
    if baphomet_suppressed {
        STATS_BAPHOMET_SUPPRESSED_SPLITS.fetch_add(1, Ordering::Relaxed);
    }
    if has_job {
        STATS_SPLITS_JOB.fetch_add(1, Ordering::Relaxed);
    }
    if has_rt {
        STATS_SPLITS_RT.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline(always)]
pub(crate) fn record_baphomet_loose_merged(count: u64) {
    if count > 0 {
        STATS_BAPHOMET_LOOSE_MERGED.fetch_add(count, Ordering::Relaxed);
    }
}

#[inline(always)]
pub(crate) fn record_cross_list_barrier() {
    STATS_CROSS_LIST_BARRIERS.fetch_add(1, Ordering::Relaxed);
}

fn parse_cross_list_barrier_flag(raw: Option<&str>, _is_amd: bool) -> bool {
    match raw.map(str::trim) {
        Some(v)
            if v == "1"
                || v.eq_ignore_ascii_case("on")
                || v.eq_ignore_ascii_case("true")
                || v.eq_ignore_ascii_case("yes") =>
        {
            true
        }
        Some(v)
            if v == "0"
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("false")
                || v.eq_ignore_ascii_case("no") =>
        {
            false
        }
        // Coalescing two write-bearing logical lists into one physical D3D12
        // command list removes the implicit inter-ExecuteCommandLists pipeline
        // flush; both AMD RDNA2 (1-frame diagonal shadow stripe) and NVIDIA
        // Blackwell (`pc-5060ti` 0x887A0006 TDR at sub ~19.8k -> 0 TDRs / 75.4
        // FPS PASS with `=1`) require the Enhanced Global Barrier by default.
        _ => true,
    }
}

/// Controls Enhanced Global Barrier insertion between coalesced logical lists
/// that wrote GPU memory (`LARP_POD_CROSS_LIST_BARRIER=auto|0|1`; `auto` = ON on all vendors).
#[inline(always)]
pub(crate) fn cross_list_barrier_enabled() -> bool {
    match CROSS_LIST_BARRIER_CACHE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_cross_list_barrier_enabled(),
    }
}

#[cold]
#[inline(never)]
fn init_cross_list_barrier_enabled() -> bool {
    let is_amd = crate::vendor::vendor() == crate::vendor::AMD;
    let on = parse_cross_list_barrier_flag(
        std::env::var("LARP_POD_CROSS_LIST_BARRIER").ok().as_deref(),
        is_amd,
    );
    CROSS_LIST_BARRIER_CACHE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    tracing::info!(
        on,
        is_amd,
        "frame_compiler: cross-list coalescing Enhanced Global Barrier (LARP_POD_CROSS_LIST_BARRIER)"
    );
    on
}

// ---------------------------------------------------------------------------
// Per-Caller Stage 0 Attribution for `PodFallbackReason::Other`
// ---------------------------------------------------------------------------

const FB_OTHER_SITE_CAP: usize = 32;

struct FbOtherSite {
    ready: AtomicU8, // 0 = empty, 1 = initializing, 2 = published
    file_ptr: AtomicUsize,
    file_len: AtomicUsize,
    line: std::sync::atomic::AtomicU32,
    count: AtomicU64,
}

impl FbOtherSite {
    const fn empty() -> Self {
        Self {
            ready: AtomicU8::new(0),
            file_ptr: AtomicUsize::new(0),
            file_len: AtomicUsize::new(0),
            line: std::sync::atomic::AtomicU32::new(0),
            count: AtomicU64::new(0),
        }
    }
}

static FB_OTHER_SITES: [FbOtherSite; FB_OTHER_SITE_CAP] =
    [const { FbOtherSite::empty() }; FB_OTHER_SITE_CAP];
static FB_OTHER_OVERFLOW: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static PENDING_FB_CALLER: std::cell::Cell<Option<(&'static str, u32)>> =
        const { std::cell::Cell::new(None) };
}

/// RAII guard recording the outer `#[track_caller]` location across
/// `HostList::materialize_pod_prefix` -> `cmd_sink` -> `frame_compiler`.
pub(crate) struct PendingFbCallerGuard {
    prev: Option<(&'static str, u32)>,
}

impl PendingFbCallerGuard {
    #[inline(always)]
    pub(crate) fn enter(file: &'static str, line: u32) -> Self {
        let prev = PENDING_FB_CALLER
            .try_with(|c| c.replace(Some((file, line))))
            .ok()
            .flatten();
        Self { prev }
    }
}

impl Drop for PendingFbCallerGuard {
    #[inline(always)]
    fn drop(&mut self) {
        let prev = self.prev;
        let _ = PENDING_FB_CALLER.try_with(|c| c.set(prev));
    }
}

fn record_fb_other_site(file: &'static str, line: u32) {
    let ptr = file.as_ptr() as usize;
    let len = file.len();
    let bytes = file.as_bytes();
    for slot in &FB_OTHER_SITES {
        let state = slot.ready.load(Ordering::Acquire);
        if state == 2 && slot.line.load(Ordering::Relaxed) == line {
            let s_ptr = slot.file_ptr.load(Ordering::Relaxed);
            let s_len = slot.file_len.load(Ordering::Relaxed);
            let same_file = (s_ptr == ptr && s_len == len)
                || (s_len == len
                    && s_ptr != 0
                    && unsafe { std::slice::from_raw_parts(s_ptr as *const u8, s_len) } == bytes);
            if same_file {
                slot.count.fetch_add(1, Ordering::Relaxed);
                return;
            }
        }
        if state == 0
            && slot
                .ready
                .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            slot.file_ptr.store(ptr, Ordering::Relaxed);
            slot.file_len.store(len, Ordering::Relaxed);
            slot.line.store(line, Ordering::Relaxed);
            slot.count.store(1, Ordering::Relaxed);
            slot.ready.store(2, Ordering::Release);
            return;
        }
    }
    FB_OTHER_OVERFLOW.fetch_add(1, Ordering::Relaxed);
}

fn format_fb_other_top() -> String {
    let mut entries: Vec<(&str, u32, u64)> = Vec::new();
    for slot in &FB_OTHER_SITES {
        if slot.ready.load(Ordering::Acquire) != 2 {
            continue;
        }
        let ptr = slot.file_ptr.load(Ordering::Relaxed) as *const u8;
        let len = slot.file_len.load(Ordering::Relaxed);
        let line = slot.line.load(Ordering::Relaxed);
        let count = slot.count.load(Ordering::Relaxed);
        if ptr.is_null() || len == 0 || count == 0 {
            continue;
        }
        // SAFETY: `file_ptr`/`file_len` were published with `Release` from `&'static str`.
        let full = unsafe {
            let bytes = std::slice::from_raw_parts(ptr, len);
            std::str::from_utf8_unchecked(bytes)
        };
        let base = full
            .rsplit(['\\', '/'])
            .next()
            .unwrap_or(full);
        entries.push((base, line, count));
    }
    entries.sort_unstable_by(|a, b| b.2.cmp(&a.2));
    let mut out = String::new();
    for (i, (base, line, count)) in entries.into_iter().take(6).enumerate() {
        if i > 0 {
            out.push(',');
        }
        use std::fmt::Write;
        let _ = write!(&mut out, "{base}:{line}={count}");
    }
    let ov = FB_OTHER_OVERFLOW.load(Ordering::Relaxed);
    if ov > 0 {
        if !out.is_empty() {
            out.push(',');
        }
        use std::fmt::Write;
        let _ = write!(&mut out, "overflow={ov}");
    }
    if out.is_empty() {
        out.push_str("none");
    }
    out
}

thread_local! {
    static BAPHOMET_TLS: std::cell::Cell<(bool, bool)> = const { std::cell::Cell::new((false, false)) };
}

fn parse_baphomet_flag(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim),
        Some(v)
            if v == "0"
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("false")
                || v.eq_ignore_ascii_case("no")
    )
}

/// Kill-switch `LARP_BAPHOMET_COALESCE=0|1` (default `1`).
#[inline(always)]
pub fn baphomet_enabled() -> bool {
    match BAPHOMET_COALESCE_CACHE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_baphomet_enabled(),
    }
}

#[cold]
#[inline(never)]
fn init_baphomet_enabled() -> bool {
    let on = parse_baphomet_flag(std::env::var("LARP_BAPHOMET_COALESCE").ok().as_deref());
    BAPHOMET_COALESCE_CACHE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    tracing::info!(
        on,
        "frame_compiler: Baphomet loose-split & inline label coalescing (LARP_BAPHOMET_COALESCE)"
    );
    on
}

/// Baphomet Patch (`0x0504_03A0` `ListSplits`, `09-darner` `9fb71388`):
/// Marks the current recording thread `loose = true` so the open `PodStream`
/// carries across RAGE's intra-segment list-token rotation without splitting.
#[inline(always)]
pub fn set_baphomet_loose_split(loose: bool) {
    if loose && !baphomet_enabled() {
        return;
    }
    if loose {
        STATS_BAPHOMET_LOOSE_SPLITS.fetch_add(1, Ordering::Relaxed);
    }
    let _ = BAPHOMET_TLS.try_with(|c| {
        let (_, label) = c.get();
        c.set((loose, label));
    });
}

#[inline(always)]
pub fn baphomet_loose_split() -> bool {
    if !baphomet_enabled() {
        return false;
    }
    BAPHOMET_TLS.try_with(|c| c.get().0).unwrap_or(false)
}

#[inline(always)]
pub fn consume_baphomet_loose_split() -> bool {
    BAPHOMET_TLS
        .try_with(|c| {
            let (loose, label) = c.get();
            if loose {
                c.set((false, label));
            }
            loose && baphomet_enabled()
        })
        .unwrap_or(false)
}

/// Baphomet Patch (`0x04ED_4670` `LabelWord`, `09-darner` `9fb71388`):
/// Classifies the next guest progress label write `goes_on(false)` so it stays
/// inline inside the open `PodStream` instead of splitting or falling back.
#[inline(always)]
pub fn mark_unawaited_label_word() {
    if !baphomet_enabled() {
        return;
    }
    STATS_BAPHOMET_INLINE_LABELS.fetch_add(1, Ordering::Relaxed);
    let _ = BAPHOMET_TLS.try_with(|c| {
        let (loose, _) = c.get();
        c.set((loose, true));
    });
}

#[inline(always)]
pub fn consume_unawaited_label_word() -> bool {
    BAPHOMET_TLS
        .try_with(|c| {
            let (loose, label) = c.get();
            if label {
                c.set((loose, false));
            }
            label && baphomet_enabled()
        })
        .unwrap_or(false)
}

/// Records an unawaited Baphomet `LabelWord` inline as `WriteBufferImmediate`
/// inside `list_id`'s open `PodStream` when `LARP_POD_FRAME_COMPILER=1` and
/// `LARP_BAPHOMET_COALESCE=1`.
#[inline(always)]
pub fn baphomet_inline_label_word(
    list_id: u64,
    queue_id: u32,
    dst_va: u64,
    value: u32,
    mode: u32,
) -> bool {
    if !enabled() || !baphomet_enabled() || dst_va == 0 {
        return false;
    }
    let _ = consume_unawaited_label_word();
    STATS_BAPHOMET_INLINE_LABELS.fetch_add(1, Ordering::Relaxed);
    pod_record_write_buffer_immediate(list_id, queue_id, dst_va, value, mode);
    true
}

/// C-ABI bridge called by `apps/larp/src/baphomet.rs` (`0x0504_03A0`).
#[unsafe(no_mangle)]
pub extern "C" fn larp_baphomet_set_loose_split(loose: bool) {
    set_baphomet_loose_split(loose);
}

/// C-ABI bridge called by `apps/larp/src/baphomet.rs` (`0x04ED_4670`).
#[unsafe(no_mangle)]
pub extern "C" fn larp_baphomet_mark_unawaited_label_word() {
    mark_unawaited_label_word();
}
pub(crate) static STATS_POD_REJ: [AtomicU64; 10] = [
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
];
/// 4-bucket breakdown of `STATS_POD_REJ[9]` (`rej_err`):
/// `[0] = err_compile`, `[1] = err_replay_d3d`, `[2] = err_no_shrink`, `[3] = err_empty`.
pub(crate) static STATS_POD_ERR: [AtomicU64; 4] = [
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
];
/// 3-bucket breakdown of `STATS_POD_REJ[7]` (`rej_slot`):
/// `[0] = slot_none_barrier`, `[1] = slot_none_other`, `[2] = slot_mismatch`.
pub(crate) static STATS_POD_SLOT: [AtomicU64; 3] = [
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
];

/// Categorized Stage 0 fallback reason recorded once per list on first fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PodFallbackReason {
    RtvDsv,
    TexBarrier,
    #[allow(dead_code)]
    MeshPso,
    DispatchMesh,
    CopyClear,
    Indirect,
    State,
    Other,
}

#[track_caller]
#[inline(always)]
fn bump_fallback_reason(reason: PodFallbackReason) {
    match reason {
        PodFallbackReason::RtvDsv => STATS_FB_RTV_DSV.fetch_add(1, Ordering::Relaxed),
        PodFallbackReason::TexBarrier => STATS_FB_TEX_BARRIER.fetch_add(1, Ordering::Relaxed),
        PodFallbackReason::MeshPso => STATS_FB_MESH_PSO.fetch_add(1, Ordering::Relaxed),
        PodFallbackReason::DispatchMesh => STATS_FB_DISPATCH_MESH.fetch_add(1, Ordering::Relaxed),
        PodFallbackReason::CopyClear => STATS_FB_COPY_CLEAR.fetch_add(1, Ordering::Relaxed),
        PodFallbackReason::Indirect => STATS_FB_INDIRECT.fetch_add(1, Ordering::Relaxed),
        PodFallbackReason::State => STATS_FB_STATE.fetch_add(1, Ordering::Relaxed),
        PodFallbackReason::Other => {
            let (file, line) = PENDING_FB_CALLER
                .try_with(|c| c.get())
                .ok()
                .flatten()
                .unwrap_or_else(|| {
                    let loc = std::panic::Location::caller();
                    (loc.file(), loc.line())
                });
            record_fb_other_site(file, line);
            STATS_FB_OTHER.fetch_add(1, Ordering::Relaxed)
        }
    };
}

static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
static LAST_LOG_MS: AtomicU64 = AtomicU64::new(0);
static LAST_LOG_FRAME: AtomicU64 = AtomicU64::new(0);
static PREV_LOG_LOGICAL: AtomicU64 = AtomicU64::new(0);
static PREV_LOG_PHYSICAL: AtomicU64 = AtomicU64::new(0);
static PREV_LOG_COALESCED: AtomicU64 = AtomicU64::new(0);
static PREV_LOG_EXEC: AtomicU64 = AtomicU64::new(0);
static PREV_LOG_ELIDED: AtomicU64 = AtomicU64::new(0);
static PREV_LOG_OPCODES: AtomicU64 = AtomicU64::new(0);

/// Snapshot of lock-free [`frame_compiler`] counters (including Stage 0 gates).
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
    pub(crate) pod_recorded_lists: u64,
    pub(crate) pod_fallback_lists: u64,
    pub(crate) pod_physical_lists_submitted: u64,
    pub(crate) pod_state_elided: u64,
    pub(crate) fb_rtv_dsv: u64,
    pub(crate) fb_tex_barrier: u64,
    pub(crate) fb_mesh_pso: u64,
    pub(crate) fb_dispatch_mesh: u64,
    pub(crate) fb_copy_clear: u64,
    pub(crate) fb_indirect: u64,
    pub(crate) fb_state: u64,
    pub(crate) fb_other: u64,
    pub(crate) baphomet_loose_splits: u64,
    pub(crate) baphomet_inline_labels: u64,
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
        pod_recorded_lists: STATS_POD_RECORDED_LISTS.load(Ordering::Relaxed),
        pod_fallback_lists: STATS_POD_FALLBACK_LISTS.load(Ordering::Relaxed),
        pod_physical_lists_submitted: STATS_POD_PHYSICAL_LISTS_SUBMITTED.load(Ordering::Relaxed),
        pod_state_elided: STATS_POD_STATE_ELIDED.load(Ordering::Relaxed),
        fb_rtv_dsv: STATS_FB_RTV_DSV.load(Ordering::Relaxed),
        fb_tex_barrier: STATS_FB_TEX_BARRIER.load(Ordering::Relaxed),
        fb_mesh_pso: STATS_FB_MESH_PSO.load(Ordering::Relaxed),
        fb_dispatch_mesh: STATS_FB_DISPATCH_MESH.load(Ordering::Relaxed),
        fb_copy_clear: STATS_FB_COPY_CLEAR.load(Ordering::Relaxed),
        fb_indirect: STATS_FB_INDIRECT.load(Ordering::Relaxed),
        fb_state: STATS_FB_STATE.load(Ordering::Relaxed),
        fb_other: STATS_FB_OTHER.load(Ordering::Relaxed),
        baphomet_loose_splits: STATS_BAPHOMET_LOOSE_SPLITS.load(Ordering::Relaxed),
        baphomet_inline_labels: STATS_BAPHOMET_INLINE_LABELS.load(Ordering::Relaxed),
    }
}

#[inline]
pub(crate) fn record_pod_physical_lists_submitted(count: u64) {
    if count > 0 {
        STATS_POD_PHYSICAL_LISTS_SUBMITTED.fetch_add(count, Ordering::Relaxed);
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

/// Sentinel representing an unset/absent unified 0-based handle inside
/// [`PodReplayResources`] and [`PhysicalPipelineState`] (so index `0` is valid).
pub(crate) const POD_HANDLE_NONE: u64 = u64::MAX;

/// `BindTableOp::heap_kind` tags for root descriptor tables and inline root views.
pub(crate) const BIND_GFX_TABLE: u16 = 0;
pub(crate) const BIND_CMP_TABLE: u16 = 1;
pub(crate) const BIND_GFX_CBV: u16 = 0x20;
pub(crate) const BIND_CMP_CBV: u16 = 0x21;
pub(crate) const BIND_GFX_SRV: u16 = 0x22;
pub(crate) const BIND_CMP_SRV: u16 = 0x23;
pub(crate) const BIND_GFX_UAV: u16 = 0x24;
pub(crate) const BIND_CMP_UAV: u16 = 0x25;

/// `RootConstOp::stage_mask` tags selecting graphics vs compute root constants.
pub(crate) const ROOT_STAGE_GFX: u32 = 0;
pub(crate) const ROOT_STAGE_CMP: u32 = 1;

/// Lazy slab capacity for per-list POD capture (`8 KiB`, allocated on first op).
const LIST_POD_CHUNK_BYTES: usize = 8 << 10;
const POD_LIST_SHARD_COUNT: usize = 64;

/// Deterministic zero-padding key deduplicating `(ID3D12Resource*, RTV/DSV/UAV desc)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ViewSnapshotKey {
    pub(crate) raw_res: usize,
    pub(crate) has_desc: bool,
    pub(crate) desc_words: [u32; 8],
}

pub(crate) fn rtv_snapshot_key(
    res: Option<&ID3D12Resource>,
    desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
) -> ViewSnapshotKey {
    let raw_res = res.map_or(0, |r| r.as_raw() as usize);
    let Some(d) = desc else {
        return ViewSnapshotKey { raw_res, has_desc: false, desc_words: [0; 8] };
    };
    let mut w = [d.Format.0 as u32, d.ViewDimension.0 as u32, 0, 0, 0, 0, 0, 0];
    // SAFETY: read strictly the active union variant identified by `ViewDimension`.
    unsafe {
        match d.ViewDimension {
            D3D12_RTV_DIMENSION_BUFFER => {
                w[2] = d.Anonymous.Buffer.FirstElement as u32;
                w[3] = (d.Anonymous.Buffer.FirstElement >> 32) as u32;
                w[4] = d.Anonymous.Buffer.NumElements;
            }
            D3D12_RTV_DIMENSION_TEXTURE1D => {
                w[2] = d.Anonymous.Texture1D.MipSlice;
            }
            D3D12_RTV_DIMENSION_TEXTURE1DARRAY => {
                w[2] = d.Anonymous.Texture1DArray.MipSlice;
                w[3] = d.Anonymous.Texture1DArray.FirstArraySlice;
                w[4] = d.Anonymous.Texture1DArray.ArraySize;
            }
            D3D12_RTV_DIMENSION_TEXTURE2D => {
                w[2] = d.Anonymous.Texture2D.MipSlice;
                w[3] = d.Anonymous.Texture2D.PlaneSlice;
            }
            D3D12_RTV_DIMENSION_TEXTURE2DARRAY => {
                w[2] = d.Anonymous.Texture2DArray.MipSlice;
                w[3] = d.Anonymous.Texture2DArray.FirstArraySlice;
                w[4] = d.Anonymous.Texture2DArray.ArraySize;
                w[5] = d.Anonymous.Texture2DArray.PlaneSlice;
            }
            D3D12_RTV_DIMENSION_TEXTURE2DMS => {
                w[2] = d.Anonymous.Texture2DMS.UnusedField_NothingToDefine;
            }
            D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY => {
                w[2] = d.Anonymous.Texture2DMSArray.FirstArraySlice;
                w[3] = d.Anonymous.Texture2DMSArray.ArraySize;
            }
            D3D12_RTV_DIMENSION_TEXTURE3D => {
                w[2] = d.Anonymous.Texture3D.MipSlice;
                w[3] = d.Anonymous.Texture3D.FirstWSlice;
                w[4] = d.Anonymous.Texture3D.WSize;
            }
            _ => {}
        }
    }
    ViewSnapshotKey { raw_res, has_desc: true, desc_words: w }
}

pub(crate) fn dsv_snapshot_key(
    res: &ID3D12Resource,
    desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
) -> ViewSnapshotKey {
    let raw_res = res.as_raw() as usize;
    let Some(d) = desc else {
        return ViewSnapshotKey { raw_res, has_desc: false, desc_words: [0; 8] };
    };
    let mut w = [d.Format.0 as u32, d.ViewDimension.0 as u32, d.Flags.0 as u32, 0, 0, 0, 0, 0];
    // SAFETY: read strictly the active union variant identified by `ViewDimension`.
    unsafe {
        match d.ViewDimension {
            D3D12_DSV_DIMENSION_TEXTURE1D => {
                w[3] = d.Anonymous.Texture1D.MipSlice;
            }
            D3D12_DSV_DIMENSION_TEXTURE1DARRAY => {
                w[3] = d.Anonymous.Texture1DArray.MipSlice;
                w[4] = d.Anonymous.Texture1DArray.FirstArraySlice;
                w[5] = d.Anonymous.Texture1DArray.ArraySize;
            }
            D3D12_DSV_DIMENSION_TEXTURE2D => {
                w[3] = d.Anonymous.Texture2D.MipSlice;
            }
            D3D12_DSV_DIMENSION_TEXTURE2DARRAY => {
                w[3] = d.Anonymous.Texture2DArray.MipSlice;
                w[4] = d.Anonymous.Texture2DArray.FirstArraySlice;
                w[5] = d.Anonymous.Texture2DArray.ArraySize;
            }
            D3D12_DSV_DIMENSION_TEXTURE2DMS => {
                w[3] = d.Anonymous.Texture2DMS.UnusedField_NothingToDefine;
            }
            D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY => {
                w[3] = d.Anonymous.Texture2DMSArray.FirstArraySlice;
                w[4] = d.Anonymous.Texture2DMSArray.ArraySize;
            }
            _ => {}
        }
    }
    ViewSnapshotKey { raw_res, has_desc: true, desc_words: w }
}

pub(crate) fn uav_snapshot_key(
    res: &ID3D12Resource,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> ViewSnapshotKey {
    let raw_res = res.as_raw() as usize;
    let Some(d) = desc else {
        return ViewSnapshotKey { raw_res, has_desc: false, desc_words: [0; 8] };
    };
    let mut w = [d.Format.0 as u32, d.ViewDimension.0 as u32, 0, 0, 0, 0, 0, 0];
    // SAFETY: read strictly the active union variant identified by `ViewDimension`.
    unsafe {
        match d.ViewDimension {
            D3D12_UAV_DIMENSION_BUFFER => {
                w[2] = d.Anonymous.Buffer.FirstElement as u32;
                w[3] = (d.Anonymous.Buffer.FirstElement >> 32) as u32;
                w[4] = d.Anonymous.Buffer.NumElements;
                w[5] = d.Anonymous.Buffer.StructureByteStride;
                w[6] = d.Anonymous.Buffer.CounterOffsetInBytes as u32;
                w[7] = d.Anonymous.Buffer.Flags.0 as u32;
            }
            D3D12_UAV_DIMENSION_TEXTURE1D => {
                w[2] = d.Anonymous.Texture1D.MipSlice;
            }
            D3D12_UAV_DIMENSION_TEXTURE1DARRAY => {
                w[2] = d.Anonymous.Texture1DArray.MipSlice;
                w[3] = d.Anonymous.Texture1DArray.FirstArraySlice;
                w[4] = d.Anonymous.Texture1DArray.ArraySize;
            }
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                w[2] = d.Anonymous.Texture2D.MipSlice;
                w[3] = d.Anonymous.Texture2D.PlaneSlice;
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                w[2] = d.Anonymous.Texture2DArray.MipSlice;
                w[3] = d.Anonymous.Texture2DArray.FirstArraySlice;
                w[4] = d.Anonymous.Texture2DArray.ArraySize;
                w[5] = d.Anonymous.Texture2DArray.PlaneSlice;
            }
            D3D12_UAV_DIMENSION_TEXTURE2DMS => {
                w[2] = d.Anonymous.Texture2DMS.UnusedField_NothingToDefine;
            }
            D3D12_UAV_DIMENSION_TEXTURE2DMSARRAY => {
                w[2] = d.Anonymous.Texture2DMSArray.FirstArraySlice;
                w[3] = d.Anonymous.Texture2DMSArray.ArraySize;
            }
            D3D12_UAV_DIMENSION_TEXTURE3D => {
                w[2] = d.Anonymous.Texture3D.MipSlice;
                w[3] = d.Anonymous.Texture3D.FirstWSlice;
                w[4] = d.Anonymous.Texture3D.WSize;
            }
            _ => {}
        }
    }
    ViewSnapshotKey { raw_res, has_desc: true, desc_words: w }
}

/// Per-`HostList` cross-thread POD recording capture keyed by `HostList::id()`.
///
/// Replaces the broken thread-local `TLS_LIST_STREAMS` (which dropped every
/// command list recorded on a worker thread and submitted on `larp-submit`)
/// without altering `HostList` size or touching `host.rs`. Zero heap memory is
/// allocated across all shards while `LARP_POD_FRAME_COMPILER=0`.
pub(crate) struct PodListCapture {
    pub(crate) stream: Option<PodStream>,
    pub(crate) res: PodReplayResources,
    pso_map: FastMap<usize, u64>,
    root_map: FastMap<usize, u64>,
    heap_map: FastMap<usize, u64>,
    resource_map: FastMap<usize, u64>,
    cmd_sig_map: FastMap<usize, u64>,
    query_heap_map: FastMap<usize, u64>,
    rtv_map: FastMap<ViewSnapshotKey, u64>,
    dsv_map: FastMap<ViewSnapshotKey, u64>,
    uav_map: FastMap<ViewSnapshotKey, u64>,
    pub(crate) fallback: bool,
    pub(crate) sealed: bool,
    pub(crate) materialized: bool,
    pub(crate) pod_skipped_com: bool,
    from_shard: bool,
}

impl PodListCapture {
    fn new(queue_id: u32, list_id: u64) -> Self {
        Self {
            stream: Some(PodStream::new(LIST_POD_CHUNK_BYTES, 0, queue_id, list_id)),
            res: PodReplayResources::default(),
            pso_map: FastMap::default(),
            root_map: FastMap::default(),
            heap_map: FastMap::default(),
            resource_map: FastMap::default(),
            cmd_sig_map: FastMap::default(),
            query_heap_map: FastMap::default(),
            rtv_map: FastMap::default(),
            dsv_map: FastMap::default(),
            uav_map: FastMap::default(),
            fallback: false,
            sealed: false,
            materialized: false,
            pod_skipped_com: super::cmd_sink::skip_worker_com_enabled(),
            from_shard: false,
        }
    }

    fn new_fallback() -> Self {
        Self {
            stream: None,
            res: PodReplayResources::default(),
            pso_map: FastMap::default(),
            root_map: FastMap::default(),
            heap_map: FastMap::default(),
            resource_map: FastMap::default(),
            cmd_sig_map: FastMap::default(),
            query_heap_map: FastMap::default(),
            rtv_map: FastMap::default(),
            dsv_map: FastMap::default(),
            uav_map: FastMap::default(),
            fallback: true,
            sealed: false,
            materialized: false,
            pod_skipped_com: false,
            from_shard: false,
        }
    }

    #[inline]
    fn reset_for_reuse(&mut self, queue_id: u32, list_id: u64, fallback: bool) {
        self.stream = if fallback {
            None
        } else {
            Some(PodStream::new(LIST_POD_CHUNK_BYTES, 0, queue_id, list_id))
        };
        self.res = PodReplayResources::default();
        self.pso_map.clear();
        self.root_map.clear();
        self.heap_map.clear();
        self.resource_map.clear();
        self.cmd_sig_map.clear();
        self.query_heap_map.clear();
        self.rtv_map.clear();
        self.dsv_map.clear();
        self.uav_map.clear();
        self.fallback = fallback;
        self.sealed = false;
        self.materialized = false;
        self.pod_skipped_com = !fallback && super::cmd_sink::skip_worker_com_enabled();
        self.from_shard = false;
    }

    #[inline]
    fn clear_for_spare(&mut self) {
        self.stream = None;
        self.res = PodReplayResources::default();
        self.pso_map.clear();
        self.root_map.clear();
        self.heap_map.clear();
        self.resource_map.clear();
        self.cmd_sig_map.clear();
        self.query_heap_map.clear();
        self.rtv_map.clear();
        self.dsv_map.clear();
        self.uav_map.clear();
        self.fallback = false;
        self.sealed = false;
        self.materialized = false;
        self.pod_skipped_com = false;
        self.from_shard = false;
    }

    #[inline]
    fn ensure_stream(&mut self, queue_id: u32, list_id: u64) -> &mut PodStream {
        self.stream
            .get_or_insert_with(|| PodStream::new(LIST_POD_CHUNK_BYTES, 0, queue_id, list_id))
    }

    #[inline]
    fn intern_pso(&mut self, pso: &ID3D12PipelineState) -> u64 {
        let key = pso.as_raw() as usize;
        if let Some(&idx) = self.pso_map.get(&key) {
            return idx;
        }
        let idx = self.res.psos.len() as u64;
        self.res.psos.push(pso.clone());
        self.pso_map.insert(key, idx);
        idx
    }

    #[inline]
    fn intern_root(&mut self, root: &ID3D12RootSignature) -> u64 {
        let key = root.as_raw() as usize;
        if let Some(&idx) = self.root_map.get(&key) {
            return idx;
        }
        let idx = self.res.root_sigs.len() as u64;
        self.res.root_sigs.push(root.clone());
        self.root_map.insert(key, idx);
        idx
    }

    #[inline]
    fn intern_heap(&mut self, heap: &ID3D12DescriptorHeap) -> u64 {
        let key = heap.as_raw() as usize;
        if let Some(&idx) = self.heap_map.get(&key) {
            return idx;
        }
        let idx = self.res.heaps.len() as u64;
        self.res.heaps.push(heap.clone());
        self.heap_map.insert(key, idx);
        idx
    }

    #[inline]
    fn intern_resource(&mut self, res: &ID3D12Resource) -> u64 {
        let key = res.as_raw() as usize;
        if let Some(&idx) = self.resource_map.get(&key) {
            return idx;
        }
        let idx = self.res.resources.len() as u64;
        self.res.resources.push(res.clone());
        self.resource_map.insert(key, idx);
        idx
    }

    #[inline]
    fn intern_cmd_sig(&mut self, sig: &ID3D12CommandSignature) -> u64 {
        let key = sig.as_raw() as usize;
        if let Some(&idx) = self.cmd_sig_map.get(&key) {
            return idx;
        }
        let idx = self.res.cmd_sigs.len() as u64;
        self.res.cmd_sigs.push(sig.clone());
        self.cmd_sig_map.insert(key, idx);
        idx
    }

    #[inline]
    fn intern_query_heap(&mut self, heap: &ID3D12QueryHeap) -> u64 {
        let key = heap.as_raw() as usize;
        if !self.query_heap_map.contains_key(&key) {
            let idx = self.res.query_heaps.len() as u64;
            self.res.query_heaps.push(heap.clone());
            self.query_heap_map.insert(key, idx);
        }
        // Return the pinned raw COM pointer so `OffsetRemap` sub-slices never mis-index.
        key as u64
    }

    #[inline]
    fn intern_rtv(
        &mut self,
        res: Option<&ID3D12Resource>,
        desc: Option<D3D12_RENDER_TARGET_VIEW_DESC>,
    ) -> u64 {
        let key = rtv_snapshot_key(res, desc.as_ref());
        if let Some(&idx) = self.rtv_map.get(&key) {
            return idx;
        }
        let idx = self.res.rtv_snapshots.len() as u64;
        self.res.rtv_snapshots.push(RtvSnapshot { resource: res.cloned(), desc });
        self.rtv_map.insert(key, idx);
        idx
    }

    #[inline]
    fn intern_dsv(
        &mut self,
        res: &ID3D12Resource,
        desc: Option<D3D12_DEPTH_STENCIL_VIEW_DESC>,
    ) -> u64 {
        let key = dsv_snapshot_key(res, desc.as_ref());
        if let Some(&idx) = self.dsv_map.get(&key) {
            return idx;
        }
        let idx = self.res.dsv_snapshots.len() as u64;
        self.res.dsv_snapshots.push(DsvSnapshot { resource: res.clone(), desc });
        self.dsv_map.insert(key, idx);
        idx
    }

    #[inline]
    fn intern_uav(
        &mut self,
        res: &ID3D12Resource,
        desc: Option<D3D12_UNORDERED_ACCESS_VIEW_DESC>,
    ) -> u64 {
        let key = uav_snapshot_key(res, desc.as_ref());
        if let Some(&idx) = self.uav_map.get(&key) {
            return idx;
        }
        let idx = self.res.uav_snapshots.len() as u64;
        self.res.uav_snapshots.push(UavSnapshot { resource: res.clone(), desc });
        self.uav_map.insert(key, idx);
        idx
    }

    #[track_caller]
    #[inline]
    fn mark_fallback(&mut self, reason: PodFallbackReason) {
        if !self.fallback {
            if self.pod_skipped_com
                && !self.materialized
                && self.stream.as_ref().is_some_and(|s| !s.is_empty())
            {
                static WARNED: std::sync::Once = std::sync::Once::new();
                WARNED.call_once(|| {
                    tracing::warn!(
                        target: "larp_gpu::frame_compiler",
                        reason = ?reason,
                        "frame_compiler: PodOnly list marked fallback without prefix materialization (caller must use cmd_sink::materialize_prefix_for_fallback)"
                    );
                });
            }
            self.fallback = true;
            self.pod_skipped_com = false;
            self.stream = None;
            self.res = PodReplayResources::default();
            self.pso_map.clear();
            self.root_map.clear();
            self.heap_map.clear();
            self.resource_map.clear();
            self.cmd_sig_map.clear();
            self.query_heap_map.clear();
            self.rtv_map.clear();
            self.dsv_map.clear();
            self.uav_map.clear();
            STATS_POD_FALLBACK_LISTS.fetch_add(1, Ordering::Relaxed);
            bump_fallback_reason(reason);
        }
    }
}

enum ShardPodEntry {
    Active(Box<PodListCapture>),
    Sealed(PodStream, std::sync::Arc<PodReplayResources>, bool),
    Fallback,
}

static POD_LIST_SHARDS: [Mutex<Option<FastMap<u64, ShardPodEntry>>>; POD_LIST_SHARD_COUNT] =
    [const { Mutex::new(None) }; POD_LIST_SHARD_COUNT];
static POD_SHARD_COUNTS: [AtomicUsize; POD_LIST_SHARD_COUNT] =
    [const { AtomicUsize::new(0) }; POD_LIST_SHARD_COUNT];

#[inline(always)]
fn pod_shard_idx(list_id: u64) -> usize {
    (((list_id.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 58) as usize) & (POD_LIST_SHARD_COUNT - 1)
}

#[inline(always)]
fn pod_shard(idx: usize) -> &'static Mutex<Option<FastMap<u64, ShardPodEntry>>> {
    &POD_LIST_SHARDS[idx]
}

fn shard_insert(list_id: u64, entry: ShardPodEntry) {
    let idx = pod_shard_idx(list_id);
    let mut guard = pod_shard(idx).lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(FastMap::default);
    map.insert(list_id, entry);
    POD_SHARD_COUNTS[idx].store(map.len(), Ordering::Release);
}

fn shard_remove(list_id: u64) -> Option<ShardPodEntry> {
    let idx = pod_shard_idx(list_id);
    if POD_SHARD_COUNTS[idx].load(Ordering::Acquire) == 0 {
        return None;
    }
    let mut guard = pod_shard(idx).lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.as_mut()?;
    let removed = map.remove(&list_id);
    if removed.is_some() {
        POD_SHARD_COUNTS[idx].store(map.len(), Ordering::Release);
    }
    removed
}

struct TlsBarrierScratch {
    globals: Vec<D3D12_GLOBAL_BARRIER>,
    buffers: Vec<D3D12_BUFFER_BARRIER>,
    textures: Vec<D3D12_TEXTURE_BARRIER>,
}

impl TlsBarrierScratch {
    fn new() -> Self {
        Self {
            globals: Vec::new(),
            buffers: Vec::new(),
            textures: Vec::new(),
        }
    }
}

struct TlsPodCache {
    slots: [Option<(u64, Box<PodListCapture>)>; 2],
    next_evict: usize,
    spare: Option<Box<PodListCapture>>,
    barrier_scratch: TlsBarrierScratch,
}

impl TlsPodCache {
    fn new() -> Self {
        Self {
            slots: [None, None],
            next_evict: 0,
            spare: None,
            barrier_scratch: TlsBarrierScratch::new(),
        }
    }

    #[inline(always)]
    fn find_slot(&self, list_id: u64) -> Option<usize> {
        if let Some((id, _)) = self.slots[0].as_ref()
            && *id == list_id
        {
            return Some(0);
        }
        if let Some((id, _)) = self.slots[1].as_ref()
            && *id == list_id
        {
            return Some(1);
        }
        None
    }

    #[inline]
    fn alloc_capture(&mut self, queue_id: u32, list_id: u64, fallback: bool) -> Box<PodListCapture> {
        if let Some(mut spare) = self.spare.take() {
            spare.reset_for_reuse(queue_id, list_id, fallback);
            spare
        } else if fallback {
            Box::new(PodListCapture::new_fallback())
        } else {
            Box::new(PodListCapture::new(queue_id, list_id))
        }
    }

    #[inline]
    fn recycle_capture(&mut self, mut cap: Box<PodListCapture>) {
        if self.spare.is_none() {
            cap.clear_for_spare();
            self.spare = Some(cap);
        }
    }

    #[cold]
    #[inline(never)]
    fn insert_slot(&mut self, list_id: u64, cap: Box<PodListCapture>) -> usize {
        let idx = if self.slots[0].is_none() {
            0
        } else if self.slots[1].is_none() {
            1
        } else {
            let evict = self.next_evict & 1;
            self.next_evict ^= 1;
            if let Some((old_id, old_cap)) = self.slots[evict].take() {
                flush_evicted_capture(old_id, old_cap);
            }
            evict
        };
        self.slots[idx] = Some((list_id, cap));
        idx
    }

    #[cold]
    #[inline(never)]
    fn load_into_tls(&mut self, list_id: u64, queue_id: u32) -> usize {
        if let Some(existing) = shard_remove(list_id) {
            let cap = match existing {
                ShardPodEntry::Active(mut cap) => {
                    cap.from_shard = true;
                    cap
                }
                ShardPodEntry::Sealed(stream, res, pod_skipped_com) => {
                    let idx = pod_shard_idx(list_id);
                    let mut guard = pod_shard(idx).lock().unwrap_or_else(|e| e.into_inner());
                    let map = guard.get_or_insert_with(FastMap::default);
                    map.insert(list_id, ShardPodEntry::Sealed(stream, res, pod_skipped_com));
                    POD_SHARD_COUNTS[idx].store(map.len(), Ordering::Release);
                    let mut cap = self.alloc_capture(queue_id, list_id, false);
                    cap.sealed = true;
                    cap.pod_skipped_com = pod_skipped_com;
                    cap.from_shard = true;
                    cap
                }
                ShardPodEntry::Fallback => {
                    let mut cap = self.alloc_capture(queue_id, list_id, true);
                    cap.from_shard = true;
                    cap
                }
            };
            return self.insert_slot(list_id, cap);
        }
        let cap = self.alloc_capture(queue_id, list_id, false);
        self.insert_slot(list_id, cap)
    }
}

fn flush_evicted_capture(list_id: u64, cap: Box<PodListCapture>) {
    if cap.sealed {
        return;
    }
    if cap.fallback {
        shard_insert(list_id, ShardPodEntry::Fallback);
    } else {
        shard_insert(list_id, ShardPodEntry::Active(cap));
    }
}

impl Drop for TlsPodCache {
    fn drop(&mut self) {
        for slot in &mut self.slots {
            if let Some((id, cap)) = slot.take() {
                flush_evicted_capture(id, cap);
            }
        }
    }
}

thread_local! {
    static TLS_POD_CACHE: RefCell<TlsPodCache> = RefCell::new(TlsPodCache::new());
}

/// Zero-mutex fast check for whether `list_id` is already marked fallback/sealed
/// in the recording thread's TLS cache. Lets hot callers (e.g. Enhanced Barrier
/// capture) skip all preparation work for already-fallen-back lists.
#[inline(always)]
pub(crate) fn is_list_fallback_fast(list_id: u64) -> bool {
    TLS_POD_CACHE
        .try_with(|cell| {
            let cache = cell.borrow();
            cache
                .find_slot(list_id)
                .and_then(|idx| cache.slots[idx].as_ref())
                .is_some_and(|(_, cap)| cap.fallback || cap.sealed)
        })
        .unwrap_or(false)
}

#[inline(always)]
fn with_active_capture(
    list_id: u64,
    queue_id: u32,
    f: impl FnOnce(&mut PodListCapture),
) {
    let _ = TLS_POD_CACHE.try_with(|cell| {
        let mut cache = cell.borrow_mut();
        let idx = match cache.find_slot(list_id) {
            Some(i) => i,
            None => cache.load_into_tls(list_id, queue_id),
        };
        let entry = &mut cache.slots[idx].as_mut().unwrap().1;
        if entry.fallback || entry.sealed {
            return;
        }
        f(entry);
    });
}

#[inline(always)]
fn with_active_capture_and_scratch(
    list_id: u64,
    queue_id: u32,
    f: impl FnOnce(&mut PodListCapture, &mut TlsBarrierScratch),
) {
    let _ = TLS_POD_CACHE.try_with(|cell| {
        let mut cache = cell.borrow_mut();
        let idx = match cache.find_slot(list_id) {
            Some(i) => i,
            None => cache.load_into_tls(list_id, queue_id),
        };
        let TlsPodCache { slots, barrier_scratch, .. } = &mut *cache;
        let entry = &mut slots[idx].as_mut().unwrap().1;
        if entry.fallback || entry.sealed {
            return;
        }
        f(entry, barrier_scratch);
    });
}

/// Marks `list_id` fail-closed so `Host::submit` keeps its original native
/// `ID3D12CommandList` verbatim (100% visual correctness on unsupported ops).
#[track_caller]
#[inline(always)]
pub(crate) fn mark_pod_fallback(list_id: u64) {
    mark_pod_fallback_reason(list_id, PodFallbackReason::Other);
}

/// Marks `list_id` fail-closed with a categorized Stage 0 fallback reason.
#[track_caller]
#[inline(always)]
pub(crate) fn mark_pod_fallback_reason(list_id: u64, reason: PodFallbackReason) {
    if !enabled() {
        return;
    }
    mark_pod_fallback_slow(list_id, reason);
}

#[track_caller]
#[cold]
#[inline(never)]
fn mark_pod_fallback_slow(list_id: u64, reason: PodFallbackReason) {
    let handled_in_tls = TLS_POD_CACHE
        .try_with(|cell| {
            let mut cache = cell.borrow_mut();
            if let Some(idx) = cache.find_slot(list_id) {
                let entry = &mut cache.slots[idx].as_mut().unwrap().1;
                if entry.sealed {
                    // Rare post-seal fallback: invalidate the published shard entry too.
                    return false;
                }
                entry.mark_fallback(reason);
                return true;
            }
            // Check shard only if non-empty; otherwise place fallback directly in TLS
            // so all subsequent ops on this thread hit TLS with zero mutex locks.
            let shard_idx = pod_shard_idx(list_id);
            if POD_SHARD_COUNTS[shard_idx].load(Ordering::Acquire) == 0 {
                STATS_POD_FALLBACK_LISTS.fetch_add(1, Ordering::Relaxed);
                bump_fallback_reason(reason);
                let cap = cache.alloc_capture(0, list_id, true);
                cache.insert_slot(list_id, cap);
                return true;
            }
            false
        })
        .unwrap_or(false);
    if handled_in_tls {
        return;
    }

    let shard_idx = pod_shard_idx(list_id);
    let mut guard = pod_shard(shard_idx).lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(FastMap::default);
    match map.get_mut(&list_id) {
        Some(ShardPodEntry::Active(entry)) => {
            entry.mark_fallback(reason);
        }
        Some(ShardPodEntry::Fallback) => {}
        Some(ShardPodEntry::Sealed(_, _, _)) => {
            STATS_POD_FALLBACK_LISTS.fetch_add(1, Ordering::Relaxed);
            bump_fallback_reason(reason);
            map.insert(list_id, ShardPodEntry::Fallback);
        }
        None => {
            STATS_POD_FALLBACK_LISTS.fetch_add(1, Ordering::Relaxed);
            bump_fallback_reason(reason);
            drop(guard);
            let _ = TLS_POD_CACHE.try_with(|cell| {
                let mut cache = cell.borrow_mut();
                let cap = cache.alloc_capture(0, list_id, true);
                cache.insert_slot(list_id, cap);
            });
            return;
        }
    }
    POD_SHARD_COUNTS[shard_idx].store(map.len(), Ordering::Release);
}

/// Seals a finished list's POD capture on `Close()`/`detach` (idempotent).
/// Increments `pod_recorded_lists` once per non-empty, non-fallback list.
/// When `DirectSegmentedRecorder` is active with `LARP_POD_FRAME_COMPILER=0`,
/// still consumes Baphomet TLS bits so `Host::submit` sees real Baphomet markers.
#[inline(always)]
pub(crate) fn seal_list_stream(list_id: u64) {
    if !enabled() {
        if super::direct_recorder::enabled() && baphomet_enabled() {
            seal_baphomet_flags_only(list_id);
        }
        return;
    }
    seal_list_stream_slow(list_id);
}

#[inline(never)]
fn seal_baphomet_flags_only(list_id: u64) {
    let baph_loose = consume_baphomet_loose_split();
    let baph_unawaited = consume_unawaited_label_word();
    let baph_bits = (u8::from(baph_unawaited) * BAPH_BIT_UNAWAITED_LABEL)
        | (u8::from(baph_loose) * BAPH_BIT_LOOSE_SPLIT);
    if baph_bits != 0 {
        baphomet_flags_insert(list_id, baph_bits);
    }
}

#[inline(never)]
fn seal_list_stream_slow(list_id: u64) {
    let baph_loose = consume_baphomet_loose_split();
    let baph_unawaited = consume_unawaited_label_word();
    let baph_bits = (u8::from(baph_unawaited) * BAPH_BIT_UNAWAITED_LABEL)
        | (u8::from(baph_loose) * BAPH_BIT_LOOSE_SPLIT);
    if baph_bits != 0 {
        baphomet_flags_insert(list_id, baph_bits);
    }
    let taken_from_tls = TLS_POD_CACHE
        .try_with(|cell| {
            let mut cache = cell.borrow_mut();
            let slot_idx = cache.find_slot(list_id)?;
            let (_, mut cap) = cache.slots[slot_idx].take()?;
            if cap.sealed {
                cache.recycle_capture(cap);
                return Some(None);
            }
            if cap.fallback {
                let from_shard = cap.from_shard;
                cache.recycle_capture(cap);
                if from_shard {
                    let _ = shard_remove(list_id);
                }
                return Some(None);
            }
            let stream = cap.stream.take();
            if let Some(s) = stream
                && !s.is_empty()
            {
                let pod_skipped_com = cap.pod_skipped_com;
                let res = std::sync::Arc::new(std::mem::take(&mut cap.res));
                cache.recycle_capture(cap);
                STATS_POD_RECORDED_LISTS.fetch_add(1, Ordering::Relaxed);
                return Some(Some((s, res, pod_skipped_com)));
            }
            let from_shard = cap.from_shard;
            cache.recycle_capture(cap);
            if from_shard {
                let _ = shard_remove(list_id);
            }
            Some(None)
        })
        .ok()
        .flatten();

    if let Some(sealed) = taken_from_tls {
        if let Some((stream, res, pod_skipped_com)) = sealed {
            shard_insert(list_id, ShardPodEntry::Sealed(stream, res, pod_skipped_com));
        }
        return;
    }

    let shard_idx = pod_shard_idx(list_id);
    if POD_SHARD_COUNTS[shard_idx].load(Ordering::Acquire) == 0 {
        return;
    }
    let mut guard = pod_shard(shard_idx).lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = guard.as_mut() else {
        return;
    };
    let should_promote = matches!(map.get(&list_id), Some(ShardPodEntry::Active(_)));
    if !should_promote {
        return;
    }
    let Some(ShardPodEntry::Active(mut cap)) = map.remove(&list_id) else {
        return;
    };
    if !cap.fallback
        && !cap.sealed
        && let Some(stream) = cap.stream.take()
        && !stream.is_empty()
    {
        STATS_POD_RECORDED_LISTS.fetch_add(1, Ordering::Relaxed);
        let pod_skipped_com = cap.pod_skipped_com;
        let res = std::sync::Arc::new(std::mem::take(&mut cap.res));
        map.insert(list_id, ShardPodEntry::Sealed(stream, res, pod_skipped_com));
    }
    POD_SHARD_COUNTS[shard_idx].store(map.len(), Ordering::Release);
}

/// Result of atomically transitioning a `PodOnly` list into fallback for
/// single-shot prefix materialization (`cmd_sink::materialize_prefix_for_fallback`).
pub(crate) enum MaterializeTake {
    Prefix { stream: Option<PodStream>, res: PodReplayResources },
    AlreadyMaterialized,
    AlreadySealed,
}

/// Atomically marks `list_id` fallen back + `materialized = true` and extracts
/// its captured `(stream, res)` prefix ONCE so `cmd_sink` can replay prior
/// `PodOnly` ops onto the native `ID3D12GraphicsCommandList7`.
#[track_caller]
#[inline(never)]
pub(crate) fn take_capture_for_materialization(
    list_id: u64,
    reason: PodFallbackReason,
) -> MaterializeTake {
    let from_tls = TLS_POD_CACHE
        .try_with(|cell| {
            let mut cache = cell.borrow_mut();
            if let Some(idx) = cache.find_slot(list_id) {
                let entry = &mut cache.slots[idx].as_mut().unwrap().1;
                if entry.sealed {
                    return Some(MaterializeTake::AlreadySealed);
                }
                if entry.fallback || entry.materialized {
                    return Some(MaterializeTake::AlreadyMaterialized);
                }
                let stream = entry.stream.take();
                let res = std::mem::take(&mut entry.res);
                entry.pod_skipped_com = false;
                entry.materialized = true;
                entry.mark_fallback(reason);
                return Some(MaterializeTake::Prefix { stream, res });
            }
            let shard_idx = pod_shard_idx(list_id);
            if POD_SHARD_COUNTS[shard_idx].load(Ordering::Acquire) == 0 {
                STATS_POD_FALLBACK_LISTS.fetch_add(1, Ordering::Relaxed);
                bump_fallback_reason(reason);
                let mut cap = cache.alloc_capture(0, list_id, true);
                cap.materialized = true;
                cache.insert_slot(list_id, cap);
                return Some(MaterializeTake::Prefix {
                    stream: None,
                    res: PodReplayResources::default(),
                });
            }
            None
        })
        .ok()
        .flatten();
    if let Some(res) = from_tls {
        return res;
    }

    let shard_idx = pod_shard_idx(list_id);
    let mut guard = pod_shard(shard_idx).lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(FastMap::default);
    let taken = match map.get_mut(&list_id) {
        Some(ShardPodEntry::Active(entry)) => {
            if entry.sealed {
                MaterializeTake::AlreadySealed
            } else if entry.fallback || entry.materialized {
                MaterializeTake::AlreadyMaterialized
            } else {
                let stream = entry.stream.take();
                let res = std::mem::take(&mut entry.res);
                entry.pod_skipped_com = false;
                entry.materialized = true;
                entry.mark_fallback(reason);
                map.insert(list_id, ShardPodEntry::Fallback);
                MaterializeTake::Prefix { stream, res }
            }
        }
        Some(ShardPodEntry::Fallback) => MaterializeTake::AlreadyMaterialized,
        Some(ShardPodEntry::Sealed(_, _, _)) => {
            STATS_POD_FALLBACK_LISTS.fetch_add(1, Ordering::Relaxed);
            bump_fallback_reason(reason);
            map.insert(list_id, ShardPodEntry::Fallback);
            MaterializeTake::AlreadySealed
        }
        None => {
            STATS_POD_FALLBACK_LISTS.fetch_add(1, Ordering::Relaxed);
            bump_fallback_reason(reason);
            drop(guard);
            let _ = TLS_POD_CACHE.try_with(|cell| {
                let mut cache = cell.borrow_mut();
                let mut cap = cache.alloc_capture(0, list_id, true);
                cap.materialized = true;
                cache.insert_slot(list_id, cap);
            });
            return MaterializeTake::Prefix {
                stream: None,
                res: PodReplayResources::default(),
            };
        }
    };
    POD_SHARD_COUNTS[shard_idx].store(map.len(), Ordering::Release);
    taken
}

#[cfg(test)]
pub(crate) static TEST_POD_STATS_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
pub(crate) fn clear_list_stream_for_test(list_id: u64) {
    clear_list_stream_slow(list_id);
}

#[cfg(test)]
pub(crate) fn mark_pod_fallback_for_test(list_id: u64, reason: PodFallbackReason) {
    mark_pod_fallback_slow(list_id, reason);
}

#[cfg(test)]
pub(crate) fn take_list_stream_for_test(
    list_id: u64,
) -> Option<(PodStream, std::sync::Arc<PodReplayResources>)> {
    take_list_stream_with_res_inner(list_id)
}

#[cfg(test)]
pub(crate) fn record_test_prefix_ops(
    list_id: u64,
    queue_id: u32,
    states: &[StateBindOp<'_>],
    draws: &[DrawOp],
) {
    with_active_capture(list_id, queue_id, |entry| {
        let stream = entry.ensure_stream(queue_id, list_id);
        let mut w = PodStreamWriter::new(stream);
        for &s in states {
            write_state_bind(&mut w, s);
        }
        for &d in draws {
            w.write_draw(d, 0, &[]);
        }
    });
}

/// Clears any unsubmitted or abandoned POD capture on `Reset()`/`Drop`/`release`.
#[inline(always)]
pub(crate) fn clear_list_stream(list_id: u64) {
    if POD_FRAME_COMPILER_CACHE.load(Ordering::Relaxed) != 2 {
        if super::direct_recorder::enabled() && baphomet_enabled() {
            baphomet_flags_remove(list_id);
        }
        return;
    }
    clear_list_stream_slow(list_id);
}

#[inline(never)]
fn clear_list_stream_slow(list_id: u64) {
    super::pod_replay::release_materialized_resources(list_id);
    baphomet_flags_remove(list_id);
    let mut skip_shard = false;
    let _ = TLS_POD_CACHE.try_with(|cell| {
        let mut cache = cell.borrow_mut();
        if let Some(slot_idx) = cache.find_slot(list_id)
            && let Some((_, cap)) = cache.slots[slot_idx].take()
        {
            skip_shard = !cap.from_shard && !cap.sealed;
            cache.recycle_capture(cap);
        }
    });
    if skip_shard {
        return;
    }
    let _ = shard_remove(list_id);
}

fn take_list_stream_with_res_inner(
    list_id: u64,
) -> Option<(PodStream, std::sync::Arc<PodReplayResources>)> {
    let from_tls = TLS_POD_CACHE
        .try_with(|cell| {
            let mut cache = cell.borrow_mut();
            let slot_idx = cache.find_slot(list_id)?;
            let (_, mut cap) = cache.slots[slot_idx].take()?;
            if cap.fallback {
                let from_shard = cap.from_shard;
                cache.recycle_capture(cap);
                if from_shard {
                    let _ = shard_remove(list_id);
                }
                return Some(None);
            }
            if cap.sealed {
                // Sealed stub in TLS; real stream lives in shard.
                cache.recycle_capture(cap);
                return None;
            }
            let stream = cap.stream.take();
            if let Some(s) = stream
                && !s.is_empty()
            {
                let res = std::sync::Arc::new(std::mem::take(&mut cap.res));
                cache.recycle_capture(cap);
                STATS_POD_RECORDED_LISTS.fetch_add(1, Ordering::Relaxed);
                return Some(Some((s, res)));
            }
            cache.recycle_capture(cap);
            Some(None)
        })
        .ok()
        .flatten();
    if let Some(res) = from_tls {
        return res;
    }

    match shard_remove(list_id)? {
        ShardPodEntry::Sealed(stream, res, _) => Some((stream, res)),
        ShardPodEntry::Active(mut cap) => {
            if cap.fallback {
                return None;
            }
            let stream = cap.stream.take()?;
            if stream.is_empty() {
                return None;
            }
            if !cap.sealed {
                STATS_POD_RECORDED_LISTS.fetch_add(1, Ordering::Relaxed);
            }
            Some((stream, std::sync::Arc::new(std::mem::take(&mut cap.res))))
        }
        ShardPodEntry::Fallback => None,
    }
}

/// Takes a cross-thread captured `(PodStream, Arc<PodReplayResources>)` for
/// `list_id`, returning `None` if fallback, empty, or absent.
#[inline(always)]
pub(crate) fn take_list_stream_with_res(
    list_id: u64,
) -> Option<(PodStream, std::sync::Arc<PodReplayResources>)> {
    if POD_FRAME_COMPILER_CACHE.load(Ordering::Relaxed) != 2 {
        return None;
    }
    take_list_stream_with_res_inner(list_id)
}

/// Checks whether `list_id` holds a non-fallback, non-empty captured POD stream.
#[inline(always)]
pub(crate) fn has_list_pod_stream(list_id: u64) -> bool {
    if POD_FRAME_COMPILER_CACHE.load(Ordering::Relaxed) != 2 {
        return false;
    }
    let tls_state = TLS_POD_CACHE
        .try_with(|cell| {
            let cache = cell.borrow();
            let slot_idx = cache.find_slot(list_id)?;
            let (_, cap) = cache.slots[slot_idx].as_ref()?;
            if cap.sealed {
                return None;
            }
            Some(!cap.fallback && cap.stream.as_ref().is_some_and(|s| !s.is_empty()))
        })
        .ok()
        .flatten();
    if let Some(has) = tls_state {
        return has;
    }
    let shard_idx = pod_shard_idx(list_id);
    if POD_SHARD_COUNTS[shard_idx].load(Ordering::Acquire) == 0 {
        return false;
    }
    let guard = pod_shard(shard_idx).lock().unwrap_or_else(|e| e.into_inner());
    match guard.as_ref().and_then(|m| m.get(&list_id)) {
        Some(ShardPodEntry::Sealed(_, _, _)) => true,
        Some(ShardPodEntry::Active(e)) => {
            !e.fallback && e.stream.as_ref().is_some_and(|s| !s.is_empty())
        }
        _ => false,
    }
}

/// Returns `true` iff `list_id` holds a non-fallback, non-materialized POD
/// capture recorded with worker COM skipping active (`PodOnly` mode), meaning
/// its native `ID3D12CommandList` MUST NOT be submitted without replaying its
/// [`PodStream`] (`min_run = 1`).
#[inline(always)]
pub(crate) fn is_list_pod_only(list_id: u64) -> bool {
    if POD_FRAME_COMPILER_CACHE.load(Ordering::Relaxed) != 2 {
        return false;
    }
    is_list_pod_only_inner(list_id)
}

fn is_list_pod_only_inner(list_id: u64) -> bool {
    let tls_state = TLS_POD_CACHE
        .try_with(|cell| {
            let cache = cell.borrow();
            let slot_idx = cache.find_slot(list_id)?;
            let (_, cap) = cache.slots[slot_idx].as_ref()?;
            if cap.sealed {
                return None;
            }
            Some(
                cap.pod_skipped_com
                    && !cap.fallback
                    && !cap.materialized
                    && cap.stream.as_ref().is_some_and(|s| !s.is_empty()),
            )
        })
        .ok()
        .flatten();
    if let Some(pod_only) = tls_state {
        return pod_only;
    }
    let shard_idx = pod_shard_idx(list_id);
    if POD_SHARD_COUNTS[shard_idx].load(Ordering::Acquire) == 0 {
        return false;
    }
    let guard = pod_shard(shard_idx).lock().unwrap_or_else(|e| e.into_inner());
    match guard.as_ref().and_then(|m| m.get(&list_id)) {
        Some(ShardPodEntry::Sealed(_, _, pod_skipped_com)) => *pod_skipped_com,
        Some(ShardPodEntry::Active(e)) => {
            e.pod_skipped_com
                && !e.fallback
                && !e.materialized
                && e.stream.as_ref().is_some_and(|s| !s.is_empty())
        }
        _ => false,
    }
}

/// Zero-copy inspection of a sealed or active POD stream's pass specification
/// for pre-submit `build_dag_from_pod_streams` planning (`FN2-GFX.2`).
#[inline]
pub(crate) fn inspect_list_pod_spec(
    list_id: u64,
) -> Option<crate::barriers::graph::PodStreamPassSpec> {
    if POD_FRAME_COMPILER_CACHE.load(Ordering::Relaxed) != 2 {
        return None;
    }
    inspect_list_pod_spec_inner(list_id)
}

fn inspect_list_pod_spec_inner(
    list_id: u64,
) -> Option<crate::barriers::graph::PodStreamPassSpec> {
    let shard_idx = pod_shard_idx(list_id);
    if POD_SHARD_COUNTS[shard_idx].load(Ordering::Acquire) == 0 {
        return None;
    }
    let guard = pod_shard(shard_idx).lock().unwrap_or_else(|e| e.into_inner());
    match guard.as_ref().and_then(|m| m.get(&list_id)) {
        Some(ShardPodEntry::Sealed(stream, _, _)) => {
            Some(pod_replay::build_pod_stream_pass_spec_one(stream))
        }
        Some(ShardPodEntry::Active(e)) if !e.fallback => {
            e.stream.as_ref().map(pod_replay::build_pod_stream_pass_spec_one)
        }
        _ => None,
    }
}

/// Convenience `HostList` accessors kept inside `frame_compiler` so `host.rs`
/// stays untouched while submit paths call `list.take_pod_stream()`.
impl super::HostList {
    #[inline(always)]
    pub(crate) fn take_pod_stream(&self) -> Option<(PodStream, std::sync::Arc<PodReplayResources>)> {
        take_list_stream_with_res(self.id())
    }

    #[inline(always)]
    pub(crate) fn has_recorded_pod_stream(&self) -> bool {
        has_list_pod_stream(self.id())
    }

    #[inline(always)]
    pub(crate) fn is_pod_only(&self) -> bool {
        is_list_pod_only(self.id())
    }
}

/// Zero-mutex hook for `draw.rs` / tests to push raw POD opcodes into the
/// cross-thread `HostList` stream keyed by `list_id`. Costs one relaxed atomic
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
    with_active_capture(list_id, queue_id, |entry| {
        let stream = entry.ensure_stream(queue_id, list_id);
        let mut w = PodStreamWriter::new(stream);
        match event {
            PodRecordEvent::State(s) => write_state_bind(&mut w, s),
            PodRecordEvent::RootConstants { root_param, dest_offset, stage_mask, words } => {
                w.write_root_const(root_param, dest_offset, stage_mask, 0, 0, words);
            }
            PodRecordEvent::Draw { op, extra_flags } => w.write_draw(op, extra_flags, &[]),
            PodRecordEvent::Dispatch { op, extra_flags } => w.write_dispatch(op, extra_flags, &[]),
            PodRecordEvent::Copy { op, extra_flags } => w.write_copy(op, extra_flags, &[]),
            PodRecordEvent::SyncSplit { fence_value } => w.write_sync_boundary(SyncBoundaryOp {
                fence_value,
                queue_id,
                kind: SYNC_EXEC_SPLIT,
                flags: 0,
                _pad: 0,
            }),
        }
    });
}

#[inline(always)]
pub(crate) fn pod_record_pso(list_id: u64, queue_id: u32, pso: &ID3D12PipelineState) {
    if !enabled() {
        return;
    }
    with_active_capture(list_id, queue_id, |entry| {
        let idx = entry.intern_pso(pso);
        let stream = entry.ensure_stream(queue_id, list_id);
        write_state_bind(&mut PodStreamWriter::new(stream), StateBindOp::Pso(idx));
    });
}

#[inline(always)]
pub(crate) fn pod_record_root_sig(
    list_id: u64,
    queue_id: u32,
    compute: bool,
    root: &ID3D12RootSignature,
) {
    if !enabled() {
        return;
    }
    with_active_capture(list_id, queue_id, |entry| {
        let idx = entry.intern_root(root);
        let stream = entry.ensure_stream(queue_id, list_id);
        let op = if compute {
            StateBindOp::ComputeRootSignature(idx)
        } else {
            StateBindOp::GraphicsRootSignature(idx)
        };
        write_state_bind(&mut PodStreamWriter::new(stream), op);
    });
}

#[inline(always)]
pub(crate) fn pod_record_descriptor_heaps(
    list_id: u64,
    queue_id: u32,
    view_heap: Option<&ID3D12DescriptorHeap>,
    sampler_heap: Option<&ID3D12DescriptorHeap>,
) {
    if !enabled() {
        return;
    }
    with_active_capture(list_id, queue_id, |entry| {
        let vh = view_heap.map_or(POD_HANDLE_NONE, |h| entry.intern_heap(h));
        let sh = sampler_heap.map_or(POD_HANDLE_NONE, |h| entry.intern_heap(h));
        let stream = entry.ensure_stream(queue_id, list_id);
        write_state_bind(
            &mut PodStreamWriter::new(stream),
            StateBindOp::DescriptorHeaps { view_heap: vh, sampler_heap: sh },
        );
    });
}

#[inline(always)]
pub(crate) fn pod_record_bind_table(
    list_id: u64,
    queue_id: u32,
    heap_kind: u16,
    root_param: u16,
    gpu_handle: u64,
) {
    if !enabled() {
        return;
    }
    with_active_capture(list_id, queue_id, |entry| {
        let stream = entry.ensure_stream(queue_id, list_id);
        PodStreamWriter::new(stream).write_bind_table(
            BindTableOp {
                gpu_handle,
                root_param,
                heap_kind,
                word_count: 0,
                stage_mask: 0,
                flags: 0,
            },
            0,
            &[],
        );
    });
}

#[inline(always)]
pub(crate) fn pod_record_root_constants(
    list_id: u64,
    queue_id: u32,
    compute: bool,
    root_param: u16,
    dest_offset: u16,
    words: &[u32],
) {
    if !enabled() || words.is_empty() {
        return;
    }
    let stage = if compute { ROOT_STAGE_CMP } else { ROOT_STAGE_GFX };
    with_active_capture(list_id, queue_id, |entry| {
        let stream = entry.ensure_stream(queue_id, list_id);
        PodStreamWriter::new(stream).write_root_const(root_param, dest_offset, stage, 0, 0, words);
    });
}

#[inline(always)]
pub(crate) fn pod_record_topology(list_id: u64, queue_id: u32, topology: u32) {
    if !enabled() {
        return;
    }
    with_active_capture(list_id, queue_id, |entry| {
        let stream = entry.ensure_stream(queue_id, list_id);
        write_state_bind(&mut PodStreamWriter::new(stream), StateBindOp::Topology(topology));
    });
}

#[inline(always)]
pub(crate) fn pod_record_vertex_buffers(
    list_id: u64,
    queue_id: u32,
    start_slot: u16,
    views: &[VertexBufferViewPod],
) {
    if !enabled() || views.is_empty() {
        return;
    }
    with_active_capture(list_id, queue_id, |entry| {
        let stream = entry.ensure_stream(queue_id, list_id);
        write_state_bind(
            &mut PodStreamWriter::new(stream),
            StateBindOp::VertexBuffers { start_slot, views },
        );
    });
}

#[inline(always)]
pub(crate) fn pod_record_index_buffer(list_id: u64, queue_id: u32, view: IndexBufferViewPod) {
    if !enabled() {
        return;
    }
    with_active_capture(list_id, queue_id, |entry| {
        let stream = entry.ensure_stream(queue_id, list_id);
        write_state_bind(&mut PodStreamWriter::new(stream), StateBindOp::IndexBuffer(view));
    });
}

#[inline(always)]
pub(crate) fn pod_record_viewports(list_id: u64, queue_id: u32, viewports: &[ViewportPod]) {
    if !enabled() || viewports.is_empty() {
        return;
    }
    with_active_capture(list_id, queue_id, |entry| {
        let stream = entry.ensure_stream(queue_id, list_id);
        write_state_bind(&mut PodStreamWriter::new(stream), StateBindOp::Viewports(viewports));
    });
}

#[inline(always)]
pub(crate) fn pod_record_scissors(list_id: u64, queue_id: u32, scissors: &[ScissorPod]) {
    if !enabled() || scissors.is_empty() {
        return;
    }
    with_active_capture(list_id, queue_id, |entry| {
        let stream = entry.ensure_stream(queue_id, list_id);
        write_state_bind(&mut PodStreamWriter::new(stream), StateBindOp::Scissors(scissors));
    });
}

#[inline(always)]
pub(crate) fn pod_record_draw(list_id: u64, queue_id: u32, op: DrawOp) {
    if !enabled() {
        return;
    }
    with_active_capture(list_id, queue_id, |entry| {
        let stream = entry.ensure_stream(queue_id, list_id);
        PodStreamWriter::new(stream).write_draw(op, 0, &[]);
    });
}

#[inline(always)]
pub(crate) fn pod_record_dispatch(list_id: u64, queue_id: u32, op: DispatchOp) {
    if !enabled() {
        return;
    }
    with_active_capture(list_id, queue_id, |entry| {
        let stream = entry.ensure_stream(queue_id, list_id);
        PodStreamWriter::new(stream).write_dispatch(op, 0, &[]);
    });
}

#[inline(always)]
pub(crate) fn pod_record_dispatch_mesh(
    list_id: u64,
    queue_id: u32,
    groups_x: u32,
    groups_y: u32,
    groups_z: u32,
) {
    if !enabled() {
        return;
    }
    with_active_capture(list_id, queue_id, |entry| {
        let stream = entry.ensure_stream(queue_id, list_id);
        PodStreamWriter::new(stream).write_dispatch(
            DispatchOp {
                pso_id: 0,
                groups_x,
                groups_y,
                groups_z,
                pass_id: 0,
                flags: DISPATCH_FLAG_MESH,
            },
            0,
            &[],
        );
    });
}

#[inline(always)]
pub(crate) fn pod_record_render_targets(
    list_id: u64,
    queue_id: u32,
    rtvs: &[(Option<&ID3D12Resource>, Option<D3D12_RENDER_TARGET_VIEW_DESC>)],
    dsv: Option<(&ID3D12Resource, Option<D3D12_DEPTH_STENCIL_VIEW_DESC>)>,
) -> bool {
    if !enabled() {
        return false;
    }
    if rtvs.len() > MAX_RENDER_TARGETS {
        mark_pod_fallback_slow(list_id, PodFallbackReason::RtvDsv);
        return false;
    }
    with_active_capture(list_id, queue_id, |entry| {
        let mut rt_ids = [0u64; MAX_RENDER_TARGETS];
        for (i, (res, desc)) in rtvs.iter().enumerate() {
            rt_ids[i] = entry.intern_rtv(*res, *desc);
        }
        // Encode `0 = none`, `idx + 1 = dsv_snapshots[idx]`.
        let dsv_enc = dsv.map_or(0, |(res, desc)| entry.intern_dsv(res, desc) + 1);
        let stream = entry.ensure_stream(queue_id, list_id);
        write_state_bind(
            &mut PodStreamWriter::new(stream),
            StateBindOp::RenderTargets { rts: &rt_ids[..rtvs.len()], dsv: dsv_enc },
        );
    });
    true
}

#[inline(always)]
pub(crate) fn pod_record_render_targets_empty(list_id: u64, queue_id: u32) {
    if !enabled() {
        return;
    }
    with_active_capture(list_id, queue_id, |entry| {
        let stream = entry.ensure_stream(queue_id, list_id);
        write_state_bind(
            &mut PodStreamWriter::new(stream),
            StateBindOp::RenderTargets { rts: &[], dsv: 0 },
        );
    });
}

#[inline(always)]
pub(crate) fn pod_record_blend_factor(list_id: u64, queue_id: u32, factor: Option<[f32; 4]>) {
    if !enabled() {
        return;
    }
    with_active_capture(list_id, queue_id, |entry| {
        let stream = entry.ensure_stream(queue_id, list_id);
        write_state_bind(
            &mut PodStreamWriter::new(stream),
            StateBindOp::BlendFactor(factor),
        );
    });
}

#[inline(always)]
pub(crate) fn pod_record_stencil_ref(list_id: u64, queue_id: u32, reference: u32) {
    if !enabled() {
        return;
    }
    with_active_capture(list_id, queue_id, |entry| {
        let stream = entry.ensure_stream(queue_id, list_id);
        write_state_bind(
            &mut PodStreamWriter::new(stream),
            StateBindOp::StencilRef(reference),
        );
    });
}

#[inline(always)]
pub(crate) fn pod_record_depth_bounds(list_id: u64, queue_id: u32, min: f32, max: f32) {
    if !enabled() {
        return;
    }
    with_active_capture(list_id, queue_id, |entry| {
        let stream = entry.ensure_stream(queue_id, list_id);
        write_state_bind(
            &mut PodStreamWriter::new(stream),
            StateBindOp::DepthBounds { min, max },
        );
    });
}

#[inline(always)]
pub(crate) fn pod_record_depth_bias(list_id: u64, queue_id: u32, bias: [f32; 3]) {
    if !enabled() {
        return;
    }
    with_active_capture(list_id, queue_id, |entry| {
        let stream = entry.ensure_stream(queue_id, list_id);
        write_state_bind(
            &mut PodStreamWriter::new(stream),
            StateBindOp::DepthBias(bias),
        );
    });
}

#[inline(always)]
pub(crate) fn pod_record_shading_rate(
    list_id: u64,
    queue_id: u32,
    base_rate: i32,
    combiners: Option<[i32; 2]>,
) {
    if !enabled() {
        return;
    }
    with_active_capture(list_id, queue_id, |entry| {
        let stream = entry.ensure_stream(queue_id, list_id);
        write_state_bind(
            &mut PodStreamWriter::new(stream),
            StateBindOp::ShadingRate { base_rate, combiners },
        );
    });
}

#[inline(always)]
pub(crate) fn pod_record_shading_rate_image(
    list_id: u64,
    queue_id: u32,
    image: Option<&ID3D12Resource>,
) {
    if !enabled() {
        return;
    }
    with_active_capture(list_id, queue_id, |entry| {
        let idx = image.map_or(POD_HANDLE_NONE, |res| entry.intern_resource(res));
        let stream = entry.ensure_stream(queue_id, list_id);
        write_state_bind(
            &mut PodStreamWriter::new(stream),
            StateBindOp::ShadingRateImage(idx),
        );
    });
}

#[inline(always)]
pub(crate) fn pod_record_write_buffer_immediate(
    list_id: u64,
    queue_id: u32,
    dst_gpu_va: u64,
    value: u32,
    mode: u32,
) {
    if !enabled() || dst_gpu_va == 0 {
        return;
    }
    with_active_capture(list_id, queue_id, |entry| {
        let payload = WriteBufferImmediatePod { dst_gpu_va, value, mode };
        let stream = entry.ensure_stream(queue_id, list_id);
        PodStreamWriter::new(stream).write_copy(
            CopyOp {
                src_addr: POD_HANDLE_NONE,
                dst_addr: POD_HANDLE_NONE,
                len_bytes: 1,
                kind: COPY_KIND_WRITE_BUFFER_IMMEDIATE,
                flags: 0,
            },
            OPCODE_FLAG_HAS_PAYLOAD,
            pod_slice_bytes(std::slice::from_ref(&payload)),
        );
    });
}

#[inline(always)]
pub(crate) fn pod_record_begin_query(
    list_id: u64,
    queue_id: u32,
    heap: &ID3D12QueryHeap,
    query_type: i32,
    index: u32,
) {
    if !enabled() {
        return;
    }
    with_active_capture(list_id, queue_id, |entry| {
        let query_heap_raw = entry.intern_query_heap(heap);
        let payload = QueryOpPod { query_heap_raw, query_type, index };
        let stream = entry.ensure_stream(queue_id, list_id);
        PodStreamWriter::new(stream).write_copy(
            CopyOp {
                src_addr: POD_HANDLE_NONE,
                dst_addr: POD_HANDLE_NONE,
                len_bytes: 1,
                kind: COPY_KIND_BEGIN_QUERY,
                flags: 0,
            },
            OPCODE_FLAG_HAS_PAYLOAD,
            pod_slice_bytes(std::slice::from_ref(&payload)),
        );
    });
}

#[inline(always)]
pub(crate) fn pod_record_end_query(
    list_id: u64,
    queue_id: u32,
    heap: &ID3D12QueryHeap,
    query_type: i32,
    index: u32,
) {
    if !enabled() {
        return;
    }
    with_active_capture(list_id, queue_id, |entry| {
        let query_heap_raw = entry.intern_query_heap(heap);
        let payload = QueryOpPod { query_heap_raw, query_type, index };
        let stream = entry.ensure_stream(queue_id, list_id);
        PodStreamWriter::new(stream).write_copy(
            CopyOp {
                src_addr: POD_HANDLE_NONE,
                dst_addr: POD_HANDLE_NONE,
                len_bytes: 1,
                kind: COPY_KIND_END_QUERY,
                flags: 0,
            },
            OPCODE_FLAG_HAS_PAYLOAD,
            pod_slice_bytes(std::slice::from_ref(&payload)),
        );
    });
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn pod_record_resolve_query_data(
    list_id: u64,
    queue_id: u32,
    heap: &ID3D12QueryHeap,
    query_type: i32,
    start_index: u32,
    num_queries: u32,
    dst_buffer: &ID3D12Resource,
    dst_buffer_offset: u64,
) {
    if !enabled() || num_queries == 0 {
        return;
    }
    with_active_capture(list_id, queue_id, |entry| {
        let query_heap_raw = entry.intern_query_heap(heap);
        let dst_idx = entry.intern_resource(dst_buffer);
        let payload = ResolveQueryDataPod {
            query_heap_raw,
            start_index,
            num_queries,
            query_type,
            _pad: 0,
            dst_buffer_offset,
        };
        let stream = entry.ensure_stream(queue_id, list_id);
        PodStreamWriter::new(stream).write_copy(
            CopyOp {
                src_addr: POD_HANDLE_NONE,
                dst_addr: dst_idx,
                len_bytes: u64::from(num_queries),
                kind: COPY_KIND_RESOLVE_QUERY_DATA,
                flags: 0,
            },
            OPCODE_FLAG_HAS_PAYLOAD,
            pod_slice_bytes(std::slice::from_ref(&payload)),
        );
    });
}

#[inline(always)]
pub(crate) fn pod_record_copy_resource(
    list_id: u64,
    queue_id: u32,
    dst: &ID3D12Resource,
    src: &ID3D12Resource,
) {
    if !enabled() {
        return;
    }
    with_active_capture(list_id, queue_id, |entry| {
        let dst_idx = entry.intern_resource(dst);
        let src_idx = entry.intern_resource(src);
        let stream = entry.ensure_stream(queue_id, list_id);
        PodStreamWriter::new(stream).write_copy(
            CopyOp {
                src_addr: src_idx,
                dst_addr: dst_idx,
                len_bytes: 1,
                kind: COPY_KIND_RESOURCE,
                flags: 0,
            },
            0,
            &[],
        );
    });
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn pod_record_copy_texture_region(
    list_id: u64,
    queue_id: u32,
    dst: &ID3D12Resource,
    src: &ID3D12Resource,
    pod: CopyTextureRegionPod,
) {
    if !enabled() {
        return;
    }
    with_active_capture(list_id, queue_id, |entry| {
        let dst_idx = entry.intern_resource(dst);
        let src_idx = entry.intern_resource(src);
        let stream = entry.ensure_stream(queue_id, list_id);
        PodStreamWriter::new(stream).write_copy(
            CopyOp {
                src_addr: src_idx,
                dst_addr: dst_idx,
                len_bytes: 1,
                kind: COPY_KIND_TEXTURE_REGION,
                flags: 0,
            },
            OPCODE_FLAG_HAS_PAYLOAD,
            pod_slice_bytes(std::slice::from_ref(&pod)),
        );
    });
}

#[inline(always)]
pub(crate) fn pod_record_discard_resource(
    list_id: u64,
    queue_id: u32,
    res: &ID3D12Resource,
    region: Option<(u32, u32)>,
) {
    if !enabled() {
        return;
    }
    with_active_capture(list_id, queue_id, |entry| {
        let res_idx = entry.intern_resource(res);
        let words: [u32; 4] = match region {
            Some((first, count)) => [1, first, count, 0],
            None => [0, 0, 0, 0],
        };
        let stream = entry.ensure_stream(queue_id, list_id);
        PodStreamWriter::new(stream).write_copy(
            CopyOp {
                src_addr: 0,
                dst_addr: res_idx,
                len_bytes: 1,
                kind: COPY_KIND_DISCARD_RESOURCE,
                flags: 0,
            },
            OPCODE_FLAG_HAS_PAYLOAD,
            pod_slice_bytes(&words),
        );
    });
}

#[inline(always)]
pub(crate) fn pod_record_clear_rtv(
    list_id: u64,
    queue_id: u32,
    res: &ID3D12Resource,
    desc: Option<D3D12_RENDER_TARGET_VIEW_DESC>,
    color: [f32; 4],
    rects: Option<&[ClearRectPod]>,
) {
    if !enabled() {
        return;
    }
    let rect_slice = rects.unwrap_or(&[]);
    with_active_capture(list_id, queue_id, |entry| {
        let rtv_idx = entry.intern_rtv(Some(res), desc);
        let mut payload = Vec::<u32>::with_capacity(4 + rect_slice.len() * 4);
        for c in color {
            payload.push(c.to_bits());
        }
        for r in rect_slice {
            payload.push(r.left as u32);
            payload.push(r.top as u32);
            payload.push(r.right as u32);
            payload.push(r.bottom as u32);
        }
        let stream = entry.ensure_stream(queue_id, list_id);
        PodStreamWriter::new(stream).write_copy(
            CopyOp {
                src_addr: rect_slice.len() as u64,
                dst_addr: rtv_idx,
                len_bytes: 1,
                kind: COPY_KIND_CLEAR_RTV,
                flags: 0,
            },
            OPCODE_FLAG_HAS_PAYLOAD,
            pod_slice_bytes(&payload),
        );
    });
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn pod_record_clear_dsv(
    list_id: u64,
    queue_id: u32,
    res: &ID3D12Resource,
    desc: Option<D3D12_DEPTH_STENCIL_VIEW_DESC>,
    clear_flags: u32,
    depth: f32,
    stencil: u8,
    rects: Option<&[ClearRectPod]>,
) {
    if !enabled() {
        return;
    }
    let rect_slice = rects.unwrap_or(&[]);
    with_active_capture(list_id, queue_id, |entry| {
        let dsv_idx = entry.intern_dsv(res, desc);
        let mut payload = Vec::<u32>::with_capacity(4 + rect_slice.len() * 4);
        payload.push(clear_flags);
        payload.push(depth.to_bits());
        payload.push(u32::from(stencil));
        payload.push(0);
        for r in rect_slice {
            payload.push(r.left as u32);
            payload.push(r.top as u32);
            payload.push(r.right as u32);
            payload.push(r.bottom as u32);
        }
        let stream = entry.ensure_stream(queue_id, list_id);
        PodStreamWriter::new(stream).write_copy(
            CopyOp {
                src_addr: rect_slice.len() as u64,
                dst_addr: dsv_idx,
                len_bytes: 1,
                kind: COPY_KIND_CLEAR_DSV,
                flags: 0,
            },
            OPCODE_FLAG_HAS_PAYLOAD,
            pod_slice_bytes(&payload),
        );
    });
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn pod_record_clear_uav_uint(
    list_id: u64,
    queue_id: u32,
    gpu_handle: u64,
    res: &ID3D12Resource,
    desc: Option<D3D12_UNORDERED_ACCESS_VIEW_DESC>,
    values: [u32; 4],
    rects: Option<&[ClearRectPod]>,
) {
    pod_record_clear_uav_raw(
        list_id,
        queue_id,
        COPY_KIND_CLEAR_UAV_UINT,
        gpu_handle,
        res,
        desc,
        values,
        rects,
    );
}

#[allow(dead_code)]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn pod_record_clear_uav_float(
    list_id: u64,
    queue_id: u32,
    gpu_handle: u64,
    res: &ID3D12Resource,
    desc: Option<D3D12_UNORDERED_ACCESS_VIEW_DESC>,
    values: [f32; 4],
    rects: Option<&[ClearRectPod]>,
) {
    pod_record_clear_uav_raw(
        list_id,
        queue_id,
        COPY_KIND_CLEAR_UAV_FLOAT,
        gpu_handle,
        res,
        desc,
        values.map(f32::to_bits),
        rects,
    );
}

#[allow(clippy::too_many_arguments)]
fn pod_record_clear_uav_raw(
    list_id: u64,
    queue_id: u32,
    kind: u32,
    gpu_handle: u64,
    res: &ID3D12Resource,
    desc: Option<D3D12_UNORDERED_ACCESS_VIEW_DESC>,
    words: [u32; 4],
    rects: Option<&[ClearRectPod]>,
) {
    if !enabled() {
        return;
    }
    let rect_slice = rects.unwrap_or(&[]);
    with_active_capture(list_id, queue_id, |entry| {
        let res_idx = entry.intern_resource(res);
        let uav_idx = entry.intern_uav(res, desc);
        let mut payload = Vec::<u32>::with_capacity(8 + rect_slice.len() * 4);
        payload.push(gpu_handle as u32);
        payload.push((gpu_handle >> 32) as u32);
        payload.push(rect_slice.len() as u32);
        payload.push(0);
        payload.extend_from_slice(&words);
        for r in rect_slice {
            payload.push(r.left as u32);
            payload.push(r.top as u32);
            payload.push(r.right as u32);
            payload.push(r.bottom as u32);
        }
        let stream = entry.ensure_stream(queue_id, list_id);
        PodStreamWriter::new(stream).write_copy(
            CopyOp {
                src_addr: res_idx,
                dst_addr: uav_idx,
                len_bytes: 1,
                kind,
                flags: 0,
            },
            OPCODE_FLAG_HAS_PAYLOAD,
            pod_slice_bytes(&payload),
        );
    });
}

#[inline(always)]
pub(crate) fn pod_record_resolve(
    list_id: u64,
    queue_id: u32,
    dst: &ID3D12Resource,
    src: &ID3D12Resource,
    pod: ResolvePod,
) {
    if !enabled() {
        return;
    }
    with_active_capture(list_id, queue_id, |entry| {
        let dst_idx = entry.intern_resource(dst);
        let src_idx = entry.intern_resource(src);
        let stream = entry.ensure_stream(queue_id, list_id);
        PodStreamWriter::new(stream).write_copy(
            CopyOp {
                src_addr: src_idx,
                dst_addr: dst_idx,
                len_bytes: 1,
                kind: COPY_KIND_RESOLVE,
                flags: 0,
            },
            OPCODE_FLAG_HAS_PAYLOAD,
            pod_slice_bytes(std::slice::from_ref(&pod)),
        );
    });
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn pod_record_execute_indirect(
    list_id: u64,
    queue_id: u32,
    signature: &ID3D12CommandSignature,
    max_count: u32,
    arg_buffer: &ID3D12Resource,
    arg_offset: u64,
    count_buffer: Option<(&ID3D12Resource, u64)>,
) {
    if !enabled() || max_count == 0 {
        return;
    }
    with_active_capture(list_id, queue_id, |entry| {
        let sig_idx = entry.intern_cmd_sig(signature);
        let arg_idx = entry.intern_resource(arg_buffer);
        let (cnt_idx, cnt_off) = match count_buffer {
            Some((buf, off)) => (entry.intern_resource(buf), off),
            None => (POD_HANDLE_NONE, 0),
        };
        let payload = ExecuteIndirectPod { sig_idx, arg_offset, count_offset: cnt_off };
        let stream = entry.ensure_stream(queue_id, list_id);
        PodStreamWriter::new(stream).write_copy(
            CopyOp {
                src_addr: cnt_idx,
                dst_addr: arg_idx,
                len_bytes: u64::from(max_count),
                kind: COPY_KIND_EXECUTE_INDIRECT,
                flags: 0,
            },
            OPCODE_FLAG_HAS_PAYLOAD,
            pod_slice_bytes(std::slice::from_ref(&payload)),
        );
    });
}

/// Validated `D3D12_BARRIER_SUBRESOURCE_RANGE` check for POD capture/replay:
/// matches D3D12 Enhanced Barriers spec (`barriers::for_subresources`):
/// - When `NumMipLevels == 0`: `IndexOrFirstMipLevel` is either `u32::MAX` (all subresources)
///   or a single flat subresource index, and `FirstArraySlice`/`NumArraySlices`/`FirstPlane`/`NumPlanes`
///   must all be `0`.
/// - When `NumMipLevels > 0`: `NumArraySlices > 0 && NumPlanes > 0`.
#[inline(always)]
pub(crate) const fn is_valid_pod_tex_sub(sub: [u32; 6]) -> bool {
    if sub[1] == 0 {
        (sub[2] | sub[3] | sub[4] | sub[5]) == 0
    } else {
        sub[3] > 0 && sub[5] > 0
    }
}

/// Legalizes `(sync_after, acc_after, layout_after)` for POD texture barriers
/// so the NVIDIA `SYNC_COPY + ACCESS_COMMON` after-side no-access quirk is
/// eliminated without failing the list back to `PodFallbackReason::TexBarrier`.
///
/// Follows D3D12 Enhanced Barriers layout/access compatibility (`barriers::holds`):
/// - `SYNC_COPY` + `ACCESS_COMMON` on `COMMON`/`DIRECT_COMMON`/`COMPUTE_COMMON` ->
///   `(SYNC_COPY, ACCESS_COPY_SOURCE | ACCESS_COPY_DEST)`.
/// - On copy-source-only layouts -> `(SYNC_COPY, ACCESS_COPY_SOURCE)`.
/// - On copy-dest-only layouts -> `(SYNC_COPY, ACCESS_COPY_DEST)`.
/// - On other non-`UNDEFINED` layouts (or combined sync masks containing `SYNC_COPY`) ->
///   `(SYNC_ALL, ACCESS_COMMON)` (100% D3D12-legal and avoids the NVIDIA quirk).
/// - On `LAYOUT_UNDEFINED` -> `None` (fail closed; invalid pairing).
#[inline(always)]
pub(crate) fn legalize_pod_tex_after(
    sync_after: u32,
    acc_after: u32,
    layout_after: u32,
) -> Option<(u32, u32)> {
    let sync_all = crate::barriers::SYNC_ALL;
    let sync_copy = crate::barriers::SYNC_COPY;
    let acc_common = crate::barriers::ACCESS_COMMON;
    let sa = if (sync_after & sync_all) != 0 { sync_all } else { sync_after };
    if (sa & sync_copy) == 0 || acc_after != acc_common || sa == sync_all {
        return Some((sa, acc_after));
    }
    if layout_after == crate::barriers::LAYOUT_UNDEFINED {
        return None;
    }
    let out = if sa == sync_copy {
        let can_src = crate::barriers::holds(layout_after, crate::barriers::ACCESS_COPY_SOURCE);
        let can_dst = crate::barriers::holds(layout_after, crate::barriers::ACCESS_COPY_DEST);
        match (can_src, can_dst) {
            (true, true) => {
                (sync_copy, crate::barriers::ACCESS_COPY_SOURCE | crate::barriers::ACCESS_COPY_DEST)
            }
            (true, false) => (sync_copy, crate::barriers::ACCESS_COPY_SOURCE),
            (false, true) => (sync_copy, crate::barriers::ACCESS_COPY_DEST),
            (false, false) => (sync_all, acc_common),
        }
    } else {
        (sync_all, acc_common)
    };
    STATS_POD_TEX_LEGALIZED.fetch_add(1, Ordering::Relaxed);
    Some(out)
}

/// Captures Enhanced Texture Barriers while pinning every referenced `ID3D12Resource`
/// in `PodReplayResources::resources`, normalizing `SYNC_ALL` (never ORed with other
/// bits) and legalizing the NVIDIA `SYNC_COPY + ACCESS_COMMON` after-side quirk
/// so valid barriers never trigger `PodFallbackReason::TexBarrier`.
#[inline(always)]
pub(crate) fn pod_record_texture_barriers(
    list_id: u64,
    queue_id: u32,
    tex_barriers: &[PodTextureBarrierInput],
) -> bool {
    if !enabled() || tex_barriers.is_empty() {
        return false;
    }
    let sync_all = crate::barriers::SYNC_ALL;
    for b in tex_barriers {
        if !is_valid_pod_tex_sub(b.sub)
            || legalize_pod_tex_after(b.sync_after, b.acc_after, b.layout_after).is_none()
        {
            mark_pod_fallback_slow(list_id, PodFallbackReason::TexBarrier);
            return false;
        }
    }
    with_active_capture_and_scratch(list_id, queue_id, |entry, scratch| {
        scratch.textures.clear();
        scratch.textures.reserve(tex_barriers.len());
        for b in tex_barriers {
            let _ = entry.intern_resource(&b.resource);
            let sb = if (b.sync_before & sync_all) != 0 { sync_all } else { b.sync_before };
            let (sa, aa) = legalize_pod_tex_after(b.sync_after, b.acc_after, b.layout_after)
                .unwrap_or((sync_all, crate::barriers::ACCESS_COMMON));
            // SAFETY: `pResource` is `ManuallyDrop<Option<ID3D12Resource>>`;
            // `transmute_copy` borrows the raw COM pointer with zero `AddRef`
            // leak while `entry.res.resources` (interned above) holds the strong
            // COM ref pinned inside `Arc<PodReplayResources>` until `on_fence_land`.
            scratch.textures.push(D3D12_TEXTURE_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC(sb as i32),
                SyncAfter: D3D12_BARRIER_SYNC(sa as i32),
                AccessBefore: D3D12_BARRIER_ACCESS(b.acc_before as i32),
                AccessAfter: D3D12_BARRIER_ACCESS(aa as i32),
                LayoutBefore: D3D12_BARRIER_LAYOUT(b.layout_before as i32),
                LayoutAfter: D3D12_BARRIER_LAYOUT(b.layout_after as i32),
                pResource: unsafe { std::mem::transmute_copy(&b.resource) },
                Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                    IndexOrFirstMipLevel: b.sub[0],
                    NumMipLevels: b.sub[1],
                    FirstArraySlice: b.sub[2],
                    NumArraySlices: b.sub[3],
                    FirstPlane: b.sub[4],
                    NumPlanes: b.sub[5],
                },
                Flags: D3D12_TEXTURE_BARRIER_FLAGS(b.flags as i32),
            });
        }
        let stream = entry.ensure_stream(queue_id, list_id);
        let elem = std::mem::size_of::<D3D12_TEXTURE_BARRIER>();
        let raw = unsafe {
            std::slice::from_raw_parts(
                scratch.textures.as_ptr().cast::<u8>(),
                scratch.textures.len() * elem,
            )
        };
        write_barrier_raw(
            &mut PodStreamWriter::new(stream),
            scratch.textures.len() as u32,
            elem as u32,
            pod_replay::BARRIER_SCOPE_TEXTURE,
            raw,
        );
    });
    true
}

/// Zero-allocation direct capture of host-emitted Enhanced Barriers into `list_id`'s
/// TLS POD capture using reusable scratch buffers and borrowed COM pointers (no heap
/// `Vec` allocations and no transient COM `AddRef`/`Release` per barrier).
#[inline(never)]
pub(crate) fn pod_record_host_barriers(
    list_id: u64,
    queue_id: u32,
    globals: &[crate::barriers::Global],
    buffers: &[crate::barriers::Buffer],
    textures: &[crate::barriers::Texture],
) -> bool {
    if !enabled() || (globals.is_empty() && buffers.is_empty() && textures.is_empty()) {
        return true;
    }
    if is_list_fallback_fast(list_id) {
        return true;
    }
    let sync_all = crate::barriers::SYNC_ALL;

    // Pre-validate buffers and textures with zero allocations so any fail-closed
    // case exits cleanly without mutating the stream.
    let log_bar_fail = |bit: u8, why: &'static str, extra: u32| {
        let prev = STATS_HOST_BAR_FAIL_LOGGED.fetch_or(bit, Ordering::Relaxed);
        if (prev & bit) == 0 {
            tracing::info!(
                target: "larp_gpu::frame_compiler",
                why,
                extra,
                "frame_compiler: pod_record_host_barriers fail-closed sub-reason (logged once)"
            );
        }
    };
    for b in buffers {
        let (_, _, raw, _, _) = b.pod_fields();
        if raw.is_null() {
            log_bar_fail(1 << 0, "null_buf", 0);
            return false;
        }
    }
    for t in textures {
        let (sync, access, layout, raw, sub, _) = t.pod_fields();
        if raw.is_null() {
            log_bar_fail(1 << 1, "null_tex", 0);
            return false;
        }
        if !is_valid_pod_tex_sub(sub) {
            log_bar_fail(1 << 2, "bad_sub", sub[1]);
            return false;
        }
        if legalize_pod_tex_after(sync[1], access[1], layout[1]).is_none() {
            log_bar_fail(1 << 3, "bad_after_undef", sync[1]);
            return false;
        }
    }

    let mut ok = true;
    with_active_capture_and_scratch(list_id, queue_id, |entry, scratch| {
        if !globals.is_empty() {
            scratch.globals.clear();
            scratch.globals.reserve(globals.len());
            for g in globals {
                let sb = if (g.sync[0] & sync_all) != 0 { sync_all } else { g.sync[0] };
                let sa = if (g.sync[1] & sync_all) != 0 { sync_all } else { g.sync[1] };
                scratch.globals.push(D3D12_GLOBAL_BARRIER {
                    SyncBefore: D3D12_BARRIER_SYNC(sb as i32),
                    SyncAfter: D3D12_BARRIER_SYNC(sa as i32),
                    AccessBefore: D3D12_BARRIER_ACCESS(g.access[0] as i32),
                    AccessAfter: D3D12_BARRIER_ACCESS(g.access[1] as i32),
                });
            }
            let stream = entry.ensure_stream(queue_id, list_id);
            let elem = std::mem::size_of::<D3D12_GLOBAL_BARRIER>();
            let raw = unsafe {
                std::slice::from_raw_parts(
                    scratch.globals.as_ptr().cast::<u8>(),
                    scratch.globals.len() * elem,
                )
            };
            write_barrier_raw(
                &mut PodStreamWriter::new(stream),
                scratch.globals.len() as u32,
                elem as u32,
                pod_replay::BARRIER_SCOPE_GLOBAL,
                raw,
            );
        }
        if !buffers.is_empty() {
            scratch.buffers.clear();
            scratch.buffers.reserve(buffers.len());
            for b in buffers {
                let (sync, access, raw, off, size) = b.pod_fields();
                // SAFETY: barrier buffer resources are kept alive on `HostList` through submission.
                let Some(res) = (unsafe { ID3D12Resource::from_raw_borrowed(&raw) }) else {
                    ok = false;
                    return;
                };
                let _ = entry.intern_resource(res);
                let sb = if (sync[0] & sync_all) != 0 { sync_all } else { sync[0] };
                let sa = if (sync[1] & sync_all) != 0 { sync_all } else { sync[1] };
                scratch.buffers.push(D3D12_BUFFER_BARRIER {
                    SyncBefore: D3D12_BARRIER_SYNC(sb as i32),
                    SyncAfter: D3D12_BARRIER_SYNC(sa as i32),
                    AccessBefore: D3D12_BARRIER_ACCESS(access[0] as i32),
                    AccessAfter: D3D12_BARRIER_ACCESS(access[1] as i32),
                    pResource: unsafe { std::mem::transmute_copy(res) },
                    Offset: off,
                    Size: size,
                });
            }
            let stream = entry.ensure_stream(queue_id, list_id);
            let elem = std::mem::size_of::<D3D12_BUFFER_BARRIER>();
            let raw = unsafe {
                std::slice::from_raw_parts(
                    scratch.buffers.as_ptr().cast::<u8>(),
                    scratch.buffers.len() * elem,
                )
            };
            write_barrier_raw(
                &mut PodStreamWriter::new(stream),
                scratch.buffers.len() as u32,
                elem as u32,
                pod_replay::BARRIER_SCOPE_BUFFER,
                raw,
            );
        }
        if !textures.is_empty() {
            scratch.textures.clear();
            scratch.textures.reserve(textures.len());
            for t in textures {
                let (sync, access, layout, raw, sub, flags) = t.pod_fields();
                // SAFETY: barrier texture resources are kept alive on `HostList` through submission.
                let Some(res) = (unsafe { ID3D12Resource::from_raw_borrowed(&raw) }) else {
                    ok = false;
                    return;
                };
                let _ = entry.intern_resource(res);
                let sb = if (sync[0] & sync_all) != 0 { sync_all } else { sync[0] };
                let (sa, aa) = legalize_pod_tex_after(sync[1], access[1], layout[1])
                    .unwrap_or((sync_all, crate::barriers::ACCESS_COMMON));
                scratch.textures.push(D3D12_TEXTURE_BARRIER {
                    SyncBefore: D3D12_BARRIER_SYNC(sb as i32),
                    SyncAfter: D3D12_BARRIER_SYNC(sa as i32),
                    AccessBefore: D3D12_BARRIER_ACCESS(access[0] as i32),
                    AccessAfter: D3D12_BARRIER_ACCESS(aa as i32),
                    LayoutBefore: D3D12_BARRIER_LAYOUT(layout[0] as i32),
                    LayoutAfter: D3D12_BARRIER_LAYOUT(layout[1] as i32),
                    pResource: unsafe { std::mem::transmute_copy(res) },
                    Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                        IndexOrFirstMipLevel: sub[0],
                        NumMipLevels: sub[1],
                        FirstArraySlice: sub[2],
                        NumArraySlices: sub[3],
                        FirstPlane: sub[4],
                        NumPlanes: sub[5],
                    },
                    Flags: D3D12_TEXTURE_BARRIER_FLAGS(flags as i32),
                });
            }
            let stream = entry.ensure_stream(queue_id, list_id);
            let elem = std::mem::size_of::<D3D12_TEXTURE_BARRIER>();
            let raw = unsafe {
                std::slice::from_raw_parts(
                    scratch.textures.as_ptr().cast::<u8>(),
                    scratch.textures.len() * elem,
                )
            };
            write_barrier_raw(
                &mut PodStreamWriter::new(stream),
                scratch.textures.len() as u32,
                elem as u32,
                pod_replay::BARRIER_SCOPE_TEXTURE,
                raw,
            );
        }
    });
    ok
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn pod_record_copy_buffer_region(
    list_id: u64,
    queue_id: u32,
    dst: &ID3D12Resource,
    dst_offset: u64,
    src: &ID3D12Resource,
    src_offset: u64,
    len_bytes: u64,
) {
    if !enabled() || len_bytes == 0 {
        return;
    }
    with_active_capture(list_id, queue_id, |entry| {
        let dst_idx = entry.intern_resource(dst);
        let src_idx = entry.intern_resource(src);
        let offsets = [dst_offset, src_offset];
        let stream = entry.ensure_stream(queue_id, list_id);
        PodStreamWriter::new(stream).write_copy(
            CopyOp {
                src_addr: src_idx,
                dst_addr: dst_idx,
                len_bytes,
                kind: 0,
                flags: 0,
            },
            OPCODE_FLAG_HAS_PAYLOAD,
            pod_slice_bytes(&offsets),
        );
    });
}

/// Captures global and buffer Enhanced Barriers while pinning every referenced
/// `ID3D12Resource` COM object inside `PodReplayResources::resources` until
/// GPU fence completion.
#[inline(always)]
pub(crate) fn pod_record_enhanced_barriers(
    list_id: u64,
    queue_id: u32,
    globals: &[D3D12_GLOBAL_BARRIER],
    buffer_barriers: &[(ID3D12Resource, u32, u32, u32, u32, u64, u64)],
) {
    if !enabled() || (globals.is_empty() && buffer_barriers.is_empty()) {
        return;
    }
    with_active_capture_and_scratch(list_id, queue_id, |entry, scratch| {
        if !globals.is_empty() {
            let stream = entry.ensure_stream(queue_id, list_id);
            let elem = std::mem::size_of::<D3D12_GLOBAL_BARRIER>();
            let raw = unsafe {
                std::slice::from_raw_parts(globals.as_ptr().cast::<u8>(), globals.len() * elem)
            };
            write_barrier_raw(
                &mut PodStreamWriter::new(stream),
                globals.len() as u32,
                elem as u32,
                pod_replay::BARRIER_SCOPE_GLOBAL,
                raw,
            );
        }
        if !buffer_barriers.is_empty() {
            scratch.buffers.clear();
            scratch.buffers.reserve(buffer_barriers.len());
            for (res, sync_b, sync_a, acc_b, acc_a, offset, size) in buffer_barriers {
                let _ = entry.intern_resource(res);
                // SAFETY: `pResource` is `ManuallyDrop<Option<ID3D12Resource>>`;
                // `transmute_copy` borrows the raw COM pointer with zero `AddRef`
                // leak while `entry.res.resources` (interned above) holds the
                // strong COM ref pinned inside `Arc<PodReplayResources>` until
                // `on_fence_land`.
                scratch.buffers.push(D3D12_BUFFER_BARRIER {
                    SyncBefore: D3D12_BARRIER_SYNC(*sync_b as i32),
                    SyncAfter: D3D12_BARRIER_SYNC(*sync_a as i32),
                    AccessBefore: D3D12_BARRIER_ACCESS(*acc_b as i32),
                    AccessAfter: D3D12_BARRIER_ACCESS(*acc_a as i32),
                    pResource: unsafe { std::mem::transmute_copy(res) },
                    Offset: *offset,
                    Size: *size,
                });
            }
            let stream = entry.ensure_stream(queue_id, list_id);
            let elem = std::mem::size_of::<D3D12_BUFFER_BARRIER>();
            let raw = unsafe {
                std::slice::from_raw_parts(
                    scratch.buffers.as_ptr().cast::<u8>(),
                    scratch.buffers.len() * elem,
                )
            };
            write_barrier_raw(
                &mut PodStreamWriter::new(stream),
                scratch.buffers.len() as u32,
                elem as u32,
                pod_replay::BARRIER_SCOPE_BUFFER,
                raw,
            );
        }
    });
}

/// Publishes state-elision and replay opcode counts from `pod_replay`.
#[inline]
pub(crate) fn record_replay_stats(elided: u64, emitted: u64, opcodes: u64, batches: u64) {
    if elided > 0 {
        STATS_STATE_ELIDED.fetch_add(elided, Ordering::Relaxed);
        STATS_POD_STATE_ELIDED.fetch_add(elided, Ordering::Relaxed);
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
        let sink_stats = super::cmd_sink::stats();
        let tex_legalized = STATS_POD_TEX_LEGALIZED.load(Ordering::Relaxed);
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
            logical = s.logical_lists,
            physical = s.physical_lists,
            coalesced = s.coalesced_lists,
            pod_recorded = s.pod_recorded_lists,
            pod_fallback = s.pod_fallback_lists,
            pod_phys_submitted = s.pod_physical_lists_submitted,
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
            pool_recycled_unsub = pool.recycled_unsubmitted,
            pool_dropped = pool.dropped_over_cap,
            pool_idle = pool.idle_total,
            pool_in_flight = pool.in_flight,
            pod_state_elided = s.pod_state_elided,
            rej_away = STATS_POD_REJ[0].load(Ordering::Relaxed),
            rej_at_close = STATS_POD_REJ[1].load(Ordering::Relaxed),
            rej_budget = STATS_POD_REJ[2].load(Ordering::Relaxed),
            rej_unrec_bar = STATS_POD_REJ[3].load(Ordering::Relaxed),
            rej_loom = STATS_POD_REJ[4].load(Ordering::Relaxed),
            rej_rt_job = STATS_POD_REJ[5].load(Ordering::Relaxed),
            rej_no_stream = STATS_POD_REJ[6].load(Ordering::Relaxed),
            rej_slot = STATS_POD_REJ[7].load(Ordering::Relaxed),
            slot_none_bar = STATS_POD_SLOT[0].load(Ordering::Relaxed),
            slot_none_other = STATS_POD_SLOT[1].load(Ordering::Relaxed),
            slot_mismatch = STATS_POD_SLOT[2].load(Ordering::Relaxed),
            rej_no_run = STATS_POD_REJ[8].load(Ordering::Relaxed),
            rej_err = STATS_POD_REJ[9].load(Ordering::Relaxed),
            err_compile = STATS_POD_ERR[0].load(Ordering::Relaxed),
            err_replay_d3d = STATS_POD_ERR[1].load(Ordering::Relaxed),
            err_no_shrink = STATS_POD_ERR[2].load(Ordering::Relaxed),
            err_empty = STATS_POD_ERR[3].load(Ordering::Relaxed),
            tex_legalized,
            sink_mat_attempts = sink_stats.mat_attempts,
            sink_mat_replayed = sink_stats.mat_replayed,
            sink_mat_ops = sink_stats.mat_ops,
            sink_mat_double_skipped = sink_stats.mat_double_skipped,
            sink_mat_empty = sink_stats.mat_empty,
            sink_mat_errors = sink_stats.mat_errors,
            baphomet_loose_splits = s.baphomet_loose_splits,
            baphomet_inline_labels = s.baphomet_inline_labels,
            baphomet_suppressed_splits = STATS_BAPHOMET_SUPPRESSED_SPLITS.load(Ordering::Relaxed),
            baphomet_loose_merged = STATS_BAPHOMET_LOOSE_MERGED.load(Ordering::Relaxed),
            splits_raw_write = STATS_SPLITS_RAW_WRITE.load(Ordering::Relaxed),
            splits_job = STATS_SPLITS_JOB.load(Ordering::Relaxed),
            splits_rt = STATS_SPLITS_RT.load(Ordering::Relaxed),
            cross_list_barriers = STATS_CROSS_LIST_BARRIERS.load(Ordering::Relaxed),
            fb_other_top = %format_fb_other_top(),
            pod_fb_tex = s.fb_tex_barrier,
            pod_fb_other = s.fb_other,
            pod_physical_lists_per_frame = format_args!("{:.1}", d_physical as f64 / frames),
            "frame_compiler: logical={} physical={} coalesced={} pod_recorded={} pod_fallback={} pod_phys_submitted={} fb=[rtv={} tex={} mesh={} dmesh={} copy={} ind={} state={} other={}] baphomet=[loose={} labels={}]",
            s.logical_lists,
            s.physical_lists,
            s.coalesced_lists,
            s.pod_recorded_lists,
            s.pod_fallback_lists,
            s.pod_physical_lists_submitted,
            s.fb_rtv_dsv,
            s.fb_tex_barrier,
            s.fb_mesh_pso,
            s.fb_dispatch_mesh,
            s.fb_copy_clear,
            s.fb_indirect,
            s.fb_state,
            s.fb_other,
            s.baphomet_loose_splits,
            s.baphomet_inline_labels,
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
pub(crate) const STATE_BLEND_FACTOR: u16 = 0x1A;
pub(crate) const STATE_STENCIL_REF: u16 = 0x1B;
pub(crate) const STATE_DEPTH_BOUNDS: u16 = 0x1C;
pub(crate) const STATE_DEPTH_BIAS: u16 = 0x1D;
pub(crate) const STATE_SHADING_RATE: u16 = 0x1E;
pub(crate) const STATE_SHADING_RATE_IMAGE: u16 = 0x1F;

/// `DispatchOp::flags` bit indicating `DispatchMesh` instead of compute `Dispatch`.
pub(crate) const DISPATCH_FLAG_MESH: u32 = 1;

/// `CopyOp::kind` tags multiplexing copies, clears, discards, and `ExecuteIndirect`
/// without altering `frame_arena.rs`.
pub(crate) const COPY_KIND_BUFFER_REGION: u32 = 0;
pub(crate) const COPY_KIND_RESOURCE: u32 = 1;
pub(crate) const COPY_KIND_TEXTURE_REGION: u32 = 2;
pub(crate) const COPY_KIND_CLEAR_RTV: u32 = 3;
pub(crate) const COPY_KIND_CLEAR_DSV: u32 = 4;
pub(crate) const COPY_KIND_EXECUTE_INDIRECT: u32 = 5;
pub(crate) const COPY_KIND_DISCARD_RESOURCE: u32 = 6;
pub(crate) const COPY_KIND_CLEAR_UAV_UINT: u32 = 7;
pub(crate) const COPY_KIND_CLEAR_UAV_FLOAT: u32 = 8;
pub(crate) const COPY_KIND_RESOLVE: u32 = 9;
pub(crate) const COPY_KIND_WRITE_BUFFER_IMMEDIATE: u32 = 10;
pub(crate) const COPY_KIND_BEGIN_QUERY: u32 = 11;
pub(crate) const COPY_KIND_END_QUERY: u32 = 12;
pub(crate) const COPY_KIND_RESOLVE_QUERY_DATA: u32 = 13;

/// POD payload describing a `WriteBufferImmediate` (Baphomet inline `LabelWord`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct WriteBufferImmediatePod {
    pub(crate) dst_gpu_va: u64,
    pub(crate) value: u32,
    pub(crate) mode: u32,
}

/// POD payload describing a `BeginQuery` / `EndQuery` call.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct QueryOpPod {
    pub(crate) query_heap_raw: u64,
    pub(crate) query_type: i32,
    pub(crate) index: u32,
}

/// POD payload describing a `ResolveQueryData` call (`dst_buffer` in `CopyOp::dst_addr`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct ResolveQueryDataPod {
    pub(crate) query_heap_raw: u64,
    pub(crate) start_index: u32,
    pub(crate) num_queries: u32,
    pub(crate) query_type: i32,
    pub(crate) _pad: u32,
    pub(crate) dst_buffer_offset: u64,
}

/// POD payload describing a `ResolveSubresource` / `ResolveSubresourceRegion` call.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct ResolvePod {
    pub(crate) dst_sub: u32,
    pub(crate) src_sub: u32,
    pub(crate) format: u32,
    pub(crate) has_rect: u32,
    pub(crate) rect: ClearRectPod,
}

pub(crate) const MAX_RENDER_TARGETS: usize = 8;
pub(crate) const MAX_VERTEX_SLOTS: usize = 16;

/// POD rectangle matching `D3D12_RECT` for `ClearRenderTargetView`/`ClearDepthStencilView`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct ClearRectPod {
    pub(crate) left: i32,
    pub(crate) top: i32,
    pub(crate) right: i32,
    pub(crate) bottom: i32,
}

/// Input descriptor for [`pod_record_texture_barriers`].
#[derive(Clone)]
pub(crate) struct PodTextureBarrierInput {
    pub(crate) resource: ID3D12Resource,
    pub(crate) sync_before: u32,
    pub(crate) sync_after: u32,
    pub(crate) acc_before: u32,
    pub(crate) acc_after: u32,
    pub(crate) layout_before: u32,
    pub(crate) layout_after: u32,
    pub(crate) sub: [u32; 6],
    pub(crate) flags: u32,
}

/// POD copy payload describing a `CopyTextureRegion` call (resources stored in `CopyOp`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct CopyTextureRegionPod {
    pub(crate) dst_x: u32,
    pub(crate) dst_y: u32,
    pub(crate) dst_z: u32,
    pub(crate) dst_kind: u32,
    pub(crate) src_kind: u32,
    pub(crate) has_box: u32,
    pub(crate) dst_footprint_bytes: [u8; 32],
    pub(crate) src_footprint_bytes: [u8; 32],
    pub(crate) source_box: [u32; 6],
}

/// POD payload describing an `ExecuteIndirect` call (`arg`/`count` buffers in `CopyOp`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct ExecuteIndirectPod {
    pub(crate) sig_idx: u64,
    pub(crate) arg_offset: u64,
    pub(crate) count_offset: u64,
}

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
    BlendFactor(Option<[f32; 4]>),
    StencilRef(u32),
    DepthBounds { min: f32, max: f32 },
    DepthBias([f32; 3]),
    ShadingRate { base_rate: i32, combiners: Option<[i32; 2]> },
    ShadingRateImage(u64),
}

unsafe impl Pod for VertexBufferViewPod {}
unsafe impl Pod for IndexBufferViewPod {}
unsafe impl Pod for ViewportPod {}
unsafe impl Pod for ScissorPod {}
unsafe impl Pod for ClearRectPod {}
unsafe impl Pod for CopyTextureRegionPod {}
unsafe impl Pod for ExecuteIndirectPod {}
unsafe impl Pod for ResolvePod {}
unsafe impl Pod for WriteBufferImmediatePod {}
unsafe impl Pod for QueryOpPod {}
unsafe impl Pod for ResolveQueryDataPod {}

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
    pub(crate) last_blend_factor: Option<Option<[u32; 4]>>,
    pub(crate) last_stencil_ref: Option<u32>,
    pub(crate) last_depth_bounds: Option<[u32; 2]>,
    pub(crate) last_depth_bias: Option<[u32; 3]>,
    pub(crate) last_shading_rate: Option<(i32, Option<[i32; 2]>)>,
    pub(crate) last_shading_rate_image: Option<u64>,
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
            last_pso: POD_HANDLE_NONE,
            last_gfx_root: POD_HANDLE_NONE,
            last_cmp_root: POD_HANDLE_NONE,
            last_view_heap: POD_HANDLE_NONE,
            last_samp_heap: POD_HANDLE_NONE,
            last_topology: u32::MAX,
            last_rts: [0; MAX_RENDER_TARGETS],
            last_rt_count: 0,
            last_dsv: 0,
            rts_valid: false,
            last_ib: None,
            last_vbs: [None; MAX_VERTEX_SLOTS],
            last_blend_factor: None,
            last_stencil_ref: None,
            last_depth_bounds: None,
            last_depth_bias: None,
            last_shading_rate: None,
            last_shading_rate_image: None,
            elided: 0,
            emitted: 0,
        }
    }

    /// Resets cached state at physical command-list boundaries.
    pub(crate) fn reset(&mut self) {
        self.last_pso = POD_HANDLE_NONE;
        self.last_gfx_root = POD_HANDLE_NONE;
        self.last_cmp_root = POD_HANDLE_NONE;
        self.last_view_heap = POD_HANDLE_NONE;
        self.last_samp_heap = POD_HANDLE_NONE;
        self.last_topology = u32::MAX;
        self.last_rts = [0; MAX_RENDER_TARGETS];
        self.last_rt_count = 0;
        self.last_dsv = 0;
        self.rts_valid = false;
        self.last_ib = None;
        self.last_vbs = [None; MAX_VERTEX_SLOTS];
        self.last_blend_factor = None;
        self.last_stencil_ref = None;
        self.last_depth_bounds = None;
        self.last_depth_bias = None;
        self.last_shading_rate = None;
        self.last_shading_rate_image = None;
    }

    #[inline]
    pub(crate) fn should_bind_blend_factor(&mut self, factor: Option<[f32; 4]>) -> bool {
        let bits = factor.map(|f| f.map(f32::to_bits));
        if self.last_blend_factor == Some(bits) {
            self.elided += 1;
            return false;
        }
        self.last_blend_factor = Some(bits);
        self.emitted += 1;
        true
    }

    #[inline]
    pub(crate) fn should_bind_stencil_ref(&mut self, reference: u32) -> bool {
        if self.last_stencil_ref == Some(reference) {
            self.elided += 1;
            return false;
        }
        self.last_stencil_ref = Some(reference);
        self.emitted += 1;
        true
    }

    #[inline]
    pub(crate) fn should_bind_depth_bounds(&mut self, min: f32, max: f32) -> bool {
        let bits = [min.to_bits(), max.to_bits()];
        if self.last_depth_bounds == Some(bits) {
            self.elided += 1;
            return false;
        }
        self.last_depth_bounds = Some(bits);
        self.emitted += 1;
        true
    }

    #[inline]
    pub(crate) fn should_bind_depth_bias(&mut self, bias: [f32; 3]) -> bool {
        let bits = bias.map(f32::to_bits);
        if self.last_depth_bias == Some(bits) {
            self.elided += 1;
            return false;
        }
        self.last_depth_bias = Some(bits);
        self.emitted += 1;
        true
    }

    #[inline]
    pub(crate) fn should_bind_shading_rate(
        &mut self,
        base_rate: i32,
        combiners: Option<[i32; 2]>,
    ) -> bool {
        let key = (base_rate, combiners);
        if self.last_shading_rate == Some(key) {
            self.elided += 1;
            return false;
        }
        self.last_shading_rate = Some(key);
        self.emitted += 1;
        true
    }

    #[inline]
    pub(crate) fn should_bind_shading_rate_image(&mut self, res_idx: u64) -> bool {
        if self.last_shading_rate_image == Some(res_idx) {
            self.elided += 1;
            return false;
        }
        self.last_shading_rate_image = Some(res_idx);
        self.emitted += 1;
        true
    }

    #[inline]
    pub(crate) fn should_bind_pso(&mut self, pso: u64) -> bool {
        if pso != POD_HANDLE_NONE && self.last_pso == pso {
            self.elided += 1;
            return false;
        }
        self.last_pso = pso;
        self.emitted += 1;
        true
    }

    #[inline]
    pub(crate) fn should_bind_gfx_root(&mut self, root: u64) -> bool {
        if root != POD_HANDLE_NONE && self.last_gfx_root == root {
            self.elided += 1;
            return false;
        }
        self.last_gfx_root = root;
        self.emitted += 1;
        true
    }

    #[inline]
    pub(crate) fn should_bind_cmp_root(&mut self, root: u64) -> bool {
        if root != POD_HANDLE_NONE && self.last_cmp_root == root {
            self.elided += 1;
            return false;
        }
        self.last_cmp_root = root;
        self.emitted += 1;
        true
    }

    #[inline]
    pub(crate) fn should_bind_heaps(&mut self, view_heap: u64, samp_heap: u64) -> bool {
        if (view_heap != POD_HANDLE_NONE || samp_heap != POD_HANDLE_NONE)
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

#[inline]
fn write_state_bind(w: &mut PodStreamWriter<'_>, state: StateBindOp<'_>) {
    match state {
        StateBindOp::Pso(pso) => w.write_bind_table(
            BindTableOp {
                gpu_handle: pso,
                root_param: 0,
                heap_kind: STATE_PSO,
                word_count: 0,
                stage_mask: 0,
                flags: 0,
            },
            0,
            &[],
        ),
        StateBindOp::GraphicsRootSignature(root) => w.write_bind_table(
            BindTableOp {
                gpu_handle: root,
                root_param: 0,
                heap_kind: STATE_GFX_ROOT,
                word_count: 0,
                stage_mask: 0,
                flags: 0,
            },
            0,
            &[],
        ),
        StateBindOp::ComputeRootSignature(root) => w.write_bind_table(
            BindTableOp {
                gpu_handle: root,
                root_param: 0,
                heap_kind: STATE_CMP_ROOT,
                word_count: 0,
                stage_mask: 0,
                flags: 0,
            },
            0,
            &[],
        ),
        StateBindOp::DescriptorHeaps { view_heap, sampler_heap } => {
            let pair = [view_heap, sampler_heap];
            w.write_bind_table(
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
        StateBindOp::Topology(topology) => w.write_bind_table(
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
        ),
        StateBindOp::RenderTargets { rts, dsv } => {
            let count = rts.len().min(MAX_RENDER_TARGETS);
            let mut buf = [0u64; 2 + MAX_RENDER_TARGETS];
            buf[0] = count as u64;
            buf[1] = dsv;
            buf[2..2 + count].copy_from_slice(&rts[..count]);
            w.write_bind_table(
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
        StateBindOp::VertexBuffers { start_slot, views } => w.write_bind_table(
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
        ),
        StateBindOp::IndexBuffer(view) => w.write_bind_table(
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
        ),
        StateBindOp::Viewports(viewports) => w.write_bind_table(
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
        ),
        StateBindOp::Scissors(scissors) => w.write_bind_table(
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
        ),
        StateBindOp::BlendFactor(factor) => {
            let words: [u32; 5] = match factor {
                Some(f) => [1, f[0].to_bits(), f[1].to_bits(), f[2].to_bits(), f[3].to_bits()],
                None => [0; 5],
            };
            w.write_bind_table(
                BindTableOp {
                    gpu_handle: 0,
                    root_param: 0,
                    heap_kind: STATE_BLEND_FACTOR,
                    word_count: 5,
                    stage_mask: 0,
                    flags: 0,
                },
                0,
                pod_slice_bytes(&words),
            );
        }
        StateBindOp::StencilRef(reference) => w.write_bind_table(
            BindTableOp {
                gpu_handle: u64::from(reference),
                root_param: 0,
                heap_kind: STATE_STENCIL_REF,
                word_count: 0,
                stage_mask: 0,
                flags: 0,
            },
            0,
            &[],
        ),
        StateBindOp::DepthBounds { min, max } => {
            let words = [min.to_bits(), max.to_bits()];
            w.write_bind_table(
                BindTableOp {
                    gpu_handle: 0,
                    root_param: 0,
                    heap_kind: STATE_DEPTH_BOUNDS,
                    word_count: 2,
                    stage_mask: 0,
                    flags: 0,
                },
                0,
                pod_slice_bytes(&words),
            );
        }
        StateBindOp::DepthBias(bias) => {
            let words = bias.map(f32::to_bits);
            w.write_bind_table(
                BindTableOp {
                    gpu_handle: 0,
                    root_param: 0,
                    heap_kind: STATE_DEPTH_BIAS,
                    word_count: 3,
                    stage_mask: 0,
                    flags: 0,
                },
                0,
                pod_slice_bytes(&words),
            );
        }
        StateBindOp::ShadingRate { base_rate, combiners } => {
            let words: [u32; 4] = match combiners {
                Some([c0, c1]) => [1, base_rate as u32, c0 as u32, c1 as u32],
                None => [0, base_rate as u32, 0, 0],
            };
            w.write_bind_table(
                BindTableOp {
                    gpu_handle: 0,
                    root_param: 0,
                    heap_kind: STATE_SHADING_RATE,
                    word_count: 4,
                    stage_mask: 0,
                    flags: 0,
                },
                0,
                pod_slice_bytes(&words),
            );
        }
        StateBindOp::ShadingRateImage(res_idx) => {
            w.write_bind_table(
                BindTableOp {
                    gpu_handle: res_idx,
                    root_param: 0,
                    heap_kind: STATE_SHADING_RATE_IMAGE,
                    word_count: 0,
                    stage_mask: 0,
                    flags: 0,
                },
                0,
                &[],
            );
        }
    }
}

/// Writes raw Enhanced Barrier bytes into `w` preserving exact element count and size.
#[inline]
fn write_barrier_raw(
    w: &mut PodStreamWriter<'_>,
    count: u32,
    elem_size: u32,
    sync_scope: u32,
    raw: &[u8],
) {
    debug_assert_eq!(raw.len(), (count as usize) * (elem_size as usize));
    if elem_size == 1 {
        w.write_barrier_pod(sync_scope, 0, 0, raw);
        return;
    }
    match sync_scope {
        pod_replay::BARRIER_SCOPE_GLOBAL
            if elem_size as usize == std::mem::size_of::<D3D12_GLOBAL_BARRIER>() =>
        {
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct RawGlobal([u8; std::mem::size_of::<D3D12_GLOBAL_BARRIER>()]);
            unsafe impl Pod for RawGlobal {}
            let slice = unsafe {
                std::slice::from_raw_parts(raw.as_ptr().cast::<RawGlobal>(), count as usize)
            };
            w.write_barrier_pod(sync_scope, 0, 0, slice);
        }
        pod_replay::BARRIER_SCOPE_BUFFER
            if elem_size as usize == std::mem::size_of::<D3D12_BUFFER_BARRIER>() =>
        {
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct RawBuffer([u8; std::mem::size_of::<D3D12_BUFFER_BARRIER>()]);
            unsafe impl Pod for RawBuffer {}
            let slice = unsafe {
                std::slice::from_raw_parts(raw.as_ptr().cast::<RawBuffer>(), count as usize)
            };
            w.write_barrier_pod(sync_scope, 0, 0, slice);
        }
        pod_replay::BARRIER_SCOPE_TEXTURE
            if elem_size as usize == std::mem::size_of::<D3D12_TEXTURE_BARRIER>() =>
        {
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct RawTexture([u8; std::mem::size_of::<D3D12_TEXTURE_BARRIER>()]);
            unsafe impl Pod for RawTexture {}
            let slice = unsafe {
                std::slice::from_raw_parts(raw.as_ptr().cast::<RawTexture>(), count as usize)
            };
            w.write_barrier_pod(sync_scope, 0, 0, slice);
        }
        _ => {}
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
            StateBindOp::BlendFactor(_)
            | StateBindOp::StencilRef(_)
            | StateBindOp::DepthBounds { .. }
            | StateBindOp::DepthBias(_)
            | StateBindOp::ShadingRate { .. }
            | StateBindOp::ShadingRateImage(_) => {
                write_state_bind(&mut PodStreamWriter::new(&mut self.stream), state);
            }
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
    fn set_blend_factor(&mut self, _factor: Option<[f32; 4]>) {}
    fn set_stencil_ref(&mut self, _reference: u32) {}
    fn set_depth_bounds(&mut self, _min: f32, _max: f32) {}
    fn set_depth_bias(&mut self, _bias: [f32; 3]) {}
    fn set_shading_rate(&mut self, _base_rate: i32, _combiners: Option<[i32; 2]>) {}
    fn set_shading_rate_image(&mut self, _res_idx: u64) {}
    fn bind_table(&mut self, op: BindTableOp);
    fn set_root_const(&mut self, root_param: u16, dest_offset: u16, words: &[u32]);
    fn set_root_const_staged(
        &mut self,
        root_param: u16,
        dest_offset: u16,
        _stage_mask: u32,
        words: &[u32],
    ) {
        self.set_root_const(root_param, dest_offset, words);
    }
    fn draw(&mut self, op: DrawOp, flags: u8);
    fn dispatch(&mut self, op: DispatchOp, flags: u8);
    fn copy(&mut self, op: CopyOp, flags: u8);
    fn copy_with_payload(&mut self, op: CopyOp, flags: u8, _payload: &[u8]) {
        self.copy(op, flags);
    }
    fn barrier(&mut self, count: u32, elem_size: u32, sync_scope: u32, raw_bytes: &[u8]);
    fn barrier_at(
        &mut self,
        _stream_idx: usize,
        _op_idx: usize,
        count: u32,
        elem_size: u32,
        sync_scope: u32,
        raw_bytes: &[u8],
    ) {
        self.barrier(count, elem_size, sync_scope, raw_bytes);
    }
    fn marker(&mut self, op: MarkerOp, name: &str);
    /// Invoked when a physical batch transitions from one coalesced logical
    /// stream to the next; `prev_had_writes` is true when the prior stream
    /// recorded GPU write ops without a trailing full global barrier.
    fn on_stream_boundary(&mut self, _prev_had_writes: bool) {}
    fn end_batch(&mut self, batch: &CompiledBatch);
}

/// Identity/remapping hook translating per-stream local 0-based handles into
/// unified COM-deduplicated 0-based indices across merged logical command lists.
pub(crate) trait HandleRemapper {
    fn map_pso(&self, stream_idx: usize, key: u64) -> u64;
    fn map_root(&self, stream_idx: usize, key: u64) -> u64;
    fn map_heap(&self, stream_idx: usize, key: u64) -> u64;
    fn map_resource(&self, stream_idx: usize, key: u64) -> u64;
    fn map_rtv(&self, _stream_idx: usize, key: u64) -> u64 { key }
    fn map_dsv(&self, _stream_idx: usize, key: u64) -> u64 { key }
    fn map_uav(&self, _stream_idx: usize, key: u64) -> u64 { key }
    fn map_cmd_sig(&self, _stream_idx: usize, key: u64) -> u64 { key }
}

pub(crate) struct IdentityRemapper;

impl HandleRemapper for IdentityRemapper {
    #[inline(always)]
    fn map_pso(&self, _stream_idx: usize, key: u64) -> u64 { key }
    #[inline(always)]
    fn map_root(&self, _stream_idx: usize, key: u64) -> u64 { key }
    #[inline(always)]
    fn map_heap(&self, _stream_idx: usize, key: u64) -> u64 { key }
    #[inline(always)]
    fn map_resource(&self, _stream_idx: usize, key: u64) -> u64 { key }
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
    compile_and_replay_streams_remapped(streams, config, &IdentityRemapper, sink)
}

/// Like [`compile_and_replay_streams`], remapping every stream's local 0-based
/// handles through `remapper` before state-elision and replay so merged lists
/// never collide on local index `0` and genuinely elide shared COM objects.
pub(crate) fn compile_and_replay_streams_remapped<S: ReplaySink, R: HandleRemapper>(
    streams: &[PodStream],
    config: FrameCompilerConfig,
    remapper: &R,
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

    const PEND_BLEND: u8 = 1 << 0;
    const PEND_STENCIL: u8 = 1 << 1;
    const PEND_DEPTH_BOUNDS: u8 = 1 << 2;
    const PEND_SHADING_RATE: u8 = 1 << 3;
    const PEND_SHADING_RATE_IMG: u8 = 1 << 4;
    const PEND_DEPTH_BIAS: u8 = 1 << 5;
    let flush_pending_defaults =
        |pending: &mut u8, state: &mut PhysicalPipelineState, sink: &mut dyn ReplaySink| {
            if *pending == 0 {
                return;
            }
            if (*pending & PEND_BLEND) != 0 {
                if let Some(Some(_)) = state.last_blend_factor {
                    sink.set_blend_factor(Some([1.0; 4]));
                    state.last_blend_factor = Some(Some([1.0f32.to_bits(); 4]));
                }
            }
            if (*pending & PEND_STENCIL) != 0 && state.last_stencil_ref.is_some_and(|r| r != 0) {
                sink.set_stencil_ref(0);
                state.last_stencil_ref = Some(0);
            }
            let default_db = [0.0f32.to_bits(), 1.0f32.to_bits()];
            if (*pending & PEND_DEPTH_BOUNDS) != 0
                && state.last_depth_bounds.is_some_and(|db| db != default_db)
            {
                sink.set_depth_bounds(0.0, 1.0);
                state.last_depth_bounds = Some(default_db);
            }
            if (*pending & PEND_SHADING_RATE) != 0
                && state.last_shading_rate.is_some_and(|sr| sr != (0, None))
            {
                sink.set_shading_rate(0, None);
                state.last_shading_rate = Some((0, None));
            }
            if (*pending & PEND_SHADING_RATE_IMG) != 0
                && state.last_shading_rate_image.is_some_and(|img| img != POD_HANDLE_NONE)
            {
                sink.set_shading_rate_image(POD_HANDLE_NONE);
                state.last_shading_rate_image = Some(POD_HANDLE_NONE);
            }
            if (*pending & PEND_DEPTH_BIAS) != 0 {
                if state.last_pso != POD_HANDLE_NONE {
                    // D3D12 spec: `SetPipelineState` resets dynamic depth bias to
                    // the PSO's baked bias without clobbering a non-zero baked bias.
                    sink.set_pso(state.last_pso);
                }
                state.last_depth_bias = None;
            }
            *pending = 0;
        };

    for batch in out.batches() {
        state.reset();
        sink.begin_batch(batch);
        let mut prev_stream: Option<usize> = None;
        let mut pending_defaults: u8 = 0;
        let mut stream_had_write = false;
        for &span in out.batch_spans(batch) {
            let s_idx = span.stream_idx as usize;
            if prev_stream.is_some_and(|p| p != s_idx) {
                sink.on_stream_boundary(stream_had_write);
                stream_had_write = false;
                // Lazily arm D3D12 new-list default resets: if the next merged list
                // explicitly binds identical dynamic FF state, elision still wins (0 calls);
                // if it draws or binds a PSO without matching DepthBias, reset before draw.
                pending_defaults = 0;
                let default_bf = [1.0f32.to_bits(); 4];
                if matches!(state.last_blend_factor, Some(Some(bf)) if bf != default_bf) {
                    pending_defaults |= PEND_BLEND;
                }
                if state.last_stencil_ref.is_some_and(|r| r != 0) {
                    pending_defaults |= PEND_STENCIL;
                }
                let default_db = [0.0f32.to_bits(), 1.0f32.to_bits()];
                if state.last_depth_bounds.is_some_and(|db| db != default_db) {
                    pending_defaults |= PEND_DEPTH_BOUNDS;
                }
                if state.last_shading_rate.is_some_and(|sr| sr != (0, None)) {
                    pending_defaults |= PEND_SHADING_RATE;
                }
                if state.last_shading_rate_image.is_some_and(|img| img != POD_HANDLE_NONE) {
                    pending_defaults |= PEND_SHADING_RATE_IMG;
                }
                if state.last_depth_bias.is_some() {
                    pending_defaults |= PEND_DEPTH_BIAS;
                }
            }
            prev_stream = Some(s_idx);
            let stream = &streams[s_idx];
            let mut op_idx = span.op_start as usize;
            for op in stream.iter_span(span) {
                let cur_op_idx = op_idx;
                op_idx += 1;
                match op.kind {
                    OpcodeKind::BindTable => {
                        let Some(bt) = op.as_bind_table() else { continue };
                        match bt.heap_kind {
                            STATE_PSO => {
                                let mapped = remapper.map_pso(s_idx, bt.gpu_handle);
                                if (pending_defaults & PEND_DEPTH_BIAS) != 0 {
                                    pending_defaults &= !PEND_DEPTH_BIAS;
                                    // Never elide `SetPipelineState` across a list boundary
                                    // when the prior list left dynamic depth bias set.
                                    state.last_pso = POD_HANDLE_NONE;
                                }
                                if mapped != POD_HANDLE_NONE && state.should_bind_pso(mapped) {
                                    sink.set_pso(mapped);
                                    // D3D12 spec: SetPipelineState resets dynamic depth bias to the PSO's bias.
                                    state.last_depth_bias = None;
                                }
                            }
                            STATE_GFX_ROOT => {
                                let mapped = remapper.map_root(s_idx, bt.gpu_handle);
                                if mapped != POD_HANDLE_NONE && state.should_bind_gfx_root(mapped) {
                                    sink.set_gfx_root_signature(mapped);
                                }
                            }
                            STATE_CMP_ROOT => {
                                let mapped = remapper.map_root(s_idx, bt.gpu_handle);
                                if mapped != POD_HANDLE_NONE && state.should_bind_cmp_root(mapped) {
                                    sink.set_cmp_root_signature(mapped);
                                }
                            }
                            STATE_DESC_HEAPS => {
                                u64_scratch.clear();
                                if op.copy_payload_pod(&mut u64_scratch) && u64_scratch.len() == 2 {
                                    let vh = if u64_scratch[0] == POD_HANDLE_NONE {
                                        POD_HANDLE_NONE
                                    } else {
                                        remapper.map_heap(s_idx, u64_scratch[0])
                                    };
                                    let sh = if u64_scratch[1] == POD_HANDLE_NONE {
                                        POD_HANDLE_NONE
                                    } else {
                                        remapper.map_heap(s_idx, u64_scratch[1])
                                    };
                                    if state.should_bind_heaps(vh, sh) {
                                        sink.set_descriptor_heaps(vh, sh);
                                    }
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
                                    let raw_dsv = u64_scratch[1];
                                    let dsv = if raw_dsv == 0 {
                                        0
                                    } else {
                                        let m = remapper.map_dsv(s_idx, raw_dsv - 1);
                                        if m == POD_HANDLE_NONE { 0 } else { m + 1 }
                                    };
                                    for slot in &mut u64_scratch[2..2 + count] {
                                        *slot = remapper.map_rtv(s_idx, *slot);
                                    }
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
                            STATE_BLEND_FACTOR => {
                                words_scratch.clear();
                                if op.copy_payload_pod(&mut words_scratch)
                                    && words_scratch.len() == 5
                                {
                                    pending_defaults &= !PEND_BLEND;
                                    let factor = (words_scratch[0] != 0).then(|| {
                                        [
                                            f32::from_bits(words_scratch[1]),
                                            f32::from_bits(words_scratch[2]),
                                            f32::from_bits(words_scratch[3]),
                                            f32::from_bits(words_scratch[4]),
                                        ]
                                    });
                                    if state.should_bind_blend_factor(factor) {
                                        sink.set_blend_factor(factor);
                                    }
                                }
                            }
                            STATE_STENCIL_REF => {
                                pending_defaults &= !PEND_STENCIL;
                                let reference = bt.gpu_handle as u32;
                                if state.should_bind_stencil_ref(reference) {
                                    sink.set_stencil_ref(reference);
                                }
                            }
                            STATE_DEPTH_BOUNDS => {
                                words_scratch.clear();
                                if op.copy_payload_pod(&mut words_scratch)
                                    && words_scratch.len() == 2
                                {
                                    pending_defaults &= !PEND_DEPTH_BOUNDS;
                                    let min = f32::from_bits(words_scratch[0]);
                                    let max = f32::from_bits(words_scratch[1]);
                                    if state.should_bind_depth_bounds(min, max) {
                                        sink.set_depth_bounds(min, max);
                                    }
                                }
                            }
                            STATE_DEPTH_BIAS => {
                                words_scratch.clear();
                                if op.copy_payload_pod(&mut words_scratch)
                                    && words_scratch.len() == 3
                                {
                                    pending_defaults &= !PEND_DEPTH_BIAS;
                                    let bias = [
                                        f32::from_bits(words_scratch[0]),
                                        f32::from_bits(words_scratch[1]),
                                        f32::from_bits(words_scratch[2]),
                                    ];
                                    if state.should_bind_depth_bias(bias) {
                                        sink.set_depth_bias(bias);
                                    }
                                }
                            }
                            STATE_SHADING_RATE => {
                                words_scratch.clear();
                                if op.copy_payload_pod(&mut words_scratch)
                                    && words_scratch.len() == 4
                                {
                                    pending_defaults &= !PEND_SHADING_RATE;
                                    let base_rate = words_scratch[1] as i32;
                                    let combiners = (words_scratch[0] != 0)
                                        .then_some([words_scratch[2] as i32, words_scratch[3] as i32]);
                                    if state.should_bind_shading_rate(base_rate, combiners) {
                                        sink.set_shading_rate(base_rate, combiners);
                                    }
                                }
                            }
                            STATE_SHADING_RATE_IMAGE => {
                                pending_defaults &= !PEND_SHADING_RATE_IMG;
                                let mapped = if bt.gpu_handle == POD_HANDLE_NONE {
                                    POD_HANDLE_NONE
                                } else {
                                    remapper.map_resource(s_idx, bt.gpu_handle)
                                };
                                if state.should_bind_shading_rate_image(mapped) {
                                    sink.set_shading_rate_image(mapped);
                                }
                            }
                            _ => sink.bind_table(bt),
                        }
                    }
                    OpcodeKind::RootConst => {
                        if let Some(rc) = op.as_root_const() {
                            words_scratch.clear();
                            if op.copy_payload_pod(&mut words_scratch) {
                                sink.set_root_const_staged(
                                    rc.root_param,
                                    rc.dest_offset,
                                    rc.stage_mask,
                                    &words_scratch,
                                );
                            }
                        }
                    }
                    OpcodeKind::Draw => {
                        if let Some(d) = op.as_draw() {
                            flush_pending_defaults(&mut pending_defaults, &mut state, sink);
                            sink.draw(d, op.header.flags);
                            stream_had_write = true;
                        }
                    }
                    OpcodeKind::Dispatch => {
                        if let Some(d) = op.as_dispatch() {
                            if (d.flags & DISPATCH_FLAG_MESH) != 0 {
                                flush_pending_defaults(&mut pending_defaults, &mut state, sink);
                            }
                            sink.dispatch(d, op.header.flags);
                            stream_had_write = true;
                        }
                    }
                    OpcodeKind::Copy => {
                        if let Some(mut c) = op.as_copy() {
                            if !matches!(c.kind, COPY_KIND_BEGIN_QUERY | COPY_KIND_END_QUERY) {
                                stream_had_write = true;
                            }
                            match c.kind {
                                COPY_KIND_BUFFER_REGION
                                | COPY_KIND_RESOURCE
                                | COPY_KIND_TEXTURE_REGION => {
                                    c.dst_addr = remapper.map_resource(s_idx, c.dst_addr);
                                    c.src_addr = remapper.map_resource(s_idx, c.src_addr);
                                    sink.copy_with_payload(c, op.header.flags, op.payload_bytes());
                                }
                                COPY_KIND_CLEAR_RTV => {
                                    c.dst_addr = remapper.map_rtv(s_idx, c.dst_addr);
                                    sink.copy_with_payload(c, op.header.flags, op.payload_bytes());
                                }
                                COPY_KIND_CLEAR_DSV => {
                                    c.dst_addr = remapper.map_dsv(s_idx, c.dst_addr);
                                    sink.copy_with_payload(c, op.header.flags, op.payload_bytes());
                                }
                                COPY_KIND_EXECUTE_INDIRECT => {
                                    flush_pending_defaults(&mut pending_defaults, &mut state, sink);
                                    c.dst_addr = remapper.map_resource(s_idx, c.dst_addr);
                                    if c.src_addr != POD_HANDLE_NONE {
                                        c.src_addr = remapper.map_resource(s_idx, c.src_addr);
                                    }
                                    let raw = op.payload_bytes();
                                    if raw.len() >= std::mem::size_of::<ExecuteIndirectPod>() {
                                        let mut ei = ExecuteIndirectPod::default();
                                        // SAFETY: `ExecuteIndirectPod` is `#[repr(C)]` POD.
                                        unsafe {
                                            std::ptr::copy_nonoverlapping(
                                                raw.as_ptr(),
                                                std::ptr::from_mut(&mut ei).cast::<u8>(),
                                                std::mem::size_of::<ExecuteIndirectPod>(),
                                            );
                                        }
                                        ei.sig_idx = remapper.map_cmd_sig(s_idx, ei.sig_idx);
                                        sink.copy_with_payload(
                                            c,
                                            op.header.flags,
                                            pod_slice_bytes(std::slice::from_ref(&ei)),
                                        );
                                        // D3D12 spec: ExecuteIndirect may overwrite IA vertex/index
                                        // buffer bindings (e.g. MDEI signatures), so never elide
                                        // subsequent VBV/IBV re-binds.
                                        state.last_ib = None;
                                        state.last_vbs = [None; MAX_VERTEX_SLOTS];
                                    }
                                }
                                COPY_KIND_DISCARD_RESOURCE => {
                                    c.dst_addr = remapper.map_resource(s_idx, c.dst_addr);
                                    sink.copy_with_payload(c, op.header.flags, op.payload_bytes());
                                }
                                COPY_KIND_CLEAR_UAV_UINT | COPY_KIND_CLEAR_UAV_FLOAT => {
                                    c.dst_addr = remapper.map_uav(s_idx, c.dst_addr);
                                    c.src_addr = remapper.map_resource(s_idx, c.src_addr);
                                    sink.copy_with_payload(c, op.header.flags, op.payload_bytes());
                                }
                                COPY_KIND_RESOLVE => {
                                    c.dst_addr = remapper.map_resource(s_idx, c.dst_addr);
                                    c.src_addr = remapper.map_resource(s_idx, c.src_addr);
                                    sink.copy_with_payload(c, op.header.flags, op.payload_bytes());
                                }
                                COPY_KIND_WRITE_BUFFER_IMMEDIATE
                                | COPY_KIND_BEGIN_QUERY
                                | COPY_KIND_END_QUERY => {
                                    sink.copy_with_payload(c, op.header.flags, op.payload_bytes());
                                }
                                COPY_KIND_RESOLVE_QUERY_DATA => {
                                    c.dst_addr = remapper.map_resource(s_idx, c.dst_addr);
                                    sink.copy_with_payload(c, op.header.flags, op.payload_bytes());
                                }
                                _ => sink.copy_with_payload(c, op.header.flags, op.payload_bytes()),
                            }
                        }
                    }
                    OpcodeKind::Barrier => {
                        if let Some(b) = op.as_barrier() {
                            let raw = op.payload_bytes();
                            if b.sync_scope == pod_replay::BARRIER_SCOPE_GLOBAL
                                && b.elem_size as usize == std::mem::size_of::<D3D12_GLOBAL_BARRIER>()
                            {
                                let n = raw.len() / b.elem_size as usize;
                                for i in 0..n {
                                    let mut gb = D3D12_GLOBAL_BARRIER::default();
                                    // SAFETY: bounded read of packed `D3D12_GLOBAL_BARRIER`.
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(
                                            raw.as_ptr().add(i * b.elem_size as usize),
                                            std::ptr::from_mut(&mut gb).cast::<u8>(),
                                            b.elem_size as usize,
                                        );
                                    }
                                    if (gb.SyncBefore.0 as u32) == crate::barriers::SYNC_ALL
                                        && (gb.SyncAfter.0 as u32) == crate::barriers::SYNC_ALL
                                        && (gb.AccessBefore.0 as u32) == crate::barriers::ACCESS_COMMON
                                        && (gb.AccessAfter.0 as u32) == crate::barriers::ACCESS_COMMON
                                    {
                                        stream_had_write = false;
                                        break;
                                    }
                                }
                            }
                            sink.barrier_at(
                                s_idx,
                                cur_op_idx,
                                b.count,
                                b.elem_size,
                                b.sync_scope,
                                raw,
                            );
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

// ---------------------------------------------------------------------------
// `.bcpod` Single-Frame Capture (`LARP_DUMP_BCPOD=<path>`) & Lane 3 Hook Surface
// ---------------------------------------------------------------------------

static BCPOD_DUMP_DONE: AtomicU8 = AtomicU8::new(0);

/// Converts one runtime [`PodStream`] into a zero-COM portable [`IrStream`] for
/// `.bcpod` serialization and offline `larp-rendergraph` replay.
pub(crate) fn pod_stream_to_ir_stream(stream: &PodStream) -> IrStream {
    let mut out = IrStream::new(stream.worker_id, stream.queue_id, stream.stream_seq);
    let mut u64_buf: Vec<u64> = Vec::new();
    let mut u32_buf: Vec<u32> = Vec::new();
    let mut vb_buf: Vec<VertexBufferViewPod> = Vec::new();
    let mut ib_buf: Vec<IndexBufferViewPod> = Vec::new();
    let mut vp_buf: Vec<ViewportPod> = Vec::new();
    let mut sc_buf: Vec<ScissorPod> = Vec::new();
    for op in stream.iter() {
        match op.kind {
            OpcodeKind::Nop => out.push(&IrCmd::Nop),
            OpcodeKind::BindTable => {
                let Some(bt) = op.as_bind_table() else { continue };
                match bt.heap_kind {
                    STATE_PSO => out.push(&IrCmd::SetPso { handle: bt.gpu_handle, flags: 0 }),
                    STATE_GFX_ROOT => out.push(&IrCmd::SetRootSig { compute: false, handle: bt.gpu_handle }),
                    STATE_CMP_ROOT => out.push(&IrCmd::SetRootSig { compute: true, handle: bt.gpu_handle }),
                    STATE_DESC_HEAPS => {
                        u64_buf.clear();
                        if op.copy_payload_pod(&mut u64_buf) && u64_buf.len() == 2 {
                            out.push(&IrCmd::SetDescriptorHeaps { view_heap: u64_buf[0], sampler_heap: u64_buf[1] });
                        }
                    }
                    STATE_TOPOLOGY => out.push(&IrCmd::SetTopology(bt.gpu_handle as u32)),
                    STATE_RTS_DSV => {
                        u64_buf.clear();
                        if op.copy_payload_pod(&mut u64_buf) && u64_buf.len() >= 2 {
                            let n = (u64_buf[0] as usize).min(u64_buf.len() - 2).min(MAX_RENDER_TARGETS);
                            out.push(&IrCmd::SetRtvDsv { rtvs: u64_buf[2..2 + n].to_vec(), dsv: u64_buf[1] });
                        }
                    }
                    STATE_VERTEX_BUFFERS => {
                        vb_buf.clear();
                        if op.copy_payload_pod(&mut vb_buf) {
                            let views = vb_buf.iter().map(|v| larp_ir_cmd::VertexBufferViewIr {
                                gpu_va: v.gpu_va,
                                size_bytes: v.size_bytes,
                                stride_bytes: v.stride_bytes,
                            }).collect();
                            out.push(&IrCmd::SetVertexBuffers { start_slot: bt.root_param, views });
                        }
                    }
                    STATE_INDEX_BUFFER => {
                        ib_buf.clear();
                        if op.copy_payload_pod(&mut ib_buf) && let Some(&ib) = ib_buf.first() {
                            out.push(&IrCmd::SetIndexBuffer(larp_ir_cmd::IndexBufferViewIr {
                                gpu_va: ib.gpu_va,
                                size_bytes: ib.size_bytes,
                                format: ib.format,
                            }));
                        }
                    }
                    STATE_VIEWPORTS => {
                        vp_buf.clear();
                        if op.copy_payload_pod(&mut vp_buf) {
                            let vps = vp_buf.iter().map(|v| larp_ir_cmd::ViewportIr {
                                top_left_x: v.top_left_x,
                                top_left_y: v.top_left_y,
                                width: v.width,
                                height: v.height,
                                min_depth: v.min_depth,
                                max_depth: v.max_depth,
                            }).collect();
                            out.push(&IrCmd::SetViewports(vps));
                        }
                    }
                    STATE_SCISSORS => {
                        sc_buf.clear();
                        if op.copy_payload_pod(&mut sc_buf) {
                            let scs = sc_buf.iter().map(|r| larp_ir_cmd::RectIr {
                                left: r.left,
                                top: r.top,
                                right: r.right,
                                bottom: r.bottom,
                            }).collect();
                            out.push(&IrCmd::SetScissors(scs));
                        }
                    }
                    STATE_BLEND_FACTOR => {
                        u32_buf.clear();
                        if op.copy_payload_pod(&mut u32_buf) && u32_buf.len() == 5 {
                            let f = (u32_buf[0] != 0).then(|| [
                                f32::from_bits(u32_buf[1]),
                                f32::from_bits(u32_buf[2]),
                                f32::from_bits(u32_buf[3]),
                                f32::from_bits(u32_buf[4]),
                            ]);
                            out.push(&IrCmd::SetBlendFactor(f));
                        }
                    }
                    STATE_STENCIL_REF => out.push(&IrCmd::SetStencilRef(bt.gpu_handle as u32)),
                    STATE_DEPTH_BOUNDS => {
                        u32_buf.clear();
                        if op.copy_payload_pod(&mut u32_buf) && u32_buf.len() == 2 {
                            out.push(&IrCmd::SetDepthBounds {
                                min: f32::from_bits(u32_buf[0]),
                                max: f32::from_bits(u32_buf[1]),
                            });
                        }
                    }
                    STATE_DEPTH_BIAS => {
                        u32_buf.clear();
                        if op.copy_payload_pod(&mut u32_buf) && u32_buf.len() == 3 {
                            out.push(&IrCmd::SetDepthBias([
                                f32::from_bits(u32_buf[0]),
                                f32::from_bits(u32_buf[1]),
                                f32::from_bits(u32_buf[2]),
                            ]));
                        }
                    }
                    STATE_SHADING_RATE => {
                        u32_buf.clear();
                        if op.copy_payload_pod(&mut u32_buf) && u32_buf.len() == 4 {
                            let combiners = (u32_buf[0] != 0).then_some([u32_buf[2] as i32, u32_buf[3] as i32]);
                            out.push(&IrCmd::SetShadingRate { base_rate: u32_buf[1] as i32, combiners });
                        }
                    }
                    STATE_SHADING_RATE_IMAGE => {
                        out.push(&IrCmd::SetShadingRateImage { resource_handle: bt.gpu_handle });
                    }
                    BIND_GFX_TABLE => out.push(&IrCmd::BindRootTable { compute: false, root_param: bt.root_param, gpu_handle: bt.gpu_handle }),
                    BIND_CMP_TABLE => out.push(&IrCmd::BindRootTable { compute: true, root_param: bt.root_param, gpu_handle: bt.gpu_handle }),
                    BIND_GFX_CBV => out.push(&IrCmd::BindRootCbv { compute: false, root_param: bt.root_param, gpu_va: bt.gpu_handle }),
                    BIND_CMP_CBV => out.push(&IrCmd::BindRootCbv { compute: true, root_param: bt.root_param, gpu_va: bt.gpu_handle }),
                    BIND_GFX_SRV => out.push(&IrCmd::BindRootSrv { compute: false, root_param: bt.root_param, gpu_va: bt.gpu_handle }),
                    BIND_CMP_SRV => out.push(&IrCmd::BindRootSrv { compute: true, root_param: bt.root_param, gpu_va: bt.gpu_handle }),
                    BIND_GFX_UAV => out.push(&IrCmd::BindRootUav { compute: false, root_param: bt.root_param, gpu_va: bt.gpu_handle }),
                    BIND_CMP_UAV => out.push(&IrCmd::BindRootUav { compute: true, root_param: bt.root_param, gpu_va: bt.gpu_handle }),
                    _ => {}
                }
            }
            OpcodeKind::RootConst => {
                if let Some(rc) = op.as_root_const() {
                    u32_buf.clear();
                    if op.copy_payload_pod(&mut u32_buf) {
                        out.push(&IrCmd::SetRootConstants {
                            compute: rc.stage_mask == ROOT_STAGE_CMP,
                            root_param: rc.root_param,
                            dest_offset: rc.dest_offset,
                            words: u32_buf.clone(),
                        });
                    }
                }
            }
            OpcodeKind::Draw => {
                if let Some(d) = op.as_draw() {
                    let args = larp_ir_cmd::DrawArgsIr {
                        pso_id: d.pso_id,
                        count: d.vertex_or_index_count,
                        instance_count: d.instance_count,
                        first: d.first_vertex_or_index,
                        base_vertex: d.base_vertex,
                        first_instance: d.first_instance,
                        pass_id: d.pass_id,
                        flags: d.flags,
                    };
                    if (d.flags & 1) != 0 {
                        out.push(&IrCmd::DrawIndexedInstanced(args));
                    } else {
                        out.push(&IrCmd::DrawInstanced(args));
                    }
                }
            }
            OpcodeKind::Dispatch => {
                if let Some(d) = op.as_dispatch() {
                    let args = larp_ir_cmd::DispatchArgsIr {
                        pso_id: d.pso_id,
                        groups_x: d.groups_x,
                        groups_y: d.groups_y,
                        groups_z: d.groups_z,
                        pass_id: d.pass_id,
                        flags: d.flags,
                    };
                    if (d.flags & DISPATCH_FLAG_MESH) != 0 {
                        out.push(&IrCmd::DispatchMesh(args));
                    } else {
                        out.push(&IrCmd::Dispatch(args));
                    }
                }
            }
            OpcodeKind::Copy => {
                if let Some(c) = op.as_copy() {
                    let raw = op.payload_bytes();
                    match c.kind {
                        COPY_KIND_BUFFER_REGION => {
                            let (dst_offset, src_offset) = if raw.len() >= 16 {
                                (
                                    u64::from_ne_bytes(raw[0..8].try_into().unwrap()),
                                    u64::from_ne_bytes(raw[8..16].try_into().unwrap()),
                                )
                            } else {
                                (0, 0)
                            };
                            out.push(&IrCmd::CopyBufferRegion {
                                dst_handle: c.dst_addr,
                                dst_offset,
                                src_handle: c.src_addr,
                                src_offset,
                                len_bytes: c.len_bytes,
                            });
                        }
                        COPY_KIND_RESOURCE => out.push(&IrCmd::CopyResource { dst_handle: c.dst_addr, src_handle: c.src_addr }),
                        COPY_KIND_TEXTURE_REGION if raw.len() >= std::mem::size_of::<CopyTextureRegionPod>() => {
                            let mut p = CopyTextureRegionPod::default();
                            unsafe {
                                std::ptr::copy_nonoverlapping(raw.as_ptr(), std::ptr::from_mut(&mut p).cast::<u8>(), std::mem::size_of::<CopyTextureRegionPod>());
                            }
                            out.push(&IrCmd::CopyTextureRegion(Box::new(larp_ir_cmd::CopyTextureRegionIr {
                                dst_handle: c.dst_addr,
                                src_handle: c.src_addr,
                                dst_x: p.dst_x,
                                dst_y: p.dst_y,
                                dst_z: p.dst_z,
                                dst_kind: p.dst_kind,
                                src_kind: p.src_kind,
                                has_box: p.has_box,
                                dst_footprint: p.dst_footprint_bytes,
                                src_footprint: p.src_footprint_bytes,
                                source_box: p.source_box,
                            })));
                        }
                        COPY_KIND_CLEAR_RTV if raw.len() >= 16 => {
                            let color = [
                                f32::from_ne_bytes(raw[0..4].try_into().unwrap()),
                                f32::from_ne_bytes(raw[4..8].try_into().unwrap()),
                                f32::from_ne_bytes(raw[8..12].try_into().unwrap()),
                                f32::from_ne_bytes(raw[12..16].try_into().unwrap()),
                            ];
                            let n = (c.src_addr as usize).min(raw.len().saturating_sub(16) / 16);
                            let rects = (0..n).map(|i| {
                                let o = 16 + i * 16;
                                larp_ir_cmd::RectIr {
                                    left: i32::from_ne_bytes(raw[o..o + 4].try_into().unwrap()),
                                    top: i32::from_ne_bytes(raw[o + 4..o + 8].try_into().unwrap()),
                                    right: i32::from_ne_bytes(raw[o + 8..o + 12].try_into().unwrap()),
                                    bottom: i32::from_ne_bytes(raw[o + 12..o + 16].try_into().unwrap()),
                                }
                            }).collect();
                            out.push(&IrCmd::ClearRtv { rtv_handle: c.dst_addr, color, rects });
                        }
                        COPY_KIND_CLEAR_DSV if raw.len() >= 16 => {
                            let clear_flags = u32::from_ne_bytes(raw[0..4].try_into().unwrap());
                            let depth = f32::from_ne_bytes(raw[4..8].try_into().unwrap());
                            let stencil = u32::from_ne_bytes(raw[8..12].try_into().unwrap()) as u8;
                            let n = (c.src_addr as usize).min(raw.len().saturating_sub(16) / 16);
                            let rects = (0..n).map(|i| {
                                let o = 16 + i * 16;
                                larp_ir_cmd::RectIr {
                                    left: i32::from_ne_bytes(raw[o..o + 4].try_into().unwrap()),
                                    top: i32::from_ne_bytes(raw[o + 4..o + 8].try_into().unwrap()),
                                    right: i32::from_ne_bytes(raw[o + 8..o + 12].try_into().unwrap()),
                                    bottom: i32::from_ne_bytes(raw[o + 12..o + 16].try_into().unwrap()),
                                }
                            }).collect();
                            out.push(&IrCmd::ClearDsv { dsv_handle: c.dst_addr, clear_flags, depth, stencil, rects });
                        }
                        COPY_KIND_CLEAR_UAV_UINT | COPY_KIND_CLEAR_UAV_FLOAT if raw.len() >= 32 => {
                            let gpu_handle = u64::from_ne_bytes(raw[0..8].try_into().unwrap());
                            let n = (u32::from_ne_bytes(raw[8..12].try_into().unwrap()) as usize)
                                .min(raw.len().saturating_sub(32) / 16);
                            let w0 = u32::from_ne_bytes(raw[16..20].try_into().unwrap());
                            let w1 = u32::from_ne_bytes(raw[20..24].try_into().unwrap());
                            let w2 = u32::from_ne_bytes(raw[24..28].try_into().unwrap());
                            let w3 = u32::from_ne_bytes(raw[28..32].try_into().unwrap());
                            let rects = (0..n).map(|i| {
                                let o = 32 + i * 16;
                                larp_ir_cmd::RectIr {
                                    left: i32::from_ne_bytes(raw[o..o + 4].try_into().unwrap()),
                                    top: i32::from_ne_bytes(raw[o + 4..o + 8].try_into().unwrap()),
                                    right: i32::from_ne_bytes(raw[o + 8..o + 12].try_into().unwrap()),
                                    bottom: i32::from_ne_bytes(raw[o + 12..o + 16].try_into().unwrap()),
                                }
                            }).collect();
                            if c.kind == COPY_KIND_CLEAR_UAV_UINT {
                                out.push(&IrCmd::ClearUavUint { uav_cpu_handle: c.dst_addr, gpu_handle, resource_handle: c.src_addr, values: [w0, w1, w2, w3], rects });
                            } else {
                                out.push(&IrCmd::ClearUavFloat { uav_cpu_handle: c.dst_addr, gpu_handle, resource_handle: c.src_addr, values: [w0, w1, w2, w3].map(f32::from_bits), rects });
                            }
                        }
                        COPY_KIND_EXECUTE_INDIRECT if raw.len() >= std::mem::size_of::<ExecuteIndirectPod>() => {
                            let mut ei = ExecuteIndirectPod::default();
                            unsafe {
                                std::ptr::copy_nonoverlapping(raw.as_ptr(), std::ptr::from_mut(&mut ei).cast::<u8>(), std::mem::size_of::<ExecuteIndirectPod>());
                            }
                            out.push(&IrCmd::ExecuteIndirect(larp_ir_cmd::ExecuteIndirectIr {
                                sig_handle: ei.sig_idx,
                                arg_handle: c.dst_addr,
                                arg_offset: ei.arg_offset,
                                count_handle: c.src_addr,
                                count_offset: ei.count_offset,
                                max_count: c.len_bytes as u32,
                            }));
                        }
                        COPY_KIND_DISCARD_RESOURCE => {
                            let region = if raw.len() >= 16 && u32::from_ne_bytes(raw[0..4].try_into().unwrap()) != 0 {
                                Some((
                                    u32::from_ne_bytes(raw[4..8].try_into().unwrap()),
                                    u32::from_ne_bytes(raw[8..12].try_into().unwrap()),
                                ))
                            } else {
                                None
                            };
                            out.push(&IrCmd::DiscardResource { resource_handle: c.dst_addr, region });
                        }
                        COPY_KIND_RESOLVE if raw.len() >= std::mem::size_of::<ResolvePod>() => {
                            let mut rp = ResolvePod::default();
                            unsafe {
                                std::ptr::copy_nonoverlapping(raw.as_ptr(), std::ptr::from_mut(&mut rp).cast::<u8>(), std::mem::size_of::<ResolvePod>());
                            }
                            out.push(&IrCmd::Resolve(larp_ir_cmd::ResolveIr {
                                dst_handle: c.dst_addr,
                                src_handle: c.src_addr,
                                dst_sub: rp.dst_sub,
                                src_sub: rp.src_sub,
                                format: rp.format,
                                has_rect: rp.has_rect,
                                rect: larp_ir_cmd::RectIr {
                                    left: rp.rect.left,
                                    top: rp.rect.top,
                                    right: rp.rect.right,
                                    bottom: rp.rect.bottom,
                                },
                            }));
                        }
                        COPY_KIND_WRITE_BUFFER_IMMEDIATE if raw.len() >= std::mem::size_of::<WriteBufferImmediatePod>() => {
                            let mut wb = WriteBufferImmediatePod::default();
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    raw.as_ptr(),
                                    std::ptr::from_mut(&mut wb).cast::<u8>(),
                                    std::mem::size_of::<WriteBufferImmediatePod>(),
                                );
                            }
                            out.push(&IrCmd::WriteBufferImmediate(larp_ir_cmd::WriteBufferImmediateIr {
                                gpu_va: wb.dst_gpu_va,
                                value: wb.value,
                                mode: wb.mode,
                            }));
                        }
                        COPY_KIND_BEGIN_QUERY | COPY_KIND_END_QUERY if raw.len() >= std::mem::size_of::<QueryOpPod>() => {
                            let mut qp = QueryOpPod::default();
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    raw.as_ptr(),
                                    std::ptr::from_mut(&mut qp).cast::<u8>(),
                                    std::mem::size_of::<QueryOpPod>(),
                                );
                            }
                            let q = larp_ir_cmd::QueryOpIr {
                                query_heap_handle: qp.query_heap_raw,
                                query_type: qp.query_type,
                                index: qp.index,
                            };
                            if c.kind == COPY_KIND_BEGIN_QUERY {
                                out.push(&IrCmd::BeginQuery(q));
                            } else {
                                out.push(&IrCmd::EndQuery(q));
                            }
                        }
                        COPY_KIND_RESOLVE_QUERY_DATA if raw.len() >= std::mem::size_of::<ResolveQueryDataPod>() => {
                            let mut rq = ResolveQueryDataPod::default();
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    raw.as_ptr(),
                                    std::ptr::from_mut(&mut rq).cast::<u8>(),
                                    std::mem::size_of::<ResolveQueryDataPod>(),
                                );
                            }
                            out.push(&IrCmd::ResolveQueryData(larp_ir_cmd::ResolveQueryDataIr {
                                query_heap_handle: rq.query_heap_raw,
                                dst_handle: c.dst_addr,
                                start_index: rq.start_index,
                                num_queries: rq.num_queries,
                                query_type: rq.query_type,
                                dst_buffer_offset: rq.dst_buffer_offset,
                            }));
                        }
                        _ => {}
                    }
                }
            }
            OpcodeKind::Barrier => {
                if let Some(b) = op.as_barrier() {
                    let raw = op.payload_bytes();
                    match b.sync_scope {
                        pod_replay::BARRIER_SCOPE_GLOBAL if b.elem_size as usize == std::mem::size_of::<D3D12_GLOBAL_BARRIER>() => {
                            let n = raw.len() / b.elem_size as usize;
                            let mut items = Vec::with_capacity(n);
                            for i in 0..n {
                                let mut gb = D3D12_GLOBAL_BARRIER::default();
                                unsafe { std::ptr::copy_nonoverlapping(raw.as_ptr().add(i * b.elem_size as usize), std::ptr::from_mut(&mut gb).cast::<u8>(), b.elem_size as usize); }
                                items.push(larp_ir_cmd::GlobalBarrierIr {
                                    sync_before: gb.SyncBefore.0 as u32,
                                    sync_after: gb.SyncAfter.0 as u32,
                                    access_before: gb.AccessBefore.0 as u32,
                                    access_after: gb.AccessAfter.0 as u32,
                                });
                            }
                            out.push(&IrCmd::EnhancedGlobalBarrier(items));
                        }
                        pod_replay::BARRIER_SCOPE_BUFFER if b.elem_size as usize == std::mem::size_of::<D3D12_BUFFER_BARRIER>() => {
                            let n = raw.len() / b.elem_size as usize;
                            let mut items = Vec::with_capacity(n);
                            for i in 0..n {
                                let mut bb = D3D12_BUFFER_BARRIER::default();
                                unsafe { std::ptr::copy_nonoverlapping(raw.as_ptr().add(i * b.elem_size as usize), std::ptr::from_mut(&mut bb).cast::<u8>(), b.elem_size as usize); }
                                let handle = bb.pResource.as_ref().map_or(0, |r| r.as_raw() as u64);
                                items.push(larp_ir_cmd::BufferBarrierIr {
                                    sync_before: bb.SyncBefore.0 as u32,
                                    sync_after: bb.SyncAfter.0 as u32,
                                    access_before: bb.AccessBefore.0 as u32,
                                    access_after: bb.AccessAfter.0 as u32,
                                    resource_handle: handle,
                                    offset: bb.Offset,
                                    size: bb.Size,
                                });
                            }
                            out.push(&IrCmd::EnhancedBufferBarrier(items));
                        }
                        pod_replay::BARRIER_SCOPE_TEXTURE if b.elem_size as usize == std::mem::size_of::<D3D12_TEXTURE_BARRIER>() => {
                            let n = raw.len() / b.elem_size as usize;
                            let mut items = Vec::with_capacity(n);
                            for i in 0..n {
                                let mut tb = D3D12_TEXTURE_BARRIER::default();
                                unsafe { std::ptr::copy_nonoverlapping(raw.as_ptr().add(i * b.elem_size as usize), std::ptr::from_mut(&mut tb).cast::<u8>(), b.elem_size as usize); }
                                let handle = tb.pResource.as_ref().map_or(0, |r| r.as_raw() as u64);
                                items.push(larp_ir_cmd::TextureBarrierIr {
                                    sync_before: tb.SyncBefore.0 as u32,
                                    sync_after: tb.SyncAfter.0 as u32,
                                    access_before: tb.AccessBefore.0 as u32,
                                    access_after: tb.AccessAfter.0 as u32,
                                    layout_before: tb.LayoutBefore.0 as u32,
                                    layout_after: tb.LayoutAfter.0 as u32,
                                    resource_handle: handle,
                                    subresources: [
                                        tb.Subresources.IndexOrFirstMipLevel,
                                        tb.Subresources.NumMipLevels,
                                        tb.Subresources.FirstArraySlice,
                                        tb.Subresources.NumArraySlices,
                                        tb.Subresources.FirstPlane,
                                        tb.Subresources.NumPlanes,
                                    ],
                                    flags: tb.Flags.0 as u32,
                                });
                            }
                            out.push(&IrCmd::EnhancedTextureBarrier(items));
                        }
                        _ => {}
                    }
                }
            }
            OpcodeKind::Marker => {
                if let Some(m) = op.as_marker() {
                    out.push(&IrCmd::Marker {
                        tag_id: m.tag_id,
                        color_argb: m.color_argb,
                        name: op.payload_str().unwrap_or("").to_owned(),
                    });
                }
            }
            OpcodeKind::SyncBoundary => {
                if let Some(s) = op.as_sync_boundary()
                    && let Some(kind) = larp_ir_cmd::SyncKind::from_u8(s.kind as u8)
                {
                    out.push(&IrCmd::SyncBoundary { fence_value: s.fence_value, queue_id: s.queue_id, kind });
                }
            }
            OpcodeKind::RtBuild => {
                if let Some(rb) = op.as_rt_build() {
                    out.push(&IrCmd::RtBuild(larp_ir_cmd::RtBuildIr {
                        dest_gpu_va: rb.dest_gpu_va,
                        scratch_gpu_va: rb.scratch_gpu_va,
                        input_gpu_va: rb.input_gpu_va,
                        prim_or_inst_count: rb.prim_or_inst_count,
                        build_kind: rb.build_kind,
                    }));
                }
            }
        }
    }
    out
}

/// Opt-in one-shot `.bcpod` single-frame capture triggered by `LARP_DUMP_BCPOD=<path>`.
pub(crate) fn maybe_dump_bcpod(streams: &[PodStream], frame_index: u64) {
    if BCPOD_DUMP_DONE.load(Ordering::Relaxed) != 0 || streams.is_empty() {
        return;
    }
    let Ok(raw_path) = std::env::var("LARP_DUMP_BCPOD") else {
        BCPOD_DUMP_DONE.store(2, Ordering::Relaxed);
        return;
    };
    let trimmed = raw_path.trim();
    if trimmed.is_empty() {
        BCPOD_DUMP_DONE.store(2, Ordering::Relaxed);
        return;
    }
    if BCPOD_DUMP_DONE.compare_exchange(0, 1, Ordering::AcqRel, Ordering::Relaxed).is_err() {
        return;
    }
    let trace = BcpodTrace {
        frame_index,
        flags: 0,
        streams: streams.iter().map(pod_stream_to_ir_stream).collect(),
    };
    let path = std::path::Path::new(trimmed);
    match trace.write_file_atomic(path) {
        Ok(bytes) => {
            tracing::info!(
                target: "larp_gpu::frame_compiler",
                path = %path.display(),
                frame = frame_index,
                streams = trace.streams.len(),
                ops = trace.total_ops(),
                bytes,
                "bcpod: wrote single-frame POD capture"
            );
        }
        Err(e) => {
            tracing::warn!(
                target: "larp_gpu::frame_compiler",
                path = %path.display(),
                error = %e,
                "bcpod: failed to write single-frame POD capture"
            );
        }
    }
}

/// Read-only pass/batch hook surface consumed by Lane 3's Pass-Level RenderGraph
/// (`barriers/graph.rs`) on merge.
#[allow(dead_code)]
pub(crate) fn summarize_compiled_batches(
    compiled: &CompiledFrame,
    streams: &[PodStream],
) -> Vec<PodPassSummary> {
    let mut summaries = Vec::with_capacity(compiled.batches().len());
    for batch in compiled.batches() {
        let mut s = PodPassSummary {
            batch_index: batch.batch_index,
            queue_id: batch.queue_id,
            op_count: batch.op_count,
            draw_count: batch.draw_count,
            dispatch_count: batch.dispatch_count,
            copy_count: batch.copy_count,
            barrier_count: batch.barrier_count,
            rt_build_count: batch.rt_build_count,
            wait_fence: batch.wait_fence,
            signal_fence: batch.signal_fence,
            ends_with_present: batch.ends_with_present,
            weight: batch.weight,
            ..Default::default()
        };
        let mut saw_non_compute = false;
        for &span in compiled.batch_spans(batch) {
            let Some(stream) = streams.get(span.stream_idx as usize) else {
                continue;
            };
            let ir = pod_stream_to_ir_stream(stream);
            if let Ok(part) = larp_ir_cmd::summarize_ir_stream(batch.batch_index, &ir) {
                s.mesh_dispatch_count += part.mesh_dispatch_count;
                s.has_global_barrier |= part.has_global_barrier;
                s.has_discard |= part.has_discard;
                if !part.is_compute_only && (part.draw_count > 0 || part.mesh_dispatch_count > 0 || part.copy_count > 0) {
                    saw_non_compute = true;
                }
                s.texture_accesses.extend(part.texture_accesses);
                s.buffer_accesses.extend(part.buffer_accesses);
            }
        }
        s.is_compute_only = s.dispatch_count > 0
            && s.draw_count == 0
            && s.mesh_dispatch_count == 0
            && s.copy_count == 0
            && !s.has_global_barrier
            && !s.has_discard
            && !saw_non_compute;
        s.kind = if s.ends_with_present {
            PodPassKind::PresentPass
        } else if s.draw_count > 0 || s.mesh_dispatch_count > 0 {
            PodPassKind::RenderPass
        } else if s.dispatch_count > 0 {
            PodPassKind::ComputePass
        } else if s.copy_count > 0 {
            PodPassKind::CopyPass
        } else {
            PodPassKind::BarrierPass
        };
        summaries.push(s);
    }
    summaries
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
    fn env_flag_defaults_off_and_respects_opt_in() {
        assert!(!parse_enabled_flag(None));
        assert!(parse_enabled_flag(Some("1")));
        assert!(parse_enabled_flag(Some(" TRUE ")));
        assert!(parse_enabled_flag(Some("on")));
        assert!(parse_enabled_flag(Some("YES")));
        assert!(!parse_enabled_flag(Some("0")));
        assert!(!parse_enabled_flag(Some("false")));
        assert!(!parse_enabled_flag(Some("off")));
        assert!(!parse_enabled_flag(Some("NO")));
        assert_eq!(
            enabled(),
            parse_enabled_flag(std::env::var("LARP_POD_FRAME_COMPILER").ok().as_deref())
        );
    }

    #[test]
    fn bcpod_conversion_and_batch_summary_cover_clear_uav_and_resolve() {
        let mut s = PodStream::new(4096, 2, 0, 7);
        {
            let mut w = PodStreamWriter::new(&mut s);
            let mut payload = vec![0u32; 8];
            payload[0] = 0x1234_5678;
            payload[4] = 0xDEAD_BEEF;
            w.write_copy(
                CopyOp {
                    src_addr: 1,
                    dst_addr: 2,
                    len_bytes: 1,
                    kind: COPY_KIND_CLEAR_UAV_UINT,
                    flags: 0,
                },
                OPCODE_FLAG_HAS_PAYLOAD,
                pod_slice_bytes(&payload),
            );
            let mut fpayload = vec![0u32; 8];
            fpayload[0] = 0xABCD_0000;
            fpayload[4] = 1.5f32.to_bits();
            w.write_copy(
                CopyOp {
                    src_addr: 3,
                    dst_addr: 4,
                    len_bytes: 1,
                    kind: COPY_KIND_CLEAR_UAV_FLOAT,
                    flags: 0,
                },
                OPCODE_FLAG_HAS_PAYLOAD,
                pod_slice_bytes(&fpayload),
            );
            let rp = ResolvePod {
                dst_sub: 0,
                src_sub: 1,
                format: 28,
                has_rect: 1,
                rect: ClearRectPod { left: 0, top: 0, right: 64, bottom: 64 },
            };
            w.write_copy(
                CopyOp {
                    src_addr: 5,
                    dst_addr: 6,
                    len_bytes: 1,
                    kind: COPY_KIND_RESOLVE,
                    flags: 0,
                },
                OPCODE_FLAG_HAS_PAYLOAD,
                pod_slice_bytes(std::slice::from_ref(&rp)),
            );
            w.write_dispatch(
                DispatchOp { pso_id: 0, groups_x: 2, groups_y: 1, groups_z: 1, pass_id: 0, flags: DISPATCH_FLAG_MESH },
                0,
                &[],
            );
        }
        let ir = pod_stream_to_ir_stream(&s);
        let decoded = ir.decode_all().unwrap();
        assert_eq!(decoded.len(), 4);
        assert!(matches!(decoded[0], IrCmd::ClearUavUint { uav_cpu_handle: 2, resource_handle: 1, .. }));
        assert!(matches!(decoded[1], IrCmd::ClearUavFloat { uav_cpu_handle: 4, resource_handle: 3, .. }));
        assert!(matches!(decoded[2], IrCmd::Resolve(_)));
        assert!(matches!(decoded[3], IrCmd::DispatchMesh(_)));

        let mut compiled = CompiledFrame::default();
        FrameCompiler::with_config(pod_replay::coalesce_run_config(1))
            .compile_into(std::slice::from_ref(&s), &mut compiled);
        let summaries = summarize_compiled_batches(&compiled, std::slice::from_ref(&s));
        assert_eq!(summaries.len(), 1);
        assert_eq!(summaries[0].kind, PodPassKind::RenderPass);
        assert_eq!(summaries[0].mesh_dispatch_count, 1);
        assert_eq!(summaries[0].copy_count, 3);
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
        assert!(st.should_bind_pso(0));
        assert!(!st.should_bind_pso(0));
        assert!(st.should_bind_cmp_root(10));
        assert!(!st.should_bind_cmp_root(10));
        assert!(st.should_bind_cmp_root(11));
        assert!(st.should_bind_heaps(0, 1));
        assert!(!st.should_bind_heaps(0, 1));
        assert!(st.should_bind_heaps(0, POD_HANDLE_NONE));
        assert!(!st.should_bind_heaps(0, POD_HANDLE_NONE));
        assert!(st.should_bind_rts_dsv(&[100, 101], 200));
        assert!(!st.should_bind_rts_dsv(&[100, 101], 200));
        assert!(st.should_bind_rts_dsv(&[100], 200));
        st.reset();
        assert!(st.should_bind_pso(0));
        assert!(st.should_bind_cmp_root(11));
        assert!(st.should_bind_heaps(0, POD_HANDLE_NONE));
        assert!(st.should_bind_rts_dsv(&[100], 200));
        assert_eq!(st.elided, 5);
        assert_eq!(st.emitted, 11);
    }

    #[test]
    fn cross_thread_list_capture_seals_transfers_and_fails_closed() {
        let _stats_guard = TEST_POD_STATS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Exercise capture table directly (independent of global env flag).
        let id_ok = 0xDEAD_BEEF_0001u64;
        let id_fb = 0xDEAD_BEEF_0002u64;
        clear_list_stream_slow(id_ok);
        clear_list_stream_slow(id_fb);

        let before_rec = STATS_POD_RECORDED_LISTS.load(Ordering::Relaxed);
        let before_fb = STATS_POD_FALLBACK_LISTS.load(Ordering::Relaxed);

        // Record on worker thread, seal on worker thread, take on caller thread.
        let handle = std::thread::spawn(move || {
            with_active_capture_for_test(id_ok, 1, |entry| {
                let s = entry.ensure_stream(1, id_ok);
                let mut w = PodStreamWriter::new(s);
                write_state_bind(&mut w, StateBindOp::Pso(0));
                w.write_dispatch(
                    DispatchOp { pso_id: 0, groups_x: 2, groups_y: 1, groups_z: 1, pass_id: 0, flags: 0 },
                    0,
                    &[],
                );
            });
            seal_list_stream_slow(id_ok);
            // Calling seal twice must be idempotent.
            seal_list_stream_slow(id_ok);

            with_active_capture_for_test(id_fb, 0, |entry| {
                let s = entry.ensure_stream(0, id_fb);
                PodStreamWriter::new(s).write_draw(
                    DrawOp {
                        pso_id: 0,
                        vertex_or_index_count: 3,
                        instance_count: 1,
                        first_vertex_or_index: 0,
                        base_vertex: 0,
                        first_instance: 0,
                        pass_id: 0,
                        flags: 0,
                    },
                    0,
                    &[],
                );
            });
            mark_pod_fallback_slow(id_fb, PodFallbackReason::RtvDsv);
            // Duplicate fallback mark must count only once.
            mark_pod_fallback_slow(id_fb, PodFallbackReason::Indirect);
            seal_list_stream_slow(id_fb);
        });
        handle.join().unwrap();

        assert_eq!(STATS_POD_RECORDED_LISTS.load(Ordering::Relaxed), before_rec + 1);
        assert_eq!(STATS_POD_FALLBACK_LISTS.load(Ordering::Relaxed), before_fb + 1);

        // Cross-thread retrieval yields `id_ok`'s stream and drops `id_fb` fail-closed.
        let got_ok = take_list_stream_with_res_for_test(id_ok);
        assert!(got_ok.is_some());
        let (stream_ok, _res_ok) = got_ok.unwrap();
        assert_eq!(stream_ok.op_count, 2);
        assert_eq!(stream_ok.dispatch_count, 1);
        assert!(take_list_stream_with_res_for_test(id_ok).is_none());

        assert!(take_list_stream_with_res_for_test(id_fb).is_none());
    }

    #[test]
    fn twin_barrier_pod_legality_and_pod_only_seal_transition() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        };
        let _stats_guard = TEST_POD_STATS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Verify exact `twin_aliases` and `twin_uavs` barrier tuples pass POD checks.
        let sync_uav = crate::barriers::SYNC_ALL_SHADING | crate::barriers::SYNC_CLEAR_UAV;
        assert!(is_valid_pod_tex_sub(crate::barriers::WHOLE));
        assert_eq!(
            legalize_pod_tex_after(
                sync_uav,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32,
            ),
            Some((sync_uav, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32))
        );

        // Verify `PodOnly` tracking survives seal and feeds `inspect_list_pod_spec`.
        let id_po = 0xDEAD_BEEF_0003u64;
        clear_list_stream_slow(id_po);
        with_active_capture_for_test(id_po, 0, |entry| {
            entry.pod_skipped_com = true;
            let s = entry.ensure_stream(0, id_po);
            let mut w = PodStreamWriter::new(s);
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
        });
        assert!(is_list_pod_only_inner(id_po));
        seal_list_stream_slow(id_po);
        assert!(is_list_pod_only_inner(id_po));
        let spec = inspect_list_pod_spec_inner(id_po).expect("sealed spec must be inspectable");
        assert!(spec.is_compute_only);
        assert_eq!(spec.dispatch_count, 2);
        clear_list_stream_slow(id_po);
        assert!(!is_list_pod_only_inner(id_po));

        // Active `PodOnly` capture clears `pod_skipped_com` upon materialization take.
        let id_mat = 0xDEAD_BEEF_0004u64;
        clear_list_stream_slow(id_mat);
        with_active_capture_for_test(id_mat, 0, |entry| {
            entry.pod_skipped_com = true;
            let s = entry.ensure_stream(0, id_mat);
            PodStreamWriter::new(s).write_dispatch(
                DispatchOp { pso_id: 0, groups_x: 1, groups_y: 1, groups_z: 1, pass_id: 0, flags: 0 },
                0,
                &[],
            );
        });
        assert!(is_list_pod_only_inner(id_mat));
        assert!(matches!(
            take_capture_for_materialization(id_mat, PodFallbackReason::TexBarrier),
            MaterializeTake::Prefix { stream: Some(_), .. }
        ));
        assert!(!is_list_pod_only_inner(id_mat));
        clear_list_stream_slow(id_mat);
    }

    fn with_active_capture_for_test(list_id: u64, queue_id: u32, f: impl FnOnce(&mut PodListCapture)) {
        with_active_capture(list_id, queue_id, f);
    }

    fn take_list_stream_with_res_for_test(
        list_id: u64,
    ) -> Option<(PodStream, std::sync::Arc<PodReplayResources>)> {
        take_list_stream_with_res_inner(list_id)
    }

    #[test]
    fn legalize_pod_tex_after_preserves_copy_common_safely() {
        use crate::barriers::{
            ACCESS_COMMON, ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, LAYOUT_COMMON,
            LAYOUT_COPY_DEST, LAYOUT_COPY_SOURCE, LAYOUT_GENERIC_READ, LAYOUT_RENDER_TARGET,
            LAYOUT_UNDEFINED, SYNC_ALL, SYNC_COPY, SYNC_PIXEL_SHADING,
        };
        let before = STATS_POD_TEX_LEGALIZED.load(Ordering::Relaxed);
        assert_eq!(
            legalize_pod_tex_after(SYNC_COPY, ACCESS_COMMON, LAYOUT_COMMON),
            Some((SYNC_COPY, ACCESS_COPY_SOURCE | ACCESS_COPY_DEST))
        );
        assert_eq!(
            legalize_pod_tex_after(SYNC_COPY, ACCESS_COMMON, LAYOUT_COPY_SOURCE),
            Some((SYNC_COPY, ACCESS_COPY_SOURCE))
        );
        assert_eq!(
            legalize_pod_tex_after(SYNC_COPY, ACCESS_COMMON, LAYOUT_GENERIC_READ),
            Some((SYNC_COPY, ACCESS_COPY_SOURCE))
        );
        assert_eq!(
            legalize_pod_tex_after(SYNC_COPY, ACCESS_COMMON, LAYOUT_COPY_DEST),
            Some((SYNC_COPY, ACCESS_COPY_DEST))
        );
        assert_eq!(
            legalize_pod_tex_after(SYNC_COPY, ACCESS_COMMON, LAYOUT_RENDER_TARGET),
            Some((SYNC_ALL, ACCESS_COMMON))
        );
        assert_eq!(
            legalize_pod_tex_after(SYNC_COPY | SYNC_PIXEL_SHADING, ACCESS_COMMON, LAYOUT_COMMON),
            Some((SYNC_ALL, ACCESS_COMMON))
        );
        assert_eq!(
            legalize_pod_tex_after(SYNC_COPY, ACCESS_COMMON, LAYOUT_UNDEFINED),
            None
        );
        assert_eq!(
            legalize_pod_tex_after(SYNC_ALL | SYNC_COPY, ACCESS_COMMON, LAYOUT_COMMON),
            Some((SYNC_ALL, ACCESS_COMMON))
        );
        assert!(STATS_POD_TEX_LEGALIZED.load(Ordering::Relaxed) >= before + 6);
    }

    #[test]
    fn all_copy_clear_indirect_mesh_pod_opcodes_roundtrip() {
        #[derive(Default)]
        struct OpLog {
            events: Vec<String>,
        }
        impl ReplaySink for OpLog {
            fn begin_batch(&mut self, _batch: &CompiledBatch) {}
            fn set_pso(&mut self, _p: u64) {}
            fn set_gfx_root_signature(&mut self, _r: u64) {}
            fn set_cmp_root_signature(&mut self, _r: u64) {}
            fn set_descriptor_heaps(&mut self, _v: u64, _s: u64) {}
            fn set_topology(&mut self, t: u32) { self.events.push(format!("topo:{t}")); }
            fn set_render_targets(&mut self, _rts: &[u64], _dsv: u64) {}
            fn set_vertex_buffers(&mut self, _s: u16, _v: &[VertexBufferViewPod]) {}
            fn set_index_buffer(&mut self, _v: IndexBufferViewPod) {}
            fn set_viewports(&mut self, _v: &[ViewportPod]) {}
            fn set_scissors(&mut self, _s: &[ScissorPod]) {}
            fn set_depth_bounds(&mut self, min: f32, max: f32) {
                self.events.push(format!("db:{min:.1}:{max:.1}"));
            }
            fn bind_table(&mut self, _op: BindTableOp) {}
            fn set_root_const(&mut self, rp: u16, off: u16, words: &[u32]) {
                self.events.push(format!("rc:{rp}:{off}:{}", words.len()));
            }
            fn set_root_const_staged(&mut self, rp: u16, off: u16, stage: u32, words: &[u32]) {
                self.events.push(format!("rcs:{stage}:{rp}:{off}:{}", words.len()));
            }
            fn draw(&mut self, _op: DrawOp, _f: u8) {}
            fn dispatch(&mut self, op: DispatchOp, _f: u8) {
                let tag = if (op.flags & DISPATCH_FLAG_MESH) != 0 { "mesh" } else { "disp" };
                self.events.push(format!("{tag}:{}:{}:{}", op.groups_x, op.groups_y, op.groups_z));
            }
            fn copy(&mut self, op: CopyOp, _f: u8) {
                self.events.push(format!("copy:{}", op.kind));
            }
            fn copy_with_payload(&mut self, op: CopyOp, _f: u8, payload: &[u8]) {
                self.events.push(format!("copy:{}:{}", op.kind, payload.len()));
            }
            fn barrier(&mut self, _c: u32, _e: u32, _s: u32, _r: &[u8]) {}
            fn marker(&mut self, _op: MarkerOp, _n: &str) {}
            fn end_batch(&mut self, _batch: &CompiledBatch) {}
        }

        let mut s = PodStream::new(4096, 0, 0, 77);
        {
            let mut w = PodStreamWriter::new(&mut s);
            write_state_bind(&mut w, StateBindOp::Topology(4));
            write_state_bind(&mut w, StateBindOp::DepthBounds { min: 0.1, max: 0.9 });
            w.write_root_const(1, 0, ROOT_STAGE_GFX, 0, 0, &[1, 2, 3, 4]);
            w.write_root_const(2, 4, ROOT_STAGE_CMP, 0, 0, &[9, 10]);
            w.write_copy(
                CopyOp { src_addr: 1, dst_addr: 2, len_bytes: 256, kind: COPY_KIND_BUFFER_REGION, flags: 0 },
                OPCODE_FLAG_HAS_PAYLOAD,
                pod_slice_bytes(&[16u64, 32u64]),
            );
            let tex = CopyTextureRegionPod::default();
            w.write_copy(
                CopyOp { src_addr: 1, dst_addr: 2, len_bytes: 1, kind: COPY_KIND_TEXTURE_REGION, flags: 0 },
                OPCODE_FLAG_HAS_PAYLOAD,
                pod_slice_bytes(std::slice::from_ref(&tex)),
            );
            w.write_copy(
                CopyOp { src_addr: 1, dst_addr: 2, len_bytes: 1, kind: COPY_KIND_RESOURCE, flags: 0 },
                0,
                &[],
            );
            w.write_copy(
                CopyOp { src_addr: 0, dst_addr: 0, len_bytes: 1, kind: COPY_KIND_CLEAR_RTV, flags: 0 },
                OPCODE_FLAG_HAS_PAYLOAD,
                pod_slice_bytes(&[0u32, 0, 0, 0x3F80_0000]),
            );
            w.write_copy(
                CopyOp { src_addr: 0, dst_addr: 0, len_bytes: 1, kind: COPY_KIND_CLEAR_DSV, flags: 0 },
                OPCODE_FLAG_HAS_PAYLOAD,
                pod_slice_bytes(&[1u32, 0x3F80_0000, 0, 0]),
            );
            w.write_copy(
                CopyOp { src_addr: 0, dst_addr: 0, len_bytes: 1, kind: COPY_KIND_CLEAR_UAV_UINT, flags: 0 },
                OPCODE_FLAG_HAS_PAYLOAD,
                pod_slice_bytes(&[0u32; 8]),
            );
            w.write_copy(
                CopyOp { src_addr: 0, dst_addr: 0, len_bytes: 1, kind: COPY_KIND_CLEAR_UAV_FLOAT, flags: 0 },
                OPCODE_FLAG_HAS_PAYLOAD,
                pod_slice_bytes(&[0u32; 8]),
            );
            w.write_copy(
                CopyOp { src_addr: 0, dst_addr: 1, len_bytes: 1, kind: COPY_KIND_DISCARD_RESOURCE, flags: 0 },
                OPCODE_FLAG_HAS_PAYLOAD,
                pod_slice_bytes(&[0u32; 4]),
            );
            let res_pod = ResolvePod::default();
            w.write_copy(
                CopyOp { src_addr: 0, dst_addr: 1, len_bytes: 1, kind: COPY_KIND_RESOLVE, flags: 0 },
                OPCODE_FLAG_HAS_PAYLOAD,
                pod_slice_bytes(std::slice::from_ref(&res_pod)),
            );
            w.write_dispatch(
                DispatchOp { pso_id: 0, groups_x: 4, groups_y: 2, groups_z: 1, pass_id: 0, flags: DISPATCH_FLAG_MESH },
                0,
                &[],
            );
            let ei = ExecuteIndirectPod { sig_idx: 0, arg_offset: 64, count_offset: 8 };
            w.write_copy(
                CopyOp { src_addr: 3, dst_addr: 2, len_bytes: 16, kind: COPY_KIND_EXECUTE_INDIRECT, flags: 0 },
                OPCODE_FLAG_HAS_PAYLOAD,
                pod_slice_bytes(std::slice::from_ref(&ei)),
            );
            w.write_copy(
                CopyOp { src_addr: POD_HANDLE_NONE, dst_addr: 2, len_bytes: 4, kind: COPY_KIND_EXECUTE_INDIRECT, flags: 0 },
                OPCODE_FLAG_HAS_PAYLOAD,
                pod_slice_bytes(std::slice::from_ref(&ei)),
            );
        }

        let mut sink = OpLog::default();
        compile_and_replay_streams_remapped(
            &[s],
            FrameCompilerConfig {
                target_min_batches: 1,
                target_max_batches: 1,
                min_ops_for_split: u32::MAX,
                min_weight_for_split: u64::MAX,
                max_weight_per_batch: 0,
            },
            &IdentityRemapper,
            &mut sink,
        );
        assert_eq!(
            sink.events,
            vec![
                "topo:4".to_string(),
                "db:0.1:0.9".to_string(),
                "rcs:0:1:0:4".to_string(),
                "rcs:1:2:4:2".to_string(),
                "copy:0:16".to_string(),
                format!("copy:2:{}", std::mem::size_of::<CopyTextureRegionPod>()),
                "copy:1:0".to_string(),
                "copy:3:16".to_string(),
                "copy:4:16".to_string(),
                "copy:7:32".to_string(),
                "copy:8:32".to_string(),
                "copy:6:16".to_string(),
                format!("copy:9:{}", std::mem::size_of::<ResolvePod>()),
                "mesh:4:2:1".to_string(),
                format!("copy:5:{}", std::mem::size_of::<ExecuteIndirectPod>()),
                format!("copy:5:{}", std::mem::size_of::<ExecuteIndirectPod>()),
            ]
        );
    }

    #[test]
    fn remapped_compile_dedups_shared_pso_and_never_collides_distinct_index_zero() {
        struct TableRemap;
        impl HandleRemapper for TableRemap {
            fn map_pso(&self, s: usize, k: u64) -> u64 {
                match (s, k) {
                    (0, 0) => 0,
                    (1, 0) => 1, // Distinct COM PSO that also happened to be local index 0!
                    (2, 0) => 1, // Same COM PSO as stream 1 -> MUST elide!
                    _ => k,
                }
            }
            fn map_root(&self, _s: usize, k: u64) -> u64 { k }
            fn map_heap(&self, _s: usize, k: u64) -> u64 { k }
            fn map_resource(&self, _s: usize, k: u64) -> u64 { k }
        }

        let mut streams = Vec::new();
        for i in 0..3u32 {
            let mut rec = PodCommandListRecorder::begin(0, 0, i as u64 + 1);
            rec.set_pso(0);
            rec.dispatch(
                DispatchOp { pso_id: i, groups_x: 1, groups_y: 1, groups_z: 1, pass_id: i, flags: 0 },
                0,
            );
            streams.push(rec.finish());
        }
        let mut sink = MockSink::default();
        let (_compiled, elided, emitted) = compile_and_replay_streams_remapped(
            &streams,
            FrameCompilerConfig { min_ops_for_split: 100, ..Default::default() },
            &TableRemap,
            &mut sink,
        );
        let psos: Vec<&str> = sink
            .events
            .iter()
            .filter_map(|e| e.strip_prefix("pso:"))
            .collect();
        assert_eq!(psos, vec!["0", "1"]);
        assert_eq!(emitted, 2);
        assert_eq!(elided, 1);
    }

    #[test]
    fn extended_state_rtv_mesh_barrier_and_indirect_roundtrip_and_remap() {
        #[derive(Default)]
        struct FullSink {
            events: Vec<String>,
            tex_barrier_bytes: usize,
            mesh_dispatches: usize,
        }
        impl ReplaySink for FullSink {
            fn begin_batch(&mut self, b: &CompiledBatch) {
                self.events.push(format!("begin:{}", b.batch_index));
            }
            fn set_pso(&mut self, _: u64) {}
            fn set_gfx_root_signature(&mut self, _: u64) {}
            fn set_cmp_root_signature(&mut self, _: u64) {}
            fn set_descriptor_heaps(&mut self, _: u64, _: u64) {}
            fn set_topology(&mut self, _: u32) {}
            fn set_render_targets(&mut self, rts: &[u64], dsv: u64) {
                self.events.push(format!("rts:{rts:?}:dsv:{dsv}"));
            }
            fn set_vertex_buffers(&mut self, _: u16, _: &[VertexBufferViewPod]) {}
            fn set_index_buffer(&mut self, _: IndexBufferViewPod) {}
            fn set_viewports(&mut self, _: &[ViewportPod]) {}
            fn set_scissors(&mut self, _: &[ScissorPod]) {}
            fn set_blend_factor(&mut self, factor: Option<[f32; 4]>) {
                self.events.push(format!("blend:{:?}", factor.is_some()));
            }
            fn set_stencil_ref(&mut self, reference: u32) {
                self.events.push(format!("stencil:{reference}"));
            }
            fn set_depth_bounds(&mut self, min: f32, max: f32) {
                self.events.push(format!("db:{min}:{max}"));
            }
            fn set_depth_bias(&mut self, bias: [f32; 3]) {
                self.events.push(format!("bias:{:?}", bias));
            }
            fn set_shading_rate(&mut self, base: i32, comb: Option<[i32; 2]>) {
                self.events.push(format!("vrs:{base}:{comb:?}"));
            }
            fn bind_table(&mut self, _: BindTableOp) {}
            fn set_root_const(&mut self, _: u16, _: u16, _: &[u32]) {}
            fn draw(&mut self, _: DrawOp, _: u8) {}
            fn dispatch(&mut self, op: DispatchOp, _: u8) {
                if (op.flags & DISPATCH_FLAG_MESH) != 0 {
                    self.mesh_dispatches += 1;
                    self.events.push(format!("mesh:{}", op.groups_x));
                }
            }
            fn copy(&mut self, _: CopyOp, _: u8) {}
            fn copy_with_payload(&mut self, op: CopyOp, _: u8, payload: &[u8]) {
                match op.kind {
                    COPY_KIND_EXECUTE_INDIRECT => {
                        let mut ei = ExecuteIndirectPod::default();
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                payload.as_ptr(),
                                std::ptr::from_mut(&mut ei).cast::<u8>(),
                                std::mem::size_of::<ExecuteIndirectPod>(),
                            );
                        }
                        self.events.push(format!(
                            "ei:sig{}:arg{}:cnt{}:max{}",
                            ei.sig_idx, op.dst_addr, op.src_addr, op.len_bytes
                        ));
                    }
                    COPY_KIND_CLEAR_RTV => {
                        self.events.push(format!("clrrtv:{}", op.dst_addr));
                    }
                    COPY_KIND_CLEAR_DSV => {
                        self.events.push(format!("clrdsv:{}", op.dst_addr));
                    }
                    COPY_KIND_RESOURCE => {
                        self.events.push(format!("cpyres:{}->{}", op.src_addr, op.dst_addr));
                    }
                    COPY_KIND_DISCARD_RESOURCE => {
                        self.events.push(format!("discard:{}", op.dst_addr));
                    }
                    _ => {}
                }
            }
            fn barrier(&mut self, count: u32, elem_size: u32, scope: u32, raw: &[u8]) {
                if scope == pod_replay::BARRIER_SCOPE_TEXTURE {
                    assert_eq!(count, 1);
                    assert_eq!(elem_size as usize, std::mem::size_of::<D3D12_TEXTURE_BARRIER>());
                    self.tex_barrier_bytes = raw.len();
                }
            }
            fn marker(&mut self, _: MarkerOp, _: &str) {}
            fn end_batch(&mut self, _: &CompiledBatch) {}
        }

        struct ExtRemap;
        impl HandleRemapper for ExtRemap {
            fn map_pso(&self, _: usize, k: u64) -> u64 { k }
            fn map_root(&self, _: usize, k: u64) -> u64 { k }
            fn map_heap(&self, _: usize, k: u64) -> u64 { k }
            fn map_resource(&self, s: usize, k: u64) -> u64 { k + (s as u64) * 10 }
            fn map_rtv(&self, _s: usize, _k: u64) -> u64 { 5 }
            fn map_dsv(&self, _: usize, k: u64) -> u64 { k + 2 }
            fn map_cmd_sig(&self, s: usize, k: u64) -> u64 { k + (s as u64) * 3 }
        }

        let mut s0 = PodStream::new(4096, 0, 0, 1);
        {
            let mut w = PodStreamWriter::new(&mut s0);
            write_state_bind(&mut w, StateBindOp::RenderTargets { rts: &[0], dsv: 1 });
            write_state_bind(&mut w, StateBindOp::BlendFactor(Some([1.0, 0.5, 0.25, 1.0])));
            write_state_bind(&mut w, StateBindOp::StencilRef(7));
            write_state_bind(&mut w, StateBindOp::DepthBounds { min: 0.1, max: 0.9 });
            write_state_bind(&mut w, StateBindOp::DepthBias([1.0, 0.0, 2.0]));
            write_state_bind(&mut w, StateBindOp::ShadingRate { base_rate: 5, combiners: Some([1, 2]) });
            let tb = vec![0u8; std::mem::size_of::<D3D12_TEXTURE_BARRIER>()];
            write_barrier_raw(
                &mut w,
                1,
                std::mem::size_of::<D3D12_TEXTURE_BARRIER>() as u32,
                pod_replay::BARRIER_SCOPE_TEXTURE,
                &tb,
            );
            w.write_dispatch(
                DispatchOp { pso_id: 0, groups_x: 4, groups_y: 1, groups_z: 1, pass_id: 0, flags: DISPATCH_FLAG_MESH },
                0,
                &[],
            );
            let ei = ExecuteIndirectPod { sig_idx: 1, arg_offset: 64, count_offset: 0 };
            w.write_copy(
                CopyOp { src_addr: 2, dst_addr: 1, len_bytes: 8, kind: COPY_KIND_EXECUTE_INDIRECT, flags: 0 },
                OPCODE_FLAG_HAS_PAYLOAD,
                pod_slice_bytes(std::slice::from_ref(&ei)),
            );
        }
        let mut s1 = PodStream::new(4096, 0, 0, 2);
        {
            let mut w = PodStreamWriter::new(&mut s1);
            // Identical remapped RTV/DSV & dynamic state -> MUST elide!
            write_state_bind(&mut w, StateBindOp::RenderTargets { rts: &[0], dsv: 1 });
            write_state_bind(&mut w, StateBindOp::BlendFactor(Some([1.0, 0.5, 0.25, 1.0])));
            write_state_bind(&mut w, StateBindOp::StencilRef(7));
            write_state_bind(&mut w, StateBindOp::DepthBounds { min: 0.1, max: 0.9 });
            write_state_bind(&mut w, StateBindOp::DepthBias([1.0, 0.0, 2.0]));
            write_state_bind(&mut w, StateBindOp::ShadingRate { base_rate: 5, combiners: Some([1, 2]) });
            w.write_copy(
                CopyOp { src_addr: 0, dst_addr: 3, len_bytes: 1, kind: COPY_KIND_CLEAR_RTV, flags: 0 },
                0,
                &[],
            );
            w.write_copy(
                CopyOp { src_addr: 0, dst_addr: 4, len_bytes: 1, kind: COPY_KIND_CLEAR_DSV, flags: 0 },
                0,
                &[],
            );
            w.write_copy(
                CopyOp { src_addr: 1, dst_addr: 2, len_bytes: 1, kind: COPY_KIND_RESOURCE, flags: 0 },
                0,
                &[],
            );
            w.write_copy(
                CopyOp { src_addr: 0, dst_addr: 5, len_bytes: 1, kind: COPY_KIND_DISCARD_RESOURCE, flags: 0 },
                0,
                &[],
            );
        }

        let mut sink = FullSink::default();
        let (_compiled, elided, emitted) = compile_and_replay_streams_remapped(
            &[s0, s1],
            FrameCompilerConfig {
                target_min_batches: 1,
                target_max_batches: 1,
                min_ops_for_split: u32::MAX,
                min_weight_for_split: u64::MAX,
                max_weight_per_batch: 0,
            },
            &ExtRemap,
            &mut sink,
        );
        assert_eq!(emitted, 6);
        assert_eq!(elided, 6);
        assert_eq!(sink.mesh_dispatches, 1);
        assert_eq!(sink.tex_barrier_bytes, std::mem::size_of::<D3D12_TEXTURE_BARRIER>());
        assert!(sink.events.contains(&"rts:[5]:dsv:3".to_string()));
        assert!(sink.events.contains(&"ei:sig1:arg1:cnt2:max8".to_string()));
        assert!(sink.events.contains(&"clrrtv:5".to_string()));
        assert!(sink.events.contains(&"clrdsv:6".to_string()));
        assert!(sink.events.contains(&"cpyres:11->12".to_string()));
        assert!(sink.events.contains(&"discard:15".to_string()));
    }

    #[test]
    fn pod_tex_subresource_validates_d3d12_enhanced_barrier_rules() {
        assert!(is_valid_pod_tex_sub([u32::MAX, 0, 0, 0, 0, 0]));
        assert!(is_valid_pod_tex_sub([0, 0, 0, 0, 0, 0]));
        assert!(is_valid_pod_tex_sub([3, 0, 0, 0, 0, 0]));
        assert!(is_valid_pod_tex_sub([0, 1, 0, 1, 0, 1]));
        assert!(is_valid_pod_tex_sub([2, 3, 1, 4, 0, 1]));
        assert!(!is_valid_pod_tex_sub([1, 0, 2, 1, 0, 1]));
        assert!(!is_valid_pod_tex_sub([0, 1, 0, 0, 0, 1]));
        assert!(!is_valid_pod_tex_sub([0, 1, 0, 1, 0, 0]));
    }

    #[test]
    fn execute_indirect_invalidates_ia_elision_and_lazy_stream_defaults_flush_on_draw() {
        #[derive(Default)]
        struct GuardSink {
            events: Vec<String>,
        }
        impl ReplaySink for GuardSink {
            fn begin_batch(&mut self, _: &CompiledBatch) {}
            fn set_pso(&mut self, _: u64) {}
            fn set_gfx_root_signature(&mut self, _: u64) {}
            fn set_cmp_root_signature(&mut self, _: u64) {}
            fn set_descriptor_heaps(&mut self, _: u64, _: u64) {}
            fn set_topology(&mut self, _: u32) {}
            fn set_render_targets(&mut self, _: &[u64], _: u64) {}
            fn set_vertex_buffers(&mut self, slot: u16, views: &[VertexBufferViewPod]) {
                self.events.push(format!("vb:{slot}:{:#x}", views[0].gpu_va));
            }
            fn set_index_buffer(&mut self, view: IndexBufferViewPod) {
                self.events.push(format!("ib:{:#x}", view.gpu_va));
            }
            fn set_viewports(&mut self, _: &[ViewportPod]) {}
            fn set_scissors(&mut self, _: &[ScissorPod]) {}
            fn set_blend_factor(&mut self, factor: Option<[f32; 4]>) {
                self.events.push(format!("blend:{}", factor.is_some()));
            }
            fn set_stencil_ref(&mut self, r: u32) {
                self.events.push(format!("stencil:{r}"));
            }
            fn set_depth_bounds(&mut self, min: f32, max: f32) {
                self.events.push(format!("db:{min:.1}:{max:.1}"));
            }
            fn set_shading_rate(&mut self, base: i32, comb: Option<[i32; 2]>) {
                self.events.push(format!("vrs:{base}:{}", comb.is_some()));
            }
            fn bind_table(&mut self, _: BindTableOp) {}
            fn set_root_const(&mut self, _: u16, _: u16, _: &[u32]) {}
            fn draw(&mut self, op: DrawOp, _: u8) {
                self.events.push(format!("draw:{}", op.vertex_or_index_count));
            }
            fn dispatch(&mut self, _: DispatchOp, _: u8) {}
            fn copy(&mut self, _: CopyOp, _: u8) {}
            fn copy_with_payload(&mut self, op: CopyOp, _: u8, _: &[u8]) {
                if op.kind == COPY_KIND_EXECUTE_INDIRECT {
                    self.events.push("ei".to_string());
                }
            }
            fn barrier(&mut self, _: u32, _: u32, _: u32, _: &[u8]) {}
            fn marker(&mut self, _: MarkerOp, _: &str) {}
            fn end_batch(&mut self, _: &CompiledBatch) {}
        }

        let vb = VertexBufferViewPod { gpu_va: 0x1000, size_bytes: 64, stride_bytes: 16 };
        let ib = IndexBufferViewPod { gpu_va: 0x2000, size_bytes: 32, format: 57 };
        let ei = ExecuteIndirectPod { sig_idx: 0, arg_offset: 0, count_offset: 0 };

        let mut s0 = PodStream::new(4096, 0, 0, 1);
        {
            let mut w = PodStreamWriter::new(&mut s0);
            write_state_bind(&mut w, StateBindOp::VertexBuffers { start_slot: 0, views: &[vb] });
            write_state_bind(&mut w, StateBindOp::IndexBuffer(ib));
            write_state_bind(&mut w, StateBindOp::BlendFactor(Some([0.5; 4])));
            write_state_bind(&mut w, StateBindOp::StencilRef(9));
            write_state_bind(&mut w, StateBindOp::DepthBounds { min: 0.2, max: 0.8 });
            write_state_bind(&mut w, StateBindOp::ShadingRate { base_rate: 5, combiners: Some([1, 1]) });
            w.write_copy(
                CopyOp { src_addr: POD_HANDLE_NONE, dst_addr: 0, len_bytes: 2, kind: COPY_KIND_EXECUTE_INDIRECT, flags: 0 },
                0,
                pod_slice_bytes(std::slice::from_ref(&ei)),
            );
            // Re-binding the SAME VBV/IBV right after ExecuteIndirect MUST NOT elide!
            write_state_bind(&mut w, StateBindOp::VertexBuffers { start_slot: 0, views: &[vb] });
            write_state_bind(&mut w, StateBindOp::IndexBuffer(ib));
            w.write_draw(DrawOp { pso_id: 0, vertex_or_index_count: 3, instance_count: 1, first_vertex_or_index: 0, base_vertex: 0, first_instance: 0, pass_id: 0, flags: 0 }, 0, &[]);
        }
        // Stream 1 relies on fresh D3D12 defaults (does NOT re-set blend/stencil/db/vrs).
        let mut s1 = PodStream::new(4096, 0, 0, 2);
        {
            let mut w = PodStreamWriter::new(&mut s1);
            w.write_draw(DrawOp { pso_id: 0, vertex_or_index_count: 6, instance_count: 1, first_vertex_or_index: 0, base_vertex: 0, first_instance: 0, pass_id: 0, flags: 0 }, 0, &[]);
        }

        let mut sink = GuardSink::default();
        compile_and_replay_streams_remapped(
            &[s0, s1],
            FrameCompilerConfig {
                target_min_batches: 1,
                target_max_batches: 1,
                min_ops_for_split: u32::MAX,
                min_weight_for_split: u64::MAX,
                max_weight_per_batch: 0,
            },
            &IdentityRemapper,
            &mut sink,
        );
        assert_eq!(
            sink.events,
            vec![
                "vb:0:0x1000",
                "ib:0x2000",
                "blend:true",
                "stencil:9",
                "db:0.2:0.8",
                "vrs:5:true",
                "ei",
                "vb:0:0x1000",
                "ib:0x2000",
                "draw:3",
                "blend:true",
                "stencil:0",
                "db:0.0:1.0",
                "vrs:0:false",
                "draw:6",
            ]
        );
    }

    #[test]
    fn baphomet_and_query_vrs_wbi_pod_roundtrip() {
        let _stats_guard = TEST_POD_STATS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert!(parse_baphomet_flag(None));
        assert!(parse_baphomet_flag(Some("1")));
        assert!(!parse_baphomet_flag(Some("0")));

        // Verify Baphomet TLS loose-split & unawaited label-word transitions.
        let before_loose = STATS_BAPHOMET_LOOSE_SPLITS.load(Ordering::Relaxed);
        let before_label = STATS_BAPHOMET_INLINE_LABELS.load(Ordering::Relaxed);
        set_baphomet_loose_split(true);
        assert!(baphomet_loose_split());
        assert!(consume_baphomet_loose_split());
        assert!(!baphomet_loose_split());
        mark_unawaited_label_word();
        assert!(consume_unawaited_label_word());
        assert!(!consume_unawaited_label_word());
        assert!(STATS_BAPHOMET_LOOSE_SPLITS.load(Ordering::Relaxed) >= before_loose + 1);
        assert!(STATS_BAPHOMET_INLINE_LABELS.load(Ordering::Relaxed) >= before_label + 1);

        // Verify WriteBufferImmediate, QueryOp, ResolveQueryData, and ShadingRateImage round-trip.
        #[derive(Default)]
        struct Sink {
            events: Vec<String>,
        }
        impl ReplaySink for Sink {
            fn begin_batch(&mut self, _: &CompiledBatch) {}
            fn set_pso(&mut self, _: u64) {}
            fn set_gfx_root_signature(&mut self, _: u64) {}
            fn set_cmp_root_signature(&mut self, _: u64) {}
            fn set_descriptor_heaps(&mut self, _: u64, _: u64) {}
            fn set_topology(&mut self, _: u32) {}
            fn set_render_targets(&mut self, _: &[u64], _: u64) {}
            fn set_vertex_buffers(&mut self, _: u16, _: &[VertexBufferViewPod]) {}
            fn set_index_buffer(&mut self, _: IndexBufferViewPod) {}
            fn set_viewports(&mut self, _: &[ViewportPod]) {}
            fn set_scissors(&mut self, _: &[ScissorPod]) {}
            fn set_shading_rate_image(&mut self, idx: u64) {
                self.events.push(format!("vrs_img:{idx}"));
            }
            fn bind_table(&mut self, _: BindTableOp) {}
            fn set_root_const(&mut self, _: u16, _: u16, _: &[u32]) {}
            fn draw(&mut self, op: DrawOp, _: u8) {
                self.events.push(format!("draw:{}", op.vertex_or_index_count));
            }
            fn dispatch(&mut self, _: DispatchOp, _: u8) {}
            fn copy(&mut self, _: CopyOp, _: u8) {}
            fn copy_with_payload(&mut self, op: CopyOp, _: u8, payload: &[u8]) {
                self.events.push(format!("copy:{}:{}:{}", op.kind, op.dst_addr, payload.len()));
            }
            fn barrier(&mut self, _: u32, _: u32, _: u32, _: &[u8]) {}
            fn marker(&mut self, _: MarkerOp, _: &str) {}
            fn end_batch(&mut self, _: &CompiledBatch) {}
        }

        let wb = WriteBufferImmediatePod { dst_gpu_va: 0xDEAD_0000, value: 42, mode: 2 };
        let qp = QueryOpPod { query_heap_raw: 0xBEEF, query_type: 0, index: 3 };
        let rq = ResolveQueryDataPod {
            query_heap_raw: 0xBEEF,
            start_index: 0,
            num_queries: 4,
            query_type: 0,
            _pad: 0,
            dst_buffer_offset: 64,
        };
        let mut s0 = PodStream::new(4096, 0, 0, 10);
        {
            let mut w = PodStreamWriter::new(&mut s0);
            write_state_bind(&mut w, StateBindOp::ShadingRateImage(7));
            write_state_bind(&mut w, StateBindOp::ShadingRateImage(7)); // elided
            w.write_copy(
                CopyOp { src_addr: POD_HANDLE_NONE, dst_addr: POD_HANDLE_NONE, len_bytes: 1, kind: COPY_KIND_WRITE_BUFFER_IMMEDIATE, flags: 0 },
                OPCODE_FLAG_HAS_PAYLOAD,
                pod_slice_bytes(std::slice::from_ref(&wb)),
            );
            w.write_copy(
                CopyOp { src_addr: POD_HANDLE_NONE, dst_addr: POD_HANDLE_NONE, len_bytes: 1, kind: COPY_KIND_BEGIN_QUERY, flags: 0 },
                OPCODE_FLAG_HAS_PAYLOAD,
                pod_slice_bytes(std::slice::from_ref(&qp)),
            );
            w.write_draw(DrawOp { pso_id: 0, vertex_or_index_count: 3, instance_count: 1, first_vertex_or_index: 0, base_vertex: 0, first_instance: 0, pass_id: 0, flags: 0 }, 0, &[]);
            w.write_copy(
                CopyOp { src_addr: POD_HANDLE_NONE, dst_addr: POD_HANDLE_NONE, len_bytes: 1, kind: COPY_KIND_END_QUERY, flags: 0 },
                OPCODE_FLAG_HAS_PAYLOAD,
                pod_slice_bytes(std::slice::from_ref(&qp)),
            );
            w.write_copy(
                CopyOp { src_addr: POD_HANDLE_NONE, dst_addr: 2, len_bytes: 4, kind: COPY_KIND_RESOLVE_QUERY_DATA, flags: 0 },
                OPCODE_FLAG_HAS_PAYLOAD,
                pod_slice_bytes(std::slice::from_ref(&rq)),
            );
        }
        let mut s1 = PodStream::new(4096, 0, 0, 11);
        {
            let mut w = PodStreamWriter::new(&mut s1);
            w.write_draw(DrawOp { pso_id: 0, vertex_or_index_count: 6, instance_count: 1, first_vertex_or_index: 0, base_vertex: 0, first_instance: 0, pass_id: 0, flags: 0 }, 0, &[]);
        }

        // Verify IR conversion emits WriteBufferImmediate, ShadingRateImage, and Query ops.
        let ir = pod_stream_to_ir_stream(&s0).decode_all().unwrap();
        assert!(ir.iter().any(|c| matches!(
            c,
            larp_ir_cmd::IrCmd::WriteBufferImmediate(w)
                if w.gpu_va == 0xDEAD_0000 && w.value == 42 && w.mode == 2
        )));
        assert!(ir.iter().any(|c| matches!(
            c,
            larp_ir_cmd::IrCmd::SetShadingRateImage { resource_handle: 7 }
        )));
        assert!(ir.iter().any(|c| matches!(
            c,
            larp_ir_cmd::IrCmd::BeginQuery(q)
                if q.query_heap_handle == 0xBEEF && q.query_type == 0 && q.index == 3
        )));
        assert!(ir.iter().any(|c| matches!(
            c,
            larp_ir_cmd::IrCmd::EndQuery(q)
                if q.query_heap_handle == 0xBEEF && q.query_type == 0 && q.index == 3
        )));
        assert!(ir.iter().any(|c| matches!(
            c,
            larp_ir_cmd::IrCmd::ResolveQueryData(rq)
                if rq.query_heap_handle == 0xBEEF
                    && rq.dst_handle == 2
                    && rq.start_index == 0
                    && rq.num_queries == 4
                    && rq.query_type == 0
                    && rq.dst_buffer_offset == 64
        )));

        let mut sink = Sink::default();
        compile_and_replay_streams_remapped(
            &[s0, s1],
            FrameCompilerConfig {
                target_min_batches: 1,
                target_max_batches: 1,
                min_ops_for_split: u32::MAX,
                min_weight_for_split: u64::MAX,
                max_weight_per_batch: 0,
            },
            &IdentityRemapper,
            &mut sink,
        );
        assert_eq!(
            sink.events,
            vec![
                "vrs_img:7".to_string(),
                format!("copy:{COPY_KIND_WRITE_BUFFER_IMMEDIATE}:{POD_HANDLE_NONE}:{}", std::mem::size_of::<WriteBufferImmediatePod>()),
                format!("copy:{COPY_KIND_BEGIN_QUERY}:{POD_HANDLE_NONE}:{}", std::mem::size_of::<QueryOpPod>()),
                "draw:3".to_string(),
                format!("copy:{COPY_KIND_END_QUERY}:{POD_HANDLE_NONE}:{}", std::mem::size_of::<QueryOpPod>()),
                format!("copy:{COPY_KIND_RESOLVE_QUERY_DATA}:2:{}", std::mem::size_of::<ResolveQueryDataPod>()),
                format!("vrs_img:{POD_HANDLE_NONE}"),
                "draw:6".to_string(),
            ]
        );
    }

    #[test]
    fn fn2_6_ambient_gloss_mesh_expand_and_corner_replay_without_fb_other() {
        let _stats_guard = TEST_POD_STATS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let before = frame_compiler_stats();

        #[derive(Default)]
        struct Sink {
            events: Vec<String>,
        }
        impl ReplaySink for Sink {
            fn begin_batch(&mut self, _: &CompiledBatch) {}
            fn set_pso(&mut self, k: u64) { self.events.push(format!("pso:{k}")); }
            fn set_gfx_root_signature(&mut self, k: u64) { self.events.push(format!("groot:{k}")); }
            fn set_cmp_root_signature(&mut self, k: u64) { self.events.push(format!("croot:{k}")); }
            fn set_descriptor_heaps(&mut self, _: u64, _: u64) {}
            fn set_topology(&mut self, t: u32) { self.events.push(format!("topo:{t}")); }
            fn set_render_targets(&mut self, _: &[u64], _: u64) {}
            fn set_vertex_buffers(&mut self, _: u16, _: &[VertexBufferViewPod]) {}
            fn set_index_buffer(&mut self, _: IndexBufferViewPod) {}
            fn set_viewports(&mut self, _: &[ViewportPod]) {}
            fn set_scissors(&mut self, _: &[ScissorPod]) {}
            fn bind_table(&mut self, op: BindTableOp) {
                self.events.push(format!("bind:{}:{}:{}", op.heap_kind, op.root_param, op.gpu_handle));
            }
            fn set_root_const(&mut self, rp: u16, off: u16, w: &[u32]) {
                self.events.push(format!("rc:{rp}:{off}:{}", w.len()));
            }
            fn set_root_const_staged(&mut self, rp: u16, off: u16, stage: u32, w: &[u32]) {
                self.events.push(format!("rcs:{stage}:{rp}:{off}:{}", w.len()));
            }
            fn draw(&mut self, op: DrawOp, _: u8) {
                self.events.push(format!("draw:{}:{}:{}", op.vertex_or_index_count, op.instance_count, op.flags));
            }
            fn dispatch(&mut self, op: DispatchOp, _: u8) {
                self.events.push(format!("dispatch:{}:{}:{}", op.groups_x, op.groups_y, op.groups_z));
            }
            fn copy(&mut self, _: CopyOp, _: u8) {}
            fn copy_with_payload(&mut self, op: CopyOp, _: u8, payload: &[u8]) {
                self.events.push(format!("copy:{}:{}:{}:{}", op.kind, op.dst_addr, op.len_bytes, payload.len()));
            }
            fn barrier(&mut self, count: u32, _elem: u32, scope: u32, _: &[u8]) {
                self.events.push(format!("barrier:{scope}:{count}"));
            }
            fn marker(&mut self, _: MarkerOp, _: &str) {}
            fn end_batch(&mut self, _: &CompiledBatch) {}
        }

        // Emulate: ambient/gloss compute pass -> mesh_expand direct -> mesh_expand indirect -> mesh_corner draw.
        let mut s = PodStream::new(8192, 0, 0, 0x6F01);
        {
            let mut w = PodStreamWriter::new(&mut s);
            // ambient / gloss compute pass sequence
            write_state_bind(&mut w, StateBindOp::ComputeRootSignature(10));
            w.write_root_const(0, 0, ROOT_STAGE_CMP, 0, 0, &[1280, 720, 1, 1]);
            w.write_bind_table(
                BindTableOp { gpu_handle: 0x1000, root_param: 1, heap_kind: BIND_CMP_TABLE, word_count: 0, stage_mask: 0, flags: 0 },
                0,
                &[],
            );
            w.write_bind_table(
                BindTableOp { gpu_handle: 0x2000, root_param: 4, heap_kind: BIND_CMP_UAV, word_count: 0, stage_mask: 0, flags: 0 },
                0,
                &[],
            );
            write_state_bind(&mut w, StateBindOp::Pso(20));
            w.write_dispatch(DispatchOp { pso_id: 0, groups_x: 20, groups_y: 12, groups_z: 1, pass_id: 0, flags: 0 }, 0, &[]);
            write_barrier_raw(&mut w, 1, 16, pod_replay::BARRIER_SCOPE_GLOBAL, &[0u8; 16]);
            // mesh_expand direct CS -> global barrier -> pull-VS draw
            write_state_bind(&mut w, StateBindOp::ComputeRootSignature(11));
            write_state_bind(&mut w, StateBindOp::Pso(21));
            w.write_dispatch(DispatchOp { pso_id: 0, groups_x: 8, groups_y: 1, groups_z: 1, pass_id: 0, flags: 0 }, 0, &[]);
            write_barrier_raw(&mut w, 1, 16, pod_replay::BARRIER_SCOPE_GLOBAL, &[0u8; 16]);
            write_state_bind(&mut w, StateBindOp::GraphicsRootSignature(12));
            write_state_bind(&mut w, StateBindOp::Pso(22));
            w.write_bind_table(
                BindTableOp { gpu_handle: 0x3000, root_param: 0, heap_kind: BIND_GFX_SRV, word_count: 0, stage_mask: 0, flags: 0 },
                0,
                &[],
            );
            write_state_bind(&mut w, StateBindOp::Topology(4));
            w.write_draw(DrawOp { pso_id: 0, vertex_or_index_count: 192, instance_count: 8, first_vertex_or_index: 0, base_vertex: 0, first_instance: 0, pass_id: 0, flags: 0 }, 0, &[]);
            // mesh_expand indirect dispatch/draw
            let ei = ExecuteIndirectPod { sig_idx: 3, arg_offset: 0, count_offset: 0 };
            w.write_copy(
                CopyOp { src_addr: POD_HANDLE_NONE, dst_addr: 5, len_bytes: 1, kind: COPY_KIND_EXECUTE_INDIRECT, flags: 0 },
                OPCODE_FLAG_HAS_PAYLOAD,
                pod_slice_bytes(std::slice::from_ref(&ei)),
            );
            // mesh_corner DrawInstanced
            w.write_draw(DrawOp { pso_id: 0, vertex_or_index_count: 384, instance_count: 4, first_vertex_or_index: 0, base_vertex: 0, first_instance: 0, pass_id: 0, flags: 0 }, 0, &[]);
        }

        let mut sink = Sink::default();
        compile_and_replay_streams_remapped(
            &[s],
            FrameCompilerConfig {
                target_min_batches: 1,
                target_max_batches: 1,
                min_ops_for_split: u32::MAX,
                min_weight_for_split: u64::MAX,
                max_weight_per_batch: 0,
            },
            &IdentityRemapper,
            &mut sink,
        );
        assert_eq!(
            sink.events,
            vec![
                "croot:10".to_string(),
                format!("rcs:{ROOT_STAGE_CMP}:0:0:4"),
                format!("bind:{BIND_CMP_TABLE}:1:4096"),
                format!("bind:{BIND_CMP_UAV}:4:8192"),
                "pso:20".to_string(),
                "dispatch:20:12:1".to_string(),
                format!("barrier:{}:1", pod_replay::BARRIER_SCOPE_GLOBAL),
                "croot:11".to_string(),
                "pso:21".to_string(),
                "dispatch:8:1:1".to_string(),
                format!("barrier:{}:1", pod_replay::BARRIER_SCOPE_GLOBAL),
                "groot:12".to_string(),
                "pso:22".to_string(),
                format!("bind:{BIND_GFX_SRV}:0:12288"),
                "topo:4".to_string(),
                "draw:192:8:0".to_string(),
                format!("copy:{COPY_KIND_EXECUTE_INDIRECT}:5:1:{}", std::mem::size_of::<ExecuteIndirectPod>()),
                "draw:384:4:0".to_string(),
            ]
        );
        let after = frame_compiler_stats();
        assert_eq!(after.fb_other, before.fb_other);
    }

    #[test]
    fn cross_list_barrier_and_depth_bias_reset_on_coalesced_streams() {
        assert!(parse_cross_list_barrier_flag(None, true));
        assert!(parse_cross_list_barrier_flag(None, false));
        assert!(parse_cross_list_barrier_flag(Some("auto"), true));
        assert!(parse_cross_list_barrier_flag(Some("auto"), false));
        assert!(parse_cross_list_barrier_flag(Some("1"), false));
        assert!(parse_cross_list_barrier_flag(Some("on"), false));
        assert!(parse_cross_list_barrier_flag(Some("TRUE"), false));
        assert!(!parse_cross_list_barrier_flag(Some("0"), true));
        assert!(!parse_cross_list_barrier_flag(Some("0"), false));
        assert!(!parse_cross_list_barrier_flag(Some("off"), true));
        assert!(!parse_cross_list_barrier_flag(Some("false"), true));

        #[derive(Default)]
        struct BoundarySink {
            events: Vec<String>,
            boundaries: Vec<bool>,
        }
        impl ReplaySink for BoundarySink {
            fn begin_batch(&mut self, _: &CompiledBatch) {}
            fn set_pso(&mut self, id: u64) {
                self.events.push(format!("pso:{id}"));
            }
            fn set_gfx_root_signature(&mut self, _: u64) {}
            fn set_cmp_root_signature(&mut self, _: u64) {}
            fn set_descriptor_heaps(&mut self, _: u64, _: u64) {}
            fn set_topology(&mut self, _: u32) {}
            fn set_render_targets(&mut self, _: &[u64], _: u64) {}
            fn set_vertex_buffers(&mut self, _: u16, _: &[VertexBufferViewPod]) {}
            fn set_index_buffer(&mut self, _: IndexBufferViewPod) {}
            fn set_viewports(&mut self, _: &[ViewportPod]) {}
            fn set_scissors(&mut self, _: &[ScissorPod]) {}
            fn set_depth_bias(&mut self, b: [f32; 3]) {
                self.events.push(format!("bias:{:.1}:{:.1}:{:.1}", b[0], b[1], b[2]));
            }
            fn bind_table(&mut self, _: BindTableOp) {}
            fn set_root_const(&mut self, _: u16, _: u16, _: &[u32]) {}
            fn draw(&mut self, op: DrawOp, _: u8) {
                self.events.push(format!("draw:{}", op.vertex_or_index_count));
            }
            fn dispatch(&mut self, _: DispatchOp, _: u8) {
                self.events.push("dispatch".to_string());
            }
            fn copy(&mut self, _: CopyOp, _: u8) {}
            fn barrier(&mut self, _: u32, _: u32, _: u32, _: &[u8]) {}
            fn marker(&mut self, _: MarkerOp, _: &str) {}
            fn on_stream_boundary(&mut self, prev_had_writes: bool) {
                self.boundaries.push(prev_had_writes);
                self.events.push(format!("boundary:{prev_had_writes}"));
            }
            fn end_batch(&mut self, _: &CompiledBatch) {}
        }

        let cfg = FrameCompilerConfig {
            target_min_batches: 1,
            target_max_batches: 1,
            min_ops_for_split: u32::MAX,
            min_weight_for_split: u64::MAX,
            max_weight_per_batch: 0,
        };
        let draw_op = |count| DrawOp {
            pso_id: 0,
            vertex_or_index_count: count,
            instance_count: 1,
            first_vertex_or_index: 0,
            base_vertex: 0,
            first_instance: 0,
            pass_id: 0,
            flags: 0,
        };
        let write_pso = |w: &mut PodStreamWriter<'_>, id: u64| {
            w.write_bind_table(
                BindTableOp {
                    root_param: 0,
                    heap_kind: STATE_PSO,
                    gpu_handle: id,
                    word_count: 0,
                    stage_mask: 0,
                    flags: 0,
                },
                0,
                &[],
            );
        };

        // 1) DepthBias in stream 0 forces PSO re-emit in stream 1 when stream 1 binds same PSO.
        let mut s0 = PodStream::new(4096, 0, 0, 100);
        {
            let mut w = PodStreamWriter::new(&mut s0);
            write_pso(&mut w, 0);
            write_state_bind(&mut w, StateBindOp::DepthBias([1.0, 0.0, 2.0]));
            w.write_draw(draw_op(3), 0, &[]);
        }
        let mut s1 = PodStream::new(4096, 0, 0, 101);
        {
            let mut w = PodStreamWriter::new(&mut s1);
            write_pso(&mut w, 0);
            w.write_draw(draw_op(6), 0, &[]);
        }
        let mut sink = BoundarySink::default();
        compile_and_replay_streams_remapped(&[s0, s1], cfg, &IdentityRemapper, &mut sink);
        assert_eq!(sink.boundaries, vec![true]);
        assert_eq!(
            sink.events,
            vec!["pso:0", "bias:1.0:0.0:2.0", "draw:3", "boundary:true", "pso:0", "draw:6"]
        );

        // 2) Full SYNC_ALL/ACCESS_COMMON global barrier clears `prev_had_writes`;
        //    no depth bias -> identical PSO still elides on stream 1.
        let full_gb = D3D12_GLOBAL_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC(crate::barriers::SYNC_ALL as i32),
            SyncAfter: D3D12_BARRIER_SYNC(crate::barriers::SYNC_ALL as i32),
            AccessBefore: D3D12_BARRIER_ACCESS(crate::barriers::ACCESS_COMMON as i32),
            AccessAfter: D3D12_BARRIER_ACCESS(crate::barriers::ACCESS_COMMON as i32),
        };
        let mut s2 = PodStream::new(4096, 0, 0, 102);
        {
            let mut w = PodStreamWriter::new(&mut s2);
            write_pso(&mut w, 0);
            w.write_draw(draw_op(3), 0, &[]);
            let full_gb_bytes = unsafe {
                std::slice::from_raw_parts(
                    std::ptr::from_ref(&full_gb).cast::<u8>(),
                    std::mem::size_of::<D3D12_GLOBAL_BARRIER>(),
                )
            };
            write_barrier_raw(
                &mut w,
                1,
                std::mem::size_of::<D3D12_GLOBAL_BARRIER>() as u32,
                pod_replay::BARRIER_SCOPE_GLOBAL,
                full_gb_bytes,
            );
        }
        let mut s3 = PodStream::new(4096, 0, 0, 103);
        {
            let mut w = PodStreamWriter::new(&mut s3);
            write_pso(&mut w, 0);
            w.write_draw(draw_op(6), 0, &[]);
        }
        let mut sink2 = BoundarySink::default();
        compile_and_replay_streams_remapped(&[s2, s3], cfg, &IdentityRemapper, &mut sink2);
        assert_eq!(sink2.boundaries, vec![false]);
        assert_eq!(sink2.events, vec!["pso:0", "draw:3", "boundary:false", "draw:6"]);

        // 3) BeginQuery/EndQuery alone do not mark writes; ResolveQueryData does; Dispatch does.
        let qp = QueryOpPod { query_heap_raw: 1, query_type: 0, index: 0 };
        let rq = ResolveQueryDataPod {
            query_heap_raw: 1,
            start_index: 0,
            num_queries: 1,
            query_type: 0,
            _pad: 0,
            dst_buffer_offset: 0,
        };
        let mut sq = PodStream::new(4096, 0, 0, 104);
        {
            let mut w = PodStreamWriter::new(&mut sq);
            w.write_copy(
                CopyOp { src_addr: POD_HANDLE_NONE, dst_addr: POD_HANDLE_NONE, len_bytes: 1, kind: COPY_KIND_BEGIN_QUERY, flags: 0 },
                OPCODE_FLAG_HAS_PAYLOAD,
                pod_slice_bytes(std::slice::from_ref(&qp)),
            );
            w.write_copy(
                CopyOp { src_addr: POD_HANDLE_NONE, dst_addr: POD_HANDLE_NONE, len_bytes: 1, kind: COPY_KIND_END_QUERY, flags: 0 },
                OPCODE_FLAG_HAS_PAYLOAD,
                pod_slice_bytes(std::slice::from_ref(&qp)),
            );
        }
        let mut sr = PodStream::new(4096, 0, 0, 105);
        {
            let mut w = PodStreamWriter::new(&mut sr);
            w.write_copy(
                CopyOp { src_addr: POD_HANDLE_NONE, dst_addr: 2, len_bytes: 1, kind: COPY_KIND_RESOLVE_QUERY_DATA, flags: 0 },
                OPCODE_FLAG_HAS_PAYLOAD,
                pod_slice_bytes(std::slice::from_ref(&rq)),
            );
        }
        let mut sd = PodStream::new(4096, 0, 0, 106);
        {
            let mut w = PodStreamWriter::new(&mut sd);
            w.write_dispatch(
                DispatchOp { pso_id: 0, groups_x: 1, groups_y: 1, groups_z: 1, pass_id: 0, flags: 0 },
                0,
                &[],
            );
        }
        let mut se = PodStream::new(4096, 0, 0, 107);
        {
            let mut w = PodStreamWriter::new(&mut se);
            w.write_draw(draw_op(3), 0, &[]);
        }
        let mut sink3 = BoundarySink::default();
        compile_and_replay_streams_remapped(&[sq, sr, sd, se], cfg, &IdentityRemapper, &mut sink3);
        assert_eq!(sink3.boundaries, vec![false, true, true]);
    }

    #[test]
    fn baphomet_flags_seal_persist_and_clear_cleanup() {
        let _stats_guard = TEST_POD_STATS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let list_id = 0xBC00_0000_0000_05B1u64;
        clear_list_stream_slow(list_id);
        assert!(!is_list_baphomet_loose(list_id));
        assert!(!is_list_baphomet_unawaited(list_id));

        set_baphomet_loose_split(true);
        mark_unawaited_label_word();
        seal_list_stream_slow(list_id);
        assert!(is_list_baphomet_loose(list_id));
        assert!(is_list_baphomet_unawaited(list_id));

        clear_list_stream_slow(list_id);
        assert!(!is_list_baphomet_loose(list_id));
        assert!(!is_list_baphomet_unawaited(list_id));

        // DirectSegmentedRecorder-only path (LARP_POD_FRAME_COMPILER=0):
        // `seal_baphomet_flags_only` + `baphomet_flags_remove` must persist and clear cleanly.
        let direct_id = 0xBC00_0000_0000_05B2u64;
        baphomet_flags_remove(direct_id);
        set_baphomet_loose_split(true);
        mark_unawaited_label_word();
        seal_baphomet_flags_only(direct_id);
        assert!(is_list_baphomet_loose(direct_id));
        assert!(is_list_baphomet_unawaited(direct_id));
        baphomet_flags_remove(direct_id);
        assert!(!is_list_baphomet_loose(direct_id));
        assert!(!is_list_baphomet_unawaited(direct_id));
    }

    #[test]
    fn fb_other_caller_attribution_records_pending_guard() {
        let _stats_guard = TEST_POD_STATS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let before = STATS_FB_OTHER.load(Ordering::Relaxed);
        {
            let _g = PendingFbCallerGuard::enter("C:\\fake\\test_fb_other_caller.rs", 4242);
            bump_fallback_reason(PodFallbackReason::Other);
        }
        assert!(STATS_FB_OTHER.load(Ordering::Relaxed) >= before + 1);
        let top = format_fb_other_top();
        assert!(
            top.contains("test_fb_other_caller.rs:4242=") || top.contains("overflow="),
            "unexpected fb_other_top: {top}"
        );
    }
}
