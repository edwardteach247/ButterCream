//! GPU compute texture detiling (`cs_5_1`) for RDNA2 AddrLib non-XOR layouts.
//!
//! Controlled by `LARP_GPU_DETILE`:
//! - `0` / `off` / `false` / `no`: CPU 4x WC-burst detile (1-release burn-in kill-switch).
//! - unset / `auto` (default): auto-ON GPU compute detile for `>= 64 KiB` mips on modern
//!   DX12 GPUs (`mesh_shaders && !legacy_compat && dedicated_vram > 4.5 GiB`, falling back
//!   to CPU detile on `!mesh`/legacy or `ultra_low_vram <= 4.5 GiB` GPUs and whenever
//!   DXGI headroom drops below `768 MiB`), overridable in bytes via `LARP_AUTO_DETILE_BYTES`.
//! - `1` / `on` / `true`: GPU compute detile for eligible textures `>= 64 KiB`.
//! - `<N>` (positive integer in KiB, e.g. `256`): GPU compute detile for `>= N KiB`.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Graphics::Direct3D::Fxc::{D3DCOMPILE_OPTIMIZATION_LEVEL3, D3DCompile};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Threading::CreateEventW;
use windows::core::{Interface, s};

use larp_formats::texture::{Dimension, Layout, Swizzle};

/// Maximum single-op tiled or detiled size routed through GPU compute detile (64 MiB).
const MAX_OP_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum pooled VRAM kept across frames for transient detile staging buffers:
/// - `< 10 GiB` (8 GB cards): `64 MiB` (`2 × 32 MiB` packs; reclaimed down to `0` on pressure).
/// - `10..20 GiB` (12–16 GB cards): `128 MiB` (`4 × 32 MiB` packs matching `ASYNC_RING_SLOTS = 4`
///   so overlapping async compute packs stop churning `CreateCommittedResource`).
/// - `>= 20 GiB` (RTX 4090/5090): `128 MiB` (`2 × 64 MiB` packs).
const POOL_BUDGET_LOW_BYTES: u64 = 64 * 1024 * 1024;
const POOL_BUDGET_MID_BYTES: u64 = 128 * 1024 * 1024;
const POOL_BUDGET_HIGH_BYTES: u64 = 128 * 1024 * 1024;
/// Maximum number of retained staging buffers in `SCRATCH_POOL` so tiny slices
/// never poison the pool and force repeated synchronous `CreateCommittedResource` calls.
const MAX_POOL_ENTRIES: usize = 8;
/// Minimum remaining VRAM headroom (`768 MiB` cap, scaling down to `budget / 16`
/// with a `256 MiB` floor) below DXGI budget before GPU compute detile allocates/uses
/// VRAM staging buffers instead of falling back to zero-VRAM CPU detile + `COPY_STREAM` DMA.
const MIN_VRAM_HEADROOM_BYTES: u64 = 768 << 20;

/// Flushes CPU write-combined (WC) store buffers on the calling core so upload
/// heap writes (`write_upload_pack` / `write_batch_jobs`) are visible to the GPU
/// across PCIe before any `COMPUTE` or `DIRECT` dispatch reads them.
#[inline]
fn flush_wc_fence() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `_mm_sfence` is a baseline SSE instruction available on every x86_64 CPU.
    unsafe {
        std::arch::x86_64::_mm_sfence();
    }
    std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
}

#[inline]
const fn pool_budget_bytes_for(vram: u64) -> u64 {
    if vram >= HIGH_VRAM_POOL_THRESHOLD {
        POOL_BUDGET_HIGH_BYTES
    } else if vram >= MID_VRAM_POOL_THRESHOLD {
        POOL_BUDGET_MID_BYTES
    } else {
        POOL_BUDGET_LOW_BYTES
    }
}

#[inline]
const fn scratch_pack_budget_bytes_for(vram: u64) -> u64 {
    if vram >= HIGH_VRAM_POOL_THRESHOLD {
        POOL_BUDGET_HIGH_BYTES / 2
    } else {
        POOL_BUDGET_LOW_BYTES / 2
    }
}

/// Per-submission multi-batch packing ceiling (`32 MiB` on `< 20 GiB`, `64 MiB` on
/// `>= 20 GiB`). Kept at `32 MiB` on `10..20 GiB` while `pool_budget_bytes_for()` grows
/// to `128 MiB` so `12–16 GB` GPUs retain 4 overlapping `32 MiB` slabs (= `ASYNC_RING_SLOTS`)
/// instead of 2× `64 MiB` slabs.
#[inline]
pub(crate) fn scratch_pack_budget_bytes() -> u64 {
    let vram = crate::host::host().map_or(0, |h| h.adapter_memory());
    scratch_pack_budget_bytes_for(vram)
}

/// Stride of each packed batch job record in `u32` words (21 params + `groups_x` + `groups_y` + `group_start`).
pub(crate) const BATCH_JOB_WORDS: usize = 24;
pub(crate) const BATCH_JOB_BYTES: usize = BATCH_JOB_WORDS * 4;
/// Alignment between sub-op linear regions inside a shared staging scratch buffer.
pub(crate) const SCRATCH_ALIGN: u64 = 512;

/// Root-constant layout (`b0`, 21 `u32` words) for one subresource detile dispatch.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Job {
    pub(crate) params: [u32; 21],
    pub(crate) groups: [u32; 3],
}

/// Packed GPU detile batch for one `mips::detile` read (`Op::GpuDetile`).
pub(crate) struct Batch {
    /// Upload buffer holding `[pat_x, pat_y, pat_z, pad, raw_tiled_bytes, (optional packed job table)]`.
    pub(crate) src_buffer: std::sync::Arc<crate::host::PooledUpload>,
    /// Byte offset inside `src_buffer` where `[pat_x, ...]` begins (512-byte aligned).
    pub(crate) src_offset: u64,
    /// Total linear bytes required in the transient VRAM staging buffer.
    pub(crate) dst_total: u64,
    /// Optional byte offset from `src_offset` to the packed `BATCH_JOB_WORDS` table
    /// and total 1D thread-group count when `jobs.len() > 1` and `total_groups <= 65535`
    /// (enables single batched multi-subresource compute dispatch).
    pub(crate) batch_table: Option<(u32, u32)>,
    /// One compute dispatch descriptor per subresource in this read.
    pub(crate) jobs: Vec<Job>,
    /// Target subresources and their footprints relative to the start of this batch's
    /// slice in the staging buffer (`CopyTextureRegion` adds the slice's base offset).
    pub(crate) copies: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Batch {}

/// Maximum dedicated VRAM considered `ultra_low_vram` (`4.5 GiB` = `4,608 MiB`):
/// modern DX12 GPUs (`mesh_shaders && !legacy_compat && adapter_vram > 4.5 GiB`)
/// run GPU compute detiling by default (`NS3-4.4`, 4/4 fleet-sealed on `pc-5060ti`,
/// protected by the `768 MiB` `MIN_VRAM_HEADROOM_BYTES` runtime gate); `!mesh`/legacy
/// and `<= 4.5 GiB` `ultra_low_vram` GPUs auto-stay on CPU detiling.
const AUTO_VRAM_THRESHOLD: u64 = crate::texheap::ULTRA_LOW_VRAM_MAX;
/// Mid-VRAM threshold (10 GiB) enabling the `128 MiB` (`4 × 32 MiB`) scratch pool budget
/// on 12–16 GB GPUs (`RTX 3080 Ti`, `RX 6700 XT`, `RTX 4080/5070 Ti`) while keeping `< 10 GiB`
/// at `64 MiB`.
const MID_VRAM_POOL_THRESHOLD: u64 = 10 << 30;
/// High-VRAM threshold (20 GiB) enabling `64 MiB` per-pack slabs and the `8 MiB` scratch
/// floor slab without squeezing 6–19 GiB GPUs.
const HIGH_VRAM_POOL_THRESHOLD: u64 = 20 << 30;
/// Default auto-offload floor (`64 KiB`) when `LARP_GPU_DETILE` is unset/`auto`
/// on modern DX12 GPUs (keeps `< 64 KiB` mips on CPU + `COPY_STREAM` DMA so tiny
/// textures don't starve hardware copy queues).
const AUTO_DETILE_BYTES: u64 = 64 * 1024;
/// Upper clamp for `LARP_AUTO_DETILE_BYTES` (above `MAX_OP_BYTES` disables GPU detile cleanly).
const AUTO_DETILE_MAX_BYTES: u64 = MAX_OP_BYTES + 1;

fn parse_auto_detile_bytes(val: Option<&str>) -> u64 {
    let Some(raw) = val.map(str::trim).filter(|s| !s.is_empty()) else {
        return AUTO_DETILE_BYTES;
    };
    match raw.parse::<u64>() {
        Ok(bytes) => bytes.min(AUTO_DETILE_MAX_BYTES),
        Err(_) => {
            tracing::warn!(
                value = raw,
                "LARP_AUTO_DETILE_BYTES: expected byte count; using default {}",
                AUTO_DETILE_BYTES
            );
            AUTO_DETILE_BYTES
        }
    }
}

/// Auto-mode policy for default unset / `LARP_GPU_DETILE=auto`: enables
/// VRAM-headroom-gated GPU compute detiling on modern DX12 GPUs
/// (`mesh_shaders && !legacy_compat && adapter_vram > 4.5 GiB`).
fn auto_threshold_for(
    adapter_vram: u64,
    legacy_compat: bool,
    mesh_shaders: bool,
    auto_override: Option<&str>,
) -> Option<u64> {
    if legacy_compat || !mesh_shaders || adapter_vram <= AUTO_VRAM_THRESHOLD {
        return None;
    }
    let bytes = parse_auto_detile_bytes(auto_override);
    (bytes <= MAX_OP_BYTES).then_some(bytes)
}

fn parse_threshold_for(
    val: Option<&str>,
    auto_override: Option<&str>,
    adapter_vram: u64,
    legacy_compat: bool,
    mesh_shaders: bool,
) -> Option<u64> {
    match val.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("" | "auto") => auto_threshold_for(adapter_vram, legacy_compat, mesh_shaders, auto_override),
        Some("0" | "off" | "false" | "no") => None,
        Some("1" | "on" | "true" | "yes") => Some(64 * 1024),
        Some(s) => match s.parse::<u64>() {
            Ok(0) => None,
            Ok(kib) => Some(kib.saturating_mul(1024)),
            Err(_) => {
                tracing::warn!(value = s, "LARP_GPU_DETILE: expected 0, 1, auto, or KiB threshold; disabling");
                None
            }
        },
    }
}

/// Minimum detiled footprint size (in bytes) to route through GPU compute detiling,
/// or `None` when disabled.
pub(crate) fn threshold_bytes() -> Option<u64> {
    static THRESHOLD: OnceLock<Option<u64>> = OnceLock::new();
    if let Some(&t) = THRESHOLD.get() {
        return t;
    }
    let env = std::env::var("LARP_GPU_DETILE").ok();
    let auto_env = std::env::var("LARP_AUTO_DETILE_BYTES").ok();
    // Do not latch (or create the device via `host()`) before the Host
    // exists: the `auto` tier would pin to the 0-VRAM fallback.
    let Some(host) = crate::host::host_if_initialized() else {
        return parse_threshold_for(env.as_deref(), auto_env.as_deref(), 0, crate::legacy::is_active(), false);
    };
    let vram = host.adapter_memory();
    let legacy = crate::legacy::is_active();
    let mesh = host.mesh_shaders();
    *THRESHOLD.get_or_init(|| {
        let t = parse_threshold_for(env.as_deref(), auto_env.as_deref(), vram, legacy, mesh);
        match t {
            Some(bytes) => tracing::info!(
                threshold_bytes = bytes,
                threshold_kib = bytes / 1024,
                vram_gib = vram >> 30,
                legacy_compat = legacy,
                mesh_shaders = mesh,
                "gpu_detile: LARP_GPU_DETILE active (compute detiling for >= {} KiB streamed mips; LARP_GPU_DETILE=0 kill-switch)",
                bytes / 1024
            ),
            None => tracing::info!(
                vram_gib = vram >> 30,
                legacy_compat = legacy,
                mesh_shaders = mesh,
                "gpu_detile: CPU detiling fallback (disabled, !mesh/legacy, or <= 4.5 GiB ultra_low_vram)"
            ),
        }
        t
    })
}

static FUSED_BATCHES: AtomicU64 = AtomicU64::new(0);
static FUSED_BLOCKS: AtomicU64 = AtomicU64::new(0);
static FUSED_TOTAL_US: AtomicU64 = AtomicU64::new(0);
static FUSED_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static FUSED_LAST_LOG: AtomicU64 = AtomicU64::new(0);

fn parse_fused_flag(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// Burn-in switch for fused multi-subresource GPU detile dispatch (`LARP_GPU_FUSED_DETILE=0|1`,
/// default ON whenever `gpu_detile` triggers on `>= 16 KiB` mips).
#[inline]
pub fn fused_detile_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_fused_flag(std::env::var("LARP_GPU_FUSED_DETILE").ok().as_deref());
        tracing::info!(
            on,
            "gpu_detile: LARP_GPU_FUSED_DETILE (fused GPU detile default-ON when gpu_detile triggers; =0 fallback)"
        );
        on
    })
}

pub(crate) fn record_fused_telemetry(batches: u64, blocks: u64, elapsed_us: u64, fallback: u64) {
    let b = FUSED_BATCHES.fetch_add(batches, Relaxed) + batches;
    let blks = FUSED_BLOCKS.fetch_add(blocks, Relaxed) + blocks;
    let us = FUSED_TOTAL_US.fetch_add(elapsed_us, Relaxed) + elapsed_us;
    let fb = FUSED_FALLBACKS.fetch_add(fallback, Relaxed) + fallback;
    let last = FUSED_LAST_LOG.load(Relaxed);
    if b == 1 || b.saturating_sub(last) >= 64 || fb > 0 && last == 0 {
        if FUSED_LAST_LOG.compare_exchange(last, b, Relaxed, Relaxed).is_ok() {
            let avg_us = if b > 0 { us / b } else { 0 };
            tracing::info!("gpu_io: fused_batches={b} blocks={blks} avg_us={avg_us} fallback={fb}");
        }
    }
}

static DETILE_BATCHES: AtomicU64 = AtomicU64::new(0);
static ASYNC_BATCHES: AtomicU64 = AtomicU64::new(0);
static ASYNC_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static ASYNC_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static ASYNC_LAST_LOG: AtomicU64 = AtomicU64::new(0);
static ASYNC_LAST_VF_LOG: AtomicU64 = AtomicU64::new(0);
static SCRATCH_TRIM_LATCHED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static BOUNDS_REJECTED: AtomicU64 = AtomicU64::new(0);
static VRAM_PRESSURE_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static SCRATCH_POOL_HITS: AtomicU64 = AtomicU64::new(0);
static SCRATCH_POOL_MISSES: AtomicU64 = AtomicU64::new(0);
static SCRATCH_POOL_EVICTS: AtomicU64 = AtomicU64::new(0);
static SCRATCH_POOL_EVICT_BYTES: AtomicU64 = AtomicU64::new(0);
static SCRATCH_POOL_MAX_ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);
static SCRATCH_POOL_MAX_EVICT_BYTES: AtomicU64 = AtomicU64::new(0);

const ASYNC_RING_SLOTS: usize = 4;

fn parse_async_compute_flag(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

fn resolve_async_compute_enabled(raw: Option<&str>, one_queue: bool) -> bool {
    !one_queue && parse_async_compute_flag(raw)
}

/// Whether GPU detile batches route to the dedicated async `COMPUTE` queue
/// (`LARP_GPU_DETILE_ASYNC_COMPUTE=0|1`, default `1` whenever GPU detile runs,
/// automatically forced `0` when `LARP_ONE_QUEUE=1` so all compute work stays on
/// the graphics host queue — `BNT-163`).
#[inline]
pub fn async_compute_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let one_queue = crate::queues::one();
        let on = resolve_async_compute_enabled(
            std::env::var("LARP_GPU_DETILE_ASYNC_COMPUTE").ok().as_deref(),
            one_queue,
        );
        tracing::info!(
            on,
            one_queue,
            "gpu_detile: LARP_GPU_DETILE_ASYNC_COMPUTE (async COMPUTE queue default-ON when gpu_detile runs; =0 inline DIRECT fallback)"
        );
        on
    })
}

/// Stage 0 counters for GPU detile submissions (incl. async `COMPUTE` ring,
/// bounds safety guard, VRAM headroom fallback, and scratch pool efficiency).
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AsyncDetileStats {
    pub gpu_detile_batches: u64,
    pub gpu_detile_async_batches: u64,
    pub gpu_detile_async_dispatches: u64,
    pub gpu_detile_async_fallbacks: u64,
    pub bounds_rejected: u64,
    pub vram_pressure_fallbacks: u64,
    pub scratch_pool_hits: u64,
    pub scratch_pool_misses: u64,
    pub scratch_pool_evicts: u64,
}

#[cfg(test)]
#[inline]
pub fn async_stats() -> AsyncDetileStats {
    AsyncDetileStats {
        gpu_detile_batches: DETILE_BATCHES.load(Relaxed),
        gpu_detile_async_batches: ASYNC_BATCHES.load(Relaxed),
        gpu_detile_async_dispatches: ASYNC_DISPATCHES.load(Relaxed),
        gpu_detile_async_fallbacks: ASYNC_FALLBACKS.load(Relaxed),
        bounds_rejected: BOUNDS_REJECTED.load(Relaxed),
        vram_pressure_fallbacks: VRAM_PRESSURE_FALLBACKS.load(Relaxed),
        scratch_pool_hits: SCRATCH_POOL_HITS.load(Relaxed),
        scratch_pool_misses: SCRATCH_POOL_MISSES.load(Relaxed),
        scratch_pool_evicts: SCRATCH_POOL_EVICTS.load(Relaxed),
    }
}

fn log_async_stats(batches: u64, dispatches: u64, fallbacks: u64, force_log: bool) {
    let total = DETILE_BATCHES.load(Relaxed);
    let last = ASYNC_LAST_LOG.load(Relaxed);
    if total == 1
        || batches == 1
        || batches.saturating_sub(last) >= 64
        || force_log
    {
        if force_log
            || ASYNC_LAST_LOG
                .compare_exchange(last, batches, Relaxed, Relaxed)
                .is_ok()
        {
            tracing::info!(
                "gpu_detile: gpu_detile_batches={} gpu_detile_async_batches={} gpu_detile_async_dispatches={} gpu_detile_async_fallbacks={} bounds_rejected={} vram_pressure_fallbacks={} scratch_hits={} scratch_misses={} scratch_evicts={} scratch_evict_mib={} scratch_max_alloc_kib={} scratch_max_evict_kib={}",
                total,
                batches,
                dispatches,
                fallbacks,
                BOUNDS_REJECTED.load(Relaxed),
                VRAM_PRESSURE_FALLBACKS.load(Relaxed),
                SCRATCH_POOL_HITS.load(Relaxed),
                SCRATCH_POOL_MISSES.load(Relaxed),
                SCRATCH_POOL_EVICTS.load(Relaxed),
                SCRATCH_POOL_EVICT_BYTES.load(Relaxed) >> 20,
                SCRATCH_POOL_MAX_ALLOC_BYTES.load(Relaxed) >> 10,
                SCRATCH_POOL_MAX_EVICT_BYTES.load(Relaxed) >> 10,
            );
        }
    }
}

#[inline]
fn note_vram_pressure_fallback() {
    let vf = VRAM_PRESSURE_FALLBACKS.fetch_add(1, Relaxed) + 1;
    let last = ASYNC_LAST_VF_LOG.load(Relaxed);
    if (vf == 1 || vf.saturating_sub(last) >= 4096)
        && ASYNC_LAST_VF_LOG
            .compare_exchange(last, vf, Relaxed, Relaxed)
            .is_ok()
    {
        log_async_stats(
            ASYNC_BATCHES.load(Relaxed),
            ASYNC_DISPATCHES.load(Relaxed),
            ASYNC_FALLBACKS.load(Relaxed),
            true,
        );
    }
}

#[inline]
pub(crate) fn note_async_fallback() {
    let fb = ASYNC_FALLBACKS.fetch_add(1, Relaxed) + 1;
    log_async_stats(
        ASYNC_BATCHES.load(Relaxed),
        ASYNC_DISPATCHES.load(Relaxed),
        fb,
        fb == 1,
    );
}

/// One resource-state transition planned for a `D3D12_COMMAND_LIST_TYPE_COMPUTE` list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AsyncBarrierStep {
    pub(crate) before: D3D12_RESOURCE_STATES,
    pub(crate) after: D3D12_RESOURCE_STATES,
}

/// Returns `true` strictly for buffer states legal on a `COMPUTE` command list
/// (`COMMON`, `UNORDERED_ACCESS`, `NON_PIXEL_SHADER_RESOURCE`).
#[inline]
pub(crate) fn is_compute_legal_state(state: D3D12_RESOURCE_STATES) -> bool {
    let disallowed = D3D12_RESOURCE_STATE_COPY_SOURCE.0
        | D3D12_RESOURCE_STATE_COPY_DEST.0
        | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0
        | D3D12_RESOURCE_STATE_RENDER_TARGET.0
        | D3D12_RESOURCE_STATE_DEPTH_WRITE.0
        | D3D12_RESOURCE_STATE_DEPTH_READ.0
        | D3D12_RESOURCE_STATE_INDEX_BUFFER.0
        | D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER.0;
    (state.0 & disallowed) == 0
        && (state == D3D12_RESOURCE_STATE_COMMON
            || state == D3D12_RESOURCE_STATE_UNORDERED_ACCESS
            || state == D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)
}

/// Barrier plan emitted after detile dispatches on the dedicated `COMPUTE` list.
/// Releases `scratch` from `UNORDERED_ACCESS -> COMMON` so `DIRECT`/`COPY` can
/// wait on the signaled fence and implicitly promote `COMMON -> COPY_SOURCE`.
#[inline]
pub(crate) fn compute_scratch_barrier_plan() -> [AsyncBarrierStep; 1] {
    [AsyncBarrierStep {
        before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        after: D3D12_RESOURCE_STATE_COMMON,
    }]
}

struct AsyncSlot {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: Option<ID3D12Fence>,
    fence_value: u64,
    event: HANDLE,
}

// SAFETY: D3D12 allocator/list/fence handles and manual-reset Win32 event are
// exclusively owned by the per-slot `Mutex<AsyncSlot>`.
unsafe impl Send for AsyncSlot {}

impl Drop for AsyncSlot {
    fn drop(&mut self) {
        if !self.event.is_invalid() {
            // SAFETY: valid Win32 event created in `AsyncSlot::new`.
            unsafe {
                let _ = CloseHandle(self.event);
            }
        }
    }
}

impl AsyncSlot {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        // SAFETY: creating a closed COMPUTE allocator + command list + fence event.
        unsafe {
            let allocator: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &allocator, None)?;
            list.Close()?;
            let event = CreateEventW(None, false, false, None)?;
            Ok(Self {
                allocator,
                list,
                fence: None,
                fence_value: 0,
                event,
            })
        }
    }
}

struct AsyncDetileRing {
    next_idx: AtomicUsize,
    slots: [Mutex<AsyncSlot>; ASYNC_RING_SLOTS],
}

impl AsyncDetileRing {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        let slots = [
            Mutex::new(AsyncSlot::new(device)?),
            Mutex::new(AsyncSlot::new(device)?),
            Mutex::new(AsyncSlot::new(device)?),
            Mutex::new(AsyncSlot::new(device)?),
        ];
        Ok(Self {
            next_idx: AtomicUsize::new(0),
            slots,
        })
    }
}

fn async_ring(device: &ID3D12Device) -> Option<&'static AsyncDetileRing> {
    static RING: OnceLock<Option<AsyncDetileRing>> = OnceLock::new();
    RING.get_or_init(|| match AsyncDetileRing::new(device) {
        Ok(ring) => {
            tracing::info!(
                slots = ASYNC_RING_SLOTS,
                "gpu_detile: async COMPUTE 4-slot command ring ready"
            );
            Some(ring)
        }
        Err(e) => {
            tracing::warn!(error = %e, "gpu_detile: async COMPUTE ring init failed; falling back to inline DIRECT");
            None
        }
    })
    .as_ref()
}

/// RDNA2 `AddrLib` non-XOR tiled-to-linear mapping exported for `gpu_decomp::main_blocks_detile`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AddrLibMap {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub first_slice: u32,
    pub elem_bytes: u32,
    pub bw_log2: u32,
    pub bh_log2: u32,
    pub bd_log2: u32,
    pub log2_align: u32,
    pub thick: u32,
    pub slice_size: u32,
    pub mip_offset: u32,
    pub pitch_blocks: u32,
    pub tail_x: u32,
    pub tail_y: u32,
    pub row_pitch: u32,
    pub depth_pitch: u32,
    pub pat_y_off: u32,
    pub pat_z_off: u32,
    pub tiled_block_count: u32,
}

/// Exports the RDNA2 `AddrLib` subresource coordinate mapping and packed `[pat_x, pat_y, pat_z]`
/// lookup table bytes for direct fusion into `gpu_decomp::main_blocks_detile`.
pub fn export_addrlib_map(
    layout: &Layout,
    mip: u32,
    slice: u32,
    row_pitch: u32,
    rows: u32,
) -> Option<(AddrLibMap, Vec<u8>)> {
    if !layout.addressable() || layout.desc.swizzle == Swizzle::LINEAR {
        return None;
    }
    let m = layout.mips.get(mip as usize)?;
    if m.width == 0 || m.height == 0 || m.depth == 0 {
        return None;
    }
    let elem = layout.desc.element_bytes;
    if !matches!(elem, 8 | 16) || row_pitch % elem != 0 {
        return None;
    }
    let [bw, bh, bd] = layout.block;
    if !bw.is_power_of_two() || !bh.is_power_of_two() || !bd.is_power_of_two() || !layout.alignment.is_power_of_two() {
        return None;
    }
    let pats = layout.patterns();
    if pats[0].len() != bw as usize || pats[1].len() != bh as usize || pats[2].len() != bd as usize {
        return None;
    }
    let first_slice = if layout.desc.dimension == Dimension::Tex3d {
        if slice != 0 {
            return None;
        }
        0
    } else {
        if slice >= layout.slices {
            return None;
        }
        slice
    };
    let (pat_y_off, pat_z_off, tiled_base) = pattern_header(layout);
    let mut pat_bytes = vec![0u8; tiled_base as usize];
    unsafe {
        std::ptr::copy_nonoverlapping(pats[0].as_ptr().cast::<u8>(), pat_bytes.as_mut_ptr(), pats[0].len() * 4);
        std::ptr::copy_nonoverlapping(
            pats[1].as_ptr().cast::<u8>(),
            pat_bytes.as_mut_ptr().add(pat_y_off as usize),
            pats[1].len() * 4,
        );
        std::ptr::copy_nonoverlapping(
            pats[2].as_ptr().cast::<u8>(),
            pat_bytes.as_mut_ptr().add(pat_z_off as usize),
            pats[2].len() * 4,
        );
    }
    let (tail_x, tail_y) = m.tail.map_or((0, 0), |t| (t.x, t.y));
    let depth_pitch = row_pitch.checked_mul(rows)?;
    let slice_size = u32::try_from(layout.slice_size).ok()?;
    let mip_offset = u32::try_from(m.offset).ok()?;
    let tiled_block_count = u32::try_from(layout.size / u64::from(elem)).ok()?;
    Some((
        AddrLibMap {
            width: m.width,
            height: m.height,
            depth: m.depth,
            first_slice,
            elem_bytes: elem,
            bw_log2: bw.trailing_zeros(),
            bh_log2: bh.trailing_zeros(),
            bd_log2: bd.trailing_zeros(),
            log2_align: layout.alignment.trailing_zeros(),
            thick: u32::from(layout.thick),
            slice_size,
            mip_offset,
            pitch_blocks: m.pitch / bw,
            tail_x,
            tail_y,
            row_pitch,
            depth_pitch,
            pat_y_off,
            pat_z_off,
            tiled_block_count,
        },
        pat_bytes,
    ))
}

struct Pipeline {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    batch_root: ID3D12RootSignature,
    batch_pso: ID3D12PipelineState,
}

// SAFETY: D3D12 root signatures and PSOs are immutable & thread-safe.
unsafe impl Send for Pipeline {}
unsafe impl Sync for Pipeline {}

const SOURCE: &str = r#"
ByteAddressBuffer Src : register(t0);
RWByteAddressBuffer Dst : register(u0);

cbuffer Params : register(b0) {
    uint width;
    uint height;
    uint depth;
    uint first_slice;
    uint elem_bytes;
    uint bw_log2;
    uint bh_log2;
    uint bd_log2;
    uint log2_align;
    uint thick;
    uint slice_size;
    uint mip_offset;
    uint pitch_blocks;
    uint tail_x;
    uint tail_y;
    uint row_pitch;
    uint depth_pitch;
    uint tiled_base;
    uint dst_base;
    uint pat_y_off;
    uint pat_z_off;
    uint src_limit;
    uint dst_limit;
};

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height || id.z >= depth) return;
    if (tiled_base > src_limit) return;

    uint z_idx = first_slice + id.z;
    uint slice = thick != 0u ? (z_idx >> bd_log2) : z_idx;
    uint inner = thick != 0u ? (z_idx & ((1u << bd_log2) - 1u)) : 0u;

    uint x_t = id.x + tail_x;
    uint y_t = id.y + tail_y;

    uint pat_x_off = (x_t & ((1u << bw_log2) - 1u)) << 2;
    uint pat_y_idx = pat_y_off + ((y_t & ((1u << bh_log2) - 1u)) << 2);
    uint pat_z_idx = pat_z_off + (inner << 2);
    if (pat_x_off + 4u > tiled_base || pat_y_idx + 4u > tiled_base || pat_z_idx + 4u > tiled_base) return;

    uint pat_x = Src.Load(pat_x_off);
    uint pat_y = Src.Load(pat_y_idx);
    uint pat_z = Src.Load(pat_z_idx);

    uint row_blocks = (y_t >> bh_log2) * pitch_blocks;
    uint row_off = (row_blocks << log2_align) + (pat_y | pat_z);
    uint col_off = ((x_t >> bw_log2) << log2_align) + pat_x;

    uint src_off = tiled_base + slice * slice_size + mip_offset + row_off + col_off;
    uint dst_off = dst_base + id.z * depth_pitch + id.y * row_pitch + id.x * elem_bytes;

    // Root SRV/UAV have zero hardware bounds checks: guard strictly before any load/store.
    if (src_off > src_limit || elem_bytes > src_limit - src_off) return;
    if (dst_off > dst_limit || elem_bytes > dst_limit - dst_off) return;

    if (elem_bytes == 16u) {
        Dst.Store4(dst_off, Src.Load4(src_off));
    } else if (elem_bytes == 8u) {
        Dst.Store2(dst_off, Src.Load2(src_off));
    } else if (elem_bytes == 4u) {
        Dst.Store(dst_off, Src.Load(src_off));
    }
}
"#;

const BATCH_SOURCE: &str = r#"
ByteAddressBuffer Src : register(t0);
RWByteAddressBuffer Dst : register(u0);

cbuffer BatchParams : register(b0) {
    uint jobs_base;
    uint job_count;
    uint src_limit;
    uint dst_limit;
};

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    if (job_count == 0u || jobs_base > src_limit || job_count > (src_limit - jobs_base) / 96u) return;

    uint g = gid.x;
    uint lo = 0u;
    uint hi = job_count;
    while (lo + 1u < hi) {
        uint mid = (lo + hi) >> 1;
        uint start_g = Src.Load(jobs_base + mid * 96u + 92u);
        if (g >= start_g) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    uint jb = jobs_base + lo * 96u;
    if (jb > src_limit || 96u > src_limit - jb) return;

    uint gx = Src.Load(jb + 84u);
    uint gy = Src.Load(jb + 88u);
    uint start_g = Src.Load(jb + 92u);
    if (g < start_g) return;
    uint gxy = gx * gy;
    if (gxy == 0u) return;
    uint local_g = g - start_g;
    uint gz_idx = local_g / gxy;
    uint rem = local_g - gz_idx * gxy;
    uint gy_idx = rem / gx;
    uint gx_idx = rem - gy_idx * gx;

    uint3 id = uint3(gx_idx * 8u + gtid.x, gy_idx * 8u + gtid.y, gz_idx);

    uint4 p0 = Src.Load4(jb + 0u);
    uint4 p1 = Src.Load4(jb + 16u);
    uint4 p2 = Src.Load4(jb + 32u);
    uint4 p3 = Src.Load4(jb + 48u);
    uint4 p4 = Src.Load4(jb + 64u);
    uint pat_z_off = Src.Load(jb + 80u);

    uint width = p0.x;
    uint height = p0.y;
    uint depth = p0.z;
    if (id.x >= width || id.y >= height || id.z >= depth) return;

    uint first_slice = p0.w;
    uint elem_bytes = p1.x;
    uint bw_log2 = p1.y;
    uint bh_log2 = p1.z;
    uint bd_log2 = p1.w;
    uint log2_align = p2.x;
    uint thick = p2.y;
    uint slice_size = p2.z;
    uint mip_offset = p2.w;
    uint pitch_blocks = p3.x;
    uint tail_x = p3.y;
    uint tail_y = p3.z;
    uint row_pitch = p3.w;
    uint depth_pitch = p4.x;
    uint tiled_base = p4.y;
    uint dst_base = p4.z;
    uint pat_y_off = p4.w;
    if (tiled_base > src_limit) return;

    uint z_idx = first_slice + id.z;
    uint slice = thick != 0u ? (z_idx >> bd_log2) : z_idx;
    uint inner = thick != 0u ? (z_idx & ((1u << bd_log2) - 1u)) : 0u;

    uint x_t = id.x + tail_x;
    uint y_t = id.y + tail_y;

    uint pat_x_off = (x_t & ((1u << bw_log2) - 1u)) << 2;
    uint pat_y_idx = pat_y_off + ((y_t & ((1u << bh_log2) - 1u)) << 2);
    uint pat_z_idx = pat_z_off + (inner << 2);
    if (pat_x_off + 4u > tiled_base || pat_y_idx + 4u > tiled_base || pat_z_idx + 4u > tiled_base) return;

    uint pat_x = Src.Load(pat_x_off);
    uint pat_y = Src.Load(pat_y_idx);
    uint pat_z = Src.Load(pat_z_idx);

    uint row_blocks = (y_t >> bh_log2) * pitch_blocks;
    uint row_off = (row_blocks << log2_align) + (pat_y | pat_z);
    uint col_off = ((x_t >> bw_log2) << log2_align) + pat_x;

    uint src_off = tiled_base + slice * slice_size + mip_offset + row_off + col_off;
    uint dst_off = dst_base + id.z * depth_pitch + id.y * row_pitch + id.x * elem_bytes;

    // Root SRV/UAV have zero hardware bounds checks: guard strictly before any load/store.
    if (src_off > src_limit || elem_bytes > src_limit - src_off) return;
    if (dst_off > dst_limit || elem_bytes > dst_limit - dst_off) return;

    if (elem_bytes == 16u) {
        Dst.Store4(dst_off, Src.Load4(src_off));
    } else if (elem_bytes == 8u) {
        Dst.Store2(dst_off, Src.Load2(src_off));
    } else if (elem_bytes == 4u) {
        Dst.Store(dst_off, Src.Load(src_off));
    }
}
"#;

fn compile_hlsl(source: &str, name: windows::core::PCSTR) -> windows::core::Result<ID3DBlob> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: static source bytes; out pointers owned by us.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            name,
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            D3DCOMPILE_OPTIMIZATION_LEVEL3,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: error blob bytes.
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                )
            };
            tracing::warn!("gpu_detile: shader compile failed: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    code.ok_or_else(windows::core::Error::empty)
}

fn compile_shader() -> windows::core::Result<ID3DBlob> {
    compile_hlsl(SOURCE, s!("gpu_detile"))
}

fn compile_batch_shader() -> windows::core::Result<ID3DBlob> {
    compile_hlsl(BATCH_SOURCE, s!("gpu_detile_batch"))
}

fn make_pipeline(device: &ID3D12Device) -> windows::core::Result<Pipeline> {
    let code = compile_shader()?;
    let batch_code = compile_batch_shader()?;
    let root = crate::host::root_signature_from_params(
        device,
        &[
            crate::host::root_param_constants(0, 23),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        ],
    )?;
    let batch_root = crate::host::root_signature_from_params(
        device,
        &[
            crate::host::root_param_constants(0, 4),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        ],
    )?;
    // SAFETY: valid compiled DXBC blobs and live root signatures.
    unsafe {
        let bytes = std::slice::from_raw_parts(
            code.GetBufferPointer().cast::<u8>(),
            code.GetBufferSize(),
        );
        let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            ..Default::default()
        })?;
        let batch_bytes = std::slice::from_raw_parts(
            batch_code.GetBufferPointer().cast::<u8>(),
            batch_code.GetBufferSize(),
        );
        let batch_pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&batch_root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: batch_bytes.as_ptr().cast(),
                BytecodeLength: batch_bytes.len(),
            },
            ..Default::default()
        })?;
        Ok(Pipeline { root, pso, batch_root, batch_pso })
    }
}

fn pipeline(device: &ID3D12Device) -> Option<&'static Pipeline> {
    static PIPE: OnceLock<Option<Pipeline>> = OnceLock::new();
    PIPE.get_or_init(|| match make_pipeline(device) {
        Ok(p) => Some(p),
        Err(e) => {
            tracing::warn!(error = %e, "gpu_detile: compute pipeline creation failed; falling back to CPU detile");
            None
        }
    })
    .as_ref()
}

/// Pure VRAM headroom floor aligned strictly at or below `over_budget_reclaim`'s
/// preemptive Tier 2 trim lines (`host.rs:4006`):
/// - `6..10 GiB` (8 GB cards): `12%` headroom (`88%` ceiling, below `90%` `target()` reset).
/// - `10..13 GiB` (12 GB cards): `10%` headroom (`90%` ceiling, matching `target()` trigger).
/// - `< 6 GiB` / `>= 13 GiB`: `budget / 16` clamped to `[256 MiB, 768 MiB]`.
#[inline]
fn min_vram_headroom_bytes(budget: u64) -> u64 {
    if budget >= (6 << 30) && budget < (10 << 30) {
        (budget / 100 * 12).max(256 << 20)
    } else if budget >= (10 << 30) && budget < (13 << 30) {
        (budget / 10).max(256 << 20)
    } else {
        MIN_VRAM_HEADROOM_BYTES.min((budget / 16).max(256 << 20))
    }
}

/// Usage threshold at or below which GPU detiling may resume after
/// `over_budget_reclaim` trims `SCRATCH_POOL` (matches/clears Tier 2 reset lines:
/// `88%` on `6..10 GiB`, `85%` on `10..13 GiB` `tier1_line`, else `budget - 768 MiB`).
#[inline]
fn reclaim_resume_bytes(budget: u64) -> u64 {
    if budget >= (6 << 30) && budget < (10 << 30) {
        budget / 100 * 88
    } else if budget >= (10 << 30) && budget < (13 << 30) {
        budget / 100 * 85
    } else {
        budget.saturating_sub(MIN_VRAM_HEADROOM_BYTES)
    }
}

/// Pure VRAM headroom gate: falls back cleanly to zero-VRAM CPU detile + `COPY_STREAM` DMA
/// before `over_budget_reclaim` (`host.rs:4056`) enters a `trim_scratch_pool(8 MiB)` <->
/// `CreateCommittedResource` ping-pong (`2.87..3.25 GiB` churn / `+1.8..3.8 ms` GPU on
/// `8 GB 4K`).
#[inline]
fn vram_headroom_allows(used: u64, budget: u64) -> bool {
    if budget == 0 {
        return true;
    }
    budget.saturating_sub(used) >= min_vram_headroom_bytes(budget)
}

#[inline]
fn vram_headroom_allows_with_reclaim(used: u64, budget: u64, trim_latched: bool) -> bool {
    if budget == 0 {
        return true;
    }
    if trim_latched {
        return used <= reclaim_resume_bytes(budget);
    }
    vram_headroom_allows(used, budget)
}

/// Whether `layout` and the batch sizes are eligible for GPU compute detiling.
pub(crate) fn eligible(
    layout: &Layout,
    total_dst: u64,
    src_len: usize,
    cpu: bool,
    hashes: bool,
) -> bool {
    let Some(threshold) = threshold_bytes() else {
        return false;
    };
    if cpu || hashes || total_dst < threshold || total_dst > MAX_OP_BYTES || src_len == 0 || src_len as u64 > MAX_OP_BYTES {
        return false;
    }
    if !layout.addressable() || layout.desc.swizzle == Swizzle::LINEAR {
        return false;
    }
    if !matches!(layout.desc.element_bytes, 4 | 8 | 16) {
        return false;
    }
    let [bw, bh, bd] = layout.block;
    if !bw.is_power_of_two() || !bh.is_power_of_two() || !bd.is_power_of_two() {
        return false;
    }
    if !layout.alignment.is_power_of_two() {
        return false;
    }
    let pats = layout.patterns();
    if pats[0].len() != bw as usize || pats[1].len() != bh as usize || pats[2].len() != bd as usize {
        return false;
    }
    if let Some(fig) = crate::cardmem::figures() {
        let latched = SCRATCH_TRIM_LATCHED.load(Relaxed);
        if !vram_headroom_allows_with_reclaim(fig.used, fig.budget, latched) {
            note_vram_pressure_fallback();
            return false;
        }
        if latched && fig.budget != 0 {
            SCRATCH_TRIM_LATCHED.store(false, Relaxed);
        }
    }
    let Some(host) = crate::host::host() else {
        return false;
    };
    if pipeline(&host.device).is_none() {
        return false;
    }
    // Pre-allocate a reusable staging buffer once on this background IO thread
    // so `Host::mips_send` never stalls the submit thread inside `CreateCommittedResource`.
    static PREWARMED: OnceLock<()> = OnceLock::new();
    PREWARMED.get_or_init(|| {
        let prewarm = scratch_alloc_bytes(2 * 1024 * 1024, host.adapter_memory());
        if let Some((buf, size, state)) = alloc_scratch(&host.device, prewarm) {
            return_scratch(buf, size, state, 0);
        }
    });
    true
}

/// Computes the byte header size (pattern tables + 16B alignment) and offsets
/// `[pat_y_off, pat_z_off, tiled_base]` for `layout`.
pub(crate) fn pattern_header(layout: &Layout) -> (u32, u32, u32) {
    let pats = layout.patterns();
    let pat_y_off = (pats[0].len() * 4) as u32;
    let pat_z_off = pat_y_off + (pats[1].len() * 4) as u32;
    let raw_end = pat_z_off + (pats[2].len() * 4) as u32;
    let tiled_base = raw_end.next_multiple_of(16);
    (pat_y_off, pat_z_off, tiled_base)
}

/// Writes `[pat_x, pat_y, pat_z, zero-pad, tiled_bytes]` into upload memory at `dst`
/// and flushes the writing core's WC store buffers so PCIe reads observe every byte.
///
/// # Safety
/// `dst` must point to at least `tiled_base as usize + tiled_bytes.len().next_multiple_of(4)`
/// writable bytes.
pub(crate) unsafe fn write_upload_pack(layout: &Layout, tiled_bytes: &[u8], dst: *mut u8) -> (u32, u32, u32) {
    let pats = layout.patterns();
    let (pat_y_off, pat_z_off, tiled_base) = pattern_header(layout);
    unsafe {
        std::ptr::copy_nonoverlapping(pats[0].as_ptr().cast::<u8>(), dst, pats[0].len() * 4);
        std::ptr::copy_nonoverlapping(pats[1].as_ptr().cast::<u8>(), dst.add(pat_y_off as usize), pats[1].len() * 4);
        std::ptr::copy_nonoverlapping(pats[2].as_ptr().cast::<u8>(), dst.add(pat_z_off as usize), pats[2].len() * 4);
        let pad_start = pat_z_off as usize + pats[2].len() * 4;
        if pad_start < tiled_base as usize {
            std::ptr::write_bytes(dst.add(pad_start), 0, tiled_base as usize - pad_start);
        }
        std::ptr::copy_nonoverlapping(tiled_bytes.as_ptr(), dst.add(tiled_base as usize), tiled_bytes.len());
        let rem = tiled_bytes.len() % 4;
        if rem != 0 {
            std::ptr::write_bytes(dst.add(tiled_base as usize + tiled_bytes.len()), 0, 4 - rem);
        }
    }
    flush_wc_fence();
    (pat_y_off, pat_z_off, tiled_base)
}

/// Computes `(total_pack_bytes, optional_batch_table)` for `write_batch_jobs`.
/// When `jobs.len() > 1` and total 1D groups fit in `<= 65535`, appends a 16-byte-aligned
/// packed `JobDesc` table (`jobs.len() * 96` bytes) so `record_dispatches` executes the
/// entire multi-subresource texture in ONE compute `Dispatch(total_groups, 1, 1)`.
pub(crate) fn pack_layout_for_jobs(tiled_base: u32, tiled_len: usize, jobs: &[Job]) -> (u64, Option<(u32, u32)>) {
    let data_end = u64::from(tiled_base) + tiled_len.next_multiple_of(4) as u64;
    if jobs.len() <= 1 {
        return (data_end, None);
    }
    let mut total_groups: u64 = 0;
    for j in jobs {
        let g = u64::from(j.groups[0]) * u64::from(j.groups[1]) * u64::from(j.groups[2]);
        total_groups = total_groups.saturating_add(g);
    }
    let jobs_off = data_end.next_multiple_of(16);
    if total_groups == 0 || total_groups > 65535 || u32::try_from(jobs_off).is_err() {
        return (data_end, None);
    }
    let table_bytes = (jobs.len() * BATCH_JOB_BYTES) as u64;
    (jobs_off + table_bytes, Some((jobs_off as u32, total_groups as u32)))
}

/// Writes the packed `BATCH_JOB_WORDS` table for `jobs` at `dst.add(jobs_base)`
/// and flushes the writing core's WC store buffers.
///
/// # Safety
/// `dst.add(jobs_base)` must have at least `jobs.len() * BATCH_JOB_BYTES` writable bytes.
pub(crate) unsafe fn write_batch_jobs(jobs: &[Job], dst: *mut u8, jobs_base: u32) {
    let mut cursor = jobs_base as usize;
    let mut group_start = 0u32;
    for j in jobs {
        let mut rec = [0u32; BATCH_JOB_WORDS];
        rec[..21].copy_from_slice(&j.params);
        rec[21] = j.groups[0];
        rec[22] = j.groups[1];
        rec[23] = group_start;
        // SAFETY: caller sized buffer via `pack_layout_for_jobs`.
        unsafe {
            std::ptr::copy_nonoverlapping(rec.as_ptr().cast::<u8>(), dst.add(cursor), BATCH_JOB_BYTES);
        }
        cursor += BATCH_JOB_BYTES;
        group_start += j.groups[0] * j.groups[1] * j.groups[2];
    }
    flush_wc_fence();
}

#[inline]
fn reject_bounds() -> Option<Job> {
    BOUNDS_REJECTED.fetch_add(1, Relaxed);
    None
}

/// Builds a compute dispatch [`Job`] for one subresource `(mip, slice)` of `layout`.
/// Strictly validates every layout, footprint, alignment, and worst-case source/destination
/// byte bound before emitting a job (returns `None` so caller falls back cleanly to CPU detile).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_job(
    layout: &Layout,
    mip: u32,
    slice: u32,
    src_len: usize,
    footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    rows: u32,
    pat_y_off: u32,
    pat_z_off: u32,
    tiled_base: u32,
) -> Option<Job> {
    if !layout.addressable() || layout.desc.swizzle == Swizzle::LINEAR {
        return reject_bounds();
    }
    let elem = layout.desc.element_bytes;
    if !matches!(elem, 4 | 8 | 16) {
        return reject_bounds();
    }
    let m = layout.mips.get(mip as usize)?;
    if m.width == 0 || m.height == 0 || m.depth == 0 {
        return reject_bounds();
    }
    let first_slice = if layout.desc.dimension == Dimension::Tex3d {
        if slice != 0 {
            return reject_bounds();
        }
        0
    } else {
        if slice >= layout.slices {
            return reject_bounds();
        }
        slice
    };
    let [bw, bh, bd] = layout.block;
    if !bw.is_power_of_two()
        || !bh.is_power_of_two()
        || !bd.is_power_of_two()
        || !layout.alignment.is_power_of_two()
    {
        return reject_bounds();
    }
    let pats = layout.patterns();
    if pats[0].len() != bw as usize || pats[1].len() != bh as usize || pats[2].len() != bd as usize {
        return reject_bounds();
    }
    if (src_len as u64) < layout.bytes_from(mip) {
        return reject_bounds();
    }
    let row_bytes = m.width.checked_mul(elem)?;
    let row_pitch = footprint.Footprint.RowPitch;
    if row_pitch < row_bytes
        || rows < m.height
        || footprint.Footprint.Depth < m.depth
        || row_pitch % elem != 0
        || tiled_base % 16 != 0
    {
        return reject_bounds();
    }
    let depth_pitch = row_pitch.checked_mul(rows)?;
    let dst_base = u32::try_from(footprint.Offset).ok()?;
    if dst_base % elem != 0 {
        return reject_bounds();
    }
    let slice_size = u32::try_from(layout.slice_size).ok()?;
    let mip_offset = u32::try_from(m.offset).ok()?;
    if slice_size % 4 != 0 || mip_offset % 4 != 0 {
        return reject_bounds();
    }
    let (tail_x, tail_y) = match m.tail {
        Some(t) => {
            if t.x.checked_add(m.width).is_none_or(|e| e > bw)
                || t.y.checked_add(m.height).is_none_or(|e| e > bh)
            {
                return reject_bounds();
            }
            (t.x, t.y)
        }
        None => {
            if m.pitch % bw != 0 || m.width > m.pitch {
                return reject_bounds();
            }
            (0, 0)
        }
    };
    let pitch_blocks = m.pitch / bw;
    let bw_log2 = bw.trailing_zeros();
    let bh_log2 = bh.trailing_zeros();
    let bd_log2 = bd.trailing_zeros();
    let log2_align = layout.alignment.trailing_zeros();

    // Verify pattern table header offsets fit inside `tiled_base`.
    let px_end = (pats[0].len() as u32).checked_mul(4)?;
    let py_end = pat_y_off.checked_add((pats[1].len() as u32).checked_mul(4)?)?;
    let pz_end = pat_z_off.checked_add((pats[2].len() as u32).checked_mul(4)?)?;
    if px_end > tiled_base || py_end > tiled_base || pz_end > tiled_base {
        return reject_bounds();
    }

    // Exact worst-case source byte end across all `(x, y, z)` in this job.
    let max_z_idx = first_slice.checked_add(m.depth - 1)?;
    let max_slice = if layout.thick { max_z_idx >> bd_log2 } else { max_z_idx };
    if max_slice >= layout.slices {
        return reject_bounds();
    }
    let max_x_t = (m.width - 1).checked_add(tail_x)?;
    let max_y_t = (m.height - 1).checked_add(tail_y)?;
    let max_row_blocks = u64::from(max_y_t >> bh_log2).checked_mul(u64::from(pitch_blocks))?;
    let max_col_blocks = u64::from(max_x_t >> bw_log2);
    let max_block_off = max_row_blocks
        .checked_add(max_col_blocks)?
        .checked_shl(log2_align)?;
    let max_pat_x = if m.width >= bw {
        pats[0].iter().copied().max().unwrap_or(0)
    } else {
        (0..m.width)
            .map(|x| pats[0][((x + tail_x) & (bw - 1)) as usize])
            .max()
            .unwrap_or(0)
    };
    let max_pat_y = if m.height >= bh {
        pats[1].iter().copied().max().unwrap_or(0)
    } else {
        (0..m.height)
            .map(|y| pats[1][((y + tail_y) & (bh - 1)) as usize])
            .max()
            .unwrap_or(0)
    };
    let max_pat_z = if layout.thick {
        if m.depth >= bd {
            pats[2].iter().copied().max().unwrap_or(0)
        } else {
            (0..m.depth)
                .map(|z| pats[2][((first_slice + z) & (bd - 1)) as usize])
                .max()
                .unwrap_or(0)
        }
    } else {
        pats[2][0]
    };
    // `pat_y` and `pat_z` occupy disjoint bitfields, so `(max_pat_y | max_pat_z)` upper-bounds `pat_y | pat_z`.
    let max_intra = u64::from(max_pat_x).checked_add(u64::from(max_pat_y | max_pat_z))?;
    let max_src_rel = u64::from(max_slice)
        .checked_mul(u64::from(slice_size))?
        .checked_add(u64::from(mip_offset))?
        .checked_add(max_block_off)?
        .checked_add(max_intra)?;
    let max_src_rel_end = max_src_rel.checked_add(u64::from(elem))?;
    let max_src_abs_end = u64::from(tiled_base).checked_add(max_src_rel_end)?;
    if max_src_rel_end > src_len as u64 || max_src_abs_end > u64::from(u32::MAX) {
        return reject_bounds();
    }

    // Exact worst-case destination byte end inside `scratch` slice (`<= u32::MAX`).
    let max_dst_end = u64::from(dst_base)
        .checked_add(u64::from(m.depth - 1).checked_mul(u64::from(depth_pitch))?)?
        .checked_add(u64::from(m.height - 1).checked_mul(u64::from(row_pitch))?)?
        .checked_add(u64::from(row_bytes))?;
    if max_dst_end > u64::from(u32::MAX) {
        return reject_bounds();
    }

    let params = [
        m.width,
        m.height,
        m.depth,
        first_slice,
        elem,
        bw_log2,
        bh_log2,
        bd_log2,
        log2_align,
        u32::from(layout.thick),
        slice_size,
        mip_offset,
        pitch_blocks,
        tail_x,
        tail_y,
        row_pitch,
        depth_pitch,
        tiled_base,
        dst_base,
        pat_y_off,
        pat_z_off,
    ];
    let groups = [m.width.div_ceil(8), m.height.div_ceil(8), m.depth];
    if groups[0] > 65535 || groups[1] > 65535 || groups[2] > 65535 {
        return reject_bounds();
    }
    Some(Job { params, groups })
}

struct ScratchEntry<T = ID3D12Resource> {
    ready_after: u64,
    compute_ready_after: u64,
    size: u64,
    buffer: T,
}

/// Size-classed, eviction-aware staging pool core (pure & unit-testable without a GPU).
struct ScratchPoolCore<T> {
    entries: Vec<ScratchEntry<T>>,
}

impl<T> ScratchPoolCore<T> {
    const fn new() -> Self {
        Self { entries: Vec::new() }
    }

    fn take(&mut self, want: u64, completed_submission: u64, completed_compute: u64) -> Option<(T, u64)> {
        let mut best: Option<usize> = None;
        for (i, e) in self.entries.iter().enumerate() {
            if e.ready_after <= completed_submission
                && e.compute_ready_after <= completed_compute
                && e.size >= want
                && best.is_none_or(|b| e.size < self.entries[b].size)
            {
                best = Some(i);
            }
        }
        best.map(|i| {
            let e = self.entries.swap_remove(i);
            (e.buffer, e.size)
        })
    }

    /// Inserts `(buffer, size)` into the pool up to `(budget, max_entries)`, evicting
    /// smallest entries first so small buffers never poison the pool against larger ones.
    /// Returns evicted `(buffer, size)` items to reap outside the pool lock.
    fn put(
        &mut self,
        buffer: T,
        size: u64,
        ready_after: u64,
        compute_ready_after: u64,
        budget: u64,
        max_cached_slab: u64,
        max_entries: usize,
    ) -> Vec<(T, u64)> {
        let mut evicted = Vec::new();
        // Cap cached slabs at `max_cached_slab` (`scratch_pack_budget_bytes`) so a rare
        // oversized boot/urgent burst (e.g. 64–88 MiB) never evicts the warm multi-slab pool
        // or occupies 50–100% of `SCRATCH_POOL` while in-flight, starving concurrent drains.
        if size > max_cached_slab || max_entries == 0 {
            evicted.push((buffer, size));
            return evicted;
        }
        let mut total: u64 = self.entries.iter().map(|e| e.size).sum();
        while !self.entries.is_empty()
            && (self.entries.len() >= max_entries || total.saturating_add(size) > budget)
        {
            // Evict the smallest pooled buffer first (ties: oldest `ready_after`).
            let victim = (0..self.entries.len())
                .min_by_key(|&i| (self.entries[i].size, self.entries[i].ready_after))
                .unwrap();
            let e = self.entries.swap_remove(victim);
            total = total.saturating_sub(e.size);
            evicted.push((e.buffer, e.size));
        }
        if total.saturating_add(size) <= budget && self.entries.len() < max_entries {
            self.entries.push(ScratchEntry {
                ready_after,
                compute_ready_after,
                size,
                buffer,
            });
        } else {
            evicted.push((buffer, size));
        }
        evicted
    }

    /// Evicts completed idle staging buffers (largest first) until retained bytes
    /// are at or below `keep_bytes`, preserving any buffer still referenced by
    /// in-flight graphics or async compute work.
    fn trim_idle(
        &mut self,
        keep_bytes: u64,
        completed_submission: u64,
        completed_compute: u64,
    ) -> Vec<(T, u64)> {
        let mut total: u64 = self.entries.iter().map(|e| e.size).sum();
        let mut evicted = Vec::new();
        while total > keep_bytes {
            let victim = (0..self.entries.len())
                .filter(|&i| {
                    let e = &self.entries[i];
                    e.ready_after <= completed_submission && e.compute_ready_after <= completed_compute
                })
                .max_by_key(|&i| (self.entries[i].size, std::cmp::Reverse(self.entries[i].ready_after)));
            let Some(i) = victim else {
                break;
            };
            let e = self.entries.swap_remove(i);
            total = total.saturating_sub(e.size);
            evicted.push((e.buffer, e.size));
        }
        evicted
    }
}

// SAFETY: D3D12 resources are free-threaded; entries are guarded by `SCRATCH_POOL`.
unsafe impl Send for ScratchEntry<ID3D12Resource> {}

static SCRATCH_POOL: Mutex<ScratchPoolCore<ID3D12Resource>> = Mutex::new(ScratchPoolCore::new());
/// Per-resource async `COMPUTE` fence values tracked between `submit_async_compute`
/// and `return_scratch` so a failed `queue_wait` never recycles an in-flight buffer.
static SCRATCH_COMPUTE_FENCES: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());

fn record_scratch_compute_fence(scratch: &ID3D12Resource, fence_val: u64) {
    let key = scratch.as_raw() as usize;
    let mut map = SCRATCH_COMPUTE_FENCES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = map.iter_mut().find(|(k, _)| *k == key) {
        entry.1 = entry.1.max(fence_val);
    } else {
        map.push((key, fence_val));
    }
}

fn take_scratch_compute_fence(scratch: &ID3D12Resource) -> u64 {
    let key = scratch.as_raw() as usize;
    let mut map = SCRATCH_COMPUTE_FENCES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(pos) = map.iter().position(|(k, _)| *k == key) {
        map.swap_remove(pos).1
    } else {
        0
    }
}

/// Power-of-two size class rounding (`256 KiB ..= 64 MiB`) so consecutive batches
/// coalesce onto a small set of reusable staging slabs instead of thrashing allocations.
#[inline]
fn scratch_size_class(min_bytes: u64) -> u64 {
    if min_bytes <= 256 * 1024 {
        256 * 1024
    } else if min_bytes <= MAX_OP_BYTES {
        min_bytes.next_power_of_two()
    } else {
        min_bytes.next_multiple_of(4 * 1024 * 1024)
    }
}

/// Right-sizes scratch allocations by VRAM tier: avoids forcing an `8 MiB` floor
/// per in-flight batch on `< 20 GiB` GPUs while keeping the `8 MiB` pool slab on `>= 20 GiB`.
#[inline]
fn scratch_alloc_bytes(want: u64, adapter_vram: u64) -> u64 {
    let classed = scratch_size_class(want);
    if adapter_vram >= HIGH_VRAM_POOL_THRESHOLD {
        classed.max(8 * 1024 * 1024)
    } else {
        classed
    }
}

fn alloc_scratch(device: &ID3D12Device, want: u64) -> Option<(ID3D12Resource, u64, D3D12_RESOURCE_STATES)> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: want,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: plain committed DEFAULT UAV buffer creation.
    let res = unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut out,
        )
    };
    if let Err(e) = res {
        tracing::warn!(error = %e, bytes = want, "gpu_detile: failed to allocate staging buffer");
        return None;
    }
    let buf = out?;
    crate::hostmem::committed(crate::hostmem::Pool::Streamed, &heap, &buf);
    crate::host::name(&buf, || format!("gpu_detile scratch ({} KiB)", want / 1024));
    Some((buf, want, D3D12_RESOURCE_STATE_COMMON))
}

/// Leases (or allocates) a `DEFAULT` UAV staging buffer of at least `min_bytes`.
/// Returns `(buffer, allocated_size, current_state)`.
pub(crate) fn take_scratch(
    device: &ID3D12Device,
    min_bytes: u64,
    completed_submission: u64,
) -> Option<(ID3D12Resource, u64, D3D12_RESOURCE_STATES)> {
    let want = min_bytes.next_multiple_of(64 * 1024).max(256 * 1024);
    let completed_compute = crate::gpu_decomp::shared_compute_completed_value();
    {
        let mut pool = SCRATCH_POOL.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((buf, size)) = pool.take(want, completed_submission, completed_compute) {
            SCRATCH_POOL_HITS.fetch_add(1, Relaxed);
            // D3D12 buffers automatically decay back to `COMMON` when their prior
            // submission finishes (`ready_after <= completed_submission` and
            // `compute_ready_after <= completed_compute`).
            return Some((buf, size, D3D12_RESOURCE_STATE_COMMON));
        }
    }
    SCRATCH_POOL_MISSES.fetch_add(1, Relaxed);
    let vram = crate::host::host().map_or(0, |h| h.adapter_memory());
    let alloc_bytes = scratch_alloc_bytes(want, vram);
    SCRATCH_POOL_MAX_ALLOC_BYTES.fetch_max(alloc_bytes, Relaxed);
    alloc_scratch(device, alloc_bytes)
}

/// Returns a staging buffer to the pool after submission `submission` finishes.
pub(crate) fn return_scratch(buffer: ID3D12Resource, size: u64, _state: D3D12_RESOURCE_STATES, submission: u64) {
    let vram = crate::host::host().map_or(0, |h| h.adapter_memory());
    let budget = pool_budget_bytes_for(vram);
    let max_cached_slab = scratch_pack_budget_bytes_for(vram);
    let compute_ready_after = take_scratch_compute_fence(&buffer);
    let evicted = {
        let mut pool = SCRATCH_POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.put(buffer, size, submission, compute_ready_after, budget, max_cached_slab, MAX_POOL_ENTRIES)
    };
    if !evicted.is_empty() {
        SCRATCH_POOL_EVICTS.fetch_add(evicted.len() as u64, Relaxed);
        for (buf, sz) in evicted {
            SCRATCH_POOL_EVICT_BYTES.fetch_add(sz, Relaxed);
            SCRATCH_POOL_MAX_EVICT_BYTES.fetch_max(sz, Relaxed);
            crate::host::reap_now(usize::try_from(sz).unwrap_or(usize::MAX), buf);
        }
    }
}

/// Trims completed idle GPU-detile scratch buffers down to `keep_bytes` (largest
/// first) for VRAM pressure reclamation. Returns the total bytes released.
pub(crate) fn trim_scratch_pool(keep_bytes: u64) -> u64 {
    // Latch pressure pause so `eligible()` stays on zero-VRAM CPU detile until usage
    // falls back to `reclaim_resume_bytes(budget)`, avoiding a reclaim <-> alloc ping-pong.
    SCRATCH_TRIM_LATCHED.store(true, Relaxed);
    let completed_submission = crate::host::finished();
    let completed_compute = crate::gpu_decomp::shared_compute_completed_value();
    let evicted = {
        let mut pool = SCRATCH_POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.trim_idle(keep_bytes, completed_submission, completed_compute)
    };
    let mut freed = 0u64;
    if !evicted.is_empty() {
        SCRATCH_POOL_EVICTS.fetch_add(evicted.len() as u64, Relaxed);
        for (buf, sz) in evicted {
            freed = freed.saturating_add(sz);
            SCRATCH_POOL_EVICT_BYTES.fetch_add(sz, Relaxed);
            SCRATCH_POOL_MAX_EVICT_BYTES.fetch_max(sz, Relaxed);
            crate::host::reap_now(usize::try_from(sz).unwrap_or(usize::MAX), buf);
        }
    }
    freed
}

/// Encodes compute dispatches for `batches` into `list`, returning `(offsets, dispatch_count)`.
///
/// # Safety
/// `list` must be an open `DIRECT` or `COMPUTE` command list; all batch upload buffers
/// and `scratch` must remain alive until the submission completes.
unsafe fn record_batch_dispatches(
    pipe: &Pipeline,
    list: &ID3D12GraphicsCommandList,
    scratch: &ID3D12Resource,
    batches: &[&Batch],
) -> (Vec<u64>, u64) {
    let mut offsets = Vec::with_capacity(batches.len());
    let mut cur = 0u64;
    for b in batches {
        cur = cur.next_multiple_of(SCRATCH_ALIGN);
        offsets.push(cur);
        cur += b.dst_total;
    }
    let mut dispatch_count = 0u64;
    unsafe {
        let scratch_gpu = scratch.GetGPUVirtualAddress();
        let scratch_cap = scratch.GetDesc().Width;
        // Track which compute PSO is bound (`0` = none, `1` = single-job, `2` = batched)
        // so consecutive batches share PSO + root signature state without redundant binds.
        let use_fused = fused_detile_enabled();
        let t_rec = std::time::Instant::now();
        let mut fused_jobs = 0u64;
        let mut fused_blocks = 0u64;
        let mut fallback_jobs = 0u64;
        let mut bound_mode = 0u8;
        for (batch, &slice_base) in batches.iter().zip(&offsets) {
            let src_avail = batch.src_buffer.capacity_bytes().saturating_sub(batch.src_offset);
            let dst_avail = batch.dst_total.min(scratch_cap.saturating_sub(slice_base));
            if src_avail == 0 || dst_avail == 0 {
                continue;
            }
            let src_limit = u32::try_from(src_avail).unwrap_or(u32::MAX);
            let dst_limit = u32::try_from(dst_avail).unwrap_or(u32::MAX);
            let src_gpu = batch.src_buffer.resource().GetGPUVirtualAddress() + batch.src_offset;
            if use_fused && let Some((jobs_base, total_groups)) = batch.batch_table {
                if bound_mode != 2 {
                    list.SetComputeRootSignature(&pipe.batch_root);
                    list.SetPipelineState(&pipe.batch_pso);
                    bound_mode = 2;
                }
                let constants = [jobs_base, batch.jobs.len() as u32, src_limit, dst_limit];
                list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                list.SetComputeRootShaderResourceView(1, src_gpu);
                list.SetComputeRootUnorderedAccessView(2, scratch_gpu + slice_base);
                list.Dispatch(total_groups, 1, 1);
                fused_jobs += 1;
                dispatch_count += 1;
                for job in &batch.jobs {
                    fused_blocks += u64::from(job.params[0]) * u64::from(job.params[1]) * u64::from(job.params[2]);
                }
            } else {
                if bound_mode != 1 {
                    list.SetComputeRootSignature(&pipe.root);
                    list.SetPipelineState(&pipe.pso);
                    bound_mode = 1;
                }
                list.SetComputeRootShaderResourceView(1, src_gpu);
                list.SetComputeRootUnorderedAccessView(2, scratch_gpu + slice_base);
                let mut constants = [0u32; 23];
                constants[21] = src_limit;
                constants[22] = dst_limit;
                for job in &batch.jobs {
                    constants[..21].copy_from_slice(&job.params);
                    list.SetComputeRoot32BitConstants(0, 23, constants.as_ptr().cast(), 0);
                    list.Dispatch(job.groups[0], job.groups[1], job.groups[2]);
                    fallback_jobs += 1;
                    dispatch_count += 1;
                }
            }
        }
        if fused_jobs > 0 || fallback_jobs > 0 {
            record_fused_telemetry(
                fused_jobs,
                fused_blocks,
                t_rec.elapsed().as_micros() as u64,
                fallback_jobs,
            );
        }
    }
    (offsets, dispatch_count)
}

/// Submits all GPU detile compute dispatches for `batches` on the shared dedicated
/// `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue (reusing `gpu_decomp`'s queue + monotonic
/// fence with a bounded 4-slot allocator/list ring).
///
/// Emits strictly `COMPUTE`-legal barriers (`UNORDERED_ACCESS -> COMMON` via
/// [`compute_scratch_barrier_plan`]) and returns `(slice_offsets, fence, value)` so
/// the caller issues `queue_wait(target_queue, &fence, value)` before `CopyTextureRegion`
/// implicitly promotes `COMMON -> COPY_SOURCE`.
///
/// Returns `None` when `LARP_GPU_DETILE_ASYNC_COMPUTE=0`, under `NullExec v2`
/// (silent skip so `NullExec` never touches the hardware `COMPUTE` queue or
/// hits `gpu_decomp::SharedComputeQueue::submit_command_list`'s raw `Signal`),
/// or if compute queue/ring init or submission fails (increments
/// `gpu_detile_async_fallbacks`, caller falls back to inline [`record_dispatches`]).
///
/// # Safety
/// All `batch.src_buffer`s and `scratch` must remain alive until the consuming
/// `DIRECT`/`COPY` submission (gated by the returned fence value) completes.
pub(crate) unsafe fn submit_async_compute(
    device: &ID3D12Device,
    scratch: &ID3D12Resource,
    _scratch_state: D3D12_RESOURCE_STATES,
    batches: &[&Batch],
) -> Option<(Vec<u64>, ID3D12Fence, u64)> {
    if batches.is_empty() || !async_compute_enabled() || crate::draw::is_null_exec() {
        return None;
    }
    // Ensure the shared COMPUTE queue exists before allocating/resetting a ring slot.
    if crate::gpu_decomp::shared_compute_queue(device).is_none() {
        note_async_fallback();
        return None;
    }
    let pipe = pipeline(device)?;
    let Some(ring) = async_ring(device) else {
        note_async_fallback();
        return None;
    };
    let slot_idx = ring.next_idx.fetch_add(1, Relaxed) % ASYNC_RING_SLOTS;
    let mut slot = ring.slots[slot_idx].lock().unwrap_or_else(|e| e.into_inner());
    if let Some(prev_fence) = slot.fence.as_ref()
        && slot.fence_value > 0
        && crate::gpu_decomp::wait_compute_fence(device, prev_fence, slot.event, slot.fence_value).is_err()
    {
        note_async_fallback();
        return None;
    }
    let recorded = unsafe {
        if slot.allocator.Reset().is_err() || slot.list.Reset(&slot.allocator, Some(&pipe.pso)).is_err() {
            note_async_fallback();
            return None;
        }
        // `scratch` begins in `COMMON` (decayed at previous queue boundary) and
        // implicitly promotes to `UNORDERED_ACCESS` on the shader's first UAV write.
        let (offsets, dispatch_count) = record_batch_dispatches(pipe, &slot.list, scratch, batches);
        let plan = compute_scratch_barrier_plan();
        let mut barriers = [const { std::mem::MaybeUninit::<D3D12_RESOURCE_BARRIER>::uninit() }; 1];
        for (dst, step) in barriers.iter_mut().zip(&plan) {
            debug_assert!(is_compute_legal_state(step.before));
            debug_assert!(is_compute_legal_state(step.after));
            dst.write(crate::host::transition(scratch, step.before, step.after));
        }
        let barriers_slice =
            std::slice::from_raw_parts(barriers.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(), plan.len());
        slot.list.ResourceBarrier(barriers_slice);
        if slot.list.Close().is_err() {
            note_async_fallback();
            return None;
        }
        (offsets, dispatch_count)
    };
    // Flush write-combined upload buffers before submitting on the async COMPUTE queue.
    flush_wc_fence();
    crate::heapfeed::flush_wc();
    let Some((fence, val)) = crate::gpu_decomp::submit_shared_compute_list(device, &slot.list) else {
        note_async_fallback();
        return None;
    };
    record_scratch_compute_fence(scratch, val);
    slot.fence = Some(fence.clone());
    slot.fence_value = val;
    DETILE_BATCHES.fetch_add(1, Relaxed);
    let b = ASYNC_BATCHES.fetch_add(1, Relaxed) + 1;
    let d = ASYNC_DISPATCHES.fetch_add(recorded.1, Relaxed) + recorded.1;
    let fb = ASYNC_FALLBACKS.load(Relaxed);
    log_async_stats(b, d, fb, false);
    Some((recorded.0, fence, val))
}

/// Records all GPU detile compute dispatches for `batches` into `list`, writing into
/// disjoint `SCRATCH_ALIGN`-aligned slices of `scratch`, then transitions `scratch`
/// into `D3D12_RESOURCE_STATE_COPY_SOURCE`.
///
/// Returns the byte offset inside `scratch` assigned to each batch.
///
/// # Safety
/// `list` must be an open `DIRECT` or `COMPUTE` command list; all batch upload buffers
/// and `scratch` must remain alive until the submission completes.
pub(crate) unsafe fn record_dispatches(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    scratch: &ID3D12Resource,
    scratch_state: D3D12_RESOURCE_STATES,
    batches: &[&Batch],
) -> Option<Vec<u64>> {
    let pipe = pipeline(device)?;
    flush_wc_fence();
    let offsets = unsafe {
        if scratch_state == D3D12_RESOURCE_STATE_COMMON {
            crate::barriers::transition_buffer_enhanced(
                list,
                scratch,
                crate::barriers::SYNC_NONE,
                crate::barriers::SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32,
                crate::barriers::ACCESS_UNORDERED_ACCESS,
            );
        } else if scratch_state != D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
            let (before_sync, before_access, _) = crate::barriers::state_to_barrier_sync_access_layout(scratch_state);
            crate::barriers::transition_buffer_enhanced(
                list,
                scratch,
                before_sync,
                crate::barriers::SYNC_COMPUTE_SHADING,
                before_access,
                crate::barriers::ACCESS_UNORDERED_ACCESS,
            );
        }
        let (offsets, _) = record_batch_dispatches(pipe, list, scratch, batches);
        crate::barriers::transition_buffer_enhanced(
            list,
            scratch,
            crate::barriers::SYNC_COMPUTE_SHADING,
            crate::barriers::SYNC_COPY,
            crate::barriers::ACCESS_UNORDERED_ACCESS,
            crate::barriers::ACCESS_COPY_SOURCE,
        );
        offsets
    };
    if !batches.is_empty() {
        let total = DETILE_BATCHES.fetch_add(1, Relaxed) + 1;
        if total == 1 || total % 64 == 0 {
            tracing::info!(
                gpu_detile_batches = total,
                gpu_detile_async_batches = ASYNC_BATCHES.load(Relaxed),
                bounds_rejected = BOUNDS_REJECTED.load(Relaxed),
                vram_pressure_fallbacks = VRAM_PRESSURE_FALLBACKS.load(Relaxed),
                scratch_hits = SCRATCH_POOL_HITS.load(Relaxed),
                scratch_misses = SCRATCH_POOL_MISSES.load(Relaxed),
                scratch_evicts = SCRATCH_POOL_EVICTS.load(Relaxed),
                scratch_evict_mib = SCRATCH_POOL_EVICT_BYTES.load(Relaxed) >> 20,
                scratch_max_alloc_kib = SCRATCH_POOL_MAX_ALLOC_BYTES.load(Relaxed) >> 10,
                scratch_max_evict_kib = SCRATCH_POOL_MAX_EVICT_BYTES.load(Relaxed) >> 10,
                "gpu_detile: inline DIRECT batch dispatched"
            );
        }
    }
    Some(offsets)
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_formats::texture::{Desc, Dimension, Layout, Swizzle};

    /// Software mirror of bounded `SOURCE` HLSL shader so we verify bit-for-bit
    /// equality against `Layout::detile` and shader bounds guards without a GPU.
    fn emulate_shader_bounded(src: &[u8], dst: &mut [u8], job: &Job, src_limit: u32, dst_limit: u32) {
        let p = &job.params;
        let (width, height, depth, first_slice, elem_bytes) = (p[0], p[1], p[2], p[3], p[4]);
        let (bw_log2, bh_log2, bd_log2, log2_align, thick) = (p[5], p[6], p[7], p[8], p[9]);
        let (slice_size, mip_offset, pitch_blocks, tail_x, tail_y) = (p[10], p[11], p[12], p[13], p[14]);
        let (row_pitch, depth_pitch, tiled_base, dst_base, pat_y_off, pat_z_off) =
            (p[15], p[16], p[17], p[18], p[19], p[20]);

        let load_u32 = |off: u32| -> u32 {
            let i = off as usize;
            u32::from_le_bytes(src[i..i + 4].try_into().unwrap())
        };

        for z in 0..depth {
            for y in 0..height {
                for x in 0..width {
                    if tiled_base > src_limit {
                        continue;
                    }
                    let z_idx = first_slice.wrapping_add(z);
                    let slice = if thick != 0 { z_idx >> bd_log2 } else { z_idx };
                    let inner = if thick != 0 { z_idx & ((1u32 << bd_log2) - 1) } else { 0 };
                    let x_t = x.wrapping_add(tail_x);
                    let y_t = y.wrapping_add(tail_y);
                    let pat_x_off = (x_t & ((1u32 << bw_log2) - 1)) << 2;
                    let pat_y_idx = pat_y_off.wrapping_add((y_t & ((1u32 << bh_log2) - 1)) << 2);
                    let pat_z_idx = pat_z_off.wrapping_add(inner << 2);
                    if pat_x_off + 4 > tiled_base || pat_y_idx + 4 > tiled_base || pat_z_idx + 4 > tiled_base {
                        continue;
                    }
                    let pat_x = load_u32(pat_x_off);
                    let pat_y = load_u32(pat_y_idx);
                    let pat_z = load_u32(pat_z_idx);
                    let row_blocks = (y_t >> bh_log2).wrapping_mul(pitch_blocks);
                    let row_off = (row_blocks << log2_align).wrapping_add(pat_y | pat_z);
                    let col_off = ((x_t >> bw_log2) << log2_align).wrapping_add(pat_x);
                    let src_off = tiled_base
                        .wrapping_add(slice.wrapping_mul(slice_size))
                        .wrapping_add(mip_offset)
                        .wrapping_add(row_off)
                        .wrapping_add(col_off);
                    let dst_off = dst_base
                        .wrapping_add(z.wrapping_mul(depth_pitch))
                        .wrapping_add(y.wrapping_mul(row_pitch))
                        .wrapping_add(x.wrapping_mul(elem_bytes));
                    if src_off > src_limit || elem_bytes > src_limit - src_off {
                        continue;
                    }
                    if dst_off > dst_limit || elem_bytes > dst_limit - dst_off {
                        continue;
                    }
                    let s = src_off as usize;
                    let d = dst_off as usize;
                    dst[d..d + elem_bytes as usize].copy_from_slice(&src[s..s + elem_bytes as usize]);
                }
            }
        }
    }

    fn emulate_shader(src: &[u8], dst: &mut [u8], job: &Job) {
        emulate_shader_bounded(src, dst, job, src.len() as u32, dst.len() as u32);
    }

    /// Software mirror of `BATCH_SOURCE` HLSL shader (`Dispatch(total_groups, 1, 1)`).
    fn emulate_batch_shader(
        src: &[u8],
        dst: &mut [u8],
        jobs_base: u32,
        job_count: u32,
        total_groups: u32,
        src_limit: u32,
        dst_limit: u32,
    ) {
        if job_count == 0 || jobs_base > src_limit || job_count > (src_limit - jobs_base) / 96 {
            return;
        }
        let load_u32 = |off: u32| -> u32 {
            let i = off as usize;
            u32::from_le_bytes(src[i..i + 4].try_into().unwrap())
        };
        for g in 0..total_groups {
            let mut lo = 0u32;
            let mut hi = job_count;
            while lo + 1 < hi {
                let mid = (lo + hi) >> 1;
                let start_g = load_u32(jobs_base + mid * 96 + 92);
                if g >= start_g {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let jb = jobs_base + lo * 96;
            if jb > src_limit || 96 > src_limit - jb {
                continue;
            }
            let gx = load_u32(jb + 84);
            let gy = load_u32(jb + 88);
            let start_g = load_u32(jb + 92);
            if g < start_g {
                continue;
            }
            let gxy = gx * gy;
            if gxy == 0 {
                continue;
            }
            let local_g = g - start_g;
            let gz_idx = local_g / gxy;
            let rem = local_g - gz_idx * gxy;
            let gy_idx = rem / gx;
            let gx_idx = rem - gy_idx * gx;

            let mut params = [0u32; 21];
            for (k, slot) in params.iter_mut().enumerate() {
                *slot = load_u32(jb + (k as u32) * 4);
            }
            let (width, height, depth, first_slice, elem_bytes) =
                (params[0], params[1], params[2], params[3], params[4]);
            let (bw_log2, bh_log2, bd_log2, log2_align, thick) =
                (params[5], params[6], params[7], params[8], params[9]);
            let (slice_size, mip_offset, pitch_blocks, tail_x, tail_y) =
                (params[10], params[11], params[12], params[13], params[14]);
            let (row_pitch, depth_pitch, tiled_base, dst_base, pat_y_off, pat_z_off) =
                (params[15], params[16], params[17], params[18], params[19], params[20]);
            if tiled_base > src_limit {
                continue;
            }
            for gtid_y in 0..8u32 {
                for gtid_x in 0..8u32 {
                    let x = gx_idx * 8 + gtid_x;
                    let y = gy_idx * 8 + gtid_y;
                    let z = gz_idx;
                    if x >= width || y >= height || z >= depth {
                        continue;
                    }
                    let z_idx = first_slice + z;
                    let slice = if thick != 0 { z_idx >> bd_log2 } else { z_idx };
                    let inner = if thick != 0 { z_idx & ((1u32 << bd_log2) - 1) } else { 0 };
                    let x_t = x + tail_x;
                    let y_t = y + tail_y;
                    let pat_x_off = (x_t & ((1u32 << bw_log2) - 1)) << 2;
                    let pat_y_idx = pat_y_off + ((y_t & ((1u32 << bh_log2) - 1)) << 2);
                    let pat_z_idx = pat_z_off + (inner << 2);
                    if pat_x_off + 4 > tiled_base || pat_y_idx + 4 > tiled_base || pat_z_idx + 4 > tiled_base {
                        continue;
                    }
                    let pat_x = load_u32(pat_x_off);
                    let pat_y = load_u32(pat_y_idx);
                    let pat_z = load_u32(pat_z_idx);
                    let row_blocks = (y_t >> bh_log2) * pitch_blocks;
                    let row_off = (row_blocks << log2_align) + (pat_y | pat_z);
                    let col_off = ((x_t >> bw_log2) << log2_align) + pat_x;
                    let src_off = tiled_base + slice * slice_size + mip_offset + row_off + col_off;
                    let dst_off = dst_base + z * depth_pitch + y * row_pitch + x * elem_bytes;
                    if src_off > src_limit || elem_bytes > src_limit - src_off {
                        continue;
                    }
                    if dst_off > dst_limit || elem_bytes > dst_limit - dst_off {
                        continue;
                    }
                    let s = src_off as usize;
                    let d = dst_off as usize;
                    dst[d..d + elem_bytes as usize].copy_from_slice(&src[s..s + elem_bytes as usize]);
                }
            }
        }
    }

    #[test]
    fn shader_compiles_cleanly() {
        assert!(!SOURCE.contains("isfinite("), "SOURCE must not contain SM6 isfinite()");
        assert!(!BATCH_SOURCE.contains("isfinite("), "BATCH_SOURCE must not contain SM6 isfinite()");
        let blob = compile_shader().expect("gpu_detile cs_5_1 shader must compile via D3DCompile");
        // SAFETY: valid blob.
        let len = unsafe { blob.GetBufferSize() };
        assert!(len > 64, "compiled DXBC should be non-empty, got {len}");
        let batch_blob = compile_batch_shader().expect("gpu_detile_batch cs_5_1 shader must compile via D3DCompile");
        // SAFETY: valid blob.
        let batch_len = unsafe { batch_blob.GetBufferSize() };
        assert!(batch_len > 64, "compiled batch DXBC should be non-empty, got {batch_len}");
    }

    #[test]
    fn threshold_parsing_handles_all_modes() {
        const GIB_4_5: u64 = crate::texheap::ULTRA_LOW_VRAM_MAX;
        // Default unset / empty / `auto` enables on modern DX12 GPUs (`mesh && !legacy && > 4.5 GiB`).
        assert_eq!(parse_threshold_for(None, None, 4 << 30, false, true), None);
        assert_eq!(parse_threshold_for(None, None, GIB_4_5, false, true), None);
        assert_eq!(parse_threshold_for(None, None, 8 << 30, false, false), None);
        assert_eq!(parse_threshold_for(None, None, 12 << 30, true, true), None);
        assert_eq!(parse_threshold_for(None, None, 6 << 30, false, true), Some(64 * 1024));
        assert_eq!(parse_threshold_for(None, None, 8 << 30, false, true), Some(64 * 1024));
        assert_eq!(parse_threshold_for(None, None, 12 << 30, false, true), Some(64 * 1024));
        assert_eq!(parse_threshold_for(None, None, 24 << 30, false, true), Some(64 * 1024));
        assert_eq!(parse_threshold_for(Some(""), None, 24 << 30, false, true), Some(64 * 1024));
        // Explicit `auto` obeys the same `!mesh`/legacy and `<= 4.5 GiB` guards + `LARP_AUTO_DETILE_BYTES`.
        assert_eq!(parse_threshold_for(Some("auto"), None, GIB_4_5, false, true), None);
        assert_eq!(parse_threshold_for(Some("auto"), None, 8 << 30, false, false), None);
        assert_eq!(parse_threshold_for(Some("auto"), Some("65536"), 24 << 30, true, true), None);
        assert_eq!(parse_threshold_for(Some("auto"), None, 8 << 30, false, true), Some(64 * 1024));
        assert_eq!(parse_threshold_for(Some("auto"), None, 12 << 30, false, true), Some(64 * 1024));
        assert_eq!(parse_threshold_for(Some("auto"), Some("16384"), 12 << 30, false, true), Some(16 * 1024));
        assert_eq!(parse_threshold_for(Some("auto"), Some("999999999999"), 24 << 30, false, true), None);
        assert_eq!(parse_auto_detile_bytes(Some("65536")), 64 * 1024);
        assert_eq!(parse_auto_detile_bytes(Some(" 262144 ")), 256 * 1024);
        assert_eq!(parse_auto_detile_bytes(Some("0")), 0);
        assert_eq!(parse_auto_detile_bytes(Some("bogus")), AUTO_DETILE_BYTES);
        assert_eq!(parse_auto_detile_bytes(Some("999999999999")), AUTO_DETILE_MAX_BYTES);
        // 1-release burn-in kill-switch (`=0` / `off`) disables cleanly.
        assert_eq!(parse_threshold_for(Some("0"), Some("65536"), 32 << 30, false, true), None);
        assert_eq!(parse_threshold_for(Some("off"), Some("65536"), 32 << 30, false, true), None);
        // Explicit `=1` or KiB override forces GPU detiling for testing/verification.
        assert_eq!(parse_threshold_for(Some("1"), None, 4 << 30, true, false), Some(64 * 1024));
        assert_eq!(parse_threshold_for(Some("512"), None, 4 << 30, false, false), Some(512 * 1024));
    }

    #[test]
    fn shader_addressing_matches_cpu_detile_bit_for_bit() {
        let cases = [
            // BC1 (8B blocks, 4KB_D, 2D array)
            Desc {
                dimension: Dimension::Tex2d,
                width: 128,
                height: 64,
                depth: 3,
                mips: 5,
                element_bytes: 8,
                block: 4,
                samples: 1,
                swizzle: Swizzle::SW_4KB_D,
            },
            // BC2/BC3 (16B blocks, 64KB_D, non-power-of-two + mip tail)
            Desc {
                dimension: Dimension::Tex2d,
                width: 300,
                height: 180,
                depth: 1,
                mips: 8,
                element_bytes: 16,
                block: 4,
                samples: 1,
                swizzle: Swizzle::SW_64KB_D,
            },
            // BC4 (8B blocks, 64KB_S, sub-tile & small mips)
            Desc {
                dimension: Dimension::Tex2d,
                width: 12,
                height: 20,
                depth: 2,
                mips: 4,
                element_bytes: 8,
                block: 4,
                samples: 1,
                swizzle: Swizzle::SW_64KB_S,
            },
            // BC5 water normal map (16B blocks, 64KB_S, 2D array)
            Desc {
                dimension: Dimension::Tex2d,
                width: 256,
                height: 256,
                depth: 4,
                mips: 9,
                element_bytes: 16,
                block: 4,
                samples: 1,
                swizzle: Swizzle::SW_64KB_S,
            },
            // BC6H cubemap/env (16B blocks, 4KB_S, 6 slices)
            Desc {
                dimension: Dimension::Tex2d,
                width: 64,
                height: 64,
                depth: 6,
                mips: 6,
                element_bytes: 16,
                block: 4,
                samples: 1,
                swizzle: Swizzle::SW_4KB_S,
            },
            // BC7 2D with full mip chain + tail (16B blocks, 64KB_S)
            Desc {
                dimension: Dimension::Tex2d,
                width: 256,
                height: 128,
                depth: 1,
                mips: 8,
                element_bytes: 16,
                block: 4,
                samples: 1,
                swizzle: Swizzle::SW_64KB_S,
            },
            // Water flow/height R16G16F / R32F / RGBA8 (4B elements, 64KB_S, non-pow2)
            Desc {
                dimension: Dimension::Tex2d,
                width: 100,
                height: 77,
                depth: 1,
                mips: 7,
                element_bytes: 4,
                block: 1,
                samples: 1,
                swizzle: Swizzle::SW_64KB_S,
            },
            // Water foam/wave RGBA16F / RG32F (8B elements, 64KB_D, non-pow2)
            Desc {
                dimension: Dimension::Tex2d,
                width: 93,
                height: 51,
                depth: 2,
                mips: 6,
                element_bytes: 8,
                block: 1,
                samples: 1,
                swizzle: Swizzle::SW_64KB_D,
            },
            // Water displacement RGBA32F (16B elements, 256B_D)
            Desc {
                dimension: Dimension::Tex2d,
                width: 37,
                height: 53,
                depth: 1,
                mips: 5,
                element_bytes: 16,
                block: 1,
                samples: 1,
                swizzle: Swizzle::SW_256B_D,
            },
            // RGBA8 2D (4B elements, 256B_S)
            Desc {
                dimension: Dimension::Tex2d,
                width: 64,
                height: 48,
                depth: 1,
                mips: 4,
                element_bytes: 4,
                block: 1,
                samples: 1,
                swizzle: Swizzle::SW_256B_S,
            },
            // Thick 3D volume (4B elements, 64KB_S)
            Desc {
                dimension: Dimension::Tex3d,
                width: 32,
                height: 24,
                depth: 12,
                mips: 4,
                element_bytes: 4,
                block: 1,
                samples: 1,
                swizzle: Swizzle::SW_64KB_S,
            },
            // Thick 3D volume RGBA16F (8B elements, 4KB_S)
            Desc {
                dimension: Dimension::Tex3d,
                width: 19,
                height: 15,
                depth: 9,
                mips: 3,
                element_bytes: 8,
                block: 1,
                samples: 1,
                swizzle: Swizzle::SW_4KB_S,
            },
        ];

        for desc in cases {
            let layout = Layout::new(&desc).expect("valid layout");
            let mut tiled = vec![0u8; layout.size as usize];
            for (i, b) in tiled.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(131) ^ (i >> 7) ^ 0x5A) & 0xff) as u8;
            }
            let (pat_y_off, pat_z_off, tiled_base) = pattern_header(&layout);

            // Build all subresources at realistic 512B-aligned non-zero `dst_base` offsets
            // to verify BOTH single-job `SOURCE` AND fused multi-job `BATCH_SOURCE`.
            let slices = if desc.dimension == Dimension::Tex3d { 1 } else { desc.depth };
            let mut jobs = Vec::new();
            let mut dst_total = 0u64;
            let mut placements = Vec::new();
            for slice in 0..slices {
                for mip in 0..desc.mips {
                    let m = &layout.mips[mip as usize];
                    let row_pitch = (m.width * desc.element_bytes).next_multiple_of(256);
                    let rows = m.height;
                    let sub_bytes = u64::from(row_pitch) * u64::from(rows) * u64::from(m.depth);
                    dst_total = dst_total.next_multiple_of(SCRATCH_ALIGN);
                    let fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: dst_total,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: Default::default(),
                            Width: m.width * desc.block,
                            Height: m.height * desc.block,
                            Depth: m.depth,
                            RowPitch: row_pitch,
                        },
                    };
                    let job = build_job(
                        &layout, mip, slice, tiled.len(), &fp, rows, pat_y_off, pat_z_off, tiled_base,
                    )
                    .expect("build_job");
                    jobs.push(job);
                    placements.push((mip, slice, dst_total as usize, row_pitch as usize, rows as usize, sub_bytes as usize));
                    dst_total += sub_bytes;
                }
            }

            let (pack_len, batch_table) = pack_layout_for_jobs(tiled_base, tiled.len(), &jobs);
            let mut packed = vec![0u8; pack_len as usize];
            // SAFETY: `packed` sized by `pack_layout_for_jobs`.
            let (py, pz, tb) = unsafe { write_upload_pack(&layout, &tiled, packed.as_mut_ptr()) };
            assert_eq!((py, pz, tb), (pat_y_off, pat_z_off, tiled_base));
            if let Some((jobs_base, _)) = batch_table {
                // SAFETY: `packed` holds the batch job table.
                unsafe { write_batch_jobs(&jobs, packed.as_mut_ptr(), jobs_base) };
            }

            let mut cpu_all = vec![0xAAu8; dst_total as usize];
            for &(mip, slice, off, row_pitch, rows, sub_bytes) in &placements {
                layout
                    .detile(
                        &tiled,
                        mip,
                        slice,
                        &mut cpu_all[off..off + sub_bytes],
                        row_pitch,
                        row_pitch * rows,
                    )
                    .expect("cpu detile");
            }

            let mut single_all = vec![0xAAu8; dst_total as usize];
            for job in &jobs {
                emulate_shader(&packed, &mut single_all, job);
            }
            assert_eq!(cpu_all, single_all, "SOURCE mismatch for {:?}", desc);

            if let Some((jobs_base, total_groups)) = batch_table {
                let mut batch_all = vec![0xAAu8; dst_total as usize];
                let batch_dst_len = batch_all.len() as u32;
                emulate_batch_shader(
                    &packed,
                    &mut batch_all,
                    jobs_base,
                    jobs.len() as u32,
                    total_groups,
                    packed.len() as u32,
                    batch_dst_len,
                );
                assert_eq!(cpu_all, batch_all, "BATCH_SOURCE mismatch for {:?}", desc);
            }
        }
    }

    #[test]
    fn build_job_rejects_out_of_bounds_and_shader_clamps_limits() {
        let desc = Desc {
            dimension: Dimension::Tex2d,
            width: 128,
            height: 128,
            depth: 1,
            mips: 6,
            element_bytes: 16,
            block: 4,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        };
        let layout = Layout::new(&desc).unwrap();
        let (pat_y_off, pat_z_off, tiled_base) = pattern_header(&layout);
        let m0 = &layout.mips[0];
        let good_pitch = (m0.width * desc.element_bytes).next_multiple_of(256);
        let good_fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: Default::default(),
                Width: m0.width * desc.block,
                Height: m0.height * desc.block,
                Depth: m0.depth,
                RowPitch: good_pitch,
            },
        };
        // Valid job passes.
        let valid_job = build_job(
            &layout,
            0,
            0,
            layout.size as usize,
            &good_fp,
            m0.height,
            pat_y_off,
            pat_z_off,
            tiled_base,
        )
        .expect("valid mip0 must pass");

        // Short RowPitch rejected.
        let mut bad_pitch_fp = good_fp;
        bad_pitch_fp.Footprint.RowPitch = m0.width * desc.element_bytes - 16;
        assert!(build_job(&layout, 0, 0, layout.size as usize, &bad_pitch_fp, m0.height, pat_y_off, pat_z_off, tiled_base).is_none());

        // Short rows rejected.
        assert!(build_job(&layout, 0, 0, layout.size as usize, &good_fp, m0.height - 1, pat_y_off, pat_z_off, tiled_base).is_none());

        // Unaligned dst_base rejected.
        let mut bad_off_fp = good_fp;
        bad_off_fp.Offset = 4;
        assert!(build_job(&layout, 0, 0, layout.size as usize, &bad_off_fp, m0.height, pat_y_off, pat_z_off, tiled_base).is_none());

        // Relocated layout whose mip offset pushes tail past `src_len` must be rejected
        // even though `bytes_from()` clamps to `layout.size`.
        let mut relocated_bad = layout.clone();
        relocated_bad.slices = 1;
        relocated_bad.size = 4096;
        relocated_bad.slice_size = 4096;
        let tail_mip = desc.mips - 1;
        relocated_bad.mips[tail_mip as usize].offset = 4096;
        let mt = &relocated_bad.mips[tail_mip as usize];
        let tail_fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: Default::default(),
                Width: mt.width * desc.block,
                Height: mt.height * desc.block,
                Depth: 1,
                RowPitch: (mt.width * desc.element_bytes).next_multiple_of(256),
            },
        };
        assert!(
            build_job(&relocated_bad, tail_mip, 0, 4096, &tail_fp, mt.height, pat_y_off, pat_z_off, tiled_base).is_none(),
            "relocated mip tail past src_len must be rejected"
        );

        // Shader-side `dst_limit` clamp must never write past `dst_limit` into sentinel guard bytes.
        let tiled = vec![0x33u8; layout.size as usize];
        let mut packed = vec![0u8; tiled_base as usize + tiled.len().next_multiple_of(4)];
        unsafe { write_upload_pack(&layout, &tiled, packed.as_mut_ptr()) };
        let dst_len = good_pitch as usize * m0.height as usize;
        let mut dst = vec![0xEEu8; dst_len];
        let half = (dst_len / 2) as u32;
        emulate_shader_bounded(&packed, &mut dst, &valid_job, packed.len() as u32, half);
        assert!(
            dst[half as usize..].iter().all(|&b| b == 0xEE),
            "bytes past dst_limit must remain untouched"
        );
    }

    #[test]
    fn scratch_pool_rejects_slab_above_half_budget_so_pool_never_starves() {
        let mut pool: ScratchPoolCore<u32> = ScratchPoolCore::new();
        let budget = 64 << 20;
        let cap = budget / 2;
        assert!(pool.put(32, 32 << 20, 1, 0, budget, cap, MAX_POOL_ENTRIES).is_empty());
        assert!(pool.put(16, 16 << 20, 2, 0, budget, cap, MAX_POOL_ENTRIES).is_empty());
        assert!(pool.put(81, 8 << 20, 3, 0, budget, cap, MAX_POOL_ENTRIES).is_empty());
        assert!(pool.put(82, 8 << 20, 4, 0, budget, cap, MAX_POOL_ENTRIES).is_empty());
        // Oversized 64 MiB / 88 MiB bursts are rejected immediately without evicting warm slabs.
        assert_eq!(pool.put(64, 64 << 20, 5, 0, budget, cap, MAX_POOL_ENTRIES), vec![(64, 64 << 20)]);
        assert_eq!(pool.put(88, 88 << 20, 6, 0, budget, cap, MAX_POOL_ENTRIES), vec![(88, 88 << 20)]);
        assert_eq!(pool.entries.len(), 4);

        // Two full `budget / 2` slabs coexist, and an overlapping 4 MiB return evicts the oldest
        // rather than trapping the pool at 100% busy.
        let mut pair: ScratchPoolCore<u32> = ScratchPoolCore::new();
        assert!(pair.put(1, 32 << 20, 10, 0, budget, cap, MAX_POOL_ENTRIES).is_empty());
        assert!(pair.put(2, 32 << 20, 11, 0, budget, cap, MAX_POOL_ENTRIES).is_empty());
        assert_eq!(pair.put(3, 4 << 20, 12, 0, budget, cap, MAX_POOL_ENTRIES), vec![(1, 32 << 20)]);
        assert_eq!(pair.entries.len(), 2);
        assert!(pair.entries.iter().any(|e| e.buffer == 3 && e.size == 4 << 20));

        // 12–16 GB (`10..20 GiB`) retains four 32 MiB overlapping slabs (= `ASYNC_RING_SLOTS`),
        // keeping `pack_budget` at 32 MiB so a 64 MiB burst cannot collapse the pool to 2 slabs.
        assert_eq!(pool_budget_bytes_for(8 << 30), 64 << 20);
        assert_eq!(scratch_pack_budget_bytes_for(8 << 30), 32 << 20);
        assert_eq!(pool_budget_bytes_for(12 << 30), 128 << 20);
        assert_eq!(scratch_pack_budget_bytes_for(12 << 30), 32 << 20);
        assert_eq!(pool_budget_bytes_for(24 << 30), 128 << 20);
        assert_eq!(scratch_pack_budget_bytes_for(24 << 30), 64 << 20);
        let mut mid: ScratchPoolCore<u32> = ScratchPoolCore::new();
        let mid_b = pool_budget_bytes_for(12 << 30);
        let mid_cap = scratch_pack_budget_bytes_for(12 << 30);
        for id in 1..=4u32 {
            assert!(mid.put(id, 32 << 20, id as u64, 0, mid_b, mid_cap, MAX_POOL_ENTRIES).is_empty());
        }
        assert_eq!(mid.entries.len(), 4);
        assert_eq!(mid.put(5, 64 << 20, 5, 0, mid_b, mid_cap, MAX_POOL_ENTRIES), vec![(5, 64 << 20)]);
        assert_eq!(mid.entries.len(), 4);
    }

    #[test]
    fn scratch_pool_evicts_small_buffers_and_respects_compute_fence() {
        let mut pool: ScratchPoolCore<u32> = ScratchPoolCore::new();
        let budget = 32 << 20;
        let cap = budget / 2;
        // Fill pool with eight 4 MiB buffers (= 32 MiB).
        for id in 1..=8u32 {
            let evicted = pool.put(id, 4 << 20, id as u64, 0, budget, cap, MAX_POOL_ENTRIES);
            assert!(evicted.is_empty());
        }
        // Returning a 16 MiB buffer must evict smaller entries to fit within budget instead of rejecting.
        let evicted = pool.put(99, 16 << 20, 10, 50, budget, cap, MAX_POOL_ENTRIES);
        assert_eq!(evicted.len(), 4, "must evict 4x4MiB to make room for 16MiB within 32MiB");
        // Must NOT hand out buffer 99 while its async COMPUTE fence (50) is incomplete,
        // even if GRAPHICS submission (10) already completed!
        assert!(pool.take(16 << 20, 10, 49).is_none());
        assert_eq!(pool.take(16 << 20, 10, 50), Some((99, 16 << 20)));
    }

    #[test]
    fn vram_headroom_gate_protects_budget_cliff() {
        // 12 GB DXGI budget (~10,500 MiB): 10% headroom matches `cardmem::target()` (9,450 MiB),
        // and reclaim latch stays paused until usage drops to <= 85% `tier1_line` (8,925 MiB).
        let budget = 10_500 << 20;
        assert_eq!(min_vram_headroom_bytes(budget), budget / 10);
        assert!(vram_headroom_allows(8_000 << 20, budget));
        assert!(vram_headroom_allows(9_450 << 20, budget));
        assert!(!vram_headroom_allows(9_451 << 20, budget));
        assert!(!vram_headroom_allows_with_reclaim(9_100 << 20, budget, true));
        assert!(vram_headroom_allows_with_reclaim(budget / 100 * 85, budget, true));
        assert!(!vram_headroom_allows_with_reclaim(budget / 100 * 85 + 1, budget, true));
        assert!(vram_headroom_allows(0, 0));
        assert!(vram_headroom_allows_with_reclaim(0, 0, true));
        // 8 GB DXGI budget (~6,983 MiB): 12% headroom (`88%` ceiling) stays below `target()`
        // (90%) so `over_budget_reclaim` never ping-pongs with `SCRATCH_POOL` allocations.
        let b8 = 6_983 << 20;
        let min8 = b8 / 100 * 12;
        assert_eq!(min_vram_headroom_bytes(b8), min8);
        assert!(vram_headroom_allows(6_100 << 20, b8));
        assert!(!vram_headroom_allows(6_300 << 20, b8));
        assert!(vram_headroom_allows(b8 - min8, b8));
        assert!(!vram_headroom_allows(b8 - min8 + 1, b8));
        assert!(vram_headroom_allows_with_reclaim(b8 / 100 * 88, b8, true));
        assert!(!vram_headroom_allows_with_reclaim(b8 / 100 * 88 + 1, b8, true));
        // 3 GB card: floor stays at 256 MiB.
        assert_eq!(min_vram_headroom_bytes(3_072 << 20), 256 << 20);
        // 16+ GB card: capped at 768 MiB.
        assert_eq!(min_vram_headroom_bytes(16_384 << 20), MIN_VRAM_HEADROOM_BYTES);
    }

    #[test]
    fn scratch_pool_trim_idle_evicts_largest_completed_and_skips_inflight() {
        let mut pool: ScratchPoolCore<u32> = ScratchPoolCore::new();
        let budget = 64 << 20;
        let cap = budget / 2;
        pool.put(1, 4 << 20, 5, 10, budget, cap, MAX_POOL_ENTRIES);
        pool.put(2, 16 << 20, 5, 10, budget, cap, MAX_POOL_ENTRIES);
        pool.put(3, 32 << 20, 12, 10, budget, cap, MAX_POOL_ENTRIES); // graphics in-flight
        pool.put(4, 8 << 20, 5, 20, budget, cap, MAX_POOL_ENTRIES);   // compute in-flight
        let evicted = pool.trim_idle(0, 10, 15);
        assert_eq!(evicted, vec![(2, 16 << 20), (1, 4 << 20)]);
        assert_eq!(pool.entries.len(), 2);
        // Once fences advance past 12/20, the remaining two buffers reclaim cleanly.
        let evicted2 = pool.trim_idle(0, 12, 20);
        assert_eq!(evicted2, vec![(3, 32 << 20), (4, 8 << 20)]);
        assert!(pool.entries.is_empty());
    }

    #[test]
    fn scratch_alloc_bytes_right_sizes_low_vram() {
        assert_eq!(scratch_alloc_bytes(256 * 1024, 8 << 30), 256 * 1024);
        assert_eq!(scratch_alloc_bytes(1_500_000, 8 << 30), 2 * 1024 * 1024);
        assert_eq!(scratch_alloc_bytes(2 * 1024 * 1024, 8 << 30), 2 * 1024 * 1024);
        assert_eq!(scratch_alloc_bytes(12 * 1024 * 1024, 8 << 30), 16 * 1024 * 1024);
        assert_eq!(scratch_alloc_bytes(256 * 1024, 24 << 30), 8 * 1024 * 1024);
        assert_eq!(scratch_alloc_bytes(12 * 1024 * 1024, 24 << 30), 16 * 1024 * 1024);
    }

    #[test]
    fn async_compute_fence_monotonicity_and_stats_snapshot() {
        let mut cur = 0u64;
        for expected in 1..=5u64 {
            let next = crate::gpu_decomp::next_fence_value(cur).expect("monotonic increment");
            assert_eq!(next, expected);
            assert!(next > cur);
            cur = next;
        }
        assert_eq!(crate::gpu_decomp::next_fence_value(u64::MAX - 1), None);
        assert_eq!(crate::gpu_decomp::next_fence_value(u64::MAX), None);
        let snap = async_stats();
        assert_eq!(snap.gpu_detile_batches, DETILE_BATCHES.load(Relaxed));
        assert_eq!(snap.gpu_detile_async_batches, ASYNC_BATCHES.load(Relaxed));
        assert_eq!(snap.gpu_detile_async_dispatches, ASYNC_DISPATCHES.load(Relaxed));
        assert_eq!(snap.gpu_detile_async_fallbacks, ASYNC_FALLBACKS.load(Relaxed));
    }

    #[test]
    fn async_compute_respects_one_queue_override() {
        assert!(resolve_async_compute_enabled(None, false));
        assert!(resolve_async_compute_enabled(Some("1"), false));
        assert!(!resolve_async_compute_enabled(Some("0"), false));
        assert!(!resolve_async_compute_enabled(Some("off"), false));
        assert!(!resolve_async_compute_enabled(None, true));
        assert!(!resolve_async_compute_enabled(Some("1"), true));
        assert!(!resolve_async_compute_enabled(Some("on"), true));
    }
}
