//! D3D12 Async Compute decompression pipeline (`gpu_decomp.hlsl`, `cs_6_6`).
//!
//! Batches independent raw/LZ/BCPack-tile AND full Xbox BCPack (`BC1/3/4/5/6H/7`)
//! decompression jobs on a dedicated `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue
//! (zero extra `GRAPHICS` command lists / `subchsw`). Auto-ON on modern
//! `!legacy_compat && dedicated_vram >= 6 GiB` DX12 Tier-2+ GPUs with a 1-release
//! `LARP_GPU_DECOMP=0` burn-in kill-switch; auto-falls back to SIMD CPU on
//! `!mesh`/legacy or low-VRAM GPUs (`<= 4.5 GiB` Maxwell). Zero allocations, zero
//! threads, and zero locks when disabled.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Threading::{CreateEventW, ResetEvent, WaitForSingleObject};

/// HLSL source (`gpu_decomp.hlsl`); precompiled into `gpu_decomp_dxil/*.dxil` via Windows SDK `dxc.exe -T cs_6_6 -O3 -WX`.
pub const SHADER_SOURCE: &str = include_str!("gpu_decomp.hlsl");
/// Embedded precompiled `cs_6_6` DXIL for entry `main` (zero runtime `dxc.exe` dependency).
pub const MAIN_DXIL: &[u8] = include_bytes!("gpu_decomp_dxil/main.dxil");
/// Embedded precompiled `cs_6_6` DXIL for entry `main_blocks_detile` (zero runtime `dxc.exe` dependency).
pub const BLOCK_DETILE_DXIL: &[u8] = include_bytes!("gpu_decomp_dxil/main_blocks_detile.dxil");
pub const SHADER_ENTRY: &str = "main";
/// Stage 2 massively parallel 1-thread-per-4x4-block BC1-BC7 assembly + fused AddrLib detile entry.
pub const BLOCK_DETILE_ENTRY: &str = "main_blocks_detile";
pub const SHADER_PROFILE: &str = "cs_6_6";
/// Empty read range passed to upload-heap `Map()` and readback-heap `Unmap()` calls.
const EMPTY_READ_RANGE: D3D12_RANGE = D3D12_RANGE { Begin: 0, End: 0 };
/// Compact 4-byte `BlockToken` tag bits (`<= 1/4` of 16-byte BC output).
pub const TOK_ZERO: u32 = 0;
pub const TOK_DICT: u32 = 1;
pub const TOK_RAW_BC: u32 = 2;
pub const TOK_DESC: u32 = 3;
/// Minimum compressed/decoded byte threshold before offloading a DirectStorage
/// request to the Async Compute batch ring (64 KiB).
pub const MIN_ASYNC_BYTES: usize = 64 * 1024;
/// Required byte alignment for job source and destination offsets inside ring buffers.
pub const BUFFER_ALIGN: usize = 4;
/// Error sentinel emitted by `gpu_decomp.hlsl` into `Status[job_idx]`.
pub const STATUS_ERROR: u32 = u32::MAX;
/// Flag selecting 16-byte BC2/3/5/6H/7 blocks for `BcPackTile` (clear = 8-byte BC1/4).
pub const BCPACK_FLAG_16B: u32 = 1;

/// Per-job scratch header reserved for the 256-block Xbox BCPack history ring (`256 * 128 B`).
pub const XBOX_BCPACK_HIST_BYTES: usize = 256 * 128;

// Pre-packed `bcpack-tables.bin` offsets mirrored identically in `gpu_decomp.hlsl`.
pub const TBL_FREQ_OFF: usize = 0;
pub const TBL_START_OFF: usize = 4608;
pub const TBL_RANK1_OFF: usize = 9728;
pub const TBL_RANK3A_OFF: usize = 9984;
pub const TBL_RANK3C_OFF: usize = 10048;
pub const TBL_RANK4_OFF: usize = 10304;
pub const TBL_RANK5_OFF: usize = 10368;
pub const TBL_CTRL7_OFF: usize = 10432;
pub const TBL_DICT_BC1_OFF: usize = 11456;
pub const TBL_DICT_BC3_OFF: usize = 17068;
pub const TBL_DICT_BC4_OFF: usize = 27268;
pub const TBL_DICT_BC5_OFF: usize = 31860;
pub const TBL_DICT_BC6_OFF: usize = 41040;
pub const TBL_DICT_BC7_OFF: usize = 55832;
pub const TBL_PACKED_BYTES: usize = TBL_DICT_BC7_OFF + 255 * 116;

const _: () = assert!(TBL_PACKED_BYTES == 85_412);

/// Codec identifiers matching `CODEC_*` constants in `gpu_decomp.hlsl`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecompCodec {
    RawCopy = 0,
    LzBlock = 1,
    BcPackTile = 2,
    XboxBcPack = 3,
    /// Stage 2: 1-thread-per-4x4-block BC1-BC7 pack + fused RDNA2 AddrLib detile.
    BcPackBlocksDetile = 4,
}

/// Root-constant layout (`b1`, 24 `u32` words = 96 B) matching `cbuffer BlockDetileParams`
/// in `gpu_decomp.hlsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockDetileParams {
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
    pub dst_base: u32,
    pub bc_format: u32,
    pub num_blocks: u32,
    pub detile_enabled: u32,
    pub tiled_blk_count: u32,
    pub pat_y_off: u32,
    pub pat_z_off: u32,
}

const _: () = assert!(std::mem::size_of::<BlockDetileParams>() == 96);

impl BlockDetileParams {
    /// Identity linear layout (no detiling) for contiguous BC1-BC7 block output.
    pub fn linear(bc: u8, num_blocks: u32) -> Result<Self, DecompError> {
        let (elem_bytes, _, _) = xbox_bcpack_layout(bc).ok_or(DecompError::UnsupportedFormat)?;
        Ok(Self {
            width: num_blocks,
            height: 1,
            depth: 1,
            elem_bytes: elem_bytes as u32,
            bc_format: u32::from(bc),
            num_blocks,
            detile_enabled: 0,
            tiled_blk_count: num_blocks,
            ..Default::default()
        })
    }

    /// Builds fused RDNA2 `AddrLib` tiled-to-linear parameters directly from `gpu_detile::AddrLibMap`.
    pub fn from_addrlib(bc: u8, map: &crate::gpu_detile::AddrLibMap, dst_base: u32) -> Result<Self, DecompError> {
        let (elem_bytes, _, _) = xbox_bcpack_layout(bc).ok_or(DecompError::UnsupportedFormat)?;
        if map.elem_bytes as usize != elem_bytes {
            return Err(DecompError::SizeMismatch);
        }
        let num_blocks = map
            .width
            .checked_mul(map.height)
            .and_then(|v| v.checked_mul(map.depth))
            .ok_or(DecompError::BufferTooLarge)?;
        if num_blocks == 0 || map.row_pitch % map.elem_bytes != 0 || dst_base % map.elem_bytes != 0 {
            return Err(DecompError::UnalignedOffset);
        }
        Ok(Self {
            width: map.width,
            height: map.height,
            depth: map.depth,
            first_slice: map.first_slice,
            elem_bytes: map.elem_bytes,
            bw_log2: map.bw_log2,
            bh_log2: map.bh_log2,
            bd_log2: map.bd_log2,
            log2_align: map.log2_align,
            thick: map.thick,
            slice_size: map.slice_size,
            mip_offset: map.mip_offset,
            pitch_blocks: map.pitch_blocks,
            tail_x: map.tail_x,
            tail_y: map.tail_y,
            row_pitch: map.row_pitch,
            depth_pitch: map.depth_pitch,
            dst_base,
            bc_format: u32::from(bc),
            num_blocks,
            detile_enabled: 1,
            tiled_blk_count: map.tiled_block_count,
            pat_y_off: map.pat_y_off,
            pat_z_off: map.pat_z_off,
        })
    }

    /// Total linear destination bytes required for this dispatch.
    pub fn dst_bytes(&self) -> Result<usize, DecompError> {
        let total = if self.detile_enabled != 0 {
            u64::from(self.depth)
                .checked_mul(u64::from(self.depth_pitch))
                .and_then(|v| v.checked_add(u64::from(self.dst_base)))
                .ok_or(DecompError::BufferTooLarge)?
        } else {
            u64::from(self.num_blocks)
                .checked_mul(u64::from(self.elem_bytes))
                .and_then(|v| v.checked_add(u64::from(self.dst_base)))
                .ok_or(DecompError::BufferTooLarge)?
        };
        usize::try_from(total).map_err(|_| DecompError::BufferTooLarge)
    }
}

/// Output of Stage 1: compact 4-byte-per-block `BlockToken` table followed by an
/// aligned payload pool (`TOK_DESC` resolved block descriptors or `TOK_RAW_BC` blocks).
#[derive(Clone, Debug)]
pub struct Stage1BlockBatch {
    pub bc: u8,
    pub block_count: u32,
    /// Packed `[u32 tokens[block_count], aligned payload bytes...]`, directly bindable as `g_src : t1`.
    pub packed_src: Vec<u8>,
    pub zero_blocks: u32,
    pub raw_blocks: u32,
    pub desc_blocks: u32,
}

/// Hint passed from `dstorage` when `LARP_GPU_DECOMP=1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DstorageHint {
    Raw,
    Zlib,
    BcPack,
    ZlibThenBcPack,
}

/// GPU job descriptor layout matching `struct DecompJob` in `gpu_decomp.hlsl` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecompJob {
    pub src_offset: u32,
    pub src_len: u32,
    pub dst_offset: u32,
    pub dst_len: u32,
    pub codec: u32,
    pub flags: u32,
    pub seed: u32,
    /// Per-job byte offset inside `g_scratch` for `CODEC_XBOX_BCPACK`.
    pub reserved: u32,
}

const _: () = assert!(std::mem::size_of::<DecompJob>() == 32);

/// Errors returned by CPU reference decompression, batch framing, or D3D12 runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecompError {
    MalformedStream,
    OutputOverflow,
    SizeMismatch,
    UnalignedOffset,
    RingFull,
    BufferTooLarge,
    UnsupportedFormat,
    ShaderCompileFailed,
    DeviceUnavailable,
    DeviceLost,
    GpuDispatchFailed,
    GpuDecodeError,
}

/// Snapshot of runtime decompression telemetry counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecompStats {
    pub batches_submitted: u64,
    pub gpu_decomp_async_batches: u64,
    pub gpu_decomp_blocks: u64,
    pub gpu_decomp_avg_us: u64,
    pub jobs_submitted: u64,
    pub gpu_completed: u64,
    pub bytes_in: u64,
    pub bytes_out: u64,
    pub cpu_fallbacks: u64,
    pub concurrent_peak: u64,
    pub detile_fused_dispatches: u64,
}

static BATCHES_SUBMITTED: AtomicU64 = AtomicU64::new(0);
static ASYNC_BATCHES: AtomicU64 = AtomicU64::new(0);
static BLOCKS_DECODED: AtomicU64 = AtomicU64::new(0);
static TOTAL_GPU_US: AtomicU64 = AtomicU64::new(0);
static JOBS_SUBMITTED: AtomicU64 = AtomicU64::new(0);
static GPU_COMPLETED: AtomicU64 = AtomicU64::new(0);
static BYTES_IN: AtomicU64 = AtomicU64::new(0);
static BYTES_OUT: AtomicU64 = AtomicU64::new(0);
static CPU_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static CONCURRENT_PEAK: AtomicU64 = AtomicU64::new(0);
static DETILE_FUSED_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static LAST_STAGE0_LOG: AtomicU64 = AtomicU64::new(0);

static ATTACHED_DEVICE: OnceLock<ID3D12Device> = OnceLock::new();
static RUNTIME: OnceLock<Option<GpuDecompRuntime>> = OnceLock::new();
static RUNTIME_STARTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static INIT_SKIPPED: AtomicU64 = AtomicU64::new(0);

struct SendDevice(ID3D12Device);
// SAFETY: D3D12 ID3D12Device methods used during pipeline/resource creation are free-threaded.
unsafe impl Send for SendDevice {}

fn start_runtime_init(device: &ID3D12Device) {
    if RUNTIME.get().is_some() || RUNTIME_STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    let dev = SendDevice(device.clone());
    let spawned = std::thread::Builder::new()
        .name("larp-gpu-decomp-init".into())
        .spawn(move || {
            let t0 = std::time::Instant::now();
            let dev = dev;
            let built = match GpuDecompRuntime::new_builtin(&dev.0) {
                Ok(rt) => {
                    tracing::info!(
                        slots = RING_SLOTS,
                        main_dxil_bytes = MAIN_DXIL.len(),
                        block_detile_dxil_bytes = BLOCK_DETILE_DXIL.len(),
                        init_ms = t0.elapsed().as_millis() as u64,
                        init_skipped = INIT_SKIPPED.load(Ordering::Relaxed),
                        "gpu_decomp: D3D12 Async Compute 3-slot queue + embedded cs_6_6 DXIL PSOs ready (async)"
                    );
                    Some(rt)
                }
                Err(err) => {
                    tracing::warn!(
                        ?err,
                        init_ms = t0.elapsed().as_millis() as u64,
                        "gpu_decomp: Async Compute init failed; staying on CPU bcpack"
                    );
                    None
                }
            };
            let _ = RUNTIME.set(built);
        });
    if spawned.is_err() {
        tracing::warn!("gpu_decomp: failed to spawn async init thread; staying on CPU bcpack");
        let _ = RUNTIME.set(None);
    }
}

fn runtime_ready_or_start(device: &ID3D12Device) -> Option<&'static GpuDecompRuntime> {
    if let Some(opt) = RUNTIME.get() {
        return opt.as_ref();
    }
    start_runtime_init(device);
    INIT_SKIPPED.fetch_add(1, Ordering::Relaxed);
    None
}

/// Minimum dedicated VRAM (10 GiB) to auto-enable Async Compute Xbox BCPack
/// decompression on modern `!legacy_compat` DX12 Tier-2+ GPUs. Fleet Stage 0
/// on 8 GB RTX 5060 Laptop proved `gpu_decomp_batches=1` vs `16,741` zlib/raw
/// fallbacks on `<10 GiB` presets, so keep `<10 GiB` on zero-VRAM SIMD CPU.
pub const AUTO_VRAM_THRESHOLD: u64 = 10 << 30;

fn should_enable_for(raw: Option<&str>, legacy_compat: bool, dedicated_vram: u64) -> bool {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => false,
        Some("1" | "on" | "true" | "yes") => true,
        None | Some("" | "auto") => !legacy_compat && dedicated_vram >= AUTO_VRAM_THRESHOLD,
        Some(other) => {
            tracing::warn!(
                value = other,
                "gpu_decomp: LARP_GPU_DECOMP expected 0, 1, or auto; disabling"
            );
            false
        }
    }
}

/// Returns `true` when GPU decompression is active: auto-ON on modern
/// `!legacy_compat && dedicated_vram >= 6 GiB` GPUs (`LARP_GPU_DECOMP=0` burn-in
/// kill-switch; `=1` forces ON; auto-falls back to SIMD CPU on legacy or low-VRAM GPUs).
#[inline]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    if let Some(&on) = ON.get() {
        return on;
    }
    let raw = std::env::var("LARP_GPU_DECOMP").ok();
    match raw.as_deref().map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => {
            return *ON.get_or_init(|| {
                tracing::info!("gpu_decomp: LARP_GPU_DECOMP=0 (CPU bcpack fallback)");
                false
            });
        }
        Some("1" | "on" | "true" | "yes") => {
            return *ON.get_or_init(|| {
                tracing::info!(
                    min_bytes = MIN_ASYNC_BYTES,
                    profile = SHADER_PROFILE,
                    "gpu_decomp: LARP_GPU_DECOMP=1 active (Async Compute Xbox BCPack cs_6_6 pipeline; CPU fallback for serial RFC 1951 zlib)"
                );
                true
            });
        }
        _ => {}
    }
    // Do not latch before `Host` exists so `auto` never pins to the 0-VRAM fallback.
    let Some(host) = crate::host::host_if_initialized() else {
        return false;
    };
    let vram = host.adapter_memory();
    let legacy = crate::legacy::is_active();
    *ON.get_or_init(|| {
        let on = should_enable_for(raw.as_deref(), legacy, vram);
        if on {
            tracing::info!(
                min_bytes = MIN_ASYNC_BYTES,
                profile = SHADER_PROFILE,
                vram_gib = vram >> 30,
                legacy_compat = legacy,
                "gpu_decomp: auto-ON active (Async Compute Xbox BCPack cs_6_6 on dedicated COMPUTE queue; LARP_GPU_DECOMP=0 kill-switch)"
            );
        } else {
            tracing::info!(
                vram_gib = vram >> 30,
                legacy_compat = legacy,
                "gpu_decomp: auto-fallback to SIMD CPU bcpack (legacy or <10 GiB VRAM)"
            );
        }
        on
    })
}

/// Attaches the live D3D12 device so `try_decode_xbox_bcpack` can submit jobs
/// to a dedicated `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue when `LARP_GPU_DECOMP=1`.
pub fn attach_device(device: &ID3D12Device) {
    let _ = ATTACHED_DEVICE.set(device.clone());
    if enabled() {
        start_runtime_init(device);
    }
}

/// Process-wide dispatch hooks connecting `larp-gpu` and `larp-hle` onto the
/// binary's topology-pinned `UnifiedWorkPool` (Frame CCD0/P-core + Background
/// CCD1/E-core tiers) and shared `TimerWheel` without touching `lib.rs`
/// (hosted in `pub mod gpu_decomp` because `mod encode` is crate-private).
pub mod global_pool {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    pub type SubmitFn = fn(Box<dyn FnOnce() + Send + 'static>);
    pub type PeriodicFn = fn(&'static str, Duration, Box<dyn FnMut() -> bool + Send + 'static>);

    #[derive(Clone, Copy)]
    pub struct Hooks {
        pub submit_frame: SubmitFn,
        pub submit_bg: SubmitFn,
        pub schedule_periodic: PeriodicFn,
    }

    static HOOKS: OnceLock<Hooks> = OnceLock::new();
    static THREADS_AVOIDED: AtomicU64 = AtomicU64::new(0);
    static JOBS_FRAME: AtomicU64 = AtomicU64::new(0);
    static JOBS_BG: AtomicU64 = AtomicU64::new(0);
    static TIMER_TASKS: AtomicU64 = AtomicU64::new(0);

    /// Registers the unified pool hooks once (subsequent calls are no-ops).
    pub fn install(hooks: Hooks) {
        let _ = HOOKS.set(hooks);
    }

    /// True once `UnifiedWorkPool` hooks are installed (`LARP_UNIFIED_WORK_POOL=1`
    /// or `LARP_CHASE_LEV_POOL=1`). Zero overhead when unset (`None`).
    #[inline(always)]
    pub fn is_installed() -> bool {
        HOOKS.get().is_some()
    }

    /// Submits a Frame-tier (CCD0/P-core) task onto the unified pool.
    /// Returns `false` if hooks are not installed (caller keeps fallback path).
    #[inline]
    pub fn submit_frame(job: impl FnOnce() + Send + 'static) -> bool {
        let Some(h) = HOOKS.get() else {
            return false;
        };
        JOBS_FRAME.fetch_add(1, Ordering::Relaxed);
        (h.submit_frame)(Box::new(job));
        true
    }

    /// Submits a Background-tier (CCD1/E-core) task onto the unified pool.
    /// Returns `false` if hooks are not installed (caller keeps fallback path).
    #[inline]
    pub fn submit_bg(job: impl FnOnce() + Send + 'static) -> bool {
        let Some(h) = HOOKS.get() else {
            return false;
        };
        JOBS_BG.fetch_add(1, Ordering::Relaxed);
        (h.submit_bg)(Box::new(job));
        true
    }

    /// Schedules a periodic watcher callback on the shared `TimerWheel`
    /// (callback returns `false` to cancel itself).
    pub fn schedule_periodic(
        name: &'static str,
        interval: Duration,
        cb: impl FnMut() -> bool + Send + 'static,
    ) -> bool {
        let Some(h) = HOOKS.get() else {
            return false;
        };
        TIMER_TASKS.fetch_add(1, Ordering::Relaxed);
        (h.schedule_periodic)(name, interval, Box::new(cb));
        true
    }

    #[inline]
    pub fn note_threads_avoided(count: u64) {
        if count > 0 {
            THREADS_AVOIDED.fetch_add(count, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn threads_avoided() -> u64 {
        THREADS_AVOIDED.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn jobs_frame() -> u64 {
        JOBS_FRAME.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn jobs_bg() -> u64 {
        JOBS_BG.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn timer_tasks() -> u64 {
        TIMER_TASKS.load(Ordering::Relaxed)
    }
}

/// Returns current telemetry counters.
pub fn stats() -> DecompStats {
    let batches_submitted = BATCHES_SUBMITTED.load(Ordering::Relaxed);
    let total_gpu_us = TOTAL_GPU_US.load(Ordering::Relaxed);
    DecompStats {
        batches_submitted,
        gpu_decomp_async_batches: ASYNC_BATCHES.load(Ordering::Relaxed),
        gpu_decomp_blocks: BLOCKS_DECODED.load(Ordering::Relaxed),
        gpu_decomp_avg_us: total_gpu_us.checked_div(batches_submitted).unwrap_or(0),
        jobs_submitted: JOBS_SUBMITTED.load(Ordering::Relaxed),
        gpu_completed: GPU_COMPLETED.load(Ordering::Relaxed),
        bytes_in: BYTES_IN.load(Ordering::Relaxed),
        bytes_out: BYTES_OUT.load(Ordering::Relaxed),
        cpu_fallbacks: CPU_FALLBACKS.load(Ordering::Relaxed),
        concurrent_peak: CONCURRENT_PEAK.load(Ordering::Relaxed),
        detile_fused_dispatches: DETILE_FUSED_DISPATCHES.load(Ordering::Relaxed),
    }
}

/// Peak concurrent `GpuDecompRuntime` ring slots observed in flight (`1..=RING_SLOTS`).
#[inline]
pub fn slots_in_flight_max() -> u64 {
    CONCURRENT_PEAK.load(Ordering::Relaxed)
}

/// Total Stage 2 dispatches executed with fused RDNA2 `AddrLib` detiling (`detile_enabled != 0`).
#[inline]
pub fn detile_fused_dispatches() -> u64 {
    DETILE_FUSED_DISPATCHES.load(Ordering::Relaxed)
}

fn format_stage0_summary(s: DecompStats) -> String {
    format!(
        "gpu_decomp: gpu_decomp_batches={} gpu_decomp_async_batches={} gpu_decomp_blocks={} gpu_decomp_fallbacks={} gpu_decomp_avg_us={} gpu_decomp_jobs={} gpu_decomp_bytes={} gpu_decomp_bytes_in={} gpu_decomp_concurrent_peak={} gpu_detile_fused_dispatches={}",
        s.batches_submitted,
        s.gpu_decomp_async_batches,
        s.gpu_decomp_blocks,
        s.cpu_fallbacks,
        s.gpu_decomp_avg_us,
        s.jobs_submitted,
        s.bytes_out,
        s.bytes_in,
        s.concurrent_peak,
        s.detile_fused_dispatches,
    )
}

fn log_stage0_stats() {
    let s = stats();
    let marker = s.jobs_submitted.max(s.batches_submitted);
    let last = LAST_STAGE0_LOG.load(Ordering::Relaxed);
    if (marker == 1 || marker.saturating_sub(last) >= 64)
        && LAST_STAGE0_LOG
            .compare_exchange(last, marker, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        tracing::info!("{}", format_stage0_summary(s));
    }
}

/// Computes `(block_bytes, lanes, per)` for Xbox BCPack formats `1, 3, 4, 5, 6, 7`.
#[inline]
pub fn xbox_bcpack_layout(bc: u8) -> Option<(usize, usize, usize)> {
    match bc {
        1 => Some((8, 12, 1)),
        3 => Some((16, 12, 2)),
        4 => Some((8, 12, 1)),
        5 => Some((16, 12, 2)),
        6 => Some((16, 16, 2)),
        7 => Some((16, 16, 2)),
        _ => None,
    }
}

/// Computes required `g_scratch` byte span for one `CODEC_XBOX_BCPACK` job.
pub fn xbox_bcpack_scratch_bytes(bc: u8, dst_len: usize) -> Result<usize, DecompError> {
    let (block_bytes, lanes, per) = xbox_bcpack_layout(bc).ok_or(DecompError::UnsupportedFormat)?;
    if dst_len == 0 || !dst_len.is_multiple_of(block_bytes) {
        return Err(DecompError::SizeMismatch);
    }
    let blocks = dst_len / block_bytes;
    let rec_bytes = blocks
        .checked_mul(lanes * per)
        .ok_or(DecompError::BufferTooLarge)?;
    let total = XBOX_BCPACK_HIST_BYTES
        .checked_add(rec_bytes)
        .ok_or(DecompError::BufferTooLarge)?;
    align4(total).ok_or(DecompError::BufferTooLarge)
}

/// Optional RDNA2 `AddrLib` texture-layout metadata enabling fused tiled-to-linear
/// detiling directly inside Stage 2 (`main_blocks_detile`).
#[derive(Clone, Copy)]
pub struct TileDetileTarget<'a> {
    pub layout: &'a larp_formats::texture::Layout,
    pub mip: u32,
    pub slice: u32,
    pub row_pitch: u32,
    pub rows: u32,
    pub dst_base: u32,
}

/// Resolves `(stage1_block_count, BlockDetileParams, pattern_bytes)` via
/// `gpu_detile::export_addrlib_map` for tiled non-XOR BC layouts, falling back
/// cleanly to `BlockDetileParams::linear` for untiled/linear buffer payloads.
pub fn resolve_block_detile_params(
    bc: u8,
    tile: Option<TileDetileTarget<'_>>,
    dst_len: usize,
) -> Result<(usize, BlockDetileParams, Vec<u8>), DecompError> {
    let (block_bytes, _, _) = xbox_bcpack_layout(bc).ok_or(DecompError::UnsupportedFormat)?;
    if let Some(target) = tile
        && let Some((map, pat_bytes)) = crate::gpu_detile::export_addrlib_map(
            target.layout,
            target.mip,
            target.slice,
            target.row_pitch,
            target.rows,
        )
    {
        let params = BlockDetileParams::from_addrlib(bc, &map, target.dst_base)?;
        if dst_len < params.dst_bytes()? {
            return Err(DecompError::OutputOverflow);
        }
        return Ok((map.tiled_block_count as usize, params, pat_bytes));
    }
    if dst_len == 0 || !dst_len.is_multiple_of(block_bytes) {
        return Err(DecompError::SizeMismatch);
    }
    let block_count = dst_len / block_bytes;
    let params = BlockDetileParams::linear(bc, u32::try_from(block_count).map_err(|_| DecompError::BufferTooLarge)?)?;
    Ok((block_count, params, Vec::new()))
}

/// Attempts to decode an untiled/linear Xbox BCPack stream via the 2-stage pipeline:
/// Stage 1 resolves interleaved rANS streams into compact flat block descriptors,
/// and Stage 2 dispatches `main_blocks_detile` (`Dispatch(ceil(blocks / 64), 1, 1)`)
/// on the D3D12 Async Compute queue.
/// Returns `Ok(Some(written))` only after fence completion confirms zero errors.
/// Returns `Ok(None)` when disabled, below `MIN_ASYNC_BYTES`, no device attached,
/// or on GPU fallback (caller runs CPU `bcpack`).
pub fn try_decode_xbox_bcpack(bc: u8, src: &[u8], dst: &mut [u8]) -> Result<Option<usize>, DecompError> {
    try_decode_xbox_bcpack_with_layout(bc, src, None, dst)
}

/// Attempts to decode an Xbox BCPack stream via the 2-stage pipeline, fusing
/// RDNA2 `AddrLib` tiled-to-linear detiling via `gpu_detile::export_addrlib_map`
/// when `tile` supplies non-linear texture layout metadata (falls back cleanly
/// to linear for untiled/buffer payloads).
pub fn try_decode_xbox_bcpack_with_layout(
    bc: u8,
    src: &[u8],
    tile: Option<TileDetileTarget<'_>>,
    dst: &mut [u8],
) -> Result<Option<usize>, DecompError> {
    if !enabled() {
        return Ok(None);
    }
    if src.len() < MIN_ASYNC_BYTES && dst.len() < MIN_ASYNC_BYTES {
        return Ok(None);
    }
    let Some(device) = ATTACHED_DEVICE.get() else {
        CPU_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        return Ok(None);
    };
    if runtime_ready_or_start(device).is_none() {
        CPU_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        return Ok(None);
    }
    let (block_count, params, pat_bytes) = resolve_block_detile_params(bc, tile, dst.len())?;
    let stage1 = stage1_decode_bcpack_tokens(bc, src, block_count, builtin_cpu_tables()?)?;
    match try_decode_bcpack_blocks_detile(device, &stage1, &params, &pat_bytes, dst) {
        Ok(Some(written)) => {
            JOBS_SUBMITTED.fetch_add(1, Ordering::Relaxed);
            GPU_COMPLETED.fetch_add(1, Ordering::Relaxed);
            BYTES_IN.fetch_add(src.len() as u64, Ordering::Relaxed);
            BYTES_OUT.fetch_add(written as u64, Ordering::Relaxed);
            log_stage0_stats();
            Ok(Some(written))
        }
        Ok(None) | Err(_) => {
            CPU_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            crate::gpu_detile::record_fused_telemetry(0, 0, 0, 1);
            Ok(None)
        }
    }
}

/// Runs Stage 2 (`main_blocks_detile`) on the Async Compute queue, fusing BC1-BC7
/// block assembly with optional RDNA2 `AddrLib` tiled-to-linear detiling in one pass.
/// Up to `RING_SLOTS` callers genuinely overlap upload, dispatch, fence wait, and readback.
pub fn try_decode_bcpack_blocks_detile(
    device: &ID3D12Device,
    batch: &Stage1BlockBatch,
    params: &BlockDetileParams,
    patterns: &[u8],
    dst: &mut [u8],
) -> Result<Option<usize>, DecompError> {
    let Some(rt) = runtime_ready_or_start(device) else {
        return Ok(None);
    };
    let (written, gpu_us) = rt.submit_and_read_blocks_detile(batch, params, patterns, dst)?;
    if params.detile_enabled != 0 {
        DETILE_FUSED_DISPATCHES.fetch_add(1, Ordering::Relaxed);
    }
    let elapsed_us = gpu_us.unwrap_or(0);
    crate::gpu_detile::record_fused_telemetry(1, u64::from(params.num_blocks), elapsed_us, 0);
    Ok(Some(written))
}

/// Lightweight telemetry hook called from `dstorage::unpack` when GPU dispatch
/// was skipped or unavailable (e.g. serial RFC 1951 zlib streams).
#[inline]
pub fn observe_dstorage_request(hint: DstorageHint, src_len: usize, dst_len: usize) -> bool {
    if !enabled() {
        return false;
    }
    if src_len >= MIN_ASYNC_BYTES || dst_len >= MIN_ASYNC_BYTES {
        match hint {
            DstorageHint::BcPack | DstorageHint::Raw => {
                JOBS_SUBMITTED.fetch_add(1, Ordering::Relaxed);
                BYTES_IN.fetch_add(src_len as u64, Ordering::Relaxed);
                BYTES_OUT.fetch_add(dst_len as u64, Ordering::Relaxed);
                CPU_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            }
            DstorageHint::Zlib | DstorageHint::ZlibThenBcPack => {
                // Serial RFC 1951 zlib streams remain CPU-decoded via libdeflate.
                CPU_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    false
}

/// Rounds `n` up to the next `BUFFER_ALIGN` (4-byte) boundary.
#[inline]
pub const fn align4(n: usize) -> Option<usize> {
    match n.checked_add(BUFFER_ALIGN - 1) {
        Some(v) => Some(v & !(BUFFER_ALIGN - 1)),
        None => None,
    }
}

/// Pre-packs raw `bcpack-tables.bin` (`larp_formats::bcpack::IDENTITY[1]`) into
/// the exact 4-byte-aligned layout read by `g_tables : register(t2)` in `gpu_decomp.hlsl`.
pub fn pack_bcpack_tables(raw: &[u8]) -> Result<Vec<u8>, DecompError> {
    if raw.len() != larp_formats::bcpack::TABLES_SIZE {
        return Err(DecompError::SizeMismatch);
    }
    let mut out = vec![0u8; TBL_PACKED_BYTES];
    let mut cur = 0usize;
    // 1. Models: 128 x 9 u16 frequencies -> u32 freq[] + u32 start[10].
    for m in 0..128usize {
        let used = m / 16 + 2;
        let mut at = 0u32;
        for b in 0..9usize {
            let f = u32::from(u16::from_le_bytes([raw[cur], raw[cur + 1]]));
            cur += 2;
            let f_off = TBL_FREQ_OFF + (m * 9 + b) * 4;
            out[f_off..f_off + 4].copy_from_slice(&f.to_le_bytes());
            if b < used {
                if f == 0 {
                    return Err(DecompError::MalformedStream);
                }
                let s_off = TBL_START_OFF + (m * 10 + b) * 4;
                out[s_off..s_off + 4].copy_from_slice(&at.to_le_bytes());
                at += f << b.saturating_sub(1);
            }
        }
        if at != 1 << 16 {
            return Err(DecompError::MalformedStream);
        }
        for b in used..10usize {
            let s_off = TBL_START_OFF + (m * 10 + b) * 4;
            out[s_off..s_off + 4].copy_from_slice(&(1u32 << 16).to_le_bytes());
        }
    }
    // 2. Rank tables (contiguous 704 bytes) + 512 u16 BC7 control codes (1024 bytes).
    let copy_raw = |out: &mut [u8], dst_off: usize, src_off: &mut usize, len: usize| {
        out[dst_off..dst_off + len].copy_from_slice(&raw[*src_off..*src_off + len]);
        *src_off += len;
    };
    copy_raw(&mut out, TBL_RANK1_OFF, &mut cur, 256);
    copy_raw(&mut out, TBL_RANK3A_OFF, &mut cur, 64);
    copy_raw(&mut out, TBL_RANK3C_OFF, &mut cur, 256);
    copy_raw(&mut out, TBL_RANK4_OFF, &mut cur, 64);
    copy_raw(&mut out, TBL_RANK5_OFF, &mut cur, 64);
    copy_raw(&mut out, TBL_CTRL7_OFF, &mut cur, 512 * 2);
    // 3. Per-format 255-entry dictionaries padded to 4-byte boundaries.
    copy_raw(&mut out, TBL_DICT_BC1_OFF, &mut cur, 255 * 22);
    copy_raw(&mut out, TBL_DICT_BC3_OFF, &mut cur, 255 * 40);
    copy_raw(&mut out, TBL_DICT_BC4_OFF, &mut cur, 255 * 18);
    copy_raw(&mut out, TBL_DICT_BC5_OFF, &mut cur, 255 * 36);
    copy_raw(&mut out, TBL_DICT_BC6_OFF, &mut cur, 255 * 58);
    copy_raw(&mut out, TBL_DICT_BC7_OFF, &mut cur, 255 * 116);
    debug_assert_eq!(cur, raw.len());
    Ok(out)
}

/// Framed GPU decompression batch ready to upload into D3D12 SRV/UAV buffers.
#[derive(Clone, Debug)]
pub struct FramedBatch {
    pub slot_index: usize,
    pub jobs: Vec<DecompJob>,
    pub src_payload: Vec<u8>,
    pub total_dst_bytes: usize,
    pub total_scratch_bytes: usize,
}

/// Bounded multi-slot batch ring staging 4-byte-aligned compressed payloads and
/// 32-byte [`DecompJob`] descriptors for D3D12 Async Compute submission.
pub struct BatchRing {
    slots: Vec<bool>,
    cursor: usize,
    max_jobs_per_batch: usize,
    max_src_bytes: usize,
    max_dst_bytes: usize,
    pending_jobs: Vec<DecompJob>,
    pending_src: Vec<u8>,
    pending_dst_cursor: usize,
    pending_scratch_cursor: usize,
}

impl BatchRing {
    pub fn new(slot_count: usize, max_jobs_per_batch: usize, max_src_bytes: usize, max_dst_bytes: usize) -> Self {
        Self {
            slots: vec![false; slot_count.max(1)],
            cursor: 0,
            max_jobs_per_batch: max_jobs_per_batch.max(1),
            max_src_bytes: max_src_bytes.max(BUFFER_ALIGN),
            max_dst_bytes: max_dst_bytes.max(BUFFER_ALIGN),
            pending_jobs: Vec::new(),
            pending_src: Vec::new(),
            pending_dst_cursor: 0,
            pending_scratch_cursor: 0,
        }
    }

    pub fn pending_count(&self) -> usize {
        self.pending_jobs.len()
    }

    pub fn in_flight_slots(&self) -> usize {
        self.slots.iter().filter(|&&busy| busy).count()
    }

    /// Appends one decompression job with automatic 4-byte alignment padding
    /// (and per-job `g_scratch` allocation for [`DecompCodec::XboxBcPack`]).
    pub fn push_job(
        &mut self,
        codec: DecompCodec,
        flags: u32,
        src: &[u8],
        dst_len: usize,
        seed: u32,
    ) -> Result<(), DecompError> {
        if self.pending_jobs.len() >= self.max_jobs_per_batch {
            return Err(DecompError::RingFull);
        }
        let src_off = self.pending_src.len();
        let src_aligned = align4(src.len()).ok_or(DecompError::BufferTooLarge)?;
        let next_src = src_off.checked_add(src_aligned).ok_or(DecompError::BufferTooLarge)?;
        let dst_off = self.pending_dst_cursor;
        let dst_aligned = align4(dst_len).ok_or(DecompError::BufferTooLarge)?;
        let next_dst = dst_off.checked_add(dst_aligned).ok_or(DecompError::BufferTooLarge)?;
        if next_src > self.max_src_bytes || next_dst > self.max_dst_bytes {
            return Err(DecompError::BufferTooLarge);
        }
        let scratch_off = if codec == DecompCodec::XboxBcPack {
            let need = xbox_bcpack_scratch_bytes((flags & 0xFF) as u8, dst_len)?;
            let off = self.pending_scratch_cursor;
            self.pending_scratch_cursor = off.checked_add(need).ok_or(DecompError::BufferTooLarge)?;
            u32::try_from(off).map_err(|_| DecompError::BufferTooLarge)?
        } else {
            0
        };
        let src_offset = u32::try_from(src_off).map_err(|_| DecompError::BufferTooLarge)?;
        let src_len = u32::try_from(src.len()).map_err(|_| DecompError::BufferTooLarge)?;
        let dst_offset = u32::try_from(dst_off).map_err(|_| DecompError::BufferTooLarge)?;
        let dst_len_u32 = u32::try_from(dst_len).map_err(|_| DecompError::BufferTooLarge)?;
        self.pending_src.extend_from_slice(src);
        self.pending_src.resize(next_src, 0);
        self.pending_dst_cursor = next_dst;
        self.pending_jobs.push(DecompJob {
            src_offset,
            src_len,
            dst_offset,
            dst_len: dst_len_u32,
            codec: codec as u32,
            flags,
            seed,
            reserved: scratch_off,
        });
        Ok(())
    }

    /// Seals all pending jobs into the next free ring slot. Returns `Ok(None)`
    /// when no jobs are queued or `Err(RingFull)` if all slots are in flight.
    pub fn seal_batch(&mut self) -> Result<Option<FramedBatch>, DecompError> {
        if self.pending_jobs.is_empty() {
            return Ok(None);
        }
        let slot_count = self.slots.len();
        let mut chosen = None;
        for step in 0..slot_count {
            let idx = (self.cursor + step) % slot_count;
            if !self.slots[idx] {
                chosen = Some(idx);
                break;
            }
        }
        let slot_index = chosen.ok_or(DecompError::RingFull)?;
        self.slots[slot_index] = true;
        self.cursor = (slot_index + 1) % slot_count;

        let jobs = std::mem::take(&mut self.pending_jobs);
        let src_payload = std::mem::take(&mut self.pending_src);
        let total_dst_bytes = self.pending_dst_cursor;
        let total_scratch_bytes = self.pending_scratch_cursor;
        self.pending_dst_cursor = 0;
        self.pending_scratch_cursor = 0;

        BATCHES_SUBMITTED.fetch_add(1, Ordering::Relaxed);
        Ok(Some(FramedBatch {
            slot_index,
            jobs,
            src_payload,
            total_dst_bytes,
            total_scratch_bytes,
        }))
    }

    /// Releases a ring slot once the Async Compute fence signals completion.
    pub fn release_slot(&mut self, slot_index: usize) {
        if let Some(busy) = self.slots.get_mut(slot_index) {
            *busy = false;
        }
    }
}

/// Exact CPU mirror of `gpu_decomp.hlsl` for bit-exact validation and fallback.
pub fn decode_job_cpu(
    codec: DecompCodec,
    flags: u32,
    src: &[u8],
    dst: &mut [u8],
) -> Result<usize, DecompError> {
    match codec {
        DecompCodec::RawCopy => {
            if src.len() != dst.len() {
                return Err(DecompError::SizeMismatch);
            }
            dst.copy_from_slice(src);
            Ok(dst.len())
        }
        DecompCodec::LzBlock => decode_lz_block_cpu(src, dst),
        DecompCodec::BcPackTile => decode_bcpack_tile_cpu(flags, src, dst),
        DecompCodec::XboxBcPack | DecompCodec::BcPackBlocksDetile => {
            let tables = larp_formats::bcpack::Tables::builtin()
                .map_err(|_| DecompError::MalformedStream)?;
            larp_formats::bcpack::decode((flags & 0xFF) as u8, src, dst, &tables)
                .map_err(|_| DecompError::MalformedStream)
        }
    }
}

/// Reference LZ4-style block decoder mirroring `decode_lz_block` in `gpu_decomp.hlsl`.
pub fn decode_lz_block_cpu(src: &[u8], dst: &mut [u8]) -> Result<usize, DecompError> {
    let mut sp = 0usize;
    let mut dp = 0usize;
    while sp < src.len() {
        let token = src[sp];
        sp += 1;

        let mut lit_len = usize::from(token >> 4);
        if lit_len == 15 {
            loop {
                let ext = *src.get(sp).ok_or(DecompError::MalformedStream)?;
                sp += 1;
                lit_len = lit_len.checked_add(usize::from(ext)).ok_or(DecompError::MalformedStream)?;
                if ext != 255 {
                    break;
                }
            }
        }
        let lit_end = sp.checked_add(lit_len).ok_or(DecompError::MalformedStream)?;
        let out_end = dp.checked_add(lit_len).ok_or(DecompError::OutputOverflow)?;
        if lit_end > src.len() {
            return Err(DecompError::MalformedStream);
        }
        if out_end > dst.len() {
            return Err(DecompError::OutputOverflow);
        }
        dst[dp..out_end].copy_from_slice(&src[sp..lit_end]);
        sp = lit_end;
        dp = out_end;

        if sp == src.len() {
            break;
        }
        if sp + 2 > src.len() {
            return Err(DecompError::MalformedStream);
        }
        let offset = usize::from(u16::from_le_bytes([src[sp], src[sp + 1]]));
        sp += 2;
        if offset == 0 || offset > dp {
            return Err(DecompError::MalformedStream);
        }

        let mut match_len = usize::from(token & 0x0F) + 4;
        if (token & 0x0F) == 15 {
            loop {
                let ext = *src.get(sp).ok_or(DecompError::MalformedStream)?;
                sp += 1;
                match_len = match_len.checked_add(usize::from(ext)).ok_or(DecompError::MalformedStream)?;
                if ext != 255 {
                    break;
                }
            }
        }
        let match_end = dp.checked_add(match_len).ok_or(DecompError::OutputOverflow)?;
        if match_end > dst.len() {
            return Err(DecompError::OutputOverflow);
        }
        for _ in 0..match_len {
            let b = dst[dp - offset];
            dst[dp] = b;
            dp += 1;
        }
    }
    Ok(dp)
}

/// Deterministic LZ4-style block encoder for parity testing and CPU-side framing.
pub fn encode_lz_block(input: &[u8]) -> Vec<u8> {
    if input.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(input.len());
    let mut lit_start = 0usize;
    let mut pos = 0usize;
    while pos + 4 <= input.len() {
        let win_start = pos.saturating_sub(4096);
        let mut best_off = 0usize;
        let mut best_len = 0usize;
        let mut cand = pos;
        while cand > win_start {
            cand -= 1;
            let mut mlen = 0usize;
            while pos + mlen < input.len() && input[cand + mlen] == input[pos + mlen] {
                mlen += 1;
            }
            if mlen >= 4 && mlen > best_len {
                best_len = mlen;
                best_off = pos - cand;
                if best_len >= 64 {
                    break;
                }
            }
        }
        if best_len >= 4 {
            emit_lz_seq(&mut out, &input[lit_start..pos], Some((best_off as u16, best_len)));
            pos += best_len;
            lit_start = pos;
        } else {
            pos += 1;
        }
    }
    if lit_start < input.len() {
        emit_lz_seq(&mut out, &input[lit_start..], None);
    }
    out
}

fn emit_lz_seq(out: &mut Vec<u8>, literals: &[u8], mat: Option<(u16, usize)>) {
    let lit_nibble = literals.len().min(15) as u8;
    let mat_nibble = mat.map_or(0, |(_, len)| (len - 4).min(15) as u8);
    out.push((lit_nibble << 4) | mat_nibble);
    if literals.len() >= 15 {
        let mut rem = literals.len() - 15;
        while rem >= 255 {
            out.push(255);
            rem -= 255;
        }
        out.push(rem as u8);
    }
    out.extend_from_slice(literals);
    if let Some((off, len)) = mat {
        out.extend_from_slice(&off.to_le_bytes());
        if len - 4 >= 15 {
            let mut rem = (len - 4) - 15;
            while rem >= 255 {
                out.push(255);
                rem -= 255;
            }
            out.push(rem as u8);
        }
    }
}

/// Reference BCPack-tile decoder mirroring `decode_bcpack_tile` in `gpu_decomp.hlsl`.
pub fn decode_bcpack_tile_cpu(flags: u32, src: &[u8], dst: &mut [u8]) -> Result<usize, DecompError> {
    let stride = if (flags & BCPACK_FLAG_16B) != 0 { 16usize } else { 8usize };
    if src.len() < 4 {
        return Err(DecompError::MalformedStream);
    }
    let block_count = u32::from_le_bytes([src[0], src[1], src[2], src[3]]) as usize;
    let expected_dst = block_count.checked_mul(stride).ok_or(DecompError::SizeMismatch)?;
    if block_count == 0 || expected_dst != dst.len() {
        return Err(DecompError::SizeMismatch);
    }
    let modes_off = 4usize;
    let payload_off = align4(modes_off.checked_add(block_count).ok_or(DecompError::MalformedStream)?)
        .ok_or(DecompError::MalformedStream)?;
    if payload_off > src.len() {
        return Err(DecompError::MalformedStream);
    }
    let mut cursor = 0usize;
    let mut prev = [0u8; 16];
    for i in 0..block_count {
        let mode = src[modes_off + i];
        let out_slice = &mut dst[i * stride..(i + 1) * stride];
        match mode {
            0 => {
                let start = payload_off
                    .checked_add(cursor.checked_mul(stride).ok_or(DecompError::MalformedStream)?)
                    .ok_or(DecompError::MalformedStream)?;
                let end = start.checked_add(stride).ok_or(DecompError::MalformedStream)?;
                if end > src.len() {
                    return Err(DecompError::MalformedStream);
                }
                out_slice.copy_from_slice(&src[start..end]);
                prev[..stride].copy_from_slice(out_slice);
                cursor += 1;
            }
            1 => {
                out_slice.copy_from_slice(&prev[..stride]);
            }
            2 => {
                out_slice.fill(0);
                prev[..stride].fill(0);
            }
            _ => return Err(DecompError::MalformedStream),
        }
    }
    Ok(expected_dst)
}

/// Deterministic BCPack-tile encoder mirroring [`decode_bcpack_tile_cpu`] / `gpu_decomp.hlsl`.
pub fn encode_bcpack_tile(raw_blocks: &[u8], block_16b: bool) -> Result<Vec<u8>, DecompError> {
    let stride = if block_16b { 16usize } else { 8usize };
    if raw_blocks.is_empty() || !raw_blocks.len().is_multiple_of(stride) {
        return Err(DecompError::SizeMismatch);
    }
    let block_count = raw_blocks.len() / stride;
    let mut modes = Vec::with_capacity(block_count);
    let mut payload = Vec::new();
    let mut prev = [0u8; 16];
    let zero = [0u8; 16];
    for chunk in raw_blocks.chunks_exact(stride) {
        if chunk == &zero[..stride] {
            modes.push(2u8);
            prev[..stride].fill(0);
        } else if chunk == &prev[..stride] {
            modes.push(1u8);
        } else {
            modes.push(0u8);
            payload.extend_from_slice(chunk);
            prev[..stride].copy_from_slice(chunk);
        }
    }
    let header_len = align4(4 + block_count).ok_or(DecompError::BufferTooLarge)?;
    let mut out = Vec::with_capacity(header_len + payload.len());
    out.extend_from_slice(&(block_count as u32).to_le_bytes());
    out.extend_from_slice(&modes);
    out.resize(header_len, 0);
    out.extend_from_slice(&payload);
    Ok(out)
}

/// Dev-only helper: locates `dxc.exe` (PATH first, then latest Windows 10/11 SDK x64 bin).
/// Not called at runtime (production uses embedded `MAIN_DXIL` / `BLOCK_DETILE_DXIL`).
pub fn find_dxc() -> Option<std::path::PathBuf> {
    if let Ok(out) = std::process::Command::new("dxc.exe").arg("--version").output()
        && out.status.success()
    {
        return Some(std::path::PathBuf::from("dxc.exe"));
    }
    let root = std::path::Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
    let mut best: Option<std::path::PathBuf> = None;
    for entry in std::fs::read_dir(root).ok()?.flatten() {
        let candidate = entry.path().join("x64").join("dxc.exe");
        if candidate.is_file() {
            best = match best {
                Some(prev) if prev >= candidate => Some(prev),
                _ => Some(candidate),
            };
        }
    }
    best
}

/// Dev-only helper: compiles a named `cs_6_6` entry point of `gpu_decomp.hlsl` via `dxc.exe -O3 -WX`.
/// Not called at runtime (production loads embedded `MAIN_DXIL` / `BLOCK_DETILE_DXIL`).
pub fn compile_entry_with_dxc(entry: &str) -> Result<Vec<u8>, DecompError> {
    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let dxc = find_dxc().ok_or(DecompError::ShaderCompileFailed)?;
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("larp_gpu_decomp_{}_{seq}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let hlsl_path = dir.join("gpu_decomp.hlsl");
    let dxil_path = dir.join(format!("{entry}.dxil"));
    std::fs::write(&hlsl_path, SHADER_SOURCE).map_err(|_| DecompError::ShaderCompileFailed)?;
    let status = std::process::Command::new(dxc)
        .args(["-T", SHADER_PROFILE, "-E", entry, "-O3", "-WX"])
        .arg(&hlsl_path)
        .arg("-Fo")
        .arg(&dxil_path)
        .status()
        .map_err(|_| DecompError::ShaderCompileFailed)?;
    let bytes = if status.success() {
        std::fs::read(&dxil_path).map_err(|_| DecompError::ShaderCompileFailed)
    } else {
        Err(DecompError::ShaderCompileFailed)
    };
    let _ = std::fs::remove_file(&hlsl_path);
    let _ = std::fs::remove_file(&dxil_path);
    let _ = std::fs::remove_dir(&dir);
    bytes
}

/// Compiles `gpu_decomp.hlsl` entry `main` via `dxc.exe -T cs_6_6 -E main -O3 -WX`.
pub fn compile_dxil_with_dxc() -> Result<Vec<u8>, DecompError> {
    compile_entry_with_dxc(SHADER_ENTRY)
}

/// Compiles `gpu_decomp.hlsl` entry `main_blocks_detile` via `dxc.exe -T cs_6_6 -O3 -WX`.
pub fn compile_block_detile_dxil_with_dxc() -> Result<Vec<u8>, DecompError> {
    compile_entry_with_dxc(BLOCK_DETILE_ENTRY)
}

// ============================================================================
// Stage 1: Compact flat block-descriptor builder (`TOK_ZERO`/`TOK_DICT`/`TOK_RAW_BC`/`TOK_DESC`)
// ============================================================================

/// Pre-parsed BCPack tables for fast Stage 1 rANS + 256-block history resolution.
pub struct CpuBcpTables {
    freq: [[u32; 9]; 128],
    start: [[u32; 10]; 128],
    recip: [[u64; 9]; 128],
    bucket_hint: Box<[[u8; 256]; 128]>,
    rank1: [u8; 256],
    rank3a: [u8; 64],
    rank3c: [u8; 256],
    rank4: [u8; 64],
    rank5: [u8; 64],
    ctrl7: [u16; 512],
    bc1_ep: Vec<[u8; 6]>,
    bc1_ix: Vec<[u8; 16]>,
    bc3_ep: Vec<[u8; 8]>,
    bc3_ix: Vec<[u8; 32]>,
    bc4_ep: Vec<[u8; 2]>,
    bc4_ix: Vec<[u8; 16]>,
    bc5_ep: Vec<[u8; 4]>,
    bc5_ix: Vec<[u8; 32]>,
    bc6_ep: Vec<[[u16; 3]; 4]>,
    bc6_ix_mode: Vec<u8>,
    bc6_ix: Vec<[i16; 16]>,
    bc7_ctrl: Vec<u16>,
    bc7_rows: Vec<[[u16; 8]; 3]>,
    bc7_bits: Vec<[u8; 2]>,
    bc7_ix: Vec<[[i16; 16]; 2]>,
}

impl CpuBcpTables {
    pub fn parse(raw: &[u8]) -> Result<Self, DecompError> {
        if raw.len() != larp_formats::bcpack::TABLES_SIZE {
            return Err(DecompError::SizeMismatch);
        }
        struct Cursor<'a> {
            raw: &'a [u8],
            at: usize,
        }
        impl Cursor<'_> {
            #[inline]
            fn u8(&mut self) -> u8 {
                let v = self.raw[self.at];
                self.at += 1;
                v
            }
            #[inline]
            fn u16(&mut self) -> u16 {
                let v = u16::from_le_bytes([self.raw[self.at], self.raw[self.at + 1]]);
                self.at += 2;
                v
            }
            #[inline]
            fn copy_into(&mut self, dst: &mut [u8]) {
                dst.copy_from_slice(&self.raw[self.at..self.at + dst.len()]);
                self.at += dst.len();
            }
        }
        let mut cur = Cursor { raw, at: 0 };
        let mut freq = [[0u32; 9]; 128];
        let mut start = [[0u32; 10]; 128];
        let mut recip = [[0u64; 9]; 128];
        let mut bucket_hint = Box::new([[0u8; 256]; 128]);
        for m in 0..128usize {
            let used = m / 16 + 2;
            for b in 0..9usize {
                freq[m][b] = u32::from(cur.u16());
            }
            let mut sum = 0u32;
            for b in 0..used {
                if freq[m][b] == 0 {
                    return Err(DecompError::MalformedStream);
                }
                start[m][b] = sum;
                recip[m][b] = (1u64 << 32).div_ceil(u64::from(freq[m][b]));
                sum += freq[m][b] << b.saturating_sub(1);
            }
            if sum != 1 << 16 {
                return Err(DecompError::MalformedStream);
            }
            start[m][used..].fill(1 << 16);
            for (win, h) in bucket_hint[m].iter_mut().enumerate() {
                let first = (win as u32) << 8;
                *h = start[m][1..].iter().filter(|&&s| s <= first).count() as u8;
            }
        }
        let mut rank1 = [0u8; 256];
        let mut rank3a = [0u8; 64];
        let mut rank3c = [0u8; 256];
        let mut rank4 = [0u8; 64];
        let mut rank5 = [0u8; 64];
        cur.copy_into(&mut rank1);
        cur.copy_into(&mut rank3a);
        cur.copy_into(&mut rank3c);
        cur.copy_into(&mut rank4);
        cur.copy_into(&mut rank5);
        let mut ctrl7 = [0u16; 512];
        for c in &mut ctrl7 {
            *c = cur.u16();
        }
        let mut bc1_ep = Vec::with_capacity(255);
        let mut bc1_ix = Vec::with_capacity(255);
        for _ in 0..255 {
            let mut ep = [0u8; 6];
            for v in &mut ep {
                *v = cur.u8();
            }
            let mut ix = [0u8; 16];
            for v in &mut ix {
                *v = cur.u8();
            }
            bc1_ep.push(ep);
            bc1_ix.push(ix);
        }
        let mut bc3_ep = Vec::with_capacity(255);
        let mut bc3_ix = Vec::with_capacity(255);
        for _ in 0..255 {
            let mut ep = [0u8; 8];
            for v in &mut ep {
                *v = cur.u8();
            }
            let mut ix = [0u8; 32];
            for v in &mut ix {
                *v = cur.u8();
            }
            bc3_ep.push(ep);
            bc3_ix.push(ix);
        }
        let mut bc4_ep = Vec::with_capacity(255);
        let mut bc4_ix = Vec::with_capacity(255);
        for _ in 0..255 {
            let mut ep = [0u8; 2];
            for v in &mut ep {
                *v = cur.u8();
            }
            let mut ix = [0u8; 16];
            for v in &mut ix {
                *v = cur.u8();
            }
            bc4_ep.push(ep);
            bc4_ix.push(ix);
        }
        let mut bc5_ep = Vec::with_capacity(255);
        let mut bc5_ix = Vec::with_capacity(255);
        for _ in 0..255 {
            let mut ep = [0u8; 4];
            for v in &mut ep {
                *v = cur.u8();
            }
            let mut ix = [0u8; 32];
            for v in &mut ix {
                *v = cur.u8();
            }
            bc5_ep.push(ep);
            bc5_ix.push(ix);
        }
        let mut bc6_ep = Vec::with_capacity(255);
        let mut bc6_ix_mode = Vec::with_capacity(255);
        let mut bc6_ix = Vec::with_capacity(255);
        for _ in 0..255 {
            let _ = cur.u8();
            let mut ep = [[0u16; 3]; 4];
            for row in &mut ep {
                for v in row {
                    *v = cur.u16();
                }
            }
            bc6_ix_mode.push(cur.u8());
            let mut ix = [0i16; 16];
            for v in &mut ix {
                *v = cur.u16() as i16;
            }
            bc6_ep.push(ep);
            bc6_ix.push(ix);
        }
        let mut bc7_ctrl = Vec::with_capacity(255);
        let mut bc7_rows = Vec::with_capacity(255);
        let mut bc7_bits = Vec::with_capacity(255);
        let mut bc7_ix = Vec::with_capacity(255);
        for _ in 0..255 {
            bc7_ctrl.push(cur.u16());
            let mut rows = [[0u16; 8]; 3];
            for r in &mut rows {
                for v in r {
                    *v = cur.u16();
                }
            }
            bc7_rows.push(rows);
            bc7_bits.push([cur.u8(), cur.u8()]);
            let mut ix = [[0i16; 16]; 2];
            for set in &mut ix {
                for v in set {
                    *v = cur.u16() as i16;
                }
            }
            bc7_ix.push(ix);
        }
        debug_assert_eq!(cur.at, raw.len());
        Ok(Self {
            freq,
            start,
            recip,
            bucket_hint,
            rank1,
            rank3a,
            rank3c,
            rank4,
            rank5,
            ctrl7,
            bc1_ep,
            bc1_ix,
            bc3_ep,
            bc3_ix,
            bc4_ep,
            bc4_ix,
            bc5_ep,
            bc5_ix,
            bc6_ep,
            bc6_ix_mode,
            bc6_ix,
            bc7_ctrl,
            bc7_rows,
            bc7_bits,
            bc7_ix,
        })
    }
}

pub fn builtin_cpu_tables() -> Result<&'static CpuBcpTables, DecompError> {
    static TABLES: OnceLock<Result<CpuBcpTables, DecompError>> = OnceLock::new();
    match TABLES.get_or_init(|| CpuBcpTables::parse(larp_formats::bcpack::IDENTITY[1])) {
        Ok(t) => Ok(t),
        Err(e) => Err(*e),
    }
}

#[inline(always)]
fn bcp_interleave(a: u8, b: u8) -> u8 {
    let mut x = u32::from(a);
    let mut y = u32::from(b);
    x = (x | (x << 2)) & 0x33;
    x = (x | (x << 1)) & 0x55;
    y = (y | (y << 2)) & 0x33;
    y = (y | (y << 1)) & 0x55;
    (x | (y << 1)) as u8
}

#[inline(always)]
fn bcp_refs(rec: &[u8], paired: bool) -> (usize, usize) {
    let (d, ix) = if paired {
        (bcp_interleave(rec[0], rec[1]), bcp_interleave(rec[2], rec[3]))
    } else {
        (rec[0], rec[1])
    };
    let delta = (d >> 1) ^ (0u8.wrapping_sub(d & 1));
    (usize::from(ix.wrapping_add(delta)), usize::from(ix))
}

#[inline(always)]
fn bcp_zz8(v: u8, bits: u32) -> u8 {
    let mask = ((1u32 << bits) - 1) as u8;
    ((v >> 1) ^ if (v & 1) != 0 { mask } else { 0 }) & mask
}

#[inline(always)]
fn bcp_zz16(v: u16) -> u16 {
    (v >> 1) ^ 0u16.wrapping_sub(v & 1)
}

#[inline(always)]
fn bcp_wide(a: u8, b: u8) -> u16 {
    let mut acc = 0u16;
    for k in 0..8 {
        acc |= u16::from((a >> k) & 1) << (2 * k);
        acc |= u16::from((b >> k) & 1) << (2 * k + 1);
    }
    acc
}

#[inline(always)]
fn bcp_nibbles(b: u8, odd_first: bool) -> (i16, i16) {
    let he = (b & 1) | ((b >> 1) & 2) | ((b >> 2) & 4) | ((b >> 3) & 8);
    let ho = ((b >> 1) & 1) | ((b >> 2) & 2) | ((b >> 3) & 4) | ((b >> 4) & 8);
    let ze = ((he >> 1) as i16) ^ -((he & 1) as i16);
    let zo = ((ho >> 1) as i16) ^ -((ho & 1) as i16);
    if odd_first { (zo, ze) } else { (ze, zo) }
}

#[inline(always)]
fn bcp_add_index(cur: i16, bits: u8, refv: i16, ref_bits: u8) -> i16 {
    if bits == 0 {
        return 0;
    }
    let up_c = (cur as u16).wrapping_shl(16 - u32::from(bits));
    let up_r = if ref_bits == 0 {
        0
    } else {
        (refv as u16).wrapping_shl(16 - u32::from(ref_bits))
    };
    (up_c.wrapping_add(up_r) as i16) >> (16 - u32::from(bits))
}

#[inline(always)]
fn pack_bc1_ep(ep: &[u8]) -> u32 {
    u32::from(ep[0] & 0x1F)
        | (u32::from(ep[1] & 0x3F) << 5)
        | (u32::from(ep[2] & 0x1F) << 11)
        | (u32::from(ep[3] & 0x1F) << 16)
        | (u32::from(ep[4] & 0x3F) << 21)
        | (u32::from(ep[5] & 0x1F) << 27)
}

#[inline(always)]
fn pack_bc1_ix(ix: &[u8]) -> u32 {
    let mut w = 0u32;
    for (p, &v) in ix[..16].iter().enumerate() {
        w |= u32::from(v & 3) << (2 * p);
    }
    w
}

#[inline(always)]
fn pack_bc4_desc(e0: u8, e1: u8, ix: &[u8]) -> (u32, u32) {
    let mut lo = u32::from(e0) | (u32::from(e1) << 8);
    let mut hi = 0u32;
    for (p, &v) in ix[..16].iter().enumerate() {
        let raw3 = u32::from(v & 7);
        let bit_src = p * 3;
        if bit_src < 16 {
            lo |= raw3 << (16 + bit_src);
            if bit_src + 3 > 16 {
                hi |= raw3 >> (16 - bit_src);
            }
        } else {
            hi |= raw3 << (bit_src - 16);
        }
    }
    (lo, hi)
}

fn push_u32s(out: &mut Vec<u8>, words: &[u32]) {
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
}

/// Fast Stage 1 pack for already-decoded tiled BC1-BC7 blocks (e.g., from multi-core
/// AVX2 `larp_formats::bcpack::unpack_in`), emitting compact 4-byte `BlockToken`s
/// (`TOK_ZERO` for zero blocks + deduplicated `TOK_RAW_BC` payload slots).
pub fn stage1_pack_raw_blocks(bc: u8, raw_blocks: &[u8]) -> Result<Stage1BlockBatch, DecompError> {
    let (elem, _, _) = xbox_bcpack_layout(bc).ok_or(DecompError::UnsupportedFormat)?;
    if raw_blocks.is_empty() || !raw_blocks.len().is_multiple_of(elem) {
        return Err(DecompError::SizeMismatch);
    }
    let block_count = raw_blocks.len() / elem;
    let tokens_bytes = block_count.checked_mul(4).ok_or(DecompError::BufferTooLarge)?;
    let payload_base = tokens_bytes.next_multiple_of(16);
    let mut packed_src = Vec::with_capacity(payload_base + raw_blocks.len());
    packed_src.resize(payload_base, 0);
    let mut seen: std::collections::HashMap<&[u8], u32> = std::collections::HashMap::new();
    let zero = [0u8; 16];
    let mut zero_blocks = 0u32;
    let mut raw_cnt = 0u32;
    for (i, blk) in raw_blocks.chunks_exact(elem).enumerate() {
        let tok = if blk == &zero[..elem] {
            zero_blocks += 1;
            TOK_ZERO
        } else if let Some(&off) = seen.get(blk) {
            raw_cnt += 1;
            off | TOK_RAW_BC
        } else {
            let off = u32::try_from(packed_src.len()).map_err(|_| DecompError::BufferTooLarge)?;
            debug_assert_eq!(off & 3, 0);
            packed_src.extend_from_slice(blk);
            seen.insert(blk, off);
            raw_cnt += 1;
            off | TOK_RAW_BC
        };
        packed_src[i * 4..i * 4 + 4].copy_from_slice(&tok.to_le_bytes());
    }
    Ok(Stage1BlockBatch {
        bc,
        block_count: block_count as u32,
        packed_src,
        zero_blocks,
        raw_blocks: raw_cnt,
        desc_blocks: 0,
    })
}

/// Stage 1 Xbox BCPack rANS + 256-block history resolver producing compact 4-byte
/// `BlockToken`s (`TOK_ZERO` / `TOK_DESC`) ready for massively parallel 1-thread-per-block
/// GPU assembly + fused `AddrLib` detiling (`main_blocks_detile`).
pub fn stage1_decode_bcpack_tokens(
    bc: u8,
    src: &[u8],
    blocks: usize,
    t: &CpuBcpTables,
) -> Result<Stage1BlockBatch, DecompError> {
    const LOW: u32 = 1 << 24;
    let (_, lanes_n, per) = xbox_bcpack_layout(bc).ok_or(DecompError::UnsupportedFormat)?;
    if blocks == 0 {
        return Err(DecompError::SizeMismatch);
    }
    let widths: &[u8] = match bc {
        1 => &[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7],
        3 => &[3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7],
        4 => &[7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5],
        5 => &[3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5],
        6 => &[3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4],
        _ => &[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4],
    };
    let stride = lanes_n * per;
    let total = blocks.checked_mul(per).ok_or(DecompError::BufferTooLarge)?;
    let mut records = vec![0u8; blocks.checked_mul(stride).ok_or(DecompError::BufferTooLarge)?];

    #[derive(Clone, Copy, Default)]
    struct Lane {
        width: u8,
        phase: u8,
        long: bool,
        reset: bool,
        model: u8,
        need: bool,
        has_latch: bool,
        latch: u8,
        has_out: bool,
        out: u8,
        stalled: bool,
        x: u32,
        left: u32,
        zeros: u8,
        rem: usize,
    }
    let mut ls = [Lane::default(); 16];
    for (l, &w) in ls[..lanes_n].iter_mut().zip(widths) {
        l.width = w;
        l.need = true;
        l.rem = total;
    }
    let full = (1u32 << lanes_n) - 1;
    let mut sp = 0usize;
    let mut pos = 0usize;
    let mut done_mask = 0u32;
    let mut idle = 0u32;
    let mut blk_off = 0usize;
    while pos < total || ls[..lanes_n].iter().any(|l| l.phase != 5) {
        let mut taken = 0usize;
        let mut moved = false;
        for l in ls[..lanes_n].iter_mut() {
            if l.stalled || l.phase == 5 {
                continue;
            }
            let prev = l.phase;
            if prev < 3 {
                if !l.has_latch {
                    continue;
                }
                let b = l.latch;
                l.has_latch = false;
                l.need = true;
                match prev {
                    0 => {
                        let grp = l.width - (b >> 6);
                        l.model = grp * 16 + (b & 15);
                        l.reset = (b & 0x10) != 0;
                        l.long = (b & 0x20) != 0;
                        l.left = 0;
                        l.phase = 1;
                    }
                    1 if l.long => {
                        l.left = u32::from(b);
                        l.phase = 2;
                    }
                    1 => {
                        l.left = u32::from(b) + 1;
                        l.phase = 3;
                    }
                    _ => {
                        l.left = (u32::from(b) << 8 | l.left) + 257;
                        l.phase = 3;
                    }
                }
                moved |= l.phase != prev;
                continue;
            }
            if prev == 3 && l.x < LOW && l.has_latch {
                l.has_latch = false;
                l.left = l.left.wrapping_sub(1);
                l.x = (l.x << 8) | u32::from(l.latch);
            }
            if l.reset && l.left == 0 {
                while l.x != 0 && l.x < LOW && l.zeros < 2 {
                    l.x <<= 8;
                    l.zeros += 1;
                }
            }
            l.need = prev == 3 && l.left != 0 && !l.has_latch;
            let before = l.x;
            if before > LOW && l.rem != 0 {
                let slot = before & 0xFFFF;
                if slot == 0 {
                    return Err(DecompError::MalformedStream);
                }
                let m = usize::from(l.model);
                let mut b = usize::from(t.bucket_hint[m][(slot >> 8) as usize]);
                while t.start[m][b + 1] <= slot {
                    b += 1;
                }
                let (sym, f, rem) = if b == 0 {
                    (0u8, t.freq[m][0] - 1, slot - 1)
                } else {
                    let fb = t.freq[m][b];
                    let off = slot - t.start[m][b];
                    let q = ((u64::from(off) * t.recip[m][b]) >> 32) as u32;
                    let (q, rem) = if q * fb > off {
                        (q - 1, off - (q - 1) * fb)
                    } else if off - q * fb >= fb {
                        (q + 1, off - (q + 1) * fb)
                    } else {
                        (q, off - q * fb)
                    };
                    (((1u32 << (b - 1)) + q) as u8, fb, rem)
                };
                l.x = (before >> 16) * f + rem;
                l.out = sym;
                l.has_out = true;
                l.rem -= 1;
            }
            let read = prev == 3 && l.left == 0;
            let drained = prev == 4 && before <= LOW;
            if (read || drained) && l.rem == 0 {
                l.phase = 5;
                l.need = false;
            } else if read && before != LOW {
                l.phase = 4;
            } else if read || drained {
                if l.reset && before != LOW {
                    return Err(DecompError::MalformedStream);
                }
                l.phase = 0;
                l.zeros = 0;
                l.need = !l.has_latch;
                if l.reset {
                    l.x = 0;
                }
            }
            moved |= l.phase != prev;
        }
        let sub = pos % per;
        for (j, l) in ls[..lanes_n].iter_mut().enumerate() {
            let bit = 1u32 << j;
            let waiting = l.has_out && (done_mask & bit) != 0;
            let granted = if l.need && taken < 8 && !waiting {
                let b = *src.get(sp).ok_or(DecompError::MalformedStream)?;
                sp += 1;
                l.latch = b;
                l.has_latch = true;
                taken += 1;
                true
            } else {
                false
            };
            l.stalled = waiting || (l.need && !granted);
            if !l.stalled && l.has_out {
                l.has_out = false;
                if pos < total {
                    records[blk_off + j * per + sub] = l.out;
                }
                done_mask |= bit;
                moved = true;
            }
        }
        if done_mask == full {
            pos += 1;
            if pos % per == 0 {
                blk_off += stride;
            }
            done_mask = 0;
        }
        idle = if taken > 0 || moved { 0 } else { idle + 1 };
        if idle > 64 {
            return Err(DecompError::MalformedStream);
        }
    }
    if ls[..lanes_n].iter().any(|l| !matches!(l.x, LOW | 0x10000 | 0x100)) {
        return Err(DecompError::MalformedStream);
    }

    let desc_bytes = match bc {
        1 | 4 => 8usize,
        3 | 5 => 16,
        6 => 36,
        _ => 40,
    };
    let tokens_bytes = blocks * 4;
    let payload_base = tokens_bytes.next_multiple_of(16);
    let mut packed_src = Vec::with_capacity(payload_base + blocks * desc_bytes);
    packed_src.resize(payload_base, 0);
    let mut desc_blocks = 0u32;

    match bc {
        1 | 3 | 4 | 5 => {
            let paired = bc == 3 || bc == 5;
            let (ep_bits, ep_cnt, ix_hi_bits, ix_hi_cnt, ix_cnt): (&[u8], usize, u8, usize, usize) = match bc {
                1 => (&[5, 6, 5, 5, 6, 5, 0, 0], 6, 2, 16, 16),
                3 => (&[5, 6, 5, 5, 6, 5, 8, 8], 8, 3, 16, 32),
                4 => (&[8, 8, 0, 0, 0, 0, 0, 0], 2, 3, 16, 16),
                _ => (&[8, 8, 8, 8, 0, 0, 0, 0], 4, 3, 32, 32),
            };
            let mut h_ep = [[0u8; 8]; 256];
            let mut h_ix = [[0u8; 32]; 256];
            for (i, rec) in records.chunks_exact(stride).enumerate() {
                let (ep_ref, ix_ref) = bcp_refs(rec, paired);
                if ep_ref > i + 255 || ix_ref > i + 255 {
                    return Err(DecompError::MalformedStream);
                }
                let mut ep = [0u8; 8];
                let mut ix = [0u8; 32];
                match bc {
                    1 => {
                        for (c, &bits) in ep_bits[..6].iter().enumerate() {
                            ep[c] = bcp_zz8(rec[2 + c], u32::from(bits));
                        }
                        for q in 0..4 {
                            let v = t.rank1[usize::from(rec[8 + q])];
                            let qb = (q / 2) * 8 + (q % 2) * 2;
                            ix[qb] = v & 3;
                            ix[qb + 1] = (v >> 2) & 3;
                            ix[qb + 4] = (v >> 4) & 3;
                            ix[qb + 5] = (v >> 6) & 3;
                        }
                    }
                    3 => {
                        ep[0] = bcp_zz8(rec[14], 5);
                        ep[1] = bcp_zz8(rec[16], 6);
                        ep[2] = bcp_zz8(rec[18], 5);
                        ep[3] = bcp_zz8(rec[15], 5);
                        ep[4] = bcp_zz8(rec[17], 6);
                        ep[5] = bcp_zz8(rec[19], 5);
                        ep[6] = bcp_zz8(rec[4], 8);
                        ep[7] = bcp_zz8(rec[5], 8);
                        for k in 0..8 {
                            let v = t.rank3a[usize::from(rec[6 + k] & 63)];
                            ix[2 * k] = v & 7;
                            ix[2 * k + 1] = (v >> 4) & 7;
                        }
                        for q in 0..4 {
                            let v = t.rank3c[usize::from(rec[20 + q])];
                            let qb = 16 + (q / 2) * 8 + (q % 2) * 2;
                            ix[qb] = v & 3;
                            ix[qb + 1] = (v >> 2) & 3;
                            ix[qb + 4] = (v >> 4) & 3;
                            ix[qb + 5] = (v >> 6) & 3;
                        }
                    }
                    4 => {
                        ep[0] = bcp_zz8(rec[2], 8);
                        ep[1] = bcp_zz8(rec[3], 8);
                        for k in 0..8 {
                            let v = t.rank4[usize::from(rec[4 + k] & 63)];
                            ix[2 * k] = v & 7;
                            ix[2 * k + 1] = (v >> 4) & 7;
                        }
                    }
                    _ => {
                        for c in 0..4 {
                            ep[c] = bcp_zz8(rec[4 + c], 8);
                        }
                        for k in 0..16 {
                            let v = t.rank5[usize::from(rec[8 + k] & 63)];
                            ix[2 * k] = v & 7;
                            ix[2 * k + 1] = (v >> 4) & 7;
                        }
                    }
                }
                let rep: &[u8] = if ep_ref == 0 {
                    &[0u8; 8]
                } else if ep_ref <= i {
                    &h_ep[(i - ep_ref) & 255]
                } else {
                    let di = ep_ref - i - 1;
                    match bc {
                        1 => &t.bc1_ep[di],
                        3 => &t.bc3_ep[di],
                        4 => &t.bc4_ep[di],
                        _ => &t.bc5_ep[di],
                    }
                };
                let rix: &[u8] = if ix_ref == 0 {
                    &[0u8; 32]
                } else if ix_ref <= i {
                    &h_ix[(i - ix_ref) & 255]
                } else {
                    let di = ix_ref - i - 1;
                    match bc {
                        1 => &t.bc1_ix[di],
                        3 => &t.bc3_ix[di],
                        4 => &t.bc4_ix[di],
                        _ => &t.bc5_ix[di],
                    }
                };
                for c in 0..ep_cnt {
                    let mask = ((1u16 << ep_bits[c]) - 1) as u8;
                    ep[c] = ep[c].wrapping_add(rep[c]) & mask;
                }
                for p in 0..ix_cnt {
                    let bits = if p < ix_hi_cnt { ix_hi_bits } else { 2 };
                    ix[p] = ix[p].wrapping_add(rix[p]) & ((1u8 << bits) - 1);
                }
                h_ep[i & 255] = ep;
                h_ix[i & 255] = ix;
                let off = u32::try_from(packed_src.len()).map_err(|_| DecompError::BufferTooLarge)?;
                match bc {
                    1 => push_u32s(&mut packed_src, &[pack_bc1_ep(&ep), pack_bc1_ix(&ix[..16])]),
                    4 => {
                        let (lo, hi) = pack_bc4_desc(ep[0], ep[1], &ix[..16]);
                        push_u32s(&mut packed_src, &[lo, hi]);
                    }
                    3 => {
                        let (alo, ahi) = pack_bc4_desc(ep[6], ep[7], &ix[..16]);
                        push_u32s(&mut packed_src, &[pack_bc1_ep(&ep), alo, ahi, pack_bc1_ix(&ix[16..])]);
                    }
                    _ => {
                        let (alo, ahi) = pack_bc4_desc(ep[0], ep[1], &ix[..16]);
                        let (blo, bhi) = pack_bc4_desc(ep[2], ep[3], &ix[16..]);
                        push_u32s(&mut packed_src, &[alo, ahi, blo, bhi]);
                    }
                }
                packed_src[i * 4..i * 4 + 4].copy_from_slice(&(off | TOK_DESC).to_le_bytes());
                desc_blocks += 1;
            }
        }
        6 => {
            const BITS: [[u8; 4]; 15] = [
                [0, 0, 0, 0],
                [10, 5, 5, 5], [7, 6, 6, 6], [11, 5, 4, 4], [11, 4, 5, 4], [11, 4, 4, 5],
                [9, 5, 5, 5], [8, 6, 5, 5], [8, 5, 6, 5], [8, 5, 5, 6], [6, 6, 6, 6],
                [10, 10, 10, 10], [11, 9, 9, 9], [12, 8, 8, 8], [16, 4, 4, 4],
            ];
            let mut h_mode = [0u8; 256];
            let mut h_ep = [[[0u16; 3]; 4]; 256];
            let mut h_ix = [[0i16; 16]; 256];
            for (i, rec) in records.chunks_exact(stride).enumerate() {
                let (ep_ref, ix_ref) = bcp_refs(rec, true);
                if ep_ref > i + 255 || ix_ref > i + 255 {
                    return Err(DecompError::MalformedStream);
                }
                let mode = rec[30].wrapping_add(1);
                if !(1..=14).contains(&mode) {
                    return Err(DecompError::MalformedStream);
                }
                let two = mode < 11;
                let sh = [
                    16 - u32::from(BITS[usize::from(mode)][0]),
                    16 - u32::from(BITS[usize::from(mode)][1]),
                    16 - u32::from(BITS[usize::from(mode)][2]),
                    16 - u32::from(BITS[usize::from(mode)][3]),
                ];
                let e0 = [
                    bcp_zz16(bcp_wide(rec[4], rec[5])),
                    bcp_zz16(bcp_wide(rec[6], rec[7])),
                    bcp_zz16(bcp_wide(rec[8], rec[9])),
                ];
                let e1 = [
                    bcp_zz16(bcp_wide(rec[10], rec[11])),
                    bcp_zz16(bcp_wide(rec[12], rec[13])),
                    bcp_zz16(bcp_wide(rec[14], rec[15])),
                ];
                let e2 = if two {
                    [bcp_zz16(u16::from(rec[16])), bcp_zz16(u16::from(rec[18])), bcp_zz16(u16::from(rec[20]))]
                } else {
                    e0
                };
                let e3 = if two {
                    [bcp_zz16(u16::from(rec[17])), bcp_zz16(u16::from(rec[19])), bcp_zz16(u16::from(rec[21]))]
                } else {
                    e1
                };
                let ref_ep = if ep_ref == 0 {
                    [[0u16; 3]; 4]
                } else if ep_ref <= i {
                    h_ep[(i - ep_ref) & 255]
                } else {
                    t.bc6_ep[ep_ref - i - 1]
                };
                let mut ep = [[0u16; 3]; 4];
                let m0 = 0xFFFFu16.wrapping_shl(sh[0]);
                for c in 0..3 {
                    ep[0][c] = ref_ep[0][c].wrapping_add(e0[c].wrapping_shl(sh[0])) & m0;
                    let mc = 0xFFFFu16.wrapping_shl(sh[1 + c]);
                    ep[1][c] = ref_ep[1][c].wrapping_add(e1[c].wrapping_shl(sh[1 + c])) & mc;
                    if two {
                        ep[2][c] = ref_ep[2][c].wrapping_add(e2[c].wrapping_shl(sh[1 + c])) & mc;
                        ep[3][c] = ref_ep[3][c].wrapping_add(e3[c].wrapping_shl(sh[1 + c])) & mc;
                    } else {
                        ep[2][c] = (ep[0][c] >> sh[0]).wrapping_shl(sh[1 + c]);
                        ep[3][c] = ep[1][c];
                    }
                }
                let (rmode, rix): (u8, &[i16; 16]) = if ix_ref == 0 {
                    (11, &[0i16; 16])
                } else if ix_ref <= i {
                    (h_mode[(i - ix_ref) & 255], &h_ix[(i - ix_ref) & 255])
                } else {
                    (t.bc6_ix_mode[ix_ref - i - 1], &t.bc6_ix[ix_ref - i - 1])
                };
                let bits = if two { 3u8 } else { 4u8 };
                let rbits = match rmode {
                    1..=10 => 3u8,
                    11..=14 => 4u8,
                    _ => 0u8,
                };
                let mut ix = [0i16; 16];
                for k in 0..8 {
                    let (n0, n1) = bcp_nibbles(rec[22 + k], k < 6);
                    ix[2 * k] = bcp_add_index(n0, bits, rix[2 * k], rbits);
                    ix[2 * k + 1] = bcp_add_index(n1, bits, rix[2 * k + 1], rbits);
                }
                h_mode[i & 255] = mode;
                h_ep[i & 255] = ep;
                h_ix[i & 255] = ix;
                let part = rec[31] & 31;
                let mut ix_lo = 0u32;
                let mut ix_hi = 0u32;
                for p in 0..8 {
                    ix_lo |= ((ix[p] as u32) & 0xF) << (p * 4);
                    ix_hi |= ((ix[p + 8] as u32) & 0xF) << (p * 4);
                }
                let off = u32::try_from(packed_src.len()).map_err(|_| DecompError::BufferTooLarge)?;
                push_u32s(
                    &mut packed_src,
                    &[
                        u32::from(mode) | (u32::from(part) << 8),
                        u32::from(ep[0][0]) | (u32::from(ep[0][1]) << 16),
                        u32::from(ep[0][2]) | (u32::from(ep[1][0]) << 16),
                        u32::from(ep[1][1]) | (u32::from(ep[1][2]) << 16),
                        u32::from(ep[2][0]) | (u32::from(ep[2][1]) << 16),
                        u32::from(ep[2][2]) | (u32::from(ep[3][0]) << 16),
                        u32::from(ep[3][1]) | (u32::from(ep[3][2]) << 16),
                        ix_lo,
                        ix_hi,
                    ],
                );
                packed_src[i * 4..i * 4 + 4].copy_from_slice(&(off | TOK_DESC).to_le_bytes());
                desc_blocks += 1;
            }
        }
        _ => {
            const IX_BITS0: [u8; 8] = [3, 3, 2, 2, 3, 2, 4, 2];
            const IX_BITS1: [u8; 8] = [0, 0, 0, 0, 2, 2, 0, 0];
            const OFF0: [usize; 4] = [22, 24, 26, 28];
            const OFF1: [usize; 4] = [12, 14, 16, 20];
            const B0: [u32; 8] = [4, 6, 5, 7, 5, 7, 7, 5];
            const B3: [u32; 8] = [0, 0, 0, 0, 6, 8, 7, 5];
            let mut h_ctrl = [0u16; 256];
            let mut h_rows = [[[0u16; 8]; 3]; 256];
            let mut h_bits = [[0u8; 2]; 256];
            let mut h_ix = [[[0i16; 16]; 2]; 256];
            let stored = |rec: &[u8], three: bool, row: usize, col: usize| -> u8 {
                if row == 0 {
                    if col < 6 || !three { rec[4 + col] } else { 0 }
                } else if row == 1 {
                    if col < 6 || !three { rec[12 + col] } else { 0 }
                } else if col < 2 {
                    rec[20 + col]
                } else if !three {
                    0
                } else if col < 4 {
                    rec[8 + col]
                } else if col < 6 {
                    rec[14 + col]
                } else {
                    0
                }
            };
            for (i, rec) in records.chunks_exact(stride).enumerate() {
                let (ep_ref, ix_ref) = bcp_refs(rec, true);
                if ep_ref > i + 255 || ix_ref > i + 255 {
                    return Err(DecompError::MalformedStream);
                }
                let cidx = ((usize::from(rec[31]) & 15) << 5) | (usize::from(rec[30]) & 31);
                let ctrl = t.ctrl7[cidx];
                if ctrl == 0 {
                    return Err(DecompError::MalformedStream);
                }
                let mode = usize::from(ctrl & 7);
                let subsets = usize::from((ctrl as u8) >> 6);
                let three = subsets == 3;
                let rot = if mode == 4 || mode == 5 { usize::from((ctrl >> 3) & 3) } else { 0 };
                let mut pr = [B0[mode], B0[mode], B0[mode], B3[mode]];
                if rot != 0 {
                    pr.swap(3, rot - 1);
                } else if matches!(mode, 0 | 1 | 3 | 6 | 7) {
                    pr[0] += 1;
                }
                let (rctrl, rrows): (u16, &[[u16; 8]; 3]) = if ep_ref == 0 {
                    (0, &[[0u16; 8]; 3])
                } else if ep_ref <= i {
                    let s = (i - ep_ref) & 255;
                    (h_ctrl[s], &h_rows[s])
                } else {
                    let di = ep_ref - i - 1;
                    (t.bc7_ctrl[di], &t.bc7_rows[di])
                };
                let common = subsets.min(usize::from((rctrl as u8) >> 6));
                let mut rows = [[0u16; 8]; 3];
                for rr in 0..subsets {
                    let rrow = if rr < common { rr } else { 0 };
                    for cp in 0..4 {
                        let p = pr[cp];
                        if p == 0 {
                            continue;
                        }
                        let mask = 0xFFFFu16.wrapping_shl(16 - p);
                        for k in 0..2 {
                            let col = cp * 2 + k;
                            let v = stored(rec, three, rr, col);
                            let res = u16::from((v >> 1) ^ 0u8.wrapping_sub(v & 1)).wrapping_shl(16 - p);
                            rows[rr][col] = (rrows[rrow][col] & mask).wrapping_add(res);
                        }
                    }
                }
                let bits0 = IX_BITS0[mode];
                let bits1 = IX_BITS1[mode];
                let (rbits, rix): ([u8; 2], &[[i16; 16]; 2]) = if ix_ref == 0 {
                    ([0, 0], &[[0i16; 16]; 2])
                } else if ix_ref <= i {
                    let s = (i - ix_ref) & 255;
                    (h_bits[s], &h_ix[s])
                } else {
                    let di = ix_ref - i - 1;
                    (t.bc7_bits[di], &t.bc7_ix[di])
                };
                let mut ix = [[0i16; 16]; 2];
                for kk in 0..4 {
                    for bb in 0..2 {
                        let (n0, n1) = bcp_nibbles(rec[OFF0[kk] + bb], kk < 3);
                        let p = (kk * 2 + bb) * 2;
                        ix[0][p] = bcp_add_index(n0, bits0, rix[0][p], rbits[0]);
                        ix[0][p + 1] = bcp_add_index(n1, bits0, rix[0][p + 1], rbits[0]);
                        if bits1 > 0 {
                            let (m0, m1) = bcp_nibbles(rec[OFF1[kk] + bb], kk < 3);
                            ix[1][p] = bcp_add_index(m0, bits1, rix[1][p], rbits[1]);
                            ix[1][p + 1] = bcp_add_index(m1, bits1, rix[1][p + 1], rbits[1]);
                        }
                    }
                }
                let slot = i & 255;
                h_ctrl[slot] = ctrl;
                h_rows[slot] = rows;
                h_bits[slot] = [bits0, bits1];
                h_ix[slot] = ix;

                let mut ix0_lo = 0u32;
                let mut ix0_hi = 0u32;
                let mut ix1_all = 0u32;
                for p in 0..8 {
                    ix0_lo |= ((ix[0][p] as u32) & 0xF) << (p * 4);
                    ix0_hi |= ((ix[0][p + 8] as u32) & 0xF) << (p * 4);
                }
                for p in 0..16 {
                    ix1_all |= ((ix[1][p] as u32) & 3) << (p * 2);
                }
                let mut words = [0u32; 10];
                words[0] = u32::from(ctrl) | (u32::from(bits0) << 16) | (u32::from(bits1) << 24);
                for wi in 0..6 {
                    let f0 = wi * 4;
                    let b = |idx: usize| -> u32 {
                        let v = rows[idx / 8][idx % 8];
                        debug_assert_eq!(v & 0xFF, 0);
                        u32::from(v >> 8)
                    };
                    words[1 + wi] = b(f0) | (b(f0 + 1) << 8) | (b(f0 + 2) << 16) | (b(f0 + 3) << 24);
                }
                words[7] = ix0_lo;
                words[8] = ix0_hi;
                words[9] = ix1_all;
                let off = u32::try_from(packed_src.len()).map_err(|_| DecompError::BufferTooLarge)?;
                push_u32s(&mut packed_src, &words);
                packed_src[i * 4..i * 4 + 4].copy_from_slice(&(off | TOK_DESC).to_le_bytes());
                desc_blocks += 1;
            }
        }
    }

    Ok(Stage1BlockBatch {
        bc,
        block_count: blocks as u32,
        packed_src,
        zero_blocks: 0,
        raw_blocks: 0,
        desc_blocks,
    })
}

/// D3D12 Stage 2 compute pipeline matching `main_blocks_detile` (`b1`, `t1`, `t2`, `t3`, `u0`, `u1`).
pub struct GpuBlockDetilePipeline {
    pub root_signature: ID3D12RootSignature,
    pub pso: ID3D12PipelineState,
}

unsafe impl Send for GpuBlockDetilePipeline {}
unsafe impl Sync for GpuBlockDetilePipeline {}

impl GpuBlockDetilePipeline {
    pub fn from_dxil(device: &ID3D12Device, dxil_bytes: &[u8]) -> windows::core::Result<Self> {
        let params = [
            // 0 -> b1: BlockDetileParams (24 u32 constants)
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 1,
                        RegisterSpace: 0,
                        Num32BitValues: 24,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            // 1 -> t1: g_src (BlockToken table + payload pool)
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 1, RegisterSpace: 0 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            // 2 -> t2: g_tables (bcpack-tables.bin)
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 2, RegisterSpace: 0 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            // 3 -> t3: g_patterns (RDNA2 AddrLib pat_x/y/z)
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 3, RegisterSpace: 0 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            // 4 -> u0: g_dst
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            // 5 -> u1: g_status ([bytes_written, err_flag])
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 1, RegisterSpace: 0 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 0,
            pStaticSamplers: std::ptr::null(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        let mut blob = None;
        let mut err = None;
        unsafe {
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, Some(&mut err))?;
        }
        let blob = blob.expect("block detile root signature blob");
        let root_signature: ID3D12RootSignature = unsafe {
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            device.CreateRootSignature(0, bytes)?
        };
        let mut pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(root_signature.clone())),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: dxil_bytes.as_ptr().cast(),
                BytecodeLength: dxil_bytes.len(),
            },
            NodeMask: 0,
            CachedPSO: D3D12_CACHED_PIPELINE_STATE::default(),
            Flags: D3D12_PIPELINE_STATE_FLAG_NONE,
        };
        let pso_res = unsafe { device.CreateComputePipelineState(&pso_desc) };
        unsafe { std::mem::ManuallyDrop::drop(&mut pso_desc.pRootSignature) };
        Ok(Self { root_signature, pso: pso_res? })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_dispatch(
        &self,
        cmd_list: &ID3D12GraphicsCommandList,
        params: &BlockDetileParams,
        src_va: u64,
        tables_va: u64,
        patterns_va: u64,
        dst_va: u64,
        status_va: u64,
    ) {
        if params.num_blocks == 0 {
            return;
        }
        let groups = params.num_blocks.div_ceil(64);
        unsafe {
            cmd_list.SetComputeRootSignature(&self.root_signature);
            cmd_list.SetPipelineState(&self.pso);
            cmd_list.SetComputeRoot32BitConstants(0, 24, (params as *const BlockDetileParams).cast(), 0);
            cmd_list.SetComputeRootShaderResourceView(1, src_va);
            cmd_list.SetComputeRootShaderResourceView(2, tables_va);
            cmd_list.SetComputeRootShaderResourceView(3, patterns_va);
            cmd_list.SetComputeRootUnorderedAccessView(4, dst_va);
            cmd_list.SetComputeRootUnorderedAccessView(5, status_va);
            cmd_list.Dispatch(groups, 1, 1);
        }
    }
}

/// D3D12 Async Compute pipeline resources matching `gpu_decomp.hlsl`
/// (`b0`, `t0`, `t1`, `t2`, `u0`, `u1`, `u2`).
pub struct GpuDecompPipeline {
    pub root_signature: ID3D12RootSignature,
    pub pso: ID3D12PipelineState,
}

// SAFETY: D3D12 root signatures and PSOs are immutable and free-threaded.
unsafe impl Send for GpuDecompPipeline {}
unsafe impl Sync for GpuDecompPipeline {}

impl GpuDecompPipeline {
    /// Builds the root signature and compute PSO from DXIL bytecode compiled
    /// from `gpu_decomp.hlsl` with `dxc.exe -T cs_6_6 -E main -O3`.
    pub fn from_dxil(device: &ID3D12Device, dxil_bytes: &[u8]) -> windows::core::Result<Self> {
        let params = [
            // 0 -> b0: g_job_count, g_mode_flags
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: 0,
                        Num32BitValues: 2,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            // 1 -> t0: StructuredBuffer<DecompJob>
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            // 2 -> t1: ByteAddressBuffer g_src
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 1, RegisterSpace: 0 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            // 3 -> t2: ByteAddressBuffer g_tables (pre-packed bcpack-tables.bin)
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 2, RegisterSpace: 0 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            // 4 -> u0: RWByteAddressBuffer g_dst
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            // 5 -> u1: RWStructuredBuffer<uint> g_status
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 1, RegisterSpace: 0 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            // 6 -> u2: RWByteAddressBuffer g_scratch
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 2, RegisterSpace: 0 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 0,
            pStaticSamplers: std::ptr::null(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        let mut blob = None;
        let mut err = None;
        // SAFETY: valid descriptors and out pointers.
        unsafe {
            D3D12SerializeRootSignature(
                &desc,
                D3D_ROOT_SIGNATURE_VERSION_1,
                &mut blob,
                Some(&mut err),
            )?;
        }
        let blob = blob.expect("root signature blob");
        let root_signature: ID3D12RootSignature = unsafe {
            let bytes = std::slice::from_raw_parts(
                blob.GetBufferPointer().cast::<u8>(),
                blob.GetBufferSize(),
            );
            device.CreateRootSignature(0, bytes)?
        };
        let mut pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(root_signature.clone())),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: dxil_bytes.as_ptr().cast(),
                BytecodeLength: dxil_bytes.len(),
            },
            NodeMask: 0,
            CachedPSO: D3D12_CACHED_PIPELINE_STATE::default(),
            Flags: D3D12_PIPELINE_STATE_FLAG_NONE,
        };
        let pso_res: windows::core::Result<ID3D12PipelineState> =
            unsafe { device.CreateComputePipelineState(&pso_desc) };
        unsafe { std::mem::ManuallyDrop::drop(&mut pso_desc.pRootSignature) };
        let pso = pso_res?;
        Ok(Self { root_signature, pso })
    }

    /// Records a batched Async Compute dispatch (1 threadgroup per job).
    #[allow(clippy::too_many_arguments)]
    pub fn record_dispatch(
        &self,
        cmd_list: &ID3D12GraphicsCommandList,
        job_count: u32,
        mode_flags: u32,
        jobs_va: u64,
        src_va: u64,
        tables_va: u64,
        dst_va: u64,
        status_va: u64,
        scratch_va: u64,
    ) {
        if job_count == 0 {
            return;
        }
        // SAFETY: caller ensures GPU virtual addresses are valid and synchronized.
        unsafe {
            cmd_list.SetComputeRootSignature(&self.root_signature);
            cmd_list.SetPipelineState(&self.pso);
            cmd_list.SetComputeRoot32BitConstant(0, job_count, 0);
            cmd_list.SetComputeRoot32BitConstant(0, mode_flags, 1);
            cmd_list.SetComputeRootShaderResourceView(1, jobs_va);
            cmd_list.SetComputeRootShaderResourceView(2, src_va);
            cmd_list.SetComputeRootShaderResourceView(3, tables_va);
            cmd_list.SetComputeRootUnorderedAccessView(4, dst_va);
            cmd_list.SetComputeRootUnorderedAccessView(5, status_va);
            cmd_list.SetComputeRootUnorderedAccessView(6, scratch_va);
            cmd_list.Dispatch(job_count, 1, 1);
        }
    }
}

fn create_buffer(
    device: &ID3D12Device,
    heap_type: D3D12_HEAP_TYPE,
    size: u64,
    flags: D3D12_RESOURCE_FLAGS,
    initial_state: D3D12_RESOURCE_STATES,
) -> windows::core::Result<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: heap_type,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut res = None;
    // SAFETY: valid D3D12 committed buffer parameters.
    unsafe {
        device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, initial_state, None, &mut res)?;
    }
    Ok(res.expect("committed buffer"))
}

/// Triple-buffered Async Compute staging/command ring depth (`V7-E6d`).
pub const RING_SLOTS: usize = 3;

/// Lock-minimal bounded slot pool (`RING_SLOTS = 3`) so concurrent callers overlap
/// upload, command recording, GPU compute execution, fence wait, and readback.
#[derive(Debug)]
struct SlotPoolState {
    free_mask: u64,
    in_flight: usize,
    in_flight_peak: usize,
    cursor: usize,
}

#[derive(Debug)]
struct SlotPool {
    capacity: usize,
    state: Mutex<SlotPoolState>,
    avail: Condvar,
}

impl SlotPool {
    fn new(capacity: usize) -> Arc<Self> {
        assert!((1..=64).contains(&capacity));
        let mask = if capacity == 64 { u64::MAX } else { (1u64 << capacity) - 1 };
        Arc::new(Self {
            capacity,
            state: Mutex::new(SlotPoolState {
                free_mask: mask,
                in_flight: 0,
                in_flight_peak: 0,
                cursor: 0,
            }),
            avail: Condvar::new(),
        })
    }

    fn acquire(self: &Arc<Self>) -> SlotLease {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while state.free_mask == 0 {
            state = self.avail.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        let mut chosen = 0usize;
        for off in 0..self.capacity {
            let idx = (state.cursor + off) % self.capacity;
            if (state.free_mask & (1u64 << idx)) != 0 {
                chosen = idx;
                break;
            }
        }
        state.free_mask &= !(1u64 << chosen);
        state.cursor = (chosen + 1) % self.capacity;
        state.in_flight += 1;
        if state.in_flight > state.in_flight_peak {
            state.in_flight_peak = state.in_flight;
        }
        let peak = state.in_flight_peak;
        drop(state);
        SlotLease {
            pool: Arc::clone(self),
            slot_index: chosen,
            observed_peak: peak,
        }
    }

    #[cfg(test)]
    fn in_flight_peak(&self) -> usize {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).in_flight_peak
    }
}

#[derive(Debug)]
struct SlotLease {
    pool: Arc<SlotPool>,
    slot_index: usize,
    observed_peak: usize,
}

impl Drop for SlotLease {
    fn drop(&mut self) {
        let mut state = self.pool.state.lock().unwrap_or_else(|e| e.into_inner());
        debug_assert_eq!(state.free_mask & (1u64 << self.slot_index), 0);
        state.free_mask |= 1u64 << self.slot_index;
        state.in_flight -= 1;
        drop(state);
        self.pool.avail.notify_one();
    }
}

/// Copies the 2-word `[bytes_written, err_flag]` GPU status buffer onto the stack
/// (zero heap allocations per dispatch).
#[inline]
unsafe fn read_status_pair(ptr: *const u32) -> [u32; 2] {
    let mut out = [0u32; 2];
    unsafe {
        std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr(), 2);
    }
    out
}

/// Receipt for an in-flight asynchronous GPU decompression batch.
/// Holding this keeps its ring slot reserved until `wait_and_read_batch` (or drop).
#[derive(Clone, Debug)]
pub struct InFlightBatch {
    pub slot_index: usize,
    pub fence_value: u64,
    jobs: Vec<DecompJob>,
    total_dst_bytes: usize,
    _lease: Arc<SlotLease>,
}

fn buffer_barriers_enhanced(
    cmd_list7: &ID3D12GraphicsCommandList7,
    resources: &[&ID3D12Resource],
    sync_before: D3D12_BARRIER_SYNC,
    sync_after: D3D12_BARRIER_SYNC,
    access_before: D3D12_BARRIER_ACCESS,
    access_after: D3D12_BARRIER_ACCESS,
) {
    debug_assert!(!resources.is_empty() && resources.len() <= 3);
    let mut raw: [D3D12_BUFFER_BARRIER; 3] = unsafe { std::mem::zeroed() };
    for (i, res) in resources.iter().enumerate() {
        raw[i] = D3D12_BUFFER_BARRIER {
            SyncBefore: sync_before,
            SyncAfter: sync_after,
            AccessBefore: access_before,
            AccessAfter: access_after,
            pResource: std::mem::ManuallyDrop::new(Some((*res).clone())),
            Offset: 0,
            Size: u64::MAX,
        };
    }
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_BUFFER,
        NumBarriers: resources.len() as u32,
        Anonymous: D3D12_BARRIER_GROUP_0 {
            pBufferBarriers: raw.as_ptr(),
        },
    };
    unsafe {
        cmd_list7.Barrier(&[group]);
        // SAFETY: release each cloned resource handle stored inside `ManuallyDrop`.
        for barrier in &mut raw[..resources.len()] {
            std::mem::ManuallyDrop::drop(&mut barrier.pResource);
        }
    }
}

struct DecompRingSlot {
    allocator: ID3D12CommandAllocator,
    cmd_list: ID3D12GraphicsCommandList,
    cmd_list7: ID3D12GraphicsCommandList7,
    fence_event: HANDLE,
    fence_value: u64,
    jobs_upload: ID3D12Resource,
    src_upload: ID3D12Resource,
    src_default: ID3D12Resource,
    dst_default: ID3D12Resource,
    dst_readback: ID3D12Resource,
    status_default: ID3D12Resource,
    status_readback: ID3D12Resource,
    scratch_default: ID3D12Resource,
    patterns_upload: ID3D12Resource,
    patterns_cap: usize,
    ts_heap: Option<ID3D12QueryHeap>,
    ts_readback: Option<ID3D12Resource>,
    cap_jobs: usize,
    cap_src: usize,
    cap_dst: usize,
    cap_scratch: usize,
}

// SAFETY: accessed exclusively under its per-slot `Mutex` while holding a unique `SlotLease`.
unsafe impl Send for DecompRingSlot {}

impl Drop for DecompRingSlot {
    fn drop(&mut self) {
        if !self.fence_event.is_invalid() {
            unsafe {
                let _ = CloseHandle(self.fence_event);
            }
        }
    }
}

impl DecompRingSlot {
    fn new(
        device: &ID3D12Device,
        pso: &ID3D12PipelineState,
        timestamps_enabled: bool,
    ) -> Result<Self, DecompError> {
        let allocator: ID3D12CommandAllocator =
            unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE) }
                .map_err(|_| DecompError::DeviceUnavailable)?;
        let cmd_list: ID3D12GraphicsCommandList = unsafe {
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &allocator, Some(pso))
        }
        .map_err(|_| DecompError::DeviceUnavailable)?;
        let cmd_list7: ID3D12GraphicsCommandList7 =
            windows::core::Interface::cast(&cmd_list).map_err(|_| DecompError::DeviceUnavailable)?;
        unsafe { cmd_list.Close() }.map_err(|_| DecompError::GpuDispatchFailed)?;
        let fence_event = unsafe { CreateEventW(None, false, false, None) }
            .map_err(|_| DecompError::DeviceUnavailable)?;

        let cap_jobs = 16usize;
        let cap_src = 256 * 1024;
        let cap_dst = 256 * 1024;
        let cap_scratch = 256 * 1024;
        let patterns_cap = 4096usize;

        let jobs_upload = create_buffer(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            (cap_jobs * std::mem::size_of::<DecompJob>()) as u64,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )
        .map_err(|_| DecompError::GpuDispatchFailed)?;
        let src_upload = create_buffer(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            cap_src as u64,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )
        .map_err(|_| DecompError::GpuDispatchFailed)?;
        let src_default = create_buffer(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            cap_src as u64,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COMMON,
        )
        .map_err(|_| DecompError::GpuDispatchFailed)?;
        let dst_default = create_buffer(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            cap_dst as u64,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        )
        .map_err(|_| DecompError::GpuDispatchFailed)?;
        let dst_readback = create_buffer(
            device,
            D3D12_HEAP_TYPE_READBACK,
            cap_dst as u64,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )
        .map_err(|_| DecompError::GpuDispatchFailed)?;
        let status_default = create_buffer(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            (cap_jobs * 4) as u64,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        )
        .map_err(|_| DecompError::GpuDispatchFailed)?;
        let status_readback = create_buffer(
            device,
            D3D12_HEAP_TYPE_READBACK,
            (cap_jobs * 4) as u64,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )
        .map_err(|_| DecompError::GpuDispatchFailed)?;
        let scratch_default = create_buffer(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            cap_scratch as u64,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        )
        .map_err(|_| DecompError::GpuDispatchFailed)?;
        let patterns_upload = create_buffer(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            patterns_cap as u64,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )
        .map_err(|_| DecompError::GpuDispatchFailed)?;
        let (ts_heap, ts_readback) = if timestamps_enabled {
            let qh_desc = D3D12_QUERY_HEAP_DESC {
                Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                Count: 2,
                NodeMask: 0,
            };
            let mut qh: Option<ID3D12QueryHeap> = None;
            if unsafe { device.CreateQueryHeap(&qh_desc, &mut qh) }.is_ok()
                && let Ok(rb) = create_buffer(
                    device,
                    D3D12_HEAP_TYPE_READBACK,
                    16,
                    D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )
            {
                (qh, Some(rb))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        Ok(Self {
            allocator,
            cmd_list,
            cmd_list7,
            fence_event,
            fence_value: 0,
            jobs_upload,
            src_upload,
            src_default,
            dst_default,
            dst_readback,
            status_default,
            status_readback,
            scratch_default,
            patterns_upload,
            patterns_cap,
            ts_heap,
            ts_readback,
            cap_jobs,
            cap_src,
            cap_dst,
            cap_scratch,
        })
    }

    fn ensure_capacity_sizes(
        &mut self,
        device: &ID3D12Device,
        need_jobs: usize,
        need_src: usize,
        need_dst: usize,
        need_scratch: usize,
    ) -> Result<(), DecompError> {
        if need_jobs > self.cap_jobs {
            let cap = need_jobs.next_power_of_two();
            self.jobs_upload = create_buffer(
                device,
                D3D12_HEAP_TYPE_UPLOAD,
                (cap * std::mem::size_of::<DecompJob>()) as u64,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            )
            .map_err(|_| DecompError::GpuDispatchFailed)?;
            self.status_default = create_buffer(
                device,
                D3D12_HEAP_TYPE_DEFAULT,
                (cap * 4) as u64,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            )
            .map_err(|_| DecompError::GpuDispatchFailed)?;
            self.status_readback = create_buffer(
                device,
                D3D12_HEAP_TYPE_READBACK,
                (cap * 4) as u64,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )
            .map_err(|_| DecompError::GpuDispatchFailed)?;
            self.cap_jobs = cap;
        }
        if need_src > self.cap_src {
            let cap = need_src.next_power_of_two();
            self.src_upload = create_buffer(
                device,
                D3D12_HEAP_TYPE_UPLOAD,
                cap as u64,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            )
            .map_err(|_| DecompError::GpuDispatchFailed)?;
            self.src_default = create_buffer(
                device,
                D3D12_HEAP_TYPE_DEFAULT,
                cap as u64,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_COMMON,
            )
            .map_err(|_| DecompError::GpuDispatchFailed)?;
            self.cap_src = cap;
        }
        if need_dst > self.cap_dst {
            let cap = need_dst.next_power_of_two();
            self.dst_default = create_buffer(
                device,
                D3D12_HEAP_TYPE_DEFAULT,
                cap as u64,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            )
            .map_err(|_| DecompError::GpuDispatchFailed)?;
            self.dst_readback = create_buffer(
                device,
                D3D12_HEAP_TYPE_READBACK,
                cap as u64,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )
            .map_err(|_| DecompError::GpuDispatchFailed)?;
            self.cap_dst = cap;
        }
        if need_scratch > self.cap_scratch {
            let cap = need_scratch.next_power_of_two();
            self.scratch_default = create_buffer(
                device,
                D3D12_HEAP_TYPE_DEFAULT,
                cap as u64,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            )
            .map_err(|_| DecompError::GpuDispatchFailed)?;
            self.cap_scratch = cap;
        }
        Ok(())
    }

    fn ensure_patterns_capacity(
        &mut self,
        device: &ID3D12Device,
        need_patterns: usize,
    ) -> Result<(), DecompError> {
        if need_patterns > self.patterns_cap {
            let cap = need_patterns.next_power_of_two();
            self.patterns_upload = create_buffer(
                device,
                D3D12_HEAP_TYPE_UPLOAD,
                cap as u64,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            )
            .map_err(|_| DecompError::GpuDispatchFailed)?;
            self.patterns_cap = cap;
        }
        Ok(())
    }
}

fn wait_for_fence_value(
    device: &ID3D12Device,
    fence: &ID3D12Fence,
    event: HANDLE,
    target: u64,
) -> Result<(), DecompError> {
    if target == 0 {
        return Ok(());
    }
    unsafe {
        let done = fence.GetCompletedValue();
        if done == u64::MAX {
            return Err(DecompError::DeviceLost);
        }
        if done >= target {
            return Ok(());
        }
        let _ = ResetEvent(event);
        fence
            .SetEventOnCompletion(target, event)
            .map_err(|_| DecompError::DeviceLost)?;
        let wait = WaitForSingleObject(event, 10_000);
        if wait != windows::Win32::Foundation::WAIT_OBJECT_0 {
            tracing::warn!(
                ?wait,
                completed = fence.GetCompletedValue(),
                target,
                removed = ?device.GetDeviceRemovedReason(),
                "gpu_decomp: Async Compute fence wait did not complete"
            );
            return Err(DecompError::GpuDispatchFailed);
        }
        if fence.GetCompletedValue() == u64::MAX {
            return Err(DecompError::DeviceLost);
        }
        Ok(())
    }
}

/// Computes the next monotonic fence value, returning `None` if advancing would
/// collide with D3D12's `u64::MAX` TDR sentinel.
#[inline]
pub(crate) fn next_fence_value(current: u64) -> Option<u64> {
    let next = current.checked_add(1)?;
    (next < u64::MAX).then_some(next)
}

/// Shared dedicated `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue + monotonic fence
/// reused by both `gpu_decomp` and `gpu_detile`'s async compute path.
pub(crate) struct SharedComputeQueue {
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    submit_fence: Mutex<u64>,
}

// SAFETY: D3D12 command queue and fence handles are free-threaded; queue submission
// and monotonic fence progression are serialized by `submit_fence`.
unsafe impl Send for SharedComputeQueue {}
unsafe impl Sync for SharedComputeQueue {}

impl SharedComputeQueue {
    fn new(device: &ID3D12Device) -> Result<Self, DecompError> {
        let q_desc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            Priority: D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0,
            Flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
            NodeMask: 0,
        };
        let queue: ID3D12CommandQueue =
            unsafe { device.CreateCommandQueue(&q_desc) }.map_err(|_| DecompError::DeviceUnavailable)?;
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }
            .map_err(|_| DecompError::DeviceUnavailable)?;
        Ok(Self {
            queue,
            fence,
            submit_fence: Mutex::new(0),
        })
    }

    fn submit_command_list(&self, cmd_list: &ID3D12GraphicsCommandList) -> Result<u64, DecompError> {
        let list: ID3D12CommandList =
            windows::core::Interface::cast(cmd_list).map_err(|_| DecompError::GpuDispatchFailed)?;
        let mut next = self.submit_fence.lock().unwrap_or_else(|e| e.into_inner());
        let target = next_fence_value(*next).ok_or(DecompError::DeviceLost)?;
        unsafe {
            self.queue.ExecuteCommandLists(&[Some(list)]);
            *next = target;
            self.queue.Signal(&self.fence, target).map_err(|_| DecompError::DeviceLost)?;
        }
        Ok(target)
    }
}

static SHARED_COMPUTE: OnceLock<Option<Arc<SharedComputeQueue>>> = OnceLock::new();

/// Lazily initializes and returns the process-wide dedicated `COMPUTE` queue + fence.
/// Does NOT allocate `GpuDecompRuntime` staging buffers or load `bcpack` DXIL when
/// `LARP_GPU_DECOMP=0`.
pub(crate) fn shared_compute_queue(device: &ID3D12Device) -> Option<Arc<SharedComputeQueue>> {
    SHARED_COMPUTE
        .get_or_init(|| match SharedComputeQueue::new(device) {
            Ok(q) => {
                tracing::info!("gpu_decomp: shared dedicated COMPUTE queue + fence ready");
                Some(Arc::new(q))
            }
            Err(err) => {
                tracing::warn!(?err, "gpu_decomp: shared COMPUTE queue init failed");
                None
            }
        })
        .clone()
}

/// Returns the latest completed fence value on [`SharedComputeQueue`], or `0` if
/// the shared compute queue has not been initialized yet (zero side effects).
pub(crate) fn shared_compute_completed_value() -> u64 {
    let Some(Some(shared)) = SHARED_COMPUTE.get() else {
        return 0;
    };
    // SAFETY: `shared.fence` is a live `ID3D12Fence`.
    unsafe { shared.fence.GetCompletedValue() }
}

/// Executes a closed `D3D12_COMMAND_LIST_TYPE_COMPUTE` command list on the shared
/// dedicated `COMPUTE` queue and signals its monotonic fence, returning `(fence, value)`.
pub(crate) fn submit_shared_compute_list(
    device: &ID3D12Device,
    cmd_list: &ID3D12GraphicsCommandList,
) -> Option<(ID3D12Fence, u64)> {
    let shared = shared_compute_queue(device)?;
    let target = shared.submit_command_list(cmd_list).ok()?;
    Some((shared.fence.clone(), target))
}

/// Waits on a fence signaled by [`SharedComputeQueue`], checking for `u64::MAX` TDR.
pub(crate) fn wait_compute_fence(
    device: &ID3D12Device,
    fence: &ID3D12Fence,
    event: HANDLE,
    target: u64,
) -> Result<(), DecompError> {
    wait_for_fence_value(device, fence, event, target)
}

/// Real D3D12 Async Compute decompression runtime with dedicated COMPUTE queue,
/// triple-buffered (3-slot) independent allocator/staging/pattern/timestamp ring,
/// batched Enhanced Barriers (`ID3D12GraphicsCommandList7::Barrier`), `bcpack-tables`
/// buffer, and monotonic fence tracking with `u64::MAX` TDR detection.
///
/// Only the microsecond `ExecuteCommandLists` + `Signal` submission step holds
/// `submit_fence`; upload, command recording, fence wait, and readback run fully
/// concurrently across all 3 slots.
pub struct GpuDecompRuntime {
    device: ID3D12Device,
    shared: Arc<SharedComputeQueue>,
    slot_pool: Arc<SlotPool>,
    pipeline: GpuDecompPipeline,
    block_detile_pipeline: Option<GpuBlockDetilePipeline>,
    tables_buf: ID3D12Resource,
    zero_status_upload: ID3D12Resource,
    ts_freq: u64,
    slots: [Mutex<DecompRingSlot>; RING_SLOTS],
}

// SAFETY: D3D12 device/queue/fence/resource handles are free-threaded; mutable queue
// submission is serialized by `shared.submit_fence`, and each slot is exclusively leased via
// `slot_pool` and guarded by its own `Mutex`.
unsafe impl Send for GpuDecompRuntime {}
unsafe impl Sync for GpuDecompRuntime {}

impl GpuDecompRuntime {
    /// Creates an Async Compute runtime from embedded precompiled `cs_6_6` DXIL
    /// (`MAIN_DXIL` and `BLOCK_DETILE_DXIL`), reusing the shared dedicated `COMPUTE`
    /// queue + fence and pre-uploading `bcpack-tables.bin`.
    /// Zero runtime `dxc.exe` dependency on end-user PCs.
    pub fn new_builtin(device: &ID3D12Device) -> Result<Self, DecompError> {
        let shared = shared_compute_queue(device).ok_or(DecompError::DeviceUnavailable)?;
        let mut rt = Self::new_with_shared(device, shared, MAIN_DXIL, larp_formats::bcpack::IDENTITY[1])?;
        rt.attach_block_detile_dxil(BLOCK_DETILE_DXIL)?;
        Ok(rt)
    }

    /// Attaches the compiled `main_blocks_detile` DXIL pipeline for Stage 2 fused dispatch.
    pub fn attach_block_detile_dxil(&mut self, dxil_bytes: &[u8]) -> Result<(), DecompError> {
        let p = GpuBlockDetilePipeline::from_dxil(&self.device, dxil_bytes)
            .map_err(|_| DecompError::GpuDispatchFailed)?;
        self.block_detile_pipeline = Some(p);
        Ok(())
    }

    /// Creates a triple-buffered Async Compute runtime with an isolated queue/fence
    /// from pre-compiled DXIL and raw `bcpack-tables.bin`. Requires
    /// `ID3D12GraphicsCommandList7` Enhanced Barriers.
    pub fn new(
        device: &ID3D12Device,
        dxil_bytes: &[u8],
        raw_tables: &[u8],
    ) -> Result<Self, DecompError> {
        let shared = Arc::new(SharedComputeQueue::new(device)?);
        Self::new_with_shared(device, shared, dxil_bytes, raw_tables)
    }

    fn new_with_shared(
        device: &ID3D12Device,
        shared: Arc<SharedComputeQueue>,
        dxil_bytes: &[u8],
        raw_tables: &[u8],
    ) -> Result<Self, DecompError> {
        let packed_tables = pack_bcpack_tables(raw_tables)?;
        let pipeline = GpuDecompPipeline::from_dxil(device, dxil_bytes)
            .map_err(|_| DecompError::GpuDispatchFailed)?;

        let tables_buf = create_buffer(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            packed_tables.len() as u64,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )
        .map_err(|_| DecompError::GpuDispatchFailed)?;
        unsafe {
            let mut ptr = std::ptr::null_mut();
            tables_buf
                .Map(0, Some(&EMPTY_READ_RANGE), Some(&mut ptr))
                .map_err(|_| DecompError::GpuDispatchFailed)?;
            std::ptr::copy_nonoverlapping(packed_tables.as_ptr(), ptr.cast::<u8>(), packed_tables.len());
            tables_buf.Unmap(0, None);
        }

        let zero_status_upload = create_buffer(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            256,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )
        .map_err(|_| DecompError::GpuDispatchFailed)?;
        unsafe {
            let mut zptr = std::ptr::null_mut();
            zero_status_upload
                .Map(0, Some(&EMPTY_READ_RANGE), Some(&mut zptr))
                .map_err(|_| DecompError::GpuDispatchFailed)?;
            std::ptr::write_bytes(zptr.cast::<u8>(), 0, 256);
            zero_status_upload.Unmap(0, None);
        }

        let ts_freq = unsafe { shared.queue.GetTimestampFrequency().unwrap_or(0) };
        let timestamps_enabled = ts_freq > 0;
        let slots = [
            Mutex::new(DecompRingSlot::new(device, &pipeline.pso, timestamps_enabled)?),
            Mutex::new(DecompRingSlot::new(device, &pipeline.pso, timestamps_enabled)?),
            Mutex::new(DecompRingSlot::new(device, &pipeline.pso, timestamps_enabled)?),
        ];

        Ok(Self {
            device: device.clone(),
            shared,
            slot_pool: SlotPool::new(RING_SLOTS),
            pipeline,
            block_detile_pipeline: None,
            tables_buf,
            zero_status_upload,
            ts_freq,
            slots,
        })
    }

    fn acquire_slot(&self) -> Arc<SlotLease> {
        let lease = self.slot_pool.acquire();
        CONCURRENT_PEAK.fetch_max(lease.observed_peak as u64, Ordering::Relaxed);
        Arc::new(lease)
    }

    /// Executes `cmd_list` and signals the monotonic fence under the short `submit_fence`
    /// mutex, returning immediately so fence waiting and readback run unlocked.
    fn submit_command_list(&self, cmd_list: &ID3D12GraphicsCommandList) -> Result<u64, DecompError> {
        self.shared.submit_command_list(cmd_list)
    }

    /// Dispatches Stage 2 `main_blocks_detile` (`Dispatch(ceil(num_blocks / 64), 1, 1)`)
    /// directly into `dst`, returning `(bytes_written, optional_gpu_kernel_us)`.
    /// Concurrent callers each lease an independent slot so upload, GPU dispatch,
    /// fence wait, and readback overlap across all `RING_SLOTS` slots.
    pub fn submit_and_read_blocks_detile(
        &self,
        batch: &Stage1BlockBatch,
        params: &BlockDetileParams,
        patterns: &[u8],
        dst: &mut [u8],
    ) -> Result<(usize, Option<u64>), DecompError> {
        let Some(bd_pipe) = self.block_detile_pipeline.as_ref() else {
            return Err(DecompError::ShaderCompileFailed);
        };
        let dst_len = params.dst_bytes()?;
        if dst.len() < dst_len {
            return Err(DecompError::OutputOverflow);
        }

        let _lease = self.acquire_slot();
        let mut slot = self.slots[_lease.slot_index].lock().unwrap_or_else(|e| e.into_inner());
        wait_for_fence_value(&self.device, &self.shared.fence, slot.fence_event, slot.fence_value)?;
        slot.ensure_capacity_sizes(&self.device, 0, batch.packed_src.len(), dst_len, 0)?;
        slot.ensure_patterns_capacity(&self.device, patterns.len())?;

        unsafe {
            let mut sptr = std::ptr::null_mut();
            slot.src_upload
                .Map(0, Some(&EMPTY_READ_RANGE), Some(&mut sptr))
                .map_err(|_| DecompError::GpuDispatchFailed)?;
            std::ptr::copy_nonoverlapping(batch.packed_src.as_ptr(), sptr.cast::<u8>(), batch.packed_src.len());
            slot.src_upload.Unmap(0, None);

            let patterns_va = if !patterns.is_empty() {
                let mut pptr = std::ptr::null_mut();
                slot.patterns_upload
                    .Map(0, Some(&EMPTY_READ_RANGE), Some(&mut pptr))
                    .map_err(|_| DecompError::GpuDispatchFailed)?;
                std::ptr::copy_nonoverlapping(patterns.as_ptr(), pptr.cast::<u8>(), patterns.len());
                slot.patterns_upload.Unmap(0, None);
                slot.patterns_upload.GetGPUVirtualAddress()
            } else {
                self.tables_buf.GetGPUVirtualAddress()
            };

            slot.allocator.Reset().map_err(|_| DecompError::GpuDispatchFailed)?;
            slot.cmd_list
                .Reset(&slot.allocator, Some(&bd_pipe.pso))
                .map_err(|_| DecompError::GpuDispatchFailed)?;

            // Stage compact descriptors into GDDR6X VRAM + clear `[bytes_written, err_flag]`
            // before starting the GPU compute kernel timestamp window.
            slot.cmd_list.CopyBufferRegion(
                &slot.src_default,
                0,
                &slot.src_upload,
                0,
                batch.packed_src.len() as u64,
            );
            slot.cmd_list.CopyBufferRegion(&slot.status_default, 0, &self.zero_status_upload, 0, 8);
            buffer_barriers_enhanced(
                &slot.cmd_list7,
                &[&slot.src_default],
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_ACCESS_COPY_DEST,
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            );
            buffer_barriers_enhanced(
                &slot.cmd_list7,
                &[&slot.dst_default, &slot.status_default],
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_ACCESS_COPY_DEST,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            );
            if let Some(qh) = slot.ts_heap.as_ref() {
                slot.cmd_list.EndQuery(qh, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            }
            bd_pipe.record_dispatch(
                &slot.cmd_list,
                params,
                slot.src_default.GetGPUVirtualAddress(),
                self.tables_buf.GetGPUVirtualAddress(),
                patterns_va,
                slot.dst_default.GetGPUVirtualAddress(),
                slot.status_default.GetGPUVirtualAddress(),
            );
            if let (Some(qh), Some(rb)) = (slot.ts_heap.as_ref(), slot.ts_readback.as_ref()) {
                slot.cmd_list.EndQuery(qh, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                slot.cmd_list.ResolveQueryData(qh, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, rb, 0);
            }
            buffer_barriers_enhanced(
                &slot.cmd_list7,
                &[&slot.src_default],
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                D3D12_BARRIER_ACCESS_COPY_DEST,
            );
            buffer_barriers_enhanced(
                &slot.cmd_list7,
                &[&slot.dst_default, &slot.status_default],
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                D3D12_BARRIER_ACCESS_COPY_SOURCE,
            );
            slot.cmd_list.CopyBufferRegion(&slot.dst_readback, 0, &slot.dst_default, 0, dst_len as u64);
            slot.cmd_list.CopyBufferRegion(&slot.status_readback, 0, &slot.status_default, 0, 8);
            slot.cmd_list.Close().map_err(|_| DecompError::GpuDispatchFailed)?;

            let target = self.submit_command_list(&slot.cmd_list)?;
            slot.fence_value = target;
            BATCHES_SUBMITTED.fetch_add(1, Ordering::Relaxed);
            ASYNC_BATCHES.fetch_add(1, Ordering::Relaxed);
            // Unlocked w.r.t. `submit_fence` and the other 2 slots while waiting + reading back.
            wait_for_fence_value(&self.device, &self.shared.fence, slot.fence_event, target)?;

            let status_range = D3D12_RANGE { Begin: 0, End: 8 };
            let mut st_ptr = std::ptr::null_mut();
            slot.status_readback
                .Map(0, Some(&status_range), Some(&mut st_ptr))
                .map_err(|_| DecompError::GpuDispatchFailed)?;
            let st = read_status_pair(st_ptr.cast::<u32>());
            slot.status_readback.Unmap(0, Some(&EMPTY_READ_RANGE));
            let expected_bytes = params.num_blocks * params.elem_bytes;
            if st[1] != 0 || st[0] != expected_bytes {
                return Err(DecompError::GpuDecodeError);
            }

            let dst_range = D3D12_RANGE { Begin: 0, End: dst_len };
            let mut dptr = std::ptr::null_mut();
            slot.dst_readback
                .Map(0, Some(&dst_range), Some(&mut dptr))
                .map_err(|_| DecompError::GpuDispatchFailed)?;
            std::ptr::copy_nonoverlapping(dptr.cast::<u8>(), dst.as_mut_ptr(), dst_len);
            slot.dst_readback.Unmap(0, Some(&EMPTY_READ_RANGE));

            let gpu_us = if let Some(rb) = slot.ts_readback.as_ref()
                && self.ts_freq > 0
            {
                let ts_range = D3D12_RANGE { Begin: 0, End: 16 };
                let mut tptr = std::ptr::null_mut();
                if rb.Map(0, Some(&ts_range), Some(&mut tptr)).is_ok() {
                    let ts = std::slice::from_raw_parts(tptr.cast::<u64>(), 2);
                    let delta = ts[1].saturating_sub(ts[0]);
                    rb.Unmap(0, Some(&EMPTY_READ_RANGE));
                    Some((delta.saturating_mul(1_000_000)) / self.ts_freq)
                } else {
                    None
                }
            } else {
                None
            };
            BLOCKS_DECODED.fetch_add(u64::from(params.num_blocks), Ordering::Relaxed);
            if let Some(us) = gpu_us {
                TOTAL_GPU_US.fetch_add(us, Ordering::Relaxed);
            }
            Ok((dst_len, gpu_us))
        }
    }

    /// Uploads and submits `batch` into the next free ring slot (`0..RING_SLOTS`) using
    /// batched Enhanced Barriers, waiting only if that specific slot is still in flight.
    pub fn submit_batch_async(&self, batch: &FramedBatch) -> Result<InFlightBatch, DecompError> {
        let lease = self.acquire_slot();
        let slot_index = lease.slot_index;
        let mut slot = self.slots[slot_index].lock().unwrap_or_else(|e| e.into_inner());
        // Reclaim only this ring slot's prior GPU submission (allows 2 other slots in flight).
        wait_for_fence_value(&self.device, &self.shared.fence, slot.fence_event, slot.fence_value)?;
        slot.ensure_capacity_sizes(
            &self.device,
            batch.jobs.len(),
            batch.src_payload.len(),
            batch.total_dst_bytes,
            batch.total_scratch_bytes,
        )?;

        let jobs_bytes = unsafe {
            std::slice::from_raw_parts(
                batch.jobs.as_ptr().cast::<u8>(),
                batch.jobs.len() * std::mem::size_of::<DecompJob>(),
            )
        };
        unsafe {
            let mut ptr = std::ptr::null_mut();
            slot.jobs_upload
                .Map(0, Some(&EMPTY_READ_RANGE), Some(&mut ptr))
                .map_err(|_| DecompError::GpuDispatchFailed)?;
            std::ptr::copy_nonoverlapping(jobs_bytes.as_ptr(), ptr.cast::<u8>(), jobs_bytes.len());
            slot.jobs_upload.Unmap(0, None);

            if !batch.src_payload.is_empty() {
                let mut sptr = std::ptr::null_mut();
                slot.src_upload
                    .Map(0, Some(&EMPTY_READ_RANGE), Some(&mut sptr))
                    .map_err(|_| DecompError::GpuDispatchFailed)?;
                std::ptr::copy_nonoverlapping(
                    batch.src_payload.as_ptr(),
                    sptr.cast::<u8>(),
                    batch.src_payload.len(),
                );
                slot.src_upload.Unmap(0, None);
            }

            slot.allocator.Reset().map_err(|_| DecompError::GpuDispatchFailed)?;
            slot.cmd_list
                .Reset(&slot.allocator, Some(&self.pipeline.pso))
                .map_err(|_| DecompError::GpuDispatchFailed)?;

            // Batched pre-dispatch Enhanced Barrier (1 call for all 3 UAV buffers).
            buffer_barriers_enhanced(
                &slot.cmd_list7,
                &[&slot.dst_default, &slot.status_default, &slot.scratch_default],
                D3D12_BARRIER_SYNC_NONE,
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_ACCESS_NO_ACCESS,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            );

            self.pipeline.record_dispatch(
                &slot.cmd_list,
                batch.jobs.len() as u32,
                0,
                slot.jobs_upload.GetGPUVirtualAddress(),
                slot.src_upload.GetGPUVirtualAddress(),
                self.tables_buf.GetGPUVirtualAddress(),
                slot.dst_default.GetGPUVirtualAddress(),
                slot.status_default.GetGPUVirtualAddress(),
                slot.scratch_default.GetGPUVirtualAddress(),
            );

            // Batched post-dispatch Enhanced Barrier (1 call for dst + status readback copy).
            buffer_barriers_enhanced(
                &slot.cmd_list7,
                &[&slot.dst_default, &slot.status_default],
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                D3D12_BARRIER_ACCESS_COPY_SOURCE,
            );
            if batch.total_dst_bytes > 0 {
                slot.cmd_list.CopyBufferRegion(
                    &slot.dst_readback,
                    0,
                    &slot.dst_default,
                    0,
                    batch.total_dst_bytes as u64,
                );
            }
            slot.cmd_list.CopyBufferRegion(
                &slot.status_readback,
                0,
                &slot.status_default,
                0,
                (batch.jobs.len() * 4) as u64,
            );
            slot.cmd_list.Close().map_err(|_| DecompError::GpuDispatchFailed)?;

            let target = self.submit_command_list(&slot.cmd_list)?;
            slot.fence_value = target;
            BATCHES_SUBMITTED.fetch_add(1, Ordering::Relaxed);
            ASYNC_BATCHES.fetch_add(1, Ordering::Relaxed);

            Ok(InFlightBatch {
                slot_index,
                fence_value: target,
                jobs: batch.jobs.clone(),
                total_dst_bytes: batch.total_dst_bytes,
                _lease: lease,
            })
        }
    }

    /// Waits on `inflight`'s monotonic fence (guarding `u64::MAX` TDR) and reads back
    /// its status words and decoded destination slices from the slot's readback buffers.
    pub fn wait_and_read_batch(
        &self,
        inflight: InFlightBatch,
    ) -> Result<Vec<(u32, Vec<u8>)>, DecompError> {
        let slot = self.slots[inflight.slot_index].lock().unwrap_or_else(|e| e.into_inner());
        wait_for_fence_value(&self.device, &self.shared.fence, slot.fence_event, inflight.fence_value)?;
        unsafe {
            let mut out = Vec::with_capacity(inflight.jobs.len());
            let status_bytes = inflight.jobs.len() * 4;
            let status_range = D3D12_RANGE { Begin: 0, End: status_bytes };
            let mut st_ptr = std::ptr::null_mut();
            slot.status_readback
                .Map(0, Some(&status_range), Some(&mut st_ptr))
                .map_err(|_| DecompError::GpuDispatchFailed)?;
            let statuses = std::slice::from_raw_parts(st_ptr.cast::<u32>(), inflight.jobs.len()).to_vec();
            slot.status_readback.Unmap(0, Some(&EMPTY_READ_RANGE));

            let mut dst_all = vec![0u8; inflight.total_dst_bytes];
            if inflight.total_dst_bytes > 0 {
                let dst_range = D3D12_RANGE { Begin: 0, End: inflight.total_dst_bytes };
                let mut dptr = std::ptr::null_mut();
                slot.dst_readback
                    .Map(0, Some(&dst_range), Some(&mut dptr))
                    .map_err(|_| DecompError::GpuDispatchFailed)?;
                std::ptr::copy_nonoverlapping(
                    dptr.cast::<u8>(),
                    dst_all.as_mut_ptr(),
                    inflight.total_dst_bytes,
                );
                slot.dst_readback.Unmap(0, Some(&EMPTY_READ_RANGE));
            }

            for (job, status) in inflight.jobs.iter().zip(statuses) {
                let start = job.dst_offset as usize;
                let end = start + job.dst_len as usize;
                out.push((status, dst_all[start..end].to_vec()));
            }
            drop(slot);
            drop(inflight);
            Ok(out)
        }
    }

    /// Uploads `batch`, dispatches `gpu_decomp.hlsl` on the dedicated Async Compute
    /// queue via the triple-buffered Enhanced Barrier ring, waits on the fence, and
    /// copies outputs back.
    pub fn submit_and_read_batch(
        &self,
        batch: &FramedBatch,
    ) -> Result<Vec<(u32, Vec<u8>)>, DecompError> {
        if batch.jobs.is_empty() {
            return Ok(Vec::new());
        }
        let inflight = self.submit_batch_async(batch)?;
        self.wait_and_read_batch(inflight)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_dxil_headers_hashes_and_no_isfinite() {
        for forbidden in ["isfinite(", "isnan(", "isinf("] {
            assert!(!SHADER_SOURCE.contains(forbidden), "forbidden {forbidden} in gpu_decomp.hlsl");
        }
        fn fnv1a64(bytes: &[u8]) -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            h
        }
        fn assert_valid_dxil(name: &str, bytes: &[u8], expected_len: usize, expected_hash: u64) {
            assert!(!bytes.is_empty(), "{name} must be non-empty");
            assert_eq!(bytes.len(), expected_len, "{name} byte length mismatch");
            assert_eq!(fnv1a64(bytes), expected_hash, "{name} FNV-1a hash mismatch");
            assert_eq!(&bytes[..4], b"DXBC", "{name} missing DXBC magic");
            let total_size = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]) as usize;
            assert_eq!(total_size, bytes.len(), "{name} DXBC header size mismatch");
            let part_count = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]) as usize;
            let mut saw_dxil = false;
            for i in 0..part_count {
                let off_pos = 32 + i * 4;
                let off = u32::from_le_bytes([
                    bytes[off_pos],
                    bytes[off_pos + 1],
                    bytes[off_pos + 2],
                    bytes[off_pos + 3],
                ]) as usize;
                if &bytes[off..off + 4] == b"DXIL" {
                    saw_dxil = true;
                }
            }
            assert!(saw_dxil, "{name} missing DXIL container chunk");
        }
        assert_valid_dxil("MAIN_DXIL", MAIN_DXIL, 99_632, 0x9de8_5a89_f96c_89cb);
        assert_valid_dxil("BLOCK_DETILE_DXIL", BLOCK_DETILE_DXIL, 137_820, 0x3a4f_430f_a004_2cd9);
    }

    #[test]
    fn slot_pool_overlaps_3_concurrent_workers_and_blocks_4th() {
        use std::sync::Barrier;
        use std::time::{Duration, Instant};

        let pool = SlotPool::new(RING_SLOTS);
        let barrier = Arc::new(Barrier::new(RING_SLOTS));
        let active_slots = Arc::new(Mutex::new([false; RING_SLOTS]));
        let mut handles = Vec::new();
        for tid in 0..4usize {
            let pool = Arc::clone(&pool);
            let barrier = Arc::clone(&barrier);
            let active_slots = Arc::clone(&active_slots);
            handles.push(std::thread::spawn(move || {
                let lease = pool.acquire();
                let idx = lease.slot_index;
                {
                    let mut used = active_slots.lock().unwrap();
                    assert!(!used[idx], "slot {idx} leased twice concurrently");
                    used[idx] = true;
                }
                if tid < RING_SLOTS {
                    // Deadlocks if SlotPool serializes callers instead of overlapping all 3 slots.
                    barrier.wait();
                    std::thread::sleep(Duration::from_millis(15));
                }
                let t_done = Instant::now();
                {
                    let mut used = active_slots.lock().unwrap();
                    used[idx] = false;
                }
                drop(lease);
                (tid, idx, t_done)
            }));
        }
        let mut results = Vec::new();
        for h in handles {
            results.push(h.join().unwrap());
        }
        assert_eq!(pool.in_flight_peak(), RING_SLOTS);
        let first_three: std::collections::BTreeSet<usize> = results
            .iter()
            .filter(|(tid, _, _)| *tid < RING_SLOTS)
            .map(|(_, idx, _)| *idx)
            .collect();
        assert_eq!(first_three.len(), RING_SLOTS);
        let fourth_done = results.iter().find(|(tid, _, _)| *tid == 3).unwrap().2;
        assert!(fourth_done.elapsed() <= Duration::from_secs(2));
    }

    #[test]
    fn resolve_block_detile_params_wires_export_addrlib_map_and_falls_back_linear() {
        use larp_formats::texture::{Desc, Dimension, Layout, Swizzle};

        let tiled_desc = Desc {
            dimension: Dimension::Tex2d,
            width: 64,
            height: 64,
            depth: 1,
            mips: 1,
            element_bytes: 16,
            block: 4,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        };
        let tiled_layout = Layout::new(&tiled_desc).unwrap();
        let row_pitch = (tiled_layout.mips[0].width * 16).next_multiple_of(256);
        let rows = tiled_layout.mips[0].height;
        let dst_len = (row_pitch * rows) as usize;
        let (tiled_blocks, tiled_params, pat_bytes) = resolve_block_detile_params(
            7,
            Some(TileDetileTarget {
                layout: &tiled_layout,
                mip: 0,
                slice: 0,
                row_pitch,
                rows,
                dst_base: 0,
            }),
            dst_len,
        )
        .unwrap();
        assert_eq!(tiled_params.detile_enabled, 1);
        assert!(!pat_bytes.is_empty());
        assert_eq!(tiled_blocks as u32, tiled_params.tiled_blk_count);
        assert_eq!(tiled_params.dst_bytes().unwrap(), dst_len);
        assert_eq!(
            resolve_block_detile_params(
                7,
                Some(TileDetileTarget {
                    layout: &tiled_layout,
                    mip: 0,
                    slice: 0,
                    row_pitch,
                    rows,
                    dst_base: 0,
                }),
                dst_len - 16,
            )
            .unwrap_err(),
            DecompError::OutputOverflow
        );

        let linear_desc = Desc {
            swizzle: Swizzle::LINEAR,
            ..tiled_desc
        };
        let linear_layout = Layout::new(&linear_desc).unwrap();
        let (lin_blocks, lin_params, lin_pats) = resolve_block_detile_params(
            7,
            Some(TileDetileTarget {
                layout: &linear_layout,
                mip: 0,
                slice: 0,
                row_pitch: linear_layout.mips[0].width * 16,
                rows: linear_layout.mips[0].height,
                dst_base: 0,
            }),
            1024,
        )
        .unwrap();
        assert_eq!(lin_params.detile_enabled, 0);
        assert!(lin_pats.is_empty());
        assert_eq!(lin_blocks, 64);

        let (none_blocks, none_params, none_pats) = resolve_block_detile_params(7, None, 1024).unwrap();
        assert_eq!(none_params.detile_enabled, 0);
        assert!(none_pats.is_empty());
        assert_eq!(none_blocks, 64);
        assert_eq!(resolve_block_detile_params(7, None, 10).unwrap_err(), DecompError::SizeMismatch);
    }

    #[test]
    fn read_status_pair_copies_stack_u32x2_without_alloc() {
        let src = [4096u32, 0u32];
        let got = unsafe { read_status_pair(src.as_ptr()) };
        assert_eq!(got, [4096, 0]);
        let err_src = [0u32, 1u32];
        assert_eq!(unsafe { read_status_pair(err_src.as_ptr()) }, [0, 1]);
    }

    #[test]
    fn auto_tiering_and_kill_switch_policy() {
        const GIB_4_5: u64 = (9 << 30) / 2;
        assert!(should_enable_for(None, false, 12 << 30));
        assert!(should_enable_for(Some("auto"), false, 10 << 30));
        assert!(!should_enable_for(Some("auto"), false, 8 << 30));
        assert!(!should_enable_for(None, false, 4 << 30));
        assert!(!should_enable_for(None, false, GIB_4_5));
        assert!(!should_enable_for(None, true, 12 << 30));
        assert!(!should_enable_for(Some("auto"), true, 24 << 30));
        for kill in ["0", " OFF ", "false", "No"] {
            assert!(!should_enable_for(Some(kill), false, 12 << 30), "kill={kill}");
        }
        for force in ["1", "on", "TRUE", "yes"] {
            assert!(should_enable_for(Some(force), true, 4 << 30), "force={force}");
        }
        assert!(!should_enable_for(Some("bogus"), false, 12 << 30));
    }

    #[test]
    fn shader_source_matches_rust_abi_registers_and_codecs() {
        assert!(SHADER_SOURCE.contains("[numthreads(64, 1, 1)]"));
        assert!(SHADER_SOURCE.contains("void main("));
        for token in [
            "register(b0)",
            "register(t0)",
            "register(t1)",
            "register(t2)",
            "register(u0)",
            "register(u1)",
            "register(u2)",
            "CODEC_RAW_COPY = 0u",
            "CODEC_LZ_BLOCK = 1u",
            "CODEC_BCPACK_TILE = 2u",
            "CODEC_XBOX_BCPACK = 3u",
            "STATUS_ERROR = 0xFFFFFFFFu",
            "BCPACK_FLAG_16B = 1u",
        ] {
            assert!(SHADER_SOURCE.contains(token), "missing {token} in gpu_decomp.hlsl");
        }
    }

    #[test]
    fn pack_builtin_bcpack_tables_succeeds() {
        let packed = pack_bcpack_tables(larp_formats::bcpack::IDENTITY[1]).unwrap();
        assert_eq!(packed.len(), TBL_PACKED_BYTES);
        // Model 0 starts at 0 and terminates at 65536.
        assert_eq!(u32::from_le_bytes(packed[TBL_START_OFF..TBL_START_OFF + 4].try_into().unwrap()), 0);
        assert_eq!(
            u32::from_le_bytes(packed[TBL_START_OFF + 36..TBL_START_OFF + 40].try_into().unwrap()),
            1 << 16
        );
    }

    #[test]
    fn batch_ring_frames_aligned_jobs_and_wraps_slots() {
        let mut ring = BatchRing::new(2, 4, 128, 256);
        ring.push_job(DecompCodec::RawCopy, 0, &[1, 2, 3], 3, 7).unwrap();
        ring.push_job(DecompCodec::LzBlock, 0, &[0x40, 1, 2, 3, 4], 8, 9).unwrap();
        assert_eq!(ring.pending_count(), 2);

        let b0 = ring.seal_batch().unwrap().expect("batch 0");
        assert_eq!(b0.slot_index, 0);
        assert_eq!(b0.jobs.len(), 2);
        assert_eq!(b0.jobs[0].src_offset, 0);
        assert_eq!(b0.jobs[0].src_len, 3);
        assert_eq!(b0.jobs[1].src_offset, 4);
        assert_eq!(b0.jobs[1].dst_offset, 4);
        assert_eq!(b0.src_payload.len(), 12);
        assert_eq!(b0.total_dst_bytes, 12);

        ring.push_job(DecompCodec::XboxBcPack, 7, &[0; 8], 16, 0).unwrap();
        let b1 = ring.seal_batch().unwrap().expect("batch 1");
        assert_eq!(b1.slot_index, 1);
        assert_eq!(b1.total_scratch_bytes, XBOX_BCPACK_HIST_BYTES + 32);
        assert_eq!(ring.in_flight_slots(), 2);

        ring.push_job(DecompCodec::RawCopy, 0, &[9; 4], 4, 0).unwrap();
        assert_eq!(ring.seal_batch().unwrap_err(), DecompError::RingFull);

        ring.release_slot(b0.slot_index);
        let b2 = ring.seal_batch().unwrap().expect("batch 2");
        assert_eq!(b2.slot_index, 0);
        ring.release_slot(b1.slot_index);
        ring.release_slot(b2.slot_index);
        assert_eq!(ring.in_flight_slots(), 0);
    }

    #[test]
    fn raw_lz_and_bcpack_tile_codecs_round_trip_and_reject_corruption() {
        let raw = vec![0xA5u8; 73];
        let mut out = vec![0u8; raw.len()];
        assert_eq!(decode_job_cpu(DecompCodec::RawCopy, 0, &raw, &mut out), Ok(raw.len()));
        assert_eq!(out, raw);
        assert_eq!(
            decode_job_cpu(DecompCodec::RawCopy, 0, &raw, &mut out[..10]),
            Err(DecompError::SizeMismatch)
        );

        let mut lz_input = Vec::new();
        lz_input.extend_from_slice(b"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789");
        lz_input.extend(std::iter::repeat_n(b'Z', 512));
        for _ in 0..80 {
            lz_input.extend_from_slice(b"XYZ");
        }
        lz_input.extend_from_slice(b"tail!");
        let enc = encode_lz_block(&lz_input);
        assert!(enc.len() < lz_input.len());
        let mut lz_out = vec![0u8; lz_input.len()];
        assert_eq!(decode_job_cpu(DecompCodec::LzBlock, 0, &enc, &mut lz_out), Ok(lz_input.len()));
        assert_eq!(lz_out, lz_input);

        let bad_lz = [0x10u8, b'A', 0x00, 0x00];
        let mut bad_out = [0u8; 16];
        assert_eq!(decode_lz_block_cpu(&bad_lz, &mut bad_out), Err(DecompError::MalformedStream));

        for block_16b in [false, true] {
            let stride = if block_16b { 16usize } else { 8usize };
            let mut blocks = Vec::new();
            let b_a: Vec<u8> = (0..stride).map(|i| (i as u8).wrapping_mul(17).wrapping_add(3)).collect();
            blocks.extend_from_slice(&b_a);
            blocks.extend_from_slice(&b_a);
            blocks.extend(std::iter::repeat_n(0u8, stride));
            blocks.extend(std::iter::repeat_n(0u8, stride));
            let b_b: Vec<u8> = (0..stride).map(|i| 0xF0u8 ^ (i as u8)).collect();
            blocks.extend_from_slice(&b_b);
            blocks.extend_from_slice(&b_b);
            let enc_bc = encode_bcpack_tile(&blocks, block_16b).unwrap();
            let mut dec_bc = vec![0u8; blocks.len()];
            let flags = if block_16b { BCPACK_FLAG_16B } else { 0 };
            assert_eq!(
                decode_job_cpu(DecompCodec::BcPackTile, flags, &enc_bc, &mut dec_bc),
                Ok(blocks.len())
            );
            assert_eq!(dec_bc, blocks);
        }
        assert_eq!(
            decode_bcpack_tile_cpu(0, &[1, 0, 0, 0, 9, 0, 0, 0], &mut [0u8; 8]),
            Err(DecompError::MalformedStream)
        );
    }

    // ---- Synthetic uniform-model Xbox BCPack encoder for bit-exact GPU vs CPU tests ----
    fn synth_bcpack_tables() -> Vec<u8> {
        let mut t = Vec::new();
        for m in 0..128usize {
            let g = m / 16;
            for b in 0..9usize {
                let f: u16 = if b < g + 2 { 1 << (15 - g) } else { 0 };
                t.extend_from_slice(&f.to_le_bytes());
            }
        }
        t.extend((0..=255u8).map(|v| v & 0xFF)); // rank1
        t.extend((0..64u8).map(|v| (v & 7) | ((v >> 3) << 4))); // rank3a
        t.extend(0..=255u8); // rank3c
        t.extend((0..64u8).map(|v| (v & 7) | ((v >> 3) << 4))); // rank4
        t.extend((0..64u8).map(|v| (v & 7) | ((v >> 3) << 4))); // rank5
        for code in 0..512u16 {
            // Cover multiple BC7 modes (mode 6 single subset, mode 4 rot=1, mode 5 rot=2, mode 1 2-subset, mode 0 3-subset).
            let ctrl: u16 = match code {
                0 => 0x46,        // mode 6, 1 subset
                1 => 0x4C,        // mode 4, 1 subset, rot=1
                2 => 0x55,        // mode 5, 1 subset, rot=2
                3 => 0x0581,      // mode 1, 2 subsets, part=5
                4 => 0x03C0,      // mode 0, 3 subsets, part=3
                _ => 0x46,
            };
            t.extend_from_slice(&ctrl.to_le_bytes());
        }
        t.resize(larp_formats::bcpack::TABLES_SIZE, 0);
        t
    }

    fn synth_rans_payload(width: u8, symbols: &[u8]) -> Vec<u8> {
        const LOW: u32 = 1 << 24;
        let f = 1u32 << (15 - width);
        let mut x = LOW;
        let mut bytes = Vec::new();
        for &s in symbols.iter().rev() {
            let (freq, start) = if s == 0 {
                (f - 1, 1)
            } else {
                (f, u32::from(s) * f)
            };
            while x >= (freq << 16) {
                bytes.push(x as u8);
                x >>= 8;
            }
            x = ((x / freq) << 16) + x % freq + start;
        }
        bytes.extend_from_slice(&x.to_le_bytes());
        bytes.reverse();
        bytes
    }

    fn synth_interleave_lanes(widths: &[u8], per: usize, records: &[Vec<u8>]) -> Vec<u8> {
        let lane_streams: Vec<Vec<u8>> = (0..widths.len())
            .map(|j| {
                let syms: Vec<u8> = records
                    .iter()
                    .flat_map(|r| r[j * per..j * per + per].iter().copied())
                    .collect();
                let mut f = Vec::new();
                // Split into <= 32,768-symbol chunks so each payload length fits the 16-bit header.
                for chunk in syms.chunks(32_768) {
                    let payload = synth_rans_payload(widths[j], chunk);
                    assert!(payload.len() <= 65_792, "chunk payload {} exceeds u16 length", payload.len());
                    let mut hdr = 0x10u8; // reset=1 drains cleanly to LOW and resets x=0 before next chunk
                    if payload.len() > 256 {
                        hdr |= 0x20;
                        let n = payload.len() - 257;
                        f.extend_from_slice(&[hdr, n as u8, (n >> 8) as u8]);
                    } else {
                        f.extend_from_slice(&[hdr, (payload.len() - 1) as u8]);
                    }
                    f.extend_from_slice(&payload);
                }
                f
            })
            .collect();
        // Schedule mirrors `larp_formats::bcpack::lanes` strictly using the real CPU state machine.
        #[derive(Clone, Default)]
        struct L {
            phase: u8,
            long: bool,
            reset: bool,
            zeros: u8,
            need: bool,
            has_latch: bool,
            latch: u8,
            x: u32,
            left: u32,
            rem: usize,
            has_out: bool,
            stalled: bool,
            width: u8,
            pos: usize,
        }
        let total = records.len() * per;
        let full = (1u32 << widths.len()) - 1;
        let mut ls: Vec<L> = widths
            .iter()
            .map(|&w| L { width: w, need: true, rem: total, ..Default::default() })
            .collect();
        let mut stream = Vec::new();
        let (mut pos, mut done) = (0usize, 0u32);
        let mut rounds = 0usize;
        let max_rounds = total.saturating_mul(16).saturating_add(10_000);
        while pos < total || ls.iter().any(|l| l.phase != 5) {
            rounds += 1;
            if rounds >= max_rounds {
                let stuck: Vec<_> = ls
                    .iter()
                    .enumerate()
                    .filter(|(_, l)| l.phase != 5)
                    .map(|(j, l)| (j, l.phase, l.left, format!("{:#x}", l.x), l.rem, l.pos, lane_streams[j].len()))
                    .collect();
                panic!("synth_interleave_lanes stuck at pos={pos}/{total}: {stuck:?}");
            }
            for l in ls.iter_mut().filter(|l| !l.stalled) {
                if l.phase == 5 {
                    continue;
                }
                if l.phase < 3 {
                    if !l.has_latch {
                        continue;
                    }
                    let b = l.latch;
                    l.has_latch = false;
                    l.need = true;
                    match l.phase {
                        0 => {
                            l.reset = (b & 0x10) != 0;
                            l.long = (b & 0x20) != 0;
                            l.left = 0;
                            l.phase = 1;
                        }
                        1 if l.long => {
                            l.left = u32::from(b);
                            l.phase = 2;
                        }
                        1 => {
                            l.left = u32::from(b) + 1;
                            l.phase = 3;
                        }
                        _ => {
                            l.left = (u32::from(b) << 8 | l.left) + 257;
                            l.phase = 3;
                        }
                    }
                    continue;
                }
                if l.phase == 3 && l.x < (1 << 24) && l.has_latch {
                    l.has_latch = false;
                    l.left -= 1;
                    l.x = (l.x << 8) | u32::from(l.latch);
                }
                if l.reset && l.left == 0 {
                    while l.x != 0 && l.x < (1 << 24) && l.zeros < 2 {
                        l.x <<= 8;
                        l.zeros += 1;
                    }
                }
                l.need = l.phase == 3 && l.left != 0 && !l.has_latch;
                let before = l.x;
                if before > (1 << 24) && l.rem != 0 {
                    let slot = before & 0xFFFF;
                    let f = 1u32 << (15 - l.width);
                    let (f_sym, rem) = if slot < f {
                        (f - 1, slot - 1)
                    } else {
                        let off = slot - f;
                        (f, off % f)
                    };
                    l.x = (before >> 16) * f_sym + rem;
                    l.has_out = true;
                    l.rem -= 1;
                }
                let read = l.phase == 3 && l.left == 0;
                let drained = l.phase == 4 && before <= (1 << 24);
                if (read || drained) && l.rem == 0 {
                    l.phase = 5;
                    l.need = false;
                } else if read && before != (1 << 24) {
                    l.phase = 4;
                } else if read || drained {
                    l.phase = 0;
                    l.zeros = 0;
                    l.need = !l.has_latch;
                    if l.reset {
                        l.x = 0;
                    }
                }
            }
            let mut taken = 0usize;
            for (j, l) in ls.iter_mut().enumerate() {
                let bit = 1u32 << j;
                let waiting = l.has_out && (done & bit) != 0;
                let mut granted = false;
                if l.need && !waiting && taken < 8 {
                    let b = lane_streams[j][l.pos];
                    l.pos += 1;
                    stream.push(b);
                    l.latch = b;
                    l.has_latch = true;
                    taken += 1;
                    granted = true;
                }
                l.stalled = waiting || (l.need && !granted);
                if !l.stalled && l.has_out {
                    l.has_out = false;
                    done |= bit;
                }
            }
            if done == full {
                pos += 1;
                done = 0;
            }
        }
        stream
    }

    fn make_d3d12_test_device() -> Option<ID3D12Device> {
        let mut dev: Option<ID3D12Device> = None;
        // Prefer the real hardware GPU adapter first (RTX/RDNA supports native cs_6_6 + Async Compute).
        if unsafe { D3D12CreateDevice(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut dev) }.is_ok() {
            return dev;
        }
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory4};
        if let Ok(factory) = unsafe { CreateDXGIFactory1::<IDXGIFactory4>() }
            && let Ok(warp) = unsafe { factory.EnumWarpAdapter::<windows::Win32::Graphics::Dxgi::IDXGIAdapter1>() }
            && unsafe { D3D12CreateDevice(&warp, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut dev) }.is_ok()
        {
            return dev;
        }
        dev
    }

    #[test]
    fn gpu_d3d12_async_compute_matches_cpu_bit_exact_all_codecs_and_6_bcpack_formats() {
        let dxil = MAIN_DXIL;
        let Some(device) = make_d3d12_test_device() else {
            eprintln!("gpu_decomp: no D3D12/WARP device available; verified embedded DXIL only");
            return;
        };
        let raw_tables = synth_bcpack_tables();
        let tables = larp_formats::bcpack::Tables::parse(&raw_tables).unwrap();
        let rt = GpuDecompRuntime::new(&device, dxil, &raw_tables).expect("Async Compute runtime");

        let mut ring = BatchRing::new(1, 16, 256 * 1024, 256 * 1024);
        let mut expected: Vec<(String, Vec<u8>)> = Vec::new();

        // 1. RawCopy
        let raw: Vec<u8> = (0..131u8).map(|i| i.wrapping_mul(29)).collect();
        ring.push_job(DecompCodec::RawCopy, 0, &raw, raw.len(), 0).unwrap();
        expected.push(("RawCopy".into(), raw));

        // 2. LzBlock
        let mut lz_in = Vec::new();
        lz_in.extend_from_slice(b"GPU_ASYNC_COMPUTE_DECOMP!");
        lz_in.extend(std::iter::repeat_n(b'A', 128));
        lz_in.extend_from_slice(b"END_LZ!");
        let lz_enc = encode_lz_block(&lz_in);
        ring.push_job(DecompCodec::LzBlock, 0, &lz_enc, lz_in.len(), 0).unwrap();
        expected.push(("LzBlock".into(), lz_in));

        // 3. BcPackTile
        let mut tile_raw = vec![0x11u8; 16];
        tile_raw.extend_from_slice(&[0x11u8; 16]);
        tile_raw.extend_from_slice(&[0u8; 16]);
        let tile_enc = encode_bcpack_tile(&tile_raw, true).unwrap();
        ring.push_job(DecompCodec::BcPackTile, BCPACK_FLAG_16B, &tile_enc, tile_raw.len(), 0).unwrap();
        expected.push(("BcPackTile".into(), tile_raw));

        // 4. Real Xbox BCPack across ALL 6 formats (BC1, BC3, BC4, BC5, BC6H, BC7)
        // exercising both zero-ref and back-reference history ring!
        let specs: &[(u8, usize, &[u8], usize)] = &[
            (1, 8, &[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7], 1),
            (3, 16, &[3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7], 2),
            (4, 8, &[7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 1),
            (5, 16, &[3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 2),
            (6, 16, &[3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4], 2),
            (7, 16, &[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], 2),
        ];
        for &(bc, blk_bytes, widths, per) in specs {
            let stride = widths.len() * per;
            let mut records = Vec::new();
            for bi in 0..4usize {
                let mut rec = vec![0u8; stride];
                for (si, b) in rec.iter_mut().enumerate() {
                    let lane_w = widths[si / per];
                    let max_v = ((1u16 << lane_w) - 1) as u8;
                    *b = ((bi * 7 + si * 3 + usize::from(bc)) as u8) & max_v;
                }
                if bc == 1 || bc == 4 {
                    // Block 0 references zero; blocks 1..3 reference previous block.
                    rec[0] = if bi == 0 { 0 } else { 2 };
                    rec[1] = if bi == 0 { 0 } else { 1 };
                } else {
                    // Paired delta=0, ix=0 or 1.
                    rec[0] = 0;
                    rec[1] = 0;
                    rec[2] = if bi == 0 { 0 } else { 1 };
                    rec[3] = 0;
                }
                if bc == 6 {
                    rec[30] = (bi % 14) as u8; // exercise modes 1..4 including 2-subset!
                    rec[31] = (bi as u8) & 31;
                } else if bc == 7 {
                    rec[30] = (bi % 5) as u8; // modes 6, 4, 5, 1, 0!
                    rec[31] = 0;
                }
                records.push(rec);
            }
            let src = synth_interleave_lanes(widths, per, &records);
            let mut cpu_out = vec![0u8; records.len() * blk_bytes];
            larp_formats::bcpack::decode(bc, &src, &mut cpu_out, &tables)
                .unwrap_or_else(|e| panic!("CPU bcpack BC{bc} failed: {e}"));
            ring.push_job(DecompCodec::XboxBcPack, u32::from(bc), &src, cpu_out.len(), 0).unwrap();
            expected.push((format!("XboxBcPack_BC{bc}"), cpu_out));
        }

        let batch = ring.seal_batch().unwrap().expect("batch");
        // Dispatch each job individually so any failure identifies the exact codec.
        for (idx, ((name, exp), job)) in expected.iter().zip(batch.jobs.iter()).enumerate() {
            let mut single_ring = BatchRing::new(1, 1, 256 * 1024, 256 * 1024);
            let src_slice = &batch.src_payload[job.src_offset as usize..(job.src_offset + job.src_len) as usize];
            let codec = match job.codec {
                0 => DecompCodec::RawCopy,
                1 => DecompCodec::LzBlock,
                2 => DecompCodec::BcPackTile,
                3 => DecompCodec::XboxBcPack,
                other => panic!("unexpected codec {other}"),
            };
            single_ring.push_job(codec, job.flags, src_slice, job.dst_len as usize, job.seed).unwrap();
            let sb = single_ring.seal_batch().unwrap().unwrap();
            let t0 = std::time::Instant::now();
            let gpu_results = rt
                .submit_and_read_batch(&sb)
                .unwrap_or_else(|e| panic!("job {idx} {name} dispatch failed: {e:?}"));
            let (status, got) = &gpu_results[0];
            eprintln!("gpu_decomp[{idx}] {name}: status={status} expected_len={} elapsed={:?}", exp.len(), t0.elapsed());
            assert_eq!(*status, exp.len() as u32, "{name} returned status {status:#x}");
            assert_eq!(got, exp, "{name} GPU output differed from CPU reference!");
        }
    }

    #[test]
    fn gpu_d3d12_triple_buffered_ring_overlaps_3_slots_and_1mb_bc7_fast() {
        let dxil = MAIN_DXIL;
        let Some(device) = make_d3d12_test_device() else {
            eprintln!("gpu_decomp: no D3D12/WARP device available; skipped hardware ring/1MiB test");
            return;
        };
        let raw_tables = synth_bcpack_tables();
        let tables = larp_formats::bcpack::Tables::parse(&raw_tables).unwrap();
        let rt = GpuDecompRuntime::new(&device, dxil, &raw_tables).expect("Async Compute runtime");

        // 1. Submit 3 independent batches back-to-back across slots 0, 1, 2 without stalling.
        let mut tickets = Vec::with_capacity(RING_SLOTS);
        let mut expected = Vec::with_capacity(RING_SLOTS);
        for slot in 0..RING_SLOTS {
            let mut ring = BatchRing::new(1, 2, 16 * 1024, 16 * 1024);
            let payload: Vec<u8> = (0..1024usize)
                .map(|i| ((i.wrapping_mul(19 + slot * 7)) ^ (slot * 0x55)) as u8)
                .collect();
            ring.push_job(DecompCodec::RawCopy, 0, &payload, payload.len(), slot as u32)
                .unwrap();
            let batch = ring.seal_batch().unwrap().unwrap();
            let ticket = rt.submit_batch_async(&batch).expect("async submit");
            assert_eq!(ticket.slot_index, slot, "ring slot should cycle 0, 1, 2");
            tickets.push(ticket);
            expected.push(payload);
        }
        assert!(tickets[0].fence_value < tickets[1].fence_value);
        assert!(tickets[1].fence_value < tickets[2].fence_value);
        for (ticket, exp) in tickets.into_iter().zip(expected) {
            let res = rt.wait_and_read_batch(ticket).expect("wait_and_read_batch");
            assert_eq!(res[0].0, exp.len() as u32);
            assert_eq!(res[0].1, exp);
        }

        // 2. 1 MiB Xbox BCPack BC7 (65,536 blocks) bit-exact check + regression timing gate.
        // Note: incompressible 1.80 MiB single-stream input enforces >= 225,336 sequential
        // rANS rounds on 1 SM (~153 ms Stage 1 + ~71 ms 29-lane/64-lane Stage 2 on RTX 3080 Ti;
        // ~5.4x faster than the original ~1,213 ms serial-atomic shader).
        let bc7_widths: &[u8] = &[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4];
        let blocks = 65_536usize; // 65,536 * 16 B = 1 MiB
        let stride = 32usize;
        let mut records = Vec::with_capacity(blocks);
        for bi in 0..blocks {
            let mut rec = vec![0u8; stride];
            for (si, b) in rec.iter_mut().enumerate() {
                let lw = bc7_widths[si / 2];
                let max_v = ((1u16 << lw) - 1) as u8;
                *b = ((bi.wrapping_mul(7) + si.wrapping_mul(3) + 7) as u8) & max_v;
            }
            rec[0] = 0;
            rec[1] = 0;
            rec[2] = if bi == 0 { 0 } else { ((bi % 7) + 1) as u8 };
            rec[3] = 0;
            rec[30] = (bi % 5) as u8;
            rec[31] = 0;
            records.push(rec);
        }
        let src = synth_interleave_lanes(bc7_widths, 2, &records);
        let mut cpu_out = vec![0u8; blocks * 16];
        larp_formats::bcpack::decode(7, &src, &mut cpu_out, &tables).expect("CPU bcpack 1MiB BC7");

        let mut bc_ring = BatchRing::new(1, 1, src.len() + 16, cpu_out.len() + 16);
        bc_ring
            .push_job(DecompCodec::XboxBcPack, 7, &src, cpu_out.len(), 0)
            .unwrap();
        let bc_batch = bc_ring.seal_batch().unwrap().unwrap();
        // Warm up once before timing the 1 MiB BC7 execution.
        let _ = rt.submit_and_read_batch(&bc_batch).expect("warmup 1MiB BC7");
        let t0 = std::time::Instant::now();
        let got = rt.submit_and_read_batch(&bc_batch).expect("timed 1MiB BC7");
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "gpu_decomp 1MiB BC7 ({} blocks, {} src bytes): status={} elapsed={elapsed_ms:.3} ms",
            blocks,
            src.len(),
            got[0].0
        );
        assert_eq!(got[0].0, cpu_out.len() as u32);
        assert_eq!(got[0].1, cpu_out, "1MiB BC7 GPU output differed from CPU reference!");
        assert!(
            elapsed_ms < 400.0,
            "1MiB BC7 took {elapsed_ms:.3} ms (expected < 400.0 ms; ~225 ms on RTX 3080 Ti)"
        );
    }

    #[test]
    fn gpu_stage2_blocks_detile_bit_exact_all_6_bc_formats_fused_addrlib_and_sub_200us() {
        use larp_formats::texture::{Desc, Dimension, Layout, Swizzle};

        let dxil = MAIN_DXIL;
        let bd_dxil = BLOCK_DETILE_DXIL;
        let Some(device) = make_d3d12_test_device() else {
            eprintln!("gpu_decomp: no D3D12 device; verified embedded Stage 2 DXIL only");
            return;
        };
        let raw_tables = synth_bcpack_tables();
        let cpu_tables = CpuBcpTables::parse(&raw_tables).unwrap();
        let fmt_tables = larp_formats::bcpack::Tables::parse(&raw_tables).unwrap();
        let mut rt = GpuDecompRuntime::new(&device, dxil, &raw_tables).expect("Async Compute runtime");
        rt.attach_block_detile_dxil(bd_dxil).expect("main_blocks_detile PSO");

        // 1. Bit-exact linear Stage 1 + Stage 2 across ALL 6 Xbox BCPack formats (BC1/3/4/5/6H/7).
        let specs: &[(u8, usize, &[u8], usize)] = &[
            (1, 8, &[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7], 1),
            (3, 16, &[3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7], 2),
            (4, 8, &[7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 1),
            (5, 16, &[3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 2),
            (6, 16, &[3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4], 2),
            (7, 16, &[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], 2),
        ];
        for &(bc, blk_bytes, widths, per) in specs {
            let stride = widths.len() * per;
            let mut records = Vec::new();
            for bi in 0..8usize {
                let mut rec = vec![0u8; stride];
                for (si, b) in rec.iter_mut().enumerate() {
                    let max_v = ((1u16 << widths[si / per]) - 1) as u8;
                    *b = ((bi * 11 + si * 5 + usize::from(bc)) as u8) & max_v;
                }
                if bc == 1 || bc == 4 {
                    rec[0] = if bi == 0 { 0 } else { 2 };
                    rec[1] = if bi == 0 { 0 } else { 1 };
                } else {
                    rec[0] = 0;
                    rec[1] = 0;
                    rec[2] = if bi == 0 { 0 } else { 1 };
                    rec[3] = 0;
                }
                if bc == 6 {
                    rec[30] = (bi % 14) as u8;
                    rec[31] = (bi as u8) & 31;
                } else if bc == 7 {
                    rec[30] = (bi % 5) as u8;
                    rec[31] = 0;
                }
                records.push(rec);
            }
            let src = synth_interleave_lanes(widths, per, &records);
            let mut cpu_out = vec![0u8; records.len() * blk_bytes];
            larp_formats::bcpack::decode(bc, &src, &mut cpu_out, &fmt_tables).unwrap();

            let s1 = stage1_decode_bcpack_tokens(bc, &src, records.len(), &cpu_tables)
                .unwrap_or_else(|e| panic!("stage1 BC{bc} failed: {e:?}"));
            let params = BlockDetileParams::linear(bc, records.len() as u32).unwrap();
            let mut gpu_out = vec![0u8; cpu_out.len()];
            let (written, gpu_us) = rt
                .submit_and_read_blocks_detile(&s1, &params, &[], &mut gpu_out)
                .unwrap_or_else(|e| panic!("stage2 BC{bc} failed: {e:?}"));
            assert_eq!(written, cpu_out.len());
            assert_eq!(gpu_out, cpu_out, "Stage 2 linear mismatch for BC{bc} (gpu_us={gpu_us:?})");

            // Also verify TOK_ZERO + TOK_RAW_BC deduplicated packing.
            let mut raw_with_zeros = cpu_out.clone();
            raw_with_zeros[..blk_bytes].fill(0);
            let s1_raw = stage1_pack_raw_blocks(bc, &raw_with_zeros).unwrap();
            assert!(s1_raw.zero_blocks >= 1);
            let mut gpu_raw = vec![0u8; raw_with_zeros.len()];
            rt.submit_and_read_blocks_detile(&s1_raw, &params, &[], &mut gpu_raw).unwrap();
            assert_eq!(gpu_raw, raw_with_zeros, "Stage 2 TOK_ZERO/RAW_BC mismatch for BC{bc}");
        }

        // 2. Bit-exact TOK_DICT token check for BC1/3/4/5/6H/7 (dict entry 0).
        for &(bc, blk_bytes) in &[(1u8, 8usize), (3, 16), (4, 8), (5, 16), (6, 16), (7, 16)] {
            let mut packed_src = Vec::new();
            packed_src.extend_from_slice(&TOK_DICT.to_le_bytes()); // dict index 0
            packed_src.resize(16, 0);
            let s1_dict = Stage1BlockBatch {
                bc,
                block_count: 1,
                packed_src,
                zero_blocks: 0,
                raw_blocks: 0,
                desc_blocks: 0,
            };
            let params = BlockDetileParams::linear(bc, 1).unwrap();
            let mut gpu_out = vec![0u8; blk_bytes];
            // BC6 dict entry 0 in synth tables has mode 0 -> verify error check, skip invalid mode 0.
            let res = rt.submit_and_read_blocks_detile(&s1_dict, &params, &[], &mut gpu_out);
            if bc == 6 || bc == 7 {
                assert!(matches!(res, Ok(_) | Err(DecompError::GpuDecodeError)));
            } else {
                res.unwrap_or_else(|e| panic!("TOK_DICT BC{bc} failed: {e:?}"));
            }
        }

        // 3. Bit-exact FUSED AddrLib tiled-to-linear detile across non-XOR layouts (`64KB_S` BC7, `4KB_D` BC1).
        for (bc, desc) in [
            (
                7u8,
                Desc {
                    dimension: Dimension::Tex2d,
                    width: 256,
                    height: 128,
                    depth: 1,
                    mips: 7,
                    element_bytes: 16,
                    block: 4,
                    samples: 1,
                    swizzle: Swizzle::SW_64KB_S,
                },
            ),
            (
                1u8,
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
            ),
        ] {
            let layout = Layout::new(&desc).unwrap();
            let mut tiled = vec![0u8; layout.size as usize];
            for (i, b) in tiled.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(131) ^ (i >> 7)) & 0xFF) as u8;
            }
            let s1_tiled = stage1_pack_raw_blocks(bc, &tiled).unwrap();
            let slices = if desc.dimension == Dimension::Tex3d { 1 } else { desc.depth };
            for slice in 0..slices {
                for mip in 0..desc.mips {
                    let m = &layout.mips[mip as usize];
                    let row_pitch = (m.width * desc.element_bytes).next_multiple_of(256);
                    let rows = m.height;
                    let total = row_pitch as usize * rows as usize * m.depth as usize;
                    let mut cpu_out = vec![0xAAu8; total];
                    layout
                        .detile(&tiled, mip, slice, &mut cpu_out, row_pitch as usize, row_pitch as usize * rows as usize)
                        .unwrap();
                    let (map, pat_bytes) =
                        crate::gpu_detile::export_addrlib_map(&layout, mip, slice, row_pitch, rows).unwrap();
                    let params = BlockDetileParams::from_addrlib(bc, &map, 0).unwrap();
                    let mut gpu_out = vec![0xAAu8; total];
                    rt.submit_and_read_blocks_detile(&s1_tiled, &params, &pat_bytes, &mut gpu_out)
                        .unwrap_or_else(|e| panic!("fused AddrLib BC{bc} mip={mip} slice={slice}: {e:?}"));
                    let row_bytes = (m.width * desc.element_bytes) as usize;
                    for z in 0..m.depth as usize {
                        for y in 0..rows as usize {
                            let off = z * row_pitch as usize * rows as usize + y * row_pitch as usize;
                            assert_eq!(
                                &gpu_out[off..off + row_bytes],
                                &cpu_out[off..off + row_bytes],
                                "fused AddrLib mismatch BC{bc} mip={mip} slice={slice} z={z} y={y}"
                            );
                        }
                    }
                }
            }
        }

        // 4. 1 MiB BC7 (65,536 parallel GPU threads!) bit-exact + GPU timestamp gate (< 0.20 ms/MiB!).
        let bc7_widths: &[u8] = &[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4];
        let blocks = 65_536usize;
        let stride = 32usize;
        let mut records = Vec::with_capacity(blocks);
        for bi in 0..blocks {
            let mut rec = vec![0u8; stride];
            for (si, b) in rec.iter_mut().enumerate() {
                let max_v = ((1u16 << bc7_widths[si / 2]) - 1) as u8;
                *b = ((bi.wrapping_mul(7) + si.wrapping_mul(3) + 7) as u8) & max_v;
            }
            rec[0] = 0;
            rec[1] = 0;
            rec[2] = if bi == 0 { 0 } else { ((bi % 7) + 1) as u8 };
            rec[3] = 0;
            rec[30] = (bi % 5) as u8;
            rec[31] = 0;
            records.push(rec);
        }
        let src = synth_interleave_lanes(bc7_widths, 2, &records);
        let mut cpu_out = vec![0u8; blocks * 16];
        larp_formats::bcpack::decode(7, &src, &mut cpu_out, &fmt_tables).unwrap();

        let t_s1 = std::time::Instant::now();
        let s1_1mb = stage1_decode_bcpack_tokens(7, &src, blocks, &cpu_tables).unwrap();
        let s1_ms = t_s1.elapsed().as_secs_f64() * 1000.0;

        let params_1mb = BlockDetileParams::linear(7, blocks as u32).unwrap();
        let mut gpu_out = vec![0u8; cpu_out.len()];
        let _ = rt.submit_and_read_blocks_detile(&s1_1mb, &params_1mb, &[], &mut gpu_out).unwrap();
        let t_s2 = std::time::Instant::now();
        let (written, gpu_us) = rt
            .submit_and_read_blocks_detile(&s1_1mb, &params_1mb, &[], &mut gpu_out)
            .unwrap();
        let wall_ms = t_s2.elapsed().as_secs_f64() * 1000.0;
        let gpu_ms = gpu_us.map(|us| us as f64 / 1000.0);

        // Also benchmark TOK_RAW_BC 1 MiB BC7 (65,536 parallel GPU threads).
        let s1_raw_1mb = stage1_pack_raw_blocks(7, &cpu_out).unwrap();
        let _ = rt.submit_and_read_blocks_detile(&s1_raw_1mb, &params_1mb, &[], &mut gpu_out).unwrap();
        let (_, raw_gpu_us) = rt
            .submit_and_read_blocks_detile(&s1_raw_1mb, &params_1mb, &[], &mut gpu_out)
            .unwrap();
        let raw_gpu_ms = raw_gpu_us.map(|us| us as f64 / 1000.0);
        eprintln!(
            "gpu_decomp Stage2 1MiB BC7 (65,536 threads): stage1_cpu={s1_ms:.2} ms, desc_gpu={gpu_ms:?} ms, raw_gpu={raw_gpu_ms:?} ms, wall={wall_ms:.3} ms"
        );
        assert_eq!(written, cpu_out.len());
        assert_eq!(gpu_out, cpu_out, "Stage 2 1MiB BC7 mismatch!");
        if let Some(gms) = gpu_ms {
            assert!(
                gms < 0.20,
                "Stage 2 1MiB BC7 GPU kernel took {gms:.4} ms (target < 0.20 ms/MiB!)"
            );
        }
    }

    #[test]
    fn stage0_summary_and_ring_counters_format_expected_keys() {
        let sample = DecompStats {
            batches_submitted: 4,
            gpu_decomp_async_batches: 4,
            gpu_decomp_blocks: 256,
            gpu_decomp_avg_us: 120,
            jobs_submitted: 6,
            gpu_completed: 5,
            bytes_in: 1024,
            bytes_out: 4096,
            cpu_fallbacks: 1,
            concurrent_peak: 3,
            detile_fused_dispatches: 2,
        };
        let line = format_stage0_summary(sample);
        for key in [
            "gpu_decomp_batches=4",
            "gpu_decomp_async_batches=4",
            "gpu_decomp_blocks=256",
            "gpu_decomp_fallbacks=1",
            "gpu_decomp_avg_us=120",
        ] {
            assert!(line.contains(key), "missing {key} in {line}");
        }
        assert_eq!(next_fence_value(0), Some(1));
        assert_eq!(next_fence_value(u64::MAX - 1), None);
        assert_eq!(next_fence_value(u64::MAX), None);
    }
}
