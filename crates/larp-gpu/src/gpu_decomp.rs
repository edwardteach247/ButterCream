//! D3D12 Async Compute decompression pipeline (`gpu_decomp.hlsl`, `cs_6_6`).
//!
//! Batches independent raw/LZ/BCPack-tile AND full Xbox BCPack (`BC1/3/4/5/6H/7`)
//! decompression jobs on a dedicated `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue
//! behind `LARP_GPU_DECOMP=0|1` (default `0` for clean Tier 1 A/B). Zero
//! allocations, zero threads, and zero locks when disabled.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Threading::{CreateEventW, ResetEvent, WaitForSingleObject};

/// HLSL source compiled via Windows SDK `dxc.exe -T cs_6_6 -E main -O3`.
pub const SHADER_SOURCE: &str = include_str!("gpu_decomp.hlsl");
pub const SHADER_ENTRY: &str = "main";
pub const SHADER_PROFILE: &str = "cs_6_6";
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
    pub jobs_submitted: u64,
    pub gpu_completed: u64,
    pub bytes_in: u64,
    pub bytes_out: u64,
    pub cpu_fallbacks: u64,
}

static BATCHES_SUBMITTED: AtomicU64 = AtomicU64::new(0);
static JOBS_SUBMITTED: AtomicU64 = AtomicU64::new(0);
static GPU_COMPLETED: AtomicU64 = AtomicU64::new(0);
static BYTES_IN: AtomicU64 = AtomicU64::new(0);
static BYTES_OUT: AtomicU64 = AtomicU64::new(0);
static CPU_FALLBACKS: AtomicU64 = AtomicU64::new(0);

static ATTACHED_DEVICE: OnceLock<ID3D12Device> = OnceLock::new();
static RUNTIME: OnceLock<Option<Mutex<GpuDecompRuntime>>> = OnceLock::new();

fn parse_enabled(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

/// Returns `true` when `LARP_GPU_DECOMP=1` (default `false`).
#[inline]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_enabled(std::env::var("LARP_GPU_DECOMP").ok().as_deref());
        if on {
            tracing::info!(
                min_bytes = MIN_ASYNC_BYTES,
                profile = SHADER_PROFILE,
                "gpu_decomp: LARP_GPU_DECOMP=1 active (Async Compute Xbox BCPack cs_6_6 pipeline; CPU fallback for serial RFC 1951 zlib)"
            );
        }
        on
    })
}

/// Attaches the live D3D12 device so `try_decode_xbox_bcpack` can submit jobs
/// to a dedicated `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue when `LARP_GPU_DECOMP=1`.
pub fn attach_device(device: &ID3D12Device) {
    let _ = ATTACHED_DEVICE.set(device.clone());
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
    DecompStats {
        batches_submitted: BATCHES_SUBMITTED.load(Ordering::Relaxed),
        jobs_submitted: JOBS_SUBMITTED.load(Ordering::Relaxed),
        gpu_completed: GPU_COMPLETED.load(Ordering::Relaxed),
        bytes_in: BYTES_IN.load(Ordering::Relaxed),
        bytes_out: BYTES_OUT.load(Ordering::Relaxed),
        cpu_fallbacks: CPU_FALLBACKS.load(Ordering::Relaxed),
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

/// Attempts to decode an Xbox BCPack stream on the real D3D12 Async Compute queue.
/// Returns `Ok(Some(written))` only after fence completion confirms `status == dst.len()`.
/// Returns `Ok(None)` when disabled, below `MIN_ASYNC_BYTES`, no device attached,
/// or on GPU fallback (caller runs CPU `bcpack`).
pub fn try_decode_xbox_bcpack(bc: u8, src: &[u8], dst: &mut [u8]) -> Result<Option<usize>, DecompError> {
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
    let runtime_opt = RUNTIME.get_or_init(|| match GpuDecompRuntime::new_builtin(device) {
        Ok(rt) => {
            tracing::info!("gpu_decomp: D3D12 Async Compute queue + Xbox BCPack cs_6_6 PSO ready");
            Some(Mutex::new(rt))
        }
        Err(err) => {
            tracing::warn!(?err, "gpu_decomp: Async Compute init failed; staying on CPU bcpack");
            None
        }
    });
    let Some(rt_lock) = runtime_opt.as_ref() else {
        CPU_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        return Ok(None);
    };
    let mut ring = BatchRing::new(1, 1, src.len().saturating_add(16), dst.len().saturating_add(16));
    ring.push_job(DecompCodec::XboxBcPack, u32::from(bc), src, dst.len(), 0)?;
    let Some(batch) = ring.seal_batch()? else {
        return Ok(None);
    };
    let mut rt = rt_lock.lock().unwrap_or_else(|e| e.into_inner());
    match rt.submit_and_read_batch(&batch) {
        Ok(results) => {
            if let Some((status, data)) = results.into_iter().next()
                && status == dst.len() as u32
                && data.len() == dst.len()
            {
                dst.copy_from_slice(&data);
                JOBS_SUBMITTED.fetch_add(1, Ordering::Relaxed);
                GPU_COMPLETED.fetch_add(1, Ordering::Relaxed);
                BYTES_IN.fetch_add(src.len() as u64, Ordering::Relaxed);
                BYTES_OUT.fetch_add(dst.len() as u64, Ordering::Relaxed);
                return Ok(Some(dst.len()));
            }
            CPU_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            Ok(None)
        }
        Err(_) => {
            CPU_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            Ok(None)
        }
    }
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
        DecompCodec::XboxBcPack => {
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

/// Locates `dxc.exe` (PATH first, then latest Windows 10/11 SDK x64 bin).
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

/// Compiles `gpu_decomp.hlsl` via `dxc.exe -T cs_6_6 -E main -O3 -WX`.
pub fn compile_dxil_with_dxc() -> Result<Vec<u8>, DecompError> {
    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let dxc = find_dxc().ok_or(DecompError::ShaderCompileFailed)?;
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("larp_gpu_decomp_{}_{seq}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let hlsl_path = dir.join("gpu_decomp.hlsl");
    let dxil_path = dir.join("gpu_decomp.dxil");
    std::fs::write(&hlsl_path, SHADER_SOURCE).map_err(|_| DecompError::ShaderCompileFailed)?;
    let status = std::process::Command::new(dxc)
        .args(["-T", SHADER_PROFILE, "-E", SHADER_ENTRY, "-O3", "-WX"])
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

/// Receipt for an in-flight asynchronous GPU decompression batch.
#[derive(Clone, Debug)]
pub struct InFlightBatch {
    pub slot_index: usize,
    pub fence_value: u64,
    jobs: Vec<DecompJob>,
    total_dst_bytes: usize,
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
    dst_default: ID3D12Resource,
    dst_readback: ID3D12Resource,
    status_default: ID3D12Resource,
    status_readback: ID3D12Resource,
    scratch_default: ID3D12Resource,
    cap_jobs: usize,
    cap_src: usize,
    cap_dst: usize,
    cap_scratch: usize,
}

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
    fn new(device: &ID3D12Device, pso: &ID3D12PipelineState) -> Result<Self, DecompError> {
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

        Ok(Self {
            allocator,
            cmd_list,
            cmd_list7,
            fence_event,
            fence_value: 0,
            jobs_upload,
            src_upload,
            dst_default,
            dst_readback,
            status_default,
            status_readback,
            scratch_default,
            cap_jobs,
            cap_src,
            cap_dst,
            cap_scratch,
        })
    }

    fn ensure_capacity(&mut self, device: &ID3D12Device, batch: &FramedBatch) -> Result<(), DecompError> {
        let need_jobs = batch.jobs.len();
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
        if batch.src_payload.len() > self.cap_src {
            let cap = batch.src_payload.len().next_power_of_two();
            self.src_upload = create_buffer(
                device,
                D3D12_HEAP_TYPE_UPLOAD,
                cap as u64,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            )
            .map_err(|_| DecompError::GpuDispatchFailed)?;
            self.cap_src = cap;
        }
        if batch.total_dst_bytes > self.cap_dst {
            let cap = batch.total_dst_bytes.next_power_of_two();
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
        if batch.total_scratch_bytes > self.cap_scratch {
            let cap = batch.total_scratch_bytes.next_power_of_two();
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

/// Real D3D12 Async Compute decompression runtime with dedicated COMPUTE queue,
/// triple-buffered (3-slot) allocator/staging ring, batched Enhanced Barriers
/// (`ID3D12GraphicsCommandList7::Barrier`), `bcpack-tables` buffer, and
/// monotonic fence tracking with `u64::MAX` TDR detection.
pub struct GpuDecompRuntime {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    next_fence: u64,
    cursor: usize,
    pipeline: GpuDecompPipeline,
    tables_buf: ID3D12Resource,
    slots: [DecompRingSlot; RING_SLOTS],
}

// SAFETY: guarded externally by `Mutex` and uses thread-safe D3D12/event handles.
unsafe impl Send for GpuDecompRuntime {}

impl GpuDecompRuntime {
    /// Creates an Async Compute runtime by compiling `gpu_decomp.hlsl` via `dxc.exe`
    /// and pre-uploading the shipped `bcpack-tables.bin`.
    pub fn new_builtin(device: &ID3D12Device) -> Result<Self, DecompError> {
        let dxil = compile_dxil_with_dxc()?;
        Self::new(device, &dxil, larp_formats::bcpack::IDENTITY[1])
    }

    /// Creates a triple-buffered Async Compute runtime from pre-compiled DXIL and
    /// raw `bcpack-tables.bin`. Requires `ID3D12GraphicsCommandList7` Enhanced Barriers.
    pub fn new(
        device: &ID3D12Device,
        dxil_bytes: &[u8],
        raw_tables: &[u8],
    ) -> Result<Self, DecompError> {
        let packed_tables = pack_bcpack_tables(raw_tables)?;
        let pipeline = GpuDecompPipeline::from_dxil(device, dxil_bytes)
            .map_err(|_| DecompError::GpuDispatchFailed)?;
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
            tables_buf.Map(0, None, Some(&mut ptr)).map_err(|_| DecompError::GpuDispatchFailed)?;
            std::ptr::copy_nonoverlapping(packed_tables.as_ptr(), ptr.cast::<u8>(), packed_tables.len());
            tables_buf.Unmap(0, None);
        }

        let slots = [
            DecompRingSlot::new(device, &pipeline.pso)?,
            DecompRingSlot::new(device, &pipeline.pso)?,
            DecompRingSlot::new(device, &pipeline.pso)?,
        ];

        Ok(Self {
            device: device.clone(),
            queue,
            fence,
            next_fence: 0,
            cursor: 0,
            pipeline,
            tables_buf,
            slots,
        })
    }

    /// Uploads and submits `batch` into the next ring slot (`0..RING_SLOTS`) using
    /// batched Enhanced Barriers, waiting only if that specific slot is still in flight.
    pub fn submit_batch_async(&mut self, batch: &FramedBatch) -> Result<InFlightBatch, DecompError> {
        let slot_index = self.cursor % RING_SLOTS;
        self.cursor = (slot_index + 1) % RING_SLOTS;
        let slot = &mut self.slots[slot_index];
        // Reclaim only this ring slot's prior GPU submission (allows 2 other slots in flight).
        wait_for_fence_value(&self.device, &self.fence, slot.fence_event, slot.fence_value)?;
        slot.ensure_capacity(&self.device, batch)?;

        let jobs_bytes = unsafe {
            std::slice::from_raw_parts(
                batch.jobs.as_ptr().cast::<u8>(),
                batch.jobs.len() * std::mem::size_of::<DecompJob>(),
            )
        };
        unsafe {
            let mut ptr = std::ptr::null_mut();
            slot.jobs_upload.Map(0, None, Some(&mut ptr)).map_err(|_| DecompError::GpuDispatchFailed)?;
            std::ptr::copy_nonoverlapping(jobs_bytes.as_ptr(), ptr.cast::<u8>(), jobs_bytes.len());
            slot.jobs_upload.Unmap(0, None);

            if !batch.src_payload.is_empty() {
                let mut sptr = std::ptr::null_mut();
                slot.src_upload.Map(0, None, Some(&mut sptr)).map_err(|_| DecompError::GpuDispatchFailed)?;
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

            let list: ID3D12CommandList =
                windows::core::Interface::cast(&slot.cmd_list).map_err(|_| DecompError::GpuDispatchFailed)?;
            self.queue.ExecuteCommandLists(&[Some(list)]);

            let target = self.next_fence.saturating_add(1);
            if target == u64::MAX {
                return Err(DecompError::DeviceLost);
            }
            self.next_fence = target;
            slot.fence_value = target;
            self.queue.Signal(&self.fence, target).map_err(|_| DecompError::DeviceLost)?;

            Ok(InFlightBatch {
                slot_index,
                fence_value: target,
                jobs: batch.jobs.clone(),
                total_dst_bytes: batch.total_dst_bytes,
            })
        }
    }

    /// Waits on `inflight`'s monotonic fence (guarding `u64::MAX` TDR) and reads back
    /// its status words and decoded destination slices from the slot's readback buffers.
    pub fn wait_and_read_batch(
        &mut self,
        inflight: InFlightBatch,
    ) -> Result<Vec<(u32, Vec<u8>)>, DecompError> {
        let slot = &self.slots[inflight.slot_index];
        wait_for_fence_value(&self.device, &self.fence, slot.fence_event, inflight.fence_value)?;
        unsafe {
            let mut out = Vec::with_capacity(inflight.jobs.len());
            let mut st_ptr = std::ptr::null_mut();
            slot.status_readback
                .Map(0, None, Some(&mut st_ptr))
                .map_err(|_| DecompError::GpuDispatchFailed)?;
            let statuses = std::slice::from_raw_parts(st_ptr.cast::<u32>(), inflight.jobs.len()).to_vec();
            slot.status_readback.Unmap(0, None);

            let mut dst_all = vec![0u8; inflight.total_dst_bytes];
            if inflight.total_dst_bytes > 0 {
                let mut dptr = std::ptr::null_mut();
                slot.dst_readback
                    .Map(0, None, Some(&mut dptr))
                    .map_err(|_| DecompError::GpuDispatchFailed)?;
                std::ptr::copy_nonoverlapping(
                    dptr.cast::<u8>(),
                    dst_all.as_mut_ptr(),
                    inflight.total_dst_bytes,
                );
                slot.dst_readback.Unmap(0, None);
            }

            for (job, status) in inflight.jobs.iter().zip(statuses) {
                let start = job.dst_offset as usize;
                let end = start + job.dst_len as usize;
                out.push((status, dst_all[start..end].to_vec()));
            }
            Ok(out)
        }
    }

    /// Uploads `batch`, dispatches `gpu_decomp.hlsl` on the dedicated Async Compute
    /// queue via the triple-buffered Enhanced Barrier ring, waits on the fence, and
    /// copies outputs back.
    pub fn submit_and_read_batch(
        &mut self,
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
    fn env_flag_defaults_off_and_parses_opt_in() {
        assert!(!parse_enabled(None));
        assert!(!parse_enabled(Some("0")));
        assert!(!parse_enabled(Some("off")));
        assert!(parse_enabled(Some("1")));
        assert!(parse_enabled(Some("on")));
        assert!(parse_enabled(Some("TRUE")));
        if std::env::var_os("LARP_GPU_DECOMP").is_none() {
            assert!(!enabled());
            assert!(!observe_dstorage_request(DstorageHint::BcPack, 1 << 20, 1 << 20));
        }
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
        let dxil = compile_dxil_with_dxc().expect("dxc.exe compiles gpu_decomp.hlsl cs_6_6 -WX");
        let Some(device) = make_d3d12_test_device() else {
            eprintln!("gpu_decomp: no D3D12/WARP device available; verified DXIL compile only");
            return;
        };
        let raw_tables = synth_bcpack_tables();
        let tables = larp_formats::bcpack::Tables::parse(&raw_tables).unwrap();
        let mut rt = GpuDecompRuntime::new(&device, &dxil, &raw_tables).expect("Async Compute runtime");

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
        let dxil = compile_dxil_with_dxc().expect("dxc.exe compiles gpu_decomp.hlsl cs_6_6 -WX");
        let Some(device) = make_d3d12_test_device() else {
            eprintln!("gpu_decomp: no D3D12/WARP device available; skipped hardware ring/1MiB test");
            return;
        };
        let raw_tables = synth_bcpack_tables();
        let tables = larp_formats::bcpack::Tables::parse(&raw_tables).unwrap();
        let mut rt = GpuDecompRuntime::new(&device, &dxil, &raw_tables).expect("Async Compute runtime");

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
}
