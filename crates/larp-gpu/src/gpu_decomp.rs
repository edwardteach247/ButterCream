//! D3D12 Async Compute decompression pipeline (`gpu_decomp.hlsl`, `cs_6_6`).
//!
//! Batches independent block/LZ/BCPack-tile decompression jobs behind
//! `LARP_GPU_DECOMP=0|1` (default `0` for clean Tier 1 A/B and bit-exact CPU
//! validation). Zero allocations and zero locks when disabled.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;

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
/// Flag selecting 16-byte BC2/3/5/6H/7 blocks (clear = 8-byte BC1/4 blocks).
pub const BCPACK_FLAG_16B: u32 = 1;

/// Codec identifiers matching `CODEC_*` constants in `gpu_decomp.hlsl`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecompCodec {
    RawCopy = 0,
    LzBlock = 1,
    BcPackTile = 2,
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
    pub reserved: u32,
}

const _: () = assert!(std::mem::size_of::<DecompJob>() == 32);

/// Errors returned by CPU reference decompression or batch ring framing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecompError {
    MalformedStream,
    OutputOverflow,
    SizeMismatch,
    UnalignedOffset,
    RingFull,
    BufferTooLarge,
}

/// Snapshot of runtime decompression telemetry counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecompStats {
    pub batches_submitted: u64,
    pub jobs_submitted: u64,
    pub bytes_in: u64,
    pub bytes_out: u64,
    pub cpu_fallbacks: u64,
}

static BATCHES_SUBMITTED: AtomicU64 = AtomicU64::new(0);
static JOBS_SUBMITTED: AtomicU64 = AtomicU64::new(0);
static BYTES_IN: AtomicU64 = AtomicU64::new(0);
static BYTES_OUT: AtomicU64 = AtomicU64::new(0);
static CPU_FALLBACKS: AtomicU64 = AtomicU64::new(0);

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
                "gpu_decomp: LARP_GPU_DECOMP=1 active (batched Async Compute pipeline enabled; CPU fallback for serial RFC 1951 streams)"
            );
        }
        on
    })
}

/// Returns current telemetry counters.
pub fn stats() -> DecompStats {
    DecompStats {
        batches_submitted: BATCHES_SUBMITTED.load(Ordering::Relaxed),
        jobs_submitted: JOBS_SUBMITTED.load(Ordering::Relaxed),
        bytes_in: BYTES_IN.load(Ordering::Relaxed),
        bytes_out: BYTES_OUT.load(Ordering::Relaxed),
        cpu_fallbacks: CPU_FALLBACKS.load(Ordering::Relaxed),
    }
}

/// Lightweight hook called from `dstorage::unpack` when `LARP_GPU_DECOMP=1`.
/// Returns `true` only if the caller can skip CPU decode (currently returns
/// `false` while recording eligibility/fallback metrics until a live Async
/// Compute queue readback fence is attached, ensuring bit-exact output).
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
                // Monolithic RFC 1951 streams remain CPU-decoded via libdeflate 1.27.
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

/// Framed GPU decompression batch ready to upload into D3D12 SRV/UAV buffers.
#[derive(Clone, Debug)]
pub struct FramedBatch {
    pub slot_index: usize,
    pub jobs: Vec<DecompJob>,
    pub src_payload: Vec<u8>,
    pub total_dst_bytes: usize,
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
        }
    }

    pub fn pending_count(&self) -> usize {
        self.pending_jobs.len()
    }

    pub fn in_flight_slots(&self) -> usize {
        self.slots.iter().filter(|&&busy| busy).count()
    }

    /// Appends one decompression job with automatic 4-byte alignment padding.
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
            reserved: 0,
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
        self.pending_dst_cursor = 0;

        BATCHES_SUBMITTED.fetch_add(1, Ordering::Relaxed);
        Ok(Some(FramedBatch {
            slot_index,
            jobs,
            src_payload,
            total_dst_bytes,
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
        // Greedy backward search over up to 4096 bytes for simple, deterministic matches.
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

/// D3D12 Async Compute pipeline resources matching `gpu_decomp.hlsl` (`b0`, `t0`, `t1`, `u0`, `u1`).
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
            // b0: g_job_count, g_mode_flags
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
            // t0: StructuredBuffer<DecompJob>
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            // t1: ByteAddressBuffer Src
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 1, RegisterSpace: 0 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            // u0: RWByteAddressBuffer Dst
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            // u1: RWStructuredBuffer<uint> Status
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
        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(root_signature.clone())),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: dxil_bytes.as_ptr().cast(),
                BytecodeLength: dxil_bytes.len(),
            },
            NodeMask: 0,
            CachedPSO: D3D12_CACHED_PIPELINE_STATE::default(),
            Flags: D3D12_PIPELINE_STATE_FLAG_NONE,
        };
        let pso: ID3D12PipelineState = unsafe { device.CreateComputePipelineState(&pso_desc)? };
        Ok(Self { root_signature, pso })
    }

    /// Records a batched Async Compute dispatch (1 threadgroup per job).
    pub fn record_dispatch(
        &self,
        cmd_list: &ID3D12GraphicsCommandList,
        job_count: u32,
        mode_flags: u32,
        jobs_va: u64,
        src_va: u64,
        dst_va: u64,
        status_va: u64,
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
            cmd_list.SetComputeRootUnorderedAccessView(3, dst_va);
            cmd_list.SetComputeRootUnorderedAccessView(4, status_va);
            cmd_list.Dispatch(job_count, 1, 1);
        }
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
            "register(u0)",
            "register(u1)",
            "CODEC_RAW_COPY = 0u",
            "CODEC_LZ_BLOCK = 1u",
            "CODEC_BCPACK_TILE = 2u",
            "STATUS_ERROR = 0xFFFFFFFFu",
            "BCPACK_FLAG_16B = 1u",
        ] {
            assert!(SHADER_SOURCE.contains(token), "missing {token} in gpu_decomp.hlsl");
        }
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
        assert_eq!(b0.jobs[1].src_offset, 4); // 4-byte aligned!
        assert_eq!(b0.jobs[1].dst_offset, 4);
        assert_eq!(b0.src_payload.len(), 12); // 4 + align4(5)
        assert_eq!(b0.total_dst_bytes, 12); // 4 + align4(8)

        ring.push_job(DecompCodec::BcPackTile, BCPACK_FLAG_16B, &[0; 8], 16, 0).unwrap();
        let b1 = ring.seal_batch().unwrap().expect("batch 1");
        assert_eq!(b1.slot_index, 1);
        assert_eq!(ring.in_flight_slots(), 2);

        // Ring full when both slots busy.
        ring.push_job(DecompCodec::RawCopy, 0, &[9; 4], 4, 0).unwrap();
        assert_eq!(ring.seal_batch().unwrap_err(), DecompError::RingFull);

        // Releasing slot 0 allows immediate wraparound reuse.
        ring.release_slot(b0.slot_index);
        let b2 = ring.seal_batch().unwrap().expect("batch 2");
        assert_eq!(b2.slot_index, 0);
        ring.release_slot(b1.slot_index);
        ring.release_slot(b2.slot_index);
        assert_eq!(ring.in_flight_slots(), 0);
    }

    #[test]
    fn raw_lz_and_bcpack_tile_codecs_round_trip_and_reject_corruption() {
        // Raw copy
        let raw = vec![0xA5u8; 73];
        let mut out = vec![0u8; raw.len()];
        assert_eq!(decode_job_cpu(DecompCodec::RawCopy, 0, &raw, &mut out), Ok(raw.len()));
        assert_eq!(out, raw);
        assert_eq!(
            decode_job_cpu(DecompCodec::RawCopy, 0, &raw, &mut out[..10]),
            Err(DecompError::SizeMismatch)
        );

        // LZ block: RLE overlapping offset=1, repeating offset=3, extended literals >= 15
        let mut lz_input = Vec::new();
        lz_input.extend_from_slice(b"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789");
        lz_input.extend(std::iter::repeat_n(b'Z', 512));
        for _ in 0..80 {
            lz_input.extend_from_slice(b"XYZ");
        }
        lz_input.extend_from_slice(b"tail!");
        let enc = encode_lz_block(&lz_input);
        assert!(enc.len() < lz_input.len(), "expected LZ compression");
        let mut lz_out = vec![0u8; lz_input.len()];
        assert_eq!(decode_job_cpu(DecompCodec::LzBlock, 0, &enc, &mut lz_out), Ok(lz_input.len()));
        assert_eq!(lz_out, lz_input);

        // Reject invalid LZ match offset 0.
        let bad_lz = [0x10u8, b'A', 0x00, 0x00];
        let mut bad_out = [0u8; 16];
        assert_eq!(decode_lz_block_cpu(&bad_lz, &mut bad_out), Err(DecompError::MalformedStream));

        // BCPack tile: both 8-byte (BC1/4) and 16-byte (BC7/BC6H) with literal/repeat/zero modes.
        for block_16b in [false, true] {
            let stride = if block_16b { 16usize } else { 8usize };
            let mut blocks = Vec::new();
            let b_a: Vec<u8> = (0..stride).map(|i| (i as u8).wrapping_mul(17).wrapping_add(3)).collect();
            blocks.extend_from_slice(&b_a);
            blocks.extend_from_slice(&b_a); // repeat
            blocks.extend(std::iter::repeat_n(0u8, stride)); // zero
            blocks.extend(std::iter::repeat_n(0u8, stride)); // zero
            let b_b: Vec<u8> = (0..stride).map(|i| 0xF0u8 ^ (i as u8)).collect();
            blocks.extend_from_slice(&b_b);
            blocks.extend_from_slice(&b_b); // repeat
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
}
