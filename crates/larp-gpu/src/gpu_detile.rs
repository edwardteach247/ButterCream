//! GPU compute texture detiling (`cs_5_1`) for RDNA2 AddrLib non-XOR layouts.
//!
//! Controlled by `LARP_GPU_DETILE`:
//! - `0` / `off` / `false` / `no`: CPU 4x WC-burst detile.
//! - unset / `auto`: CPU detile on `<= 20 GiB` cards (saves GPU cycles on GPU-bound cards),
//!   auto-enabled GPU compute detile for `>= 256 KiB` mips on `>= 20 GiB` GPUs (RTX 4090/5090).
//! - `1` / `on` / `true`: GPU compute detile for eligible textures `>= 64 KiB`.
//! - `<N>` (positive integer in KiB, e.g. `256`): GPU compute detile for `>= N KiB`.

use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use larp_formats::texture::{Dimension, Layout, Swizzle};

/// Maximum single-op tiled or detiled size routed through GPU compute detile (64 MiB).
const MAX_OP_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum pooled VRAM kept across frames for transient detile staging buffers (32 MiB).
const POOL_BUDGET_BYTES: u64 = 32 * 1024 * 1024;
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
    /// Upload buffer holding `[pat_x, pat_y, pat_z, pad, raw_tiled_bytes]`.
    pub(crate) src_buffer: std::sync::Arc<crate::host::PooledUpload>,
    /// Byte offset inside `src_buffer` where `[pat_x, ...]` begins (512-byte aligned).
    pub(crate) src_offset: u64,
    /// Total linear bytes required in the transient VRAM staging buffer.
    pub(crate) dst_total: u64,
    /// One compute dispatch per subresource in this read.
    pub(crate) jobs: Vec<Job>,
    /// Target subresources and their footprints relative to the start of this batch's
    /// slice in the staging buffer (`CopyTextureRegion` adds the slice's base offset).
    pub(crate) copies: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Batch {}

/// Minimum dedicated VRAM to auto-offload (`>= 16 KiB`) mip detiles to GPU compute (Wave D.4).
const AUTO_VRAM_THRESHOLD: u64 = 20 << 30;
const AUTO_DETILE_BYTES: u64 = 16 * 1024;

fn parse_threshold_for_vram(val: Option<&str>, adapter_vram: u64) -> Option<u64> {
    match val.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("" | "auto") => (adapter_vram >= AUTO_VRAM_THRESHOLD).then_some(AUTO_DETILE_BYTES),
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
    *THRESHOLD.get_or_init(|| {
        let env = std::env::var("LARP_GPU_DETILE").ok();
        let vram = crate::host::host().map_or(0, |h| h.adapter_memory());
        let t = parse_threshold_for_vram(env.as_deref(), vram);
        match t {
            Some(bytes) => tracing::info!(
                threshold_kib = bytes / 1024,
                vram_gib = vram >> 30,
                "gpu_detile: LARP_GPU_DETILE active (compute detiling for >= {} KiB streamed mips)",
                bytes / 1024
            ),
            None => tracing::info!("gpu_detile: LARP_GPU_DETILE=0 (CPU detiling)"),
        }
        t
    })
}

struct Pipeline {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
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
};

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height || id.z >= depth) return;

    uint z_idx = first_slice + id.z;
    uint slice = thick != 0u ? (z_idx >> bd_log2) : z_idx;
    uint inner = thick != 0u ? (z_idx & ((1u << bd_log2) - 1u)) : 0u;

    uint x_t = id.x + tail_x;
    uint y_t = id.y + tail_y;

    uint pat_x = Src.Load((x_t & ((1u << bw_log2) - 1u)) << 2);
    uint pat_y = Src.Load(pat_y_off + ((y_t & ((1u << bh_log2) - 1u)) << 2));
    uint pat_z = Src.Load(pat_z_off + (inner << 2));

    uint row_blocks = (y_t >> bh_log2) * pitch_blocks;
    uint row_off = (row_blocks << log2_align) + (pat_y | pat_z);
    uint col_off = ((x_t >> bw_log2) << log2_align) + pat_x;

    uint src_off = tiled_base + slice * slice_size + mip_offset + row_off + col_off;
    uint dst_off = dst_base + id.z * depth_pitch + id.y * row_pitch + id.x * elem_bytes;

    if (elem_bytes == 16u) {
        Dst.Store4(dst_off, Src.Load4(src_off));
    } else if (elem_bytes == 8u) {
        Dst.Store2(dst_off, Src.Load2(src_off));
    } else {
        Dst.Store(dst_off, Src.Load(src_off));
    }
}
"#;

fn compile_shader() -> windows::core::Result<ID3DBlob> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: static source bytes; out pointers owned by us.
    let compiled = unsafe {
        D3DCompile(
            SOURCE.as_ptr().cast(),
            SOURCE.len(),
            s!("gpu_detile"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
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

fn make_pipeline(device: &ID3D12Device) -> windows::core::Result<Pipeline> {
    let code = compile_shader()?;
    let root = crate::host::root_signature_from_params(
        device,
        &[
            crate::host::root_param_constants(0, 21),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        ],
    )?;
    // SAFETY: valid compiled DXBC blob and live root signature.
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
        Ok(Pipeline { root, pso })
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
    let Some(host) = crate::host::host() else {
        return false;
    };
    if pipeline(&host.device).is_none() {
        return false;
    }
    // Pre-allocate an 8 MiB reusable staging buffer once on this background IO thread
    // so `Host::mips_send` never stalls the submit thread inside `CreateCommittedResource`.
    static PREWARMED: OnceLock<()> = OnceLock::new();
    PREWARMED.get_or_init(|| {
        if let Some((buf, size, state)) = alloc_scratch(&host.device, 8 * 1024 * 1024) {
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

/// Writes `[pat_x, pat_y, pat_z, zero-pad, tiled_bytes]` into upload memory at `dst`.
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
    (pat_y_off, pat_z_off, tiled_base)
}

/// Builds a compute dispatch [`Job`] for one subresource `(mip, slice)` of `layout`.
/// Returns `None` if bounds/overflow checks fail (caller falls back to CPU detile).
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
    let m = layout.mips.get(mip as usize)?;
    if m.width == 0 || m.height == 0 || m.depth == 0 {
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
    if (src_len as u64) < layout.bytes_from(mip) {
        return None;
    }
    let row_pitch = footprint.Footprint.RowPitch;
    let depth_pitch = row_pitch.checked_mul(rows)?;
    let dst_base = u32::try_from(footprint.Offset).ok()?;
    let slice_size = u32::try_from(layout.slice_size).ok()?;
    let mip_offset = u32::try_from(m.offset).ok()?;
    if row_pitch % 4 != 0 || dst_base % 4 != 0 {
        return None;
    }
    let [bw, bh, bd] = layout.block;
    let (tail_x, tail_y) = m.tail.map_or((0, 0), |t| (t.x, t.y));
    let pitch_blocks = m.pitch / bw;
    let params = [
        m.width,
        m.height,
        m.depth,
        first_slice,
        layout.desc.element_bytes,
        bw.trailing_zeros(),
        bh.trailing_zeros(),
        bd.trailing_zeros(),
        layout.alignment.trailing_zeros(),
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
        return None;
    }
    Some(Job { params, groups })
}

struct ScratchEntry {
    ready_after: u64,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    buffer: ID3D12Resource,
}

// SAFETY: D3D12 resources are free-threaded; entries are guarded by `SCRATCH_POOL`.
unsafe impl Send for ScratchEntry {}

static SCRATCH_POOL: Mutex<Vec<ScratchEntry>> = Mutex::new(Vec::new());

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
    {
        let mut pool = SCRATCH_POOL.lock().unwrap_or_else(|e| e.into_inner());
        let mut best: Option<usize> = None;
        for (i, e) in pool.iter().enumerate() {
            if e.ready_after <= completed_submission && e.size >= want {
                if best.is_none_or(|b| e.size < pool[b].size) {
                    best = Some(i);
                }
            }
        }
        if let Some(i) = best {
            let e = pool.swap_remove(i);
            return Some((e.buffer, e.size, e.state));
        }
    }
    alloc_scratch(device, want.max(8 * 1024 * 1024))
}

/// Returns a staging buffer to the pool after submission `submission` finishes.
pub(crate) fn return_scratch(buffer: ID3D12Resource, size: u64, state: D3D12_RESOURCE_STATES, submission: u64) {
    let mut pool = SCRATCH_POOL.lock().unwrap_or_else(|e| e.into_inner());
    let current_bytes: u64 = pool.iter().map(|e| e.size).sum();
    if current_bytes.saturating_add(size) <= POOL_BUDGET_BYTES {
        pool.push(ScratchEntry { ready_after: submission, size, state, buffer });
    } else {
        // Drop off-thread via reaper (keep alive until submission completes by caller's `buffers`).
        drop(pool);
        crate::host::reap_now(0, buffer);
    }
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
    let mut offsets = Vec::with_capacity(batches.len());
    let mut cur = 0u64;
    for b in batches {
        cur = cur.next_multiple_of(SCRATCH_ALIGN);
        offsets.push(cur);
        cur += b.dst_total;
    }
    unsafe {
        if scratch_state != D3D12_RESOURCE_STATE_COMMON && scratch_state != D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
            let to_uav = crate::host::transition(scratch, scratch_state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            list.ResourceBarrier(&[to_uav]);
        }
        list.SetPipelineState(&pipe.pso);
        list.SetComputeRootSignature(&pipe.root);
        let scratch_gpu = scratch.GetGPUVirtualAddress();
        for (batch, &slice_base) in batches.iter().zip(&offsets) {
            let src_gpu = batch.src_buffer.resource().GetGPUVirtualAddress() + batch.src_offset;
            list.SetComputeRootShaderResourceView(1, src_gpu);
            list.SetComputeRootUnorderedAccessView(2, scratch_gpu + slice_base);
            for job in &batch.jobs {
                list.SetComputeRoot32BitConstants(0, 21, job.params.as_ptr().cast(), 0);
                list.Dispatch(job.groups[0], job.groups[1], job.groups[2]);
            }
        }
        let to_copy_src = crate::host::transition(
            scratch,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        );
        list.ResourceBarrier(&[to_copy_src]);
    }
    Some(offsets)
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_formats::texture::{Desc, Dimension, Layout, Swizzle};

    /// Software mirror of `SOURCE` HLSL shader so we can verify bit-for-bit equality
    /// against `Layout::detile` without requiring a GPU device in unit tests.
    fn emulate_shader(src: &[u8], dst: &mut [u8], job: &Job) {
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
                    let z_idx = first_slice + z;
                    let slice = if thick != 0 { z_idx >> bd_log2 } else { z_idx };
                    let inner = if thick != 0 { z_idx & ((1u32 << bd_log2) - 1) } else { 0 };
                    let x_t = x + tail_x;
                    let y_t = y + tail_y;
                    let pat_x = load_u32((x_t & ((1u32 << bw_log2) - 1)) << 2);
                    let pat_y = load_u32(pat_y_off + ((y_t & ((1u32 << bh_log2) - 1)) << 2));
                    let pat_z = load_u32(pat_z_off + (inner << 2));
                    let row_blocks = (y_t >> bh_log2) * pitch_blocks;
                    let row_off = (row_blocks << log2_align) + (pat_y | pat_z);
                    let col_off = ((x_t >> bw_log2) << log2_align) + pat_x;
                    let src_off = (tiled_base + slice * slice_size + mip_offset + row_off + col_off) as usize;
                    let dst_off = (dst_base + z * depth_pitch + y * row_pitch + x * elem_bytes) as usize;
                    dst[dst_off..dst_off + elem_bytes as usize]
                        .copy_from_slice(&src[src_off..src_off + elem_bytes as usize]);
                }
            }
        }
    }

    #[test]
    fn shader_compiles_cleanly() {
        let blob = compile_shader().expect("gpu_detile cs_5_1 shader must compile via D3DCompile");
        // SAFETY: valid blob.
        let len = unsafe { blob.GetBufferSize() };
        assert!(len > 64, "compiled DXBC should be non-empty, got {len}");
    }

    #[test]
    fn threshold_parsing_handles_all_modes() {
        assert_eq!(parse_threshold_for_vram(None, 12 << 30), None);
        assert_eq!(parse_threshold_for_vram(Some("auto"), 12 << 30), None);
        assert_eq!(parse_threshold_for_vram(None, 24 << 30), Some(16 * 1024));
        assert_eq!(parse_threshold_for_vram(Some("auto"), 32 << 30), Some(16 * 1024));
        assert_eq!(parse_threshold_for_vram(Some("0"), 32 << 30), None);
        assert_eq!(parse_threshold_for_vram(Some("off"), 32 << 30), None);
        assert_eq!(parse_threshold_for_vram(Some("1"), 12 << 30), Some(64 * 1024));
        assert_eq!(parse_threshold_for_vram(Some("512"), 12 << 30), Some(512 * 1024));
    }

    #[test]
    fn shader_addressing_matches_cpu_detile_bit_for_bit() {
        let cases = [
            // BC7 2D with mip chain + tail (16-byte blocks, 64KB_S)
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
            // BC1 2D array (8-byte blocks, 4KB_D)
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
            // RGBA8 2D (4-byte elements, 256B_S)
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
            // RGBA8 thick 3D volume (4-byte elements, 64KB_S)
            Desc {
                dimension: Dimension::Tex3d,
                width: 32,
                height: 24,
                depth: 12,
                mips: 3,
                element_bytes: 4,
                block: 1,
                samples: 1,
                swizzle: Swizzle::SW_64KB_S,
            },
        ];

        for desc in cases {
            let layout = Layout::new(&desc).expect("valid layout");
            let mut tiled = vec![0u8; layout.size as usize];
            for (i, b) in tiled.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(131) ^ (i >> 7)) & 0xff) as u8;
            }
            let (_, _, tiled_base) = pattern_header(&layout);
            let mut packed = vec![0u8; tiled_base as usize + tiled.len().next_multiple_of(4)];
            // SAFETY: `packed` holds header + tiled bytes.
            let (pat_y_off, pat_z_off, tb) =
                unsafe { write_upload_pack(&layout, &tiled, packed.as_mut_ptr()) };
            assert_eq!(tb, tiled_base);

            let slices = if desc.dimension == Dimension::Tex3d { 1 } else { desc.depth };
            for slice in 0..slices {
                for mip in 0..desc.mips {
                    let m = &layout.mips[mip as usize];
                    let row_pitch = (m.width * desc.element_bytes).next_multiple_of(256);
                    let rows = m.height;
                    let total = row_pitch as usize * rows as usize * m.depth as usize;
                    let mut cpu_out = vec![0xAAu8; total];
                    layout
                        .detile(
                            &tiled,
                            mip,
                            slice,
                            &mut cpu_out,
                            row_pitch as usize,
                            row_pitch as usize * rows as usize,
                        )
                        .expect("cpu detile");

                    let mut gpu_out = vec![0xAAu8; total];
                    let fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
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
                    emulate_shader(&packed, &mut gpu_out, &job);
                    assert_eq!(
                        cpu_out, gpu_out,
                        "mismatch for {:?} mip={mip} slice={slice}",
                        desc
                    );
                }
            }
        }
    }
}
