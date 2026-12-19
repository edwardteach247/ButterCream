//! `V5-D1` — Retained-Mode Structure-of-Arrays (SoA) RT Scene Graph & Incremental
//! Instance Emitter (`LARP_RT_SCENE_GRAPH=0` disables; default ON).
//!
//! Replaces redundant per-frame GPU `INSTANCES` compute dispatches (and their
//! transient VRAM UAV buffers, `COMPUTE_SHADING -> BUILD_RTAS` barriers, and
//! raw guest-ring PCIe uploads) with a zero-visual-compromise, retained-mode
//! SoA instance & BLAS cache on the RT recording thread:
//!
//! - Maintains dense SoA arrays per TLAS destination (`transform_3x4`, `id_mask`,
//!   `contrib_flags`, `guest_blas_va`, `host_blas_va`, `copy_offset`, `finite`,
//!   `missed`, `guest_src_hash`, `blas_gen`, `last_seen_frame`, 64-byte aligned
//!   `raw_guest`, and 64-byte aligned pre-packed `D3D12_RAYTRACING_INSTANCE_DESC`).
//! - Performs AVX2 64-byte SIMD equality and NaN/Inf validation so unchanged
//!   slots skip re-validation, BLAS hashing, and repacking completely.
//! - Uses a bounded generational retained entity pool keyed by stable
//!   `(instance_id_24, guest_blas_va)` so dynamic spawns/despawns that shift
//!   slot indices reuse already-validated instance records without RAM growth.
//! - On 100% unchanged frames (same guest bytes + unchanged `BOTTOMS` BLAS
//!   generation), reuses the already-uploaded immutable `InstanceSlab` VRAM
//!   slice directly with **zero** CPU memcpy, **zero** PCIe traffic, **zero**
//!   compute dispatches, and **zero** barriers.
//! - Guarantees **100% bit-exact** `D3D12_RAYTRACING_INSTANCE_DESC` bytes,
//!   position-pool `copy_offset` dwords, and miss counts versus the uncached
//!   `INSTANCES` HLSL compute shader.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::{NONE, host, rt_hash_mix};

/// Maximum TLAS instance count handled by the retained CPU SoA scene graph
/// (262,144 instances = 16 MiB); larger synthetic calls fall back cleanly to
/// the GPU `INSTANCES` compute shader.
pub(super) const MAX_INSTANCES: u32 = 1 << 18;

/// Maximum retained TLAS graphs per worker thread before LRU/generational eviction.
const MAX_RETAINED_TLASES: usize = 16;

/// Evict TLAS graphs untouched for more than this many builds.
const TLAS_EVICT_FRAMES: u64 = 240;

/// Maximum capacity (slots, power-of-2) of each TLAS's cross-slot retained entity pool.
const RETAINED_MAX_CAP: usize = 16_384;

/// Initial capacity (slots, power-of-2) of a TLAS's cross-slot retained entity pool.
const RETAINED_INIT_CAP: usize = 512;

/// Evict retained entities untouched for more than this many TLAS frames.
const ENTITY_EVICT_FRAMES: u64 = 120;

/// Sweep interval (in TLAS builds) for generational entity eviction.
const ENTITY_SWEEP_INTERVAL: u64 = 64;

/// Maximum number of recycled `InstanceSlab` VRAM buffers kept in the free pool.
const INSTANCE_SLAB_FREE_MAX: usize = 3;

/// Maximum number of recycled `GuestInstanceSnapshot` buffers kept in the pool.
const GUEST_SNAP_POOL_MAX: usize = 4;

/// Cap recycled snapshot capacity so one unusually huge frame never pins RAM forever.
const GUEST_SNAP_MAX_RETAINED_ENTRIES: usize = 32_768;

/// Parses `LARP_RT_SCENE_GRAPH` (default ON; `0|off|false|no` disables).
#[inline]
pub(crate) fn parse_enabled(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        )
    })
}

/// Whether `V5-D1` retained-mode SoA RT scene graph is enabled (default ON;
/// `LARP_RT_SCENE_GRAPH=0` disables).
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_enabled(std::env::var("LARP_RT_SCENE_GRAPH").ok().as_deref()))
}

/// Monotonic non-zero ID stamped onto each newly written `copy_offsets` slab slice
/// so `rt::record_jobs` can safely elide redundant `CopyBufferRegion` writes to
/// `_pool` on unchanged frames even across threads or fallback GPU writes.
static NEXT_COPY_OFFSETS_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn alloc_copy_offsets_id() -> u64 {
    let id = NEXT_COPY_OFFSETS_ID.fetch_add(1, Ordering::Relaxed);
    if id == 0 {
        NEXT_COPY_OFFSETS_ID.fetch_add(1, Ordering::Relaxed)
    } else {
        id
    }
}

#[cfg(feature = "diagnostics")]
static DIAG_MISSES: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "diagnostics")]
#[inline]
pub(super) fn add_diag_misses(n: u32) {
    if n != 0 {
        DIAG_MISSES.fetch_add(u64::from(n), Ordering::Relaxed);
    }
}

#[cfg(feature = "diagnostics")]
#[inline]
pub(super) fn take_diag_misses() -> u32 {
    DIAG_MISSES.swap(0, Ordering::Relaxed).min(u64::from(u32::MAX)) as u32
}

/// Telemetry counters for scene-graph fast-path verification and profiling.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SyncStats {
    pub total: usize,
    pub unchanged_frame: bool,
    pub slot_hits: usize,
    pub blas_unchanged_hits: usize,
    pub retained_hits: usize,
    pub full_updates: usize,
    pub misses: u32,
}

/// 64-byte cache-line & AVX2 aligned `D3D12_RAYTRACING_INSTANCE_DESC` container.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AlignedDesc(pub(crate) [u32; 16]);

const _: () = assert!(std::mem::size_of::<AlignedDesc>() == 64);
const _: () = assert!(std::mem::align_of::<AlignedDesc>() == 64);

impl Default for AlignedDesc {
    #[inline]
    fn default() -> Self {
        Self([0u32; 16])
    }
}

// ---------------------------------------------------------------------------
// SIMD (AVX2 + scalar fallback) 64-byte comparison, NaN/Inf validation, copy.

#[inline(always)]
fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static AVX2: OnceLock<bool> = OnceLock::new();
        *AVX2.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline(always)]
fn desc_eq_64_scalar(a: &[u32; 16], b: &[u32; 16]) -> bool {
    a == b
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn desc_diff_bits_avx2_aligned(
    a: &AlignedDesc,
    b: &AlignedDesc,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::{__m256i, _mm256_load_si256, _mm256_or_si256, _mm256_xor_si256};
    // SAFETY: `AlignedDesc` is 64-byte aligned, so aligned 32-byte loads at +0 and +32 are valid.
    unsafe {
        let ap = a.0.as_ptr().cast::<__m256i>();
        let bp = b.0.as_ptr().cast::<__m256i>();
        let d0 = _mm256_xor_si256(_mm256_load_si256(ap), _mm256_load_si256(bp));
        let d1 = _mm256_xor_si256(_mm256_load_si256(ap.add(1)), _mm256_load_si256(bp.add(1)));
        _mm256_or_si256(d0, d1)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn desc_eq_64_avx2_aligned(a: &AlignedDesc, b: &AlignedDesc) -> bool {
    use core::arch::x86_64::_mm256_testz_si256;
    // SAFETY: `AlignedDesc` is 64-byte aligned and caller checked AVX2 support.
    unsafe {
        let diff = desc_diff_bits_avx2_aligned(a, b);
        _mm256_testz_si256(diff, diff) != 0
    }
}

#[inline(always)]
fn desc_eq_aligned_fast(a: &AlignedDesc, b: &AlignedDesc, use_avx2: bool) -> bool {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: caller obtained `use_avx2` from `has_avx2()`.
        return unsafe { desc_eq_64_avx2_aligned(a, b) };
    }
    let _ = use_avx2;
    desc_eq_64_scalar(&a.0, &b.0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn first_diff_aligned_avx2(a: &[AlignedDesc], b: &[AlignedDesc]) -> usize {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm256_or_si256, _mm256_testz_si256,
    };
    let count = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut i = 0usize;
    while i + 4 <= count {
        // SAFETY: `i + 4 <= count`; `prefetcht0` is a non-faulting hint.
        unsafe {
            if i + 8 < count {
                _mm_prefetch::<_MM_HINT_T0>(ap.add(i + 8).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(bp.add(i + 8).cast::<i8>());
            }
            let d0 = desc_diff_bits_avx2_aligned(&*ap.add(i), &*bp.add(i));
            let d1 = desc_diff_bits_avx2_aligned(&*ap.add(i + 1), &*bp.add(i + 1));
            let d2 = desc_diff_bits_avx2_aligned(&*ap.add(i + 2), &*bp.add(i + 2));
            let d3 = desc_diff_bits_avx2_aligned(&*ap.add(i + 3), &*bp.add(i + 3));
            let acc = _mm256_or_si256(_mm256_or_si256(d0, d1), _mm256_or_si256(d2, d3));
            if _mm256_testz_si256(acc, acc) == 0 {
                if _mm256_testz_si256(d0, d0) == 0 {
                    return i;
                }
                if _mm256_testz_si256(d1, d1) == 0 {
                    return i + 1;
                }
                if _mm256_testz_si256(d2, d2) == 0 {
                    return i + 2;
                }
                return i + 3;
            }
        }
        i += 4;
    }
    while i < count {
        // SAFETY: `i < count`.
        unsafe {
            if !desc_eq_64_avx2_aligned(&*ap.add(i), &*bp.add(i)) {
                return i;
            }
        }
        i += 1;
    }
    count
}

#[inline]
fn first_diff_aligned_scalar(a: &[AlignedDesc], b: &[AlignedDesc]) -> usize {
    let count = a.len().min(b.len());
    for i in 0..count {
        if !desc_eq_64_scalar(&a[i].0, &b[i].0) {
            return i;
        }
    }
    count
}

#[inline(always)]
fn first_diff_aligned(a: &[AlignedDesc], b: &[AlignedDesc], use_avx2: bool) -> usize {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: caller obtained `use_avx2` from `has_avx2()`.
        return unsafe { first_diff_aligned_avx2(a, b) };
    }
    let _ = use_avx2;
    first_diff_aligned_scalar(a, b)
}

#[cfg(all(test, target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn desc_eq_64_avx2(a: &[u32; 16], b: &[u32; 16]) -> bool {
    use core::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_or_si256, _mm256_testz_si256, _mm256_xor_si256,
    };
    // SAFETY: `a` and `b` are 64-byte arrays (`[u32; 16]`); unaligned 32-byte loads are valid.
    unsafe {
        let ap = a.as_ptr().cast::<__m256i>();
        let bp = b.as_ptr().cast::<__m256i>();
        let d0 = _mm256_xor_si256(_mm256_loadu_si256(ap), _mm256_loadu_si256(bp));
        let d1 = _mm256_xor_si256(_mm256_loadu_si256(ap.add(1)), _mm256_loadu_si256(bp.add(1)));
        let diff = _mm256_or_si256(d0, d1);
        _mm256_testz_si256(diff, diff) != 0
    }
}

#[cfg(test)]
#[inline(always)]
pub(crate) fn desc_eq_64(a: &[u32; 16], b: &[u32; 16]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: `has_avx2()` checked CPU feature support.
        return unsafe { desc_eq_64_avx2(a, b) };
    }
    desc_eq_64_scalar(a, b)
}

/// Exact bit-level equivalent of `INSTANCES` HLSL finite transform check:
/// `!any((d0 & 0x7F800000) == 0x7F800000) && !any((d1 & ...) == ...) && !any((d2 & ...) == ...)`.
#[inline(always)]
fn transform_is_finite_scalar(words: &[u32; 16]) -> bool {
    const EXP_MASK: u32 = 0x7F80_0000;
    let mut i = 0usize;
    while i < 12 {
        if (words[i] & EXP_MASK) == EXP_MASK {
            return false;
        }
        i += 1;
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transform_is_finite_avx2_aligned(words: &AlignedDesc) -> bool {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm_and_si128, _mm_cmpeq_epi32, _mm_load_si128, _mm_movemask_epi8,
        _mm256_and_si256, _mm256_castsi256_si128, _mm256_cmpeq_epi32, _mm256_load_si256,
        _mm256_movemask_epi8, _mm256_set1_epi32,
    };
    // SAFETY: `AlignedDesc` is 64-byte aligned; aligned loads cover dwords `0..8` (+0) and `8..12` (+32).
    unsafe {
        let inf256 = _mm256_set1_epi32(0x7F80_0000u32 as i32);
        let inf128 = _mm256_castsi256_si128(inf256);
        let v01 = _mm256_load_si256(words.0.as_ptr().cast::<__m256i>());
        let v2 = _mm_load_si128(words.0.as_ptr().add(8).cast::<__m128i>());
        let bad01 = _mm256_cmpeq_epi32(_mm256_and_si256(v01, inf256), inf256);
        let bad2 = _mm_cmpeq_epi32(_mm_and_si128(v2, inf128), inf128);
        (_mm256_movemask_epi8(bad01) | _mm_movemask_epi8(bad2)) == 0
    }
}

#[inline(always)]
fn transform_is_finite_aligned_fast(words: &AlignedDesc, use_avx2: bool) -> bool {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: caller obtained `use_avx2` from `has_avx2()`.
        return unsafe { transform_is_finite_avx2_aligned(words) };
    }
    let _ = use_avx2;
    transform_is_finite_scalar(&words.0)
}

#[cfg(all(test, target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn transform_is_finite_avx2(words: &[u32; 16]) -> bool {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm_and_si128, _mm_cmpeq_epi32, _mm_loadu_si128, _mm_movemask_epi8,
        _mm256_and_si256, _mm256_castsi256_si128, _mm256_cmpeq_epi32, _mm256_loadu_si256,
        _mm256_movemask_epi8, _mm256_set1_epi32,
    };
    // SAFETY: `words` holds 16 `u32`s (64 bytes); loads cover dwords `0..8` and `8..12`.
    unsafe {
        let inf256 = _mm256_set1_epi32(0x7F80_0000u32 as i32);
        let inf128 = _mm256_castsi256_si128(inf256);
        let v01 = _mm256_loadu_si256(words.as_ptr().cast::<__m256i>());
        let v2 = _mm_loadu_si128(words.as_ptr().add(8).cast::<__m128i>());
        let bad01 = _mm256_cmpeq_epi32(_mm256_and_si256(v01, inf256), inf256);
        let bad2 = _mm_cmpeq_epi32(_mm_and_si128(v2, inf128), inf128);
        (_mm256_movemask_epi8(bad01) | _mm_movemask_epi8(bad2)) == 0
    }
}

#[cfg(test)]
#[inline(always)]
pub(crate) fn transform_is_finite(words: &[u32; 16]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: `has_avx2()` checked CPU feature support.
        return unsafe { transform_is_finite_avx2(words) };
    }
    transform_is_finite_scalar(words)
}

#[inline(always)]
unsafe fn copy_aligned_descs_scalar(dst: *mut u8, src: &[AlignedDesc]) {
    let bytes = src.len() * std::mem::size_of::<AlignedDesc>();
    if bytes != 0 {
        // SAFETY: caller guarantees `dst` is valid for `bytes` non-overlapping writes.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr().cast::<u8>(), dst, bytes) };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_aligned_descs_stream_no_fence_avx2(dst: *mut u8, src: &[AlignedDesc]) {
    use core::arch::x86_64::{
        __m256i, _MM_HINT_T0, _mm_prefetch, _mm256_load_si256, _mm256_stream_si256,
    };
    debug_assert_eq!(dst as usize & 31, 0);
    let n = src.len();
    let src_ptr = src.as_ptr();
    let mut i = 0usize;
    // SAFETY: `AlignedDesc` is 64-byte aligned, `dst` is 32-byte aligned and writable
    // for `n * 64` bytes, and caller issues `_mm_sfence()` after all streaming stores.
    unsafe {
        while i + 4 <= n {
            if i + 8 < n {
                _mm_prefetch::<_MM_HINT_T0>(src_ptr.add(i + 8).cast::<i8>());
                if i + 10 < n {
                    _mm_prefetch::<_MM_HINT_T0>(src_ptr.add(i + 10).cast::<i8>());
                }
            }
            let sp = src_ptr.add(i).cast::<__m256i>();
            let dp = dst.add(i * 64).cast::<__m256i>();
            let v0 = _mm256_load_si256(sp);
            let v1 = _mm256_load_si256(sp.add(1));
            let v2 = _mm256_load_si256(sp.add(2));
            let v3 = _mm256_load_si256(sp.add(3));
            let v4 = _mm256_load_si256(sp.add(4));
            let v5 = _mm256_load_si256(sp.add(5));
            let v6 = _mm256_load_si256(sp.add(6));
            let v7 = _mm256_load_si256(sp.add(7));
            _mm256_stream_si256(dp, v0);
            _mm256_stream_si256(dp.add(1), v1);
            _mm256_stream_si256(dp.add(2), v2);
            _mm256_stream_si256(dp.add(3), v3);
            _mm256_stream_si256(dp.add(4), v4);
            _mm256_stream_si256(dp.add(5), v5);
            _mm256_stream_si256(dp.add(6), v6);
            _mm256_stream_si256(dp.add(7), v7);
            i += 4;
        }
        while i < n {
            let sp = src_ptr.add(i).cast::<__m256i>();
            let dp = dst.add(i * 64).cast::<__m256i>();
            let v0 = _mm256_load_si256(sp);
            let v1 = _mm256_load_si256(sp.add(1));
            _mm256_stream_si256(dp, v0);
            _mm256_stream_si256(dp.add(1), v1);
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_aligned_descs_unaligned_avx2(dst: *mut u8, src: &[AlignedDesc]) {
    use core::arch::x86_64::{
        __m256i, _MM_HINT_T0, _mm_prefetch, _mm256_load_si256, _mm256_storeu_si256,
    };
    let n = src.len();
    let src_ptr = src.as_ptr();
    // SAFETY: `AlignedDesc` is 64-byte aligned; `dst` is writable for `n * 64` bytes.
    unsafe {
        for i in 0..n {
            if i + 4 < n {
                _mm_prefetch::<_MM_HINT_T0>(src_ptr.add(i + 4).cast::<i8>());
            }
            let sp = src_ptr.add(i).cast::<__m256i>();
            let dp = dst.add(i * 64).cast::<__m256i>();
            let v0 = _mm256_load_si256(sp);
            let v1 = _mm256_load_si256(sp.add(1));
            _mm256_storeu_si256(dp, v0);
            _mm256_storeu_si256(dp.add(1), v1);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_u32s_stream_no_fence_avx2(dst: *mut u8, src: &[u32]) {
    use core::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_stream_si256};
    debug_assert_eq!(dst as usize & 31, 0);
    let bytes = std::mem::size_of_val(src);
    let sp = src.as_ptr().cast::<u8>();
    let mut off = 0usize;
    // SAFETY: `dst` is 32-byte aligned and writable for `bytes`; `sp` is readable for `bytes`;
    // caller issues `_mm_sfence()` after all streaming stores.
    unsafe {
        while off + 128 <= bytes {
            let v0 = _mm256_loadu_si256(sp.add(off).cast::<__m256i>());
            let v1 = _mm256_loadu_si256(sp.add(off + 32).cast::<__m256i>());
            let v2 = _mm256_loadu_si256(sp.add(off + 64).cast::<__m256i>());
            let v3 = _mm256_loadu_si256(sp.add(off + 96).cast::<__m256i>());
            let dp = dst.add(off).cast::<__m256i>();
            _mm256_stream_si256(dp, v0);
            _mm256_stream_si256(dp.add(1), v1);
            _mm256_stream_si256(dp.add(2), v2);
            _mm256_stream_si256(dp.add(3), v3);
            off += 128;
        }
        while off + 32 <= bytes {
            let v0 = _mm256_loadu_si256(sp.add(off).cast::<__m256i>());
            _mm256_stream_si256(dst.add(off).cast::<__m256i>(), v0);
            off += 32;
        }
        if off < bytes {
            std::ptr::copy_nonoverlapping(sp.add(off), dst.add(off), bytes - off);
        }
    }
}

/// Copies `src` (`src.len() * 64` bytes of 64-byte aligned `D3D12_RAYTRACING_INSTANCE_DESC`
/// records) into `dst` using 4x-unrolled non-temporal AVX2 streaming stores (`_mm256_stream_si256`
/// + `_mm_sfence()`) when `dst` is 32-byte aligned, ideal for write-only WC/BAR1 staging memory.
///
/// # Safety
/// `dst` must point to at least `src.len() * 64` writable, non-overlapping bytes.
#[cfg(test)]
#[inline]
pub(crate) unsafe fn copy_aligned_descs(dst: *mut u8, src: &[AlignedDesc]) {
    if src.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: `has_avx2()` checked CPU feature support; `dst` validity guaranteed by caller.
        unsafe {
            if (dst as usize & 31) == 0 {
                copy_aligned_descs_stream_no_fence_avx2(dst, src);
                core::arch::x86_64::_mm_sfence();
            } else {
                copy_aligned_descs_unaligned_avx2(dst, src);
            }
        }
        return;
    }
    // SAFETY: guaranteed by caller.
    unsafe { copy_aligned_descs_scalar(dst, src) };
}

/// Streams both packed descriptors and optional `copy_offsets` into write-only
/// GPU staging/WC BAR1 memory, sharing a single `_mm_sfence()` across both writes.
///
/// # Safety
/// `desc_dst` must point to at least `descs.len() * 64` writable, non-overlapping bytes;
/// when `coff_dst` is `Some(cdst)`, `cdst` must point to at least `offsets.len() * 4`
/// writable, non-overlapping bytes.
#[inline]
unsafe fn copy_descs_and_offsets_wc(
    desc_dst: *mut u8,
    descs: &[AlignedDesc],
    coff_dst: Option<*mut u8>,
    offsets: &[u32],
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        let mut fenced = false;
        // SAFETY: caller guarantees disjoint writable buffers and AVX2 was detected.
        unsafe {
            if !descs.is_empty() {
                if (desc_dst as usize & 31) == 0 {
                    copy_aligned_descs_stream_no_fence_avx2(desc_dst, descs);
                    fenced = true;
                } else {
                    copy_aligned_descs_unaligned_avx2(desc_dst, descs);
                }
            }
            if let Some(cdst) = coff_dst
                && !offsets.is_empty()
            {
                if (cdst as usize & 31) == 0 {
                    copy_u32s_stream_no_fence_avx2(cdst, offsets);
                    fenced = true;
                } else {
                    std::ptr::copy_nonoverlapping(
                        offsets.as_ptr().cast::<u8>(),
                        cdst,
                        std::mem::size_of_val(offsets),
                    );
                }
            }
            if fenced {
                core::arch::x86_64::_mm_sfence();
            }
        }
        return;
    }
    // SAFETY: guaranteed by caller.
    unsafe {
        copy_aligned_descs_scalar(desc_dst, descs);
        if let Some(cdst) = coff_dst
            && !offsets.is_empty()
        {
            std::ptr::copy_nonoverlapping(
                offsets.as_ptr().cast::<u8>(),
                cdst,
                std::mem::size_of_val(offsets),
            );
        }
    }
}

#[inline(always)]
fn prefetch_ro<T>(ptr: *const T) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `prefetcht0` is a non-faulting hint.
    unsafe {
        core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(ptr.cast::<i8>());
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = ptr;
}

/// Fast non-zero 64-bit fingerprint over all 64 bytes of a guest instance descriptor.
/// Always sets bit 0 so `0` can serve as the empty sentinel in [`RetainedPool`].
#[inline(always)]
pub(crate) fn hash_guest_desc(w: &[u32; 16]) -> u64 {
    let mut h = 0x517C_C1B7_2722_0A95u64;
    let mut i = 0usize;
    while i < 16 {
        let pair = u64::from(w[i]) | (u64::from(w[i + 1]) << 32);
        h = (h ^ pair).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= h >> 30;
        i += 2;
    }
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    h | 1
}

#[inline(always)]
fn u64_from_pair(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | (u64::from(hi) << 32)
}

#[cfg(test)]
#[inline(always)]
fn unpack_transform_3x4(words: &[u32; 16]) -> [f32; 12] {
    [
        f32::from_bits(words[0]),
        f32::from_bits(words[1]),
        f32::from_bits(words[2]),
        f32::from_bits(words[3]),
        f32::from_bits(words[4]),
        f32::from_bits(words[5]),
        f32::from_bits(words[6]),
        f32::from_bits(words[7]),
        f32::from_bits(words[8]),
        f32::from_bits(words[9]),
        f32::from_bits(words[10]),
        f32::from_bits(words[11]),
    ]
}

// ---------------------------------------------------------------------------
// O(1) open-addressed BLAS lookup index (bit-identical to `INSTANCES` HLSL).

#[repr(C, align(32))]
#[derive(Clone, Copy, Default)]
struct BlasBucket {
    title: u64,
    host_gpu: u64,
    copy_off: u32,
    epoch: u32,
}

const _: () = assert!(std::mem::size_of::<BlasBucket>() == 32);
const _: () = assert!(std::mem::align_of::<BlasBucket>() == 32);

/// CPU mirror of `Live`'s open-addressed `(title_blas_va -> (host_blas_va, copy_offset))`
/// hash table, generation-tagged so `BOTTOMS` rebuilds bump `epoch` instead of clearing
/// the entire bucket array, and skipped whenever `(live_gen, table_ptr, lens)` match.
pub(crate) struct BlasIndex {
    live_gen: u64,
    last_table_ptr: usize,
    last_table_len: usize,
    last_offsets_len: usize,
    epoch: u32,
    mask: u32,
    empty: bool,
    buckets: Vec<BlasBucket>,
}

impl Default for BlasIndex {
    fn default() -> Self {
        Self {
            live_gen: 0,
            last_table_ptr: 0,
            last_table_len: 0,
            last_offsets_len: 0,
            epoch: 0,
            mask: 0,
            empty: true,
            buckets: Vec::new(),
        }
    }
}

impl BlasIndex {
    /// Rebuilds the generation-tagged open-addressed index iff `live_gen` or the
    /// backing `(table.as_ptr(), table.len(), offsets.len())` changed.
    pub(crate) fn sync(&mut self, live_gen: u64, table: &[u64], offsets: &[u32]) {
        let table_ptr = table.as_ptr() as usize;
        if self.epoch != 0
            && self.live_gen == live_gen
            && self.last_table_ptr == table_ptr
            && self.last_table_len == table.len()
            && self.last_offsets_len == offsets.len()
        {
            return;
        }
        let next_epoch = self.epoch.wrapping_add(1);
        if next_epoch == 0 {
            for b in &mut self.buckets {
                b.epoch = 0;
            }
            self.epoch = 1;
        } else {
            self.epoch = next_epoch;
        }
        let cur_epoch = self.epoch;
        self.live_gen = live_gen;
        self.last_table_ptr = table_ptr;
        self.last_table_len = table.len();
        self.last_offsets_len = offsets.len();

        let n = offsets.len().min(table.len() / 2);
        if n == 0 {
            self.empty = true;
            return;
        }
        self.empty = false;
        let cap = n.saturating_mul(2).next_power_of_two().max(64);
        if self.buckets.len() < cap {
            self.buckets.resize(cap, BlasBucket::default());
        }
        let active_cap = self.buckets.len();
        let mask = (active_cap - 1) as u32;
        let mask_usize = active_cap - 1;
        self.mask = mask;
        for i in 0..n {
            if i + 4 < n {
                let next_title = table[2 * (i + 4)];
                if next_title != 0 {
                    let next_slot =
                        (rt_hash_mix(next_title as u32, (next_title >> 32) as u32) & mask) as usize;
                    // SAFETY: `next_slot < active_cap`.
                    unsafe {
                        prefetch_ro(self.buckets.as_ptr().add(next_slot));
                    }
                }
            }
            let title = table[2 * i];
            if title == 0 {
                continue;
            }
            let host_gpu = table[2 * i + 1];
            let copy_off = offsets[i];
            let mut slot = (rt_hash_mix(title as u32, (title >> 32) as u32) & mask) as usize;
            loop {
                let b = &mut self.buckets[slot];
                if b.epoch != cur_epoch || b.title == title {
                    *b = BlasBucket {
                        title,
                        host_gpu,
                        copy_off,
                        epoch: cur_epoch,
                    };
                    break;
                }
                slot = (slot + 1) & mask_usize;
            }
        }
    }

    /// Prefetches the home bucket for `guest_blas_va` so subsequent `lookup` calls hit L1.
    #[inline(always)]
    pub(crate) fn prefetch(&self, guest_blas_va: u64) {
        if guest_blas_va == 0 || self.empty || self.epoch == 0 || self.buckets.is_empty() {
            return;
        }
        let slot =
            (rt_hash_mix(guest_blas_va as u32, (guest_blas_va >> 32) as u32) & self.mask) as usize;
        if slot < self.buckets.len() {
            // SAFETY: bounds checked above; `prefetcht0` is a non-faulting hint.
            unsafe {
                prefetch_ro(self.buckets.as_ptr().add(slot));
            }
        }
    }

    /// Resolves a non-zero `guest_blas_va` to `(host_blas_va, copy_offset)`.
    /// Bit-identical probe order and empty-slot termination to `INSTANCES` HLSL.
    #[inline(always)]
    pub(crate) fn lookup(&self, guest_blas_va: u64) -> Option<(u64, u32)> {
        if self.empty || self.epoch == 0 || self.buckets.is_empty() {
            return None;
        }
        let cur_epoch = self.epoch;
        let mask = self.mask;
        let mask_usize = mask as usize;
        let buckets = self.buckets.as_slice();
        if mask_usize >= buckets.len() {
            return None;
        }
        let mut slot =
            (rt_hash_mix(guest_blas_va as u32, (guest_blas_va >> 32) as u32) & mask) as usize;
        for _ in 0..=mask_usize {
            // SAFETY: `slot <= mask_usize < buckets.len()`.
            let b = unsafe { buckets.get_unchecked(slot) };
            if b.epoch != cur_epoch {
                return None;
            }
            if b.title == guest_blas_va {
                return Some((b.host_gpu, b.copy_off));
            }
            slot = (slot + 1) & mask_usize;
        }
        None
    }
}

// ---------------------------------------------------------------------------
// Bounded generational cross-slot retained entity cache (epoch-tagged 8B scan tags,
// 32B-aligned metadata, and split 64B-aligned descriptors).

const RM_ID_MASK: u32 = 0x00FF_FFFF;
const RM_FINITE: u32 = 1 << 24;
const RM_MISSED: u32 = 1 << 25;
const RM_HAS_COPY: u32 = 1 << 26;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RetainedTag {
    /// Matches `RetainedPool::epoch` when occupied (`0` = always empty).
    epoch: u32,
    /// Per-TLAS build sequence number when last seen/inserted.
    last_seen_frame: u32,
}

const _: () = assert!(std::mem::size_of::<RetainedTag>() == 8);

#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct RetainedMeta {
    /// Non-zero [`hash_guest_desc`] (`0` = empty/uninitialized).
    hash: u64,
    guest_blas_va: u64,
    host_blas_va: u64,
    copy_offset: u32,
    /// Bits `0..24`: `instance_id_24`; bit 24: `finite`; bit 25: `missed`; bit 26: `has_copy`.
    instance_id_flags: u32,
}

const _: () = assert!(std::mem::size_of::<RetainedMeta>() == 32);
const _: () = assert!(std::mem::align_of::<RetainedMeta>() == 32);

impl Default for RetainedMeta {
    fn default() -> Self {
        Self {
            hash: 0,
            guest_blas_va: 0,
            host_blas_va: 0,
            copy_offset: NONE,
            instance_id_flags: 0,
        }
    }
}

impl RetainedMeta {
    #[inline(always)]
    fn pack_id_flags(instance_id_24: u32, finite: bool, missed: bool, has_copy: bool) -> u32 {
        (instance_id_24 & RM_ID_MASK)
            | (if finite { RM_FINITE } else { 0 })
            | (if missed { RM_MISSED } else { 0 })
            | (if has_copy { RM_HAS_COPY } else { 0 })
    }

    #[inline(always)]
    fn instance_id_24(self) -> u32 {
        self.instance_id_flags & RM_ID_MASK
    }

    #[inline(always)]
    fn is_finite(self) -> bool {
        (self.instance_id_flags & RM_FINITE) != 0
    }

    #[inline(always)]
    fn is_missed(self) -> bool {
        (self.instance_id_flags & RM_MISSED) != 0
    }

    #[inline(always)]
    fn has_copy(self) -> bool {
        (self.instance_id_flags & RM_HAS_COPY) != 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RetainedProbe {
    Hit(usize),
    Empty(usize),
    ReplaceHome(usize),
    Skip,
}

/// Bounded open-addressed retained entity pool keyed by `(instance_id_24, guest_blas_va)`
/// + exact 64-byte raw guest verification, with O(1) epoch invalidation on `live_gen` /
/// `write_array` transitions, compact 8B sweep tags, 32B metadata, single-pass
/// `lookup_or_slot`, and tombstone-free backshift eviction.
struct RetainedPool {
    tag: Vec<RetainedTag>,
    meta: Vec<RetainedMeta>,
    raw_guest: Vec<AlignedDesc>,
    packed_desc: Vec<AlignedDesc>,
    epoch: u32,
    live_gen: u64,
    write_array: bool,
    count: usize,
    last_sweep_frame: u32,
    evictions: u64,
}

impl Default for RetainedPool {
    fn default() -> Self {
        Self {
            tag: Vec::new(),
            meta: Vec::new(),
            raw_guest: Vec::new(),
            packed_desc: Vec::new(),
            epoch: 0,
            live_gen: 0,
            write_array: false,
            count: 0,
            last_sweep_frame: 0,
            evictions: 0,
        }
    }
}

impl RetainedPool {
    #[inline(always)]
    fn stable_slot_hash(instance_id_24: u32, guest_blas_va: u64, guest_hash: u64) -> usize {
        let mixed = guest_hash
            ^ u64::from(instance_id_24).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ guest_blas_va.rotate_left(17);
        (mixed ^ (mixed >> 33)) as usize
    }

    #[inline]
    fn bump_epoch(&mut self) {
        if self.tag.is_empty() {
            self.epoch = 0;
            return;
        }
        let next = self.epoch.wrapping_add(1);
        if next == 0 {
            self.tag.fill(RetainedTag::default());
            self.epoch = 1;
        } else {
            self.epoch = next;
        }
    }

    /// O(1) generation invalidation: guarantees every live entry in the current
    /// epoch shares `(self.live_gen, self.write_array)`, avoiding stale partial hits,
    /// full-table clears, and wasted `sweep_stale` scans across `live_gen` changes.
    #[inline]
    fn clear_for_new_gen(&mut self, live_gen: u64, write_array: bool, frame_u32: u32) {
        if self.count != 0 {
            self.evictions += self.count as u64;
            self.count = 0;
            self.bump_epoch();
        }
        self.live_gen = live_gen;
        self.write_array = write_array;
        self.last_sweep_frame = frame_u32;
    }

    #[inline]
    fn ensure_capacity(&mut self, desired_items: usize, live_gen: u64, write_array: bool, frame_u32: u32) {
        let cap = self.tag.len();
        if cap == 0 {
            let init = desired_items
                .saturating_mul(2)
                .next_power_of_two()
                .clamp(RETAINED_INIT_CAP, RETAINED_MAX_CAP);
            self.tag.resize(init, RetainedTag::default());
            self.meta.resize(init, RetainedMeta::default());
            self.raw_guest.resize(init, AlignedDesc::default());
            self.packed_desc.resize(init, AlignedDesc::default());
            self.epoch = 1;
            self.live_gen = live_gen;
            self.write_array = write_array;
            return;
        }
        if self.live_gen != live_gen || self.write_array != write_array {
            self.clear_for_new_gen(live_gen, write_array, frame_u32);
            return;
        }
        // Grow up to `RETAINED_MAX_CAP` when load > 70%; once capped, evict stale entries.
        if self.count * 10 >= cap * 7 {
            if cap < RETAINED_MAX_CAP {
                let new_cap = (cap * 2).min(RETAINED_MAX_CAP);
                self.rehash(new_cap);
            } else {
                self.sweep_stale(frame_u32, (ENTITY_EVICT_FRAMES / 2) as u32);
                if self.count * 10 >= cap * 8 {
                    // Hard cap safety: O(1) epoch bump keeps probes O(1) and avoids zeroing 1 MiB.
                    self.evictions += self.count as u64;
                    self.count = 0;
                    self.bump_epoch();
                }
            }
        }
    }

    fn rehash(&mut self, new_cap: usize) {
        let cur_epoch = self.epoch;
        let old_tag = std::mem::replace(&mut self.tag, vec![RetainedTag::default(); new_cap]);
        let old_meta = std::mem::replace(&mut self.meta, vec![RetainedMeta::default(); new_cap]);
        let old_raw = std::mem::replace(&mut self.raw_guest, vec![AlignedDesc::default(); new_cap]);
        let old_packed =
            std::mem::replace(&mut self.packed_desc, vec![AlignedDesc::default(); new_cap]);
        let mask = new_cap - 1;
        let mut kept = 0usize;
        for i in 0..old_tag.len() {
            let t = old_tag[i];
            if t.epoch != cur_epoch {
                continue;
            }
            let entry = old_meta[i];
            let mut idx =
                Self::stable_slot_hash(entry.instance_id_24(), entry.guest_blas_va, entry.hash)
                    & mask;
            while self.tag[idx].epoch == cur_epoch {
                idx = (idx + 1) & mask;
            }
            self.tag[idx] = t;
            self.meta[idx] = entry;
            self.raw_guest[idx] = old_raw[i];
            self.packed_desc[idx] = old_packed[i];
            kept += 1;
        }
        self.count = kept;
    }

    /// Single-pass probe returning either the matching live slot or the exact insertion
    /// / home-replacement bucket, eliminating the double hash probe on misses.
    #[inline]
    fn lookup_or_slot(
        &self,
        instance_id_24: u32,
        guest_blas_va: u64,
        guest_hash: u64,
        raw_guest: &AlignedDesc,
        use_avx2: bool,
    ) -> RetainedProbe {
        let cap = self.tag.len();
        if cap == 0 || self.epoch == 0 {
            return RetainedProbe::Skip;
        }
        let cur_epoch = self.epoch;
        let mask = cap - 1;
        let home = Self::stable_slot_hash(instance_id_24, guest_blas_va, guest_hash) & mask;
        let mut idx = home;
        // Bounded probe window keeps lookup strictly O(1) even under heavy hash clustering.
        for _ in 0..8usize.min(cap) {
            if self.tag[idx].epoch != cur_epoch {
                return RetainedProbe::Empty(idx);
            }
            let m = self.meta[idx];
            if m.hash == guest_hash
                && m.instance_id_24() == instance_id_24
                && m.guest_blas_va == guest_blas_va
                && desc_eq_aligned_fast(&self.raw_guest[idx], raw_guest, use_avx2)
            {
                return RetainedProbe::Hit(idx);
            }
            idx = (idx + 1) & mask;
        }
        RetainedProbe::ReplaceHome(home)
    }

    #[inline]
    fn insert_at(
        &mut self,
        idx: usize,
        is_new: bool,
        frame_u32: u32,
        entry: RetainedMeta,
        raw: &AlignedDesc,
        packed: &AlignedDesc,
    ) {
        self.tag[idx] = RetainedTag {
            epoch: self.epoch,
            last_seen_frame: frame_u32,
        };
        self.meta[idx] = entry;
        self.raw_guest[idx] = *raw;
        self.packed_desc[idx] = *packed;
        if is_new {
            self.count += 1;
        } else {
            self.evictions += 1;
        }
    }

    /// Tombstone-free backshift sweep scanning only compact 8-byte `RetainedTag` slots.
    fn sweep_stale(&mut self, frame_u32: u32, max_age: u32) {
        let cap = self.tag.len();
        if cap == 0 || self.count == 0 || self.epoch == 0 {
            self.last_sweep_frame = frame_u32;
            return;
        }
        let cur_epoch = self.epoch;
        let mask = cap - 1;
        let mut i = 0usize;
        while i < cap {
            let t = self.tag[i];
            if t.epoch == cur_epoch && frame_u32.wrapping_sub(t.last_seen_frame) > max_age {
                self.delete_at(i, mask, cur_epoch);
                // Re-inspect `i` in case backshift pulled another stale item into `i`.
                continue;
            }
            i += 1;
        }
        self.last_sweep_frame = frame_u32;
    }

    fn delete_at(&mut self, mut hole: usize, mask: usize, cur_epoch: u32) {
        self.tag[hole].epoch = 0;
        self.count = self.count.saturating_sub(1);
        self.evictions += 1;
        let mut cur = (hole + 1) & mask;
        while self.tag[cur].epoch == cur_epoch {
            let e = self.meta[cur];
            let home = Self::stable_slot_hash(e.instance_id_24(), e.guest_blas_va, e.hash) & mask;
            let dist_cur = cur.wrapping_sub(home) & mask;
            let dist_hole = hole.wrapping_sub(home) & mask;
            if dist_hole < dist_cur {
                self.tag[hole] = self.tag[cur];
                self.meta[hole] = e;
                self.raw_guest[hole] = self.raw_guest[cur];
                self.packed_desc[hole] = self.packed_desc[cur];
                self.tag[cur].epoch = 0;
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
    }
}

// ---------------------------------------------------------------------------
// Immutable GPU VRAM / upload slab for emitted `D3D12_RAYTRACING_INSTANCE_DESC`
// slices & optional `copy_offsets` slices (same lifetime model as `LiveSlab`).

pub(super) struct InstanceSlab {
    resource: Option<ID3D12Resource>,
    data: *mut u8,
    gpu: u64,
    cap: u64,
}
// SAFETY: D3D12 resources are free-threaded; bump-carved slices are strictly disjoint
// and immutable once written before GPU submission.
unsafe impl Send for InstanceSlab {}
// SAFETY: as above.
unsafe impl Sync for InstanceSlab {}

struct RecycledInstanceSlab {
    resource: ID3D12Resource,
    data: *mut u8,
    gpu: u64,
    cap: u64,
}
// SAFETY: only pushed when `Arc<InstanceSlab>` drops after every command list completes.
unsafe impl Send for RecycledInstanceSlab {}

static INSTANCE_SLAB_FREE: Mutex<Vec<RecycledInstanceSlab>> = Mutex::new(Vec::new());

impl Drop for InstanceSlab {
    fn drop(&mut self) {
        if let Some(resource) = self.resource.take() {
            let mut free = INSTANCE_SLAB_FREE.lock().unwrap_or_else(|e| e.into_inner());
            if free.len() < INSTANCE_SLAB_FREE_MAX {
                free.push(RecycledInstanceSlab {
                    resource,
                    data: self.data,
                    gpu: self.gpu,
                    cap: self.cap,
                });
            } else {
                drop(free);
                crate::host::retire(resource);
            }
        }
    }
}

struct InstanceSlabCursor {
    slab: Arc<InstanceSlab>,
    used: u64,
}

static INSTANCE_SLAB: Mutex<Option<InstanceSlabCursor>> = Mutex::new(None);

fn instance_slab_min(adapter_vram: u64) -> u64 {
    if adapter_vram > (13 << 30) {
        8 << 20
    } else {
        4 << 20
    }
}

/// Carves a 64-byte-aligned `[slice_at .. slice_at + total)` region from a persistent
/// CPU-visible VRAM [`InstanceSlab`] (`card_mapped_buffer`, with `upload_buffer` fallback).
fn alloc_instance_slice(total_bytes: u64) -> Option<(Arc<InstanceSlab>, u64)> {
    let total = total_bytes.max(64).next_multiple_of(64);
    {
        let mut cur = INSTANCE_SLAB.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(c) = cur.as_mut()
            && let Some(end) = c.used.checked_add(total)
            && end <= c.slab.cap
        {
            let at = c.used;
            c.used = end;
            return Some((Arc::clone(&c.slab), at));
        }
    }
    let recycled = {
        let mut free = INSTANCE_SLAB_FREE.lock().unwrap_or_else(|e| e.into_inner());
        free.iter()
            .position(|s| s.cap >= total)
            .map(|idx| free.swap_remove(idx))
    };
    let slab = if let Some(r) = recycled {
        Arc::new(InstanceSlab {
            resource: Some(r.resource),
            data: r.data,
            gpu: r.gpu,
            cap: r.cap,
        })
    } else {
        let h = host()?;
        let cap = total.max(instance_slab_min(h.adapter_memory()));
        let (resource, data) = h
            .card_mapped_buffer(crate::hostmem::Pool::RayTracing, cap)
            .or_else(|| h.upload_buffer(crate::hostmem::Pool::RayTracing, cap))?;
        crate::host::name(&resource, || "host ray tracing: SoA scene graph instance slab".into());
        // SAFETY: live D3D12 buffer.
        let gpu = unsafe { resource.GetGPUVirtualAddress() };
        Arc::new(InstanceSlab {
            resource: Some(resource),
            data,
            gpu,
            cap,
        })
    };
    let old = {
        let mut cur = INSTANCE_SLAB.lock().unwrap_or_else(|e| e.into_inner());
        cur.replace(InstanceSlabCursor {
            slab: Arc::clone(&slab),
            used: total,
        })
    };
    if let Some(old) = old {
        crate::host::reap_now(0, old);
    }
    Some((slab, 0))
}

#[derive(Clone)]
struct CachedGpuSlice {
    slab: Arc<InstanceSlab>,
    desc_gpu_va: u64,
    copy_offsets_slice_offset: Option<u64>,
    copy_offsets_id: u64,
}

/// GPU-ready emitted TLAS instance slice returned to `rt::record_jobs`.
pub(super) struct EmittedInstances {
    slab: Arc<InstanceSlab>,
    pub(super) desc_gpu_va: u64,
    pub(super) copy_offsets_slice_offset: Option<u64>,
    pub(super) copy_offsets_id: u64,
    pub(super) copy_already_in_pool: bool,
    #[cfg(feature = "diagnostics")]
    pub(super) misses: u32,
}

impl EmittedInstances {
    #[inline]
    pub(super) fn slab_resource(&self) -> &ID3D12Resource {
        self.slab.resource.as_ref().expect("live InstanceSlab resource")
    }

    #[inline]
    pub(super) fn slab_key(&self) -> usize {
        Arc::as_ptr(&self.slab) as usize
    }

    #[inline]
    pub(super) fn slab_hold(&self) -> Box<dyn std::any::Any + Send> {
        Box::new(Arc::clone(&self.slab))
    }
}

// ---------------------------------------------------------------------------
// Zero-steady-state-allocation guest instance snapshot captured on title thread.

static GUEST_SNAP_POOL: Mutex<Vec<Vec<AlignedDesc>>> = Mutex::new(Vec::new());

/// Pooled 64-byte-aligned CPU snapshot of a TLAS's raw 64-byte guest instance descriptors.
/// Recycles its backing `Vec<AlignedDesc>` on drop so steady-state frames perform
/// zero heap allocations and zero split AVX2 loads.
pub(super) struct GuestInstanceSnapshot {
    buf: Vec<AlignedDesc>,
    len: usize,
}

impl GuestInstanceSnapshot {
    /// Captures `count` raw 64-byte guest descriptors from `guest_at` in one
    /// VEH-protected read. Returns `None` if `guest_at` is null or unreadable.
    pub(super) fn capture(guest_at: u64, count: usize) -> Option<Self> {
        if guest_at == 0 || count == 0 {
            return None;
        }
        let mut buf = {
            let mut pool = GUEST_SNAP_POOL.lock().unwrap_or_else(|e| e.into_inner());
            pool.pop().unwrap_or_default()
        };
        if buf.len() < count {
            buf.resize(count, AlignedDesc::default());
        }
        let byte_len = count.checked_mul(64)?;
        // SAFETY: `buf[..count]` is initialized 64B-aligned plain `[u32; 16]` data of `byte_len` bytes.
        let dst = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<u8>(), byte_len) };
        let ok = crate::host::read_title_known(guest_at as *const u8, dst);
        let snap = Self { buf, len: count };
        ok.then_some(snap)
    }

    #[inline]
    pub(super) fn as_slice(&self) -> &[AlignedDesc] {
        &self.buf[..self.len]
    }

    #[inline]
    #[cfg(feature = "diagnostics")]
    pub(super) fn len(&self) -> usize {
        self.len
    }
}

impl Drop for GuestInstanceSnapshot {
    fn drop(&mut self) {
        let mut buf = std::mem::take(&mut self.buf);
        if buf.capacity() > GUEST_SNAP_MAX_RETAINED_ENTRIES {
            return;
        }
        let mut pool = GUEST_SNAP_POOL.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() < GUEST_SNAP_POOL_MAX {
            pool.push(buf);
        } else {
            // Keep the larger-capacity buffer to avoid churn.
            if let Some(min_slot) = pool.iter_mut().min_by_key(|v| v.capacity())
                && min_slot.capacity() < buf.capacity()
            {
                std::mem::swap(min_slot, &mut buf);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Retained-mode SoA TLAS Scene Graph.

const SLOT_FINITE: u8 = 1;
const SLOT_MISSED: u8 = 2;

#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct SlotMeta {
    guest_blas_va: u64,
    host_blas_va: u64,
    copy_offset: u32,
    flags: u8,
    _pad: [u8; 11],
}

const _: () = assert!(std::mem::size_of::<SlotMeta>() == 32);
const _: () = assert!(std::mem::align_of::<SlotMeta>() == 32);

impl Default for SlotMeta {
    fn default() -> Self {
        Self {
            guest_blas_va: 0,
            host_blas_va: 0,
            copy_offset: NONE,
            flags: 0,
            _pad: [0u8; 11],
        }
    }
}

impl SlotMeta {
    #[inline(always)]
    fn pack_flags(finite: bool, missed: bool) -> u8 {
        (if finite { SLOT_FINITE } else { 0 }) | (if missed { SLOT_MISSED } else { 0 })
    }

    #[inline(always)]
    fn is_finite(&self) -> bool {
        (self.flags & SLOT_FINITE) != 0
    }

    #[inline(always)]
    fn is_missed(&self) -> bool {
        (self.flags & SLOT_MISSED) != 0
    }
}

/// Dense retained scene cache for a single TLAS with 64-byte-aligned raw/packed
/// descriptor arrays, 32-byte-aligned `SlotMeta`, and contiguous `copy_offset` slice.
pub(crate) struct TlasGraph {
    /// Logical count of active instances (`<= Vec::len()` of arrays).
    len: usize,
    raw_guest: Vec<AlignedDesc>,
    packed_desc: Vec<AlignedDesc>,
    meta: Vec<SlotMeta>,
    copy_offset: Vec<u32>,
    #[cfg(test)]
    transform_3x4: Vec<[f32; 12]>,
    #[cfg(test)]
    id_mask: Vec<u32>,
    #[cfg(test)]
    contrib_flags: Vec<u32>,
    #[cfg(test)]
    guest_src_hash: Vec<u64>,
    #[cfg(test)]
    last_seen_frame: Vec<u64>,
    retained: RetainedPool,
    last_live_gen: u64,
    last_write_array: bool,
    last_misses: u32,
    last_tlas_frame: u64,
    retained_frame: u32,
    pool_probes: u32,
    pool_hits: u32,
    pool_cooldown: u32,
    shrink_streak: u32,
    last_gpu_slice: Option<CachedGpuSlice>,
    last_copied_array_at: Option<u64>,
    last_copied_len: usize,
}

impl Default for TlasGraph {
    fn default() -> Self {
        Self {
            len: 0,
            raw_guest: Vec::new(),
            packed_desc: Vec::new(),
            meta: Vec::new(),
            copy_offset: Vec::new(),
            #[cfg(test)]
            transform_3x4: Vec::new(),
            #[cfg(test)]
            id_mask: Vec::new(),
            #[cfg(test)]
            contrib_flags: Vec::new(),
            #[cfg(test)]
            guest_src_hash: Vec::new(),
            #[cfg(test)]
            last_seen_frame: Vec::new(),
            retained: RetainedPool::default(),
            last_live_gen: 0,
            last_write_array: false,
            last_misses: 0,
            last_tlas_frame: 0,
            retained_frame: 0,
            pool_probes: 0,
            pool_hits: 0,
            pool_cooldown: 0,
            shrink_streak: 0,
            last_gpu_slice: None,
            last_copied_array_at: None,
            last_copied_len: 0,
        }
    }
}

impl TlasGraph {
    fn ensure_soa_len(&mut self, count: usize) {
        if self.raw_guest.len() < count {
            self.raw_guest.resize(count, AlignedDesc::default());
            self.packed_desc.resize(count, AlignedDesc::default());
            self.meta.resize(count, SlotMeta::default());
            self.copy_offset.resize(count, NONE);
            #[cfg(test)]
            {
                self.transform_3x4.resize(count, [0.0f32; 12]);
                self.id_mask.resize(count, 0);
                self.contrib_flags.resize(count, 0);
                self.guest_src_hash.resize(count, 0);
                self.last_seen_frame.resize(count, 0);
            }
        }
    }

    fn maybe_shrink_slack(&mut self, count: usize) {
        let cap = self.raw_guest.capacity();
        if cap > 4096 && count.saturating_mul(4) < cap {
            self.shrink_streak = self.shrink_streak.saturating_add(1);
            if self.shrink_streak >= 120 {
                let target = count.saturating_mul(2).max(1024);
                self.raw_guest.truncate(target);
                self.raw_guest.shrink_to(target);
                self.packed_desc.truncate(target);
                self.packed_desc.shrink_to(target);
                self.meta.truncate(target);
                self.meta.shrink_to(target);
                self.copy_offset.truncate(target);
                self.copy_offset.shrink_to(target);
                #[cfg(test)]
                {
                    self.transform_3x4.truncate(target);
                    self.transform_3x4.shrink_to(target);
                    self.id_mask.truncate(target);
                    self.id_mask.shrink_to(target);
                    self.contrib_flags.truncate(target);
                    self.contrib_flags.shrink_to(target);
                    self.guest_src_hash.truncate(target);
                    self.guest_src_hash.shrink_to(target);
                    self.last_seen_frame.truncate(target);
                    self.last_seen_frame.shrink_to(target);
                }
                self.shrink_streak = 0;
            }
        } else {
            self.shrink_streak = 0;
        }
    }

    #[inline]
    pub(crate) fn packed_descs(&self) -> &[AlignedDesc] {
        &self.packed_desc[..self.len]
    }

    #[inline]
    pub(crate) fn copy_offsets(&self) -> &[u32] {
        &self.copy_offset[..self.len]
    }

    #[cfg(test)]
    pub(crate) fn soa_transform(&self, i: usize) -> [f32; 12] {
        self.transform_3x4[i]
    }

    #[cfg(test)]
    pub(crate) fn soa_fields(&self, i: usize) -> (u32, u32, u64, u64, u32, u64, u64) {
        (
            self.id_mask[i],
            self.contrib_flags[i],
            self.meta[i].guest_blas_va,
            self.meta[i].host_blas_va,
            self.copy_offset[i],
            self.guest_src_hash[i],
            self.last_seen_frame[i],
        )
    }

    #[cfg(test)]
    pub(crate) fn retained_len(&self) -> usize {
        self.retained.count
    }

    #[cfg(test)]
    pub(crate) fn retained_evictions(&self) -> u64 {
        self.retained.evictions
    }

    /// Direct zero-overhead update path used whenever `RetainedPool` is bypassed
    /// (every `live_gen` churn frame, `write_array` toggle, or moving-slot cooldown):
    /// skips `hash_guest_desc`, `RetainedPool` lookups, `RetainedPool` upserts, and
    /// reuses `self.meta[i]` (when `same_gen_and_mode`) or the 1-entry `last_gblas` cache.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn update_changed_slot_direct(
        &mut self,
        i: usize,
        g: &AlignedDesc,
        was_active: bool,
        old_missed: u8,
        same_gen_and_mode: bool,
        blas: &BlasIndex,
        write_array: bool,
        last_gblas: &mut u64,
        last_resolved: &mut (u64, u32, u8),
        #[cfg(test)] frame: u64,
        use_avx2: bool,
        misses: &mut u32,
        stats: &mut SyncStats,
    ) {
        let gw = &g.0;
        let raw_id_mask = gw[12];
        let gblas = u64_from_pair(gw[14], gw[15]);
        let is_finite = transform_is_finite_aligned_fast(g, use_avx2);
        let contrib_flags = gw[13] & 0x0FFF_FFFF;
        let (host_va, copy_off, new_missed) = if gblas == 0 {
            (0u64, NONE, 0u8)
        } else if same_gen_and_mode && was_active && gblas == self.meta[i].guest_blas_va {
            (self.meta[i].host_blas_va, self.meta[i].copy_offset, old_missed)
        } else if gblas == *last_gblas {
            *last_resolved
        } else {
            let resolved = match blas.lookup(gblas) {
                Some((hva, coff)) => (hva, if write_array { coff } else { NONE }, 0u8),
                None => (0u64, NONE, 1u8),
            };
            *last_gblas = gblas;
            *last_resolved = resolved;
            resolved
        };
        let final_id_mask = if is_finite && new_missed == 0 {
            raw_id_mask
        } else {
            raw_id_mask & 0x00FF_FFFF
        };
        let mut packed_w = *gw;
        packed_w[12] = final_id_mask;
        packed_w[13] = contrib_flags;
        packed_w[14] = host_va as u32;
        packed_w[15] = (host_va >> 32) as u32;
        let packed = AlignedDesc(packed_w);

        self.meta[i] = SlotMeta {
            guest_blas_va: gblas,
            host_blas_va: host_va,
            copy_offset: copy_off,
            flags: SlotMeta::pack_flags(is_finite, new_missed != 0),
            _pad: [0u8; 11],
        };
        self.copy_offset[i] = copy_off;
        self.raw_guest[i] = *g;
        self.packed_desc[i] = packed;
        #[cfg(test)]
        {
            self.transform_3x4[i] = unpack_transform_3x4(gw);
            self.id_mask[i] = final_id_mask;
            self.contrib_flags[i] = contrib_flags;
            self.guest_src_hash[i] = hash_guest_desc(gw);
            self.last_seen_frame[i] = frame;
        }
        *misses = misses
            .wrapping_sub(u32::from(old_missed))
            .wrapping_add(u32::from(new_missed));
        stats.full_updates += 1;
    }

    /// Cross-slot `RetainedPool` update path used only when `live_gen` and `write_array`
    /// are stable (or on initial cold populate), performing a single-pass hash probe.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn update_changed_slot_retained(
        &mut self,
        i: usize,
        g: &AlignedDesc,
        was_active: bool,
        old_missed: u8,
        same_gen_and_mode: bool,
        count_probe: bool,
        blas: &BlasIndex,
        write_array: bool,
        frame_u32: u32,
        #[cfg(test)] frame: u64,
        last_gblas: &mut u64,
        last_resolved: &mut (u64, u32, u8),
        use_avx2: bool,
        misses: &mut u32,
        stats: &mut SyncStats,
    ) {
        let gw = &g.0;
        let raw_id_mask = gw[12];
        let instance_id_24 = raw_id_mask & RM_ID_MASK;
        let gblas = u64_from_pair(gw[14], gw[15]);
        let ghash = hash_guest_desc(gw);

        if count_probe {
            self.pool_probes = self.pool_probes.saturating_add(1);
        }
        let probe = self
            .retained
            .lookup_or_slot(instance_id_24, gblas, ghash, g, use_avx2);
        if let RetainedProbe::Hit(entry_idx) = probe {
            self.retained.tag[entry_idx].last_seen_frame = frame_u32;
            let entry = self.retained.meta[entry_idx];
            if self.retained.live_gen == blas.live_gen
                && blas.live_gen != 0
                && (!write_array || entry.has_copy())
            {
                let new_missed = u8::from(entry.is_missed());
                let copy_off = if write_array { entry.copy_offset } else { NONE };
                let host_va = entry.host_blas_va;
                let is_finite = entry.is_finite();
                let packed = self.retained.packed_desc[entry_idx];
                self.meta[i] = SlotMeta {
                    guest_blas_va: gblas,
                    host_blas_va: host_va,
                    copy_offset: copy_off,
                    flags: SlotMeta::pack_flags(is_finite, new_missed != 0),
                    _pad: [0u8; 11],
                };
                self.copy_offset[i] = copy_off;
                self.raw_guest[i] = *g;
                self.packed_desc[i] = packed;
                #[cfg(test)]
                {
                    self.transform_3x4[i] = unpack_transform_3x4(gw);
                    self.id_mask[i] = packed.0[12];
                    self.contrib_flags[i] = packed.0[13];
                    self.guest_src_hash[i] = ghash;
                    self.last_seen_frame[i] = frame;
                }
                *misses = misses
                    .wrapping_sub(u32::from(old_missed))
                    .wrapping_add(u32::from(new_missed));
                stats.retained_hits += 1;
                if count_probe {
                    self.pool_hits = self.pool_hits.saturating_add(1);
                }
                return;
            }
        }

        // Full validation + BLAS resolution + single-pass retained insert at `probe`.
        let is_finite = transform_is_finite_aligned_fast(g, use_avx2);
        let contrib_flags = gw[13] & 0x0FFF_FFFF;
        let (host_va, copy_off, new_missed) = if gblas == 0 {
            (0u64, NONE, 0u8)
        } else if same_gen_and_mode && was_active && gblas == self.meta[i].guest_blas_va {
            (self.meta[i].host_blas_va, self.meta[i].copy_offset, old_missed)
        } else if gblas == *last_gblas {
            *last_resolved
        } else {
            let resolved = match blas.lookup(gblas) {
                Some((hva, coff)) => (hva, if write_array { coff } else { NONE }, 0u8),
                None => (0u64, NONE, 1u8),
            };
            *last_gblas = gblas;
            *last_resolved = resolved;
            resolved
        };
        let final_id_mask = if is_finite && new_missed == 0 {
            raw_id_mask
        } else {
            raw_id_mask & RM_ID_MASK
        };
        let mut packed_w = *gw;
        packed_w[12] = final_id_mask;
        packed_w[13] = contrib_flags;
        packed_w[14] = host_va as u32;
        packed_w[15] = (host_va >> 32) as u32;
        let packed = AlignedDesc(packed_w);

        self.meta[i] = SlotMeta {
            guest_blas_va: gblas,
            host_blas_va: host_va,
            copy_offset: copy_off,
            flags: SlotMeta::pack_flags(is_finite, new_missed != 0),
            _pad: [0u8; 11],
        };
        self.copy_offset[i] = copy_off;
        self.raw_guest[i] = *g;
        self.packed_desc[i] = packed;
        #[cfg(test)]
        {
            self.transform_3x4[i] = unpack_transform_3x4(gw);
            self.id_mask[i] = final_id_mask;
            self.contrib_flags[i] = contrib_flags;
            self.guest_src_hash[i] = ghash;
            self.last_seen_frame[i] = frame;
        }

        let entry = RetainedMeta {
            hash: ghash,
            guest_blas_va: gblas,
            host_blas_va: host_va,
            copy_offset: copy_off,
            instance_id_flags: RetainedMeta::pack_id_flags(
                instance_id_24,
                is_finite,
                new_missed != 0,
                write_array,
            ),
        };
        match probe {
            RetainedProbe::Empty(idx) => {
                self.retained.insert_at(idx, true, frame_u32, entry, g, &packed);
            }
            RetainedProbe::ReplaceHome(home) | RetainedProbe::Hit(home) => {
                self.retained.insert_at(home, false, frame_u32, entry, g, &packed);
            }
            RetainedProbe::Skip => {}
        }

        *misses = misses
            .wrapping_sub(u32::from(old_missed))
            .wrapping_add(u32::from(new_missed));
        stats.full_updates += 1;
    }

    /// Incrementally synchronizes the retained scene arrays against `guest` and `blas`,
    /// producing 100%-bit-exact packed `D3D12_RAYTRACING_INSTANCE_DESC` records and
    /// position-pool `copy_offsets` with zero heap allocations in steady state.
    pub(crate) fn sync_and_pack(
        &mut self,
        guest: &[AlignedDesc],
        blas: &BlasIndex,
        write_array: bool,
        frame: u64,
    ) -> SyncStats {
        let count = guest.len();
        let prev_len = self.len;
        let same_live_gen = self.last_live_gen == blas.live_gen && blas.live_gen != 0;
        let copy_mode_ready = write_array == self.last_write_array;
        let use_avx2 = has_avx2();
        let retained_frame = self.retained_frame.wrapping_add(1).max(1);
        self.retained_frame = retained_frame;

        let mut stats = SyncStats {
            total: count,
            ..Default::default()
        };

        // Fast Path A: same live BLAS generation -> 4x-unrolled aligned AVX2 XOR/OR/TESTZ
        // prefix scan; returns immediately with zero writes when unchanged.
        let mut start_idx = 0usize;
        if same_live_gen && copy_mode_ready && prev_len > 0 && count > 0 {
            let prefix = first_diff_aligned(&self.raw_guest[..prev_len], guest, use_avx2);
            if count == prev_len && prefix == count {
                self.last_tlas_frame = frame;
                stats.unchanged_frame = true;
                stats.slot_hits = count;
                stats.misses = self.last_misses;
                return stats;
            }
            // Prefix `0..prefix` is already verified 100% unchanged and bit-exact!
            start_idx = prefix;
            stats.slot_hits = prefix;
        }

        // Delta / structural update path.
        self.ensure_soa_len(count);

        // Decide whether `RetainedPool` can buy full cross-slot hits on this build:
        // - Whenever `live_gen` or `write_array` changed from a prior build (every frame
        //   in Vice City), invalidate in O(1) via epoch bump and skip `RetainedPool`
        //   completely (0 `hash_guest_desc`, 0 probes/upserts, 0 `sweep_stale`).
        // - When `live_gen` and `write_array` are stable, use `RetainedPool` with an
        //   adaptive hit-rate cooldown (reset on structural `count != prev_len` shifts)
        //   so continuous moving-object updates never thrash the pool.
        let count_probe = same_live_gen && copy_mode_ready;
        let mut use_retained = if blas.live_gen == 0 {
            self.retained.clear_for_new_gen(0, write_array, retained_frame);
            self.pool_probes = 0;
            self.pool_hits = 0;
            self.pool_cooldown = 0;
            false
        } else if self.last_live_gen == 0 {
            true
        } else if count_probe {
            if count != prev_len {
                self.pool_cooldown = 0;
                self.pool_probes = 0;
                self.pool_hits = 0;
            }
            if self.pool_cooldown > 0 {
                self.pool_cooldown -= 1;
                false
            } else {
                true
            }
        } else {
            self.retained
                .clear_for_new_gen(blas.live_gen, write_array, retained_frame);
            self.pool_probes = 0;
            self.pool_hits = 0;
            self.pool_cooldown = 0;
            false
        };
        if use_retained {
            self.retained
                .ensure_capacity(count, blas.live_gen, write_array, retained_frame);
        }

        let mut misses = self.last_misses;
        if count < prev_len {
            for sm in &self.meta[count..prev_len] {
                misses = misses.saturating_sub(u32::from(sm.is_missed()));
            }
        }
        let mut any_output_changed = count != prev_len || (write_array != self.last_write_array);
        let mut last_gblas = 0u64;
        let mut last_resolved = (0u64, NONE, 0u8);

        if count_probe {
            // Specialized loop 1: BLAS gen and copy mode unchanged -> branchless `same_raw`
            // hit skips validation, BLAS probes, and ALL writes (no `last_seen_frame` dirtying).
            for i in start_idx..count {
                if i + 8 < count {
                    // SAFETY: `i + 8 < count == guest.len()` and `raw_guest.len() >= count`.
                    unsafe {
                        prefetch_ro(guest.as_ptr().add(i + 8));
                        if i + 8 < prev_len {
                            prefetch_ro(self.raw_guest.as_ptr().add(i + 8));
                        }
                    }
                }
                let g = &guest[i];
                let was_active = i < prev_len;
                if was_active && desc_eq_aligned_fast(&self.raw_guest[i], g, use_avx2) {
                    stats.slot_hits += 1;
                    continue;
                }
                let old_missed = if was_active {
                    u8::from(self.meta[i].is_missed())
                } else {
                    0
                };
                if use_retained {
                    self.update_changed_slot_retained(
                        i,
                        g,
                        was_active,
                        old_missed,
                        true,
                        true,
                        blas,
                        write_array,
                        retained_frame,
                        #[cfg(test)]
                        frame,
                        &mut last_gblas,
                        &mut last_resolved,
                        use_avx2,
                        &mut misses,
                        &mut stats,
                    );
                    if self.pool_probes >= 64
                        && self.pool_hits.saturating_mul(8) < self.pool_probes
                    {
                        self.pool_cooldown = 64;
                        self.pool_probes = 0;
                        self.pool_hits = 0;
                        self.retained
                            .clear_for_new_gen(blas.live_gen, write_array, retained_frame);
                        use_retained = false;
                    }
                } else {
                    self.update_changed_slot_direct(
                        i,
                        g,
                        was_active,
                        old_missed,
                        true,
                        blas,
                        write_array,
                        &mut last_gblas,
                        &mut last_resolved,
                        #[cfg(test)]
                        frame,
                        use_avx2,
                        &mut misses,
                        &mut stats,
                    );
                }
                any_output_changed = true;
            }
        } else {
            // Specialized loop 2: BLAS gen or `write_array` changed -> 2-stage prefetch
            // pipeline (sequential `guest`/`raw_guest`/`meta` at `i + 8`, random `BlasIndex`
            // bucket prefetch at `i + 4`), 1-entry `last_gblas` register cache, and zero
            // `RetainedPool` overhead during `live_gen` churn.
            for i in start_idx..count {
                if i + 8 < count {
                    // SAFETY: `i + 8 < count == guest.len()` and SoA vecs have len `>= count`.
                    unsafe {
                        prefetch_ro(guest.as_ptr().add(i + 8));
                        if i + 8 < prev_len {
                            prefetch_ro(self.raw_guest.as_ptr().add(i + 8));
                            prefetch_ro(self.meta.as_ptr().add(i + 8));
                        }
                    }
                }
                if i + 4 < count {
                    let next_g = &guest[i + 4].0;
                    blas.prefetch(u64_from_pair(next_g[14], next_g[15]));
                }
                let g = &guest[i];
                let was_active = i < prev_len;
                if was_active && desc_eq_aligned_fast(&self.raw_guest[i], g, use_avx2) {
                    let gblas = u64_from_pair(g.0[14], g.0[15]);
                    if gblas == 0 {
                        stats.blas_unchanged_hits += 1;
                        continue;
                    }
                    let (new_host_va, new_copy_off, new_missed) = if gblas == last_gblas {
                        last_resolved
                    } else {
                        let resolved = match blas.lookup(gblas) {
                            Some((hva, coff)) => (hva, if write_array { coff } else { NONE }, 0u8),
                            None => (0u64, NONE, 1u8),
                        };
                        last_gblas = gblas;
                        last_resolved = resolved;
                        resolved
                    };
                    let sm = self.meta[i];
                    let old_missed = u8::from(sm.is_missed());
                    if new_host_va == sm.host_blas_va
                        && new_copy_off == sm.copy_offset
                        && new_missed == old_missed
                    {
                        stats.blas_unchanged_hits += 1;
                        continue;
                    }
                    let is_finite = sm.is_finite();
                    let raw_id_mask = g.0[12];
                    let new_id_mask = if is_finite && new_missed == 0 {
                        raw_id_mask
                    } else {
                        raw_id_mask & RM_ID_MASK
                    };
                    self.meta[i].host_blas_va = new_host_va;
                    self.meta[i].copy_offset = new_copy_off;
                    self.meta[i].flags = SlotMeta::pack_flags(is_finite, new_missed != 0);
                    if new_copy_off != sm.copy_offset {
                        self.copy_offset[i] = new_copy_off;
                    }
                    self.packed_desc[i].0[12] = new_id_mask;
                    self.packed_desc[i].0[14] = new_host_va as u32;
                    self.packed_desc[i].0[15] = (new_host_va >> 32) as u32;
                    #[cfg(test)]
                    {
                        self.id_mask[i] = new_id_mask;
                    }
                    misses = misses
                        .wrapping_sub(u32::from(old_missed))
                        .wrapping_add(u32::from(new_missed));
                    any_output_changed = true;
                    stats.full_updates += 1;
                    continue;
                }
                let old_missed = if was_active {
                    u8::from(self.meta[i].is_missed())
                } else {
                    0
                };
                if use_retained {
                    self.update_changed_slot_retained(
                        i,
                        g,
                        was_active,
                        old_missed,
                        false,
                        false,
                        blas,
                        write_array,
                        retained_frame,
                        #[cfg(test)]
                        frame,
                        &mut last_gblas,
                        &mut last_resolved,
                        use_avx2,
                        &mut misses,
                        &mut stats,
                    );
                } else {
                    self.update_changed_slot_direct(
                        i,
                        g,
                        was_active,
                        old_missed,
                        false,
                        blas,
                        write_array,
                        &mut last_gblas,
                        &mut last_resolved,
                        #[cfg(test)]
                        frame,
                        use_avx2,
                        &mut misses,
                        &mut stats,
                    );
                }
                any_output_changed = true;
            }
        }

        if count_probe && self.pool_probes >= 64 {
            if self.pool_hits.saturating_mul(8) < self.pool_probes {
                self.pool_cooldown = 64;
                self.retained
                    .clear_for_new_gen(blas.live_gen, write_array, retained_frame);
            }
            self.pool_probes = 0;
            self.pool_hits = 0;
        }

        self.len = count;
        self.last_live_gen = blas.live_gen;
        self.last_write_array = write_array;
        self.last_misses = misses;
        self.last_tlas_frame = frame;
        if any_output_changed {
            self.last_gpu_slice = None;
            self.last_copied_array_at = None;
            self.last_copied_len = 0;
        }
        if use_retained
            && self.retained.count != 0
            && retained_frame.wrapping_sub(self.retained.last_sweep_frame)
                >= ENTITY_SWEEP_INTERVAL as u32
        {
            self.retained
                .sweep_stale(retained_frame, ENTITY_EVICT_FRAMES as u32);
        }
        self.maybe_shrink_slack(count);

        stats.unchanged_frame = !any_output_changed;
        stats.misses = misses;
        stats
    }
}

/// Multi-TLAS scene graph container owned per RT recording thread (zero global locks
/// on the hot read/update path!).
#[derive(Default)]
pub(crate) struct SceneGraph {
    frame: u64,
    blas: BlasIndex,
    /// Small linear vec (typically 1–4 active TLASes -> L1-resident, 0 hash overhead).
    tlases: Vec<(u64, TlasGraph)>,
    tlas_evictions: u64,
}

impl SceneGraph {
    #[inline]
    pub(crate) fn advance_frame(&mut self) -> u64 {
        self.frame = self.frame.wrapping_add(1).max(1);
        self.frame
    }

    #[cfg(test)]
    pub(crate) fn tlas_count(&self) -> usize {
        self.tlases.len()
    }

    #[cfg(test)]
    pub(crate) fn tlas_evictions(&self) -> u64 {
        self.tlas_evictions
    }

    fn get_or_create_tlas(&mut self, tlas_dest: u64, frame: u64) -> &mut TlasGraph {
        if let Some(pos) = self.tlases.iter().position(|(d, _)| *d == tlas_dest) {
            return &mut self.tlases[pos].1;
        }
        // Evict stale TLASes first so long play sessions keep memory tiny.
        let before = self.tlases.len();
        self.tlases
            .retain(|(_, g)| frame.saturating_sub(g.last_tlas_frame) <= TLAS_EVICT_FRAMES);
        self.tlas_evictions += (before - self.tlases.len()) as u64;
        if self.tlases.len() >= MAX_RETAINED_TLASES
            && let Some((oldest_idx, _)) = self
                .tlases
                .iter()
                .enumerate()
                .min_by_key(|(_, (_, g))| g.last_tlas_frame)
        {
            self.tlases.swap_remove(oldest_idx);
            self.tlas_evictions += 1;
        }
        self.tlases.push((tlas_dest, TlasGraph::default()));
        &mut self.tlases.last_mut().expect("just pushed").1
    }

    /// Synchronizes `tlas_dest` against `guest` and the current `Live` BLAS table.
    pub(crate) fn sync_tlas(
        &mut self,
        tlas_dest: u64,
        guest: &[AlignedDesc],
        live_gen: u64,
        table: &[u64],
        offsets: &[u32],
        write_array: bool,
    ) -> (&mut TlasGraph, SyncStats) {
        let frame = self.advance_frame();
        self.blas.sync(live_gen, table, offsets);
        let blas = &self.blas as *const BlasIndex;
        let tlas = self.get_or_create_tlas(tlas_dest, frame);
        // SAFETY: `self.blas` and `self.tlases` are disjoint fields of `SceneGraph`.
        let stats = tlas.sync_and_pack(guest, unsafe { &*blas }, write_array, frame);
        (tlas, stats)
    }
}

thread_local! {
    static WORKER_SCENE_GRAPH: RefCell<SceneGraph> = RefCell::new(SceneGraph::default());
}

/// Hot-path entry called by `rt::record_jobs` for each TLAS with a captured guest
/// instance snapshot. Updates the thread-local retained scene graph (0 global
/// locks, 0 steady-state heap allocs) and returns an immutable GPU VRAM slice
/// holding the 100%-bit-exact packed `D3D12_RAYTRACING_INSTANCE_DESC` records
/// (plus optional packed `copy_offsets` when `write_array == true`, reporting
/// `copy_already_in_pool` when `dest_array_at` already matches the unchanged frame).
pub(super) fn emit_tlas_instances(
    tlas_dest: u64,
    guest: &[AlignedDesc],
    live_gen: u64,
    table: &[u64],
    offsets: &[u32],
    write_array: bool,
    dest_array_at: Option<u64>,
) -> Option<EmittedInstances> {
    let count = guest.len();
    if count == 0 {
        return None;
    }
    WORKER_SCENE_GRAPH.with_borrow_mut(|sg| {
        let (tlas, stats) = sg.sync_tlas(tlas_dest, guest, live_gen, table, offsets, write_array);

        // Zero-copy unchanged-frame GPU slice reuse!
        if stats.unchanged_frame
            && let Some(cached) = &tlas.last_gpu_slice
            && (!write_array || cached.copy_offsets_slice_offset.is_some())
        {
            let copy_already_in_pool = write_array
                && dest_array_at.is_some()
                && tlas.last_copied_array_at == dest_array_at
                && tlas.last_copied_len == count
                && cached.copy_offsets_id != 0;
            if write_array && !copy_already_in_pool {
                tlas.last_copied_array_at = dest_array_at;
                tlas.last_copied_len = count;
            }
            return Some(EmittedInstances {
                slab: Arc::clone(&cached.slab),
                desc_gpu_va: cached.desc_gpu_va,
                copy_offsets_slice_offset: cached.copy_offsets_slice_offset,
                copy_offsets_id: cached.copy_offsets_id,
                copy_already_in_pool,
                #[cfg(feature = "diagnostics")]
                misses: stats.misses,
            });
        }

        let desc_bytes = (count as u64).checked_mul(64)?;
        let copy_bytes = if write_array {
            (count as u64).checked_mul(4)?.next_multiple_of(16)
        } else {
            0
        };
        let total = desc_bytes.checked_add(copy_bytes)?;
        let (slab, slice_at) = alloc_instance_slice(total)?;
        let copy_slice_off = if write_array {
            Some(slice_at + desc_bytes)
        } else {
            None
        };
        let copy_offsets_id = if write_array { alloc_copy_offsets_id() } else { 0 };

        // SAFETY: `[slice_at .. slice_at + total)` is exclusively carved inside `slab.data`,
        // 64-byte aligned, write-only from the CPU, and remains immutable for the lifetime
        // of `Arc<InstanceSlab>`. Non-temporal streaming stores share one `_mm_sfence()`.
        unsafe {
            let dst = slab.data.add(slice_at as usize);
            let coff_dst = copy_slice_off.map(|coff_at| slab.data.add(coff_at as usize));
            copy_descs_and_offsets_wc(dst, tlas.packed_descs(), coff_dst, tlas.copy_offsets());
        }

        let desc_gpu_va = slab.gpu + slice_at;
        tlas.last_gpu_slice = Some(CachedGpuSlice {
            slab: Arc::clone(&slab),
            desc_gpu_va,
            copy_offsets_slice_offset: copy_slice_off,
            copy_offsets_id,
        });
        tlas.last_copied_array_at = if write_array { dest_array_at } else { None };
        tlas.last_copied_len = if write_array { count } else { 0 };
        Some(EmittedInstances {
            slab,
            desc_gpu_va,
            copy_offsets_slice_offset: copy_slice_off,
            copy_offsets_id,
            copy_already_in_pool: false,
            #[cfg(feature = "diagnostics")]
            misses: stats.misses,
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact line-by-line Rust oracle mirroring `rt.rs`'s `INSTANCES` HLSL compute shader.
    fn reference_pack_uncached(
        guest: &[[u32; 16]],
        table: &[u64],
        offsets: &[u32],
        write_array: bool,
    ) -> (Vec<[u32; 16]>, Vec<u32>, u32) {
        let mut htable = Vec::new();
        let mut hoffsets = Vec::new();
        let mask = super::super::fill_live_hash_table(table, offsets, &mut htable, &mut hoffsets);
        let mut out_descs = Vec::with_capacity(guest.len());
        let mut out_copies = Vec::with_capacity(guest.len());
        let mut misses = 0u32;
        for g in guest {
            let mut d = *g;
            // d3.y &= 0x0FFFFFFFu;
            d[13] &= 0x0FFF_FFFF;
            // Finite check on d0, d1, d2 (12 floats).
            let finite = (0..12).all(|k| (d[k] & 0x7F80_0000) != 0x7F80_0000);
            if !finite {
                d[12] &= 0x00FF_FFFF;
            }
            let blas_lo = d[14];
            let blas_hi = d[15];
            let mut copy = NONE;
            if blas_lo != 0 || blas_hi != 0 {
                let blas = u64::from(blas_lo) | (u64::from(blas_hi) << 32);
                let mut slot = (rt_hash_mix(blas_lo, blas_hi) & mask) as usize;
                let mut found = false;
                let mut found_gpu = 0u64;
                for _ in 0..=(mask as usize) {
                    let et = htable[2 * slot];
                    if et == blas {
                        found = true;
                        found_gpu = htable[2 * slot + 1];
                        break;
                    }
                    if et == 0 {
                        break;
                    }
                    slot = (slot + 1) & (mask as usize);
                }
                if found {
                    d[14] = found_gpu as u32;
                    d[15] = (found_gpu >> 32) as u32;
                    if write_array {
                        copy = hoffsets[slot];
                    }
                } else {
                    d[12] &= 0x00FF_FFFF;
                    d[14] = 0;
                    d[15] = 0;
                    misses += 1;
                }
            }
            out_descs.push(d);
            out_copies.push(copy);
        }
        (out_descs, out_copies, misses)
    }

    fn make_instance(
        transform: [f32; 12],
        id_24: u32,
        mask: u8,
        contrib_24: u32,
        flags: u8,
        blas: u64,
    ) -> [u32; 16] {
        let mut w = [0u32; 16];
        for i in 0..12 {
            w[i] = transform[i].to_bits();
        }
        w[12] = (id_24 & 0x00FF_FFFF) | (u32::from(mask) << 24);
        w[13] = (contrib_24 & 0x00FF_FFFF) | (u32::from(flags) << 24);
        w[14] = blas as u32;
        w[15] = (blas >> 32) as u32;
        w
    }

    fn identity_3x4(tx: f32, ty: f32, tz: f32) -> [f32; 12] {
        [1.0, 0.0, 0.0, tx, 0.0, 1.0, 0.0, ty, 0.0, 0.0, 1.0, tz]
    }

    fn to_aligned(guest: &[[u32; 16]]) -> Vec<AlignedDesc> {
        guest.iter().copied().map(AlignedDesc).collect()
    }

    fn assert_bit_exact(
        sg: &mut SceneGraph,
        tlas: u64,
        guest: &[[u32; 16]],
        live_gen: u64,
        table: &[u64],
        offsets: &[u32],
        write_array: bool,
    ) -> SyncStats {
        let (exp_descs, exp_copies, exp_misses) =
            reference_pack_uncached(guest, table, offsets, write_array);
        let aligned = to_aligned(guest);
        let (graph, stats) = sg.sync_tlas(tlas, &aligned, live_gen, table, offsets, write_array);
        assert_eq!(stats.misses, exp_misses, "miss count mismatch");
        assert_eq!(graph.packed_descs().len(), exp_descs.len());
        for (i, (got, exp)) in graph.packed_descs().iter().zip(&exp_descs).enumerate() {
            assert_eq!(got.0, *exp, "D3D12_RAYTRACING_INSTANCE_DESC bit mismatch at slot {i}");
        }
        assert_eq!(graph.copy_offsets(), exp_copies.as_slice(), "copy_offsets mismatch");
        stats
    }

    #[test]
    fn env_kill_switch_defaults_on_and_respects_disable() {
        assert!(parse_enabled(None));
        assert!(parse_enabled(Some("1")));
        assert!(parse_enabled(Some("on")));
        assert!(parse_enabled(Some("true")));
        assert!(!parse_enabled(Some("0")));
        assert!(!parse_enabled(Some("off")));
        assert!(!parse_enabled(Some("false")));
        assert!(!parse_enabled(Some("NO")));
    }

    #[test]
    fn simd_eq_finite_and_copy_match_scalar_across_all_edge_cases() {
        let base = make_instance(identity_3x4(1.0, -2.5, 3.25), 0x12345, 0xFF, 0x77, 0xC5, 0x1000_0000);
        assert!(desc_eq_64(&base, &base));
        assert!(transform_is_finite(&base));
        assert!(transform_is_finite_scalar(&base));

        // Flip every single bit across all 16 dwords and verify exact detection.
        for dword in 0..16 {
            for bit in 0..32 {
                let mut mutated = base;
                mutated[dword] ^= 1u32 << bit;
                assert!(!desc_eq_64(&base, &mutated));
                assert_eq!(
                    transform_is_finite(&mutated),
                    transform_is_finite_scalar(&mutated)
                );
            }
        }

        // Every transform float position with +Inf, -Inf, +qNaN, -qNaN, sNaN must be non-finite.
        let non_finite_bits = [
            0x7F80_0000u32, // +Inf
            0xFF80_0000u32, // -Inf
            0x7FC0_0000u32, // +qNaN
            0xFFC0_0001u32, // -qNaN
            0x7F80_0001u32, // sNaN
        ];
        for lane in 0..12 {
            for bits in non_finite_bits {
                let mut w = base;
                w[lane] = bits;
                assert!(!transform_is_finite(&w), "lane {lane} bits {bits:#x} must be non-finite");
            }
        }

        // -0.0, subnormals, and +/-f32::MAX must remain finite.
        for bits in [0x8000_0000u32, 0x0000_0001, 0x007F_FFFF, f32::MAX.to_bits(), f32::MIN.to_bits()] {
            let mut w = base;
            w[5] = bits;
            assert!(transform_is_finite(&w), "bits {bits:#x} must stay finite");
        }

        // Verify aligned AND unaligned SIMD copy produces bit-exact output.
        let src = [
            AlignedDesc(base),
            AlignedDesc(make_instance(identity_3x4(-9.0, 4.0, 0.5), 7, 0xAB, 9, 0x03, 0x2000)),
            AlignedDesc(make_instance(identity_3x4(0.0, 0.0, 0.0), 0, 0, 0, 0, 0)),
        ];
        #[repr(C, align(64))]
        struct Buf([u8; 3 * 64 + 16]);
        let mut dst = Buf([0x5Au8; 3 * 64 + 16]);
        // Aligned copy at offset 0.
        unsafe { copy_aligned_descs(dst.0.as_mut_ptr(), &src) };
        for (i, d) in src.iter().enumerate() {
            let got: [u32; 16] =
                unsafe { dst.0.as_ptr().add(i * 64).cast::<[u32; 16]>().read_unaligned() };
            assert_eq!(got, d.0);
        }
        // Unaligned copy at offset +8.
        dst.0.fill(0xA5);
        unsafe { copy_aligned_descs(dst.0.as_mut_ptr().add(8), &src) };
        for (i, d) in src.iter().enumerate() {
            let got: [u32; 16] =
                unsafe { dst.0.as_ptr().add(8 + i * 64).cast::<[u32; 16]>().read_unaligned() };
            assert_eq!(got, d.0);
        }
    }

    #[test]
    fn nan_inf_sanitization_and_flags_masking_are_bit_exact() {
        let mut sg = SceneGraph::default();
        let table = [0x1000_0100u64, 0x9000_0100u64, 0x2000_0200, 0xA000_0200];
        let offsets = [128u32, 256u32];

        let mut nan_inst =
            make_instance(identity_3x4(1.0, 2.0, 3.0), 0x11_2233, 0xFF, 0x44_5566, 0xCF, 0x1000_0100);
        nan_inst[3] = f32::NAN.to_bits();

        let mut inf_inst =
            make_instance(identity_3x4(4.0, 5.0, 6.0), 0x01_0203, 0xAA, 0x00_0005, 0xF3, 0x2000_0200);
        inf_inst[11] = f32::NEG_INFINITY.to_bits();

        // Missing BLAS + valid transform, null BLAS + valid transform, null BLAS + NaN transform.
        let missing_blas =
            make_instance(identity_3x4(7.0, 8.0, 9.0), 0x00_0099, 0xEE, 0x00_0001, 0xC1, 0xDEAD_0000);
        let null_blas =
            make_instance(identity_3x4(0.0, 1.0, 0.0), 0x00_0077, 0x55, 0x00_0002, 0x82, 0);
        let mut null_blas_nan = null_blas;
        null_blas_nan[0] = f32::INFINITY.to_bits();

        let guest = [nan_inst, inf_inst, missing_blas, null_blas, null_blas_nan];
        let stats = assert_bit_exact(&mut sg, 0x5000, &guest, 1, &table, &offsets, true);
        assert_eq!(stats.misses, 1);
        assert!(!stats.unchanged_frame);

        let guest_aligned = to_aligned(&guest);
        let (graph, _) = sg.sync_tlas(0x5000, &guest_aligned, 1, &table, &offsets, true);
        // Non-finite with found BLAS: mask cleared, flags masked to 0x0F, host BLAS & copy preserved!
        assert_eq!(graph.packed_descs()[0].0[12], 0x0011_2233);
        assert_eq!(graph.packed_descs()[0].0[13], 0x0F44_5566);
        assert_eq!(u64_from_pair(graph.packed_descs()[0].0[14], graph.packed_descs()[0].0[15]), 0x9000_0100);
        assert_eq!(graph.copy_offsets()[0], 128);
        // Missing BLAS: mask cleared, host BLAS zeroed, copy == NONE.
        assert_eq!(graph.packed_descs()[2].0[12], 0x0000_0099);
        assert_eq!(u64_from_pair(graph.packed_descs()[2].0[14], graph.packed_descs()[2].0[15]), 0);
        assert_eq!(graph.copy_offsets()[2], NONE);
        // Null BLAS + finite: mask preserved!
        assert_eq!(graph.packed_descs()[3].0[12], 0x5500_0077);
        // Null BLAS + Inf: mask cleared!
        assert_eq!(graph.packed_descs()[4].0[12], 0x0000_0077);
    }

    #[test]
    fn unchanged_frame_fast_path_blas_relocation_and_invalidation() {
        let mut sg = SceneGraph::default();
        let table_v1 = [0x1000u64, 0xAAAA_1000, 0x2000, 0xAAAA_2000];
        let offsets_v1 = [64u32, 128u32];

        let mut nan_with_missing =
            make_instance(identity_3x4(1.0, 0.0, 0.0), 4, 0xFF, 0, 0x01, 0x3000);
        nan_with_missing[7] = f32::NAN.to_bits();

        let guest = [
            make_instance(identity_3x4(1.0, 2.0, 3.0), 1, 0xFF, 10, 0x01, 0x1000),
            make_instance(identity_3x4(4.0, 5.0, 6.0), 2, 0x80, 20, 0x02, 0x2000),
            make_instance(identity_3x4(7.0, 8.0, 9.0), 3, 0x40, 30, 0x04, 0x3000), // missing in v1
            nan_with_missing, // NaN + missing in v1
        ];

        // Frame 1: cold populate.
        let s1 = assert_bit_exact(&mut sg, 0x7000, &guest, 10, &table_v1, &offsets_v1, true);
        assert!(!s1.unchanged_frame);
        assert_eq!(s1.full_updates, 4);
        assert_eq!(s1.misses, 2);

        // Frame 2: identical guest & identical live_gen -> pure unchanged fast-path!
        let s2 = assert_bit_exact(&mut sg, 0x7000, &guest, 10, &table_v1, &offsets_v1, true);
        assert!(s2.unchanged_frame);
        assert_eq!(s2.slot_hits, 4);
        assert_eq!(s2.full_updates, 0);
        assert_eq!(s2.misses, 2);

        // Frame 3: BLAS 0x1000 unchanged, BLAS 0x2000 relocated + copy moved, BLAS 0x3000 newly built!
        let table_v2 = [0x1000u64, 0xAAAA_1000, 0x2000, 0xBBBB_2000, 0x3000, 0xCCCC_3000];
        let offsets_v2 = [64u32, 512u32, 1024u32];
        let s3 = assert_bit_exact(&mut sg, 0x7000, &guest, 11, &table_v2, &offsets_v2, true);
        assert!(!s3.unchanged_frame);
        assert_eq!(s3.blas_unchanged_hits, 1, "unchanged BLAS 0x1000 must skip repack");
        assert_eq!(s3.misses, 0, "newly built BLAS 0x3000 must resolve both instances");

        // Verify slot 2 restored its mask (0x40), while slot 3 kept mask=0 because of NaN!
        let guest_aligned = to_aligned(&guest);
        let (graph, _) = sg.sync_tlas(0x7000, &guest_aligned, 11, &table_v2, &offsets_v2, true);
        assert_eq!(graph.packed_descs()[2].0[12], 0x4000_0003);
        assert_eq!(graph.packed_descs()[3].0[12], 0x0000_0004);
        assert_eq!(u64_from_pair(graph.packed_descs()[3].0[14], graph.packed_descs()[3].0[15]), 0xCCCC_3000);

        // Frame 4: BLAS 0x1000 freed/invalidated!
        let table_v3 = [0x2000u64, 0xBBBB_2000, 0x3000, 0xCCCC_3000];
        let offsets_v3 = [512u32, 1024u32];
        let s4 = assert_bit_exact(&mut sg, 0x7000, &guest, 12, &table_v3, &offsets_v3, true);
        assert_eq!(s4.misses, 1);
        assert_eq!(s4.blas_unchanged_hits, 3);
    }

    #[test]
    fn transform_mutation_and_dynamic_spawn_despawn_reuse_retained_entities() {
        let mut sg = SceneGraph::default();
        let table = [
            0x1000u64, 0x8000_1000,
            0x2000, 0x8000_2000,
            0x3000, 0x8000_3000,
            0x4000, 0x8000_4000,
        ];
        let offsets = [10u32, 20, 30, 40];

        let e0 = make_instance(identity_3x4(1.0, 0.0, 0.0), 100, 0xFF, 1, 0x01, 0x1000);
        let e1 = make_instance(identity_3x4(2.0, 0.0, 0.0), 101, 0xFF, 2, 0x01, 0x2000);
        let e2 = make_instance(identity_3x4(3.0, 0.0, 0.0), 102, 0xFF, 3, 0x01, 0x3000);
        let e3 = make_instance(identity_3x4(4.0, 0.0, 0.0), 103, 0xFF, 4, 0x01, 0x4000);

        // Initial 3 entities.
        assert_bit_exact(&mut sg, 0x9000, &[e0, e1, e2], 1, &table, &offsets, false);

        // Mutate only e1's transform -> e0 hits prefix fast-path, e2 hits slot cache!
        let e1_moved = make_instance(identity_3x4(2.5, 1.0, -0.5), 101, 0xFF, 2, 0x01, 0x2000);
        let s_mut = assert_bit_exact(&mut sg, 0x9000, &[e0, e1_moved, e2], 1, &table, &offsets, false);
        assert_eq!(s_mut.slot_hits, 2);
        assert_eq!(s_mut.full_updates, 1);

        // Dynamic spawn at index 0 shifts e0, e1_moved, e2 right by 1 -> all 3 hit RetainedPool!
        let s_spawn =
            assert_bit_exact(&mut sg, 0x9000, &[e3, e0, e1_moved, e2], 1, &table, &offsets, false);
        assert_eq!(s_spawn.retained_hits, 3, "shifted unchanged entities must hit RetainedPool");
        assert_eq!(s_spawn.full_updates, 1);

        // Dynamic despawn of e3 and e1_moved -> e0 and e2 hit RetainedPool cleanly!
        let s_despawn = assert_bit_exact(&mut sg, 0x9000, &[e0, e2], 1, &table, &offsets, false);
        assert_eq!(s_despawn.retained_hits, 2);
        assert_eq!(s_despawn.full_updates, 0);

        // Verify SoA fields match slot 1 (`e2`).
        let pair_aligned = to_aligned(&[e0, e2]);
        let (graph, _) = sg.sync_tlas(0x9000, &pair_aligned, 1, &table, &offsets, false);
        assert_eq!(graph.soa_transform(1), identity_3x4(3.0, 0.0, 0.0));
        let (im, cf, gb, hb, coff, ghash, _) = graph.soa_fields(1);
        assert_eq!(im, 0xFF00_0066);
        assert_eq!(cf, 0x0100_0003);
        assert_eq!(gb, 0x3000);
        assert_eq!(hb, 0x8000_3000);
        assert_eq!(coff, NONE);
        assert_ne!(ghash, 0);
    }

    #[test]
    fn bounded_generational_eviction_keeps_memory_small() {
        let mut sg = SceneGraph::default();
        let table = [0x1000u64, 0x9000_1000];
        let offsets = [0u32];

        // Spawn 20 distinct entities on frame 1, then run > ENTITY_EVICT_FRAMES + SWEEP frames
        // with only 1 live entity and verify the 19 stale entities are evicted cleanly.
        let initial: Vec<[u32; 16]> = (0..20u32)
            .map(|i| make_instance(identity_3x4(i as f32, 0.0, 0.0), i + 1, 0xFF, 0, 0, 0x1000))
            .collect();
        assert_bit_exact(&mut sg, 0xA000, &initial, 1, &table, &offsets, false);
        let keeper = [initial[0]];
        for f in 0..(ENTITY_EVICT_FRAMES + ENTITY_SWEEP_INTERVAL + 5) {
            let mut varied = keeper;
            // Alternate slot 0 gently on the final frame so sweep executes on the delta path.
            if f == ENTITY_EVICT_FRAMES + ENTITY_SWEEP_INTERVAL + 4 {
                varied[0] = make_instance(identity_3x4(99.0, 0.0, 0.0), 1, 0xFF, 0, 0, 0x1000);
            }
            assert_bit_exact(&mut sg, 0xA000, &varied, 1, &table, &offsets, false);
        }
        let keeper_aligned = to_aligned(&keeper);
        let (graph, _) = sg.sync_tlas(0xA000, &keeper_aligned, 1, &table, &offsets, false);
        assert!(graph.retained_evictions() >= 19, "stale entities must be evicted");
        assert!(graph.retained_len() <= 2);

        // Verify bounded TLAS-level eviction past `MAX_RETAINED_TLASES`.
        for idx in 0..(MAX_RETAINED_TLASES as u64 + 8) {
            assert_bit_exact(&mut sg, 0xB000 + idx * 0x100, &keeper, 1, &table, &offsets, false);
        }
        assert!(sg.tlas_count() <= MAX_RETAINED_TLASES);
        assert!(sg.tlas_evictions() >= 8);
    }

    #[test]
    fn randomized_multi_frame_sequence_is_100_percent_bit_exact() {
        let mut sg = SceneGraph::default();
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        let blas_pool: [u64; 16] = std::array::from_fn(|i| 0x1000_0000 + ((i as u64) + 1) * 0x1000);
        let mut live_gen = 1u64;
        let mut table: Vec<u64> = Vec::new();
        let mut offsets: Vec<u32> = Vec::new();
        let mut guest: Vec<[u32; 16]> = Vec::new();

        for step in 0..60usize {
            // Rebuild BLAS table on every 3rd step (relocations, additions, removals).
            if step == 0 || step % 3 == 0 {
                live_gen += 1;
                table.clear();
                offsets.clear();
                for &b in &blas_pool {
                    if (next_u64() & 3) != 0 {
                        table.push(b);
                        table.push(0x8000_0000 + (next_u64() & 0x00FF_FF00));
                        offsets.push(if (next_u64() & 1) == 0 {
                            ((next_u64() & 0xFFFF) as u32) * 4
                        } else {
                            NONE
                        });
                    }
                }
            }

            // Mutate scene: unchanged frames, single-slot mutations, spawns, despawns, NaNs.
            let mode = step % 5;
            if step == 0 || mode == 1 {
                let target_len = ((next_u64() % 48) + 1) as usize;
                while guest.len() < target_len {
                    let b = match next_u64() % 18 {
                        0 => 0,
                        17 => 0xDEAD_BEE0,
                        k => blas_pool[(k as usize - 1) % blas_pool.len()],
                    };
                    let mut inst = make_instance(
                        identity_3x4(
                            (next_u64() & 0xFF) as f32,
                            ((next_u64() >> 8) & 0xFF) as f32,
                            ((next_u64() >> 16) & 0xFF) as f32,
                        ),
                        (next_u64() & 0x00FF_FFFF) as u32,
                        (next_u64() & 0xFF) as u8,
                        (next_u64() & 0x00FF_FFFF) as u32,
                        (next_u64() & 0xFF) as u8,
                        b,
                    );
                    if (next_u64() % 11) == 0 {
                        inst[(next_u64() % 12) as usize] = f32::NAN.to_bits();
                    }
                    let pos = if guest.is_empty() { 0 } else { (next_u64() as usize) % (guest.len() + 1) };
                    guest.insert(pos, inst);
                }
                while guest.len() > target_len {
                    let pos = (next_u64() as usize) % guest.len();
                    guest.remove(pos);
                }
            } else if mode == 2 && !guest.is_empty() {
                // Single-instance transform mutation.
                let idx = (next_u64() as usize) % guest.len();
                guest[idx][3] = ((next_u64() & 0xFFF) as f32).to_bits();
            } else if mode == 3 && guest.len() > 2 {
                // Despawn front element (shifts every remaining slot left).
                guest.remove(0);
            }
            // mode == 0 / 4: unchanged guest array!

            let write_array = (step & 1) == 0;
            let stats =
                assert_bit_exact(&mut sg, 0xC000, &guest, live_gen, &table, &offsets, write_array);
            if mode == 4 && step % 3 != 0 && !write_array {
                // Note: step 4 has write_array == true on even steps; check unchanged when mode matches.
                let _ = stats;
            }
        }
    }

    #[test]
    fn aligned_simd_prefix_scan_and_generation_tagged_blas_index() {
        let use_avx2 = has_avx2();
        let a = AlignedDesc(make_instance(identity_3x4(1.0, 2.0, 3.0), 1, 0xFF, 0, 0, 0x1000));
        let mut b = a;
        b.0[11] = 9.0f32.to_bits();
        assert!(desc_eq_aligned_fast(&a, &a, use_avx2));
        assert!(!desc_eq_aligned_fast(&a, &b, use_avx2));
        assert!(transform_is_finite_aligned_fast(&a, use_avx2));
        let mut bad = a;
        bad.0[9] = f32::NAN.to_bits();
        assert!(!transform_is_finite_aligned_fast(&bad, use_avx2));

        // Exercise every remainder position across the 4x-unrolled AVX2 scanner.
        let base: Vec<AlignedDesc> = (0..13usize)
            .map(|i| AlignedDesc(make_instance(identity_3x4(i as f32, 0.0, 0.0), i as u32, 0xFF, 0, 0, 0x1000)))
            .collect();
        assert_eq!(first_diff_aligned(&base, &base, use_avx2), 13);
        assert_eq!(first_diff_aligned(&base, &base, false), 13);
        for diff_at in 0..base.len() {
            let mut mutated = base.clone();
            mutated[diff_at].0[3] = 999.0f32.to_bits();
            assert_eq!(first_diff_aligned(&base, &mutated, use_avx2), diff_at);
            assert_eq!(first_diff_aligned(&base, &mutated, false), diff_at);
        }

        // Generation-tagged BlasIndex: skip unchanged sync, bump gen on rebuild, clear stale keys.
        let mut idx = BlasIndex::default();
        idx.prefetch(0x1000);
        idx.prefetch(0);
        assert_eq!(idx.lookup(0x1000), None);
        let t1 = [0x1000u64, 0xAAA0, 0x2000, 0xBBB0];
        let o1 = [16u32, 32];
        idx.sync(1, &t1, &o1);
        idx.prefetch(0x1000);
        idx.prefetch(0);
        let epoch1 = idx.epoch;
        assert_eq!(idx.lookup(0x1000), Some((0xAAA0, 16)));
        assert_eq!(idx.lookup(0x2000), Some((0xBBB0, 32)));
        // Same (live_gen, ptr, lens) must skip rebuild without bumping epoch.
        idx.sync(1, &t1, &o1);
        assert_eq!(idx.epoch, epoch1);
        // New live_gen bumps epoch and drops stale entries without clearing buckets.
        let t2 = [0x2000u64, 0xCCC0, 0x3000, 0xDDD0];
        let o2 = [64u32, 96];
        idx.sync(2, &t2, &o2);
        assert_ne!(idx.epoch, epoch1);
        assert_eq!(idx.lookup(0x1000), None);
        assert_eq!(idx.lookup(0x2000), Some((0xCCC0, 64)));
        assert_eq!(idx.lookup(0x3000), Some((0xDDD0, 96)));
        // Empty table hides prior generation entries cleanly.
        idx.sync(3, &[], &[]);
        assert_eq!(idx.lookup(0x2000), None);
        assert_eq!(idx.lookup(0x3000), None);
        // Non-empty rebuild restores lookup cleanly.
        idx.sync(4, &t1, &o1);
        assert_eq!(idx.lookup(0x1000), Some((0xAAA0, 16)));
    }

    #[test]
    fn wc_streaming_copy_and_adaptive_retained_bypass_are_bit_exact() {
        // Exercise aligned & unaligned streaming descriptor + copy_offset writes across
        // 4x-unrolled AVX2 blocks, 32B chunks, and scalar tails.
        #[repr(C, align(64))]
        struct DescBuf([u8; 9 * 64 + 16]);
        #[repr(C, align(64))]
        struct OffBuf([u8; 67 * 4 + 16]);
        let descs: Vec<AlignedDesc> = (0..9usize)
            .map(|i| {
                AlignedDesc(make_instance(
                    identity_3x4(i as f32, -(i as f32) * 0.5, 2.0),
                    i as u32 + 1,
                    0xFE,
                    i as u32 * 3,
                    0x05,
                    0x1000 + (i as u64) * 0x40,
                ))
            })
            .collect();
        for &len in &[0usize, 1, 7, 8, 9, 31, 32, 33, 64, 67] {
            let offs: Vec<u32> = (0..len).map(|k| 0x1000_0000u32.wrapping_add(k as u32 * 13)).collect();
            let mut dbuf = DescBuf([0x5Au8; 9 * 64 + 16]);
            let mut obuf = OffBuf([0xA5u8; 67 * 4 + 16]);
            // Aligned destination.
            unsafe {
                copy_descs_and_offsets_wc(
                    dbuf.0.as_mut_ptr(),
                    &descs,
                    Some(obuf.0.as_mut_ptr()),
                    &offs,
                );
            }
            for (i, d) in descs.iter().enumerate() {
                let got: [u32; 16] =
                    unsafe { dbuf.0.as_ptr().add(i * 64).cast::<[u32; 16]>().read_unaligned() };
                assert_eq!(got, d.0);
            }
            for (k, &exp) in offs.iter().enumerate() {
                let got: u32 =
                    unsafe { obuf.0.as_ptr().add(k * 4).cast::<u32>().read_unaligned() };
                assert_eq!(got, exp, "aligned offset mismatch len={len} idx={k}");
            }
            assert_eq!(obuf.0[len * 4], 0xA5, "must not write past exact offset byte length");

            // Unaligned destination (+8 bytes).
            dbuf.0.fill(0x5A);
            obuf.0.fill(0xA5);
            unsafe {
                copy_descs_and_offsets_wc(
                    dbuf.0.as_mut_ptr().add(8),
                    &descs,
                    Some(obuf.0.as_mut_ptr().add(8)),
                    &offs,
                );
            }
            for (i, d) in descs.iter().enumerate() {
                let got: [u32; 16] =
                    unsafe { dbuf.0.as_ptr().add(8 + i * 64).cast::<[u32; 16]>().read_unaligned() };
                assert_eq!(got, d.0);
            }
            for (k, &exp) in offs.iter().enumerate() {
                let got: u32 =
                    unsafe { obuf.0.as_ptr().add(8 + k * 4).cast::<u32>().read_unaligned() };
                assert_eq!(got, exp, "unaligned offset mismatch len={len} idx={k}");
            }
        }

        // Verify adaptive RetainedPool cooldown triggers on 80 continuously moving cars
        // under stable live_gen, and remains 100% bit-exact through cooldown and live_gen churn.
        let mut sg = SceneGraph::default();
        let table = [0x1000u64, 0xAAAA_1000, 0x2000, 0xBBBB_2000];
        let offsets = [32u32, 64u32];
        let mut cars: Vec<[u32; 16]> = (0..80u32)
            .map(|i| {
                let b = if (i & 1) == 0 { 0x1000 } else { 0x2000 };
                make_instance(identity_3x4(i as f32, 0.0, 0.0), i + 1, 0xFF, 1, 0x01, b)
            })
            .collect();
        // Frame 1: cold populate.
        assert_bit_exact(&mut sg, 0xD000, &cars, 5, &table, &offsets, true);
        // Frame 2: all 80 cars move -> 80 misses -> adaptive cooldown activates!
        for (i, c) in cars.iter_mut().enumerate() {
            c[3] = (i as f32 + 10.0).to_bits();
        }
        assert_bit_exact(&mut sg, 0xD000, &cars, 5, &table, &offsets, true);
        let tlas = &sg.tlases[0].1;
        assert!(tlas.pool_cooldown > 0, "continuous moving-slot misses must engage cooldown");
        assert_eq!(tlas.retained_len(), 0, "cooldown clears stale pool in O(1)");
        // Frame 3: moves during cooldown remain bit-exact via direct path + in-place BLAS reuse.
        for (i, c) in cars.iter_mut().enumerate() {
            c[3] = (i as f32 + 20.0).to_bits();
        }
        assert_bit_exact(&mut sg, 0xD000, &cars, 5, &table, &offsets, true);
        // Frame 4: live_gen churn invalidates pool cleanly and updates relocated BLAS.
        let table_v2 = [0x1000u64, 0xCCCC_1000, 0x2000, 0xDDDD_2000];
        let offsets_v2 = [128u32, 256u32];
        assert_bit_exact(&mut sg, 0xD000, &cars, 6, &table_v2, &offsets_v2, true);
        assert_eq!(sg.tlases[0].1.retained_len(), 0);
        // Frame 5: returning to stable live_gen keeps bit-exactness and unchanged fast-path.
        let s5 = assert_bit_exact(&mut sg, 0xD000, &cars, 6, &table_v2, &offsets_v2, true);
        assert!(s5.unchanged_frame);
        // Structural spawn resets cooldown and still matches reference oracle.
        cars.insert(0, make_instance(identity_3x4(-1.0, 0.0, 0.0), 999, 0xFF, 0, 0, 0x1000));
        assert_bit_exact(&mut sg, 0xD000, &cars, 6, &table_v2, &offsets_v2, true);
    }
}
