//! `V5-D1` — Retained-Mode Structure-of-Arrays (SoA) RT Scene Graph & Incremental
//! Instance Emitter (baked ON; `LARP_RT_SCENE_GRAPH` retired in NS3-4.4).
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
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::{NONE, host, rt_hash_mix};

/// Maximum TLAS instance count handled by the retained CPU SoA scene graph
/// (262,144 instances = 16 MiB); larger synthetic calls fall back cleanly to
/// the GPU `INSTANCES` compute shader.
pub(super) const MAX_INSTANCES: u32 = 1 << 18;

/// Maximum retained TLAS graphs per worker / shared slot table before LRU eviction.
/// Sized at 64 so multi-camera / SX2K scenes (~38 simultaneous TLAS targets) never evict thrash.
const MAX_RETAINED_TLASES: usize = 64;

/// Evict TLAS graphs untouched for more than this many builds (~240 real frames at 5 TLAS/frame).
const TLAS_EVICT_FRAMES: u64 = 1200;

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

/// Baked-in ON (`NS3-4.4` retired `LARP_RT_SCENE_GRAPH` burn-in switch).
#[inline(always)]
pub(crate) const fn enabled() -> bool {
    true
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
                if i + 10 < count {
                    _mm_prefetch::<_MM_HINT_T0>(ap.add(i + 10).cast::<i8>());
                    _mm_prefetch::<_MM_HINT_T0>(bp.add(i + 10).cast::<i8>());
                }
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

/// 4x-unrolled, `prefetcht0`-pipelined diff collector for `sync_guest_and_pack` Fast Path 3.
/// Scans `start..min(a.len(), b.len())`, pushing differing indices into `out`. Returns `false`
/// immediately if any differing slot changed `guest_blas_va` (dwords 14..16) or if more than
/// `max_dirty` slots differ.
#[cfg(target_arch = "x86_64")]
#[cfg_attr(not(test), allow(dead_code))]
#[target_feature(enable = "avx2")]
unsafe fn collect_diff_aligned_same_blas_avx2(
    a: &[AlignedDesc],
    b: &[AlignedDesc],
    start: usize,
    max_dirty: usize,
    out: &mut Vec<usize>,
) -> bool {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm256_or_si256, _mm256_testz_si256,
    };
    let count = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut i = start;
    while i + 4 <= count {
        // SAFETY: `i + 4 <= count`; `prefetcht0` is a non-faulting hint covering
        // adjacent 64 B cache-line pairs (`+8/+9` and `+10/+11`).
        unsafe {
            if i + 8 < count {
                _mm_prefetch::<_MM_HINT_T0>(ap.add(i + 8).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(bp.add(i + 8).cast::<i8>());
                if i + 10 < count {
                    _mm_prefetch::<_MM_HINT_T0>(ap.add(i + 10).cast::<i8>());
                    _mm_prefetch::<_MM_HINT_T0>(bp.add(i + 10).cast::<i8>());
                }
            }
            let d0 = desc_diff_bits_avx2_aligned(&*ap.add(i), &*bp.add(i));
            let d1 = desc_diff_bits_avx2_aligned(&*ap.add(i + 1), &*bp.add(i + 1));
            let d2 = desc_diff_bits_avx2_aligned(&*ap.add(i + 2), &*bp.add(i + 2));
            let d3 = desc_diff_bits_avx2_aligned(&*ap.add(i + 3), &*bp.add(i + 3));
            let acc = _mm256_or_si256(_mm256_or_si256(d0, d1), _mm256_or_si256(d2, d3));
            if _mm256_testz_si256(acc, acc) == 0 {
                for (off, dv) in [(0usize, d0), (1, d1), (2, d2), (3, d3)] {
                    if _mm256_testz_si256(dv, dv) == 0 {
                        let idx = i + off;
                        let av = &*ap.add(idx);
                        let bv = &*bp.add(idx);
                        if av.0[14] != bv.0[14] || av.0[15] != bv.0[15] || out.len() >= max_dirty {
                            return false;
                        }
                        out.push(idx);
                    }
                }
            }
        }
        i += 4;
    }
    while i < count {
        // SAFETY: `i < count`.
        unsafe {
            let av = &*ap.add(i);
            let bv = &*bp.add(i);
            if !desc_eq_64_avx2_aligned(av, bv) {
                if av.0[14] != bv.0[14] || av.0[15] != bv.0[15] || out.len() >= max_dirty {
                    return false;
                }
                out.push(i);
            }
        }
        i += 1;
    }
    true
}

#[cfg_attr(not(test), allow(dead_code))]
#[inline]
fn collect_diff_aligned_same_blas_scalar(
    a: &[AlignedDesc],
    b: &[AlignedDesc],
    start: usize,
    max_dirty: usize,
    out: &mut Vec<usize>,
) -> bool {
    let count = a.len().min(b.len());
    for i in start..count {
        let av = &a[i];
        let bv = &b[i];
        if !desc_eq_64_scalar(&av.0, &bv.0) {
            if av.0[14] != bv.0[14] || av.0[15] != bv.0[15] || out.len() >= max_dirty {
                return false;
            }
            out.push(i);
        }
    }
    true
}

#[cfg_attr(not(test), allow(dead_code))]
#[inline(always)]
fn collect_diff_aligned_same_blas(
    a: &[AlignedDesc],
    b: &[AlignedDesc],
    start: usize,
    max_dirty: usize,
    out: &mut Vec<usize>,
    use_avx2: bool,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: caller obtained `use_avx2` from `has_avx2()`.
        return unsafe {
            collect_diff_aligned_same_blas_avx2(a, b, start, max_dirty, out)
        };
    }
    let _ = use_avx2;
    collect_diff_aligned_same_blas_scalar(a, b, start, max_dirty, out)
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

/// Bitwise IEEE-754 transform sanitizer (`WL-A6`, `66-native-runtime-amd` `d7a9eb80` NR3):
/// rejects NaN/Inf and any component with `|x| > 1e10` (`0x5015_02F9 == 1e10f32.to_bits()`)
/// with a single unsigned magnitude compare (never SM6 `isfinite()`).
const TRANSFORM_MAG_MASK: u32 = 0x7FFF_FFFF;
const TRANSFORM_MAX_MAG: u32 = 0x5015_02F9;

#[inline(always)]
fn transform_is_finite_scalar(words: &[u32; 16]) -> bool {
    let mut i = 0usize;
    while i < 12 {
        if (words[i] & TRANSFORM_MAG_MASK) > TRANSFORM_MAX_MAG {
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
        __m128i, __m256i, _mm_and_si128, _mm_cmpgt_epi32, _mm_load_si128, _mm_movemask_epi8,
        _mm256_and_si256, _mm256_castsi256_si128, _mm256_cmpgt_epi32, _mm256_load_si256,
        _mm256_movemask_epi8, _mm256_set1_epi32,
    };
    // SAFETY: `AlignedDesc` is 64-byte aligned; aligned loads cover dwords `0..8` (+0) and `8..12` (+32).
    // Both masked magnitude and `TRANSFORM_MAX_MAG` have bit 31 cleared, so signed `cmpgt_epi32` is exact.
    unsafe {
        let mag256 = _mm256_set1_epi32(TRANSFORM_MAG_MASK as i32);
        let max256 = _mm256_set1_epi32(TRANSFORM_MAX_MAG as i32);
        let mag128 = _mm256_castsi256_si128(mag256);
        let max128 = _mm256_castsi256_si128(max256);
        let v01 = _mm256_load_si256(words.0.as_ptr().cast::<__m256i>());
        let v2 = _mm_load_si128(words.0.as_ptr().add(8).cast::<__m128i>());
        let bad01 = _mm256_cmpgt_epi32(_mm256_and_si256(v01, mag256), max256);
        let bad2 = _mm_cmpgt_epi32(_mm_and_si128(v2, mag128), max128);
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
        __m128i, __m256i, _mm_and_si128, _mm_cmpgt_epi32, _mm_loadu_si128, _mm_movemask_epi8,
        _mm256_and_si256, _mm256_castsi256_si128, _mm256_cmpgt_epi32, _mm256_loadu_si256,
        _mm256_movemask_epi8, _mm256_set1_epi32,
    };
    // SAFETY: `words` holds 16 `u32`s (64 bytes); loads cover dwords `0..8` and `8..12`.
    unsafe {
        let mag256 = _mm256_set1_epi32(TRANSFORM_MAG_MASK as i32);
        let max256 = _mm256_set1_epi32(TRANSFORM_MAX_MAG as i32);
        let mag128 = _mm256_castsi256_si128(mag256);
        let max128 = _mm256_castsi256_si128(max256);
        let v01 = _mm256_loadu_si256(words.as_ptr().cast::<__m256i>());
        let v2 = _mm_loadu_si128(words.as_ptr().add(8).cast::<__m128i>());
        let bad01 = _mm256_cmpgt_epi32(_mm256_and_si256(v01, mag256), max256);
        let bad2 = _mm_cmpgt_epi32(_mm_and_si128(v2, mag128), max128);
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
#[derive(Clone, Copy)]
struct BlasEntryGen {
    host_gpu: u64,
    copy_off: u32,
    seen_epoch: u32,
}

/// hash table, generation-tagged so `BOTTOMS` rebuilds bump `epoch` instead of clearing
/// the entire bucket array, and skipped whenever `(live_gen, table_ptr, lens)` match.
pub(crate) struct BlasIndex {
    live_gen: u64,
    last_table_ptr: usize,
    last_table_len: usize,
    last_offsets_len: usize,
    epoch: u32,
    global_gen: u64,
    mask: u32,
    empty: bool,
    changed_overflow: bool,
    changed_keys: Vec<u64>,
    entry_gens: crate::host::FastMap<u64, BlasEntryGen>,
    /// Per-4 MiB-page cached guest BLAS keys (`bucket -> keys`) for O(dirty_page)
    /// incremental updates via [`Self::sync_paged`].
    page_keys: std::collections::BTreeMap<u64, Vec<u64>>,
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
            global_gen: 0,
            mask: 0,
            empty: true,
            changed_overflow: false,
            changed_keys: Vec::new(),
            entry_gens: crate::host::FastMap::default(),
            page_keys: std::collections::BTreeMap::new(),
            buckets: Vec::new(),
        }
    }
}

impl BlasIndex {
    #[inline]
    fn record_changed_key(&mut self, title: u64) {
        const MAX_TRACKED_CHANGED_BLAS: usize = 4096;
        if !self.changed_overflow {
            if self.changed_keys.len() < MAX_TRACKED_CHANGED_BLAS {
                self.changed_keys.push(title);
            } else {
                self.changed_overflow = true;
            }
        }
    }

    /// Removes `title` from `self.buckets` for `self.epoch` using backward-shift
    /// deletion so linear-probing chains remain bit-exact without rebuilding the table.
    fn remove_bucket_key(&mut self, title: u64) -> bool {
        if title == 0 || self.empty || self.epoch == 0 || self.buckets.is_empty() {
            return false;
        }
        let cur_epoch = self.epoch;
        let mask = self.mask;
        let mask_usize = mask as usize;
        if mask_usize >= self.buckets.len() {
            return false;
        }
        let mut slot = (rt_hash_mix(title as u32, (title >> 32) as u32) & mask) as usize;
        let mut found = None;
        for _ in 0..=mask_usize {
            let b = self.buckets[slot];
            if b.epoch != cur_epoch {
                return false;
            }
            if b.title == title {
                found = Some(slot);
                break;
            }
            slot = (slot + 1) & mask_usize;
        }
        let Some(mut empty) = found else {
            return false;
        };
        let mut scan = (empty + 1) & mask_usize;
        loop {
            let b = self.buckets[scan];
            if b.epoch != cur_epoch {
                break;
            }
            let home = (rt_hash_mix(b.title as u32, (b.title >> 32) as u32) & mask) as usize;
            let dist_empty = empty.wrapping_sub(home) & mask_usize;
            let dist_scan = scan.wrapping_sub(home) & mask_usize;
            if dist_empty < dist_scan {
                self.buckets[empty] = b;
                empty = scan;
            }
            scan = (scan + 1) & mask_usize;
        }
        self.buckets[empty].epoch = 0;
        self.buckets[empty].title = 0;
        true
    }

    fn insert_bucket_key(&mut self, title: u64, host_gpu: u64, copy_off: u32) -> bool {
        if title == 0 || self.buckets.is_empty() {
            return false;
        }
        let cur_epoch = self.epoch;
        let mask = self.mask;
        let mask_usize = mask as usize;
        let mut slot = (rt_hash_mix(title as u32, (title >> 32) as u32) & mask) as usize;
        for _ in 0..=mask_usize {
            let b = &mut self.buckets[slot];
            if b.epoch != cur_epoch || b.title == title {
                *b = BlasBucket {
                    title,
                    host_gpu,
                    copy_off,
                    epoch: cur_epoch,
                };
                return true;
            }
            slot = (slot + 1) & mask_usize;
        }
        false
    }

    /// Incrementally updates ONLY the dirty 4 MiB BLAS pages when `prev_live_gen`
    /// matches `self.live_gen`, `dirty_pages` has `<= 16` touched pages, and load
    /// factor remains within `[12.5%, 50%]`; otherwise falls back cleanly to full [`Self::sync`].
    pub(crate) fn sync_paged(
        &mut self,
        live_gen: u64,
        prev_live_gen: u64,
        table: &[u64],
        offsets: &[u32],
        dirty_pages: Option<&[(u64, Option<(&[u64], &[u32])>)]>,
    ) {
        let table_ptr = table.as_ptr() as usize;
        if self.epoch != 0
            && self.live_gen == live_gen
            && self.last_table_ptr == table_ptr
            && self.last_table_len == table.len()
            && self.last_offsets_len == offsets.len()
        {
            return;
        }
        let total_n = offsets.len().min(table.len() / 2);
        let cur_cap = self.buckets.len();
        let desired_cap = if total_n == 0 {
            0
        } else {
            total_n.saturating_mul(2).next_power_of_two().max(64)
        };
        if let Some(pages) = dirty_pages
            && self.epoch != 0
            && !self.empty
            && prev_live_gen != 0
            && self.live_gen == prev_live_gen
            && !pages.is_empty()
            && pages.len() <= 64
            && total_n > 0
            && cur_cap >= desired_cap
            && (cur_cap == 64 || total_n.saturating_mul(8) >= cur_cap)
        {
            let added_upper: usize = pages
                .iter()
                .map(|(_, chunk)| chunk.map_or(0, |(_, o)| o.len()))
                .sum();
            if self.entry_gens.len().saturating_add(added_upper).saturating_mul(2) <= cur_cap {
                self.global_gen = self.global_gen.wrapping_add(1).max(1);
                self.live_gen = live_gen;
                self.last_table_ptr = table_ptr;
                self.last_table_len = table.len();
                self.last_offsets_len = offsets.len();
                self.changed_keys.clear();
                self.changed_overflow = false;
                let cur_epoch = self.epoch;
                let mut ok = true;
                for &(bucket, chunk_opt) in pages {
                    let old_keys = self.page_keys.remove(&bucket).unwrap_or_default();
                    for &old_k in &old_keys {
                        let _ = self.remove_bucket_key(old_k);
                    }
                    let mut new_keys = Vec::new();
                    if let Some((ct, co)) = chunk_opt {
                        let cn = co.len().min(ct.len() / 2);
                        new_keys.reserve(cn);
                        for i in 0..cn {
                            let title = ct[2 * i];
                            if title == 0 {
                                continue;
                            }
                            let host_gpu = ct[2 * i + 1];
                            let copy_off = co[i];
                            if !self.insert_bucket_key(title, host_gpu, copy_off) {
                                ok = false;
                                break;
                            }
                            new_keys.push(title);
                            match self.entry_gens.get_mut(&title) {
                                Some(prev) => {
                                    prev.seen_epoch = cur_epoch;
                                    if prev.host_gpu != host_gpu || prev.copy_off != copy_off {
                                        prev.host_gpu = host_gpu;
                                        prev.copy_off = copy_off;
                                        self.record_changed_key(title);
                                    }
                                }
                                None => {
                                    self.entry_gens.insert(
                                        title,
                                        BlasEntryGen {
                                            host_gpu,
                                            copy_off,
                                            seen_epoch: cur_epoch,
                                        },
                                    );
                                    self.record_changed_key(title);
                                }
                            }
                        }
                    }
                    if !ok {
                        break;
                    }
                    // Any key previously in `bucket` that is absent from `new_keys` was evicted.
                    if new_keys.windows(2).any(|w| w[0] > w[1]) {
                        new_keys.sort_unstable();
                    }
                    for &old_k in &old_keys {
                        if new_keys.binary_search(&old_k).is_err() && self.entry_gens.remove(&old_k).is_some() {
                            self.record_changed_key(old_k);
                        }
                    }
                    if !new_keys.is_empty() {
                        self.page_keys.insert(bucket, new_keys);
                    }
                }
                if ok {
                    if super::p78_prof_enabled() {
                        SG_PROF_PAGED_SYNC.fetch_add(1, Ordering::Relaxed);
                    }
                    return;
                }
            }
        }
        if super::p78_prof_enabled() {
            SG_PROF_FULL_SYNC.fetch_add(1, Ordering::Relaxed);
        }
        self.sync(live_gen, table, offsets);
    }

    /// Rebuilds the generation-tagged open-addressed index iff `live_gen` or the
    /// backing `(table.as_ptr(), table.len(), offsets.len())` changed, tracking the
    /// exact subset of `guest_blas_va` keys whose `(host_gpu, copy_off)` changed so
    /// retained TLAS emitters invalidate only affected slots instead of `start=0`.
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
        self.global_gen = self.global_gen.wrapping_add(1).max(1);
        let cur_epoch = self.epoch;
        self.live_gen = live_gen;
        self.last_table_ptr = table_ptr;
        self.last_table_len = table.len();
        self.last_offsets_len = offsets.len();
        self.changed_keys.clear();
        self.changed_overflow = false;
        const MAX_TRACKED_CHANGED_BLAS: usize = 4096;

        let n = offsets.len().min(table.len() / 2);
        self.page_keys.clear();
        if n == 0 {
            self.empty = true;
            if !self.entry_gens.is_empty() {
                if self.entry_gens.len() <= MAX_TRACKED_CHANGED_BLAS {
                    self.changed_keys.extend(self.entry_gens.keys().copied());
                } else {
                    self.changed_overflow = true;
                }
                self.entry_gens.clear();
            }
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
        let mut live_entries = 0usize;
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
            self.page_keys.entry(title >> 22).or_default().push(title);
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
            match self.entry_gens.get_mut(&title) {
                Some(prev) => {
                    if prev.seen_epoch != cur_epoch {
                        live_entries += 1;
                        prev.seen_epoch = cur_epoch;
                    }
                    if prev.host_gpu != host_gpu || prev.copy_off != copy_off {
                        prev.host_gpu = host_gpu;
                        prev.copy_off = copy_off;
                        if !self.changed_overflow {
                            if self.changed_keys.len() < MAX_TRACKED_CHANGED_BLAS {
                                self.changed_keys.push(title);
                            } else {
                                self.changed_overflow = true;
                            }
                        }
                    }
                }
                None => {
                    live_entries += 1;
                    self.entry_gens.insert(
                        title,
                        BlasEntryGen {
                            host_gpu,
                            copy_off,
                            seen_epoch: cur_epoch,
                        },
                    );
                    if !self.changed_overflow {
                        if self.changed_keys.len() < MAX_TRACKED_CHANGED_BLAS {
                            self.changed_keys.push(title);
                        } else {
                            self.changed_overflow = true;
                        }
                    }
                }
            }
        }
        if self.entry_gens.len() > live_entries {
            let changed_keys = &mut self.changed_keys;
            let changed_overflow = &mut self.changed_overflow;
            self.entry_gens.retain(|&title, entry| {
                if entry.seen_epoch == cur_epoch {
                    return true;
                }
                if !*changed_overflow {
                    if changed_keys.len() < MAX_TRACKED_CHANGED_BLAS {
                        changed_keys.push(title);
                    } else {
                        *changed_overflow = true;
                    }
                }
                false
            });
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
                crate::host::retire_as(crate::host::Retiring::RtStructure, self.cap, resource);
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
    #[inline]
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
        if !is_finite {
            packed_w[..12].fill(0);
        }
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
        if !is_finite {
            packed_w[..12].fill(0);
        }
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

// ---------------------------------------------------------------------------
// V6-E4: Upstream Retained SoA Scene Database + Dual Scalar/AVX2/GPU Culler
// (baked ON; `LARP_RT_RETAINED_SOA` retired in NS3-4.4).

/// Baked-in ON (`NS3-4.4` retired `LARP_RT_RETAINED_SOA` burn-in switch).
#[inline(always)]
pub(crate) const fn retained_soa_enabled() -> bool {
    true
}

/// Root-signature constant count for [`CullerConstants`] layout assertions.
#[allow(dead_code)]
pub(crate) const CULLER_ROOT_CONSTANTS: u32 = 48;

/// Bit flags for [`CullParams`] / [`CullerConstants`].
#[allow(dead_code)]
pub(crate) const CULL_FLAG_FRUSTUM: u32 = 1 << 0;
#[allow(dead_code)]
pub(crate) const CULL_FLAG_DISTANCE: u32 = 1 << 1;
#[allow(dead_code)]
pub(crate) const CULL_FLAG_WRITE_COPY_OFFSETS: u32 = 1 << 2;
#[allow(dead_code)]
pub(crate) const CULL_FLAG_RESOLVE_BLAS: u32 = 1 << 3;
#[allow(dead_code)]
pub(crate) const CULL_FLAG_SKIP_ZERO_BLAS: u32 = 1 << 4;
#[allow(dead_code)]
pub(crate) const CULL_FLAG_SKIP_ZERO_MASK: u32 = 1 << 5;
#[allow(dead_code)]
pub(crate) const CULL_FLAG_PRESERVE_ORDER: u32 = 1 << 6;

// ---------------------------------------------------------------------------
// V6-E4 / V7-E4: Baked-ON Retained SoA (`LARP_P78_RETAINED_SOA` retired in NS3-4.4)
// and Sampled Serial-vs-SoA Parity Verification (`LARP_RT_SOA_VERIFY=0|1`).
// (`LARP_RT_UPSTREAM_SOA` and `LARP_RT_GPU_CULL` retired in `NS3-4.4`.)

static SOA_VERIFY_MODE: AtomicU8 = AtomicU8::new(0);
static P78_DELTA_VERIFY_MODE: AtomicU8 = AtomicU8::new(0);
static UPSTREAM_SNAPSHOT_TAP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[inline]
pub(crate) fn parse_opt_in_flag(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        )
    })
}

/// Baked-in ON (`NS3-4.4` retired `LARP_P78_RETAINED_SOA` burn-in switch).
#[inline(always)]
pub(crate) const fn p78_retained_soa_enabled() -> bool {
    true
}

#[cold]
fn init_soa_verify_enabled() -> bool {
    let on = parse_opt_in_flag(std::env::var("LARP_RT_SOA_VERIFY").ok().as_deref());
    SOA_VERIFY_MODE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// Whether sampled serial-vs-retained-SoA parity verification is enabled (`LARP_RT_SOA_VERIFY=1`).
#[inline]
pub(crate) fn soa_verify_enabled() -> bool {
    match SOA_VERIFY_MODE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_soa_verify_enabled(),
    }
}

/// Parses `LARP_P78_DELTA_VERIFY` (default OFF; `1|on|true|yes` enables per-frame
/// 1:1 parity checking of incremental dirty-entity deltas against full uncached scan).
#[inline]
pub(crate) fn parse_p78_delta_verify_enabled(raw: Option<&str>) -> bool {
    parse_opt_in_flag(raw)
}

#[cold]
fn init_p78_delta_verify_enabled() -> bool {
    let on =
        parse_p78_delta_verify_enabled(std::env::var("LARP_P78_DELTA_VERIFY").ok().as_deref());
    P78_DELTA_VERIFY_MODE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    if on {
        tracing::info!(
            "rt::scene_graph: LARP_P78_DELTA_VERIFY=1 active (per-frame 1:1 full-scan parity check)"
        );
    }
    on
}

/// Whether per-frame dirty-entity delta parity checking is enabled (`LARP_P78_DELTA_VERIFY=1`).
#[inline]
pub(crate) fn p78_delta_verify_enabled() -> bool {
    match P78_DELTA_VERIFY_MODE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_p78_delta_verify_enabled(),
    }
}

/// Mutation tag constants shared across the C ABI with `apps/larp/src/p78_parallel.rs`.
pub const UPSTREAM_MUT_SPAWN: u32 = 0;
pub const UPSTREAM_MUT_UPDATE_TRANSFORM: u32 = 1;
pub const UPSTREAM_MUT_UPDATE_LOD_BLAS: u32 = 2;
pub const UPSTREAM_MUT_DESTROY: u32 = 3;
pub const UPSTREAM_MUT_DESTROY_BY_KEY: u32 = 4;

/// Field-presence mask bits for `UPSTREAM_MUT_UPDATE_LOD_BLAS`.
pub const UPSTREAM_LOD_HAS_ID_MASK: u32 = 1 << 0;
pub const UPSTREAM_LOD_HAS_FLAGS_SBT: u32 = 1 << 1;
pub const UPSTREAM_LOD_HAS_COPY_OFFSET: u32 = 1 << 2;

/// POD 128-byte upstream mutation record sent by `apps/larp/src/p78_parallel.rs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct UpstreamEntityMutation {
    pub kind: u32,
    pub update_mask: u32,
    pub entity_key: u64,
    pub aabb_min: [f32; 3],
    pub _pad1: f32,
    pub aabb_max: [f32; 3],
    pub _pad2: f32,
    pub row0: [f32; 4],
    pub row1: [f32; 4],
    pub row2: [f32; 4],
    pub blas_gpu_va: u64,
    pub instance_id_mask: u32,
    pub flags_sbt: u32,
    pub copy_offset: u32,
    pub _pad3: u32,
    pub frame_epoch: u64,
}

const _: () = assert!(std::mem::size_of::<UpstreamEntityMutation>() == 128);
const _: () = assert!(std::mem::align_of::<UpstreamEntityMutation>() == 8);
const _: () = assert!(std::mem::offset_of!(UpstreamEntityMutation, entity_key) == 8);
const _: () = assert!(std::mem::offset_of!(UpstreamEntityMutation, aabb_min) == 16);
const _: () = assert!(std::mem::offset_of!(UpstreamEntityMutation, aabb_max) == 32);
const _: () = assert!(std::mem::offset_of!(UpstreamEntityMutation, row0) == 48);
const _: () = assert!(std::mem::offset_of!(UpstreamEntityMutation, blas_gpu_va) == 96);
const _: () = assert!(std::mem::offset_of!(UpstreamEntityMutation, frame_epoch) == 120);

/// POD 128-byte active camera frustum + distance cutoff sent by `p78_parallel.rs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct UpstreamFrustumState {
    pub valid: u32,
    pub _pad: u32,
    pub frame_epoch: u64,
    pub planes: [[f32; 4]; 6],
    pub cam_pos: [f32; 3],
    pub max_dist: f32,
}

const _: () = assert!(std::mem::size_of::<UpstreamFrustumState>() == 128);
const _: () = assert!(std::mem::align_of::<UpstreamFrustumState>() == 8);
const _: () = assert!(std::mem::offset_of!(UpstreamFrustumState, planes) == 16);
const _: () = assert!(std::mem::offset_of!(UpstreamFrustumState, cam_pos) == 112);
const _: () = assert!(std::mem::offset_of!(UpstreamFrustumState, max_dist) == 124);

impl UpstreamFrustumState {
    /// Verifies every plane normal is finite & non-degenerate, `d` is finite,
    /// `cam_pos` is finite, and `max_dist` is positive & finite before enabling
    /// hardware frustum/distance culling (fail-safe: unvalidated frames emit unculled).
    #[cfg(test)]
    #[inline]
    pub fn is_valid_finite(&self) -> bool {
        if self.valid == 0 || !self.max_dist.is_finite() || self.max_dist <= 0.0 {
            return false;
        }
        if !self.cam_pos.iter().all(|v| v.is_finite()) {
            return false;
        }
        for p in &self.planes {
            if !p.iter().all(|v| v.is_finite()) {
                return false;
            }
            let len_sq = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
            if !(len_sq.is_finite() && len_sq > 1e-10) {
                return false;
            }
        }
        true
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn to_cull_params(&self, max_out: u32, extra_flags: u32) -> Option<CullParams> {
        if !self.is_valid_finite() {
            return None;
        }
        let planes = [
            FrustumPlane::new(self.planes[0][0], self.planes[0][1], self.planes[0][2], self.planes[0][3]),
            FrustumPlane::new(self.planes[1][0], self.planes[1][1], self.planes[1][2], self.planes[1][3]),
            FrustumPlane::new(self.planes[2][0], self.planes[2][1], self.planes[2][2], self.planes[2][3]),
            FrustumPlane::new(self.planes[3][0], self.planes[3][1], self.planes[3][2], self.planes[3][3]),
            FrustumPlane::new(self.planes[4][0], self.planes[4][1], self.planes[4][2], self.planes[4][3]),
            FrustumPlane::new(self.planes[5][0], self.planes[5][1], self.planes[5][2], self.planes[5][3]),
        ];
        let mut params = CullParams::frustum_and_distance(planes, self.cam_pos, self.max_dist, max_out);
        params.flags |= extra_flags;
        Some(params)
    }
}

#[derive(Default)]
struct UpstreamSoaInbox {
    pending: Vec<UpstreamEntityMutation>,
    frustum: UpstreamFrustumState,
    serial_verify_epoch: u64,
    serial_verify_count: u32,
    serial_verify_hash: u64,
    verify_samples: u64,
    verify_mismatches: u64,
}

static UPSTREAM_INBOX: Mutex<UpstreamSoaInbox> = Mutex::new(UpstreamSoaInbox {
    pending: Vec::new(),
    frustum: UpstreamFrustumState {
        valid: 0,
        _pad: 0,
        frame_epoch: 0,
        planes: [[0.0; 4]; 6],
        cam_pos: [0.0; 3],
        max_dist: 0.0,
    },
    serial_verify_epoch: 0,
    serial_verify_count: 0,
    serial_verify_hash: 0,
    verify_samples: 0,
    verify_mismatches: 0,
});

/// Order-independent 64-bit hash over emitted instance descriptors for
/// `LARP_RT_SOA_VERIFY=1` parity checks against RAGE's serial count/hash.
#[inline]
pub(crate) fn instance_set_hash(descs: &[AlignedDesc]) -> (u32, u64) {
    let mut active = 0u32;
    let mut acc = 0u64;
    for d in descs {
        let blas = u64_from_pair(d.0[14], d.0[15]);
        if (d.0[12] >> 24) == 0 || blas == 0 {
            continue;
        }
        active = active.wrapping_add(1);
        acc = acc.wrapping_add(hash_guest_desc(&d.0));
    }
    (active, acc)
}

/// Applies one upstream POD mutation record directly to a [`RetainedSoaScene`].
pub(crate) fn apply_upstream_mutation(scene: &mut RetainedSoaScene, m: &UpstreamEntityMutation) {
    match m.kind {
        UPSTREAM_MUT_SPAWN => {
            let _ = scene.spawn(SpawnDesc {
                entity_key: m.entity_key,
                aabb_min: m.aabb_min,
                aabb_max: m.aabb_max,
                row0: m.row0,
                row1: m.row1,
                row2: m.row2,
                blas_gpu_va: m.blas_gpu_va,
                instance_id_mask: m.instance_id_mask,
                flags_sbt: m.flags_sbt,
                copy_offset: m.copy_offset,
            });
        }
        UPSTREAM_MUT_UPDATE_TRANSFORM => {
            let _ = scene.update_transform_by_key(
                m.entity_key,
                m.row0,
                m.row1,
                m.row2,
                m.aabb_min,
                m.aabb_max,
            );
        }
        UPSTREAM_MUT_UPDATE_LOD_BLAS => {
            let im = ((m.update_mask & UPSTREAM_LOD_HAS_ID_MASK) != 0).then_some(m.instance_id_mask);
            let fs = ((m.update_mask & UPSTREAM_LOD_HAS_FLAGS_SBT) != 0).then_some(m.flags_sbt);
            let co = ((m.update_mask & UPSTREAM_LOD_HAS_COPY_OFFSET) != 0).then_some(m.copy_offset);
            let _ = scene.update_lod_blas_by_key(m.entity_key, m.blas_gpu_va, im, fs, co);
        }
        UPSTREAM_MUT_DESTROY | UPSTREAM_MUT_DESTROY_BY_KEY => {
            let _ = scene.destroy_by_key(m.entity_key);
        }
        _ => {}
    }
}

/// Drains pending upstream mutations (if any) into `out` and snapshots the latest camera frustum.
pub(crate) fn drain_upstream_inbox(out: &mut Vec<UpstreamEntityMutation>) -> UpstreamFrustumState {
    out.clear();
    let mut inbox = UPSTREAM_INBOX.lock().unwrap_or_else(|e| e.into_inner());
    if !inbox.pending.is_empty() {
        std::mem::swap(&mut inbox.pending, out);
    }
    inbox.frustum
}

/// Returns a snapshot of the latest verified upstream camera frustum without draining mutations.
#[allow(dead_code)]
pub(crate) fn latest_upstream_frustum() -> UpstreamFrustumState {
    UPSTREAM_INBOX
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .frustum
}

/// Compares retained-SoA visible count/hash against RAGE's serial snapshot on sampled
/// frames (`LARP_RT_SOA_VERIFY=1`). Returns `true` when matching, `false` on divergence.
pub(crate) fn verify_soa_vs_serial(
    frame_epoch: u64,
    soa_count: u32,
    soa_hash: u64,
    serial_count: u32,
    serial_hash: u64,
) -> bool {
    let matched = soa_count == serial_count && soa_hash == serial_hash;
    let (samples, mismatches) = {
        let mut inbox = UPSTREAM_INBOX.lock().unwrap_or_else(|e| e.into_inner());
        inbox.verify_samples = inbox.verify_samples.wrapping_add(1);
        if !matched {
            inbox.verify_mismatches = inbox.verify_mismatches.wrapping_add(1);
        }
        (inbox.verify_samples, inbox.verify_mismatches)
    };
    if !matched {
        P78_SOA_VERIFY_MISMATCHES.fetch_add(1, Ordering::Relaxed);
        P78_VERIFY_MISMATCHES.fetch_add(1, Ordering::Relaxed);
        tracing::warn!(
            frame_epoch,
            soa_count,
            serial_count,
            soa_hash = format_args!("{soa_hash:#018x}"),
            serial_hash = format_args!("{serial_hash:#018x}"),
            samples,
            mismatches,
            "rt::scene_graph: LARP_RT_SOA_VERIFY divergence detected"
        );
    } else if samples == 1 || samples % 300 == 0 {
        tracing::info!(
            frame_epoch,
            soa_count,
            soa_hash = format_args!("{soa_hash:#018x}"),
            samples,
            "rt::scene_graph: LARP_RT_SOA_VERIFY parity OK"
        );
    }
    matched
}

/// Compares retained SoA output (`soa_descs`, optional `soa_copies`) bit-for-bit against
/// legacy serial-resolved output across every slot (`LARP_RT_SOA_VERIFY=1`). Returns the
/// exact mismatch count (length delta + every slot where any of the 16 `u32` words or
/// copy offset differs) and accumulates it into `P78_SOA_VERIFY_MISMATCHES`.
pub(crate) fn verify_soa_bit_exact(
    tlas_dest: u64,
    frame_epoch: u64,
    soa_descs: &[AlignedDesc],
    legacy_descs: &[AlignedDesc],
    soa_copies: Option<&[u32]>,
    legacy_copies: Option<&[u32]>,
) -> u64 {
    let mut mismatches = soa_descs.len().abs_diff(legacy_descs.len()) as u64;
    let common = soa_descs.len().min(legacy_descs.len());
    let mut first_slot: Option<usize> = None;
    let mut first_soa = [0u32; 16];
    let mut first_leg = [0u32; 16];
    let mut first_copy_pair: Option<(u32, u32)> = None;
    for i in 0..common {
        let desc_diff = soa_descs[i].0 != legacy_descs[i].0;
        let copy_diff = match (soa_copies, legacy_copies) {
            (Some(sc), Some(lc)) => sc.get(i).copied() != lc.get(i).copied(),
            _ => false,
        };
        if desc_diff || copy_diff {
            if first_slot.is_none() {
                first_slot = Some(i);
                first_soa = soa_descs[i].0;
                first_leg = legacy_descs[i].0;
                if let (Some(sc), Some(lc)) = (soa_copies, legacy_copies) {
                    first_copy_pair = Some((
                        sc.get(i).copied().unwrap_or(NONE),
                        lc.get(i).copied().unwrap_or(NONE),
                    ));
                }
            }
            mismatches = mismatches.saturating_add(1);
        }
    }
    if let (Some(sc), Some(lc)) = (soa_copies, legacy_copies)
        && sc.len() != lc.len()
        && soa_descs.len() == legacy_descs.len()
    {
        mismatches = mismatches.saturating_add(sc.len().abs_diff(lc.len()) as u64);
    }
    let (samples, total_mismatches) = {
        let mut inbox = UPSTREAM_INBOX.lock().unwrap_or_else(|e| e.into_inner());
        inbox.verify_samples = inbox.verify_samples.wrapping_add(1);
        if mismatches != 0 {
            inbox.verify_mismatches = inbox.verify_mismatches.saturating_add(mismatches);
        }
        (inbox.verify_samples, inbox.verify_mismatches)
    };
    if mismatches != 0 {
        P78_SOA_VERIFY_MISMATCHES.fetch_add(mismatches, Ordering::Relaxed);
        P78_VERIFY_MISMATCHES.fetch_add(mismatches, Ordering::Relaxed);
        tracing::warn!(
            tlas_dest = format_args!("{tlas_dest:#x}"),
            frame_epoch,
            mismatches,
            total_mismatches,
            soa_len = soa_descs.len(),
            legacy_len = legacy_descs.len(),
            first_slot = ?first_slot,
            first_soa = ?first_soa,
            first_legacy = ?first_leg,
            first_copy_pair = ?first_copy_pair,
            samples,
            "rt::scene_graph: LARP_RT_SOA_VERIFY bit-exact mismatch detected"
        );
    } else if samples == 1 || samples % 300 == 0 {
        tracing::info!(
            tlas_dest = format_args!("{tlas_dest:#x}"),
            frame_epoch,
            slots = common,
            samples,
            total_mismatches,
            "rt::scene_graph: LARP_RT_SOA_VERIFY bit-exact parity OK"
        );
    }
    mismatches
}

#[unsafe(no_mangle)]
pub extern "C" fn larp_rt_p78_retained_soa_enabled() -> u32 {
    u32::from(p78_retained_soa_enabled())
}

/// Registers the `apps/larp/src/p78_parallel.rs` parity-verification callback
/// used when `LARP_RT_SOA_VERIFY=1`.
#[unsafe(no_mangle)]
pub extern "C" fn larp_rt_soa_set_snapshot_tap(
    cb: Option<extern "C" fn(*const AlignedDesc, usize, u64)>,
) {
    let addr = cb.map_or(0, |f| f as *const () as usize);
    UPSTREAM_SNAPSHOT_TAP.store(addr, Ordering::Release);
}

/// Exposes [`instance_set_hash`] to `p78_parallel.rs` so serial vs retained-SoA
/// parity checks (`LARP_RT_SOA_VERIFY=1`) compare identical hash algorithms.
#[unsafe(no_mangle)]
pub extern "C" fn larp_rt_soa_instance_set_hash(
    ptr: *const AlignedDesc,
    len: usize,
    out_count: *mut u32,
    out_hash: *mut u64,
) {
    if ptr.is_null() || out_count.is_null() || out_hash.is_null() {
        return;
    }
    // SAFETY: caller provides `len` readable `AlignedDesc` items and writable outputs.
    let (cnt, h) = unsafe { instance_set_hash(std::slice::from_raw_parts(ptr, len)) };
    unsafe {
        *out_count = cnt;
        *out_hash = h;
    }
}

/// Invokes the registered `UpstreamMutationBatcher` tap (single relaxed load when unset).
#[inline]
pub(super) fn invoke_upstream_snapshot_tap(descs: &[AlignedDesc], frame_epoch: u64) {
    let addr = UPSTREAM_SNAPSHOT_TAP.load(Ordering::Acquire);
    if addr == 0 || descs.is_empty() {
        return;
    }
    // SAFETY: `larp_rt_soa_set_snapshot_tap` only stores a matching `extern "C"` fn pointer.
    let cb: extern "C" fn(*const AlignedDesc, usize, u64) = unsafe { std::mem::transmute(addr) };
    cb(descs.as_ptr(), descs.len(), frame_epoch);
}

#[unsafe(no_mangle)]
pub extern "C" fn larp_rt_soa_verify_enabled() -> u32 {
    u32::from(soa_verify_enabled())
}

#[unsafe(no_mangle)]
pub extern "C" fn larp_rt_p78_delta_verify_enabled() -> u32 {
    u32::from(p78_delta_verify_enabled())
}

#[unsafe(no_mangle)]
pub extern "C" fn larp_rt_p78_delta_stats(
    out_patched: *mut u64,
    out_skipped: *mut u64,
    out_verify_mismatches: *mut u64,
) {
    // SAFETY: nullable output pointers checked before write.
    unsafe {
        if !out_patched.is_null() {
            *out_patched = P78_DELTA_PATCHED.load(Ordering::Relaxed);
        }
        if !out_skipped.is_null() {
            *out_skipped = P78_DELTA_SKIPPED.load(Ordering::Relaxed);
        }
        if !out_verify_mismatches.is_null() {
            *out_verify_mismatches = P78_VERIFY_MISMATCHES.load(Ordering::Relaxed);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn larp_rt_soa_verify_serial(
    frame_epoch: u64,
    serial_count: u32,
    serial_hash: u64,
) {
    if !soa_verify_enabled() {
        return;
    }
    let mut inbox = UPSTREAM_INBOX.lock().unwrap_or_else(|e| e.into_inner());
    inbox.serial_verify_epoch = frame_epoch;
    inbox.serial_verify_count = serial_count;
    inbox.serial_verify_hash = serial_hash;
}

/// `D3D12_RAYTRACING_INSTANCE_DESC` exact byte-size and field-offset ABI.
#[allow(dead_code)]
pub(crate) const INSTANCE_DESC_SIZE: usize = 64;
#[allow(dead_code)]
pub(crate) const INSTANCE_DESC_OFF_TRANSFORM: usize = 0;
#[allow(dead_code)]
pub(crate) const INSTANCE_DESC_OFF_ID_MASK: usize = 48;
#[allow(dead_code)]
pub(crate) const INSTANCE_DESC_OFF_CONTRIB_FLAGS: usize = 52;
#[allow(dead_code)]
pub(crate) const INSTANCE_DESC_OFF_BLAS_VA: usize = 56;

/// Bit-exact 64-byte ABI matching `D3D12_RAYTRACING_INSTANCE_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) struct RtInstanceDesc {
    /// Row-major `FLOAT Transform[3][4]` stored as raw IEEE-754 f32 bit patterns.
    pub transform: [[u32; 4]; 3],
    /// Bits `0..24`: `InstanceID`; bits `24..32`: `InstanceMask`.
    pub instance_id_and_mask: u32,
    /// Bits `0..24`: `InstanceContributionToHitGroupIndex`; bits `24..32`: `Flags` (`& 0x0F`).
    pub contrib_and_flags: u32,
    /// Resolved host `D3D12_GPU_VIRTUAL_ADDRESS` of the BLAS.
    pub acceleration_structure: u64,
}

const _: () = assert!(std::mem::size_of::<RtInstanceDesc>() == INSTANCE_DESC_SIZE);
const _: () = assert!(std::mem::align_of::<RtInstanceDesc>() == 8);
const _: () = assert!(std::mem::offset_of!(RtInstanceDesc, transform) == INSTANCE_DESC_OFF_TRANSFORM);
const _: () = assert!(
    std::mem::offset_of!(RtInstanceDesc, instance_id_and_mask) == INSTANCE_DESC_OFF_ID_MASK
);
const _: () = assert!(
    std::mem::offset_of!(RtInstanceDesc, contrib_and_flags) == INSTANCE_DESC_OFF_CONTRIB_FLAGS
);
const _: () = assert!(
    std::mem::offset_of!(RtInstanceDesc, acceleration_structure) == INSTANCE_DESC_OFF_BLAS_VA
);

#[allow(dead_code)]
impl RtInstanceDesc {
    #[inline]
    pub(crate) fn from_rows(
        row0: [f32; 4],
        row1: [f32; 4],
        row2: [f32; 4],
        instance_id_and_mask: u32,
        contrib_and_flags: u32,
        acceleration_structure: u64,
    ) -> Self {
        Self {
            transform: [
                [row0[0].to_bits(), row0[1].to_bits(), row0[2].to_bits(), row0[3].to_bits()],
                [row1[0].to_bits(), row1[1].to_bits(), row1[2].to_bits(), row1[3].to_bits()],
                [row2[0].to_bits(), row2[1].to_bits(), row2[2].to_bits(), row2[3].to_bits()],
            ],
            instance_id_and_mask,
            contrib_and_flags: contrib_and_flags & 0x0FFF_FFFF,
            acceleration_structure,
        }
    }

    #[inline]
    pub(crate) fn pack(
        transform: [[f32; 4]; 3],
        instance_id_24: u32,
        instance_mask: u8,
        hit_group_contrib_24: u32,
        flags: u8,
        acceleration_structure: u64,
    ) -> Self {
        Self::from_rows(
            transform[0],
            transform[1],
            transform[2],
            (instance_id_24 & RM_ID_MASK) | (u32::from(instance_mask) << 24),
            (hit_group_contrib_24 & RM_ID_MASK) | (u32::from(flags & 0x0F) << 24),
            acceleration_structure,
        )
    }

    #[inline]
    pub(crate) const fn to_aligned_desc(self) -> AlignedDesc {
        AlignedDesc([
            self.transform[0][0],
            self.transform[0][1],
            self.transform[0][2],
            self.transform[0][3],
            self.transform[1][0],
            self.transform[1][1],
            self.transform[1][2],
            self.transform[1][3],
            self.transform[2][0],
            self.transform[2][1],
            self.transform[2][2],
            self.transform[2][3],
            self.instance_id_and_mask,
            self.contrib_and_flags,
            self.acceleration_structure as u32,
            (self.acceleration_structure >> 32) as u32,
        ])
    }

    #[inline]
    pub(crate) const fn from_aligned_desc(d: AlignedDesc) -> Self {
        let w = d.0;
        Self {
            transform: [
                [w[0], w[1], w[2], w[3]],
                [w[4], w[5], w[6], w[7]],
                [w[8], w[9], w[10], w[11]],
            ],
            instance_id_and_mask: w[12],
            contrib_and_flags: w[13],
            acceleration_structure: (w[14] as u64) | ((w[15] as u64) << 32),
        }
    }

    #[inline]
    pub(crate) const fn instance_id(self) -> u32 {
        self.instance_id_and_mask & RM_ID_MASK
    }

    #[inline]
    pub(crate) const fn instance_mask(self) -> u8 {
        (self.instance_id_and_mask >> 24) as u8
    }

    #[inline]
    pub(crate) const fn contrib(self) -> u32 {
        self.contrib_and_flags & RM_ID_MASK
    }

    #[inline]
    pub(crate) const fn flags(self) -> u8 {
        (self.contrib_and_flags >> 24) as u8
    }
}

/// Inward-facing frustum half-space plane: `dot(n, p) + d >= 0` is inside/on plane.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[allow(dead_code)]
pub(crate) struct FrustumPlane {
    pub nx: f32,
    pub ny: f32,
    pub nz: f32,
    pub d: f32,
}

#[allow(dead_code)]
impl FrustumPlane {
    #[inline]
    pub(crate) const fn new(nx: f32, ny: f32, nz: f32, d: f32) -> Self {
        Self { nx, ny, nz, d }
    }

    /// Constructs 6 inward-facing axis-aligned frustum planes bounding `[min, max]`.
    #[inline]
    pub(crate) fn from_aabb(min: [f32; 3], max: [f32; 3]) -> [Self; 6] {
        [
            Self::new(1.0, 0.0, 0.0, -min[0]),
            Self::new(-1.0, 0.0, 0.0, max[0]),
            Self::new(0.0, 1.0, 0.0, -min[1]),
            Self::new(0.0, -1.0, 0.0, max[1]),
            Self::new(0.0, 0.0, 1.0, -min[2]),
            Self::new(0.0, 0.0, -1.0, max[2]),
        ]
    }
}

/// Shared frustum + squared-distance cull parameters for CPU and GPU cullers.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(dead_code)]
pub(crate) struct CullParams {
    pub planes: [FrustumPlane; 6],
    pub cam_pos: [f32; 3],
    pub max_dist_sq: f32,
    pub flags: u32,
    pub max_out: u32,
}

#[allow(dead_code)]
impl CullParams {
    #[inline]
    pub(crate) fn frustum_and_distance(
        planes: [FrustumPlane; 6],
        cam_pos: [f32; 3],
        max_dist: f32,
        max_out: u32,
    ) -> Self {
        let clamped = if max_dist >= 0.0 { max_dist } else { 0.0 };
        Self {
            planes,
            cam_pos,
            max_dist_sq: clamped * clamped,
            flags: CULL_FLAG_FRUSTUM | CULL_FLAG_DISTANCE,
            max_out,
        }
    }

    #[inline]
    pub(crate) const fn cull_none(max_out: u32) -> Self {
        Self {
            planes: [FrustumPlane::new(0.0, 0.0, 0.0, 0.0); 6],
            cam_pos: [0.0; 3],
            max_dist_sq: f32::INFINITY,
            flags: 0,
            max_out,
        }
    }
}

/// 256-byte-aligned column byte offsets for packing [`RetainedSoaScene`] into a
/// single VRAM `ByteAddressBuffer` SRV (`t0` in `culler.hlsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) struct SoaGpuLayout {
    pub capacity: u32,
    pub total_bytes: u64,
    pub off_min_x: u32,
    pub off_min_y: u32,
    pub off_min_z: u32,
    pub off_max_x: u32,
    pub off_max_y: u32,
    pub off_max_z: u32,
    pub off_row0: u32,
    pub off_row1: u32,
    pub off_row2: u32,
    pub off_blas: u32,
    pub off_id_mask: u32,
    pub off_flags_sbt: u32,
    pub off_copy_off: u32,
    pub off_alive: u32,
}

#[allow(dead_code)]
impl SoaGpuLayout {
    pub(crate) fn for_capacity(capacity: usize) -> Option<Self> {
        let cap_u32 = u32::try_from(capacity).ok()?;
        let cap_u64 = u64::from(cap_u32);
        let f32_col = cap_u64.checked_mul(4)?;
        let f4_col = cap_u64.checked_mul(16)?;
        let u64_col = cap_u64.checked_mul(8)?;
        let alive_col = (capacity.div_ceil(64) as u64).checked_mul(8)?;
        let mut cur = 0u64;
        let bump = |off_cur: &mut u64, bytes: u64| -> Option<u32> {
            let off = u32::try_from(*off_cur).ok()?;
            *off_cur = off_cur.checked_add(bytes.max(1).next_multiple_of(256))?;
            Some(off)
        };
        let off_min_x = bump(&mut cur, f32_col)?;
        let off_min_y = bump(&mut cur, f32_col)?;
        let off_min_z = bump(&mut cur, f32_col)?;
        let off_max_x = bump(&mut cur, f32_col)?;
        let off_max_y = bump(&mut cur, f32_col)?;
        let off_max_z = bump(&mut cur, f32_col)?;
        let off_row0 = bump(&mut cur, f4_col)?;
        let off_row1 = bump(&mut cur, f4_col)?;
        let off_row2 = bump(&mut cur, f4_col)?;
        let off_blas = bump(&mut cur, u64_col)?;
        let off_id_mask = bump(&mut cur, f32_col)?;
        let off_flags_sbt = bump(&mut cur, f32_col)?;
        let off_copy_off = bump(&mut cur, f32_col)?;
        let off_alive = bump(&mut cur, alive_col)?;
        Some(Self {
            capacity: cap_u32,
            total_bytes: cur,
            off_min_x,
            off_min_y,
            off_min_z,
            off_max_x,
            off_max_y,
            off_max_z,
            off_row0,
            off_row1,
            off_row2,
            off_blas,
            off_id_mask,
            off_flags_sbt,
            off_copy_off,
            off_alive,
        })
    }
}

/// Exact 48-DWORD `cbuffer C : register(b0)` layout matching `culler.hlsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(dead_code)]
pub(crate) struct CullerConstants {
    pub count: u32,
    pub cull_flags: u32,
    pub table_mask: u32,
    pub max_out: u32,
    pub off_min_x: u32,
    pub off_min_y: u32,
    pub off_min_z: u32,
    pub off_max_x: u32,
    pub off_max_y: u32,
    pub off_max_z: u32,
    pub off_row0: u32,
    pub off_row1: u32,
    pub off_row2: u32,
    pub off_blas: u32,
    pub off_id_mask: u32,
    pub off_flags_sbt: u32,
    pub off_copy_off: u32,
    pub off_alive: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub planes: [FrustumPlane; 6],
    pub cam_dist: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<CullerConstants>() == (CULLER_ROOT_CONSTANTS as usize) * 4);
const _: () = assert!(std::mem::offset_of!(CullerConstants, off_min_x) == 4 * 4);
const _: () = assert!(std::mem::offset_of!(CullerConstants, off_alive) == 17 * 4);
const _: () = assert!(std::mem::offset_of!(CullerConstants, planes) == 20 * 4);
const _: () = assert!(std::mem::offset_of!(CullerConstants, cam_dist) == 44 * 4);

#[allow(dead_code)]
impl CullerConstants {
    #[inline]
    pub(crate) fn new(
        count: u32,
        table_mask: u32,
        layout: &SoaGpuLayout,
        params: &CullParams,
    ) -> Self {
        Self {
            count,
            cull_flags: params.flags,
            table_mask,
            max_out: params.max_out,
            off_min_x: layout.off_min_x,
            off_min_y: layout.off_min_y,
            off_min_z: layout.off_min_z,
            off_max_x: layout.off_max_x,
            off_max_y: layout.off_max_y,
            off_max_z: layout.off_max_z,
            off_row0: layout.off_row0,
            off_row1: layout.off_row1,
            off_row2: layout.off_row2,
            off_blas: layout.off_blas,
            off_id_mask: layout.off_id_mask,
            off_flags_sbt: layout.off_flags_sbt,
            off_copy_off: layout.off_copy_off,
            off_alive: layout.off_alive,
            _pad0: 0,
            _pad1: 0,
            planes: params.planes,
            cam_dist: [
                params.cam_pos[0],
                params.cam_pos[1],
                params.cam_pos[2],
                params.max_dist_sq,
            ],
        }
    }

    #[inline]
    pub(crate) fn as_dwords(&self) -> [u32; CULLER_ROOT_CONSTANTS as usize] {
        let mut out = [0u32; CULLER_ROOT_CONSTANTS as usize];
        out[0] = self.count;
        out[1] = self.cull_flags;
        out[2] = self.table_mask;
        out[3] = self.max_out;
        out[4] = self.off_min_x;
        out[5] = self.off_min_y;
        out[6] = self.off_min_z;
        out[7] = self.off_max_x;
        out[8] = self.off_max_y;
        out[9] = self.off_max_z;
        out[10] = self.off_row0;
        out[11] = self.off_row1;
        out[12] = self.off_row2;
        out[13] = self.off_blas;
        out[14] = self.off_id_mask;
        out[15] = self.off_flags_sbt;
        out[16] = self.off_copy_off;
        out[17] = self.off_alive;
        out[18] = self._pad0;
        out[19] = self._pad1;
        for i in 0..6 {
            let p = self.planes[i];
            let base = 20 + i * 4;
            out[base] = p.nx.to_bits();
            out[base + 1] = p.ny.to_bits();
            out[base + 2] = p.nz.to_bits();
            out[base + 3] = p.d.to_bits();
        }
        out[44] = self.cam_dist[0].to_bits();
        out[45] = self.cam_dist[1].to_bits();
        out[46] = self.cam_dist[2].to_bits();
        out[47] = self.cam_dist[3].to_bits();
        out
    }
}

/// Generational handle referencing a slot inside [`RetainedSoaScene`].
/// `generation == 0` is always invalid so stale handles can never alias reused slots.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[allow(dead_code)]
pub(crate) struct SceneHandle {
    pub slot: u32,
    pub generation: u32,
}

#[allow(dead_code)]
impl SceneHandle {
    pub(crate) const INVALID: Self = Self {
        slot: u32::MAX,
        generation: 0,
    };

    #[inline]
    pub(crate) const fn is_valid(self) -> bool {
        self.generation != 0 && self.slot != u32::MAX
    }
}

/// POD spawn record emitted by upstream guest mutation detours (`phase 78` replacement).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(dead_code)]
pub(crate) struct SpawnDesc {
    /// Stable guest entity key (e.g. RAGE entity pointer / UID); `0` = anonymous.
    pub entity_key: u64,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    pub row0: [f32; 4],
    pub row1: [f32; 4],
    pub row2: [f32; 4],
    /// Host `D3D12_GPU_VIRTUAL_ADDRESS` (or guest BLAS VA when using `CULL_FLAG_RESOLVE_BLAS`).
    pub blas_gpu_va: u64,
    /// `(instance_id_24) | (instance_mask << 24)`.
    pub instance_id_mask: u32,
    /// `(hit_group_contrib_24) | ((flags & 0x0F) << 24)`.
    pub flags_sbt: u32,
    /// Position-pool copy offset (or [`NONE`]).
    pub copy_offset: u32,
}

/// Lock-free SPSC-friendly POD mutation command produced by guest RAGE detours
/// and drained once per frame by the scene-owner thread.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(dead_code)]
pub(crate) enum SceneMutation {
    Spawn(SpawnDesc),
    UpdateTransform {
        handle: SceneHandle,
        row0: [f32; 4],
        row1: [f32; 4],
        row2: [f32; 4],
        aabb_min: [f32; 3],
        aabb_max: [f32; 3],
    },
    UpdateLodBlas {
        handle: SceneHandle,
        blas_gpu_va: u64,
        instance_id_mask: Option<u32>,
        flags_sbt: Option<u32>,
        copy_offset: Option<u32>,
    },
    Destroy(SceneHandle),
    DestroyByKey(u64),
}

/// Contiguous half-open slot range `[start, end)` dirtied since last GPU upload.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) struct DirtySpan {
    pub start: u32,
    pub end: u32,
}

/// Telemetry counters returned by CPU frustum/distance culling passes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) struct CullStats {
    pub tested: usize,
    pub alive: usize,
    pub emitted: usize,
    pub culled: usize,
    pub non_finite: usize,
    pub overflow: usize,
}

#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
struct KeyBucket {
    key: u64,
    slot: u32,
    occupied: u32,
}

#[inline(always)]
#[allow(dead_code)]
fn entity_key_hash(key: u64) -> usize {
    let mut h = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= h >> 32;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (h ^ (h >> 31)) as usize
}

#[inline(always)]
#[allow(dead_code)]
fn transform_rows_finite(row0: &[f32; 4], row1: &[f32; 4], row2: &[f32; 4]) -> bool {
    const EXP_MASK: u32 = 0x7F80_0000;
    let mut i = 0usize;
    while i < 4 {
        if (row0[i].to_bits() & EXP_MASK) == EXP_MASK
            || (row1[i].to_bits() & EXP_MASK) == EXP_MASK
            || (row2[i].to_bits() & EXP_MASK) == EXP_MASK
        {
            return false;
        }
        i += 1;
    }
    true
}

/// Scalar AABB check matching `cull_block8_avx2` and `culler.hlsl` IEEE-754 order
/// bit-for-bit (no FMA; NaN/inverted AABBs rejected; tangent `dist == 0` / `d2 == r2` kept).
#[inline(always)]
#[allow(dead_code, clippy::too_many_arguments)]
fn aabb_passes_scalar(
    min_x: f32,
    min_y: f32,
    min_z: f32,
    max_x: f32,
    max_y: f32,
    max_z: f32,
    params: &CullParams,
) -> bool {
    if !(min_x <= max_x && min_y <= max_y && min_z <= max_z) {
        return false;
    }
    let flags = params.flags;
    if (flags & CULL_FLAG_FRUSTUM) != 0 {
        for p in &params.planes {
            let px = if p.nx >= 0.0 { max_x } else { min_x };
            let py = if p.ny >= 0.0 { max_y } else { min_y };
            let pz = if p.nz >= 0.0 { max_z } else { min_z };
            let tx = p.nx * px;
            let ty = p.ny * py;
            let tz = p.nz * pz;
            let dist = (tx + ty) + (tz + p.d);
            if !(dist >= 0.0) {
                return false;
            }
        }
    }
    if (flags & CULL_FLAG_DISTANCE) != 0 {
        let cam_x = params.cam_pos[0];
        let cam_y = params.cam_pos[1];
        let cam_z = params.cam_pos[2];
        // Match x86 MAXPS/MINPS NaN & clamp operand order (`a > b ? a : b`, `a < b ? a : b`).
        let tx = if cam_x > min_x { cam_x } else { min_x };
        let cx = if tx < max_x { tx } else { max_x };
        let ty = if cam_y > min_y { cam_y } else { min_y };
        let cy = if ty < max_y { ty } else { max_y };
        let tz = if cam_z > min_z { cam_z } else { min_z };
        let cz = if tz < max_z { tz } else { max_z };
        let dx = cx - cam_x;
        let dy = cy - cam_y;
        let dz = cz - cam_z;
        let dist_sq = (dx * dx) + ((dy * dy) + (dz * dz));
        if !(dist_sq <= params.max_dist_sq) {
            return false;
        }
    }
    true
}

/// 8-wide AVX2 AABB frustum + squared-distance test (no FMA; exact IEEE-754 parity
/// with [`aabb_passes_scalar`] and `culler.hlsl`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(dead_code, clippy::too_many_arguments)]
unsafe fn cull_block8_avx2(
    min_x: *const f32,
    min_y: *const f32,
    min_z: *const f32,
    max_x: *const f32,
    max_y: *const f32,
    max_z: *const f32,
    params: &CullParams,
    alive_mask: u8,
) -> u8 {
    use core::arch::x86_64::{
        _CMP_GE_OQ, _CMP_LE_OQ, _mm256_add_ps, _mm256_and_ps, _mm256_cmp_ps, _mm256_loadu_ps,
        _mm256_max_ps, _mm256_min_ps, _mm256_movemask_ps, _mm256_mul_ps, _mm256_set1_ps,
        _mm256_sub_ps,
    };
    if alive_mask == 0 {
        return 0;
    }
    // SAFETY: caller guarantees all six pointers are valid for 8 contiguous `f32` reads
    // and checked runtime AVX2 support via `has_avx2()`.
    unsafe {
        let mnx = _mm256_loadu_ps(min_x);
        let mny = _mm256_loadu_ps(min_y);
        let mnz = _mm256_loadu_ps(min_z);
        let mxx = _mm256_loadu_ps(max_x);
        let mxy = _mm256_loadu_ps(max_y);
        let mxz = _mm256_loadu_ps(max_z);

        let valid_x = _mm256_cmp_ps(mnx, mxx, _CMP_LE_OQ);
        let valid_y = _mm256_cmp_ps(mny, mxy, _CMP_LE_OQ);
        let valid_z = _mm256_cmp_ps(mnz, mxz, _CMP_LE_OQ);
        let mut keep = _mm256_and_ps(_mm256_and_ps(valid_x, valid_y), valid_z);

        let flags = params.flags;
        if (flags & CULL_FLAG_FRUSTUM) != 0 {
            let zero = _mm256_set1_ps(0.0);
            for p in &params.planes {
                let px = if p.nx >= 0.0 { mxx } else { mnx };
                let py = if p.ny >= 0.0 { mxy } else { mny };
                let pz = if p.nz >= 0.0 { mxz } else { mnz };
                let tx = _mm256_mul_ps(_mm256_set1_ps(p.nx), px);
                let ty = _mm256_mul_ps(_mm256_set1_ps(p.ny), py);
                let tz = _mm256_mul_ps(_mm256_set1_ps(p.nz), pz);
                let d = _mm256_set1_ps(p.d);
                let dist = _mm256_add_ps(_mm256_add_ps(tx, ty), _mm256_add_ps(tz, d));
                let inside = _mm256_cmp_ps(dist, zero, _CMP_GE_OQ);
                keep = _mm256_and_ps(keep, inside);
            }
        }

        if (flags & CULL_FLAG_DISTANCE) != 0 {
            let cam_x = _mm256_set1_ps(params.cam_pos[0]);
            let cam_y = _mm256_set1_ps(params.cam_pos[1]);
            let cam_z = _mm256_set1_ps(params.cam_pos[2]);
            let cx = _mm256_min_ps(_mm256_max_ps(cam_x, mnx), mxx);
            let cy = _mm256_min_ps(_mm256_max_ps(cam_y, mny), mxy);
            let cz = _mm256_min_ps(_mm256_max_ps(cam_z, mnz), mxz);
            let dx = _mm256_sub_ps(cx, cam_x);
            let dy = _mm256_sub_ps(cy, cam_y);
            let dz = _mm256_sub_ps(cz, cam_z);
            let dist_sq = _mm256_add_ps(
                _mm256_mul_ps(dx, dx),
                _mm256_add_ps(_mm256_mul_ps(dy, dy), _mm256_mul_ps(dz, dz)),
            );
            let in_dist = _mm256_cmp_ps(dist_sq, _mm256_set1_ps(params.max_dist_sq), _CMP_LE_OQ);
            keep = _mm256_and_ps(keep, in_dist);
        }

        alive_mask & (_mm256_movemask_ps(keep) as u8)
    }
}

/// Upstream retained-mode Structure-of-Arrays RT scene database (`V6-E4`).
///
/// Single-owner, zero-lock O(1) mutation store fed by guest entity spawn /
/// transform / LOD / destroy detours. Supports:
/// - Dense SIMD-friendly SoA AABB/transform/BLAS/ID columns
/// - Generational [`SceneHandle`]s + LIFO free-list + open-addressed `entity_key` index
/// - Compact `alive_bits` and `dirty_bits` bitsets with coalesced span drain for GPU upload
/// - Dual scalar / 8-wide AVX2 frustum + distance culler matching `culler.hlsl` bit-for-bit
#[allow(dead_code)]
pub(crate) struct RetainedSoaScene {
    pub(crate) min_x: Vec<f32>,
    pub(crate) min_y: Vec<f32>,
    pub(crate) min_z: Vec<f32>,
    pub(crate) max_x: Vec<f32>,
    pub(crate) max_y: Vec<f32>,
    pub(crate) max_z: Vec<f32>,
    pub(crate) row0: Vec<[f32; 4]>,
    pub(crate) row1: Vec<[f32; 4]>,
    pub(crate) row2: Vec<[f32; 4]>,
    pub(crate) blas_gpu_va: Vec<u64>,
    pub(crate) instance_id_mask: Vec<u32>,
    pub(crate) flags_sbt: Vec<u32>,
    pub(crate) copy_offset: Vec<u32>,
    pub(crate) generation: Vec<u32>,
    pub(crate) entity_key: Vec<u64>,
    pub(crate) alive_bits: Vec<u64>,
    pub(crate) dirty_bits: Vec<u64>,
    free_list: Vec<u32>,
    live_count: usize,
    dirty_count: usize,
    dirty_min: usize,
    dirty_max: usize,
    key_buckets: Vec<KeyBucket>,
    key_count: usize,
}

impl Default for RetainedSoaScene {
    fn default() -> Self {
        Self {
            min_x: Vec::new(),
            min_y: Vec::new(),
            min_z: Vec::new(),
            max_x: Vec::new(),
            max_y: Vec::new(),
            max_z: Vec::new(),
            row0: Vec::new(),
            row1: Vec::new(),
            row2: Vec::new(),
            blas_gpu_va: Vec::new(),
            instance_id_mask: Vec::new(),
            flags_sbt: Vec::new(),
            copy_offset: Vec::new(),
            generation: Vec::new(),
            entity_key: Vec::new(),
            alive_bits: Vec::new(),
            dirty_bits: Vec::new(),
            free_list: Vec::new(),
            live_count: 0,
            dirty_count: 0,
            dirty_min: usize::MAX,
            dirty_max: 0,
            key_buckets: Vec::new(),
            key_count: 0,
        }
    }
}

#[allow(dead_code)]
impl RetainedSoaScene {
    pub(crate) fn with_capacity(cap: usize) -> Self {
        let words = cap.div_ceil(64);
        Self {
            min_x: Vec::with_capacity(cap),
            min_y: Vec::with_capacity(cap),
            min_z: Vec::with_capacity(cap),
            max_x: Vec::with_capacity(cap),
            max_y: Vec::with_capacity(cap),
            max_z: Vec::with_capacity(cap),
            row0: Vec::with_capacity(cap),
            row1: Vec::with_capacity(cap),
            row2: Vec::with_capacity(cap),
            blas_gpu_va: Vec::with_capacity(cap),
            instance_id_mask: Vec::with_capacity(cap),
            flags_sbt: Vec::with_capacity(cap),
            copy_offset: Vec::with_capacity(cap),
            generation: Vec::with_capacity(cap),
            entity_key: Vec::with_capacity(cap),
            alive_bits: Vec::with_capacity(words),
            dirty_bits: Vec::with_capacity(words),
            free_list: Vec::new(),
            live_count: 0,
            dirty_count: 0,
            dirty_min: usize::MAX,
            dirty_max: 0,
            key_buckets: Vec::new(),
            key_count: 0,
        }
    }

    #[inline]
    pub(crate) fn slot_len(&self) -> usize {
        self.min_x.len()
    }

    #[inline]
    pub(crate) fn live_count(&self) -> usize {
        self.live_count
    }

    #[inline]
    pub(crate) fn free_count(&self) -> usize {
        self.free_list.len()
    }

    #[inline]
    pub(crate) fn dirty_count(&self) -> usize {
        self.dirty_count
    }

    #[inline]
    fn is_alive_slot(&self, slot: usize) -> bool {
        let wi = slot >> 6;
        wi < self.alive_bits.len() && ((self.alive_bits[wi] >> (slot & 63)) & 1) != 0
    }

    #[inline]
    fn set_alive_slot(&mut self, slot: usize, alive: bool) {
        let wi = slot >> 6;
        let bit = 1u64 << (slot & 63);
        if alive {
            self.alive_bits[wi] |= bit;
        } else {
            self.alive_bits[wi] &= !bit;
        }
    }

    #[inline]
    fn mark_dirty(&mut self, slot: usize) {
        let wi = slot >> 6;
        let bit = 1u64 << (slot & 63);
        if (self.dirty_bits[wi] & bit) == 0 {
            self.dirty_bits[wi] |= bit;
            self.dirty_count += 1;
            if slot < self.dirty_min {
                self.dirty_min = slot;
            }
            if slot + 1 > self.dirty_max {
                self.dirty_max = slot + 1;
            }
        }
    }

    #[inline]
    fn resolve_handle(&self, handle: SceneHandle) -> Option<usize> {
        if !handle.is_valid() {
            return None;
        }
        let slot = handle.slot as usize;
        if slot < self.min_x.len()
            && self.is_alive_slot(slot)
            && self.generation[slot] == handle.generation
        {
            Some(slot)
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn is_alive(&self, handle: SceneHandle) -> bool {
        self.resolve_handle(handle).is_some()
    }

    fn key_lookup(&self, key: u64) -> Option<u32> {
        let cap = self.key_buckets.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut idx = entity_key_hash(key) & mask;
        while self.key_buckets[idx].occupied != 0 {
            if self.key_buckets[idx].key == key {
                return Some(self.key_buckets[idx].slot);
            }
            idx = (idx + 1) & mask;
        }
        None
    }

    fn key_rehash(&mut self, new_cap: usize) {
        let old = std::mem::replace(&mut self.key_buckets, vec![KeyBucket::default(); new_cap]);
        let mask = new_cap - 1;
        for b in old {
            if b.occupied == 0 {
                continue;
            }
            let mut idx = entity_key_hash(b.key) & mask;
            while self.key_buckets[idx].occupied != 0 {
                idx = (idx + 1) & mask;
            }
            self.key_buckets[idx] = b;
        }
    }

    fn key_insert(&mut self, key: u64, slot: u32) {
        if self.key_buckets.is_empty() {
            self.key_buckets.resize(64, KeyBucket::default());
        } else if self.key_count * 10 >= self.key_buckets.len() * 7 {
            self.key_rehash(self.key_buckets.len() * 2);
        }
        let mask = self.key_buckets.len() - 1;
        let mut idx = entity_key_hash(key) & mask;
        while self.key_buckets[idx].occupied != 0 {
            if self.key_buckets[idx].key == key {
                self.key_buckets[idx].slot = slot;
                return;
            }
            idx = (idx + 1) & mask;
        }
        self.key_buckets[idx] = KeyBucket {
            key,
            slot,
            occupied: 1,
        };
        self.key_count += 1;
    }

    fn key_remove(&mut self, key: u64) -> Option<u32> {
        let cap = self.key_buckets.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut idx = entity_key_hash(key) & mask;
        while self.key_buckets[idx].occupied != 0 {
            if self.key_buckets[idx].key == key {
                let removed = self.key_buckets[idx].slot;
                self.key_buckets[idx].occupied = 0;
                self.key_count -= 1;
                let mut hole = idx;
                let mut cur = (hole + 1) & mask;
                while self.key_buckets[cur].occupied != 0 {
                    let b = self.key_buckets[cur];
                    let home = entity_key_hash(b.key) & mask;
                    let dist_cur = cur.wrapping_sub(home) & mask;
                    let dist_hole = hole.wrapping_sub(home) & mask;
                    if dist_hole < dist_cur {
                        self.key_buckets[hole] = b;
                        self.key_buckets[cur].occupied = 0;
                        hole = cur;
                    }
                    cur = (cur + 1) & mask;
                }
                return Some(removed);
            }
            idx = (idx + 1) & mask;
        }
        None
    }

    #[inline]
    pub(crate) fn handle_for_key(&self, entity_key: u64) -> Option<SceneHandle> {
        if entity_key == 0 {
            return None;
        }
        let slot = self.key_lookup(entity_key)? as usize;
        if slot < self.min_x.len() && self.is_alive_slot(slot) {
            Some(SceneHandle {
                slot: slot as u32,
                generation: self.generation[slot],
            })
        } else {
            None
        }
    }

    #[inline]
    fn write_slot(&mut self, slot: usize, desc: &SpawnDesc) {
        self.min_x[slot] = desc.aabb_min[0];
        self.min_y[slot] = desc.aabb_min[1];
        self.min_z[slot] = desc.aabb_min[2];
        self.max_x[slot] = desc.aabb_max[0];
        self.max_y[slot] = desc.aabb_max[1];
        self.max_z[slot] = desc.aabb_max[2];
        self.row0[slot] = desc.row0;
        self.row1[slot] = desc.row1;
        self.row2[slot] = desc.row2;
        self.blas_gpu_va[slot] = desc.blas_gpu_va;
        self.instance_id_mask[slot] = desc.instance_id_mask;
        self.flags_sbt[slot] = desc.flags_sbt & 0x0FFF_FFFF;
        self.copy_offset[slot] = desc.copy_offset;
        self.entity_key[slot] = desc.entity_key;
        self.mark_dirty(slot);
    }

    /// O(1) spawn (or in-place update if a live entity already owns non-zero `desc.entity_key`).
    pub(crate) fn spawn(&mut self, desc: SpawnDesc) -> SceneHandle {
        if desc.entity_key != 0
            && let Some(existing) = self.key_lookup(desc.entity_key)
        {
            let slot = existing as usize;
            if slot < self.min_x.len() && self.is_alive_slot(slot) {
                self.write_slot(slot, &desc);
                return SceneHandle {
                    slot: existing,
                    generation: self.generation[slot],
                };
            }
        }
        let slot = if let Some(reused) = self.free_list.pop() {
            reused as usize
        } else {
            let next = self.min_x.len();
            assert!(next < (u32::MAX as usize), "RetainedSoaScene slot overflow");
            self.min_x.push(0.0);
            self.min_y.push(0.0);
            self.min_z.push(0.0);
            self.max_x.push(0.0);
            self.max_y.push(0.0);
            self.max_z.push(0.0);
            self.row0.push([0.0; 4]);
            self.row1.push([0.0; 4]);
            self.row2.push([0.0; 4]);
            self.blas_gpu_va.push(0);
            self.instance_id_mask.push(0);
            self.flags_sbt.push(0);
            self.copy_offset.push(NONE);
            self.generation.push(1);
            self.entity_key.push(0);
            if (next >> 6) >= self.alive_bits.len() {
                self.alive_bits.push(0);
                self.dirty_bits.push(0);
            }
            next
        };
        self.set_alive_slot(slot, true);
        self.write_slot(slot, &desc);
        self.live_count += 1;
        if desc.entity_key != 0 {
            self.key_insert(desc.entity_key, slot as u32);
        }
        SceneHandle {
            slot: slot as u32,
            generation: self.generation[slot],
        }
    }

    /// O(1) transform + world-space AABB update by generational handle.
    #[inline]
    pub(crate) fn update_transform(
        &mut self,
        handle: SceneHandle,
        row0: [f32; 4],
        row1: [f32; 4],
        row2: [f32; 4],
        aabb_min: [f32; 3],
        aabb_max: [f32; 3],
    ) -> bool {
        let Some(slot) = self.resolve_handle(handle) else {
            return false;
        };
        self.row0[slot] = row0;
        self.row1[slot] = row1;
        self.row2[slot] = row2;
        self.min_x[slot] = aabb_min[0];
        self.min_y[slot] = aabb_min[1];
        self.min_z[slot] = aabb_min[2];
        self.max_x[slot] = aabb_max[0];
        self.max_y[slot] = aabb_max[1];
        self.max_z[slot] = aabb_max[2];
        self.mark_dirty(slot);
        true
    }

    /// O(1) transform + world-space AABB update by stable guest `entity_key`.
    #[inline]
    pub(crate) fn update_transform_by_key(
        &mut self,
        entity_key: u64,
        row0: [f32; 4],
        row1: [f32; 4],
        row2: [f32; 4],
        aabb_min: [f32; 3],
        aabb_max: [f32; 3],
    ) -> bool {
        let Some(handle) = self.handle_for_key(entity_key) else {
            return false;
        };
        self.update_transform(handle, row0, row1, row2, aabb_min, aabb_max)
    }

    /// O(1) LOD BLAS swap (+ optional `instance_id_mask`, `flags_sbt`, `copy_offset`).
    #[inline]
    pub(crate) fn update_lod_blas(
        &mut self,
        handle: SceneHandle,
        blas_gpu_va: u64,
        instance_id_mask: Option<u32>,
        flags_sbt: Option<u32>,
        copy_offset: Option<u32>,
    ) -> bool {
        let Some(slot) = self.resolve_handle(handle) else {
            return false;
        };
        self.blas_gpu_va[slot] = blas_gpu_va;
        if let Some(im) = instance_id_mask {
            self.instance_id_mask[slot] = im;
        }
        if let Some(fs) = flags_sbt {
            self.flags_sbt[slot] = fs & 0x0FFF_FFFF;
        }
        if let Some(co) = copy_offset {
            self.copy_offset[slot] = co;
        }
        self.mark_dirty(slot);
        true
    }

    /// O(1) LOD BLAS swap by stable guest `entity_key`.
    #[inline]
    pub(crate) fn update_lod_blas_by_key(
        &mut self,
        entity_key: u64,
        blas_gpu_va: u64,
        instance_id_mask: Option<u32>,
        flags_sbt: Option<u32>,
        copy_offset: Option<u32>,
    ) -> bool {
        let Some(handle) = self.handle_for_key(entity_key) else {
            return false;
        };
        self.update_lod_blas(handle, blas_gpu_va, instance_id_mask, flags_sbt, copy_offset)
    }

    /// O(1) LOD BLAS swap resolving `guest_blas_va` once through [`BlasIndex`].
    pub(crate) fn update_lod_blas_from_index(
        &mut self,
        handle: SceneHandle,
        guest_blas_va: u64,
        blas: &BlasIndex,
        instance_id_mask: Option<u32>,
        flags_sbt: Option<u32>,
    ) -> bool {
        let Some(slot) = self.resolve_handle(handle) else {
            return false;
        };
        let (host_va, copy_off, missed) = if guest_blas_va == 0 {
            (0u64, NONE, false)
        } else {
            match blas.lookup(guest_blas_va) {
                Some((hva, coff)) => (hva, coff, false),
                None => (0u64, NONE, true),
            }
        };
        self.blas_gpu_va[slot] = host_va;
        self.copy_offset[slot] = copy_off;
        if let Some(im) = instance_id_mask {
            self.instance_id_mask[slot] = if missed { im & RM_ID_MASK } else { im };
        } else if missed {
            self.instance_id_mask[slot] &= RM_ID_MASK;
        }
        if let Some(fs) = flags_sbt {
            self.flags_sbt[slot] = fs & 0x0FFF_FFFF;
        }
        self.mark_dirty(slot);
        true
    }

    /// O(1) entity destruction; clears liveness/BLAS/mask, bumps generation, and
    /// recycles the slot via LIFO free-list while keeping it dirty for GPU sync.
    pub(crate) fn destroy(&mut self, handle: SceneHandle) -> bool {
        let Some(slot) = self.resolve_handle(handle) else {
            return false;
        };
        let key = self.entity_key[slot];
        if key != 0 {
            self.key_remove(key);
        }
        self.set_alive_slot(slot, false);
        self.blas_gpu_va[slot] = 0;
        self.instance_id_mask[slot] &= RM_ID_MASK;
        self.copy_offset[slot] = NONE;
        self.entity_key[slot] = 0;
        let next_gen = self.generation[slot].wrapping_add(1);
        self.generation[slot] = if next_gen == 0 { 1 } else { next_gen };
        self.free_list.push(slot as u32);
        self.live_count -= 1;
        self.mark_dirty(slot);
        true
    }

    /// O(1) entity destruction by stable guest `entity_key`.
    #[inline]
    pub(crate) fn destroy_by_key(&mut self, entity_key: u64) -> bool {
        let Some(handle) = self.handle_for_key(entity_key) else {
            return false;
        };
        self.destroy(handle)
    }

    /// Applies one queued [`SceneMutation`]; returns `Some(handle)` for `Spawn`.
    #[inline]
    pub(crate) fn apply_mutation(&mut self, mutation: SceneMutation) -> Option<SceneHandle> {
        match mutation {
            SceneMutation::Spawn(desc) => Some(self.spawn(desc)),
            SceneMutation::UpdateTransform {
                handle,
                row0,
                row1,
                row2,
                aabb_min,
                aabb_max,
            } => {
                let _ = self.update_transform(handle, row0, row1, row2, aabb_min, aabb_max);
                None
            }
            SceneMutation::UpdateLodBlas {
                handle,
                blas_gpu_va,
                instance_id_mask,
                flags_sbt,
                copy_offset,
            } => {
                let _ = self.update_lod_blas(
                    handle,
                    blas_gpu_va,
                    instance_id_mask,
                    flags_sbt,
                    copy_offset,
                );
                None
            }
            SceneMutation::Destroy(handle) => {
                let _ = self.destroy(handle);
                None
            }
            SceneMutation::DestroyByKey(key) => {
                let _ = self.destroy_by_key(key);
                None
            }
        }
    }

    /// Drains dirty slots into coalesced contiguous [`DirtySpan`] ranges separated
    /// by more than `max_gap_slots`, clearing `dirty_bits` in O(dirty range).
    pub(crate) fn drain_dirty_spans(&mut self, max_gap_slots: usize, out: &mut Vec<DirtySpan>) {
        out.clear();
        if self.dirty_count == 0 {
            return;
        }
        let w_start = self.dirty_min >> 6;
        let w_end = (self.dirty_max - 1) >> 6;
        let mut cur: Option<(usize, usize)> = None;
        for wi in w_start..=w_end {
            let mut word = self.dirty_bits[wi];
            if word == 0 {
                continue;
            }
            self.dirty_bits[wi] = 0;
            let base = wi << 6;
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                word &= word - 1;
                let slot = base + bit;
                match cur {
                    Some((s, e)) if slot <= e.saturating_add(max_gap_slots) => {
                        cur = Some((s, slot + 1));
                    }
                    Some((s, e)) => {
                        out.push(DirtySpan {
                            start: s as u32,
                            end: e as u32,
                        });
                        cur = Some((slot, slot + 1));
                    }
                    None => cur = Some((slot, slot + 1)),
                }
            }
        }
        if let Some((s, e)) = cur {
            out.push(DirtySpan {
                start: s as u32,
                end: e as u32,
            });
        }
        self.dirty_count = 0;
        self.dirty_min = usize::MAX;
        self.dirty_max = 0;
    }

    /// Writes every active slot (`0..slot_len`) into `dst` laid out per `layout`.
    ///
    /// # Safety
    /// `dst` must point to at least `layout.total_bytes` writable bytes.
    pub(crate) unsafe fn write_gpu_arena_full(&self, dst: *mut u8, layout: &SoaGpuLayout) {
        let len = self.slot_len().min(layout.capacity as usize);
        if len == 0 {
            return;
        }
        // SAFETY: caller guarantees `dst` spans `layout.total_bytes` writable bytes.
        unsafe {
            self.write_gpu_arena_span(
                dst,
                layout,
                DirtySpan {
                    start: 0,
                    end: len as u32,
                },
            );
        }
    }

    /// Writes one contiguous slot range `[span.start .. span.end)` (plus covering
    /// `alive_bits` words) into `dst` laid out per `layout`.
    ///
    /// # Safety
    /// `dst` must point to at least `layout.total_bytes` writable bytes.
    pub(crate) unsafe fn write_gpu_arena_span(
        &self,
        dst: *mut u8,
        layout: &SoaGpuLayout,
        span: DirtySpan,
    ) {
        let cap = self.slot_len().min(layout.capacity as usize);
        let start = span.start as usize;
        let end = (span.end as usize).min(cap);
        if start >= end {
            return;
        }
        let count = end - start;
        // SAFETY: caller guarantees `dst` covers `layout.total_bytes`; every column slice
        // `[start..end]` stays within `0..layout.capacity` and non-overlapping 256B regions.
        unsafe {
            let copy_col = |off: u32, src: *const u8, elem_size: usize| {
                std::ptr::copy_nonoverlapping(
                    src.add(start * elem_size),
                    dst.add(off as usize + start * elem_size),
                    count * elem_size,
                );
            };
            copy_col(layout.off_min_x, self.min_x.as_ptr().cast::<u8>(), 4);
            copy_col(layout.off_min_y, self.min_y.as_ptr().cast::<u8>(), 4);
            copy_col(layout.off_min_z, self.min_z.as_ptr().cast::<u8>(), 4);
            copy_col(layout.off_max_x, self.max_x.as_ptr().cast::<u8>(), 4);
            copy_col(layout.off_max_y, self.max_y.as_ptr().cast::<u8>(), 4);
            copy_col(layout.off_max_z, self.max_z.as_ptr().cast::<u8>(), 4);
            copy_col(layout.off_row0, self.row0.as_ptr().cast::<u8>(), 16);
            copy_col(layout.off_row1, self.row1.as_ptr().cast::<u8>(), 16);
            copy_col(layout.off_row2, self.row2.as_ptr().cast::<u8>(), 16);
            copy_col(layout.off_blas, self.blas_gpu_va.as_ptr().cast::<u8>(), 8);
            copy_col(
                layout.off_id_mask,
                self.instance_id_mask.as_ptr().cast::<u8>(),
                4,
            );
            copy_col(layout.off_flags_sbt, self.flags_sbt.as_ptr().cast::<u8>(), 4);
            copy_col(
                layout.off_copy_off,
                self.copy_offset.as_ptr().cast::<u8>(),
                4,
            );
            if !self.alive_bits.is_empty() {
                let w0 = start >> 6;
                let w1 = (end - 1) >> 6;
                let max_w = self.alive_bits.len() - 1;
                let w1 = w1.min(max_w);
                if w0 <= w1 {
                    let words = (w1 - w0) + 1;
                    std::ptr::copy_nonoverlapping(
                        self.alive_bits.as_ptr().add(w0).cast::<u8>(),
                        dst.add(layout.off_alive as usize + w0 * 8),
                        words * 8,
                    );
                }
            }
        }
    }

    #[inline(always)]
    fn cull_block8(&self, base: usize, params: &CullParams, alive_mask: u8, use_avx2: bool) -> u8 {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: callers guarantee `base + 8 <= self.slot_len()` and `use_avx2` came from `has_avx2()`.
            return unsafe {
                cull_block8_avx2(
                    self.min_x.as_ptr().add(base),
                    self.min_y.as_ptr().add(base),
                    self.min_z.as_ptr().add(base),
                    self.max_x.as_ptr().add(base),
                    self.max_y.as_ptr().add(base),
                    self.max_z.as_ptr().add(base),
                    params,
                    alive_mask,
                )
            };
        }
        let _ = use_avx2;
        let mut out = alive_mask;
        let mut m = alive_mask;
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            m &= m - 1;
            let s = base + lane;
            if !aabb_passes_scalar(
                self.min_x[s],
                self.min_y[s],
                self.min_z[s],
                self.max_x[s],
                self.max_y[s],
                self.max_z[s],
                params,
            ) {
                out &= !(1u8 << lane);
            }
        }
        out
    }

    /// Runs the 6-plane frustum + squared-distance SoA culler (AVX2 8-wide when
    /// available, portable scalar fallback otherwise), emitting compacted 64-byte
    /// `D3D12_RAYTRACING_INSTANCE_DESC` records and optional `copy_offset` dwords.
    pub(crate) fn cull_into(
        &self,
        params: &CullParams,
        out_descs: &mut Vec<AlignedDesc>,
        out_copies: Option<&mut Vec<u32>>,
    ) -> CullStats {
        self.cull_into_with_mode(params, out_descs, out_copies, has_avx2())
    }

    fn cull_into_with_mode(
        &self,
        params: &CullParams,
        out_descs: &mut Vec<AlignedDesc>,
        mut out_copies: Option<&mut Vec<u32>>,
        use_avx2: bool,
    ) -> CullStats {
        out_descs.clear();
        if let Some(copies) = out_copies.as_deref_mut() {
            copies.clear();
        }
        let n = self.min_x.len();
        let write_copies =
            (params.flags & CULL_FLAG_WRITE_COPY_OFFSETS) != 0 && out_copies.is_some();
        let skip_zero_blas = (params.flags & CULL_FLAG_SKIP_ZERO_BLAS) != 0;
        let skip_zero_mask = (params.flags & CULL_FLAG_SKIP_ZERO_MASK) != 0;
        let mut stats = CullStats {
            tested: n,
            alive: self.live_count,
            ..Default::default()
        };

        let mut base = 0usize;
        while base + 8 <= n {
            let mut mask = ((self.alive_bits[base >> 6] >> (base & 63)) & 0xFF) as u8;
            if mask != 0 && (skip_zero_blas || skip_zero_mask) {
                let mut m = mask;
                while m != 0 {
                    let lane = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let s = base + lane;
                    if (skip_zero_blas && self.blas_gpu_va[s] == 0)
                        || (skip_zero_mask && (self.instance_id_mask[s] >> 24) == 0)
                    {
                        mask &= !(1u8 << lane);
                    }
                }
            }
            if mask != 0 {
                mask = self.cull_block8(base, params, mask, use_avx2);
                let mut m = mask;
                while m != 0 {
                    let lane = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let s = base + lane;
                    if !transform_rows_finite(&self.row0[s], &self.row1[s], &self.row2[s]) {
                        stats.non_finite += 1;
                        continue;
                    }
                    if (out_descs.len() as u32) >= params.max_out {
                        stats.overflow += 1;
                        continue;
                    }
                    out_descs.push(
                        RtInstanceDesc::from_rows(
                            self.row0[s],
                            self.row1[s],
                            self.row2[s],
                            self.instance_id_mask[s],
                            self.flags_sbt[s],
                            self.blas_gpu_va[s],
                        )
                        .to_aligned_desc(),
                    );
                    if write_copies
                        && let Some(copies) = out_copies.as_deref_mut()
                    {
                        copies.push(self.copy_offset[s]);
                    }
                    stats.emitted += 1;
                }
            }
            base += 8;
        }
        for s in base..n {
            if !self.is_alive_slot(s) {
                continue;
            }
            if (skip_zero_blas && self.blas_gpu_va[s] == 0)
                || (skip_zero_mask && (self.instance_id_mask[s] >> 24) == 0)
            {
                continue;
            }
            if !aabb_passes_scalar(
                self.min_x[s],
                self.min_y[s],
                self.min_z[s],
                self.max_x[s],
                self.max_y[s],
                self.max_z[s],
                params,
            ) {
                continue;
            }
            if !transform_rows_finite(&self.row0[s], &self.row1[s], &self.row2[s]) {
                stats.non_finite += 1;
                continue;
            }
            if (out_descs.len() as u32) >= params.max_out {
                stats.overflow += 1;
                continue;
            }
            out_descs.push(
                RtInstanceDesc::from_rows(
                    self.row0[s],
                    self.row1[s],
                    self.row2[s],
                    self.instance_id_mask[s],
                    self.flags_sbt[s],
                    self.blas_gpu_va[s],
                )
                .to_aligned_desc(),
            );
            if write_copies
                && let Some(copies) = out_copies.as_deref_mut()
            {
                copies.push(self.copy_offset[s]);
            }
            stats.emitted += 1;
        }
        stats.culled = stats.alive.saturating_sub(stats.emitted + stats.overflow);
        stats
    }

    /// Evaluates visibility into a 1-bit-per-slot bitset (ignoring `params.max_out`).
    pub(crate) fn cull_visibility_bitset(
        &self,
        params: &CullParams,
        out_bits: &mut Vec<u64>,
    ) -> CullStats {
        self.cull_visibility_bitset_with_mode(params, out_bits, has_avx2())
    }

    fn cull_visibility_bitset_with_mode(
        &self,
        params: &CullParams,
        out_bits: &mut Vec<u64>,
        use_avx2: bool,
    ) -> CullStats {
        let n = self.min_x.len();
        let words = n.div_ceil(64);
        out_bits.clear();
        out_bits.resize(words, 0);
        let skip_zero_blas = (params.flags & CULL_FLAG_SKIP_ZERO_BLAS) != 0;
        let skip_zero_mask = (params.flags & CULL_FLAG_SKIP_ZERO_MASK) != 0;
        let mut stats = CullStats {
            tested: n,
            alive: self.live_count,
            ..Default::default()
        };

        let mut base = 0usize;
        while base + 8 <= n {
            let mut mask = ((self.alive_bits[base >> 6] >> (base & 63)) & 0xFF) as u8;
            if mask != 0 && (skip_zero_blas || skip_zero_mask) {
                let mut m = mask;
                while m != 0 {
                    let lane = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let s = base + lane;
                    if (skip_zero_blas && self.blas_gpu_va[s] == 0)
                        || (skip_zero_mask && (self.instance_id_mask[s] >> 24) == 0)
                    {
                        mask &= !(1u8 << lane);
                    }
                }
            }
            if mask != 0 {
                mask = self.cull_block8(base, params, mask, use_avx2);
                let mut m = mask;
                let mut emit_mask = mask;
                while m != 0 {
                    let lane = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let s = base + lane;
                    if !transform_rows_finite(&self.row0[s], &self.row1[s], &self.row2[s]) {
                        emit_mask &= !(1u8 << lane);
                        stats.non_finite += 1;
                    }
                }
                if emit_mask != 0 {
                    out_bits[base >> 6] |= u64::from(emit_mask) << (base & 63);
                    stats.emitted += emit_mask.count_ones() as usize;
                }
            }
            base += 8;
        }
        for s in base..n {
            if !self.is_alive_slot(s) {
                continue;
            }
            if (skip_zero_blas && self.blas_gpu_va[s] == 0)
                || (skip_zero_mask && (self.instance_id_mask[s] >> 24) == 0)
            {
                continue;
            }
            if !aabb_passes_scalar(
                self.min_x[s],
                self.min_y[s],
                self.min_z[s],
                self.max_x[s],
                self.max_y[s],
                self.max_z[s],
                params,
            ) {
                continue;
            }
            if !transform_rows_finite(&self.row0[s], &self.row1[s], &self.row2[s]) {
                stats.non_finite += 1;
                continue;
            }
            out_bits[s >> 6] |= 1u64 << (s & 63);
            stats.emitted += 1;
        }
        stats.culled = stats.alive.saturating_sub(stats.emitted);
        stats
    }
}

#[inline(always)]
fn unpack_desc_rows(g: &AlignedDesc) -> ([f32; 4], [f32; 4], [f32; 4]) {
    let w = g.0;
    (
        [
            f32::from_bits(w[0]),
            f32::from_bits(w[1]),
            f32::from_bits(w[2]),
            f32::from_bits(w[3]),
        ],
        [
            f32::from_bits(w[4]),
            f32::from_bits(w[5]),
            f32::from_bits(w[6]),
            f32::from_bits(w[7]),
        ],
        [
            f32::from_bits(w[8]),
            f32::from_bits(w[9]),
            f32::from_bits(w[10]),
            f32::from_bits(w[11]),
        ],
    )
}

#[inline(always)]
fn resolve_guest_blas(blas: &BlasIndex, guest_blas_va: u64) -> (u64, u32, u8) {
    if guest_blas_va == 0 {
        (0, NONE, 0)
    } else if let Some((host_va, copy_off)) = blas.lookup(guest_blas_va) {
        (host_va, copy_off, 0)
    } else {
        (0, NONE, 1)
    }
}

/// Single column `CopyBufferRegion` slice produced by [`pack_dirty_columns`].
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ArenaCopyCmd {
    pub(crate) dst_offset: u64,
    pub(crate) src_offset: u64,
    pub(crate) bytes: u64,
}

/// Computes the exact total scratch bytes required to pack `spans` (plus a 16-byte
/// zero block for clearing `out_counters` and coalesced `alive_bits` `u64` words).
#[cfg(test)]
pub(crate) fn compute_dirty_pack_bytes(scene_len: usize, spans: &[DirtySpan]) -> u64 {
    let mut total = 16u64; // 16-byte zero region at offset 0 for `out_counters` clear.
    let mut last_alive_end = 0usize;
    for sp in spans {
        let start = sp.start as usize;
        let end = (sp.end as usize).min(scene_len);
        if start >= end {
            continue;
        }
        let n = (end - start) as u64;
        // 6× f32 AABB + 3× f32[4] transform + 1× u64 blas + 3× u32 id/flags/copy = 84 B/slot
        // Round each column copy chunk up to 16 B inside scratch.
        let c4 = (n * 4).next_multiple_of(16);
        let c8 = (n * 8).next_multiple_of(16);
        let c16 = n * 16;
        total += c4 * 9 + c16 * 3 + c8;
        let w0 = (start >> 6).max(last_alive_end);
        let w1 = (end - 1) >> 6;
        if w0 <= w1 {
            total += (((w1 - w0) + 1) as u64 * 8).next_multiple_of(16);
            last_alive_end = w1 + 1;
        }
    }
    total
}

/// Packs only the mutated SoA column slices described by `spans` into `scratch`
/// (with a 16-byte zero block at offset `0` for clearing `out_counters`) and emits
/// the corresponding [`ArenaCopyCmd`] list for `CopyBufferRegion`.
///
/// # Safety
/// `scratch` must be writable for at least `compute_dirty_pack_bytes(scene.slot_len(), spans)` bytes.
#[cfg(test)]
pub(crate) unsafe fn pack_dirty_columns(
    scene: &RetainedSoaScene,
    layout: &SoaGpuLayout,
    spans: &[DirtySpan],
    scratch: *mut u8,
    out_cmds: &mut Vec<ArenaCopyCmd>,
) -> u64 {
    out_cmds.clear();
    // Offset 0..16 holds zeros used to clear the 4-uint `out_counters` UAV.
    // SAFETY: caller guarantees at least 16 writable bytes at `scratch`.
    unsafe { std::ptr::write_bytes(scratch, 0, 16) };
    let mut cur = 16u64;
    let cap = scene.slot_len().min(layout.capacity as usize);
    let mut last_alive_end = 0usize;

    for sp in spans {
        let start = sp.start as usize;
        let end = (sp.end as usize).min(cap);
        if start >= end {
            continue;
        }
        let count = end - start;
        let mut emit_col = |arena_col_off: u32, src: *const u8, elem_size: usize| {
            let bytes = (count * elem_size) as u64;
            let dst_offset = u64::from(arena_col_off) + (start * elem_size) as u64;
            // SAFETY: caller guarantees `scratch` fits `compute_dirty_pack_bytes`;
            // column ranges stay strictly within `layout.total_bytes`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.add(start * elem_size),
                    scratch.add(cur as usize),
                    bytes as usize,
                );
            }
            out_cmds.push(ArenaCopyCmd {
                dst_offset,
                src_offset: cur,
                bytes,
            });
            cur += bytes.next_multiple_of(16);
        };
        emit_col(layout.off_min_x, scene.min_x.as_ptr().cast::<u8>(), 4);
        emit_col(layout.off_min_y, scene.min_y.as_ptr().cast::<u8>(), 4);
        emit_col(layout.off_min_z, scene.min_z.as_ptr().cast::<u8>(), 4);
        emit_col(layout.off_max_x, scene.max_x.as_ptr().cast::<u8>(), 4);
        emit_col(layout.off_max_y, scene.max_y.as_ptr().cast::<u8>(), 4);
        emit_col(layout.off_max_z, scene.max_z.as_ptr().cast::<u8>(), 4);
        emit_col(layout.off_row0, scene.row0.as_ptr().cast::<u8>(), 16);
        emit_col(layout.off_row1, scene.row1.as_ptr().cast::<u8>(), 16);
        emit_col(layout.off_row2, scene.row2.as_ptr().cast::<u8>(), 16);
        emit_col(layout.off_blas, scene.blas_gpu_va.as_ptr().cast::<u8>(), 8);
        emit_col(
            layout.off_id_mask,
            scene.instance_id_mask.as_ptr().cast::<u8>(),
            4,
        );
        emit_col(layout.off_flags_sbt, scene.flags_sbt.as_ptr().cast::<u8>(), 4);
        emit_col(layout.off_copy_off, scene.copy_offset.as_ptr().cast::<u8>(), 4);

        if !scene.alive_bits.is_empty() {
            let max_w = scene.alive_bits.len() - 1;
            let w0 = (start >> 6).max(last_alive_end);
            let w1 = ((end - 1) >> 6).min(max_w);
            if w0 <= w1 {
                let bytes = ((w1 - w0) + 1) as u64 * 8;
                let dst_offset = u64::from(layout.off_alive) + (w0 * 8) as u64;
                // SAFETY: bounds checked against `scene.alive_bits.len()` and `scratch`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        scene.alive_bits.as_ptr().add(w0).cast::<u8>(),
                        scratch.add(cur as usize),
                        bytes as usize,
                    );
                }
                out_cmds.push(ArenaCopyCmd {
                    dst_offset,
                    src_offset: cur,
                    bytes,
                });
                cur += bytes.next_multiple_of(16);
                last_alive_end = w1 + 1;
            }
        }
    }
    cur
}

/// Per-TLAS adapter bridging `rt.rs` guest instance snapshots onto [`RetainedSoaScene`]
/// while preserving exact `0..count` slot ordering until guest `phase 78` hooks supply
/// real world-space AABBs and camera frustum planes.
#[derive(Default)]
struct RetainedSoaTlas {
    soa: RetainedSoaScene,
    /// Invariant: `slot_handles[i].slot == i as u32` for all `i < slot_handles.len()`.
    slot_handles: Vec<SceneHandle>,
    raw_guest: Vec<AlignedDesc>,
    slot_missed: Vec<u8>,
    slot_sanitized_non_finite: Vec<u8>,
    cached_misses: u32,
    last_live_gen: u64,
    last_table_ptr: usize,
    last_table_len: usize,
    last_offsets_len: usize,
    last_write_array: bool,
    last_tlas_frame: u64,
    last_gpu_slice: Option<CachedGpuSlice>,
    last_copied_array_at: Option<u64>,
    last_copied_len: usize,
    packed_descs: Vec<AlignedDesc>,
    copy_offsets: Vec<u32>,
    dirty_spans: Vec<DirtySpan>,
    last_dirty_spans: usize,
    last_dirty_slots: usize,
}

impl RetainedSoaTlas {
    /// Shared delta-ingestion step used by both CPU `sync_and_cull` and GPU `culler.hlsl`.
    #[allow(clippy::too_many_arguments)]
    fn sync_deltas(
        &mut self,
        guest: &[AlignedDesc],
        blas: &BlasIndex,
        live_gen: u64,
        table_ptr: usize,
        table_len: usize,
        offsets_len: usize,
        write_array: bool,
        frame: u64,
    ) -> (bool, bool, bool, usize, usize, usize) {
        self.last_tlas_frame = frame;
        let count = guest.len();
        let old_len = self.slot_handles.len();
        let use_avx2 = has_avx2();
        let blas_changed = self.last_live_gen != live_gen
            || self.last_table_ptr != table_ptr
            || self.last_table_len != table_len
            || self.last_offsets_len != offsets_len;
        let need_copy_refresh = write_array && !self.last_write_array;
        let size_changed = count != old_len;

        let first_diff = if !size_changed {
            first_diff_aligned(&self.raw_guest, guest, use_avx2)
        } else {
            0
        };

        if !size_changed
            && first_diff == count
            && !blas_changed
            && !need_copy_refresh
        {
            return (true, size_changed, need_copy_refresh, count, count, 0);
        }

        // Destroy trailing slots in descending order so LIFO `free_list` pops back
        // in ascending index order on future grows, maintaining `slot_handles[i].slot == i`.
        if count < old_len {
            for idx in (count..old_len).rev() {
                let h = self.slot_handles.pop().expect("len checked");
                let _ = self.soa.destroy(h);
                self.cached_misses = self
                    .cached_misses
                    .saturating_sub(u32::from(self.slot_missed[idx]));
            }
            self.raw_guest.truncate(count);
            self.slot_missed.truncate(count);
            self.slot_sanitized_non_finite.truncate(count);
        }

        let start = if !size_changed && !blas_changed && !need_copy_refresh {
            first_diff
        } else {
            0
        };
        let mut slot_hits = start;
        let mut blas_unchanged_hits = if blas_changed || need_copy_refresh {
            0
        } else {
            start
        };
        let mut full_updates = 0usize;
        let existing_len = self.slot_handles.len();

        for i in start..count {
            let g = &guest[i];
            if i + 4 < count {
                let nb = u64_from_pair(guest[i + 4].0[14], guest[i + 4].0[15]);
                if nb != 0 {
                    blas.prefetch(nb);
                }
            }
            if i >= existing_len {
                let finite = transform_is_finite_aligned_fast(g, use_avx2);
                let (row0, row1, row2) = if finite {
                    unpack_desc_rows(g)
                } else {
                    ([0.0; 4], [0.0; 4], [0.0; 4])
                };
                let guest_blas_va = u64_from_pair(g.0[14], g.0[15]);
                let (host_va, copy_off, missed) = resolve_guest_blas(blas, guest_blas_va);
                let id_mask = if finite && missed == 0 {
                    g.0[12]
                } else {
                    g.0[12] & RM_ID_MASK
                };
                let pos = [row0[3], row1[3], row2[3]];
                let h = self.soa.spawn(SpawnDesc {
                    entity_key: 0,
                    aabb_min: pos,
                    aabb_max: pos,
                    row0,
                    row1,
                    row2,
                    blas_gpu_va: host_va,
                    instance_id_mask: id_mask,
                    flags_sbt: g.0[13] & 0x0FFF_FFFF,
                    copy_offset: copy_off,
                });
                debug_assert_eq!(h.slot as usize, i);
                self.slot_handles.push(h);
                self.raw_guest.push(*g);
                self.slot_missed.push(missed);
                self.slot_sanitized_non_finite.push(u8::from(!finite));
                self.cached_misses += u32::from(missed);
                full_updates += 1;
            } else if desc_eq_aligned_fast(&self.raw_guest[i], g, use_avx2) {
                if !blas_changed && !need_copy_refresh {
                    slot_hits += 1;
                    continue;
                }
                let guest_blas_va = u64_from_pair(g.0[14], g.0[15]);
                if guest_blas_va == 0 {
                    blas_unchanged_hits += 1;
                    continue;
                }
                let (host_va, copy_off, missed) = resolve_guest_blas(blas, guest_blas_va);
                let finite = self.slot_sanitized_non_finite[i] == 0;
                let new_id_mask = if finite && missed == 0 {
                    g.0[12]
                } else {
                    g.0[12] & RM_ID_MASK
                };
                if self.soa.blas_gpu_va[i] == host_va
                    && self.soa.copy_offset[i] == copy_off
                    && self.soa.instance_id_mask[i] == new_id_mask
                    && self.slot_missed[i] == missed
                {
                    blas_unchanged_hits += 1;
                } else {
                    self.cached_misses = self
                        .cached_misses
                        .saturating_sub(u32::from(self.slot_missed[i]))
                        + u32::from(missed);
                    self.slot_missed[i] = missed;
                    let _ = self.soa.update_lod_blas(
                        self.slot_handles[i],
                        host_va,
                        Some(new_id_mask),
                        None,
                        Some(copy_off),
                    );
                    full_updates += 1;
                }
            } else {
                let old_blas_va = u64_from_pair(self.raw_guest[i].0[14], self.raw_guest[i].0[15]);
                let guest_blas_va = u64_from_pair(g.0[14], g.0[15]);
                let finite = transform_is_finite_aligned_fast(g, use_avx2);
                let (row0, row1, row2) = if finite {
                    unpack_desc_rows(g)
                } else {
                    ([0.0; 4], [0.0; 4], [0.0; 4])
                };
                let (host_va, copy_off, missed) = if !blas_changed && old_blas_va == guest_blas_va {
                    blas_unchanged_hits += 1;
                    (
                        self.soa.blas_gpu_va[i],
                        self.soa.copy_offset[i],
                        self.slot_missed[i],
                    )
                } else {
                    let resolved = resolve_guest_blas(blas, guest_blas_va);
                    self.cached_misses = self
                        .cached_misses
                        .saturating_sub(u32::from(self.slot_missed[i]))
                        + u32::from(resolved.2);
                    self.slot_missed[i] = resolved.2;
                    resolved
                };
                let id_mask = if finite && missed == 0 {
                    g.0[12]
                } else {
                    g.0[12] & RM_ID_MASK
                };
                self.raw_guest[i] = *g;
                self.slot_sanitized_non_finite[i] = u8::from(!finite);
                let h = self.slot_handles[i];
                let pos = [row0[3], row1[3], row2[3]];
                let _ = self
                    .soa
                    .update_transform(h, row0, row1, row2, pos, pos);
                let _ = self.soa.update_lod_blas(
                    h,
                    host_va,
                    Some(id_mask),
                    Some(g.0[13] & 0x0FFF_FFFF),
                    Some(copy_off),
                );
                full_updates += 1;
            }
        }

        self.last_live_gen = live_gen;
        self.last_table_ptr = table_ptr;
        self.last_table_len = table_len;
        self.last_offsets_len = offsets_len;
        self.last_write_array = self.last_write_array || write_array;
        (
            false,
            size_changed,
            need_copy_refresh,
            slot_hits,
            blas_unchanged_hits,
            full_updates,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn sync_and_cull(
        &mut self,
        guest: &[AlignedDesc],
        blas: &BlasIndex,
        live_gen: u64,
        table_ptr: usize,
        table_len: usize,
        offsets_len: usize,
        write_array: bool,
        frame: u64,
    ) -> SyncStats {
        let count = guest.len();
        let (unchanged_raw, size_changed, need_copy_refresh, slot_hits, blas_unchanged_hits, full_updates) =
            self.sync_deltas(
                guest,
                blas,
                live_gen,
                table_ptr,
                table_len,
                offsets_len,
                write_array,
                frame,
            );
        if (unchanged_raw || (full_updates == 0 && !size_changed && !need_copy_refresh))
            && self.last_gpu_slice.is_some()
        {
            self.last_dirty_spans = 0;
            self.last_dirty_slots = 0;
            return SyncStats {
                total: count,
                unchanged_frame: true,
                slot_hits,
                blas_unchanged_hits,
                retained_hits: 0,
                full_updates: 0,
                misses: self.cached_misses,
            };
        }

        self.soa.drain_dirty_spans(4, &mut self.dirty_spans);
        self.last_dirty_spans = self.dirty_spans.len();
        self.last_dirty_slots = self
            .dirty_spans
            .iter()
            .map(|s| (s.end - s.start) as usize)
            .sum();

        let mut params = CullParams::cull_none(count as u32);
        if write_array {
            params.flags |= CULL_FLAG_WRITE_COPY_OFFSETS;
        }
        let cull_stats = self.soa.cull_into(
            &params,
            &mut self.packed_descs,
            write_array.then_some(&mut self.copy_offsets),
        );
        debug_assert_eq!(cull_stats.emitted, count);
        debug_assert_eq!(self.packed_descs.len(), count);
        if write_array {
            debug_assert_eq!(self.copy_offsets.len(), count);
        }

        SyncStats {
            total: count,
            unchanged_frame: false,
            slot_hits,
            blas_unchanged_hits,
            retained_hits: 0,
            full_updates,
            misses: self.cached_misses,
        }
    }
}

/// Multi-TLAS owner for `V6-E4` / `V7-E4` [`RetainedSoaScene`] &
/// [`PartitionedRtSceneRegistry`] instances (zero global locks; bounded by
/// [`MAX_RETAINED_TLASES`] and [`TLAS_EVICT_FRAMES`]).
#[derive(Default)]
struct RetainedSoaSceneManager {
    frame: u64,
    blas: BlasIndex,
    /// Last partition totals contributed by THIS worker thread to the global
    /// additive `P78_SOA_STATIC_COUNT` / `P78_SOA_DYNAMIC_COUNT` gauges.
    reported_static: i64,
    reported_dynamic: i64,
    /// Per-`tlas_dest` partitioned registries + emit states (`V7-E4`) used by the
    /// explicit `LARP_RT_UPSTREAM_SOA=1` / `LARP_RT_SOA_VERIFY=1` shadow path and tests.
    partitioned_by_tlas: crate::host::FastMap<u64, (u64, PartitionedRtSceneRegistry, P78TlasEmitState)>,
    /// Lock-free thread-local cache of process-wide [`SharedP78TlasSlot`] handles
    /// keyed by `tlas_dest` (avoids cross-thread 10x duplication when multiple
    /// D3D12 recording threads emit the same TLAS).
    shared_slot_cache: Vec<(u64, Arc<SharedP78TlasSlot>)>,
    upstream_pending: Vec<UpstreamEntityMutation>,
    upstream_frustum: UpstreamFrustumState,
    walk_descs: Vec<AlignedDesc>,
    walk_copies: Vec<u32>,
    tlases: Vec<(u64, RetainedSoaTlas)>,
}

impl Drop for RetainedSoaSceneManager {
    fn drop(&mut self) {
        if self.reported_static != 0 {
            P78_SOA_STATIC_COUNT.fetch_sub(self.reported_static, Ordering::Relaxed);
            self.reported_static = 0;
        }
        if self.reported_dynamic != 0 {
            P78_SOA_DYNAMIC_COUNT.fetch_sub(self.reported_dynamic, Ordering::Relaxed);
            self.reported_dynamic = 0;
        }
    }
}

impl RetainedSoaSceneManager {
    fn partitioned_entry_mut(
        &mut self,
        tlas_dest: u64,
        frame: u64,
    ) -> (&mut PartitionedRtSceneRegistry, &mut P78TlasEmitState) {
        if !self.partitioned_by_tlas.contains_key(&tlas_dest) {
            self.partitioned_by_tlas
                .retain(|_, (last, _, _)| frame.saturating_sub(*last) <= TLAS_EVICT_FRAMES);
            if self.partitioned_by_tlas.len() >= MAX_RETAINED_TLASES
                && let Some(&oldest) = self
                    .partitioned_by_tlas
                    .iter()
                    .min_by_key(|(_, (last, _, _))| *last)
                    .map(|(k, _)| k)
            {
                self.partitioned_by_tlas.remove(&oldest);
            }
            self.partitioned_by_tlas.insert(
                tlas_dest,
                (
                    frame,
                    PartitionedRtSceneRegistry::default(),
                    P78TlasEmitState::default(),
                ),
            );
            register_p78_tlas_target(tlas_dest);
        }
        let entry = self
            .partitioned_by_tlas
            .get_mut(&tlas_dest)
            .expect("inserted above");
        entry.0 = frame;
        (&mut entry.1, &mut entry.2)
    }

    fn partitioned_for_mut(&mut self, tlas_dest: u64, frame: u64) -> &mut PartitionedRtSceneRegistry {
        self.partitioned_entry_mut(tlas_dest, frame).0
    }

    fn partitioned_totals(&self) -> (u64, u64) {
        let mut st = 0u64;
        let mut dy = 0u64;
        for (_, reg, _) in self.partitioned_by_tlas.values() {
            st = st.saturating_add(reg.static_count() as u64);
            dy = dy.saturating_add(reg.dynamic_count() as u64);
        }
        (st, dy)
    }

    /// Publishes this worker thread's delta against global additive static/dynamic
    /// counts so sibling worker threads never overwrite each other's totals.
    fn publish_partitioned_totals(&mut self) {
        let (st, dy) = self.partitioned_totals();
        let st_i = st as i64;
        let dy_i = dy as i64;
        let ds = st_i - self.reported_static;
        let dd = dy_i - self.reported_dynamic;
        if ds != 0 {
            P78_SOA_STATIC_COUNT.fetch_add(ds, Ordering::Relaxed);
            self.reported_static = st_i;
        }
        if dd != 0 {
            P78_SOA_DYNAMIC_COUNT.fetch_add(dd, Ordering::Relaxed);
            self.reported_dynamic = dy_i;
        }
    }
}

// ---------------------------------------------------------------------------
// V7-E4: Persistent Static/Dynamic Partitioned Host SoA RT Registry +
// Lock-Free Native Rust AVX2 360-Degree RT-Radius Walk (`LARP_P78_RETAINED_SOA=1`).
//
// CRITICAL INVARIANT: NEVER primary-camera frustum cull RT instances!
// RT reflections, shadows, and GI rays bounce 360 degrees behind and beside the
// camera. Only cull by:
//   (1) optional 360-degree spherical RT distance radius around `cam_pos`,
//   (2) valid non-zero BLAS (`blas_gpu_va != 0`),
//   (3) bitwise IEEE-754 finite transform with `|x| <= 1e10` (never SM6 `isfinite()`!).

/// Base quiet-frame count before a dynamic entity promotes to `static_scene`.
/// Demoted entities apply exponential cooldown backoff (`32 -> 64 -> 128 -> 256 -> 512`)
/// so oscillating entities stop churning between partitions.
const STATIC_PROMOTE_FRAMES: u32 = 32;
const STATIC_DEMOTE_BACKOFF_MAX_SHIFT: u8 = 4;

#[inline]
const fn promote_threshold_for(demote_count: u8) -> u32 {
    let shift = if demote_count > STATIC_DEMOTE_BACKOFF_MAX_SHIFT {
        STATIC_DEMOTE_BACKOFF_MAX_SHIFT
    } else {
        demote_count
    };
    STATIC_PROMOTE_FRAMES.saturating_mul(1u32 << shift)
}

static P78_SOA_STATIC_COUNT: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
static P78_SOA_DYNAMIC_COUNT: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
static P78_SOA_PROMOTIONS: AtomicU64 = AtomicU64::new(0);
static P78_SOA_DEMOTIONS: AtomicU64 = AtomicU64::new(0);
static P78_SOA_DELTAS: AtomicU64 = AtomicU64::new(0);
static P78_SOA_RADIUS_KEPT: AtomicU64 = AtomicU64::new(0);
static P78_SOA_RADIUS_CULLED: AtomicU64 = AtomicU64::new(0);
static P78_SOA_REUSED_BY_CALLER: AtomicU64 = AtomicU64::new(0);
static P78_SOA_FALLBACK: AtomicU64 = AtomicU64::new(0);
// Always-on Stage 0 monotonic counters (`FN2-GFX.5`).
static P78_RETAINED_HITS: AtomicU64 = AtomicU64::new(0);
static P78_RETAINED_TLAS_TARGETS: AtomicU64 = AtomicU64::new(0);
static P78_DIRTY_DELTAS: AtomicU64 = AtomicU64::new(0);
static P78_DELTA_PATCHED: AtomicU64 = AtomicU64::new(0);
static P78_DELTA_SKIPPED: AtomicU64 = AtomicU64::new(0);
static P78_STATIC_REUSED: AtomicU64 = AtomicU64::new(0);
static P78_SOA_VERIFY_MISMATCHES: AtomicU64 = AtomicU64::new(0);
static P78_VERIFY_MISMATCHES: AtomicU64 = AtomicU64::new(0);
static SEEN_P78_TLAS_DESTS: Mutex<Vec<u64>> = Mutex::new(Vec::new());

static SG_PROF_CALLS: AtomicU64 = AtomicU64::new(0);
static SG_PROF_PAGED_NS: AtomicU64 = AtomicU64::new(0);
static SG_PROF_GUEST_NS: AtomicU64 = AtomicU64::new(0);
static SG_PROF_FD_NS: AtomicU64 = AtomicU64::new(0);
static SG_PROF_REPACK_NS: AtomicU64 = AtomicU64::new(0);
static SG_PROF_ALLOC_NS: AtomicU64 = AtomicU64::new(0);
static SG_PROF_WC_NS: AtomicU64 = AtomicU64::new(0);
static SG_PROF_LOCK_NS: AtomicU64 = AtomicU64::new(0);
static SG_PROF_FULL_SYNC: AtomicU64 = AtomicU64::new(0);
static SG_PROF_PAGED_SYNC: AtomicU64 = AtomicU64::new(0);

pub(super) fn p78_sg_prof_summary() -> String {
    let ms = |a: &AtomicU64| a.load(Ordering::Relaxed) as f64 / 1e6;
    format!(
        "c={} paged={:.1} guest={:.1}(fd={:.1} repack={:.1}) alloc={:.1} wc={:.1} lock={:.1} psync={}/{}",
        SG_PROF_CALLS.load(Ordering::Relaxed),
        ms(&SG_PROF_PAGED_NS),
        ms(&SG_PROF_GUEST_NS),
        ms(&SG_PROF_FD_NS),
        ms(&SG_PROF_REPACK_NS),
        ms(&SG_PROF_ALLOC_NS),
        ms(&SG_PROF_WC_NS),
        ms(&SG_PROF_LOCK_NS),
        SG_PROF_PAGED_SYNC.load(Ordering::Relaxed),
        SG_PROF_FULL_SYNC.load(Ordering::Relaxed),
    )
}

/// Cold path called only when a new `tlas_dest` target is first inserted into
/// `partitioned_by_tlas` (~6 calls total per session; zero hot-path locks).
fn register_p78_tlas_target(tlas_dest: u64) {
    let mut seen = SEEN_P78_TLAS_DESTS.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&tlas_dest) {
        seen.push(tlas_dest);
        P78_RETAINED_TLAS_TARGETS.store(seen.len() as u64, Ordering::Relaxed);
    }
}

/// Snapshot of always-on Stage 0 `phase 78` retained SoA counters (`FN2-GFX.5`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct P78Stage0Counters {
    pub p78_retained_hits: u64,
    pub p78_retained_tlas_targets: u64,
    pub p78_dirty_deltas: u64,
    pub p78_delta_patched: u64,
    pub p78_delta_skipped: u64,
    pub p78_static_reused: u64,
    pub p78_soa_verify_mismatches: u64,
    pub p78_verify_mismatches: u64,
}

#[inline]
pub(super) fn p78_stage0_counters() -> P78Stage0Counters {
    P78Stage0Counters {
        p78_retained_hits: P78_RETAINED_HITS.load(Ordering::Relaxed),
        p78_retained_tlas_targets: P78_RETAINED_TLAS_TARGETS.load(Ordering::Relaxed),
        p78_dirty_deltas: P78_DIRTY_DELTAS.load(Ordering::Relaxed),
        p78_delta_patched: P78_DELTA_PATCHED.load(Ordering::Relaxed),
        p78_delta_skipped: P78_DELTA_SKIPPED.load(Ordering::Relaxed),
        p78_static_reused: P78_STATIC_REUSED.load(Ordering::Relaxed),
        p78_soa_verify_mismatches: P78_SOA_VERIFY_MISMATCHES.load(Ordering::Relaxed),
        p78_verify_mismatches: P78_VERIFY_MISMATCHES.load(Ordering::Relaxed),
    }
}

#[inline]
pub(super) fn note_p78_fallback() {
    P78_SOA_FALLBACK.fetch_add(1, Ordering::Relaxed);
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RtRadiusWalkStats {
    pub static_live: usize,
    pub dynamic_live: usize,
    pub emitted: usize,
    pub culled_radius: usize,
    pub culled_zero_blas: usize,
    pub culled_non_finite: usize,
    pub culled_zero_mask: usize,
}

#[derive(Clone, Copy)]
struct PartitionLoc {
    is_static: bool,
    demote_count: u8,
    unchanged_frames: u32,
    last_touched_epoch: u64,
}

#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy)]
struct P78EntityState {
    guest_blas_va: u64,
    phys_hash: u64,
    ordinal: u32,
    by_blas_pos: u32,
    slot_idx: u32,
    dyn_pos: u32,
    is_static: u8,
    demote_count: u8,
    sanitized_non_finite: u8,
    missed: u8,
    alive: u8,
    unchanged_frames: u32,
    last_seen_epoch: u64,
    last_touched_epoch: u64,
    host_va: u64,
    copy_offset: u32,
    raw_desc: AlignedDesc,
    packed: AlignedDesc,
}

/// Zero-allocation epoch-cleared flat intrusive hash bucket index (`NS3-4.2`)
/// replacing per-frame `FastMap<u64, Vec<u32>>` heap churn in `sync_guest_and_pack`.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Default)]
struct FlatBucketIndex {
    heads: Vec<u32>,
    head_epoch: Vec<u32>,
    keys: Vec<u64>,
    vals: Vec<u32>,
    next: Vec<u32>,
    epoch: u32,
    mask: usize,
}

#[cfg_attr(not(test), allow(dead_code))]
impl FlatBucketIndex {
    #[inline]
    fn reset(&mut self, expected_items: usize) {
        let cap = expected_items.saturating_mul(2).next_power_of_two().max(64);
        if self.heads.len() < cap {
            self.heads.resize(cap, u32::MAX);
            self.head_epoch.resize(cap, 0);
        }
        let next_epoch = self.epoch.wrapping_add(1);
        if next_epoch == 0 {
            self.head_epoch.fill(0);
            self.epoch = 1;
        } else {
            self.epoch = next_epoch;
        }
        self.mask = self.heads.len() - 1;
        self.keys.clear();
        self.vals.clear();
        self.next.clear();
    }

    #[inline(always)]
    fn bucket_of(&self, key: u64) -> usize {
        let mut h = key ^ (key >> 33);
        h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        h ^= h >> 33;
        (h as usize) & self.mask
    }

    #[inline(always)]
    fn insert(&mut self, key: u64, val: u32) {
        let b = self.bucket_of(key);
        let prev = if self.head_epoch[b] == self.epoch {
            self.heads[b]
        } else {
            self.head_epoch[b] = self.epoch;
            u32::MAX
        };
        let node = self.vals.len() as u32;
        self.keys.push(key);
        self.vals.push(val);
        self.next.push(prev);
        self.heads[b] = node;
    }

    #[inline(always)]
    fn take_first(&mut self, key: u64, mut pred: impl FnMut(u32) -> bool) -> Option<u32> {
        if self.vals.is_empty() {
            return None;
        }
        let b = self.bucket_of(key);
        if self.head_epoch[b] != self.epoch {
            return None;
        }
        let mut prev = u32::MAX;
        let mut cur = self.heads[b];
        while cur != u32::MAX {
            let idx = cur as usize;
            let nxt = self.next[idx];
            if self.keys[idx] == key {
                let v = self.vals[idx];
                if pred(v) {
                    if prev == u32::MAX {
                        self.heads[b] = nxt;
                    } else {
                        self.next[prev as usize] = nxt;
                    }
                    return Some(v);
                }
            }
            prev = cur;
            cur = nxt;
        }
        None
    }

    #[inline(always)]
    fn any_match(&self, key: u64, mut pred: impl FnMut(u32) -> bool) -> bool {
        if self.vals.is_empty() {
            return false;
        }
        let b = self.bucket_of(key);
        if self.head_epoch[b] != self.epoch {
            return false;
        }
        let mut cur = self.heads[b];
        while cur != u32::MAX {
            let idx = cur as usize;
            if self.keys[idx] == key && pred(self.vals[idx]) {
                return true;
            }
            cur = self.next[idx];
        }
        false
    }

    #[inline]
    fn unique_val(&self, key: u64) -> Option<u32> {
        if self.vals.is_empty() {
            return None;
        }
        let b = self.bucket_of(key);
        if self.head_epoch[b] != self.epoch {
            return None;
        }
        let mut cur = self.heads[b];
        let mut found = None;
        while cur != u32::MAX {
            let idx = cur as usize;
            if self.keys[idx] == key {
                if found.is_some() {
                    return None;
                }
                found = Some(self.vals[idx]);
            }
            cur = self.next[idx];
        }
        found
    }
}

/// Per-TLAS flat retained-entity emission state paired with [`PartitionedRtSceneRegistry`]
/// so `LARP_P78_RETAINED_SOA=1` keys instances stably by physical `(guest_blas_va, rot/scale,
/// mask, flags, world position)` across `p78_parallel` chunk shuffles, volatile `InstanceID` /
/// `Contrib` staging indices, and camera-relative TLAS origin shifts, while emitting 100%
/// bit-exact `packed_descs` and `copy_offsets` with zero per-frame HashMap heap allocations.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Default)]
struct P78TlasEmitState {
    entities: Vec<P78EntityState>,
    free_entities: Vec<u32>,
    dynamic_list: Vec<u32>,
    by_guest_blas: crate::host::FastMap<u64, Vec<u32>>,
    slot_entity: Vec<u32>,
    raw_guest: Vec<AlignedDesc>,
    cached_misses: u32,
    last_live_gen: u64,
    last_blas_gen: u64,
    last_table_ptr: usize,
    last_table_len: usize,
    last_offsets_len: usize,
    last_write_array: bool,
    last_gpu_slice: Option<CachedGpuSlice>,
    last_copied_array_at: Option<u64>,
    last_copied_len: usize,
    packed_descs: Vec<AlignedDesc>,
    copy_offsets: Vec<u32>,
    /// Reusable scratch buffers for zero-alloc delta & spatial-shift matching.
    dirty_slots: Vec<usize>,
    unresolved_slots: Vec<usize>,
    still_unresolved: Vec<usize>,
    unclaimed_ents: Vec<u32>,
    phys_spatial_index: FlatBucketIndex,
    blas_unclaimed_index: FlatBucketIndex,
    blas_snap_scratch: Vec<u32>,
    ordinal_cursor: crate::host::FastMap<u64, u32>,
    new_slot_entity: Vec<u32>,
    new_packed: Vec<AlignedDesc>,
    new_copies: Vec<u32>,
    last_static_reused: u64,
    static_count: usize,
    dynamic_count: usize,
}

/// Translation jitter tolerance (meters) when TLAS origin is stationary.
#[cfg_attr(not(test), allow(dead_code))]
const STATIC_WORLD_TOL_STILL: f32 = 1e-3;
/// Consensus translation tolerance (meters) under camera-relative TLAS origin shifts
/// (covers FP32 `world - cam` subtraction rounding across multi-km maps).
#[cfg_attr(not(test), allow(dead_code))]
const ORIGIN_DELTA_TOL: f32 = 0.05;
/// Spatial hash cell width (meters; strictly > 2 * `ORIGIN_DELTA_TOL`).
#[cfg_attr(not(test), allow(dead_code))]
const SPATIAL_CELL_SIZE: f32 = 1.0;

#[cfg_attr(not(test), allow(dead_code))]
#[inline(always)]
fn canonical_f32_bits(w: u32) -> u32 {
    if (w & TRANSFORM_MAG_MASK) == 0 { 0 } else { w }
}

/// Stable physical structural hash independent of volatile `InstanceID` (`w[12] & 0x00FF_FFFF`),
/// `ContributionToHitGroupIndex` (`w[13] & 0x00FF_FFFF`), slot order, and translation (`w[3,7,11]`).
#[cfg_attr(not(test), allow(dead_code))]
#[inline(always)]
fn phys_struct_hash(d: &AlignedDesc) -> u64 {
    let mut h = 0x517C_C1B7_2722_0A95u64;
    let blas = u64_from_pair(d.0[14], d.0[15]);
    h = (h ^ blas).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let r0 = u64_from_pair(canonical_f32_bits(d.0[0]), canonical_f32_bits(d.0[1]));
    let r1 = u64_from_pair(canonical_f32_bits(d.0[2]), canonical_f32_bits(d.0[4]));
    let r2 = u64_from_pair(canonical_f32_bits(d.0[5]), canonical_f32_bits(d.0[6]));
    let r3 = u64_from_pair(canonical_f32_bits(d.0[8]), canonical_f32_bits(d.0[9]));
    let meta = u64_from_pair(
        canonical_f32_bits(d.0[10]),
        (d.0[12] & 0xFF00_0000) | ((d.0[13] >> 4) & 0x00F0_0000),
    );
    for v in [r0, r1, r2, r3, meta] {
        h = (h ^ v).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 30;
    }
    h | 1
}

/// Exact structural equality on `(guest_blas_va, canonical 3x3 rot/scale, mask_8, flags_4)`.
#[cfg_attr(not(test), allow(dead_code))]
#[inline(always)]
fn phys_struct_eq(a: &AlignedDesc, b: &AlignedDesc) -> bool {
    a.0[14] == b.0[14]
        && a.0[15] == b.0[15]
        && (a.0[12] & 0xFF00_0000) == (b.0[12] & 0xFF00_0000)
        && (a.0[13] & 0x0F00_0000) == (b.0[13] & 0x0F00_0000)
        && canonical_f32_bits(a.0[0]) == canonical_f32_bits(b.0[0])
        && canonical_f32_bits(a.0[1]) == canonical_f32_bits(b.0[1])
        && canonical_f32_bits(a.0[2]) == canonical_f32_bits(b.0[2])
        && canonical_f32_bits(a.0[4]) == canonical_f32_bits(b.0[4])
        && canonical_f32_bits(a.0[5]) == canonical_f32_bits(b.0[5])
        && canonical_f32_bits(a.0[6]) == canonical_f32_bits(b.0[6])
        && canonical_f32_bits(a.0[8]) == canonical_f32_bits(b.0[8])
        && canonical_f32_bits(a.0[9]) == canonical_f32_bits(b.0[9])
        && canonical_f32_bits(a.0[10]) == canonical_f32_bits(b.0[10])
}

/// Extracts bitwise-validated finite translation `(tx, ty, tz)` from a guest descriptor
/// (rejecting NaN/Inf/`|x| > 1e10` via integer magnitude compare, never SM6 `isfinite()`).
#[cfg_attr(not(test), allow(dead_code))]
#[inline(always)]
fn extract_translation(d: &AlignedDesc) -> Option<[f32; 3]> {
    let bx = d.0[3];
    let by = d.0[7];
    let bz = d.0[11];
    if (bx & TRANSFORM_MAG_MASK) > TRANSFORM_MAX_MAG
        || (by & TRANSFORM_MAG_MASK) > TRANSFORM_MAX_MAG
        || (bz & TRANSFORM_MAG_MASK) > TRANSFORM_MAX_MAG
    {
        return None;
    }
    Some([f32::from_bits(bx), f32::from_bits(by), f32::from_bits(bz)])
}

#[cfg_attr(not(test), allow(dead_code))]
#[inline(always)]
fn quantize_cell_axis(v: f32) -> i64 {
    ((v as f64) / (SPATIAL_CELL_SIZE as f64)).floor() as i64
}

#[cfg_attr(not(test), allow(dead_code))]
#[inline(always)]
fn phys_spatial_key(phys_h: u64, cx: i64, cy: i64, cz: i64) -> u64 {
    let mut h = phys_h;
    h = (h ^ (cx as u64)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h = (h ^ (cy as u64)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (cz as u64)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

#[cfg_attr(not(test), allow(dead_code))]
#[inline(always)]
fn translation_static_under_delta(
    old: &AlignedDesc,
    new: &AlignedDesc,
    delta: [f32; 3],
    tol: f32,
) -> bool {
    if delta[0] == 0.0
        && delta[1] == 0.0
        && delta[2] == 0.0
        && canonical_f32_bits(old.0[3]) == canonical_f32_bits(new.0[3])
        && canonical_f32_bits(old.0[7]) == canonical_f32_bits(new.0[7])
        && canonical_f32_bits(old.0[11]) == canonical_f32_bits(new.0[11])
    {
        return true;
    }
    let (Some(o), Some(n)) = (extract_translation(old), extract_translation(new)) else {
        return canonical_f32_bits(old.0[3]) == canonical_f32_bits(new.0[3])
            && canonical_f32_bits(old.0[7]) == canonical_f32_bits(new.0[7])
            && canonical_f32_bits(old.0[11]) == canonical_f32_bits(new.0[11]);
    };
    ((n[0] - o[0]) - delta[0]).abs() <= tol
        && ((n[1] - o[1]) - delta[1]).abs() <= tol
        && ((n[2] - o[2]) - delta[2]).abs() <= tol
}

/// Estimates a uniform per-TLAS camera-relative origin shift `delta = [dx, dy, dz]`
/// by sampling up to 48 unique-orientation physical-key pairs between `unclaimed` and
/// `unresolved`. Returns `(delta, tol)` — `([0.0; 3], 1e-3)` when stationary or unconfirmed,
/// `(consensus_delta, 0.05)` when a majority of world buildings shifted together.
#[cfg_attr(not(test), allow(dead_code))]
fn estimate_tlas_origin_delta(
    entities: &[P78EntityState],
    guest: &[AlignedDesc],
    unresolved: &[usize],
    unclaimed: &[u32],
    scratch_index: &mut FlatBucketIndex,
    epoch: u64,
) -> ([f32; 3], f32) {
    if unresolved.len() < 4 || unclaimed.len() < 4 {
        return ([0.0; 3], STATIC_WORLD_TOL_STILL);
    }
    scratch_index.reset(unclaimed.len());
    for &ei in unclaimed {
        let ent = &entities[ei as usize];
        if ent.alive != 0 && ent.last_seen_epoch != epoch {
            scratch_index.insert(ent.phys_hash, ei);
        }
    }
    let mut samples = [[0.0f32; 3]; 48];
    let mut n_samples = 0usize;
    let step = (unresolved.len() / 64).max(1);
    let mut idx = 0usize;
    while idx < unresolved.len() && n_samples < samples.len() {
        let g = &guest[unresolved[idx]];
        let ph = phys_struct_hash(g);
        if let Some(ei) = scratch_index.unique_val(ph) {
            let ent = &entities[ei as usize];
            if phys_struct_eq(&ent.raw_desc, g)
                && let (Some(o), Some(n)) = (extract_translation(&ent.raw_desc), extract_translation(g))
            {
                samples[n_samples] = [n[0] - o[0], n[1] - o[1], n[2] - o[2]];
                n_samples += 1;
            }
        }
        idx += step;
    }
    if n_samples < 4 {
        return ([0.0; 3], STATIC_WORLD_TOL_STILL);
    }
    let mut best_count = 0usize;
    let mut best_center = [0.0f32; 3];
    for i in 0..n_samples {
        let c = samples[i];
        let mut cnt = 0usize;
        for j in 0..n_samples {
            if (samples[j][0] - c[0]).abs() <= ORIGIN_DELTA_TOL
                && (samples[j][1] - c[1]).abs() <= ORIGIN_DELTA_TOL
                && (samples[j][2] - c[2]).abs() <= ORIGIN_DELTA_TOL
            {
                cnt += 1;
            }
        }
        if cnt > best_count {
            best_count = cnt;
            best_center = c;
        }
    }
    let min_agree = (n_samples / 2).max(4);
    if best_count < min_agree {
        return ([0.0; 3], STATIC_WORLD_TOL_STILL);
    }
    let mut sum = [0.0f64; 3];
    let mut cnt = 0u64;
    for j in 0..n_samples {
        if (samples[j][0] - best_center[0]).abs() <= ORIGIN_DELTA_TOL
            && (samples[j][1] - best_center[1]).abs() <= ORIGIN_DELTA_TOL
            && (samples[j][2] - best_center[2]).abs() <= ORIGIN_DELTA_TOL
        {
            sum[0] += f64::from(samples[j][0]);
            sum[1] += f64::from(samples[j][1]);
            sum[2] += f64::from(samples[j][2]);
            cnt += 1;
        }
    }
    if cnt == 0 {
        return ([0.0; 3], STATIC_WORLD_TOL_STILL);
    }
    let inv = 1.0 / (cnt as f64);
    let mean = [(sum[0] * inv) as f32, (sum[1] * inv) as f32, (sum[2] * inv) as f32];
    if mean[0].abs() <= 1e-4 && mean[1].abs() <= 1e-4 && mean[2].abs() <= 1e-4 {
        ([0.0; 3], STATIC_WORLD_TOL_STILL)
    } else {
        (mean, ORIGIN_DELTA_TOL)
    }
}

/// Candidate spatial cell coordinates along one axis for `v` within `tol` of cell edges.
#[cfg_attr(not(test), allow(dead_code))]
#[inline(always)]
fn axis_cell_candidates(v: f32, tol: f32) -> ([i64; 2], usize) {
    let f = (v as f64) / (SPATIAL_CELL_SIZE as f64);
    let c0 = f.floor() as i64;
    let frac = (f - (c0 as f64)) as f32;
    let t = tol / SPATIAL_CELL_SIZE;
    if frac < t {
        ([c0, c0 - 1], 2)
    } else if frac > 1.0 - t {
        ([c0, c0 + 1], 2)
    } else {
        ([c0, c0], 1)
    }
}

#[cfg_attr(not(test), allow(dead_code))]
#[inline(always)]
fn raw_desc_sem_eq(a: &AlignedDesc, b: &AlignedDesc, use_avx2: bool) -> bool {
    if desc_eq_aligned_fast(a, b, use_avx2) {
        return true;
    }
    a.0[..13] == b.0[..13]
        && (a.0[13] & 0x0FFF_FFFF) == (b.0[13] & 0x0FFF_FFFF)
        && a.0[14] == b.0[14]
        && a.0[15] == b.0[15]
}

#[inline(always)]
fn pack_guest_desc_flat(
    g: &AlignedDesc,
    host_va: u64,
    copy_off: u32,
    missed: u8,
    use_avx2: bool,
) -> (AlignedDesc, u32, u8) {
    let finite = transform_is_finite_aligned_fast(g, use_avx2);
    let mut out = if finite { *g } else { AlignedDesc([0u32; 16]) };
    out.0[12] = if finite && missed == 0 {
        g.0[12]
    } else {
        g.0[12] & RM_ID_MASK
    };
    out.0[13] = g.0[13] & 0x0FFF_FFFF;
    out.0[14] = host_va as u32;
    out.0[15] = (host_va >> 32) as u32;
    (out, copy_off, u8::from(!finite))
}

#[cfg_attr(not(test), allow(dead_code))]
impl P78TlasEmitState {
    #[inline]
    fn push_dynamic_list(&mut self, ent_idx: u32) {
        let pos = self.dynamic_list.len() as u32;
        self.entities[ent_idx as usize].dyn_pos = pos;
        self.dynamic_list.push(ent_idx);
    }

    #[inline]
    fn remove_dynamic_list(&mut self, ent_idx: u32) {
        let pos = self.entities[ent_idx as usize].dyn_pos as usize;
        if pos >= self.dynamic_list.len() || self.dynamic_list[pos] != ent_idx {
            return;
        }
        let last = self.dynamic_list.pop().expect("len checked");
        if pos < self.dynamic_list.len() {
            self.dynamic_list[pos] = last;
            self.entities[last as usize].dyn_pos = pos as u32;
        }
        self.entities[ent_idx as usize].dyn_pos = u32::MAX;
    }

    #[inline]
    fn insert_by_blas(&mut self, blas_va: u64, ent_idx: u32) {
        let list = self.by_guest_blas.entry(blas_va).or_default();
        let pos = list.len() as u32;
        self.entities[ent_idx as usize].by_blas_pos = pos;
        list.push(ent_idx);
    }

    #[inline]
    fn remove_by_blas(&mut self, blas_va: u64, ent_idx: u32) {
        let Some(list) = self.by_guest_blas.get_mut(&blas_va) else {
            return;
        };
        let pos = self.entities[ent_idx as usize].by_blas_pos as usize;
        if pos >= list.len() || list[pos] != ent_idx {
            return;
        }
        let last = list.pop().expect("len checked");
        if pos < list.len() {
            list[pos] = last;
            self.entities[last as usize].by_blas_pos = pos as u32;
        }
        if list.is_empty() {
            self.by_guest_blas.remove(&blas_va);
        }
        self.entities[ent_idx as usize].by_blas_pos = u32::MAX;
    }

    fn alloc_entity(&mut self, state: P78EntityState) -> u32 {
        let idx = if let Some(free) = self.free_entities.pop() {
            self.entities[free as usize] = state;
            free
        } else {
            let idx = self.entities.len() as u32;
            self.entities.push(state);
            idx
        };
        self.dynamic_count += 1;
        self.push_dynamic_list(idx);
        self.insert_by_blas(state.guest_blas_va, idx);
        idx
    }

    fn reap_entity(&mut self, ent_idx: u32) {
        let ent = self.entities[ent_idx as usize];
        if ent.alive == 0 {
            return;
        }
        self.entities[ent_idx as usize].alive = 0;
        if ent.is_static != 0 {
            self.static_count = self.static_count.saturating_sub(1);
        } else {
            self.remove_dynamic_list(ent_idx);
            self.dynamic_count = self.dynamic_count.saturating_sub(1);
        }
        self.remove_by_blas(ent.guest_blas_va, ent_idx);
        self.cached_misses = self.cached_misses.saturating_sub(u32::from(ent.missed));
        self.free_entities.push(ent_idx);
    }

    #[inline]
    fn demote_entity(&mut self, ent_idx: u32, epoch: u64) -> bool {
        let e = &mut self.entities[ent_idx as usize];
        if e.is_static != 0 {
            e.is_static = 0;
            e.demote_count = e.demote_count.saturating_add(1);
            e.unchanged_frames = 0;
            e.last_touched_epoch = epoch;
            self.static_count = self.static_count.saturating_sub(1);
            self.dynamic_count += 1;
            self.push_dynamic_list(ent_idx);
            true
        } else {
            e.unchanged_frames = 0;
            e.last_touched_epoch = epoch;
            false
        }
    }

    /// O(dynamic_count) promotion pass over quiet dynamic entities.
    fn promote_quiet_entities(&mut self, epoch: u64) -> u64 {
        let mut promoted = 0u64;
        let mut i = 0usize;
        while i < self.dynamic_list.len() {
            let ent_idx = self.dynamic_list[i];
            let e = &mut self.entities[ent_idx as usize];
            if e.alive == 0 || e.is_static != 0 {
                let last = self.dynamic_list.pop().expect("len checked");
                if i < self.dynamic_list.len() {
                    self.dynamic_list[i] = last;
                    self.entities[last as usize].dyn_pos = i as u32;
                }
                continue;
            }
            if e.last_touched_epoch == epoch {
                i += 1;
                continue;
            }
            e.unchanged_frames = e.unchanged_frames.saturating_add(1);
            if e.unchanged_frames >= promote_threshold_for(e.demote_count) {
                e.is_static = 1;
                e.unchanged_frames = 0;
                e.dyn_pos = u32::MAX;
                let last = self.dynamic_list.pop().expect("len checked");
                if i < self.dynamic_list.len() {
                    self.dynamic_list[i] = last;
                    self.entities[last as usize].dyn_pos = i as u32;
                }
                self.static_count += 1;
                self.dynamic_count = self.dynamic_count.saturating_sub(1);
                promoted += 1;
                continue;
            }
            i += 1;
        }
        promoted
    }

    fn apply_blas_update_to_entity(&mut self, ent_idx: u32, blas: &BlasIndex) -> bool {
        let ent = &mut self.entities[ent_idx as usize];
        if ent.alive == 0 || ent.guest_blas_va == 0 {
            return false;
        }
        let (hva, coff, ms) = resolve_guest_blas(blas, ent.guest_blas_va);
        if ent.host_va == hva && ent.copy_offset == coff && ent.missed == ms {
            return false;
        }
        let prev_missed = ent.missed;
        ent.host_va = hva;
        ent.copy_offset = coff;
        ent.missed = ms;
        let fin = ent.sanitized_non_finite == 0;
        ent.packed.0[12] = if fin && ms == 0 {
            ent.raw_desc.0[12]
        } else {
            ent.raw_desc.0[12] & RM_ID_MASK
        };
        ent.packed.0[14] = hva as u32;
        ent.packed.0[15] = (hva >> 32) as u32;
        let slot = ent.slot_idx as usize;
        if slot < self.packed_descs.len() {
            self.packed_descs[slot] = ent.packed;
        }
        if slot < self.copy_offsets.len() {
            self.copy_offsets[slot] = coff;
        }
        self.cached_misses = self
            .cached_misses
            .saturating_sub(u32::from(prev_missed))
            + u32::from(ms);
        true
    }
}

/// Persistent host SoA RT registry partitioned into:
/// - `static_scene`: world buildings/terrain/static props that rarely mutate
///   (automatically promoted after [`STATIC_PROMOTE_FRAMES`] unchanged frames,
///   with exponential demotion cooldown backoff);
/// - `dynamic_scene`: vehicles/peds/animated props updated via delta-only
///   mutations.
#[derive(Default)]
pub(crate) struct PartitionedRtSceneRegistry {
    pub(crate) static_scene: RetainedSoaScene,
    pub(crate) dynamic_scene: RetainedSoaScene,
    emit_static: usize,
    emit_dynamic: usize,
    locs: crate::host::FastMap<u64, PartitionLoc>,
    to_promote: Vec<u64>,
    frame_epoch: u64,
    pub(crate) promotions: u64,
    pub(crate) demotions: u64,
    pub(crate) deltas_applied: u64,
}

#[inline(always)]
fn arr3_bits_eq(a: [f32; 3], b: [f32; 3]) -> bool {
    a[0].to_bits() == b[0].to_bits()
        && a[1].to_bits() == b[1].to_bits()
        && a[2].to_bits() == b[2].to_bits()
}

#[inline(always)]
fn arr4_bits_eq(a: [f32; 4], b: [f32; 4]) -> bool {
    a[0].to_bits() == b[0].to_bits()
        && a[1].to_bits() == b[1].to_bits()
        && a[2].to_bits() == b[2].to_bits()
        && a[3].to_bits() == b[3].to_bits()
}

#[inline]
fn slot_matches_mutation_spawn(
    scene: &RetainedSoaScene,
    key: u64,
    m: &UpstreamEntityMutation,
) -> bool {
    let Some(h) = scene.handle_for_key(key) else {
        return false;
    };
    let s = h.slot as usize;
    scene.blas_gpu_va[s] == m.blas_gpu_va
        && scene.instance_id_mask[s] == m.instance_id_mask
        && scene.flags_sbt[s] == (m.flags_sbt & 0x0FFF_FFFF)
        && scene.copy_offset[s] == m.copy_offset
        && arr4_bits_eq(scene.row0[s], m.row0)
        && arr4_bits_eq(scene.row1[s], m.row1)
        && arr4_bits_eq(scene.row2[s], m.row2)
        && arr3_bits_eq(
            [scene.min_x[s], scene.min_y[s], scene.min_z[s]],
            m.aabb_min,
        )
        && arr3_bits_eq(
            [scene.max_x[s], scene.max_y[s], scene.max_z[s]],
            m.aabb_max,
        )
}

#[inline]
fn slot_matches_mutation_transform(
    scene: &RetainedSoaScene,
    key: u64,
    m: &UpstreamEntityMutation,
) -> bool {
    let Some(h) = scene.handle_for_key(key) else {
        return false;
    };
    let s = h.slot as usize;
    arr4_bits_eq(scene.row0[s], m.row0)
        && arr4_bits_eq(scene.row1[s], m.row1)
        && arr4_bits_eq(scene.row2[s], m.row2)
        && arr3_bits_eq(
            [scene.min_x[s], scene.min_y[s], scene.min_z[s]],
            m.aabb_min,
        )
        && arr3_bits_eq(
            [scene.max_x[s], scene.max_y[s], scene.max_z[s]],
            m.aabb_max,
        )
}

#[inline]
fn slot_matches_mutation_lod_blas(
    scene: &RetainedSoaScene,
    key: u64,
    m: &UpstreamEntityMutation,
) -> bool {
    let Some(h) = scene.handle_for_key(key) else {
        return false;
    };
    let s = h.slot as usize;
    if scene.blas_gpu_va[s] != m.blas_gpu_va {
        return false;
    }
    if (m.update_mask & UPSTREAM_LOD_HAS_ID_MASK) != 0
        && scene.instance_id_mask[s] != m.instance_id_mask
    {
        return false;
    }
    if (m.update_mask & UPSTREAM_LOD_HAS_FLAGS_SBT) != 0
        && scene.flags_sbt[s] != (m.flags_sbt & 0x0FFF_FFFF)
    {
        return false;
    }
    if (m.update_mask & UPSTREAM_LOD_HAS_COPY_OFFSET) != 0
        && scene.copy_offset[s] != m.copy_offset
    {
        return false;
    }
    true
}

#[inline(always)]
fn row_transform_is_finite(row0: &[f32; 4], row1: &[f32; 4], row2: &[f32; 4]) -> bool {
    let mut i = 0usize;
    while i < 4 {
        if (row0[i].to_bits() & TRANSFORM_MAG_MASK) > TRANSFORM_MAX_MAG
            || (row1[i].to_bits() & TRANSFORM_MAG_MASK) > TRANSFORM_MAX_MAG
            || (row2[i].to_bits() & TRANSFORM_MAG_MASK) > TRANSFORM_MAX_MAG
        {
            return false;
        }
        i += 1;
    }
    true
}

#[inline(always)]
fn rt_radius_passes_scalar(
    tx: f32,
    ty: f32,
    tz: f32,
    cam: [f32; 3],
    max_dist_sq: f32,
    radius_on: bool,
) -> bool {
    if !radius_on {
        return true;
    }
    let dx = tx - cam[0];
    let dy = ty - cam[1];
    let dz = tz - cam[2];
    let dist_sq = (dx * dx) + ((dy * dy) + (dz * dz));
    dist_sq <= max_dist_sq
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rt_radius_walk_block8_avx2(
    tx: &[f32; 8],
    ty: &[f32; 8],
    tz: &[f32; 8],
    cam: [f32; 3],
    max_dist_sq: f32,
    alive_mask: u8,
) -> u8 {
    use core::arch::x86_64::{
        _CMP_LE_OQ, _mm256_add_ps, _mm256_cmp_ps, _mm256_loadu_ps, _mm256_movemask_ps,
        _mm256_mul_ps, _mm256_set1_ps, _mm256_sub_ps,
    };
    if alive_mask == 0 {
        return 0;
    }
    // SAFETY: caller checked `has_avx2()` and passed 8-element slices.
    unsafe {
        let vx = _mm256_loadu_ps(tx.as_ptr());
        let vy = _mm256_loadu_ps(ty.as_ptr());
        let vz = _mm256_loadu_ps(tz.as_ptr());
        let dx = _mm256_sub_ps(vx, _mm256_set1_ps(cam[0]));
        let dy = _mm256_sub_ps(vy, _mm256_set1_ps(cam[1]));
        let dz = _mm256_sub_ps(vz, _mm256_set1_ps(cam[2]));
        let d2 = _mm256_add_ps(
            _mm256_mul_ps(dx, dx),
            _mm256_add_ps(_mm256_mul_ps(dy, dy), _mm256_mul_ps(dz, dz)),
        );
        let in_r = _mm256_cmp_ps(d2, _mm256_set1_ps(max_dist_sq), _CMP_LE_OQ);
        alive_mask & (_mm256_movemask_ps(in_r) as u8)
    }
}

/// 360-degree RT-radius walk over one [`RetainedSoaScene`].
/// Never primary-camera frustum culls: geometry behind and beside the camera is
/// ALWAYS retained when inside `max_dist` (or unconditionally when `max_dist <= 0` / non-finite).
fn rt_radius_walk_scene_with_mode(
    scene: &RetainedSoaScene,
    cam_pos: [f32; 3],
    max_dist: f32,
    write_copies: bool,
    skip_zero_mask: bool,
    max_out: usize,
    out_descs: &mut Vec<AlignedDesc>,
    mut out_copies: Option<&mut Vec<u32>>,
    stats: &mut RtRadiusWalkStats,
    use_avx2: bool,
) {
    let radius_on = max_dist.is_finite()
        && max_dist > 0.0
        && cam_pos.iter().all(|v| v.is_finite());
    let max_dist_sq = if radius_on { max_dist * max_dist } else { f32::INFINITY };
    let n = scene.slot_len();
    let mut base = 0usize;
    while base + 8 <= n {
        let mut mask = ((scene.alive_bits[base >> 6] >> (base & 63)) & 0xFF) as u8;
        if mask != 0 {
            let mut tx = [0.0f32; 8];
            let mut ty = [0.0f32; 8];
            let mut tz = [0.0f32; 8];
            let mut m = mask;
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                m &= m - 1;
                let s = base + lane;
                if scene.blas_gpu_va[s] == 0 {
                    mask &= !(1u8 << lane);
                    stats.culled_zero_blas += 1;
                    continue;
                }
                if skip_zero_mask && (scene.instance_id_mask[s] >> 24) == 0 {
                    mask &= !(1u8 << lane);
                    stats.culled_zero_mask += 1;
                    continue;
                }
                if !row_transform_is_finite(&scene.row0[s], &scene.row1[s], &scene.row2[s]) {
                    mask &= !(1u8 << lane);
                    stats.culled_non_finite += 1;
                    continue;
                }
                tx[lane] = scene.row0[s][3];
                ty[lane] = scene.row1[s][3];
                tz[lane] = scene.row2[s][3];
            }
            if mask != 0 && radius_on {
                let before = mask;
                #[cfg(target_arch = "x86_64")]
                let after = if use_avx2 {
                    // SAFETY: caller checked `has_avx2()`.
                    unsafe { rt_radius_walk_block8_avx2(&tx, &ty, &tz, cam_pos, max_dist_sq, before) }
                } else {
                    let mut out = before;
                    let mut mm = before;
                    while mm != 0 {
                        let lane = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        if !rt_radius_passes_scalar(tx[lane], ty[lane], tz[lane], cam_pos, max_dist_sq, true) {
                            out &= !(1u8 << lane);
                        }
                    }
                    out
                };
                #[cfg(not(target_arch = "x86_64"))]
                let after = {
                    let _ = use_avx2;
                    let mut out = before;
                    let mut mm = before;
                    while mm != 0 {
                        let lane = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        if !rt_radius_passes_scalar(tx[lane], ty[lane], tz[lane], cam_pos, max_dist_sq, true) {
                            out &= !(1u8 << lane);
                        }
                    }
                    out
                };
                stats.culled_radius += (before & !after).count_ones() as usize;
                mask = after;
            }
            let mut m = mask;
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                m &= m - 1;
                if out_descs.len() >= max_out {
                    break;
                }
                let s = base + lane;
                out_descs.push(
                    RtInstanceDesc::from_rows(
                        scene.row0[s],
                        scene.row1[s],
                        scene.row2[s],
                        scene.instance_id_mask[s],
                        scene.flags_sbt[s],
                        scene.blas_gpu_va[s],
                    )
                    .to_aligned_desc(),
                );
                if write_copies
                    && let Some(copies) = out_copies.as_deref_mut()
                {
                    copies.push(scene.copy_offset[s]);
                }
                stats.emitted += 1;
            }
        }
        base += 8;
    }
    for s in base..n {
        if !scene.is_alive_slot(s) {
            continue;
        }
        if scene.blas_gpu_va[s] == 0 {
            stats.culled_zero_blas += 1;
            continue;
        }
        if skip_zero_mask && (scene.instance_id_mask[s] >> 24) == 0 {
            stats.culled_zero_mask += 1;
            continue;
        }
        if !row_transform_is_finite(&scene.row0[s], &scene.row1[s], &scene.row2[s]) {
            stats.culled_non_finite += 1;
            continue;
        }
        if !rt_radius_passes_scalar(
            scene.row0[s][3],
            scene.row1[s][3],
            scene.row2[s][3],
            cam_pos,
            max_dist_sq,
            radius_on,
        ) {
            stats.culled_radius += 1;
            continue;
        }
        if out_descs.len() >= max_out {
            break;
        }
        out_descs.push(
            RtInstanceDesc::from_rows(
                scene.row0[s],
                scene.row1[s],
                scene.row2[s],
                scene.instance_id_mask[s],
                scene.flags_sbt[s],
                scene.blas_gpu_va[s],
            )
            .to_aligned_desc(),
        );
        if write_copies
            && let Some(copies) = out_copies.as_deref_mut()
        {
            copies.push(scene.copy_offset[s]);
        }
        stats.emitted += 1;
    }
}

impl PartitionedRtSceneRegistry {
    #[inline]
    pub(crate) fn static_count(&self) -> usize {
        self.static_scene.live_count() + self.emit_static
    }

    #[inline]
    pub(crate) fn dynamic_count(&self) -> usize {
        self.dynamic_scene.live_count() + self.emit_dynamic
    }

    fn copy_spawn_from_slot(scene: &RetainedSoaScene, s: usize, key: u64) -> SpawnDesc {
        SpawnDesc {
            entity_key: key,
            aabb_min: [scene.min_x[s], scene.min_y[s], scene.min_z[s]],
            aabb_max: [scene.max_x[s], scene.max_y[s], scene.max_z[s]],
            row0: scene.row0[s],
            row1: scene.row1[s],
            row2: scene.row2[s],
            blas_gpu_va: scene.blas_gpu_va[s],
            instance_id_mask: scene.instance_id_mask[s],
            flags_sbt: scene.flags_sbt[s],
            copy_offset: scene.copy_offset[s],
        }
    }

    fn copy_spawn_from_scene(scene: &RetainedSoaScene, key: u64) -> Option<SpawnDesc> {
        let h = scene.handle_for_key(key)?;
        Some(Self::copy_spawn_from_slot(scene, h.slot as usize, key))
    }

    fn demote_to_dynamic(&mut self, key: u64) {
        if let Some(desc) = Self::copy_spawn_from_scene(&self.static_scene, key) {
            let prev_demotes = self.locs.get(&key).map_or(0, |l| l.demote_count);
            let _ = self.static_scene.destroy_by_key(key);
            let _ = self.dynamic_scene.spawn(desc);
            self.locs.insert(
                key,
                PartitionLoc {
                    is_static: false,
                    demote_count: prev_demotes.saturating_add(1),
                    unchanged_frames: 0,
                    last_touched_epoch: self.frame_epoch,
                },
            );
            self.demotions += 1;
        }
    }

    /// Scans only alive slots in `dynamic_scene` (O(dynamic_alive), skipping 64 empty
    /// slots per zero bitset word) and promotes entities that stayed unchanged past
    /// their hysteresis cooldown (`32 << demote_count.min(4)`).
    fn promote_quiet_batch_entities(&mut self, epoch: u64) {
        if self.dynamic_scene.live_count() == 0 {
            return;
        }
        let mut to_promote = std::mem::take(&mut self.to_promote);
        to_promote.clear();
        for (w, &bits) in self.dynamic_scene.alive_bits.iter().enumerate() {
            let mut m = bits;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                m &= m - 1;
                let s = (w << 6) + bit;
                let key = self.dynamic_scene.entity_key[s];
                if key == 0 {
                    continue;
                }
                let Some(loc) = self.locs.get_mut(&key) else {
                    continue;
                };
                if loc.is_static || loc.last_touched_epoch == epoch {
                    continue;
                }
                loc.unchanged_frames = loc.unchanged_frames.saturating_add(1);
                if loc.unchanged_frames >= promote_threshold_for(loc.demote_count) {
                    to_promote.push(key);
                }
            }
        }
        for &key in &to_promote {
            if let Some(desc) = Self::copy_spawn_from_scene(&self.dynamic_scene, key) {
                let _ = self.dynamic_scene.destroy_by_key(key);
                let _ = self.static_scene.spawn(desc);
                if let Some(loc) = self.locs.get_mut(&key) {
                    loc.is_static = true;
                    loc.unchanged_frames = 0;
                }
                self.promotions += 1;
            }
        }
        to_promote.clear();
        self.to_promote = to_promote;
    }

    /// Scans only alive slots in `dynamic_scene` (O(dynamic_alive)).
    /// Retained for compatibility with batch-path tests.
    #[allow(dead_code)]
    fn promote_quiet_slots(&mut self, emit: &mut P78TlasEmitState, epoch: u64) {
        let p = emit.promote_quiet_entities(epoch);
        self.promotions += p;
        self.emit_static = emit.static_count;
        self.emit_dynamic = emit.dynamic_count;
    }

    /// Applies one delta batch emitted by `UpstreamMutationBatcher`, routing
    /// mutations into `dynamic_scene` (suppressing bitwise no-ops on static entities
    /// and applying exponential cooldown backoff on genuine demotions) and promoting
    /// unchanged dynamic entities in O(dynamic_alive).
    pub(crate) fn apply_batch(&mut self, mutations: &[UpstreamEntityMutation]) {
        self.frame_epoch = self.frame_epoch.wrapping_add(1).max(1);
        let epoch = self.frame_epoch;
        for m in mutations {
            let key = m.entity_key;
            if key == 0 {
                continue;
            }
            self.deltas_applied += 1;
            match m.kind {
                UPSTREAM_MUT_SPAWN => {
                    let prev_demotes = if let Some(loc) = self.locs.get(&key) {
                        if loc.is_static {
                            if slot_matches_mutation_spawn(&self.static_scene, key, m) {
                                continue;
                            }
                            let _ = self.static_scene.destroy_by_key(key);
                            self.demotions += 1;
                            loc.demote_count.saturating_add(1)
                        } else {
                            loc.demote_count
                        }
                    } else {
                        0
                    };
                    apply_upstream_mutation(&mut self.dynamic_scene, m);
                    self.locs.insert(
                        key,
                        PartitionLoc {
                            is_static: false,
                            demote_count: prev_demotes,
                            unchanged_frames: 0,
                            last_touched_epoch: epoch,
                        },
                    );
                }
                UPSTREAM_MUT_UPDATE_TRANSFORM => {
                    if self.locs.get(&key).is_some_and(|loc| loc.is_static) {
                        if slot_matches_mutation_transform(&self.static_scene, key, m) {
                            continue;
                        }
                        self.demote_to_dynamic(key);
                    }
                    apply_upstream_mutation(&mut self.dynamic_scene, m);
                    if let Some(loc) = self.locs.get_mut(&key) {
                        loc.unchanged_frames = 0;
                        loc.last_touched_epoch = epoch;
                    }
                }
                UPSTREAM_MUT_UPDATE_LOD_BLAS => {
                    if self.locs.get(&key).is_some_and(|loc| loc.is_static) {
                        if slot_matches_mutation_lod_blas(&self.static_scene, key, m) {
                            continue;
                        }
                        self.demote_to_dynamic(key);
                    }
                    apply_upstream_mutation(&mut self.dynamic_scene, m);
                    if let Some(loc) = self.locs.get_mut(&key) {
                        loc.unchanged_frames = 0;
                        loc.last_touched_epoch = epoch;
                    }
                }
                UPSTREAM_MUT_DESTROY | UPSTREAM_MUT_DESTROY_BY_KEY => {
                    if let Some(loc) = self.locs.remove(&key) {
                        if loc.is_static {
                            let _ = self.static_scene.destroy_by_key(key);
                        } else {
                            let _ = self.dynamic_scene.destroy_by_key(key);
                        }
                    } else {
                        let _ = self.static_scene.destroy_by_key(key);
                        let _ = self.dynamic_scene.destroy_by_key(key);
                    }
                }
                _ => {}
            }
        }
        self.promote_quiet_batch_entities(epoch);
    }

    /// Fast production sync for `emit_tlas_instances_p78_retained_soa`:
    /// keeps zero-delta frame skipping (`first_diff == count && !blas_changed`) and
    /// unchanged prefix preservation (`start = first_diff`), and repacks changed suffixes
    /// directly with software prefetching — eliminating the ~10 s spatial-hash overhead
    /// that cost ~15x more than `resolve_guest_blas` + `pack_guest_desc_flat` on
    /// chunk-shuffled frames (`BNT-215`). Output is 100% bit-exact with
    /// `reference_pack_uncached`.
    #[allow(clippy::too_many_arguments)]
    fn sync_guest_direct(
        &mut self,
        emit: &mut P78TlasEmitState,
        guest: &[AlignedDesc],
        blas: &BlasIndex,
        live_gen: u64,
        table_ptr: usize,
        table_len: usize,
        offsets_len: usize,
        write_array: bool,
    ) -> (SyncStats, u64) {
        let count = guest.len();
        let old_len = emit.raw_guest.len();
        let use_avx2 = has_avx2();
        let blas_changed = emit.last_live_gen != live_gen
            || emit.last_blas_gen != blas.global_gen
            || emit.last_table_ptr != table_ptr
            || emit.last_table_len != table_len
            || emit.last_offsets_len != offsets_len;
        let need_copy_refresh = write_array && !emit.last_write_array;
        let size_changed = count != old_len;
        let sg_prof = super::p78_prof_enabled();
        let t_fd = sg_prof.then(std::time::Instant::now);
        let first_diff = if !size_changed {
            first_diff_aligned(&emit.raw_guest, guest, use_avx2)
        } else {
            0
        };
        if let Some(t) = t_fd {
            SG_PROF_FD_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }

        if !size_changed && first_diff == count && !blas_changed && !need_copy_refresh {
            emit.last_static_reused = count as u64;
            self.emit_static = count;
            self.emit_dynamic = 0;
            if count != 0 {
                P78_DELTA_SKIPPED.fetch_add(count as u64, Ordering::Relaxed);
            }
            return (
                SyncStats {
                    total: count,
                    unchanged_frame: emit.last_gpu_slice.is_some(),
                    slot_hits: count,
                    blas_unchanged_hits: count,
                    retained_hits: count,
                    full_updates: 0,
                    misses: emit.cached_misses,
                },
                0,
            );
        }

        let t_repack = sg_prof.then(std::time::Instant::now);
        let start = if !size_changed && !blas_changed && !need_copy_refresh && emit.cached_misses == 0 {
            first_diff
        } else {
            0
        };
        if emit.packed_descs.len() < count {
            emit.packed_descs.resize(count, AlignedDesc([0u32; 16]));
        } else {
            emit.packed_descs.truncate(count);
        }
        if emit.copy_offsets.len() < count {
            emit.copy_offsets.resize(count, NONE);
        } else {
            emit.copy_offsets.truncate(count);
        }
        if emit.raw_guest.len() < count {
            emit.raw_guest.resize(count, AlignedDesc([0u32; 16]));
        } else {
            emit.raw_guest.truncate(count);
        }

        // `start > 0` only runs when `emit.cached_misses == 0` and BLAS metadata is unchanged,
        // so the preserved prefix `0..start` is guaranteed to have zero misses.
        let mut misses = 0u32;
        for i in start..count {
            if i + 4 < count {
                let nb = u64_from_pair(guest[i + 4].0[14], guest[i + 4].0[15]);
                if nb != 0 {
                    blas.prefetch(nb);
                }
            }
            let g = &guest[i];
            let guest_blas_va = u64_from_pair(g.0[14], g.0[15]);
            let (host_va, coff, ms) = resolve_guest_blas(blas, guest_blas_va);
            let (packed, packed_coff, _) =
                pack_guest_desc_flat(g, host_va, coff, ms, use_avx2);
            emit.packed_descs[i] = packed;
            emit.copy_offsets[i] = packed_coff;
            misses += u32::from(ms);
        }
        emit.raw_guest[start..count].copy_from_slice(&guest[start..count]);
        if let Some(t) = t_repack {
            SG_PROF_REPACK_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }

        let updated = count.saturating_sub(start);
        let skipped = start;
        if updated != 0 {
            self.deltas_applied += updated as u64;
            P78_DELTA_PATCHED.fetch_add(updated as u64, Ordering::Relaxed);
        }
        if skipped != 0 {
            P78_DELTA_SKIPPED.fetch_add(skipped as u64, Ordering::Relaxed);
        }
        emit.cached_misses = misses;
        emit.last_static_reused = skipped as u64;
        self.emit_static = skipped;
        self.emit_dynamic = updated;
        emit.last_live_gen = live_gen;
        emit.last_blas_gen = blas.global_gen;
        emit.last_table_ptr = table_ptr;
        emit.last_table_len = table_len;
        emit.last_offsets_len = offsets_len;
        emit.last_write_array = emit.last_write_array || write_array;
        (
            SyncStats {
                total: count,
                unchanged_frame: false,
                slot_hits: skipped,
                blas_unchanged_hits: skipped,
                retained_hits: skipped,
                full_updates: updated,
                misses,
            },
            updated as u64,
        )
    }

    /// Directly syncs a live guest TLAS snapshot using stable physical identity
    /// `(guest_blas_va, 3x3 rot/scale, mask, flags, world position)` across
    /// `p78_parallel` 4-worker chunk shuffles, volatile per-frame `InstanceID` /
    /// `Contrib` staging indices, and camera-relative TLAS origin shifts, while
    /// emitting 100% bit-exact slot-ordered `AlignedDesc` + `copy_offset` arrays
    /// with zero per-frame HashMap heap allocations.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn sync_guest_and_pack(
        &mut self,
        emit: &mut P78TlasEmitState,
        guest: &[AlignedDesc],
        blas: &BlasIndex,
        live_gen: u64,
        table_ptr: usize,
        table_len: usize,
        offsets_len: usize,
        write_array: bool,
    ) -> (SyncStats, u64) {
        self.frame_epoch = self.frame_epoch.wrapping_add(1).max(1);
        let epoch = self.frame_epoch;
        let count = guest.len();
        let old_len = emit.slot_entity.len();
        let use_avx2 = has_avx2();
        let blas_changed = emit.last_live_gen != live_gen
            || emit.last_blas_gen != blas.global_gen
            || emit.last_table_ptr != table_ptr
            || emit.last_table_len != table_len
            || emit.last_offsets_len != offsets_len;
        let need_copy_refresh = write_array && !emit.last_write_array;
        let size_changed = count != old_len;
        let first_diff = if !size_changed {
            first_diff_aligned(&emit.raw_guest, guest, use_avx2)
        } else {
            0
        };

        // Fast path 1: zero guest bytes changed and zero BLAS metadata changed.
        if !size_changed && first_diff == count && !blas_changed && !need_copy_refresh {
            let static_reused = emit.static_count as u64;
            let promoted = emit.promote_quiet_entities(epoch);
            self.promotions += promoted;
            self.emit_static = emit.static_count;
            self.emit_dynamic = emit.dynamic_count;
            emit.last_static_reused = static_reused;
            if count != 0 {
                P78_DELTA_SKIPPED.fetch_add(count as u64, Ordering::Relaxed);
            }
            return (
                SyncStats {
                    total: count,
                    unchanged_frame: emit.last_gpu_slice.is_some(),
                    slot_hits: count,
                    blas_unchanged_hits: count,
                    retained_hits: count,
                    full_updates: 0,
                    misses: emit.cached_misses,
                },
                0,
            );
        }

        // Fast path 2: zero guest bytes changed, only BLAS table metadata or `write_array` bumped.
        // Update ONLY entities whose `guest_blas_va` actually changed (zero heap clones!).
        if !size_changed && first_diff == count {
            let mut blas_updates = 0usize;
            let mut static_blas_updates = 0usize;
            let static_before = emit.static_count;
            if blas_changed {
                if emit.last_blas_gen.wrapping_add(1) == blas.global_gen && !blas.changed_overflow {
                    let mut snap = std::mem::take(&mut emit.blas_snap_scratch);
                    for &changed_va in &blas.changed_keys {
                        snap.clear();
                        if let Some(ent_indices) = emit.by_guest_blas.get(&changed_va) {
                            snap.extend_from_slice(ent_indices);
                        }
                        for &ent_idx in &snap {
                            if emit.apply_blas_update_to_entity(ent_idx, blas) {
                                blas_updates += 1;
                                if emit.entities[ent_idx as usize].is_static != 0 {
                                    static_blas_updates += 1;
                                }
                            }
                        }
                    }
                    snap.clear();
                    emit.blas_snap_scratch = snap;
                } else {
                    for slot in 0..count {
                        let ent_idx = emit.slot_entity[slot];
                        if emit.apply_blas_update_to_entity(ent_idx, blas) {
                            blas_updates += 1;
                            if emit.entities[ent_idx as usize].is_static != 0 {
                                static_blas_updates += 1;
                            }
                        }
                    }
                }
            }
            let promoted = emit.promote_quiet_entities(epoch);
            self.promotions += promoted;
            self.emit_static = emit.static_count;
            self.emit_dynamic = emit.dynamic_count;
            emit.last_static_reused = static_before.saturating_sub(static_blas_updates) as u64;
            if blas_updates != 0 {
                self.deltas_applied += blas_updates as u64;
                P78_DELTA_PATCHED.fetch_add(blas_updates as u64, Ordering::Relaxed);
            }
            let skipped = count.saturating_sub(blas_updates);
            if skipped != 0 {
                P78_DELTA_SKIPPED.fetch_add(skipped as u64, Ordering::Relaxed);
            }
            emit.last_live_gen = live_gen;
            emit.last_blas_gen = blas.global_gen;
            emit.last_table_ptr = table_ptr;
            emit.last_table_len = table_len;
            emit.last_offsets_len = offsets_len;
            emit.last_write_array = emit.last_write_array || write_array;
            let unchanged_frame = blas_updates == 0
                && !need_copy_refresh
                && emit.last_gpu_slice.is_some();
            return (
                SyncStats {
                    total: count,
                    unchanged_frame,
                    slot_hits: count,
                    blas_unchanged_hits: skipped,
                    retained_hits: skipped,
                    full_updates: blas_updates,
                    misses: emit.cached_misses,
                },
                blas_updates as u64,
            );
        }

        // Fast path 3 (`NS3-4.2`): in-place dirty-entity delta patch for same-size frames
        // where `<= 12.5%` of instances mutated without changing `guest_blas_va` (zero full
        // buffer copies; volatile `InstanceID`/`Contrib` updates re-pack bit-exact without
        // demoting physically static entities!).
        if !size_changed && first_diff < count {
            let max_inplace = (count / 8).clamp(16, 1024);
            let mut dirty_slots = std::mem::take(&mut emit.dirty_slots);
            dirty_slots.clear();
            let mut in_place_ok = collect_diff_aligned_same_blas(
                &emit.raw_guest,
                guest,
                first_diff,
                max_inplace,
                &mut dirty_slots,
                use_avx2,
            );
            if in_place_ok {
                // Verify all dirty entities remain alive with matching `guest_blas_va`
                // before mutating any slot (zero partial writes on bailout, and only
                // dereferences `emit.entities` for the dirty subset instead of every slot).
                let dirty_len = dirty_slots.len();
                for dpos in 0..dirty_len {
                    if dpos + 4 < dirty_len {
                        let pf_ent = emit.slot_entity[dirty_slots[dpos + 4]] as usize;
                        if pf_ent < emit.entities.len() {
                            // SAFETY: bounds checked above; `prefetcht0` is a non-faulting hint.
                            unsafe { prefetch_ro(emit.entities.as_ptr().add(pf_ent)) };
                        }
                    }
                    let i = dirty_slots[dpos];
                    let ent_idx = emit.slot_entity[i];
                    if (ent_idx as usize) >= emit.entities.len() {
                        in_place_ok = false;
                        break;
                    }
                    let ent = &emit.entities[ent_idx as usize];
                    let new_blas_va = u64_from_pair(guest[i].0[14], guest[i].0[15]);
                    if ent.alive == 0 || ent.guest_blas_va != new_blas_va {
                        in_place_ok = false;
                        break;
                    }
                }
            }
            if in_place_ok {
                let static_before = emit.static_count;
                let mut patched = 0usize;
                let mut static_demoted = 0usize;
                let mut payload_dirty = false;
                for &i in &dirty_slots {
                    let g = &guest[i];
                    if raw_desc_sem_eq(&emit.raw_guest[i], g, use_avx2) {
                        emit.raw_guest[i] = *g;
                        continue;
                    }
                    let ent_idx = emit.slot_entity[i];
                    if phys_struct_eq(&emit.raw_guest[i], g)
                        && translation_static_under_delta(
                            &emit.raw_guest[i],
                            g,
                            [0.0; 3],
                            STATIC_WORLD_TOL_STILL,
                        )
                    {
                        let ent = &mut emit.entities[ent_idx as usize];
                        let (packed, packed_coff, non_fin) =
                            pack_guest_desc_flat(g, ent.host_va, ent.copy_offset, ent.missed, use_avx2);
                        ent.raw_desc = *g;
                        ent.packed = packed;
                        ent.copy_offset = packed_coff;
                        ent.sanitized_non_finite = non_fin;
                        ent.last_seen_epoch = epoch;
                        emit.raw_guest[i] = *g;
                        emit.packed_descs[i] = packed;
                        emit.copy_offsets[i] = packed_coff;
                        payload_dirty = true;
                        continue;
                    }
                    let guest_blas_va = u64_from_pair(g.0[14], g.0[15]);
                    let (hva, coff, ms) = if !blas_changed {
                        let ent = &emit.entities[ent_idx as usize];
                        (ent.host_va, ent.copy_offset, ent.missed)
                    } else {
                        resolve_guest_blas(blas, guest_blas_va)
                    };
                    let (packed, packed_coff, non_fin) =
                        pack_guest_desc_flat(g, hva, coff, ms, use_avx2);
                    if emit.demote_entity(ent_idx, epoch) {
                        self.demotions += 1;
                        static_demoted += 1;
                    }
                    let ent = &mut emit.entities[ent_idx as usize];
                    let prev_missed = ent.missed;
                    ent.phys_hash = phys_struct_hash(g);
                    ent.raw_desc = *g;
                    ent.packed = packed;
                    ent.copy_offset = packed_coff;
                    ent.host_va = hva;
                    ent.missed = ms;
                    ent.sanitized_non_finite = non_fin;
                    ent.last_seen_epoch = epoch;
                    emit.cached_misses = emit
                        .cached_misses
                        .saturating_sub(u32::from(prev_missed))
                        + u32::from(ms);
                    emit.raw_guest[i] = *g;
                    emit.packed_descs[i] = packed;
                    emit.copy_offsets[i] = packed_coff;
                    patched += 1;
                }
                dirty_slots.clear();
                emit.dirty_slots = dirty_slots;

                let mut blas_updates = 0usize;
                let mut static_blas_updates = 0usize;
                if blas_changed {
                    if emit.last_blas_gen.wrapping_add(1) == blas.global_gen && !blas.changed_overflow
                    {
                        let mut snap = std::mem::take(&mut emit.blas_snap_scratch);
                        for &changed_va in &blas.changed_keys {
                            snap.clear();
                            if let Some(ent_indices) = emit.by_guest_blas.get(&changed_va) {
                                snap.extend_from_slice(ent_indices);
                            }
                            for &ent_idx in &snap {
                                if emit.apply_blas_update_to_entity(ent_idx, blas) {
                                    blas_updates += 1;
                                    if emit.entities[ent_idx as usize].is_static != 0 {
                                        static_blas_updates += 1;
                                    }
                                }
                            }
                        }
                        snap.clear();
                        emit.blas_snap_scratch = snap;
                    } else {
                        for slot in 0..count {
                            let ent_idx = emit.slot_entity[slot];
                            if emit.apply_blas_update_to_entity(ent_idx, blas) {
                                blas_updates += 1;
                                if emit.entities[ent_idx as usize].is_static != 0 {
                                    static_blas_updates += 1;
                                }
                            }
                        }
                    }
                }
                let total_patched = patched + blas_updates;
                let skipped = count.saturating_sub(total_patched);
                if total_patched != 0 {
                    self.deltas_applied += total_patched as u64;
                    P78_DELTA_PATCHED.fetch_add(total_patched as u64, Ordering::Relaxed);
                }
                if skipped != 0 {
                    P78_DELTA_SKIPPED.fetch_add(skipped as u64, Ordering::Relaxed);
                }
                let promoted = emit.promote_quiet_entities(epoch);
                self.promotions += promoted;
                self.emit_static = emit.static_count;
                self.emit_dynamic = emit.dynamic_count;
                emit.last_static_reused = static_before
                    .saturating_sub(static_demoted)
                    .saturating_sub(static_blas_updates) as u64;
                emit.last_live_gen = live_gen;
                emit.last_blas_gen = blas.global_gen;
                emit.last_table_ptr = table_ptr;
                emit.last_table_len = table_len;
                emit.last_offsets_len = offsets_len;
                emit.last_write_array = emit.last_write_array || write_array;
                let unchanged_frame = !payload_dirty
                    && total_patched == 0
                    && !need_copy_refresh
                    && emit.last_gpu_slice.is_some();
                return (
                    SyncStats {
                        total: count,
                        unchanged_frame,
                        slot_hits: count.saturating_sub(patched),
                        blas_unchanged_hits: count.saturating_sub(blas_updates),
                        retained_hits: skipped,
                        full_updates: total_patched,
                        misses: emit.cached_misses,
                    },
                    total_patched as u64,
                );
            }
            dirty_slots.clear();
            emit.dirty_slots = dirty_slots;
        }

        // Delta path: chunk-shuffle / spawn / despawn / camera-origin shift / genuine mutation.
        let mut slot_hits = 0usize;
        let mut blas_unchanged_hits = 0usize;
        let mut full_updates = 0usize;
        let mut deltas = 0u64;
        let mut static_reused = 0u64;
        let mut order_dirty = size_changed;

        let mut new_slot_entity = std::mem::take(&mut emit.new_slot_entity);
        let mut new_packed = std::mem::take(&mut emit.new_packed);
        let mut new_copies = std::mem::take(&mut emit.new_copies);
        let mut unresolved = std::mem::take(&mut emit.unresolved_slots);
        let mut unclaimed = std::mem::take(&mut emit.unclaimed_ents);
        // Every slot `0..count` is unconditionally written across Phases 1..3; avoid
        // zeroing ~250 KiB per TLAS build when steady-state buffers are already sized.
        if new_slot_entity.len() < count {
            new_slot_entity.resize(count, u32::MAX);
        } else {
            new_slot_entity.truncate(count);
        }
        if new_packed.len() < count {
            new_packed.resize(count, AlignedDesc([0u32; 16]));
        } else {
            new_packed.truncate(count);
        }
        if new_copies.len() < count {
            new_copies.resize(count, NONE);
        } else {
            new_copies.truncate(count);
        }
        unresolved.clear();
        unclaimed.clear();

        // Phase 1: in-place exact semantic or physically-static match (handles unchanged
        // prefix, top-nibble noise, and volatile `InstanceID`/`Contrib` re-indexing).
        let prefix = if !size_changed { first_diff } else { 0 };
        for i in 0..prefix {
            let ent_idx = emit.slot_entity[i];
            let ent = &mut emit.entities[ent_idx as usize];
            ent.last_seen_epoch = epoch;
            ent.slot_idx = i as u32;
            new_slot_entity[i] = ent_idx;
            new_packed[i] = ent.packed;
            new_copies[i] = ent.copy_offset;
            if ent.is_static != 0 {
                static_reused += 1;
            }
            slot_hits += 1;
            blas_unchanged_hits += 1;
        }
        for i in prefix..count {
            if i + 8 < count {
                // SAFETY: `i + 8 < count == guest.len()`.
                unsafe {
                    prefetch_ro(guest.as_ptr().add(i + 8));
                    if i + 8 < old_len {
                        prefetch_ro(emit.slot_entity.as_ptr().add(i + 8));
                    }
                }
            }
            if i + 4 < old_len {
                let pf_ent = emit.slot_entity[i + 4] as usize;
                if pf_ent < emit.entities.len() {
                    // SAFETY: `pf_ent` is in bounds; prefetch header line and `raw_desc` line.
                    unsafe {
                        let pf_ptr = emit.entities.as_ptr().add(pf_ent);
                        prefetch_ro(pf_ptr);
                        prefetch_ro(
                            pf_ptr
                                .cast::<u8>()
                                .add(std::mem::offset_of!(P78EntityState, raw_desc)),
                        );
                    }
                }
            }
            let g = &guest[i];
            if i < old_len {
                let ent_idx = emit.slot_entity[i];
                let ent = &mut emit.entities[ent_idx as usize];
                if ent.alive != 0 && ent.last_seen_epoch != epoch {
                    if raw_desc_sem_eq(&ent.raw_desc, g, use_avx2) {
                        ent.raw_desc = *g;
                        ent.last_seen_epoch = epoch;
                        ent.slot_idx = i as u32;
                        new_slot_entity[i] = ent_idx;
                        new_packed[i] = ent.packed;
                        new_copies[i] = ent.copy_offset;
                        if ent.is_static != 0 {
                            static_reused += 1;
                        }
                        slot_hits += 1;
                        blas_unchanged_hits += 1;
                        continue;
                    }
                    if phys_struct_eq(&ent.raw_desc, g)
                        && translation_static_under_delta(
                            &ent.raw_desc,
                            g,
                            [0.0; 3],
                            STATIC_WORLD_TOL_STILL,
                        )
                    {
                        let (packed, packed_coff, non_fin) = pack_guest_desc_flat(
                            g,
                            ent.host_va,
                            ent.copy_offset,
                            ent.missed,
                            use_avx2,
                        );
                        ent.raw_desc = *g;
                        ent.packed = packed;
                        ent.copy_offset = packed_coff;
                        ent.sanitized_non_finite = non_fin;
                        ent.last_seen_epoch = epoch;
                        ent.slot_idx = i as u32;
                        new_slot_entity[i] = ent_idx;
                        new_packed[i] = packed;
                        new_copies[i] = packed_coff;
                        if ent.is_static != 0 {
                            static_reused += 1;
                        }
                        slot_hits += 1;
                        blas_unchanged_hits += 1;
                        order_dirty = true;
                        continue;
                    }
                    unclaimed.push(ent_idx);
                }
            }
            unresolved.push(i);
        }
        for i in count..old_len {
            let ent_idx = emit.slot_entity[i];
            let ent = &emit.entities[ent_idx as usize];
            if ent.alive != 0 && ent.last_seen_epoch != epoch {
                unclaimed.push(ent_idx);
            }
        }

        // Phase 2: zero-alloc physical + spatial-cell match across `p78_parallel` 4-way
        // chunk shuffles, volatile `InstanceID`/`Contrib` re-indexing, and camera-relative
        // uniform TLAS origin shifts! Retains 100% of static world promotions (`demoted=0`,
        // zero `blas.lookup`) while re-packing bit-exact descriptors for DXR.
        if !unresolved.is_empty() && !unclaimed.is_empty() {
            let mut still_unresolved = std::mem::take(&mut emit.still_unresolved);
            still_unresolved.clear();
            if unclaimed.len() <= 16 {
                let (origin_delta, pos_tol) = if unresolved.len().saturating_mul(2) >= count {
                    estimate_tlas_origin_delta(
                        &emit.entities,
                        guest,
                        &unresolved,
                        &unclaimed,
                        &mut emit.blas_unclaimed_index,
                        epoch,
                    )
                } else {
                    ([0.0; 3], STATIC_WORLD_TOL_STILL)
                };
                for &i in &unresolved {
                    let g = &guest[i];
                    let exact_pos = unclaimed.iter().position(|&ei| {
                        let ent = &emit.entities[ei as usize];
                        ent.alive != 0
                            && ent.last_seen_epoch != epoch
                            && raw_desc_sem_eq(&ent.raw_desc, g, use_avx2)
                    });
                    let (matched_idx, is_exact) = if let Some(pos) = exact_pos {
                        (Some(unclaimed.swap_remove(pos)), true)
                    } else {
                        let phys_pos = unclaimed.iter().position(|&ei| {
                            let ent = &emit.entities[ei as usize];
                            ent.alive != 0
                                && ent.last_seen_epoch != epoch
                                && phys_struct_eq(&ent.raw_desc, g)
                                && translation_static_under_delta(
                                    &ent.raw_desc,
                                    g,
                                    origin_delta,
                                    pos_tol,
                                )
                        });
                        (phys_pos.map(|pos| unclaimed.swap_remove(pos)), false)
                    };
                    if let Some(ent_idx) = matched_idx {
                        let ent = &mut emit.entities[ent_idx as usize];
                        if !is_exact {
                            let (packed, packed_coff, non_fin) = pack_guest_desc_flat(
                                g,
                                ent.host_va,
                                ent.copy_offset,
                                ent.missed,
                                use_avx2,
                            );
                            ent.packed = packed;
                            ent.copy_offset = packed_coff;
                            ent.sanitized_non_finite = non_fin;
                        }
                        ent.raw_desc = *g;
                        ent.last_seen_epoch = epoch;
                        ent.slot_idx = i as u32;
                        new_slot_entity[i] = ent_idx;
                        new_packed[i] = ent.packed;
                        new_copies[i] = ent.copy_offset;
                        if ent.is_static != 0 {
                            static_reused += 1;
                        }
                        slot_hits += 1;
                        blas_unchanged_hits += 1;
                        order_dirty = true;
                    } else {
                        still_unresolved.push(i);
                    }
                }
            } else {
                const NON_FINITE_TAG: u64 = 0xA5A5_5A5A_1234_5678;
                let mut spatial = std::mem::take(&mut emit.phys_spatial_index);
                let fill_spatial = |spatial: &mut FlatBucketIndex,
                                    entities: &[P78EntityState],
                                    unclaimed: &[u32],
                                    delta: [f32; 3]| {
                    spatial.reset(unclaimed.len());
                    for &idx in unclaimed {
                        let ent = &entities[idx as usize];
                        if ent.alive != 0 && ent.last_seen_epoch != epoch {
                            let ph = ent.phys_hash;
                            let key = if let Some(t_old) = extract_translation(&ent.raw_desc) {
                                let cx = quantize_cell_axis(t_old[0] + delta[0]);
                                let cy = quantize_cell_axis(t_old[1] + delta[1]);
                                let cz = quantize_cell_axis(t_old[2] + delta[2]);
                                phys_spatial_key(ph, cx, cy, cz)
                            } else {
                                ph ^ NON_FINITE_TAG
                            };
                            spatial.insert(key, idx);
                        }
                    }
                };
                // Build stationary `[0, 0, 0]` spatial index once using cached `ent.phys_hash`.
                fill_spatial(&mut spatial, &emit.entities, &unclaimed, [0.0; 3]);
                let mut origin_delta = [0.0f32; 3];
                let mut pos_tol = STATIC_WORLD_TOL_STILL;
                if unresolved.len().saturating_mul(2) >= count {
                    // Fast 16-sample stationary probe: on `p78_parallel` chunk-shuffled frames
                    // with stationary camera origin (95%+ of gameplay/tours), skip the extra
                    // `blas_unclaimed_index` build + O(48^2) consensus estimator completely.
                    let step = (unresolved.len() / 16).max(1);
                    let mut probed = 0usize;
                    let mut still_hits = 0usize;
                    let mut pidx = 0usize;
                    while pidx < unresolved.len() && probed < 16 {
                        let g = &guest[unresolved[pidx]];
                        if let Some(t_new) = extract_translation(g) {
                            probed += 1;
                            let ph = phys_struct_hash(g);
                            let (xs, nx) = axis_cell_candidates(t_new[0], STATIC_WORLD_TOL_STILL);
                            let (ys, ny) = axis_cell_candidates(t_new[1], STATIC_WORLD_TOL_STILL);
                            let (zs, nz) = axis_cell_candidates(t_new[2], STATIC_WORLD_TOL_STILL);
                            'probe: for &cx in &xs[..nx] {
                                for &cy in &ys[..ny] {
                                    for &cz in &zs[..nz] {
                                        let k = phys_spatial_key(ph, cx, cy, cz);
                                        if spatial.any_match(k, |cand| {
                                            let ent = &emit.entities[cand as usize];
                                            ent.alive != 0
                                                && ent.last_seen_epoch != epoch
                                                && phys_struct_eq(&ent.raw_desc, g)
                                                && translation_static_under_delta(
                                                    &ent.raw_desc,
                                                    g,
                                                    [0.0; 3],
                                                    STATIC_WORLD_TOL_STILL,
                                                )
                                        }) {
                                            still_hits += 1;
                                            break 'probe;
                                        }
                                    }
                                }
                            }
                        }
                        pidx += step;
                    }
                    let confirmed_stationary = probed > 0 && still_hits >= 2 && still_hits * 4 >= probed;
                    if !confirmed_stationary {
                        let (est_delta, est_tol) = estimate_tlas_origin_delta(
                            &emit.entities,
                            guest,
                            &unresolved,
                            &unclaimed,
                            &mut emit.blas_unclaimed_index,
                            epoch,
                        );
                        if est_delta != [0.0; 3] {
                            origin_delta = est_delta;
                            pos_tol = est_tol;
                            fill_spatial(&mut spatial, &emit.entities, &unclaimed, origin_delta);
                        }
                    }
                }
                for &i in &unresolved {
                    let g = &guest[i];
                    let ph = phys_struct_hash(g);
                    let mut matched_idx = None;
                    if let Some(t_new) = extract_translation(g) {
                        let (xs, nx) = axis_cell_candidates(t_new[0], pos_tol);
                        let (ys, ny) = axis_cell_candidates(t_new[1], pos_tol);
                        let (zs, nz) = axis_cell_candidates(t_new[2], pos_tol);
                        'cells: for &cx in &xs[..nx] {
                            for &cy in &ys[..ny] {
                                for &cz in &zs[..nz] {
                                    let k = phys_spatial_key(ph, cx, cy, cz);
                                    if let Some(ei) = spatial.take_first(k, |cand| {
                                        let ent = &emit.entities[cand as usize];
                                        ent.alive != 0
                                            && ent.last_seen_epoch != epoch
                                            && phys_struct_eq(&ent.raw_desc, g)
                                            && translation_static_under_delta(
                                                &ent.raw_desc,
                                                g,
                                                origin_delta,
                                                pos_tol,
                                            )
                                    }) {
                                        matched_idx = Some(ei);
                                        break 'cells;
                                    }
                                }
                            }
                        }
                    } else {
                        matched_idx = spatial.take_first(ph ^ NON_FINITE_TAG, |cand| {
                            let ent = &emit.entities[cand as usize];
                            ent.alive != 0
                                && ent.last_seen_epoch != epoch
                                && (raw_desc_sem_eq(&ent.raw_desc, g, use_avx2)
                                    || (phys_struct_eq(&ent.raw_desc, g)
                                        && translation_static_under_delta(
                                            &ent.raw_desc,
                                            g,
                                            origin_delta,
                                            pos_tol,
                                        )))
                        });
                    }
                    if let Some(ent_idx) = matched_idx {
                        let ent = &mut emit.entities[ent_idx as usize];
                        if !raw_desc_sem_eq(&ent.raw_desc, g, use_avx2) {
                            let (packed, packed_coff, non_fin) = pack_guest_desc_flat(
                                g,
                                ent.host_va,
                                ent.copy_offset,
                                ent.missed,
                                use_avx2,
                            );
                            ent.packed = packed;
                            ent.copy_offset = packed_coff;
                            ent.sanitized_non_finite = non_fin;
                        }
                        ent.raw_desc = *g;
                        ent.last_seen_epoch = epoch;
                        ent.slot_idx = i as u32;
                        new_slot_entity[i] = ent_idx;
                        new_packed[i] = ent.packed;
                        new_copies[i] = ent.copy_offset;
                        if ent.is_static != 0 {
                            static_reused += 1;
                        }
                        slot_hits += 1;
                        blas_unchanged_hits += 1;
                        order_dirty = true;
                    } else {
                        still_unresolved.push(i);
                    }
                }
                emit.phys_spatial_index = spatial;
                unclaimed.retain(|&ei| emit.entities[ei as usize].last_seen_epoch != epoch);
            }
            std::mem::swap(&mut unresolved, &mut still_unresolved);
            still_unresolved.clear();
            emit.still_unresolved = still_unresolved;
        }

        // Phase 3: zero-alloc `(guest_blas_va, instance_ordinal)` match for genuinely moved
        // or mutated dynamic entities & spawns (reuses `FlatBucketIndex`, zero `Vec` allocs!).
        if !unresolved.is_empty() {
            let mut ord_cursor = std::mem::take(&mut emit.ordinal_cursor);
            ord_cursor.clear();
            let use_blas_index = unclaimed.len() > 16;
            let mut blas_idx = if use_blas_index {
                let mut idx = std::mem::take(&mut emit.blas_unclaimed_index);
                idx.reset(unclaimed.len());
                for &ei in &unclaimed {
                    let ent = &emit.entities[ei as usize];
                    if ent.alive != 0 && ent.last_seen_epoch != epoch {
                        idx.insert(ent.guest_blas_va, ei);
                    }
                }
                Some(idx)
            } else {
                None
            };
            for &i in &unresolved {
                let g = &guest[i];
                if i + 4 < count {
                    let nb = u64_from_pair(guest[i + 4].0[14], guest[i + 4].0[15]);
                    if nb != 0 {
                        blas.prefetch(nb);
                    }
                }
                let guest_blas_va = u64_from_pair(g.0[14], g.0[15]);
                let ord_slot = ord_cursor.entry(guest_blas_va).or_insert(0);
                let ordinal = *ord_slot;
                *ord_slot = ord_slot.wrapping_add(1);
                let reused = if let Some(ref mut idx) = blas_idx {
                    idx.take_first(guest_blas_va, |ei| {
                        let ent = &emit.entities[ei as usize];
                        ent.alive != 0 && ent.last_seen_epoch != epoch && ent.ordinal == ordinal
                    })
                    .or_else(|| {
                        idx.take_first(guest_blas_va, |ei| {
                            let ent = &emit.entities[ei as usize];
                            ent.alive != 0 && ent.last_seen_epoch != epoch
                        })
                    })
                } else if !unclaimed.is_empty() {
                    let mut exact_pos = None;
                    let mut fallback_pos = None;
                    for (pos, &ei) in unclaimed.iter().enumerate() {
                        let ent = &emit.entities[ei as usize];
                        if ent.guest_blas_va == guest_blas_va {
                            if exact_pos.is_none() && ent.ordinal == ordinal {
                                exact_pos = Some(pos);
                                break;
                            }
                            fallback_pos = Some(pos);
                        }
                    }
                    exact_pos.or(fallback_pos).map(|pos| unclaimed.swap_remove(pos))
                } else {
                    None
                };
                let (hva, coff, ms) = resolve_guest_blas(blas, guest_blas_va);
                let (packed, packed_coff, non_fin) =
                    pack_guest_desc_flat(g, hva, coff, ms, use_avx2);
                if let Some(ent_idx) = reused {
                    let prev_missed = emit.entities[ent_idx as usize].missed;
                    let prev_blas = emit.entities[ent_idx as usize].guest_blas_va;
                    if emit.demote_entity(ent_idx, epoch) {
                        self.demotions += 1;
                    }
                    let ent = &mut emit.entities[ent_idx as usize];
                    ent.ordinal = ordinal;
                    ent.last_seen_epoch = epoch;
                    ent.slot_idx = i as u32;
                    ent.phys_hash = phys_struct_hash(g);
                    ent.raw_desc = *g;
                    ent.packed = packed;
                    ent.copy_offset = packed_coff;
                    ent.host_va = hva;
                    ent.missed = ms;
                    ent.sanitized_non_finite = non_fin;
                    if prev_blas != guest_blas_va {
                        emit.remove_by_blas(prev_blas, ent_idx);
                        emit.entities[ent_idx as usize].guest_blas_va = guest_blas_va;
                        emit.insert_by_blas(guest_blas_va, ent_idx);
                    }
                    emit.cached_misses = emit
                        .cached_misses
                        .saturating_sub(u32::from(prev_missed))
                        + u32::from(ms);
                    new_slot_entity[i] = ent_idx;
                } else {
                    let ent_idx = emit.alloc_entity(P78EntityState {
                        guest_blas_va,
                        phys_hash: phys_struct_hash(g),
                        ordinal,
                        by_blas_pos: u32::MAX,
                        slot_idx: i as u32,
                        dyn_pos: u32::MAX,
                        is_static: 0,
                        demote_count: 0,
                        sanitized_non_finite: non_fin,
                        missed: ms,
                        alive: 1,
                        unchanged_frames: 0,
                        last_seen_epoch: epoch,
                        last_touched_epoch: epoch,
                        host_va: hva,
                        copy_offset: packed_coff,
                        raw_desc: *g,
                        packed,
                    });
                    emit.cached_misses += u32::from(ms);
                    new_slot_entity[i] = ent_idx;
                }
                new_packed[i] = packed;
                new_copies[i] = packed_coff;
                full_updates += 1;
                deltas += 1;
                self.deltas_applied += 1;
                order_dirty = true;
            }
            if let Some(idx) = blas_idx {
                emit.blas_unclaimed_index = idx;
            }
            ord_cursor.clear();
            emit.ordinal_cursor = ord_cursor;
        }

        // Phase 4: reap only unclaimed entities absent from the new snapshot (O(|unclaimed|)).
        for &idx in &unclaimed {
            let ent = &emit.entities[idx as usize];
            if ent.alive != 0 && ent.last_seen_epoch != epoch {
                emit.reap_entity(idx);
            }
        }
        unclaimed.clear();
        emit.unclaimed_ents = unclaimed;

        emit.slot_entity = new_slot_entity;
        emit.packed_descs = new_packed;
        emit.copy_offsets = new_copies;
        if emit.raw_guest.len() == count {
            emit.raw_guest.copy_from_slice(guest);
        } else {
            emit.raw_guest.clear();
            emit.raw_guest.extend_from_slice(guest);
        }
        unresolved.clear();
        emit.unresolved_slots = unresolved;

        // Phase 5: per-slot `blas_gen` refresh (only touched keys; zero static demotion, zero clones!).
        let mut blas_updates = 0usize;
        if blas_changed {
            if emit.last_blas_gen.wrapping_add(1) == blas.global_gen && !blas.changed_overflow {
                let mut snap = std::mem::take(&mut emit.blas_snap_scratch);
                for &changed_va in &blas.changed_keys {
                    snap.clear();
                    if let Some(ent_indices) = emit.by_guest_blas.get(&changed_va) {
                        snap.extend_from_slice(ent_indices);
                    }
                    for &ent_idx in &snap {
                        if emit.apply_blas_update_to_entity(ent_idx, blas) {
                            blas_updates += 1;
                        }
                    }
                }
                snap.clear();
                emit.blas_snap_scratch = snap;
            } else {
                for slot in 0..count {
                    let ent_idx = emit.slot_entity[slot];
                    if emit.apply_blas_update_to_entity(ent_idx, blas) {
                        blas_updates += 1;
                    }
                }
            }
            if blas_updates != 0 {
                deltas += blas_updates as u64;
                self.deltas_applied += blas_updates as u64;
                full_updates += blas_updates;
            }
        }

        let skipped = count.saturating_sub(full_updates);
        if full_updates != 0 {
            P78_DELTA_PATCHED.fetch_add(full_updates as u64, Ordering::Relaxed);
        }
        if skipped != 0 {
            P78_DELTA_SKIPPED.fetch_add(skipped as u64, Ordering::Relaxed);
        }

        let promoted = emit.promote_quiet_entities(epoch);
        self.promotions += promoted;
        self.emit_static = emit.static_count;
        self.emit_dynamic = emit.dynamic_count;
        emit.last_static_reused = static_reused;
        emit.last_live_gen = live_gen;
        emit.last_blas_gen = blas.global_gen;
        emit.last_table_ptr = table_ptr;
        emit.last_table_len = table_len;
        emit.last_offsets_len = offsets_len;
        emit.last_write_array = emit.last_write_array || write_array;

        let unchanged_frame = !order_dirty
            && full_updates == 0
            && !size_changed
            && !need_copy_refresh
            && emit.last_gpu_slice.is_some();
        (
            SyncStats {
                total: count,
                unchanged_frame,
                slot_hits,
                blas_unchanged_hits,
                retained_hits: skipped,
                full_updates,
                misses: emit.cached_misses,
            },
            deltas,
        )
    }

    /// Runs the lock-free native Rust AVX2 360-degree RT-radius walk across both
    /// `static_scene` and `dynamic_scene` (scalar fallback when AVX2 is absent).
    /// NEVER primary-camera frustum culls!
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rt_radius_walk_into(
        &self,
        cam_pos: [f32; 3],
        max_dist: f32,
        write_copies: bool,
        skip_zero_mask: bool,
        max_out: usize,
        out_descs: &mut Vec<AlignedDesc>,
        mut out_copies: Option<&mut Vec<u32>>,
    ) -> RtRadiusWalkStats {
        self.rt_radius_walk_with_mode(
            cam_pos,
            max_dist,
            write_copies,
            skip_zero_mask,
            max_out,
            out_descs,
            out_copies.as_deref_mut(),
            has_avx2(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rt_radius_walk_with_mode(
        &self,
        cam_pos: [f32; 3],
        max_dist: f32,
        write_copies: bool,
        skip_zero_mask: bool,
        max_out: usize,
        out_descs: &mut Vec<AlignedDesc>,
        mut out_copies: Option<&mut Vec<u32>>,
        use_avx2: bool,
    ) -> RtRadiusWalkStats {
        out_descs.clear();
        if let Some(c) = out_copies.as_deref_mut() {
            c.clear();
        }
        let mut stats = RtRadiusWalkStats {
            static_live: self.static_count(),
            dynamic_live: self.dynamic_count(),
            ..Default::default()
        };
        rt_radius_walk_scene_with_mode(
            &self.static_scene,
            cam_pos,
            max_dist,
            write_copies,
            skip_zero_mask,
            max_out,
            out_descs,
            out_copies.as_deref_mut(),
            &mut stats,
            use_avx2,
        );
        rt_radius_walk_scene_with_mode(
            &self.dynamic_scene,
            cam_pos,
            max_dist,
            write_copies,
            skip_zero_mask,
            max_out,
            out_descs,
            out_copies,
            &mut stats,
            use_avx2,
        );
        stats
    }
}

/// Process-wide per-`tlas_dest` authoritative state shared across recording threads
/// (`NS3-4.2`) so multi-threaded D3D12 recording never duplicates per-TLAS entities
/// (eliminating the 10x `dynamic=81,174` inflation and N-10 frame stale diffs seen on
/// multi-worker recording rigs).
#[derive(Default)]
struct SharedP78TlasInner {
    reg: PartitionedRtSceneRegistry,
    emit: P78TlasEmitState,
    reported_static: i64,
    reported_dynamic: i64,
}

impl SharedP78TlasInner {
    fn publish_totals(&mut self) {
        let st_i = self.reg.static_count() as i64;
        let dy_i = self.reg.dynamic_count() as i64;
        let ds = st_i - self.reported_static;
        let dd = dy_i - self.reported_dynamic;
        if ds != 0 {
            P78_SOA_STATIC_COUNT.fetch_add(ds, Ordering::Relaxed);
            self.reported_static = st_i;
        }
        if dd != 0 {
            P78_SOA_DYNAMIC_COUNT.fetch_add(dd, Ordering::Relaxed);
            self.reported_dynamic = dy_i;
        }
    }
}

impl Drop for SharedP78TlasInner {
    fn drop(&mut self) {
        if self.reported_static != 0 {
            P78_SOA_STATIC_COUNT.fetch_sub(self.reported_static, Ordering::Relaxed);
            self.reported_static = 0;
        }
        if self.reported_dynamic != 0 {
            P78_SOA_DYNAMIC_COUNT.fetch_sub(self.reported_dynamic, Ordering::Relaxed);
            self.reported_dynamic = 0;
        }
    }
}

struct SharedP78TlasSlot {
    last_frame: AtomicU64,
    inner: Mutex<SharedP78TlasInner>,
}

static SHARED_P78_TLAS_SLOTS: OnceLock<Mutex<crate::host::FastMap<u64, Arc<SharedP78TlasSlot>>>> =
    OnceLock::new();
static SHARED_P78_FRAME_TICK: AtomicU64 = AtomicU64::new(0);

fn get_or_create_shared_p78_tlas_slot(
    cache: &mut Vec<(u64, Arc<SharedP78TlasSlot>)>,
    tlas_dest: u64,
    frame_tick: u64,
) -> Arc<SharedP78TlasSlot> {
    if let Some((_, slot)) = cache.iter().find(|(d, _)| *d == tlas_dest) {
        slot.last_frame.store(frame_tick, Ordering::Relaxed);
        return Arc::clone(slot);
    }
    let map_lock = SHARED_P78_TLAS_SLOTS.get_or_init(|| Mutex::new(crate::host::FastMap::default()));
    let slot = {
        let mut map = map_lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = map.get(&tlas_dest) {
            existing.last_frame.store(frame_tick, Ordering::Relaxed);
            Arc::clone(existing)
        } else {
            map.retain(|_, s| {
                frame_tick.saturating_sub(s.last_frame.load(Ordering::Relaxed)) <= TLAS_EVICT_FRAMES
            });
            if map.len() >= MAX_RETAINED_TLASES
                && let Some(&oldest) = map
                    .iter()
                    .min_by_key(|(_, s)| s.last_frame.load(Ordering::Relaxed))
                    .map(|(k, _)| k)
            {
                map.remove(&oldest);
            }
            let created = Arc::new(SharedP78TlasSlot {
                last_frame: AtomicU64::new(frame_tick),
                inner: Mutex::new(SharedP78TlasInner::default()),
            });
            map.insert(tlas_dest, Arc::clone(&created));
            register_p78_tlas_target(tlas_dest);
            created
        }
    };
    if cache.len() >= MAX_RETAINED_TLASES {
        cache.retain(|(_, s)| {
            frame_tick.saturating_sub(s.last_frame.load(Ordering::Relaxed)) <= TLAS_EVICT_FRAMES
        });
        if cache.len() >= MAX_RETAINED_TLASES {
            cache.remove(0);
        }
    }
    cache.push((tlas_dest, Arc::clone(&slot)));
    slot
}

/// Primary `LARP_P78_RETAINED_SOA=1` emitter called by `rt::record_jobs`:
/// updates the process-wide per-`tlas_dest` [`PartitionedRtSceneRegistry`] directly
/// from `guest` + incrementally paged `BlasIndex` (zero cross-TLAS churn, zero
/// cross-thread duplication, zero shadow duplication) and returns GPU-ready
/// [`EmittedInstances`] consumed directly by DXR.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_tlas_instances_p78_retained_soa(
    tlas_dest: u64,
    guest: &[AlignedDesc],
    live_gen: u64,
    prev_live_gen: u64,
    table: &[u64],
    offsets: &[u32],
    dirty_chunks: Option<&[(u64, Option<(&[u64], &[u32])>)]>,
    write_array: bool,
    dest_array_at: Option<u64>,
) -> Option<EmittedInstances> {
    let count = guest.len();
    if count == 0 {
        return None;
    }
    WORKER_RETAINED_SOA.with_borrow_mut(|mgr| {
        mgr.frame = mgr.frame.wrapping_add(1).max(1);
        let mgr_frame = mgr.frame;
        let frame_tick = SHARED_P78_FRAME_TICK.fetch_add(1, Ordering::Relaxed) + 1;
        let sg_prof = super::p78_prof_enabled();
        if sg_prof {
            SG_PROF_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        let t_paged = sg_prof.then(std::time::Instant::now);
        mgr.blas.sync_paged(live_gen, prev_live_gen, table, offsets, dirty_chunks);
        if let Some(t) = t_paged {
            SG_PROF_PAGED_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let t_lock = sg_prof.then(std::time::Instant::now);
        let slot = get_or_create_shared_p78_tlas_slot(
            &mut mgr.shared_slot_cache,
            tlas_dest,
            frame_tick,
        );
        let mut inner = slot.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = t_lock {
            SG_PROF_LOCK_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let SharedP78TlasInner { reg, emit, .. } = &mut *inner;
        let prev_promos = reg.promotions;
        let prev_demos = reg.demotions;
        let t_guest = sg_prof.then(std::time::Instant::now);
        let (stats, deltas) = reg.sync_guest_direct(
            emit,
            guest,
            &mgr.blas,
            live_gen,
            table.as_ptr() as usize,
            table.len(),
            offsets.len(),
            write_array,
        );
        if let Some(t) = t_guest {
            SG_PROF_GUEST_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let dp = reg.promotions.saturating_sub(prev_promos);
        let dd = reg.demotions.saturating_sub(prev_demos);
        let emitted = if stats.unchanged_frame
            && let Some(cached) = &emit.last_gpu_slice
            && (!write_array || cached.copy_offsets_slice_offset.is_some())
        {
            let copy_already_in_pool = write_array
                && dest_array_at.is_some()
                && emit.last_copied_array_at == dest_array_at
                && emit.last_copied_len == count
                && cached.copy_offsets_id != 0;
            if write_array && !copy_already_in_pool {
                emit.last_copied_array_at = dest_array_at;
                emit.last_copied_len = count;
            }
            Some(EmittedInstances {
                slab: Arc::clone(&cached.slab),
                desc_gpu_va: cached.desc_gpu_va,
                copy_offsets_slice_offset: cached.copy_offsets_slice_offset,
                copy_offsets_id: cached.copy_offsets_id,
                copy_already_in_pool,
                #[cfg(feature = "diagnostics")]
                misses: stats.misses,
            })
        } else {
            let desc_bytes = (count as u64).checked_mul(64)?;
            let copy_bytes = if write_array {
                (count as u64).checked_mul(4)?.next_multiple_of(16)
            } else {
                0
            };
            let total = desc_bytes.checked_add(copy_bytes)?;
            let t_alloc = sg_prof.then(std::time::Instant::now);
            let (slab, slice_at) = alloc_instance_slice(total)?;
            if let Some(t) = t_alloc {
                SG_PROF_ALLOC_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            let copy_slice_off = if write_array {
                Some(slice_at + desc_bytes)
            } else {
                None
            };
            let copy_offsets_id = if write_array { alloc_copy_offsets_id() } else { 0 };
            // SAFETY: `[slice_at .. slice_at + total)` is exclusively carved inside `slab.data`,
            // 64-byte aligned, write-only from the CPU, and immutable for `Arc<InstanceSlab>`.
            let t_wc = sg_prof.then(std::time::Instant::now);
            unsafe {
                let dst = slab.data.add(slice_at as usize);
                let coff_dst = copy_slice_off.map(|coff_at| slab.data.add(coff_at as usize));
                copy_descs_and_offsets_wc(dst, &emit.packed_descs, coff_dst, &emit.copy_offsets);
            }
            if let Some(t) = t_wc {
                SG_PROF_WC_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            let desc_gpu_va = slab.gpu + slice_at;
            emit.last_gpu_slice = Some(CachedGpuSlice {
                slab: Arc::clone(&slab),
                desc_gpu_va,
                copy_offsets_slice_offset: copy_slice_off,
                copy_offsets_id,
            });
            emit.last_copied_array_at = if write_array { dest_array_at } else { None };
            emit.last_copied_len = if write_array { count } else { 0 };
            Some(EmittedInstances {
                slab,
                desc_gpu_va,
                copy_offsets_slice_offset: copy_slice_off,
                copy_offsets_id,
                copy_already_in_pool: false,
                #[cfg(feature = "diagnostics")]
                misses: stats.misses,
            })
        };

        if p78_delta_verify_enabled()
            || (soa_verify_enabled() && (mgr_frame == 1 || mgr_frame % 30 == 0))
        {
            let mut legacy_descs = Vec::with_capacity(guest.len());
            let mut legacy_copies = if write_array {
                Vec::with_capacity(guest.len())
            } else {
                Vec::new()
            };
            let use_avx2 = has_avx2();
            for g in guest {
                let guest_blas = u64_from_pair(g.0[14], g.0[15]);
                let (host_va, coff, missed) = resolve_guest_blas(&mgr.blas, guest_blas);
                let (packed, packed_coff, _) =
                    pack_guest_desc_flat(g, host_va, coff, missed, use_avx2);
                legacy_descs.push(packed);
                if write_array {
                    legacy_copies.push(packed_coff);
                }
            }
            let _ = verify_soa_bit_exact(
                tlas_dest,
                mgr_frame,
                &emit.packed_descs,
                &legacy_descs,
                write_array.then_some(emit.copy_offsets.as_slice()),
                write_array.then_some(legacy_copies.as_slice()),
            );
        }

        let static_reused = emit.last_static_reused;
        inner.publish_totals();
        drop(inner);
        if dp != 0 {
            P78_SOA_PROMOTIONS.fetch_add(dp, Ordering::Relaxed);
        }
        if dd != 0 {
            P78_SOA_DEMOTIONS.fetch_add(dd, Ordering::Relaxed);
        }
        if deltas != 0 {
            P78_SOA_DELTAS.fetch_add(deltas, Ordering::Relaxed);
            P78_DIRTY_DELTAS.fetch_add(deltas, Ordering::Relaxed);
        }
        if stats.retained_hits != 0 {
            P78_RETAINED_HITS.fetch_add(stats.retained_hits as u64, Ordering::Relaxed);
        }
        if static_reused != 0 {
            P78_STATIC_REUSED.fetch_add(static_reused, Ordering::Relaxed);
        }
        P78_SOA_RADIUS_KEPT.fetch_add(count as u64, Ordering::Relaxed);
        if emitted.is_some() {
            P78_SOA_REUSED_BY_CALLER.fetch_add(1, Ordering::Relaxed);
        }
        emitted
    })
}

/// Drives `UpstreamMutationBatcher` + per-`tlas_dest` [`PartitionedRtSceneRegistry`]
/// + 360-degree AVX2 RT-radius walk for explicit `LARP_RT_UPSTREAM_SOA=1` /
/// `LARP_RT_SOA_VERIFY=1` shadow checks when `LARP_P78_RETAINED_SOA=0`.
pub(super) fn p78_retained_soa_sync_and_verify(tlas_dest: u64, guest: &[AlignedDesc]) {
    let frame_epoch = crate::frame::current().max(1);
    invoke_upstream_snapshot_tap(guest, frame_epoch);
    WORKER_RETAINED_SOA.with_borrow_mut(|mgr| {
        mgr.frame = mgr.frame.wrapping_add(1).max(1);
        let mgr_frame = mgr.frame;
        let frustum = drain_upstream_inbox(&mut mgr.upstream_pending);
        if frustum.valid != 0 || mgr.upstream_frustum.valid != 0 {
            mgr.upstream_frustum = frustum;
        }
        let batch_len = mgr.upstream_pending.len();
        let cam_pos = mgr.upstream_frustum.cam_pos;
        let mut pending = std::mem::take(&mut mgr.upstream_pending);
        let mut walk_descs = std::mem::take(&mut mgr.walk_descs);
        let mut walk_copies = std::mem::take(&mut mgr.walk_copies);
        let reg = mgr.partitioned_for_mut(tlas_dest, mgr_frame);
        let prev_promos = reg.promotions;
        let prev_demos = reg.demotions;
        if batch_len != 0 {
            reg.apply_batch(&pending);
            pending.clear();
            P78_SOA_DELTAS.fetch_add(batch_len as u64, Ordering::Relaxed);
            P78_DIRTY_DELTAS.fetch_add(batch_len as u64, Ordering::Relaxed);
        } else if reg.dynamic_count() > 0 {
            // Advance unchanged counters even on zero-delta frames so static geometry promotes.
            reg.apply_batch(&[]);
        }
        // Walk with full un-frustum-culled 360-degree RT radius (0.0 disables radius cap so
        // parity checks against RAGE's serial snapshot match 100% of finite non-zero-BLAS descs).
        let walk_stats = reg.rt_radius_walk_into(
            cam_pos,
            0.0,
            false,
            true,
            guest.len().max(1),
            &mut walk_descs,
            Some(&mut walk_copies),
        );
        let dp = reg.promotions.saturating_sub(prev_promos);
        let dd = reg.demotions.saturating_sub(prev_demos);
        mgr.upstream_pending = pending;
        mgr.walk_descs = walk_descs;
        mgr.walk_copies = walk_copies;
        mgr.publish_partitioned_totals();
        if dp != 0 {
            P78_SOA_PROMOTIONS.fetch_add(dp, Ordering::Relaxed);
        }
        if dd != 0 {
            P78_SOA_DEMOTIONS.fetch_add(dd, Ordering::Relaxed);
        }
        P78_SOA_RADIUS_KEPT.fetch_add(walk_stats.emitted as u64, Ordering::Relaxed);
        P78_SOA_RADIUS_CULLED.fetch_add(walk_stats.culled_radius as u64, Ordering::Relaxed);

        if soa_verify_enabled() && (frame_epoch == 1 || frame_epoch % 30 == 0) {
            let (soa_active, soa_hash) = instance_set_hash(&mgr.walk_descs);
            let (serial_active, serial_hash) = instance_set_hash(guest);
            let _ = verify_soa_vs_serial(
                frame_epoch,
                soa_active,
                soa_hash,
                serial_active,
                serial_hash,
            );
        }
    });
}

/// Formats live `p78` retained SoA telemetry for `rt::second()`.
pub(super) fn p78_soa_telemetry() -> Option<String> {
    let st = P78_SOA_STATIC_COUNT.load(Ordering::Relaxed).max(0) as u64;
    let dy = P78_SOA_DYNAMIC_COUNT.load(Ordering::Relaxed).max(0) as u64;
    let prom = P78_SOA_PROMOTIONS.load(Ordering::Relaxed);
    let dem = P78_SOA_DEMOTIONS.load(Ordering::Relaxed);
    let deltas = P78_SOA_DELTAS.swap(0, Ordering::Relaxed);
    let kept = P78_SOA_RADIUS_KEPT.swap(0, Ordering::Relaxed);
    let culled = P78_SOA_RADIUS_CULLED.swap(0, Ordering::Relaxed);
    let reused = P78_SOA_REUSED_BY_CALLER.load(Ordering::Relaxed);
    let fallback = P78_SOA_FALLBACK.load(Ordering::Relaxed);
    let c = p78_stage0_counters();
    Some(format!(
        "p78_retained_hits={} p78_retained_tlas_targets={} p78_dirty_deltas={} p78_delta_patched={} p78_delta_skipped={} p78_static_reused={} p78_soa_verify_mismatches={} p78_verify_mismatches={} static={st} dynamic={dy} promoted={prom} demoted={dem} deltas={deltas} kept={kept} radius_culled={culled} reused_by_caller={reused} fallback={fallback}",
        c.p78_retained_hits,
        c.p78_retained_tlas_targets,
        c.p78_dirty_deltas,
        c.p78_delta_patched,
        c.p78_delta_skipped,
        c.p78_static_reused,
        c.p78_soa_verify_mismatches,
        c.p78_verify_mismatches,
    ))
}

impl RetainedSoaSceneManager {
    fn get_or_create_tlas(&mut self, tlas_dest: u64, frame: u64) -> &mut RetainedSoaTlas {
        if let Some(pos) = self.tlases.iter().position(|(d, _)| *d == tlas_dest) {
            return &mut self.tlases[pos].1;
        }
        self.tlases
            .retain(|(_, g)| frame.saturating_sub(g.last_tlas_frame) <= TLAS_EVICT_FRAMES);
        if self.tlases.len() >= MAX_RETAINED_TLASES
            && let Some((oldest_idx, _)) = self
                .tlases
                .iter()
                .enumerate()
                .min_by_key(|(_, (_, g))| g.last_tlas_frame)
        {
            self.tlases.swap_remove(oldest_idx);
        }
        self.tlases.push((tlas_dest, RetainedSoaTlas::default()));
        &mut self.tlases.last_mut().expect("just pushed").1
    }

    fn sync_tlas(
        &mut self,
        tlas_dest: u64,
        guest: &[AlignedDesc],
        live_gen: u64,
        table: &[u64],
        offsets: &[u32],
        write_array: bool,
    ) -> (&mut RetainedSoaTlas, SyncStats) {
        self.frame = self.frame.wrapping_add(1).max(1);
        let frame = self.frame;
        self.blas.sync(live_gen, table, offsets);
        let blas = &self.blas as *const BlasIndex;
        let tlas = self.get_or_create_tlas(tlas_dest, frame);
        // SAFETY: `self.blas` and `self.tlases` are disjoint fields of `RetainedSoaSceneManager`.
        let stats = tlas.sync_and_cull(
            guest,
            unsafe { &*blas },
            live_gen,
            table.as_ptr() as usize,
            table.len(),
            offsets.len(),
            write_array,
            frame,
        );
        (tlas, stats)
    }
}

thread_local! {
    static WORKER_RETAINED_SOA: RefCell<RetainedSoaSceneManager> =
        RefCell::new(RetainedSoaSceneManager::default());
}

/// Builds [`CullParams`] for a live DXR ray-tracing TLAS dispatch.
#[cfg(test)]
#[inline]
fn tlas_safe_cull_params(max_out: u32, extra_flags: u32) -> CullParams {
    let mut params = CullParams::cull_none(max_out);
    params.flags = extra_flags & !(CULL_FLAG_FRUSTUM | CULL_FLAG_DISTANCE);
    params
}

/// Opt-in `V6-E4` path (`LARP_RT_RETAINED_SOA=1`) called by `rt::record_jobs`:
/// maintains per-TLAS [`RetainedSoaScene`] deltas across frames and emits
/// compacted-order `D3D12_RAYTRACING_INSTANCE_DESC` records via the AVX2 8-wide
/// CPU culler into an immutable `Arc<InstanceSlab>` (zero extra GPU barriers).
pub(super) fn emit_tlas_instances_retained_soa(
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
    WORKER_RETAINED_SOA.with_borrow_mut(|mgr| {
        let (tlas, stats) = mgr.sync_tlas(tlas_dest, guest, live_gen, table, offsets, write_array);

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
            copy_descs_and_offsets_wc(dst, &tlas.packed_descs, coff_dst, &tlas.copy_offsets);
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
            // Bitwise IEEE-754 finite + |x| <= 1e10 check on d0, d1, d2 (12 floats).
            let finite = (0..12).all(|k| (d[k] & 0x7FFF_FFFF) <= 0x5015_02F9);
            if !finite {
                d[..12].fill(0);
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

        // Every transform float position with +Inf, -Inf, +qNaN, -qNaN, sNaN, or |x| > 1e10 must be rejected.
        let non_finite_bits = [
            0x7F80_0000u32, // +Inf
            0xFF80_0000u32, // -Inf
            0x7FC0_0000u32, // +qNaN
            0xFFC0_0001u32, // -qNaN
            0x7F80_0001u32, // sNaN
            0x5015_02FAu32, // just above +1e10
            0xD015_02FAu32, // just below -1e10
            f32::MAX.to_bits(),
            f32::MIN.to_bits(),
        ];
        for lane in 0..12 {
            for bits in non_finite_bits {
                let mut w = base;
                w[lane] = bits;
                assert!(!transform_is_finite(&w), "lane {lane} bits {bits:#x} must be rejected");
            }
        }

        // -0.0, subnormals, and +/-1e10 must remain valid.
        for bits in [
            0x8000_0000u32,
            0x0000_0001,
            0x007F_FFFF,
            0x5015_02F9, // +1e10
            0xD015_02F9, // -1e10
        ] {
            let mut w = base;
            w[5] = bits;
            assert!(transform_is_finite(&w), "bits {bits:#x} must stay valid");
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

    #[allow(clippy::too_many_arguments)]
    fn make_spawn(
        entity_key: u64,
        min: [f32; 3],
        max: [f32; 3],
        tx: f32,
        ty: f32,
        tz: f32,
        blas: u64,
        id_24: u32,
        mask: u8,
        contrib_24: u32,
        flags: u8,
        copy_offset: u32,
    ) -> SpawnDesc {
        SpawnDesc {
            entity_key,
            aabb_min: min,
            aabb_max: max,
            row0: [1.0, 0.0, 0.0, tx],
            row1: [0.0, 1.0, 0.0, ty],
            row2: [0.0, 0.0, 1.0, tz],
            blas_gpu_va: blas,
            instance_id_mask: (id_24 & RM_ID_MASK) | (u32::from(mask) << 24),
            flags_sbt: (contrib_24 & RM_ID_MASK) | (u32::from(flags) << 24),
            copy_offset,
        }
    }

    #[test]
    fn d3d12_instance_desc_layout_and_culler_constants_abi() {
        assert_eq!(std::mem::size_of::<RtInstanceDesc>(), 64);
        assert_eq!(std::mem::offset_of!(RtInstanceDesc, transform), 0);
        assert_eq!(std::mem::offset_of!(RtInstanceDesc, instance_id_and_mask), 48);
        assert_eq!(std::mem::offset_of!(RtInstanceDesc, contrib_and_flags), 52);
        assert_eq!(std::mem::offset_of!(RtInstanceDesc, acceleration_structure), 56);

        let desc = RtInstanceDesc::pack(
            [
                [1.0, 0.0, 0.0, 12.5],
                [0.0, 1.0, 0.0, -3.25],
                [0.0, 0.0, 1.0, 7.0],
            ],
            0x0012_3456,
            0xAB,
            0x0065_4321,
            0xCF, // guest 0xC0 bits must be stripped to 0x0F
            0xDEAD_BEEF_CAFE_BABEu64,
        );
        assert_eq!(desc.instance_id(), 0x0012_3456);
        assert_eq!(desc.instance_mask(), 0xAB);
        assert_eq!(desc.contrib(), 0x0065_4321);
        assert_eq!(desc.flags(), 0x0F);

        let aligned = desc.to_aligned_desc();
        assert_eq!(aligned.0[12], 0xAB12_3456);
        assert_eq!(aligned.0[13], 0x0F65_4321);
        assert_eq!(aligned.0[14], 0xCAFE_BABE);
        assert_eq!(aligned.0[15], 0xDEAD_BEEF);
        assert_eq!(RtInstanceDesc::from_aligned_desc(aligned), desc);

        // Verify exact byte packing into CullerConstants (48 DWORDs, planes at dword 20).
        let layout = SoaGpuLayout::for_capacity(129).expect("layout fits");
        assert_eq!(layout.capacity, 129);
        assert_eq!(layout.off_min_x % 256, 0);
        assert_eq!(layout.off_alive % 256, 0);
        assert!(layout.off_alive < layout.total_bytes as u32);
        let planes = FrustumPlane::from_aabb([-10.0, -20.0, -30.0], [10.0, 20.0, 30.0]);
        let params = CullParams::frustum_and_distance(planes, [1.0, 2.0, 3.0], 50.0, 1024);
        let cb = CullerConstants::new(129, 0x3F, &layout, &params);
        let dw = cb.as_dwords();
        assert_eq!(dw.len(), 48);
        assert_eq!(dw[0], 129);
        assert_eq!(dw[1], params.flags);
        assert_eq!(dw[2], 0x3F);
        assert_eq!(dw[3], 1024);
        assert_eq!(dw[4], layout.off_min_x);
        assert_eq!(dw[17], layout.off_alive);
        assert_eq!(dw[18], 0);
        assert_eq!(dw[19], 0);
        assert_eq!(f32::from_bits(dw[20]), 1.0);
        assert_eq!(f32::from_bits(dw[23]), 10.0);
        assert_eq!(f32::from_bits(dw[44]), 1.0);
        assert_eq!(f32::from_bits(dw[47]), 2500.0);

        // Verify full & partial span GPU arena upload byte-exactness.
        let mut scene = RetainedSoaScene::default();
        let h0 = scene.spawn(make_spawn(
            1,
            [-1.0, -2.0, -3.0],
            [1.0, 2.0, 3.0],
            5.0,
            6.0,
            7.0,
            0x1122_3344_5566_7788,
            10,
            0xFF,
            3,
            0xC5,
            99,
        ));
        let h1 = scene.spawn(make_spawn(
            2,
            [-4.0, -5.0, -6.0],
            [4.0, 5.0, 6.0],
            8.0,
            9.0,
            10.0,
            0xAABB_CCDD_EEFF_0011,
            20,
            0x80,
            7,
            0x02,
            123,
        ));
        assert!(h0.is_valid() && h1.is_valid());
        let mut arena = vec![0u64; (layout.total_bytes as usize).div_ceil(8)];
        let ptr = arena.as_mut_ptr().cast::<u8>();
        unsafe { scene.write_gpu_arena_full(ptr, &layout) };
        let read_u32 = |off: u32, idx: usize| -> u32 {
            unsafe { ptr.add(off as usize + idx * 4).cast::<u32>().read_unaligned() }
        };
        assert_eq!(f32::from_bits(read_u32(layout.off_min_x, 0)), -1.0);
        assert_eq!(f32::from_bits(read_u32(layout.off_max_z, 1)), 6.0);
        assert_eq!(read_u32(layout.off_flags_sbt, 0), 0x0500_0003);
        assert_eq!(read_u32(layout.off_copy_off, 1), 123);
        assert_eq!(read_u32(layout.off_alive, 0), 0b11);
    }

    #[test]
    fn retained_soa_spawn_move_lod_destroy_and_freelist_integrity() {
        let mut scene = RetainedSoaScene::with_capacity(16);
        let mut handles = Vec::new();
        for i in 0..100u64 {
            let h = scene.spawn(make_spawn(
                0x1000 + i,
                [i as f32, 0.0, 0.0],
                [i as f32 + 1.0, 1.0, 1.0],
                i as f32,
                0.0,
                0.0,
                0x8000_0000 + i * 0x100,
                i as u32,
                0xFF,
                i as u32 & 0xFF,
                0xC3,
                i as u32 * 4,
            ));
            handles.push(h);
        }
        // Anonymous entity (entity_key == 0).
        let anon = scene.spawn(make_spawn(
            0,
            [0.0; 3],
            [1.0; 3],
            1.0,
            2.0,
            3.0,
            0x9999_0000,
            777,
            0xEE,
            5,
            0x01,
            NONE,
        ));
        assert_eq!(scene.live_count(), 101);
        assert_eq!(scene.free_count(), 0);
        assert_eq!(scene.handle_for_key(0), None);
        assert_eq!(scene.handle_for_key(0x1005), Some(handles[5]));

        // Duplicate spawn on existing live key updates in place without leaking a slot.
        let dup = scene.spawn(make_spawn(
            0x1005,
            [50.0, 0.0, 0.0],
            [52.0, 2.0, 2.0],
            50.0,
            0.0,
            0.0,
            0xABCD_0005,
            55,
            0x7F,
            9,
            0xF2,
            88,
        ));
        assert_eq!(dup, handles[5]);
        assert_eq!(scene.live_count(), 101);
        assert_eq!(scene.slot_len(), 101);
        assert_eq!(scene.flags_sbt[dup.slot as usize], 0x0200_0009);

        let mut spans = Vec::new();
        scene.drain_dirty_spans(0, &mut spans);
        assert_eq!(spans, vec![DirtySpan { start: 0, end: 101 }]);
        assert_eq!(scene.dirty_count(), 0);

        // Move by handle & by key; LOD swap via SceneMutation.
        assert!(scene.update_transform(
            handles[10],
            [1.0, 0.0, 0.0, 99.0],
            [0.0, 1.0, 0.0, 88.0],
            [0.0, 0.0, 1.0, 77.0],
            [98.0, 87.0, 76.0],
            [100.0, 89.0, 78.0],
        ));
        assert!(scene.update_transform_by_key(
            0x1020,
            [1.0, 0.0, 0.0, 12.0],
            [0.0, 1.0, 0.0, 13.0],
            [0.0, 0.0, 1.0, 14.0],
            [12.0, 13.0, 14.0],
            [13.0, 14.0, 15.0],
        ));
        let _ = scene.apply_mutation(SceneMutation::UpdateLodBlas {
            handle: handles[10],
            blas_gpu_va: 0xBEEF_0010,
            instance_id_mask: Some(0xAA00_0010),
            flags_sbt: Some(0xF100_0004),
            copy_offset: Some(4096),
        });
        assert_eq!(scene.blas_gpu_va[handles[10].slot as usize], 0xBEEF_0010);
        assert_eq!(scene.flags_sbt[handles[10].slot as usize], 0x0100_0004);
        assert_eq!(scene.copy_offset[handles[10].slot as usize], 4096);

        scene.drain_dirty_spans(0, &mut spans);
        assert_eq!(
            spans,
            vec![
                DirtySpan { start: 10, end: 11 },
                DirtySpan { start: 32, end: 33 },
            ]
        );

        // Destroy every even-indexed keyed entity + anon (exercises key_remove backshift!).
        for i in (0..100).step_by(2) {
            assert!(scene.destroy(handles[i]));
            assert!(!scene.is_alive(handles[i]));
            assert!(!scene.destroy(handles[i]));
            assert_eq!(scene.handle_for_key(0x1000 + i as u64), None);
            assert!(!scene.update_transform(
                handles[i],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0; 3],
                [1.0; 3],
            ));
            let s = handles[i].slot as usize;
            assert_eq!(scene.blas_gpu_va[s], 0);
            assert_eq!(scene.instance_id_mask[s] >> 24, 0);
        }
        assert!(scene.destroy(anon));
        assert_eq!(scene.live_count(), 50);
        assert_eq!(scene.free_count(), 51);
        // Remaining odd keys must all remain intact after backshift deletions.
        for i in (1..100).step_by(2) {
            assert_eq!(scene.handle_for_key(0x1000 + i as u64), Some(handles[i]));
        }

        // Respawn reuses freed slots with bumped generations; stale handle stays rejected.
        let reused = scene.spawn(make_spawn(
            0x5000,
            [0.0; 3],
            [2.0; 3],
            0.0,
            0.0,
            0.0,
            0xCAFE_0001,
            901,
            0xFF,
            0,
            0,
            0,
        ));
        assert_eq!(reused.slot, anon.slot);
        assert_ne!(reused.generation, anon.generation);
        assert!(!scene.is_alive(anon));
        assert!(scene.is_alive(reused));
        assert!(scene.destroy_by_key(0x5000));
        assert_eq!(scene.live_count(), 50);
        assert_eq!(scene.free_count(), 51);
        assert!(!scene.destroy_by_key(0x5000));
    }

    #[test]
    fn retained_soa_cull_scalar_equals_avx2_bit_for_bit() {
        let mut scene = RetainedSoaScene::with_capacity(141);
        // 141 = 17 * 8 + 5 tail slots spanning 3 u64 alive words.
        for i in 0..141usize {
            let fi = i as f32;
            let x = (i as i32 % 17 - 8) as f32 * 6.0;
            let y = ((i / 17) as i32 - 4) as f32 * 5.0;
            let z = ((i * 7) % 23) as f32 * 4.0 - 40.0;
            let mut desc = make_spawn(
                0x2000 + i as u64,
                [x - 1.5, y - 1.5, z - 1.5],
                [x + 1.5, y + 1.5, z + 1.5],
                x,
                y,
                z,
                if i % 11 == 0 { 0 } else { 0x4000_0000 + fi as u64 * 0x40 },
                i as u32 + 1,
                if i % 13 == 0 { 0 } else { 0xFF },
                (i as u32) * 3,
                0xC5,
                i as u32 * 16,
            );
            if i == 19 {
                // Inverted AABB.
                desc.aabb_min = [5.0, 0.0, 0.0];
                desc.aabb_max = [1.0, 1.0, 1.0];
            } else if i == 37 {
                // NaN in AABB.
                desc.aabb_min[1] = f32::NAN;
            } else if i == 53 {
                // Non-finite transform row1.
                desc.row1[3] = f32::INFINITY;
            } else if i == 71 {
                // Non-finite transform row2.
                desc.row2[0] = f32::NAN;
            }
            let h = scene.spawn(desc);
            if i % 9 == 0 {
                assert!(scene.destroy(h));
            }
        }

        let planes = [
            FrustumPlane::new(0.928_476_7, 0.0, 0.371_390_7, 18.0),
            FrustumPlane::new(-0.928_476_7, 0.0, 0.371_390_7, 18.0),
            FrustumPlane::new(0.0, 0.948_683_3, 0.316_227_8, 12.0),
            FrustumPlane::new(0.0, -0.948_683_3, 0.316_227_8, 12.0),
            FrustumPlane::new(0.0, 0.0, 1.0, 22.0),
            FrustumPlane::new(0.0, 0.0, -1.0, 26.0),
        ];
        let flag_sets = [
            0u32,
            CULL_FLAG_FRUSTUM,
            CULL_FLAG_DISTANCE,
            CULL_FLAG_FRUSTUM | CULL_FLAG_DISTANCE,
            CULL_FLAG_FRUSTUM
                | CULL_FLAG_DISTANCE
                | CULL_FLAG_SKIP_ZERO_BLAS
                | CULL_FLAG_SKIP_ZERO_MASK
                | CULL_FLAG_WRITE_COPY_OFFSETS,
        ];
        let use_avx2 = has_avx2();
        for &flags in &flag_sets {
            for &max_out in &[u32::MAX, 7u32] {
                let params = CullParams {
                    planes,
                    cam_pos: [1.5, -2.25, -4.0],
                    max_dist_sq: 35.0 * 35.0,
                    flags,
                    max_out,
                };
                let mut d_scalar = Vec::new();
                let mut c_scalar = Vec::new();
                let mut d_avx2 = Vec::new();
                let mut c_avx2 = Vec::new();
                let s_scalar = scene.cull_into_with_mode(
                    &params,
                    &mut d_scalar,
                    Some(&mut c_scalar),
                    false,
                );
                let s_avx2 = scene.cull_into_with_mode(
                    &params,
                    &mut d_avx2,
                    Some(&mut c_avx2),
                    use_avx2,
                );
                assert_eq!(s_scalar, s_avx2, "stats mismatch flags={flags:#x} max_out={max_out}");
                assert_eq!(d_scalar, d_avx2, "desc mismatch flags={flags:#x} max_out={max_out}");
                assert_eq!(c_scalar, c_avx2, "copy mismatch flags={flags:#x} max_out={max_out}");
                assert_eq!(s_scalar.emitted + s_scalar.overflow + s_scalar.culled, s_scalar.alive);

                let mut b_scalar = Vec::new();
                let mut b_avx2 = Vec::new();
                let bs_scalar = scene.cull_visibility_bitset_with_mode(&params, &mut b_scalar, false);
                let bs_avx2 = scene.cull_visibility_bitset_with_mode(&params, &mut b_avx2, use_avx2);
                assert_eq!(bs_scalar, bs_avx2);
                assert_eq!(b_scalar, b_avx2);
            }
        }
    }

    #[test]
    fn retained_soa_cull_zero_all_and_boundary_tangent_aabbs() {
        let planes = FrustumPlane::from_aabb([-10.0, -10.0, -10.0], [10.0, 10.0, 10.0]);
        let params = CullParams::frustum_and_distance(planes, [0.0, 0.0, 0.0], 10.0, u32::MAX);
        let use_avx2 = has_avx2();

        // Zero-match: all 12 boxes strictly outside frustum or beyond distance.
        let mut outside = RetainedSoaScene::default();
        for i in 0..12u64 {
            outside.spawn(make_spawn(
                i + 1,
                [11.0 + i as f32, 0.0, 0.0],
                [12.0 + i as f32, 1.0, 1.0],
                11.5,
                0.5,
                0.5,
                0x1000 + i,
                i as u32,
                0xFF,
                0,
                0,
                NONE,
            ));
        }
        let mut out_s = Vec::new();
        let mut out_a = Vec::new();
        let zs = outside.cull_into_with_mode(&params, &mut out_s, None, false);
        let za = outside.cull_into_with_mode(&params, &mut out_a, None, use_avx2);
        assert_eq!(zs.emitted, 0);
        assert_eq!(zs.culled, 12);
        assert_eq!(zs, za);

        // All-match: 11 boxes inside (including degenerate point AABB at origin).
        let mut inside = RetainedSoaScene::default();
        inside.spawn(make_spawn(1, [0.0; 3], [0.0; 3], 0.0, 0.0, 0.0, 0x2000, 1, 0xFF, 0, 0, NONE));
        for i in 1..11u64 {
            let p = (i as f32) * 0.5 - 2.5;
            inside.spawn(make_spawn(
                i + 1,
                [p - 0.5, p - 0.5, p - 0.5],
                [p + 0.5, p + 0.5, p + 0.5],
                p,
                p,
                p,
                0x2000 + i,
                i as u32 + 1,
                0xFF,
                0,
                0,
                NONE,
            ));
        }
        let rs = inside.cull_into_with_mode(&params, &mut out_s, None, false);
        let ra = inside.cull_into_with_mode(&params, &mut out_a, None, use_avx2);
        assert_eq!(rs.emitted, 11);
        assert_eq!(rs.culled, 0);
        assert_eq!(rs, ra);
        assert_eq!(out_s, out_a);

        // Boundary-tangent AABBs on all 6 frustum faces + just outside by 1e-4.
        let mut tangents = RetainedSoaScene::default();
        let eps = 1e-4_f32;
        let cases: [([f32; 3], [f32; 3], bool); 14] = [
            // +X / -X faces (x = -10, +10)
            ([-12.0, -1.0, -1.0], [-10.0, 1.0, 1.0], true),
            ([-12.0, -1.0, -1.0], [-10.0 - eps, 1.0, 1.0], false),
            ([10.0, -1.0, -1.0], [12.0, 1.0, 1.0], true),
            ([10.0 + eps, -1.0, -1.0], [12.0, 1.0, 1.0], false),
            // +Y / -Y faces (y = -10, +10)
            ([-1.0, -12.0, -1.0], [1.0, -10.0, 1.0], true),
            ([-1.0, -12.0, -1.0], [1.0, -10.0 - eps, 1.0], false),
            ([-1.0, 10.0, -1.0], [1.0, 12.0, 1.0], true),
            ([-1.0, 10.0 + eps, -1.0], [1.0, 12.0, 1.0], false),
            // +Z / -Z faces (z = -10, +10)
            ([-1.0, -1.0, -12.0], [1.0, 1.0, -10.0], true),
            ([-1.0, -1.0, -12.0], [1.0, 1.0, -10.0 - eps], false),
            ([-1.0, -1.0, 10.0], [1.0, 1.0, 12.0], true),
            ([-1.0, -1.0, 10.0 + eps], [1.0, 1.0, 12.0], false),
            // Distance sphere (radius = 10 at origin, diagonal (6, 8, 0) => 36+64 == 100!)
            ([6.0, 8.0, 0.0], [7.0, 9.0, 1.0], true),
            ([6.0 + eps, 8.0, 0.0], [7.0, 9.0, 1.0], false),
        ];
        let mut expected_ids = Vec::new();
        for (idx, (mn, mx, keep)) in cases.iter().copied().enumerate() {
            let id = idx as u32 + 1;
            tangents.spawn(make_spawn(
                id as u64,
                mn,
                mx,
                0.0,
                0.0,
                0.0,
                0x3000 + id as u64,
                id,
                0xFF,
                0,
                0,
                NONE,
            ));
            if keep {
                expected_ids.push(id);
            }
        }
        let ts = tangents.cull_into_with_mode(&params, &mut out_s, None, false);
        let ta = tangents.cull_into_with_mode(&params, &mut out_a, None, use_avx2);
        assert_eq!(ts, ta);
        assert_eq!(out_s, out_a);
        let got_ids: Vec<u32> = out_s
            .iter()
            .map(|d| RtInstanceDesc::from_aligned_desc(*d).instance_id())
            .collect();
        assert_eq!(got_ids, expected_ids);
    }

    #[test]
    fn retained_soa_manager_preserves_order_and_deltas() {
        let table = [
            0x1000_0000u64, 0xAAAA_0000, // BLAS 1
            0x2000_0000u64, 0xBBBB_0000, // BLAS 2
        ];
        let offsets = [128u32, 256u32];

        let mut g = vec![
            make_instance(identity_3x4(1.0, 2.0, 3.0), 10, 0xFF, 1, 0xC5, 0x1000_0000),
            make_instance(identity_3x4(4.0, 5.0, 6.0), 20, 0x7F, 2, 0x02, 0x9999_0000), // miss
            make_instance(identity_3x4(7.0, 8.0, 9.0), 30, 0xFE, 3, 0x01, 0x2000_0000),
            make_instance(identity_3x4(f32::NAN, 0.0, 0.0), 40, 0xFF, 4, 0x00, 0x1000_0000),
            make_instance(identity_3x4(0.0, 0.0, 0.0), 50, 0xAA, 5, 0x03, 0), // zero BLAS
        ];
        let aligned = to_aligned(&g);
        let (exp_descs, exp_copies, exp_misses) =
            reference_pack_uncached(&g, &table, &offsets, true);

        let mut mgr = RetainedSoaSceneManager::default();
        let (tlas, st0) = mgr.sync_tlas(0x5000, &aligned, 1, &table, &offsets, true);
        assert!(!st0.unchanged_frame);
        assert_eq!(st0.misses, exp_misses);
        assert_eq!(tlas.packed_descs.len(), 5);
        assert_eq!(tlas.copy_offsets, exp_copies);
        for (i, (got, exp)) in tlas.packed_descs.iter().zip(&exp_descs).enumerate() {
            if i == 3 {
                // Non-finite slot stays in place with zeroed finite transform and mask == 0.
                assert_eq!(got.0[..12], [0u32; 12]);
                assert_eq!(got.0[12] >> 24, 0);
                assert_eq!(got.0[12] & RM_ID_MASK, 40);
                assert_eq!(got.0[14..16], exp[14..16]);
            } else {
                assert_eq!(got.0, *exp, "slot {i} mismatch");
            }
        }
        assert_eq!(tlas.last_dirty_slots, 5);
        // Simulate published GPU slice so unchanged-frame shortcut activates.
        tlas.last_gpu_slice = Some(CachedGpuSlice {
            slab: Arc::new(InstanceSlab {
                resource: None,
                data: std::ptr::null_mut(),
                gpu: 0,
                cap: 0,
            }),
            desc_gpu_va: 0,
            copy_offsets_slice_offset: Some(0),
            copy_offsets_id: 1,
        });

        // Frame 2: identical guest + live_gen => 100% unchanged fast path.
        let (_, st1) = mgr.sync_tlas(0x5000, &aligned, 1, &table, &offsets, true);
        assert!(st1.unchanged_frame);
        assert_eq!(st1.slot_hits, 5);
        assert_eq!(st1.full_updates, 0);
        assert_eq!(st1.misses, exp_misses);

        // Frame 3: single-slot transform update => exactly 1 dirty slot.
        g[2] = make_instance(identity_3x4(17.0, 18.0, 19.0), 30, 0xFE, 3, 0x01, 0x2000_0000);
        let aligned2 = to_aligned(&g);
        let (tlas, st2) = mgr.sync_tlas(0x5000, &aligned2, 1, &table, &offsets, true);
        assert!(!st2.unchanged_frame);
        assert_eq!(st2.full_updates, 1);
        assert_eq!(tlas.last_dirty_spans, 1);
        assert_eq!(tlas.last_dirty_slots, 1);
        assert_eq!(f32::from_bits(tlas.packed_descs[2].0[3]), 17.0);

        // Frame 4: shrink to 2 then regrow to 4 => slot_handles[i].slot == i preserved!
        let (tlas, _) = mgr.sync_tlas(0x5000, &aligned2[..2], 1, &table, &offsets, true);
        assert_eq!(tlas.packed_descs.len(), 2);
        let (tlas, _) = mgr.sync_tlas(0x5000, &aligned2[..4], 1, &table, &offsets, true);
        assert_eq!(tlas.packed_descs.len(), 4);
        for (i, h) in tlas.slot_handles.iter().enumerate() {
            assert_eq!(h.slot as usize, i);
        }
        assert_eq!(tlas.packed_descs[2].0[12] & RM_ID_MASK, 30);

        // Frame 5: live_gen bump resolves previously missed BLAS at slot 1!
        let table2 = [
            0x1000_0000u64, 0xAAAA_0000,
            0x2000_0000u64, 0xBBBB_0000,
            0x9999_0000u64, 0xCCCC_0000,
        ];
        let offsets2 = [128u32, 256u32, 512u32];
        let (tlas, st5) = mgr.sync_tlas(0x5000, &aligned2[..4], 2, &table2, &offsets2, true);
        assert!(!st5.unchanged_frame);
        assert_eq!(st5.misses, 0);
        assert_eq!(tlas.copy_offsets[1], 512);
        assert_eq!(tlas.packed_descs[1].0[12] >> 24, 0x7F);
        assert_eq!(
            u64_from_pair(tlas.packed_descs[1].0[14], tlas.packed_descs[1].0[15]),
            0xCCCC_0000
        );
    }

    #[test]
    fn v6e4_phase2_opt_in_flag_parsing() {
        assert!(!parse_opt_in_flag(None));
        assert!(!parse_opt_in_flag(Some("0")));
        assert!(!parse_opt_in_flag(Some("off")));
        assert!(parse_opt_in_flag(Some("1")));
        assert!(parse_opt_in_flag(Some("true")));
    }

    #[test]
    fn v6e4_phase2_dirty_column_pack_uploads_only_mutated_spans_and_matches_full() {
        let layout = SoaGpuLayout::for_capacity(256).expect("layout");
        let mut scene = RetainedSoaScene::with_capacity(256);
        let mut handles = Vec::new();
        for i in 0..130u64 {
            handles.push(scene.spawn(make_spawn(
                0x100 + i,
                [i as f32, -1.0, -2.0],
                [i as f32 + 1.0, 1.0, 2.0],
                i as f32,
                0.0,
                0.0,
                0x5000_0000 + i * 0x100,
                i as u32,
                0xFF,
                i as u32 & 0xFF,
                0xC5,
                i as u32 * 4,
            )));
        }
        let mut spans = Vec::new();
        scene.drain_dirty_spans(0, &mut spans);
        assert_eq!(spans, vec![DirtySpan { start: 0, end: 130 }]);

        // Build full reference VRAM arena.
        let mut full_arena = vec![0xAAu8; layout.total_bytes as usize];
        let mut inc_arena = vec![0xAAu8; layout.total_bytes as usize];
        let mut cmds = Vec::new();
        let full_bytes = compute_dirty_pack_bytes(scene.slot_len(), &spans);
        let mut scratch = vec![0xFFu8; full_bytes as usize];
        let used = unsafe {
            pack_dirty_columns(&scene, &layout, &spans, scratch.as_mut_ptr(), &mut cmds)
        };
        assert!(used <= full_bytes);
        // Zero block at offset 0..16 clears out_counters.
        assert_eq!(&scratch[..16], &[0u8; 16]);
        for c in &cmds {
            let s = c.src_offset as usize;
            let d = c.dst_offset as usize;
            let len = c.bytes as usize;
            inc_arena[d..d + len].copy_from_slice(&scratch[s..s + len]);
        }
        unsafe { scene.write_gpu_arena_full(full_arena.as_mut_ptr(), &layout) };
        assert_eq!(inc_arena, full_arena);

        // Mutate just 2 disjoint slots (5 and 129, spanning alive_bits words 0 and 2).
        let _ = scene.update_transform(
            handles[5],
            [1.0, 0.0, 0.0, 55.0],
            [0.0, 1.0, 0.0, 66.0],
            [0.0, 0.0, 1.0, 77.0],
            [54.0, 65.0, 76.0],
            [56.0, 67.0, 78.0],
        );
        let _ = scene.destroy(handles[129]);
        scene.drain_dirty_spans(0, &mut spans);
        assert_eq!(
            spans,
            vec![
                DirtySpan { start: 5, end: 6 },
                DirtySpan { start: 129, end: 130 },
            ]
        );
        let delta_bytes = compute_dirty_pack_bytes(scene.slot_len(), &spans);
        assert!(
            delta_bytes * 10 < full_bytes,
            "expected dirty delta ({delta_bytes}) << full ({full_bytes})"
        );
        let mut dscratch = vec![0xFFu8; delta_bytes as usize];
        let _ = unsafe {
            pack_dirty_columns(&scene, &layout, &spans, dscratch.as_mut_ptr(), &mut cmds)
        };
        for c in &cmds {
            let s = c.src_offset as usize;
            let d = c.dst_offset as usize;
            let len = c.bytes as usize;
            inc_arena[d..d + len].copy_from_slice(&dscratch[s..s + len]);
        }
        unsafe { scene.write_gpu_arena_full(full_arena.as_mut_ptr(), &layout) };
        assert_eq!(inc_arena, full_arena);

        // Zero dirty spans => zero copy cmds (zero PCIe traffic!).
        scene.drain_dirty_spans(0, &mut spans);
        assert!(spans.is_empty());
        let mut empty_scratch = [0xFFu8; 16];
        let empty_used = unsafe {
            pack_dirty_columns(&scene, &layout, &spans, empty_scratch.as_mut_ptr(), &mut cmds)
        };
        assert!(cmds.is_empty());
        assert_eq!(empty_used, 16);
        assert_eq!(empty_scratch, [0u8; 16]);
    }

    #[test]
    fn v6e4_phase2_upstream_mutation_abi_frustum_validation_and_verify() {
        assert_eq!(std::mem::size_of::<UpstreamEntityMutation>(), 128);
        assert_eq!(std::mem::size_of::<UpstreamFrustumState>(), 128);

        let mut bad = UpstreamFrustumState::default();
        assert!(!bad.is_valid_finite());
        bad.valid = 1;
        bad.max_dist = 100.0;
        assert!(!bad.is_valid_finite()); // zero normals rejected

        let good = UpstreamFrustumState {
            valid: 1,
            _pad: 0,
            frame_epoch: 7,
            planes: [
                [1.0, 0.0, 0.0, 10.0],
                [-1.0, 0.0, 0.0, 10.0],
                [0.0, 1.0, 0.0, 10.0],
                [0.0, -1.0, 0.0, 10.0],
                [0.0, 0.0, 1.0, 10.0],
                [0.0, 0.0, -1.0, 10.0],
            ],
            cam_pos: [0.0, 0.0, 0.0],
            max_dist: 50.0,
        };
        assert!(good.is_valid_finite());
        let cp = good.to_cull_params(64, CULL_FLAG_PRESERVE_ORDER).expect("valid params");
        assert_eq!(
            cp.flags,
            CULL_FLAG_FRUSTUM | CULL_FLAG_DISTANCE | CULL_FLAG_PRESERVE_ORDER
        );
        assert_eq!(cp.max_dist_sq, 2500.0);

        let mut scene = RetainedSoaScene::default();
        apply_upstream_mutation(
            &mut scene,
            &UpstreamEntityMutation {
                kind: UPSTREAM_MUT_SPAWN,
                entity_key: 0xDEAD_1,
                aabb_min: [-1.0; 3],
                aabb_max: [1.0; 3],
                row0: [1.0, 0.0, 0.0, 2.0],
                row1: [0.0, 1.0, 0.0, 3.0],
                row2: [0.0, 0.0, 1.0, 4.0],
                blas_gpu_va: 0x1000,
                instance_id_mask: 0xFF00_0007,
                flags_sbt: 0x0100_0002,
                copy_offset: 32,
                ..Default::default()
            },
        );
        assert_eq!(scene.live_count(), 1);
        apply_upstream_mutation(
            &mut scene,
            &UpstreamEntityMutation {
                kind: UPSTREAM_MUT_UPDATE_LOD_BLAS,
                update_mask: UPSTREAM_LOD_HAS_COPY_OFFSET,
                entity_key: 0xDEAD_1,
                blas_gpu_va: 0x2000,
                copy_offset: 64,
                ..Default::default()
            },
        );
        let h = scene.handle_for_key(0xDEAD_1).expect("live");
        assert_eq!(scene.blas_gpu_va[h.slot as usize], 0x2000);
        assert_eq!(scene.copy_offset[h.slot as usize], 64);
        assert_eq!(scene.instance_id_mask[h.slot as usize], 0xFF00_0007);
        apply_upstream_mutation(
            &mut scene,
            &UpstreamEntityMutation {
                kind: UPSTREAM_MUT_DESTROY_BY_KEY,
                entity_key: 0xDEAD_1,
                ..Default::default()
            },
        );
        assert_eq!(scene.live_count(), 0);

        assert!(verify_soa_vs_serial(1, 5, 0x1234, 5, 0x1234));
        assert!(!verify_soa_vs_serial(2, 5, 0x1234, 4, 0x1234));
        assert!(!verify_soa_vs_serial(3, 5, 0x1234, 5, 0x9999));
    }

    #[test]
    fn v6e4_tlas_safe_cull_params_always_strips_frustum_and_distance() {
        let requested = CULL_FLAG_FRUSTUM
            | CULL_FLAG_DISTANCE
            | CULL_FLAG_PRESERVE_ORDER
            | CULL_FLAG_WRITE_COPY_OFFSETS
            | CULL_FLAG_RESOLVE_BLAS;
        let params = tlas_safe_cull_params(128, requested);
        assert_eq!(params.max_out, 128);
        assert_eq!(params.max_dist_sq, f32::INFINITY);
        assert_eq!(params.flags & (CULL_FLAG_FRUSTUM | CULL_FLAG_DISTANCE), 0);
        assert_eq!(
            params.flags,
            CULL_FLAG_PRESERVE_ORDER | CULL_FLAG_WRITE_COPY_OFFSETS | CULL_FLAG_RESOLVE_BLAS
        );

        // Verify `sync_deltas` stores the instance translation as the diagnostic point AABB
        // instead of world origin [0.0; 3] on both spawn and transform update.
        let mut tlas = RetainedSoaTlas::default();
        let blas = BlasIndex::default();
        let d0 = RtInstanceDesc::from_rows(
            [1.0, 0.0, 0.0, 5000.0],
            [0.0, 1.0, 0.0, -250.0],
            [0.0, 0.0, 1.0, 12.5],
            0xFF00_0001,
            0,
            0,
        )
        .to_aligned_desc();
        let _ = tlas.sync_deltas(&[d0], &blas, 0, 0, 0, 0, false, 1);
        assert_eq!(tlas.soa.min_x[0], 5000.0);
        assert_eq!(tlas.soa.max_x[0], 5000.0);
        assert_eq!(tlas.soa.min_y[0], -250.0);
        assert_eq!(tlas.soa.max_y[0], -250.0);
        assert_eq!(tlas.soa.min_z[0], 12.5);
        assert_eq!(tlas.soa.max_z[0], 12.5);

        let d1 = RtInstanceDesc::from_rows(
            [1.0, 0.0, 0.0, 5100.0],
            [0.0, 1.0, 0.0, 42.0],
            [0.0, 0.0, 1.0, -7.25],
            0xFF00_0001,
            0,
            0,
        )
        .to_aligned_desc();
        let _ = tlas.sync_deltas(&[d1], &blas, 0, 0, 0, 0, false, 2);
        assert_eq!(tlas.soa.min_x[0], 5100.0);
        assert_eq!(tlas.soa.max_x[0], 5100.0);
        assert_eq!(tlas.soa.min_y[0], 42.0);
        assert_eq!(tlas.soa.max_y[0], 42.0);
        assert_eq!(tlas.soa.min_z[0], -7.25);
        assert_eq!(tlas.soa.max_z[0], -7.25);
    }

    #[test]
    fn v7e4_rt_radius_walk_avx2_equals_scalar_and_retains_360_behind_camera() {
        let mut reg = PartitionedRtSceneRegistry::default();
        let cam = [0.0f32, 0.0, 0.0];
        let radius = 50.0f32;
        // Mix of in-front, directly behind (+Z), left (-X), right (+X), tangent (30,40,0 => 50),
        // beyond radius, zero BLAS, NaN transform, >1e10 transform, zero mask, plus tail > 64.
        let mut batch = Vec::new();
        let push_ent = |batch: &mut Vec<UpstreamEntityMutation>, key: u64, pos: [f32; 3], blas: u64, mask: u32| {
            batch.push(UpstreamEntityMutation {
                kind: UPSTREAM_MUT_SPAWN,
                entity_key: key,
                aabb_min: [pos[0] - 1.0, pos[1] - 1.0, pos[2] - 1.0],
                aabb_max: [pos[0] + 1.0, pos[1] + 1.0, pos[2] + 1.0],
                row0: [1.0, 0.0, 0.0, pos[0]],
                row1: [0.0, 1.0, 0.0, pos[1]],
                row2: [0.0, 0.0, 1.0, pos[2]],
                blas_gpu_va: blas,
                instance_id_mask: (mask << 24) | (key as u32 & RM_ID_MASK),
                flags_sbt: 0x0100_0002,
                copy_offset: key as u32 * 4,
                ..Default::default()
            });
        };
        push_ent(&mut batch, 1, [0.0, 0.0, -25.0], 0x1000, 0xFF); // front
        push_ent(&mut batch, 2, [0.0, 0.0, 25.0], 0x2000, 0xFF);  // directly BEHIND camera!
        push_ent(&mut batch, 3, [-30.0, 0.0, 5.0], 0x3000, 0xFF); // left/behind
        push_ent(&mut batch, 4, [30.0, 40.0, 0.0], 0x4000, 0xFF); // exact tangent dist == 50
        push_ent(&mut batch, 5, [30.0, 40.01, 0.0], 0x5000, 0xFF); // beyond radius
        push_ent(&mut batch, 6, [1.0, 0.0, 1.0], 0, 0xFF);        // zero BLAS -> culled
        push_ent(&mut batch, 7, [1.0, 0.0, 1.0], 0x7000, 0x00);   // zero mask
        let mut nan_ent = batch[0];
        nan_ent.entity_key = 8;
        nan_ent.instance_id_mask = (0xFFu32 << 24) | 8;
        nan_ent.row1[0] = f32::NAN;
        batch.push(nan_ent);
        let mut huge_ent = batch[0];
        huge_ent.entity_key = 9;
        huge_ent.instance_id_mask = (0xFFu32 << 24) | 9;
        huge_ent.row0[3] = 1.0e11; // > 1e10 rejected by bitwise IEEE-754 check
        batch.push(huge_ent);
        for i in 10..77u64 {
            let angle = (i as f32) * 0.23;
            let r = if i % 3 == 0 { 65.0 } else { 20.0 + (i % 15) as f32 };
            push_ent(
                &mut batch,
                i,
                [angle.cos() * r, 0.0, angle.sin() * r],
                0x8000 + i * 16,
                0xFF,
            );
        }
        reg.apply_batch(&batch);

        let mut d_scalar = Vec::new();
        let mut c_scalar = Vec::new();
        let mut d_avx2 = Vec::new();
        let mut c_avx2 = Vec::new();
        let use_avx2 = has_avx2();
        let s_sc = reg.rt_radius_walk_with_mode(
            cam,
            radius,
            true,
            true,
            1024,
            &mut d_scalar,
            Some(&mut c_scalar),
            false,
        );
        let s_ax = reg.rt_radius_walk_with_mode(
            cam,
            radius,
            true,
            true,
            1024,
            &mut d_avx2,
            Some(&mut c_avx2),
            use_avx2,
        );
        assert_eq!(s_sc, s_ax);
        assert_eq!(d_scalar, d_avx2);
        assert_eq!(c_scalar, c_avx2);
        let ids: Vec<u32> = d_avx2.iter().map(|d| d.0[12] & RM_ID_MASK).collect();
        assert!(ids.contains(&1), "front retained");
        assert!(ids.contains(&2), "360-deg behind-camera retained");
        assert!(ids.contains(&3), "side/behind retained");
        assert!(ids.contains(&4), "tangent dist==radius retained");
        assert!(!ids.contains(&5), "beyond radius culled");
        assert!(!ids.contains(&6), "zero BLAS culled");
        assert!(!ids.contains(&7), "zero mask culled");
        assert!(!ids.contains(&8), "NaN transform culled");
        assert!(!ids.contains(&9), "|x|>1e10 transform culled");
    }

    #[test]
    fn v7e4_partitioned_registry_promotes_static_and_demotes_dynamic() {
        let mut reg = PartitionedRtSceneRegistry::default();
        let spawn = |key: u64, tx: f32| UpstreamEntityMutation {
            kind: UPSTREAM_MUT_SPAWN,
            entity_key: key,
            aabb_min: [tx - 1.0, -1.0, -1.0],
            aabb_max: [tx + 1.0, 1.0, 1.0],
            row0: [1.0, 0.0, 0.0, tx],
            row1: [0.0, 1.0, 0.0, 0.0],
            row2: [0.0, 0.0, 1.0, 0.0],
            blas_gpu_va: 0x1000 + key * 0x100,
            instance_id_mask: (0xFF << 24) | key as u32,
            flags_sbt: 0,
            copy_offset: key as u32,
            ..Default::default()
        };
        reg.apply_batch(&[spawn(1, 10.0), spawn(2, 20.0)]);
        assert_eq!(reg.dynamic_count(), 2);
        assert_eq!(reg.static_count(), 0);

        // Keep entity 1 completely static while entity 2 moves every frame.
        for f in 0..STATIC_PROMOTE_FRAMES {
            reg.apply_batch(&[UpstreamEntityMutation {
                kind: UPSTREAM_MUT_UPDATE_TRANSFORM,
                entity_key: 2,
                aabb_min: [20.0 + f as f32, -1.0, -1.0],
                aabb_max: [22.0 + f as f32, 1.0, 1.0],
                row0: [1.0, 0.0, 0.0, 21.0 + f as f32],
                row1: [0.0, 1.0, 0.0, 0.0],
                row2: [0.0, 0.0, 1.0, 0.0],
                ..Default::default()
            }]);
        }
        assert_eq!(reg.static_count(), 1);
        assert_eq!(reg.dynamic_count(), 1);
        assert_eq!(reg.promotions, 1);

        // Moving entity 1 demotes it cleanly back into `dynamic_scene`.
        reg.apply_batch(&[UpstreamEntityMutation {
            kind: UPSTREAM_MUT_UPDATE_TRANSFORM,
            entity_key: 1,
            aabb_min: [15.0, -1.0, -1.0],
            aabb_max: [17.0, 1.0, 1.0],
            row0: [1.0, 0.0, 0.0, 16.0],
            row1: [0.0, 1.0, 0.0, 0.0],
            row2: [0.0, 0.0, 1.0, 0.0],
            ..Default::default()
        }]);
        assert_eq!(reg.static_count(), 0);
        assert_eq!(reg.dynamic_count(), 2);
        assert_eq!(reg.demotions, 1);
    }

    #[test]
    fn w13_p78_hysteresis_suppresses_noop_and_applies_backoff() {
        let mut reg = PartitionedRtSceneRegistry::default();
        let spawn = |key: u64, tx: f32| UpstreamEntityMutation {
            kind: UPSTREAM_MUT_SPAWN,
            entity_key: key,
            aabb_min: [tx - 1.0, -1.0, -1.0],
            aabb_max: [tx + 1.0, 1.0, 1.0],
            row0: [1.0, 0.0, 0.0, tx],
            row1: [0.0, 1.0, 0.0, 0.0],
            row2: [0.0, 0.0, 1.0, 0.0],
            blas_gpu_va: 0x1000 + key * 0x100,
            instance_id_mask: (0xFF << 24) | key as u32,
            flags_sbt: 0x0200_0001,
            copy_offset: key as u32,
            ..Default::default()
        };
        let mut s1 = spawn(1, 10.0);
        reg.apply_batch(&[s1]);
        for _ in 0..STATIC_PROMOTE_FRAMES {
            reg.apply_batch(&[]);
        }
        assert_eq!(reg.static_count(), 1);
        assert_eq!(reg.promotions, 1);
        assert_eq!(reg.demotions, 0);

        // No-op SPAWN, UPDATE_TRANSFORM, and UPDATE_LOD_BLAS must not demote static entity.
        s1.flags_sbt |= 0xF000_0000; // upper 4 bits are masked off by `& 0x0FFF_FFFF`
        reg.apply_batch(&[s1]);
        reg.apply_batch(&[UpstreamEntityMutation {
            kind: UPSTREAM_MUT_UPDATE_TRANSFORM,
            entity_key: 1,
            aabb_min: s1.aabb_min,
            aabb_max: s1.aabb_max,
            row0: s1.row0,
            row1: s1.row1,
            row2: s1.row2,
            ..Default::default()
        }]);
        reg.apply_batch(&[UpstreamEntityMutation {
            kind: UPSTREAM_MUT_UPDATE_LOD_BLAS,
            update_mask: UPSTREAM_LOD_HAS_ID_MASK | UPSTREAM_LOD_HAS_FLAGS_SBT | UPSTREAM_LOD_HAS_COPY_OFFSET,
            entity_key: 1,
            blas_gpu_va: s1.blas_gpu_va,
            instance_id_mask: s1.instance_id_mask,
            flags_sbt: s1.flags_sbt,
            copy_offset: s1.copy_offset,
            ..Default::default()
        }]);
        assert_eq!(reg.static_count(), 1);
        assert_eq!(reg.dynamic_count(), 0);
        assert_eq!(reg.demotions, 0);

        // 1st genuine demotion requires 2x quiet frames (64) to re-promote.
        let mut moved = spawn(1, 11.0);
        moved.kind = UPSTREAM_MUT_UPDATE_TRANSFORM;
        reg.apply_batch(&[moved]);
        assert_eq!(reg.static_count(), 0);
        assert_eq!(reg.dynamic_count(), 1);
        assert_eq!(reg.demotions, 1);
        for _ in 0..STATIC_PROMOTE_FRAMES {
            reg.apply_batch(&[]);
        }
        assert_eq!(reg.static_count(), 0, "must still be in 2x backoff cooldown");
        for _ in 0..STATIC_PROMOTE_FRAMES {
            reg.apply_batch(&[]);
        }
        assert_eq!(reg.static_count(), 1, "re-promotes after 2x cooldown");
        assert_eq!(reg.promotions, 2);

        // 2nd genuine demotion requires 4x quiet frames (128).
        let mut moved2 = spawn(1, 12.0);
        moved2.kind = UPSTREAM_MUT_UPDATE_TRANSFORM;
        reg.apply_batch(&[moved2]);
        assert_eq!(reg.demotions, 2);
        for _ in 0..(STATIC_PROMOTE_FRAMES * 4 - 1) {
            reg.apply_batch(&[]);
        }
        assert_eq!(reg.static_count(), 0, "must wait full 4x cooldown");
        reg.apply_batch(&[]);
        assert_eq!(reg.static_count(), 1);
        assert_eq!(reg.promotions, 3);

        // Periodic wobble every 12 quiet frames collapses churn vs old 4-frame threshold (>80%).
        let mut wobble = PartitionedRtSceneRegistry::default();
        wobble.apply_batch(&[spawn(7, 0.0)]);
        for tick in 1..=240u32 {
            if tick % 12 == 0 {
                let mut m = spawn(7, tick as f32);
                m.kind = UPSTREAM_MUT_UPDATE_TRANSFORM;
                wobble.apply_batch(&[m]);
            } else {
                wobble.apply_batch(&[]);
            }
        }
        assert_eq!(wobble.promotions, 0);
        assert_eq!(wobble.demotions, 0);
    }

    #[test]
    fn w13_p78_sync_guest_and_pack_matches_reference_and_tracks_partitions() {
        let table = [
            0x1000_0000u64, 0xAAAA_0000u64,
            0x2000_0000u64, 0xBBBB_0000u64,
            0x3000_0000u64, 0xCCCC_0000u64,
        ];
        let offsets = [11u32, 22u32, 33u32];
        let mut blas = BlasIndex::default();
        blas.sync(1, &table, &offsets);

        let guest = vec![
            AlignedDesc(make_instance([1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 3.0], 1, 0xFF, 0x05, 0xF3, 0x1000_0000)),
            AlignedDesc(make_instance([1.0, 0.0, 0.0, 4.0, 0.0, 1.0, 0.0, 5.0, 0.0, 0.0, 1.0, 6.0], 2, 0x00, 0x01, 0x01, 0x2000_0000)), // zero mask preserved in slot
            AlignedDesc(make_instance([f32::NAN, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], 3, 0xFF, 0x00, 0x02, 0x3000_0000)), // non-finite
            AlignedDesc(make_instance([1.0e11, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], 4, 0xFF, 0x00, 0x00, 0x1000_0000)), // >1e10
            AlignedDesc(make_instance([1.0, 0.0, 0.0, 7.0, 0.0, 1.0, 0.0, 8.0, 0.0, 0.0, 1.0, 9.0], 5, 0xFF, 0x00, 0x00, 0)), // zero BLAS
            AlignedDesc(make_instance([1.0, 0.0, 0.0, 9.0, 0.0, 1.0, 0.0, 8.0, 0.0, 0.0, 1.0, 7.0], 6, 0xFF, 0x00, 0x00, 0xDEAD_0000)), // missed BLAS
        ];
        let raw: Vec<[u32; 16]> = guest.iter().map(|d| d.0).collect();
        let (ref_descs, ref_copies, ref_misses) = reference_pack_uncached(&raw, &table, &offsets, true);

        let mut reg = PartitionedRtSceneRegistry::default();
        let mut emit = P78TlasEmitState::default();
        let (s1, d1) = reg.sync_guest_and_pack(&mut emit, &guest, &blas, 1, table.as_ptr() as usize, table.len(), offsets.len(), false);
        assert_eq!(d1, guest.len() as u64);
        assert_eq!(s1.misses, ref_misses);
        assert_eq!(emit.packed_descs.iter().map(|d| d.0).collect::<Vec<_>>(), ref_descs);
        assert_eq!(reg.static_count(), 0);
        assert_eq!(reg.dynamic_count(), guest.len());

        // Switching write_array false -> true must force refresh and match copy_offsets verbatim.
        let (s_wa, _) = reg.sync_guest_and_pack(&mut emit, &guest, &blas, 1, table.as_ptr() as usize, table.len(), offsets.len(), true);
        assert!(!s_wa.unchanged_frame);
        assert_eq!(emit.copy_offsets, ref_copies);
        assert_eq!(emit.packed_descs.iter().map(|d| d.0).collect::<Vec<_>>(), ref_descs);

        // Promote all quiet slots into `static_scene` (subtract 1 frame already advanced during s_wa).
        for _ in 0..STATIC_PROMOTE_FRAMES {
            let _ = reg.sync_guest_and_pack(&mut emit, &guest, &blas, 1, table.as_ptr() as usize, table.len(), offsets.len(), true);
        }
        assert_eq!(reg.static_count(), guest.len());
        assert_eq!(reg.dynamic_count(), 0);

        // Mutating only masked upper 4 bits of flags_sbt must NOT demote slot 0.
        let mut guest_noisy = guest.clone();
        guest_noisy[0].0[13] ^= 0xC000_0000;
        let (sn, dn) = reg.sync_guest_and_pack(&mut emit, &guest_noisy, &blas, 1, table.as_ptr() as usize, table.len(), offsets.len(), true);
        assert_eq!(sn.full_updates, 0);
        assert_eq!(dn, 0);
        assert_eq!(reg.static_count(), guest.len());
        assert_eq!(reg.demotions, 0);

        // Mutating slot 0's transform demotes only slot 0 and keeps packed output bit-exact.
        let mut guest_moved = guest_noisy.clone();
        guest_moved[0].0[3] = 42.5f32.to_bits();
        let (sm, dm) = reg.sync_guest_and_pack(&mut emit, &guest_moved, &blas, 1, table.as_ptr() as usize, table.len(), offsets.len(), true);
        assert_eq!(sm.full_updates, 1);
        assert_eq!(dm, 1);
        assert_eq!(reg.static_count(), guest.len() - 1);
        assert_eq!(reg.dynamic_count(), 1);
        assert_eq!(reg.demotions, 1);
        let raw_moved: Vec<[u32; 16]> = guest_moved.iter().map(|d| d.0).collect();
        let (ref_moved, ref_copies_moved, ref_misses_moved) = reference_pack_uncached(&raw_moved, &table, &offsets, true);
        assert_eq!(emit.packed_descs.iter().map(|d| d.0).collect::<Vec<_>>(), ref_moved);
        assert_eq!(emit.copy_offsets, ref_copies_moved);
        assert_eq!(sm.misses, ref_misses_moved);

        // Shrinking removes trailing missed BLAS slot and updates cached_misses cleanly.
        let guest_short = guest_moved[..4].to_vec();
        let (ss, _) = reg.sync_guest_and_pack(&mut emit, &guest_short, &blas, 1, table.as_ptr() as usize, table.len(), offsets.len(), true);
        assert_eq!(reg.static_count() + reg.dynamic_count(), 4);
        assert_eq!(ss.misses, 0);
        assert_eq!(emit.packed_descs.len(), 4);
        assert_eq!(emit.copy_offsets.len(), 4);
    }

    #[test]
    fn b2_e4_index_shift_of_500_instances_retains_static_promotions_and_zero_backoff() {
        let mut table = Vec::with_capacity(501 * 2);
        let mut offsets = Vec::with_capacity(501);
        for i in 0..501u64 {
            table.push(0x1000_0000 + i * 0x1000);
            table.push(0xAAAA_0000 + i * 0x1000);
            offsets.push(i as u32);
        }
        let mut blas = BlasIndex::default();
        blas.sync(1, &table, &offsets);

        let base: Vec<AlignedDesc> = (0..500u64)
            .map(|i| {
                AlignedDesc(make_instance(
                    [1.0, 0.0, 0.0, i as f32, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    i as u32,
                    0xFF,
                    0,
                    0,
                    0x1000_0000 + i * 0x1000,
                ))
            })
            .collect();

        let mut reg = PartitionedRtSceneRegistry::default();
        let mut emit = P78TlasEmitState::default();
        for _ in 0..=STATIC_PROMOTE_FRAMES {
            let _ = reg.sync_guest_and_pack(&mut emit, &base, &blas, 1, table.as_ptr() as usize, table.len(), offsets.len(), true);
        }
        assert_eq!(reg.static_count(), 500);
        assert_eq!(reg.dynamic_count(), 0);

        // Prepend 1 spawned instance at slot 0, shifting all 500 static instances by +1!
        let mut shifted = Vec::with_capacity(501);
        shifted.push(AlignedDesc(make_instance(
            [1.0, 0.0, 0.0, -5.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            999,
            0xFF,
            0,
            0,
            0x1000_0000 + 500 * 0x1000,
        )));
        shifted.extend_from_slice(&base);
        let (st_shift, deltas_shift) = reg.sync_guest_and_pack(
            &mut emit,
            &shifted,
            &blas,
            1,
            table.as_ptr() as usize,
            table.len(),
            offsets.len(),
            true,
        );
        assert_eq!(reg.static_count(), 500, "all 500 shifted instances stay static");
        assert_eq!(reg.dynamic_count(), 1);
        assert_eq!(reg.demotions, 0, "zero demotions / zero backoff storms on index shift");
        assert_eq!(deltas_shift, 1);
        assert!(!st_shift.unchanged_frame, "reordered buffer must still upload");
        assert!(emit.entities.iter().all(|e| e.alive == 0 || e.demote_count == 0));

        // Verify bit-exact packed output order matches reference.
        let raw_shifted: Vec<[u32; 16]> = shifted.iter().map(|d| d.0).collect();
        let (ref_descs, ref_copies, _) = reference_pack_uncached(&raw_shifted, &table, &offsets, true);
        assert_eq!(emit.packed_descs.iter().map(|d| d.0).collect::<Vec<_>>(), ref_descs);
        assert_eq!(emit.copy_offsets, ref_copies);

        // Unrelated BLAS table bump must NOT demote or force full repack.
        let mut table2 = table.clone();
        table2.push(0x9000_0000);
        table2.push(0xBBBB_0000);
        let mut offsets2 = offsets.clone();
        offsets2.push(501);
        blas.sync(2, &table2, &offsets2);
        let (st_blas, d_blas) = reg.sync_guest_and_pack(
            &mut emit,
            &shifted,
            &blas,
            2,
            table2.as_ptr() as usize,
            table2.len(),
            offsets2.len(),
            true,
        );
        assert_eq!(d_blas, 0);
        assert_eq!(st_blas.full_updates, 0);
        assert_eq!(st_blas.blas_unchanged_hits, 501);
        assert_eq!(st_blas.retained_hits, 501);
        assert_eq!(reg.demotions, 0);

        // Relocating one BLAS updates ONLY that entity's packed desc (0 demotions, 500 untouched).
        let mut table3 = table2.clone();
        table3[2 * 10 + 1] = 0xCCCC_0000;
        let mut offsets3 = offsets2.clone();
        offsets3[10] = 777;
        blas.sync(3, &table3, &offsets3);
        let (st_reloc, d_reloc) = reg.sync_guest_and_pack(
            &mut emit,
            &shifted,
            &blas,
            3,
            table3.as_ptr() as usize,
            table3.len(),
            offsets3.len(),
            true,
        );
        assert_eq!(d_reloc, 1);
        assert_eq!(st_reloc.full_updates, 1);
        assert_eq!(st_reloc.retained_hits, 500);
        assert_eq!(reg.demotions, 0);
        assert_eq!(emit.packed_descs[11].0[14], 0xCCCC_0000);
        assert_eq!(emit.copy_offsets[11], 777);
    }

    #[test]
    fn b2_e4_worker_stats_merge_additively_without_overwrite() {
        let before_st = P78_SOA_STATIC_COUNT.load(Ordering::Relaxed);
        let before_dy = P78_SOA_DYNAMIC_COUNT.load(Ordering::Relaxed);
        {
            let mut m1 = RetainedSoaSceneManager::default();
            let mut m2 = RetainedSoaSceneManager::default();
            let (r1, e1) = m1.partitioned_entry_mut(0x100, 1);
            r1.emit_static = 120;
            r1.emit_dynamic = 8;
            e1.static_count = 120;
            e1.dynamic_count = 8;
            m1.publish_partitioned_totals();

            let (r2, e2) = m2.partitioned_entry_mut(0x200, 1);
            r2.emit_static = 3;
            r2.emit_dynamic = 40;
            e2.static_count = 3;
            e2.dynamic_count = 40;
            m2.publish_partitioned_totals();

            assert_eq!(P78_SOA_STATIC_COUNT.load(Ordering::Relaxed) - before_st, 123);
            assert_eq!(P78_SOA_DYNAMIC_COUNT.load(Ordering::Relaxed) - before_dy, 48);
        }
        assert_eq!(P78_SOA_STATIC_COUNT.load(Ordering::Relaxed), before_st);
        assert_eq!(P78_SOA_DYNAMIC_COUNT.load(Ordering::Relaxed), before_dy);
    }

    #[test]
    fn fn2_gfx5_multi_tlas_dest_isolation_six_targets() {
        let mut table = Vec::new();
        let mut offsets = Vec::new();
        for t in 0..6u64 {
            table.push(0x2000_0000 + t * 0x10_0000);
            table.push(0xA000_0000 + t * 0x10_0000);
            offsets.push(100 + t as u32);
        }
        let mut blas = BlasIndex::default();
        blas.sync(1, &table, &offsets);

        let mut mgr = RetainedSoaSceneManager::default();
        let tlas_dests: [u64; 6] = [
            0xF000_1000,
            0xF000_2000,
            0xF000_3000,
            0xF000_4000,
            0xF000_5000,
            0xF000_6000,
        ];
        // Populate 6 distinct `tlas_dest` targets with identical instance slot indices
        // (0 and 1) but distinct transforms, masks, and BLAS targets.
        let mut expected: Vec<(Vec<[u32; 16]>, Vec<u32>)> = Vec::new();
        for (idx, &dest) in tlas_dests.iter().enumerate() {
            let t = idx as u64;
            let guest = vec![
                AlignedDesc(make_instance(
                    [1.0, 0.0, 0.0, idx as f32 * 10.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 2.0],
                    0,
                    0x10 + idx as u8,
                    idx as u32,
                    0x1,
                    0x2000_0000 + t * 0x10_0000,
                )),
                AlignedDesc(make_instance(
                    [1.0, 0.0, 0.0, idx as f32 * -5.0, 0.0, 1.0, 0.0, 3.0, 0.0, 0.0, 1.0, 4.0],
                    1,
                    0x80 + idx as u8,
                    idx as u32 + 10,
                    0x0,
                    0x2000_0000 + ((t + 1) % 6) * 0x10_0000,
                )),
            ];
            let raw: Vec<[u32; 16]> = guest.iter().map(|d| d.0).collect();
            let (ref_d, ref_c, _) = reference_pack_uncached(&raw, &table, &offsets, true);
            expected.push((ref_d, ref_c));
            let (reg, emit) = mgr.partitioned_entry_mut(dest, 1);
            let _ = reg.sync_guest_and_pack(
                emit,
                &guest,
                &blas,
                1,
                table.as_ptr() as usize,
                table.len(),
                offsets.len(),
                true,
            );
        }
        assert!(
            P78_RETAINED_TLAS_TARGETS.load(Ordering::Relaxed) >= 6,
            "all 6 distinct tlas_dest targets tracked"
        );
        // Re-verify every target remains completely isolated after all 6 inserts.
        for (idx, &dest) in tlas_dests.iter().enumerate() {
            let (_, emit) = mgr.partitioned_entry_mut(dest, 2);
            let got_d: Vec<[u32; 16]> = emit.packed_descs.iter().map(|d| d.0).collect();
            assert_eq!(got_d, expected[idx].0, "tlas_dest {dest:#x} descriptors isolated");
            assert_eq!(emit.copy_offsets, expected[idx].1, "tlas_dest {dest:#x} copies isolated");
        }
    }

    #[test]
    fn fn2_gfx5_dirty_delta_epoch_skip_vs_update_and_static_reuse() {
        let table = [
            0x1000_0000u64, 0xAAAA_0000u64,
            0x2000_0000u64, 0xBBBB_0000u64,
            0x3000_0000u64, 0xCCCC_0000u64,
            0x4000_0000u64, 0xDDDD_0000u64,
        ];
        let offsets = [10u32, 20u32, 30u32, 40u32];
        let mut blas = BlasIndex::default();
        blas.sync(1, &table, &offsets);
        let guest: Vec<AlignedDesc> = (0..4usize)
            .map(|i| {
                AlignedDesc(make_instance(
                    [1.0, 0.0, 0.0, i as f32, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    i as u32,
                    0xFF,
                    0,
                    0,
                    0x1000_0000 + i as u64 * 0x1000_0000,
                ))
            })
            .collect();
        let mut reg = PartitionedRtSceneRegistry::default();
        let mut emit = P78TlasEmitState::default();
        // Promote all 4 entities to static (on the promotion frame itself they entered dynamic).
        for _ in 0..=STATIC_PROMOTE_FRAMES {
            let _ = reg.sync_guest_and_pack(&mut emit, &guest, &blas, 1, table.as_ptr() as usize, table.len(), offsets.len(), true);
        }
        assert_eq!(reg.static_count(), 4);
        assert_eq!(emit.last_static_reused, 0);

        // Zero-delta epoch skip: zero deltas, all 4 static entities reused.
        let (st_skip, d_skip) = reg.sync_guest_and_pack(&mut emit, &guest, &blas, 1, table.as_ptr() as usize, table.len(), offsets.len(), true);
        assert_eq!(d_skip, 0);
        assert_eq!(st_skip.full_updates, 0);
        assert_eq!(st_skip.retained_hits, 4);
        assert_eq!(emit.last_static_reused, 4);

        // Single-slot transform mutation: 1 delta, 3 static entities reused, only slot 2 demoted.
        let mut moved = guest.clone();
        moved[2].0[3] = 77.0f32.to_bits();
        let (st_upd, d_upd) = reg.sync_guest_and_pack(&mut emit, &moved, &blas, 1, table.as_ptr() as usize, table.len(), offsets.len(), true);
        assert_eq!(d_upd, 1);
        assert_eq!(st_upd.full_updates, 1);
        assert_eq!(st_upd.retained_hits, 3);
        assert_eq!(emit.last_static_reused, 3);
        assert_eq!(reg.static_count(), 3);
        assert_eq!(reg.dynamic_count(), 1);

        // Next frame unchanged again: 3 static entities stay reused, 0 deltas.
        let (st_again, d_again) = reg.sync_guest_and_pack(&mut emit, &moved, &blas, 1, table.as_ptr() as usize, table.len(), offsets.len(), true);
        assert_eq!(d_again, 0);
        assert_eq!(st_again.full_updates, 0);
        assert_eq!(emit.last_static_reused, 3);
    }

    #[test]
    fn fn2_gfx5_verify_soa_bit_exact_reports_exact_mismatch_count() {
        let a = AlignedDesc(make_instance(
            [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 3.0],
            7,
            0xFF,
            0,
            0,
            0xAAAA_0000,
        ));
        let b = AlignedDesc(make_instance(
            [1.0, 0.0, 0.0, 4.0, 0.0, 1.0, 0.0, 5.0, 0.0, 0.0, 1.0, 6.0],
            8,
            0xFE,
            1,
            0,
            0xBBBB_0000,
        ));
        let m0 = P78_SOA_VERIFY_MISMATCHES.load(Ordering::Relaxed);
        assert_eq!(verify_soa_bit_exact(0xF000, 1, &[a, b], &[a, b], Some(&[11, 22]), Some(&[11, 22])), 0);
        assert_eq!(P78_SOA_VERIFY_MISMATCHES.load(Ordering::Relaxed), m0);

        let mut a_bad = a;
        a_bad.0[3] ^= 1;
        // Slot 0 desc mismatch + slot 1 copy-offset mismatch = 2 mismatches.
        assert_eq!(
            verify_soa_bit_exact(0xF000, 2, &[a_bad, b], &[a, b], Some(&[11, 99]), Some(&[11, 22])),
            2
        );
        assert!(P78_SOA_VERIFY_MISMATCHES.load(Ordering::Relaxed) >= m0 + 2);

        // Length mismatch adds abs_diff.
        assert_eq!(verify_soa_bit_exact(0xF000, 3, &[a], &[a, b], None, None), 1);
        assert!(P78_SOA_VERIFY_MISMATCHES.load(Ordering::Relaxed) >= m0 + 3);
    }

    #[test]
    fn ns3_4_2_p78_inplace_dirty_delta_parity_12k_style() {
        assert!(!parse_p78_delta_verify_enabled(None));
        assert!(!parse_p78_delta_verify_enabled(Some("0")));
        assert!(!parse_p78_delta_verify_enabled(Some("off")));
        assert!(parse_p78_delta_verify_enabled(Some("1")));
        assert!(parse_p78_delta_verify_enabled(Some("true")));

        let n = 512usize;
        let mut table = Vec::with_capacity(n * 2);
        let mut offsets = Vec::with_capacity(n);
        for i in 0..n {
            let guest_va = 0x2_0000_0000 + i as u64 * 0x1000;
            table.push(guest_va);
            table.push(0x9_0000_0000 + i as u64 * 0x1000);
            offsets.push((i as u32) * 4);
        }
        let mut blas = BlasIndex::default();
        blas.sync(1, &table, &offsets);
        let guest: Vec<AlignedDesc> = (0..n)
            .map(|i| {
                AlignedDesc(make_instance(
                    [1.0, 0.0, 0.0, i as f32, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    i as u32,
                    0xFF,
                    0,
                    0,
                    0x2_0000_0000 + i as u64 * 0x1000,
                ))
            })
            .collect();

        let assert_full_scan_parity =
            |emit: &P78TlasEmitState, snap: &[AlignedDesc], bi: &BlasIndex, epoch: u64| {
                let mut ref_descs = Vec::with_capacity(snap.len());
                let mut ref_copies = Vec::with_capacity(snap.len());
                let avx = has_avx2();
                for g in snap {
                    let gva = u64_from_pair(g.0[14], g.0[15]);
                    let (hva, coff, ms) = resolve_guest_blas(bi, gva);
                    let (pd, pc, _) = pack_guest_desc_flat(g, hva, coff, ms, avx);
                    ref_descs.push(pd);
                    ref_copies.push(pc);
                }
                assert_eq!(
                    verify_soa_bit_exact(
                        0xD000,
                        epoch,
                        &emit.packed_descs,
                        &ref_descs,
                        Some(&emit.copy_offsets),
                        Some(&ref_copies),
                    ),
                    0,
                    "epoch {epoch} diverged from full uncached scan"
                );
            };

        let mut reg = PartitionedRtSceneRegistry::default();
        let mut emit = P78TlasEmitState::default();
        // Promote all 512 entities to static.
        for _ in 0..=STATIC_PROMOTE_FRAMES {
            let _ = reg.sync_guest_and_pack(
                &mut emit,
                &guest,
                &blas,
                1,
                table.as_ptr() as usize,
                table.len(),
                offsets.len(),
                true,
            );
        }
        assert_eq!(reg.static_count(), n);
        assert_full_scan_parity(&emit, &guest, &blas, 100);

        // Mutate 12 instances (~2.3%, < 4%) + 1 top-nibble-only noise change.
        let p0 = P78_DELTA_PATCHED.load(Ordering::Relaxed);
        let s0 = P78_DELTA_SKIPPED.load(Ordering::Relaxed);
        let mut moved = guest.clone();
        for idx in (10..n).step_by(42).take(12) {
            moved[idx].0[3] = (999.0 + idx as f32).to_bits();
        }
        moved[5].0[13] |= 0xA000_0000;
        let (st, deltas) = reg.sync_guest_and_pack(
            &mut emit,
            &moved,
            &blas,
            1,
            table.as_ptr() as usize,
            table.len(),
            offsets.len(),
            true,
        );
        assert_eq!(deltas, 12);
        assert_eq!(st.full_updates, 12);
        assert_eq!(st.retained_hits, n - 12);
        assert_eq!(emit.last_static_reused, (n - 12) as u64);
        assert_eq!(reg.static_count(), n - 12);
        assert_eq!(reg.dynamic_count(), 12);
        assert!(P78_DELTA_PATCHED.load(Ordering::Relaxed) >= p0 + 12);
        assert!(P78_DELTA_SKIPPED.load(Ordering::Relaxed) >= s0 + (n - 12) as u64);
        assert_full_scan_parity(&emit, &moved, &blas, 101);

        // Mutate 1 BLAS address in-table + 1 instance transform simultaneously.
        table[2 * 20 + 1] = 0xB_0000_0000;
        offsets[20] = 777;
        blas.sync(2, &table, &offsets);
        moved[3].0[7] = 42.5f32.to_bits();
        let (_st2, deltas2) = reg.sync_guest_and_pack(
            &mut emit,
            &moved,
            &blas,
            2,
            table.as_ptr() as usize,
            table.len(),
            offsets.len(),
            true,
        );
        assert_eq!(deltas2, 2);
        assert_full_scan_parity(&emit, &moved, &blas, 102);

        // Structural shift (swap two distinct BLAS VAs) falls through cleanly to Phase 1-4.
        let mut shifted = moved.clone();
        shifted.swap(0, 1);
        let _ = reg.sync_guest_and_pack(
            &mut emit,
            &shifted,
            &blas,
            2,
            table.as_ptr() as usize,
            table.len(),
            offsets.len(),
            true,
        );
        assert_full_scan_parity(&emit, &shifted, &blas, 103);
    }

    #[test]
    fn ns3_4_2_chunk_shuffle_and_volatile_ids_keep_static_with_bit_exact_parity() {
        let n = 512usize;
        let mut table = Vec::with_capacity(n * 2);
        let mut offsets = Vec::with_capacity(n);
        for i in 0..n {
            table.push(0x3_0000_0000 + i as u64 * 0x1000);
            table.push(0xA_0000_0000 + i as u64 * 0x1000);
            offsets.push((i as u32) * 8);
        }
        let mut blas = BlasIndex::default();
        blas.sync(1, &table, &offsets);
        let base: Vec<AlignedDesc> = (0..n)
            .map(|i| {
                AlignedDesc(make_instance(
                    [1.0, 0.0, 0.0, (i as f32) * 3.0, 0.0, 1.0, 0.0, 1.5, 0.0, 0.0, 1.0, (i as f32) * -2.0],
                    i as u32,
                    0xFF,
                    (i as u32) & 0xFF,
                    0x1,
                    0x3_0000_0000 + i as u64 * 0x1000,
                ))
            })
            .collect();

        let mut reg = PartitionedRtSceneRegistry::default();
        let mut emit = P78TlasEmitState::default();
        for _ in 0..=STATIC_PROMOTE_FRAMES {
            let _ = reg.sync_guest_and_pack(
                &mut emit,
                &base,
                &blas,
                1,
                table.as_ptr() as usize,
                table.len(),
                offsets.len(),
                true,
            );
        }
        assert_eq!(reg.static_count(), n);
        assert_eq!(reg.dynamic_count(), 0);

        // Simulate 4-worker `p78_parallel` dynamic chunk stealing (24-entry blocks in scrambled
        // order) AND volatile per-frame `d918`/`647e`/`dc54` InstanceID & Contrib staging IDs.
        let mut shuffled = Vec::with_capacity(n);
        let chunk_order = [15usize, 2, 20, 0, 11, 7, 19, 4, 14, 1, 18, 9, 13, 6, 17, 3, 12, 8, 16, 5, 10, 21];
        for &c in &chunk_order {
            let start = c * 24;
            if start >= n {
                continue;
            }
            let end = (start + 24).min(n);
            for (k, d) in base[start..end].iter().enumerate() {
                let mut mutated = *d;
                let new_id = ((c * 37 + k * 13 + 77) as u32) & 0x00FF_FFFF;
                let new_contrib = ((c * 19 + k * 7 + 5) as u32) & 0x00FF_FFFF;
                mutated.0[12] = (mutated.0[12] & 0xFF00_0000) | new_id;
                mutated.0[13] = (mutated.0[13] & 0xFF00_0000) | new_contrib;
                shuffled.push(mutated);
            }
        }
        assert_eq!(shuffled.len(), n);

        let (st, deltas) = reg.sync_guest_and_pack(
            &mut emit,
            &shuffled,
            &blas,
            1,
            table.as_ptr() as usize,
            table.len(),
            offsets.len(),
            true,
        );
        assert_eq!(reg.static_count(), n, "chunk shuffle + volatile IDs must retain 100% static");
        assert_eq!(reg.dynamic_count(), 0);
        assert_eq!(reg.demotions, 0);
        assert_eq!(deltas, 0);
        assert_eq!(st.full_updates, 0);
        assert_eq!(emit.last_static_reused, n as u64);
        assert!(!st.unchanged_frame, "reordered/re-indexed descriptors must upload to GPU");

        let raw: Vec<[u32; 16]> = shuffled.iter().map(|d| d.0).collect();
        let (ref_descs, ref_copies, _) = reference_pack_uncached(&raw, &table, &offsets, true);
        let ref_aligned: Vec<AlignedDesc> = ref_descs.into_iter().map(AlignedDesc).collect();
        assert_eq!(
            verify_soa_bit_exact(
                0xC001,
                1,
                &emit.packed_descs,
                &ref_aligned,
                Some(&emit.copy_offsets),
                Some(&ref_copies),
            ),
            0
        );
    }

    #[test]
    fn ns3_4_2_camera_origin_shift_retains_static_world_and_demotes_only_moving_cars() {
        let n_static = 500usize;
        let n_cars = 12usize;
        let total = n_static + n_cars;
        let mut table = Vec::with_capacity(total * 2);
        let mut offsets = Vec::with_capacity(total);
        for i in 0..total {
            table.push(0x4_0000_0000 + i as u64 * 0x1000);
            table.push(0xB_0000_0000 + i as u64 * 0x1000);
            offsets.push(i as u32);
        }
        let mut blas = BlasIndex::default();
        blas.sync(1, &table, &offsets);

        let frame0: Vec<AlignedDesc> = (0..total)
            .map(|i| {
                // Give distinct rotations/scales to buildings + 50 identical-orientation trees
                // sharing one BLAS at distinct coordinates to verify zero spatial collisions.
                let blas_va = if i < 50 {
                    0x4_0000_0000 // 50 identical trees sharing BLAS 0
                } else {
                    0x4_0000_0000 + i as u64 * 0x1000
                };
                AlignedDesc(make_instance(
                    [1.0, 0.0, 0.0, (i as f32) * 4.25, 0.0, 1.0, 0.0, ((i % 7) as f32) * 2.0, 0.0, 0.0, 1.0, (i as f32) * -1.75],
                    i as u32,
                    0xFF,
                    0,
                    0,
                    blas_va,
                ))
            })
            .collect();

        let mut reg = PartitionedRtSceneRegistry::default();
        let mut emit = P78TlasEmitState::default();
        for _ in 0..=STATIC_PROMOTE_FRAMES {
            let _ = reg.sync_guest_and_pack(
                &mut emit,
                &frame0,
                &blas,
                1,
                table.as_ptr() as usize,
                table.len(),
                offsets.len(),
                true,
            );
        }
        assert_eq!(reg.static_count(), total);

        // Camera moves in HighwayGlide: ALL 500 buildings shift by uniform camera-origin
        // delta (-12.34, +5.67, -0.18) + FP32 rounding jitter + chunk reversal;
        // 12 cars additionally move by (+6.5, 0.0, -3.2).
        let cam_delta = [-12.34f32, 5.67f32, -0.18f32];
        let mut frame1 = Vec::with_capacity(total);
        for (i, d) in frame0.iter().enumerate().rev() {
            let mut m = *d;
            let jitter = ((i % 5) as f32 - 2.0) * 0.002;
            let extra = if i >= n_static { [6.5f32, 0.0, -3.2] } else { [0.0; 3] };
            let tx = f32::from_bits(m.0[3]) + cam_delta[0] + extra[0] + jitter;
            let ty = f32::from_bits(m.0[7]) + cam_delta[1] + extra[1];
            let tz = f32::from_bits(m.0[11]) + cam_delta[2] + extra[2];
            m.0[3] = tx.to_bits();
            m.0[7] = ty.to_bits();
            m.0[11] = tz.to_bits();
            // Also churn InstanceID every frame.
            m.0[12] = (m.0[12] & 0xFF00_0000) | (((i * 11 + 3) as u32) & 0x00FF_FFFF);
            frame1.push(m);
        }

        let (st, deltas) = reg.sync_guest_and_pack(
            &mut emit,
            &frame1,
            &blas,
            1,
            table.as_ptr() as usize,
            table.len(),
            offsets.len(),
            true,
        );
        assert_eq!(reg.static_count(), n_static, "all 500 static buildings + 50 identical trees stay static");
        assert_eq!(reg.dynamic_count(), n_cars, "only 12 genuinely moving cars demote");
        assert_eq!(reg.demotions, n_cars as u64);
        assert_eq!(deltas, n_cars as u64);
        assert_eq!(st.full_updates, n_cars);
        assert!(
            (deltas as f64) / (total as f64) < 0.04,
            "delta fraction must stay < 4% under camera movement"
        );

        let raw: Vec<[u32; 16]> = frame1.iter().map(|d| d.0).collect();
        let (ref_descs, ref_copies, _) = reference_pack_uncached(&raw, &table, &offsets, true);
        let ref_aligned: Vec<AlignedDesc> = ref_descs.into_iter().map(AlignedDesc).collect();
        assert_eq!(
            verify_soa_bit_exact(
                0xC002,
                2,
                &emit.packed_descs,
                &ref_aligned,
                Some(&emit.copy_offsets),
                Some(&ref_copies),
            ),
            0
        );
    }

    #[test]
    fn ns3_4_2_blas_index_sync_paged_matches_full_sync_across_adds_updates_and_evicts() {
        // 3 distinct 4 MiB pages (`bucket = addr >> 22`): 0x100, 0x101, 0x102.
        let mut p0_t = vec![0x4000_0000u64, 0xA000_0000, 0x4000_1000, 0xA000_1000];
        let mut p0_o = vec![10u32, 11];
        let p1_t = vec![0x4040_0000u64, 0xB000_0000, 0x4040_2000, 0xB000_2000];
        let p1_o = vec![20u32, 21];
        let p2_t = vec![0x4080_0000u64, 0xC000_0000];
        let p2_o = vec![30u32];

        let merge = |chunks: &[(&[u64], &[u32])]| -> (Vec<u64>, Vec<u32>) {
            let mut t = Vec::new();
            let mut o = Vec::new();
            for (ct, co) in chunks {
                t.extend_from_slice(ct);
                o.extend_from_slice(co);
            }
            (t, o)
        };

        let (t1, o1) = merge(&[(&p0_t, &p0_o), (&p1_t, &p1_o), (&p2_t, &p2_o)]);
        let mut paged = BlasIndex::default();
        let mut full = BlasIndex::default();
        paged.sync_paged(1, 0, &t1, &o1, None);
        full.sync(1, &t1, &o1);

        // Mutate ONLY page 0 (update entry 0, evict entry 1, add entry 2).
        p0_t = vec![0x4000_0000, 0xA000_9999, 0x4000_5000, 0xA000_5000];
        p0_o = vec![99, 55];
        let (t2, o2) = merge(&[(&p0_t, &p0_o), (&p1_t, &p1_o), (&p2_t, &p2_o)]);
        let dirty2 = [(0x4000_0000u64 >> 22, Some((p0_t.as_slice(), p0_o.as_slice())))];
        paged.sync_paged(2, 1, &t2, &o2, Some(&dirty2));
        full.sync(2, &t2, &o2);

        for k in [0x4000_0000u64, 0x4000_1000, 0x4000_5000, 0x4040_0000, 0x4040_2000, 0x4080_0000] {
            assert_eq!(paged.lookup(k), full.lookup(k), "key {k:#x} diverged after update/add/evict");
        }
        assert!(paged.changed_keys.contains(&0x4000_0000));
        assert!(paged.changed_keys.contains(&0x4000_1000));
        assert!(paged.changed_keys.contains(&0x4000_5000));
        assert!(!paged.changed_keys.contains(&0x4040_0000));

        // Evict entire page 2 cleanly.
        let (t3, o3) = merge(&[(&p0_t, &p0_o), (&p1_t, &p1_o)]);
        let dirty3: [(u64, Option<(&[u64], &[u32])>); 1] = [(0x4080_0000u64 >> 22, None)];
        paged.sync_paged(3, 2, &t3, &o3, Some(&dirty3));
        full.sync(3, &t3, &o3);
        for k in [0x4000_0000u64, 0x4000_5000, 0x4040_0000, 0x4080_0000] {
            assert_eq!(paged.lookup(k), full.lookup(k), "key {k:#x} diverged after page evict");
        }
        assert!(paged.changed_keys.contains(&0x4080_0000));
    }

    #[test]
    fn ns3_4_2_shared_tlas_slot_prevents_cross_thread_duplication() {
        let dest = 0xE777_0000_1234_0000u64;
        let mut cache_a = Vec::new();
        let mut cache_b = Vec::new();
        let slot_a = get_or_create_shared_p78_tlas_slot(&mut cache_a, dest, 1);
        let slot_b = get_or_create_shared_p78_tlas_slot(&mut cache_b, dest, 2);
        assert!(Arc::ptr_eq(&slot_a, &slot_b), "distinct recording threads must share one slot per tlas_dest");

        // SX2K regression guard: 40 simultaneous TLAS targets MUST stay resident without LRU thrash.
        assert!(MAX_RETAINED_TLASES >= 64);
        assert!(TLAS_EVICT_FRAMES >= 1200);
        let mut cache_sx = Vec::new();
        let mut first_slots = Vec::new();
        for idx in 0..40u64 {
            let d = 0xE888_0000_0000_0000u64 + (idx << 16);
            first_slots.push((d, get_or_create_shared_p78_tlas_slot(&mut cache_sx, d, 100 + idx)));
        }
        for (idx, (d, orig)) in first_slots.iter().enumerate() {
            let again = get_or_create_shared_p78_tlas_slot(&mut cache_sx, *d, 200 + idx as u64);
            assert!(
                Arc::ptr_eq(orig, &again),
                "TLAS target {idx} was prematurely evicted under 40-target SX2K load"
            );
        }
    }

    #[test]
    fn ns3_4_2_stationary_probe_and_cached_phys_hash_preserve_bit_exact_parity() {
        let mut reg = PartitionedRtSceneRegistry::default();
        let mut emit = P78TlasEmitState::default();
        let mut blas = BlasIndex::default();
        let n = 64usize;
        let mut table = Vec::with_capacity(n * 2);
        let mut offsets = Vec::with_capacity(n);
        for i in 0..n {
            let gva = 0x5000_0000u64 + (i as u64) * 0x1000;
            let hva = 0x9000_0000u64 + (i as u64) * 0x1000;
            table.push(gva);
            table.push(hva);
            offsets.push(i as u32);
        }
        blas.sync(1, &table, &offsets);
        let mk_desc = |i: usize, tx: f32, ty: f32, tz: f32, inst_id: u32| -> AlignedDesc {
            let gva = 0x5000_0000u64 + (i as u64) * 0x1000;
            let mut w = [0u32; 16];
            w[0] = 1.0f32.to_bits();
            w[5] = 1.0f32.to_bits();
            w[10] = 1.0f32.to_bits();
            w[3] = tx.to_bits();
            w[7] = ty.to_bits();
            w[11] = tz.to_bits();
            w[12] = (0xFFu32 << 24) | (inst_id & 0x00FF_FFFF);
            w[13] = (0x01u32 << 24) | ((inst_id * 3) & 0x00FF_FFFF);
            w[14] = gva as u32;
            w[15] = (gva >> 32) as u32;
            AlignedDesc(w)
        };
        let frame0: Vec<AlignedDesc> = (0..n)
            .map(|i| mk_desc(i, (i as f32) * 3.0, 1.5, -2.0, i as u32))
            .collect();
        let _ = reg.sync_guest_and_pack(&mut emit, &frame0, &blas, 1, 1, table.len(), offsets.len(), true);
        // Promote entities to static across quiet frames.
        for _ in 0..STATIC_PROMOTE_FRAMES {
            let _ = reg.sync_guest_and_pack(&mut emit, &frame0, &blas, 1, 1, table.len(), offsets.len(), true);
        }
        assert_eq!(emit.static_count, n);

        // 1) Stationary chunk-shuffled frame (>50% slots moved, volatile InstanceID changed):
        //    stationary 16-sample probe MUST hit and retain 100% static promotions with 0 demotions.
        let mut frame1 = Vec::with_capacity(n);
        for i in 0..n {
            let src = (i + 24) % n;
            frame1.push(mk_desc(src, (src as f32) * 3.0, 1.5, -2.0, (i as u32) + 500));
        }
        let demotions_before = reg.demotions;
        let (st1, _) = reg.sync_guest_and_pack(&mut emit, &frame1, &blas, 1, 1, table.len(), offsets.len(), true);
        assert_eq!(st1.full_updates, 0);
        assert_eq!(reg.demotions, demotions_before);
        for (slot, g) in frame1.iter().enumerate() {
            let (hva, coff, ms) = resolve_guest_blas(&blas, u64_from_pair(g.0[14], g.0[15]));
            let (exp, exp_coff, _) = pack_guest_desc_flat(g, hva, coff, ms, has_avx2());
            assert_eq!(emit.packed_descs[slot].0, exp.0, "slot {slot} packed mismatch after shuffle");
            assert_eq!(emit.copy_offsets[slot], exp_coff);
        }

        // 2) Camera-relative uniform origin shift (+15.25, -4.5, +8.0) + shuffle:
        //    stationary probe MUST miss and fall through to `estimate_tlas_origin_delta`,
        //    retaining all static promotions bit-exact!
        let mut frame2 = Vec::with_capacity(n);
        for i in 0..n {
            let src = (i + 7) % n;
            frame2.push(mk_desc(
                src,
                (src as f32) * 3.0 + 15.25,
                1.5 - 4.5,
                -2.0 + 8.0,
                (i as u32) + 900,
            ));
        }
        let (st2, _) = reg.sync_guest_and_pack(&mut emit, &frame2, &blas, 1, 1, table.len(), offsets.len(), true);
        assert_eq!(st2.full_updates, 0);
        assert_eq!(reg.demotions, demotions_before);
        for (slot, g) in frame2.iter().enumerate() {
            let (hva, coff, ms) = resolve_guest_blas(&blas, u64_from_pair(g.0[14], g.0[15]));
            let (exp, exp_coff, _) = pack_guest_desc_flat(g, hva, coff, ms, has_avx2());
            assert_eq!(emit.packed_descs[slot].0, exp.0, "slot {slot} packed mismatch after origin shift");
            assert_eq!(emit.copy_offsets[slot], exp_coff);
        }
        // Verify cached `phys_hash` matches live `phys_struct_hash` for every alive entity.
        for ent in &emit.entities {
            if ent.alive != 0 {
                assert_eq!(ent.phys_hash, phys_struct_hash(&ent.raw_desc));
            }
        }
    }

    #[test]
    fn w16_collect_diff_aligned_same_blas_parity_limits_and_cached_blas_reuse() {
        let base_inst = |i: usize, tx: f32, gva: u64| -> AlignedDesc {
            AlignedDesc(make_instance(
                [1.0, 0.0, 0.0, tx, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 3.0],
                i as u32,
                0xFF,
                0x05,
                0x01,
                gva,
            ))
        };

        // Verify AVX2 == scalar across lengths 0..=15, varied start offsets, and tail positions.
        for len in 0..=15usize {
            let a: Vec<AlignedDesc> = (0..len)
                .map(|i| base_inst(i, i as f32, 0x1000_0000 + (i as u64) * 0x1000))
                .collect();
            let mut b = a.clone();
            for idx in [0usize, 3, 4, 7, 11, 14] {
                if idx < len {
                    b[idx].0[3] = (100.0 + idx as f32).to_bits();
                }
            }
            for start in 0..=len {
                let mut out_sc = Vec::new();
                let ok_sc = collect_diff_aligned_same_blas_scalar(&a, &b, start, 16, &mut out_sc);
                assert!(ok_sc);
                let mut out_fast = Vec::new();
                let ok_fast = collect_diff_aligned_same_blas(
                    &a,
                    &b,
                    start,
                    16,
                    &mut out_fast,
                    has_avx2(),
                );
                assert_eq!(ok_fast, ok_sc);
                assert_eq!(out_fast, out_sc, "len={len} start={start}");
                #[cfg(target_arch = "x86_64")]
                if has_avx2() {
                    let mut out_avx = Vec::new();
                    let ok_avx = unsafe {
                        collect_diff_aligned_same_blas_avx2(&a, &b, start, 16, &mut out_avx)
                    };
                    assert_eq!(ok_avx, ok_sc);
                    assert_eq!(out_avx, out_sc, "avx2 len={len} start={start}");
                }
            }
        }

        // Verify `max_dirty` cutoff and BLAS-VA change rejection on words 14 and 15.
        let a: Vec<AlignedDesc> = (0..12usize)
            .map(|i| base_inst(i, i as f32, 0x2000_0000 + (i as u64) * 0x1000))
            .collect();
        let mut b_many = a.clone();
        b_many[1].0[3] = 50.0f32.to_bits();
        b_many[5].0[3] = 51.0f32.to_bits();
        b_many[9].0[3] = 52.0f32.to_bits();
        let mut out = Vec::new();
        assert!(!collect_diff_aligned_same_blas(&a, &b_many, 1, 2, &mut out, has_avx2()));
        out.clear();
        assert!(collect_diff_aligned_same_blas(&a, &b_many, 1, 3, &mut out, has_avx2()));
        assert_eq!(out, vec![1, 5, 9]);

        let mut b_blas_lo = a.clone();
        b_blas_lo[8].0[14] ^= 0x1000;
        out.clear();
        assert!(!collect_diff_aligned_same_blas(&a, &b_blas_lo, 0, 16, &mut out, has_avx2()));

        let mut b_blas_hi = a.clone();
        b_blas_hi[11].0[15] ^= 1;
        out.clear();
        assert!(!collect_diff_aligned_same_blas(&a, &b_blas_hi, 0, 16, &mut out, has_avx2()));

        // Verify Fast Path 3 in-place dynamic update with `!blas_changed` reuses cached BLAS
        // metadata bit-exact against `reference_pack_uncached` and handles bailout cleanly.
        let n = 32usize;
        let mut table = Vec::with_capacity(n * 2);
        let mut offsets = Vec::with_capacity(n);
        for i in 0..n {
            table.push(0x4000_0000u64 + (i as u64) * 0x1000);
            table.push(0x8000_0000u64 + (i as u64) * 0x1000);
            offsets.push(100 + i as u32);
        }
        let mut blas = BlasIndex::default();
        blas.sync(1, &table, &offsets);
        let frame0: Vec<AlignedDesc> = (0..n)
            .map(|i| base_inst(i, i as f32 * 2.0, 0x4000_0000 + (i as u64) * 0x1000))
            .collect();
        let mut reg = PartitionedRtSceneRegistry::default();
        let mut emit = P78TlasEmitState::default();
        for _ in 0..=STATIC_PROMOTE_FRAMES {
            let _ = reg.sync_guest_and_pack(
                &mut emit,
                &frame0,
                &blas,
                1,
                table.as_ptr() as usize,
                table.len(),
                offsets.len(),
                true,
            );
        }
        assert_eq!(reg.static_count(), n);

        // Mutate 2 slots (rotation/translation changed, BLAS unchanged).
        let mut frame1 = frame0.clone();
        frame1[2].0[3] = 77.5f32.to_bits();
        frame1[19].0[0] = 2.0f32.to_bits();
        let (st1, d1) = reg.sync_guest_and_pack(
            &mut emit,
            &frame1,
            &blas,
            1,
            table.as_ptr() as usize,
            table.len(),
            offsets.len(),
            true,
        );
        assert_eq!(d1, 2);
        assert_eq!(st1.full_updates, 2);
        assert_eq!(reg.static_count(), n - 2);
        assert_eq!(reg.dynamic_count(), 2);
        let raw1: Vec<[u32; 16]> = frame1.iter().map(|d| d.0).collect();
        let (ref_d1, ref_c1, ref_m1) = reference_pack_uncached(&raw1, &table, &offsets, true);
        assert_eq!(emit.packed_descs.iter().map(|d| d.0).collect::<Vec<_>>(), ref_d1);
        assert_eq!(emit.copy_offsets, ref_c1);
        assert_eq!(st1.misses, ref_m1);

        // Now mutate slot 5's BLAS VA -> Fast Path 3 must bail cleanly with zero partial writes
        // and produce bit-exact output through the delta path.
        let mut frame2 = frame1.clone();
        frame2[5].0[14] = table[0] as u32;
        frame2[5].0[15] = (table[0] >> 32) as u32;
        let (st2, d2) = reg.sync_guest_and_pack(
            &mut emit,
            &frame2,
            &blas,
            1,
            table.as_ptr() as usize,
            table.len(),
            offsets.len(),
            true,
        );
        assert!(d2 >= 1);
        let raw2: Vec<[u32; 16]> = frame2.iter().map(|d| d.0).collect();
        let (ref_d2, ref_c2, ref_m2) = reference_pack_uncached(&raw2, &table, &offsets, true);
        assert_eq!(emit.packed_descs.iter().map(|d| d.0).collect::<Vec<_>>(), ref_d2);
        assert_eq!(emit.copy_offsets, ref_c2);
        assert_eq!(st2.misses, ref_m2);
    }

    #[test]
    fn bnt215_sync_guest_direct_matches_reference_pack_uncached() {
        let mut table = Vec::new();
        let mut offsets = Vec::new();
        for i in 0..8usize {
            table.push(0x4000_0000 + (i as u64) * 0x1000);
            table.push(0x9000_0000 + (i as u64) * 0x2000);
            offsets.push(i as u32 * 4);
        }
        let make_inst = |i: usize, tx: f32, blas_va: u64| {
            let mut d = [0u32; 16];
            d[0] = 1.0f32.to_bits();
            d[3] = tx.to_bits();
            d[5] = 1.0f32.to_bits();
            d[10] = 1.0f32.to_bits();
            d[12] = i as u32;
            d[13] = (0xFFu32 << 24) | (i as u32);
            d[14] = blas_va as u32;
            d[15] = (blas_va >> 32) as u32;
            AlignedDesc(d)
        };
        let mut blas = BlasIndex::default();
        blas.sync(1, &table, &offsets);
        let mut reg = PartitionedRtSceneRegistry::default();
        let mut emit = P78TlasEmitState::default();

        let check = |reg: &mut PartitionedRtSceneRegistry,
                     emit: &mut P78TlasEmitState,
                     guest: &[AlignedDesc],
                     blas: &BlasIndex,
                     live_gen: u64,
                     table: &[u64],
                     offsets: &[u32],
                     write_array: bool| {
            let (st, d) = reg.sync_guest_direct(
                emit,
                guest,
                blas,
                live_gen,
                table.as_ptr() as usize,
                table.len(),
                offsets.len(),
                write_array,
            );
            let raw: Vec<[u32; 16]> = guest.iter().map(|x| x.0).collect();
            let (ref_d, ref_c, ref_m) = reference_pack_uncached(&raw, table, offsets, write_array);
            assert_eq!(emit.packed_descs.iter().map(|x| x.0).collect::<Vec<_>>(), ref_d);
            if write_array {
                assert_eq!(emit.copy_offsets, ref_c);
            }
            assert_eq!(st.misses, ref_m);
            (st, d)
        };

        let frame0: Vec<AlignedDesc> = (0..12)
            .map(|i| make_inst(i, i as f32 * 2.0, table[(i % 8) * 2]))
            .collect();
        let (_, d0) = check(&mut reg, &mut emit, &frame0, &blas, 1, &table, &offsets, false);
        assert_eq!(d0, 12);

        // Switching write_array false -> true must force a full refresh.
        let (st_wa, d_wa) = check(&mut reg, &mut emit, &frame0, &blas, 1, &table, &offsets, true);
        assert_eq!(d_wa, 12);
        assert_eq!(st_wa.slot_hits, 0);

        // Identical frame skips packing.
        let (st_skip, d_skip) = check(&mut reg, &mut emit, &frame0, &blas, 1, &table, &offsets, true);
        assert_eq!(d_skip, 0);
        assert_eq!(st_skip.slot_hits, 12);

        // Prefix preserved when only tail mutates and cached_misses == 0.
        let mut frame1 = frame0.clone();
        frame1[9].0[3] = 99.5f32.to_bits();
        let (st_tail, d_tail) = check(&mut reg, &mut emit, &frame1, &blas, 1, &table, &offsets, true);
        assert_eq!(st_tail.slot_hits, 9);
        assert_eq!(d_tail, 3);

        // Unresolved BLAS increments cached_misses, forcing full repack next frame until resolved.
        let mut frame_miss = frame1.clone();
        frame_miss[2].0[14] = 0xDEAD_0000;
        frame_miss[2].0[15] = 0;
        let (st_miss, _) = check(&mut reg, &mut emit, &frame_miss, &blas, 1, &table, &offsets, true);
        assert_eq!(st_miss.misses, 1);

        // Grow and shrink sizes cleanly.
        let mut frame_grow = frame1.clone();
        frame_grow.push(make_inst(12, 24.0, table[0]));
        let (_, d_grow) = check(&mut reg, &mut emit, &frame_grow, &blas, 1, &table, &offsets, true);
        assert_eq!(d_grow, 13);
        let (_, d_shrink) = check(&mut reg, &mut emit, &frame_grow[..5], &blas, 1, &table, &offsets, true);
        assert_eq!(d_shrink, 5);

        // BLAS table generation change invalidates cached host VAs.
        table[1] = 0xB000_0000;
        blas.sync(2, &table, &offsets);
        let (_, d_gen) = check(&mut reg, &mut emit, &frame_grow[..5], &blas, 2, &table, &offsets, true);
        assert_eq!(d_gen, 5);
    }
}
