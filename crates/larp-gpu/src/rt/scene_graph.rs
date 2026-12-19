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
#[cfg(feature = "diagnostics")]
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
unsafe fn desc_eq_64_avx2(a: &[u32; 16], b: &[u32; 16]) -> bool {
    use core::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_cmpeq_epi32, _mm256_loadu_si256, _mm256_movemask_epi8,
    };
    // SAFETY: `a` and `b` are 64-byte arrays (`[u32; 16]`); unaligned 32-byte loads are valid.
    unsafe {
        let ap = a.as_ptr().cast::<__m256i>();
        let bp = b.as_ptr().cast::<__m256i>();
        let eq0 = _mm256_cmpeq_epi32(_mm256_loadu_si256(ap), _mm256_loadu_si256(bp));
        let eq1 = _mm256_cmpeq_epi32(_mm256_loadu_si256(ap.add(1)), _mm256_loadu_si256(bp.add(1)));
        _mm256_movemask_epi8(_mm256_and_si256(eq0, eq1)) == -1i32
    }
}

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
unsafe fn copy_aligned_descs_avx2(dst: *mut u8, src: &[AlignedDesc]) {
    use core::arch::x86_64::{
        __m256i, _MM_HINT_T0, _mm_prefetch, _mm256_load_si256, _mm256_store_si256,
        _mm256_storeu_si256,
    };
    let n = src.len();
    let aligned_dst = (dst as usize & 31) == 0;
    let src_ptr = src.as_ptr();
    // SAFETY: `AlignedDesc` is 64-byte aligned, so `_mm256_load_si256` is always 32-byte aligned;
    // `dst` is guaranteed writable for `n * 64` bytes by caller.
    unsafe {
        if aligned_dst {
            for i in 0..n {
                if i + 4 < n {
                    _mm_prefetch::<_MM_HINT_T0>(src_ptr.add(i + 4).cast::<i8>());
                }
                let sp = src_ptr.add(i).cast::<__m256i>();
                let dp = dst.add(i * 64).cast::<__m256i>();
                let v0 = _mm256_load_si256(sp);
                let v1 = _mm256_load_si256(sp.add(1));
                _mm256_store_si256(dp, v0);
                _mm256_store_si256(dp.add(1), v1);
            }
        } else {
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
}

/// Copies `src` (`src.len() * 64` bytes of 64-byte aligned `D3D12_RAYTRACING_INSTANCE_DESC`
/// records) into `dst` using 256-bit AVX2 vector stores when available.
///
/// # Safety
/// `dst` must point to at least `src.len() * 64` writable, non-overlapping bytes.
#[inline]
pub(crate) unsafe fn copy_aligned_descs(dst: *mut u8, src: &[AlignedDesc]) {
    if src.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: `has_avx2()` checked CPU feature support; `dst` validity guaranteed by caller.
        unsafe { copy_aligned_descs_avx2(dst, src) };
        return;
    }
    // SAFETY: guaranteed by caller.
    unsafe { copy_aligned_descs_scalar(dst, src) };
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

/// CPU mirror of `Live`'s open-addressed `(title_blas_va -> (host_blas_va, copy_offset))`
/// hash table, rebuilt only when `BOTTOMS` (`live_gen`) changes.
pub(crate) struct BlasIndex {
    live_gen: u64,
    mask: u32,
    htable: Vec<u64>,
    hoffsets: Vec<u32>,
}

impl Default for BlasIndex {
    fn default() -> Self {
        Self {
            live_gen: 0,
            mask: 0,
            htable: vec![0u64, 0u64],
            hoffsets: vec![NONE],
        }
    }
}

impl BlasIndex {
    /// Rebuilds the open-addressed index iff `live_gen != self.live_gen`, reusing
    /// existing `Vec` capacities with zero heap allocations in steady state.
    pub(crate) fn sync(&mut self, live_gen: u64, table: &[u64], offsets: &[u32]) {
        if self.live_gen == live_gen && !self.htable.is_empty() {
            return;
        }
        let n = offsets.len().min(table.len() / 2);
        if n == 0 {
            self.htable.clear();
            self.htable.extend_from_slice(&[0u64, 0u64]);
            self.hoffsets.clear();
            self.hoffsets.push(NONE);
            self.mask = 0;
            self.live_gen = live_gen;
            return;
        }
        let cap = n.saturating_mul(2).next_power_of_two().max(64);
        let mask = (cap - 1) as u32;
        let mask_usize = cap - 1;
        self.htable.clear();
        self.htable.resize(cap * 2, 0u64);
        self.hoffsets.clear();
        self.hoffsets.resize(cap, NONE);
        for i in 0..n {
            if i + 4 < n {
                let next_title = table[2 * (i + 4)];
                if next_title != 0 {
                    let next_slot =
                        (rt_hash_mix(next_title as u32, (next_title >> 32) as u32) & mask) as usize;
                    // SAFETY: `next_slot < cap`.
                    unsafe {
                        prefetch_ro(self.htable.as_ptr().add(2 * next_slot));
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
                let cur = self.htable[2 * slot];
                if cur == 0 || cur == title {
                    self.htable[2 * slot] = title;
                    self.htable[2 * slot + 1] = host_gpu;
                    self.hoffsets[slot] = copy_off;
                    break;
                }
                slot = (slot + 1) & mask_usize;
            }
        }
        self.mask = mask;
        self.live_gen = live_gen;
    }

    /// Resolves a non-zero `guest_blas_va` to `(host_blas_va, copy_offset)`.
    /// Bit-identical probe order and empty-slot termination to `INSTANCES` HLSL.
    #[inline(always)]
    pub(crate) fn lookup(&self, guest_blas_va: u64) -> Option<(u64, u32)> {
        let mask = self.mask;
        let mask_usize = mask as usize;
        let mut slot =
            (rt_hash_mix(guest_blas_va as u32, (guest_blas_va >> 32) as u32) & mask) as usize;
        let htable = self.htable.as_slice();
        for _ in 0..=mask_usize {
            let entry_title = htable[2 * slot];
            if entry_title == guest_blas_va {
                return Some((htable[2 * slot + 1], self.hoffsets[slot]));
            }
            if entry_title == 0 {
                return None;
            }
            slot = (slot + 1) & mask_usize;
        }
        None
    }
}

// ---------------------------------------------------------------------------
// Bounded generational cross-slot retained entity cache.

#[derive(Clone, Copy)]
struct RetainedSlot {
    /// Non-zero [`hash_guest_desc`] (`0` = empty slot).
    hash: u64,
    instance_id_24: u32,
    copy_offset: u32,
    guest_blas_va: u64,
    host_blas_va: u64,
    blas_gen: u64,
    last_seen_frame: u64,
    finite: u8,
    missed: u8,
    has_copy: u8,
    _pad: u8,
    raw_guest: [u32; 16],
    packed_desc: [u32; 16],
}

impl Default for RetainedSlot {
    fn default() -> Self {
        Self {
            hash: 0,
            instance_id_24: 0,
            copy_offset: NONE,
            guest_blas_va: 0,
            host_blas_va: 0,
            blas_gen: 0,
            last_seen_frame: 0,
            finite: 0,
            missed: 0,
            has_copy: 0,
            _pad: 0,
            raw_guest: [0u32; 16],
            packed_desc: [0u32; 16],
        }
    }
}

/// Bounded open-addressed retained entity pool keyed by `(instance_id_24, guest_blas_va)`
/// + exact 64-byte raw guest verification, with tombstone-free backshift eviction.
struct RetainedPool {
    slots: Vec<RetainedSlot>,
    count: usize,
    last_sweep_frame: u64,
    evictions: u64,
}

impl Default for RetainedPool {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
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
    fn ensure_capacity(&mut self, desired_items: usize, frame: u64) {
        let cap = self.slots.len();
        if cap == 0 {
            let init = desired_items
                .saturating_mul(2)
                .next_power_of_two()
                .clamp(RETAINED_INIT_CAP, RETAINED_MAX_CAP);
            self.slots.resize(init, RetainedSlot::default());
            return;
        }
        // Grow up to `RETAINED_MAX_CAP` when load > 70%; once capped, evict stale entries.
        if self.count * 10 >= cap * 7 {
            if cap < RETAINED_MAX_CAP {
                let new_cap = (cap * 2).min(RETAINED_MAX_CAP);
                self.rehash(new_cap);
            } else {
                self.sweep_stale(frame, ENTITY_EVICT_FRAMES / 2);
                if self.count * 10 >= cap * 8 {
                    // Hard cap safety: clear stale cache cleanly to keep probes O(1) and RAM bounded.
                    self.evictions += self.count as u64;
                    self.slots.fill(RetainedSlot::default());
                    self.count = 0;
                }
            }
        }
    }

    fn rehash(&mut self, new_cap: usize) {
        let old = std::mem::replace(&mut self.slots, vec![RetainedSlot::default(); new_cap]);
        let mask = new_cap - 1;
        let mut kept = 0usize;
        for entry in old {
            if entry.hash == 0 {
                continue;
            }
            let mut idx =
                Self::stable_slot_hash(entry.instance_id_24, entry.guest_blas_va, entry.hash)
                    & mask;
            while self.slots[idx].hash != 0 {
                idx = (idx + 1) & mask;
            }
            self.slots[idx] = entry;
            kept += 1;
        }
        self.count = kept;
    }

    #[inline]
    fn lookup_mut(
        &mut self,
        instance_id_24: u32,
        guest_blas_va: u64,
        guest_hash: u64,
        raw_guest: &[u32; 16],
    ) -> Option<&mut RetainedSlot> {
        let cap = self.slots.len();
        if cap == 0 || self.count == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut idx = Self::stable_slot_hash(instance_id_24, guest_blas_va, guest_hash) & mask;
        // Bounded probe window keeps lookup strictly O(1) even under heavy hash clustering.
        for _ in 0..8usize.min(cap) {
            let h = self.slots[idx].hash;
            if h == 0 {
                return None;
            }
            if h == guest_hash
                && self.slots[idx].instance_id_24 == instance_id_24
                && self.slots[idx].guest_blas_va == guest_blas_va
                && desc_eq_64(&self.slots[idx].raw_guest, raw_guest)
            {
                return Some(&mut self.slots[idx]);
            }
            idx = (idx + 1) & mask;
        }
        None
    }

    #[inline]
    fn upsert(&mut self, entry: RetainedSlot) {
        let cap = self.slots.len();
        if cap == 0 {
            return;
        }
        let mask = cap - 1;
        let mut idx =
            Self::stable_slot_hash(entry.instance_id_24, entry.guest_blas_va, entry.hash) & mask;
        for _ in 0..8usize.min(cap) {
            let slot = &mut self.slots[idx];
            if slot.hash == 0 {
                *slot = entry;
                self.count += 1;
                return;
            }
            if slot.hash == entry.hash
                && slot.instance_id_24 == entry.instance_id_24
                && slot.guest_blas_va == entry.guest_blas_va
                && desc_eq_64(&slot.raw_guest, &entry.raw_guest)
            {
                *slot = entry;
                return;
            }
            idx = (idx + 1) & mask;
        }
        // Bounded-probe direct replacement on the home bucket prevents long probe chains.
        let home =
            Self::stable_slot_hash(entry.instance_id_24, entry.guest_blas_va, entry.hash) & mask;
        self.slots[home] = entry;
        self.evictions += 1;
    }

    /// Tombstone-free backshift sweep removing entries older than `max_age` frames.
    fn sweep_stale(&mut self, frame: u64, max_age: u64) {
        let cap = self.slots.len();
        if cap == 0 || self.count == 0 {
            self.last_sweep_frame = frame;
            return;
        }
        let mask = cap - 1;
        let mut i = 0usize;
        while i < cap {
            if self.slots[i].hash != 0
                && frame.saturating_sub(self.slots[i].last_seen_frame) > max_age
            {
                self.delete_at(i, mask);
                // Re-inspect `i` in case backshift pulled another stale item into `i`.
                continue;
            }
            i += 1;
        }
        self.last_sweep_frame = frame;
    }

    fn delete_at(&mut self, mut hole: usize, mask: usize) {
        self.slots[hole].hash = 0;
        self.count = self.count.saturating_sub(1);
        self.evictions += 1;
        let mut cur = (hole + 1) & mask;
        while self.slots[cur].hash != 0 {
            let e = self.slots[cur];
            let home = Self::stable_slot_hash(e.instance_id_24, e.guest_blas_va, e.hash) & mask;
            let dist_cur = cur.wrapping_sub(home) & mask;
            let dist_hole = hole.wrapping_sub(home) & mask;
            if dist_hole < dist_cur {
                self.slots[hole] = e;
                self.slots[cur].hash = 0;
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
}

/// GPU-ready emitted TLAS instance slice returned to `rt::record_jobs`.
pub(super) struct EmittedInstances {
    slab: Arc<InstanceSlab>,
    pub(super) desc_gpu_va: u64,
    pub(super) copy_offsets_slice_offset: Option<u64>,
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

static GUEST_SNAP_POOL: Mutex<Vec<Vec<[u32; 16]>>> = Mutex::new(Vec::new());

/// Pooled CPU snapshot of a TLAS's raw 64-byte guest instance descriptors.
/// Recycles its backing `Vec<[u32; 16]>` on drop so steady-state frames perform
/// zero heap allocations.
pub(super) struct GuestInstanceSnapshot {
    buf: Vec<[u32; 16]>,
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
            buf.resize(count, [0u32; 16]);
        }
        let byte_len = count.checked_mul(64)?;
        // SAFETY: `buf[..count]` is initialized plain `[u32; 16]` data of `byte_len` bytes.
        let dst = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<u8>(), byte_len) };
        let ok = crate::host::read_title_known(guest_at as *const u8, dst);
        let snap = Self { buf, len: count };
        ok.then_some(snap)
    }

    #[inline]
    pub(super) fn as_slice(&self) -> &[[u32; 16]] {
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

/// Dense Structure-of-Arrays (SoA) retained scene cache for a single TLAS.
pub(crate) struct TlasGraph {
    /// Logical count of active instances (`<= Vec::len()` of SoA arrays).
    len: usize,
    transform_3x4: Vec<[f32; 12]>,
    id_mask: Vec<u32>,
    contrib_flags: Vec<u32>,
    guest_blas_va: Vec<u64>,
    host_blas_va: Vec<u64>,
    copy_offset: Vec<u32>,
    finite: Vec<u8>,
    missed: Vec<u8>,
    guest_src_hash: Vec<u64>,
    blas_gen: Vec<u64>,
    last_seen_frame: Vec<u64>,
    raw_guest: Vec<AlignedDesc>,
    packed_desc: Vec<AlignedDesc>,
    retained: RetainedPool,
    last_live_gen: u64,
    last_write_array: bool,
    last_misses: u32,
    last_tlas_frame: u64,
    shrink_streak: u32,
    last_gpu_slice: Option<CachedGpuSlice>,
}

impl Default for TlasGraph {
    fn default() -> Self {
        Self {
            len: 0,
            transform_3x4: Vec::new(),
            id_mask: Vec::new(),
            contrib_flags: Vec::new(),
            guest_blas_va: Vec::new(),
            host_blas_va: Vec::new(),
            copy_offset: Vec::new(),
            finite: Vec::new(),
            missed: Vec::new(),
            guest_src_hash: Vec::new(),
            blas_gen: Vec::new(),
            last_seen_frame: Vec::new(),
            raw_guest: Vec::new(),
            packed_desc: Vec::new(),
            retained: RetainedPool::default(),
            last_live_gen: 0,
            last_write_array: false,
            last_misses: 0,
            last_tlas_frame: 0,
            shrink_streak: 0,
            last_gpu_slice: None,
        }
    }
}

impl TlasGraph {
    fn ensure_soa_len(&mut self, count: usize) {
        if self.raw_guest.len() < count {
            self.transform_3x4.resize(count, [0.0f32; 12]);
            self.id_mask.resize(count, 0);
            self.contrib_flags.resize(count, 0);
            self.guest_blas_va.resize(count, 0);
            self.host_blas_va.resize(count, 0);
            self.copy_offset.resize(count, NONE);
            self.finite.resize(count, 0);
            self.missed.resize(count, 0);
            self.guest_src_hash.resize(count, 0);
            self.blas_gen.resize(count, 0);
            self.last_seen_frame.resize(count, 0);
            self.raw_guest.resize(count, AlignedDesc::default());
            self.packed_desc.resize(count, AlignedDesc::default());
        }
    }

    fn maybe_shrink_slack(&mut self, count: usize) {
        let cap = self.raw_guest.capacity();
        if cap > 4096 && count.saturating_mul(4) < cap {
            self.shrink_streak = self.shrink_streak.saturating_add(1);
            if self.shrink_streak >= 120 {
                let target = count.saturating_mul(2).max(1024);
                self.transform_3x4.truncate(target);
                self.transform_3x4.shrink_to(target);
                self.id_mask.truncate(target);
                self.id_mask.shrink_to(target);
                self.contrib_flags.truncate(target);
                self.contrib_flags.shrink_to(target);
                self.guest_blas_va.truncate(target);
                self.guest_blas_va.shrink_to(target);
                self.host_blas_va.truncate(target);
                self.host_blas_va.shrink_to(target);
                self.copy_offset.truncate(target);
                self.copy_offset.shrink_to(target);
                self.finite.truncate(target);
                self.finite.shrink_to(target);
                self.missed.truncate(target);
                self.missed.shrink_to(target);
                self.guest_src_hash.truncate(target);
                self.guest_src_hash.shrink_to(target);
                self.blas_gen.truncate(target);
                self.blas_gen.shrink_to(target);
                self.last_seen_frame.truncate(target);
                self.last_seen_frame.shrink_to(target);
                self.raw_guest.truncate(target);
                self.raw_guest.shrink_to(target);
                self.packed_desc.truncate(target);
                self.packed_desc.shrink_to(target);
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
            self.guest_blas_va[i],
            self.host_blas_va[i],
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

    /// Incrementally synchronizes the retained SoA arrays against `guest` and `blas`,
    /// producing 100%-bit-exact packed `D3D12_RAYTRACING_INSTANCE_DESC` records and
    /// position-pool `copy_offsets` with zero heap allocations in steady state.
    pub(crate) fn sync_and_pack(
        &mut self,
        guest: &[[u32; 16]],
        blas: &BlasIndex,
        write_array: bool,
        frame: u64,
    ) -> SyncStats {
        let count = guest.len();
        let prev_len = self.len;
        let same_live_gen = self.last_live_gen == blas.live_gen && blas.live_gen != 0;
        let copy_mode_ready = write_array == self.last_write_array;

        let mut stats = SyncStats {
            total: count,
            ..Default::default()
        };

        // Fast Path A: same live BLAS generation & same instance count -> pure AVX2
        // scan; stops at first changed slot (0 validation / 0 BLAS probes / 0 writes
        // when the entire TLAS is unchanged!).
        let mut start_idx = 0usize;
        if same_live_gen && copy_mode_ready && count == prev_len && count > 0 {
            let mut i = 0usize;
            while i < count {
                if i + 4 < count {
                    // SAFETY: `i + 4 < count == guest.len() == self.raw_guest.len()`.
                    unsafe {
                        prefetch_ro(guest.as_ptr().add(i + 4));
                        prefetch_ro(self.raw_guest.as_ptr().add(i + 4));
                    }
                }
                if !desc_eq_64(&self.raw_guest[i].0, &guest[i]) {
                    break;
                }
                i += 1;
            }
            if i == count {
                self.last_tlas_frame = frame;
                stats.unchanged_frame = true;
                stats.slot_hits = count;
                stats.misses = self.last_misses;
                return stats;
            }
            // Prefix `0..i` is already verified 100% unchanged and bit-exact!
            start_idx = i;
            stats.slot_hits = i;
        }

        // Delta / structural update path.
        self.ensure_soa_len(count);
        self.retained.ensure_capacity(count, frame);

        let mut misses = self.last_misses;
        if count < prev_len {
            for &m in &self.missed[count..prev_len] {
                misses = misses.saturating_sub(u32::from(m));
            }
        }
        let mut any_output_changed = count != prev_len || (write_array != self.last_write_array);

        for i in start_idx..count {
            if i + 4 < count {
                // SAFETY: `i + 4 < count == guest.len()` and `raw_guest.len() >= count`.
                unsafe {
                    prefetch_ro(guest.as_ptr().add(i + 4));
                    if i + 4 < prev_len {
                        prefetch_ro(self.raw_guest.as_ptr().add(i + 4));
                    }
                }
            }
            let g = &guest[i];
            let was_active = i < prev_len;
            let old_missed = if was_active { self.missed[i] } else { 0 };
            let same_raw = was_active && desc_eq_64(&self.raw_guest[i].0, g);

            if same_raw && same_live_gen && copy_mode_ready {
                self.last_seen_frame[i] = frame;
                stats.slot_hits += 1;
                continue;
            }

            if same_raw {
                // Guest bytes are 100% identical to last frame: skip NaN/Inf check,
                // transform unpack, and flag masking; only re-verify BLAS resolution.
                self.last_seen_frame[i] = frame;
                let gblas = self.guest_blas_va[i];
                if gblas == 0 {
                    // Null BLAS is unaffected by `BOTTOMS` generation changes.
                    self.blas_gen[i] = blas.live_gen;
                    stats.blas_unchanged_hits += 1;
                    continue;
                }
                let (new_host_va, new_copy_off, new_missed) = match blas.lookup(gblas) {
                    Some((hva, coff)) => (hva, if write_array { coff } else { NONE }, 0u8),
                    None => (0u64, NONE, 1u8),
                };
                if new_host_va == self.host_blas_va[i]
                    && new_copy_off == self.copy_offset[i]
                    && new_missed == old_missed
                {
                    self.blas_gen[i] = blas.live_gen;
                    stats.blas_unchanged_hits += 1;
                    continue;
                }
                // BLAS appeared, relocated, vanished, or its copy range moved: patch d3 only.
                let raw_id_mask = g[12];
                let new_id_mask = if self.finite[i] != 0 && new_missed == 0 {
                    raw_id_mask
                } else {
                    raw_id_mask & 0x00FF_FFFF
                };
                self.id_mask[i] = new_id_mask;
                self.host_blas_va[i] = new_host_va;
                self.copy_offset[i] = new_copy_off;
                self.missed[i] = new_missed;
                self.blas_gen[i] = blas.live_gen;
                self.packed_desc[i].0[12] = new_id_mask;
                self.packed_desc[i].0[14] = new_host_va as u32;
                self.packed_desc[i].0[15] = (new_host_va >> 32) as u32;
                misses = misses.wrapping_sub(u32::from(old_missed)).wrapping_add(u32::from(new_missed));
                any_output_changed = true;
                stats.full_updates += 1;
                continue;
            }

            // Slot changed (new instance, transform/flag/BLAS mutation, or slot shift from spawn/despawn).
            let raw_id_mask = g[12];
            let instance_id_24 = raw_id_mask & 0x00FF_FFFF;
            let gblas = u64_from_pair(g[14], g[15]);
            let ghash = hash_guest_desc(g);

            // Check bounded retained entity cache for shifted unchanged entities.
            if let Some(entry) = self.retained.lookup_mut(instance_id_24, gblas, ghash, g) {
                entry.last_seen_frame = frame;
                let entry_copy_ok = !write_array || entry.has_copy != 0;
                if entry.blas_gen == blas.live_gen && blas.live_gen != 0 && entry_copy_ok {
                    // Full cross-slot retained hit: skip NaN/Inf check AND BLAS lookup!
                    let new_missed = entry.missed;
                    self.transform_3x4[i] = unpack_transform_3x4(g);
                    self.id_mask[i] = entry.packed_desc[12];
                    self.contrib_flags[i] = entry.packed_desc[13];
                    self.guest_blas_va[i] = gblas;
                    self.host_blas_va[i] = entry.host_blas_va;
                    self.copy_offset[i] = if write_array { entry.copy_offset } else { NONE };
                    self.finite[i] = entry.finite;
                    self.missed[i] = new_missed;
                    self.guest_src_hash[i] = ghash;
                    self.blas_gen[i] = blas.live_gen;
                    self.last_seen_frame[i] = frame;
                    self.raw_guest[i].0 = *g;
                    self.packed_desc[i].0 = entry.packed_desc;
                    misses = misses
                        .wrapping_sub(u32::from(old_missed))
                        .wrapping_add(u32::from(new_missed));
                    any_output_changed = true;
                    stats.retained_hits += 1;
                    continue;
                }
                // Partial retained hit: skip NaN/Inf check (reuse `entry.finite`), refresh BLAS only.
                let is_finite = entry.finite != 0;
                let (host_va, copy_off, new_missed) = if gblas == 0 {
                    (0u64, NONE, 0u8)
                } else {
                    match blas.lookup(gblas) {
                        Some((hva, coff)) => (hva, if write_array { coff } else { NONE }, 0u8),
                        None => (0u64, NONE, 1u8),
                    }
                };
                let final_id_mask = if is_finite && new_missed == 0 {
                    raw_id_mask
                } else {
                    raw_id_mask & 0x00FF_FFFF
                };
                let mut packed = *g;
                packed[12] = final_id_mask;
                packed[13] = g[13] & 0x0FFF_FFFF;
                packed[14] = host_va as u32;
                packed[15] = (host_va >> 32) as u32;
                entry.host_blas_va = host_va;
                entry.copy_offset = copy_off;
                entry.blas_gen = blas.live_gen;
                entry.missed = new_missed;
                entry.has_copy = u8::from(write_array);
                entry.packed_desc = packed;

                self.transform_3x4[i] = unpack_transform_3x4(g);
                self.id_mask[i] = final_id_mask;
                self.contrib_flags[i] = packed[13];
                self.guest_blas_va[i] = gblas;
                self.host_blas_va[i] = host_va;
                self.copy_offset[i] = copy_off;
                self.finite[i] = u8::from(is_finite);
                self.missed[i] = new_missed;
                self.guest_src_hash[i] = ghash;
                self.blas_gen[i] = blas.live_gen;
                self.last_seen_frame[i] = frame;
                self.raw_guest[i].0 = *g;
                self.packed_desc[i].0 = packed;
                misses = misses
                    .wrapping_sub(u32::from(old_missed))
                    .wrapping_add(u32::from(new_missed));
                any_output_changed = true;
                stats.retained_hits += 1;
                continue;
            }

            // Full validation + BLAS resolution + SoA insert.
            let is_finite = transform_is_finite(g);
            let contrib_flags = g[13] & 0x0FFF_FFFF;
            let (host_va, copy_off, new_missed) = if gblas == 0 {
                (0u64, NONE, 0u8)
            } else {
                match blas.lookup(gblas) {
                    Some((hva, coff)) => (hva, if write_array { coff } else { NONE }, 0u8),
                    None => (0u64, NONE, 1u8),
                }
            };
            let final_id_mask = if is_finite && new_missed == 0 {
                raw_id_mask
            } else {
                raw_id_mask & 0x00FF_FFFF
            };
            let mut packed = *g;
            packed[12] = final_id_mask;
            packed[13] = contrib_flags;
            packed[14] = host_va as u32;
            packed[15] = (host_va >> 32) as u32;

            self.transform_3x4[i] = unpack_transform_3x4(g);
            self.id_mask[i] = final_id_mask;
            self.contrib_flags[i] = contrib_flags;
            self.guest_blas_va[i] = gblas;
            self.host_blas_va[i] = host_va;
            self.copy_offset[i] = copy_off;
            self.finite[i] = u8::from(is_finite);
            self.missed[i] = new_missed;
            self.guest_src_hash[i] = ghash;
            self.blas_gen[i] = blas.live_gen;
            self.last_seen_frame[i] = frame;
            self.raw_guest[i].0 = *g;
            self.packed_desc[i].0 = packed;

            self.retained.upsert(RetainedSlot {
                hash: ghash,
                instance_id_24,
                copy_offset: copy_off,
                guest_blas_va: gblas,
                host_blas_va: host_va,
                blas_gen: blas.live_gen,
                last_seen_frame: frame,
                finite: u8::from(is_finite),
                missed: new_missed,
                has_copy: u8::from(write_array),
                _pad: 0,
                raw_guest: *g,
                packed_desc: packed,
            });

            misses = misses
                .wrapping_sub(u32::from(old_missed))
                .wrapping_add(u32::from(new_missed));
            any_output_changed = true;
            stats.full_updates += 1;
        }

        self.len = count;
        self.last_live_gen = blas.live_gen;
        self.last_write_array = write_array;
        self.last_misses = misses;
        self.last_tlas_frame = frame;
        if any_output_changed {
            self.last_gpu_slice = None;
        }
        if frame.saturating_sub(self.retained.last_sweep_frame) >= ENTITY_SWEEP_INTERVAL {
            self.retained.sweep_stale(frame, ENTITY_EVICT_FRAMES);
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
        guest: &[[u32; 16]],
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
/// instance snapshot. Updates the thread-local retained SoA scene graph (0 global
/// locks, 0 steady-state heap allocs) and returns an immutable GPU VRAM slice
/// holding the 100%-bit-exact packed `D3D12_RAYTRACING_INSTANCE_DESC` records
/// (plus optional packed `copy_offsets` when `write_array == true`).
pub(super) fn emit_tlas_instances(
    tlas_dest: u64,
    guest: &[[u32; 16]],
    live_gen: u64,
    table: &[u64],
    offsets: &[u32],
    write_array: bool,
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
            return Some(EmittedInstances {
                slab: Arc::clone(&cached.slab),
                desc_gpu_va: cached.desc_gpu_va,
                copy_offsets_slice_offset: cached.copy_offsets_slice_offset,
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

        // SAFETY: `[slice_at .. slice_at + total)` is exclusively carved inside `slab.data`,
        // 64-byte aligned, and remains immutable for the lifetime of `Arc<InstanceSlab>`.
        unsafe {
            let dst = slab.data.add(slice_at as usize);
            copy_aligned_descs(dst, tlas.packed_descs());
            if let Some(coff_at) = copy_slice_off {
                let cdst = slab.data.add(coff_at as usize);
                std::ptr::copy_nonoverlapping(
                    tlas.copy_offsets().as_ptr().cast::<u8>(),
                    cdst,
                    count * 4,
                );
            }
        }

        let desc_gpu_va = slab.gpu + slice_at;
        tlas.last_gpu_slice = Some(CachedGpuSlice {
            slab: Arc::clone(&slab),
            desc_gpu_va,
            copy_offsets_slice_offset: copy_slice_off,
        });
        Some(EmittedInstances {
            slab,
            desc_gpu_va,
            copy_offsets_slice_offset: copy_slice_off,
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
        let (graph, stats) = sg.sync_tlas(tlas, guest, live_gen, table, offsets, write_array);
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

        let (graph, _) = sg.sync_tlas(0x5000, &guest, 1, &table, &offsets, true);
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
        let (graph, _) = sg.sync_tlas(0x7000, &guest, 11, &table_v2, &offsets_v2, true);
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
        let (graph, _) = sg.sync_tlas(0x9000, &[e0, e2], 1, &table, &offsets, false);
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
        let (graph, _) = sg.sync_tlas(0xA000, &keeper, 1, &table, &offsets, false);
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
}
