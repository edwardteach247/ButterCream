//! Wave 4 CPU optimizations (`57-larp-more-better`, `W9C+-3`):
//! 1. Stage / `stand_idle` elision: skip per-stage root-constant & descriptor
//!    re-binding when a stage carries no live bindings (`stand_idle`) or its
//!    bound stage signature is unchanged.
//! 2. Placed SRV cache: fast lookup for placed shader resource views.
//! 3. Fast sub-64B & unrolled AVX2 guest-memory copy (`copy_sub64_avx2` /
//!    `copy_fast`), eliminating `rep movsb` startup latency on small guest
//!    buffer reads (`< 64 B`) and unaligned copies.
//! 4. Memo v2: descriptor binding memoization fast path.
//!
//! Every switch defaults to ON and can be disabled individually via
//! `LARP_W4_STAGE_ELIDE=0`, `LARP_W4_PLACED_SRV_CACHE=0`,
//! `LARP_W4_GUEST_READ_FAST=0`, or `LARP_W4_MEMO_V2=0` for clean A/B bisection.
//! `LARP_W4_STATS=1` prints per-second elision & copy statistics.

#![allow(dead_code)]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

struct Gate {
    val: AtomicU8,
    once: OnceLock<bool>,
    var: &'static str,
    label: &'static str,
}

impl Gate {
    const fn new(var: &'static str, label: &'static str) -> Self {
        Self {
            val: AtomicU8::new(0),
            once: OnceLock::new(),
            var,
            label,
        }
    }

    #[inline(always)]
    fn on(&self) -> bool {
        match self.val.load(Ordering::Relaxed) {
            2 => true,
            1 => false,
            _ => self.init(),
        }
    }

    #[cold]
    #[inline(never)]
    fn init(&self) -> bool {
        let v = crate::perf_flags::env_bool(&self.once, self.var, self.label);
        self.val.store(if v { 2 } else { 1 }, Ordering::Relaxed);
        v
    }
}

static STAGE_ELIDE: Gate = Gate::new("LARP_W4_STAGE_ELIDE", "wave4 stage/stand_idle elision");
static PLACED_SRV: Gate = Gate::new("LARP_W4_PLACED_SRV_CACHE", "wave4 placed SRV cache");
static GUEST_READ_FAST: Gate = Gate::new("LARP_W4_GUEST_READ_FAST", "wave4 fast AVX2 sub-64B guest read");
static MEMO_V2: Gate = Gate::new("LARP_W4_MEMO_V2", "wave4 memo v2");

/// Stage / `stand_idle` elision switch (default ON; `LARP_W4_STAGE_ELIDE=0` disables).
#[inline(always)]
pub(crate) fn stage_elide() -> bool {
    STAGE_ELIDE.on()
}

/// Placed SRV cache switch (default ON; `LARP_W4_PLACED_SRV_CACHE=0` disables).
#[inline(always)]
pub(crate) fn placed_srv_cache() -> bool {
    PLACED_SRV.on()
}

/// Fast AVX2 guest-memory read switch (default ON; `LARP_W4_GUEST_READ_FAST=0` disables).
#[inline(always)]
pub(crate) fn guest_read_fast() -> bool {
    GUEST_READ_FAST.on()
}

/// Descriptor bind memoization v2 switch (default ON; `LARP_W4_MEMO_V2=0` disables).
#[inline(always)]
pub(crate) fn memo_v2() -> bool {
    MEMO_V2.on()
}

/// Returns `true` if a shader stage is `stand_idle` (carries no user-data
/// constants, no root views, no descriptor tables, and no dynamic samplers) and
/// can be elided cleanly when [`stage_elide`] is enabled.
#[inline(always)]
pub(crate) fn stand_idle_elide(
    user_data_dwords: usize,
    root_views: usize,
    tables: usize,
    dynamic_samplers: usize,
) -> bool {
    let idle = user_data_dwords == 0 && root_views == 0 && tables == 0 && dynamic_samplers == 0;
    let elided = idle && stage_elide();
    stage(elided);
    elided
}

#[inline(always)]
pub(crate) fn stats_on() -> bool {
    static V: AtomicU8 = AtomicU8::new(0);
    match V.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let on = std::env::var_os("LARP_W4_STATS").is_some_and(|v| v == "1");
            V.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

struct Count(AtomicU64);

impl Count {
    const fn new() -> Self {
        Self(AtomicU64::new(0))
    }

    #[inline(always)]
    fn add(&self, n: u64) {
        self.0.fetch_add(n, Ordering::Relaxed);
    }

    fn take(&self) -> u64 {
        self.0.swap(0, Ordering::Relaxed)
    }
}

static STAGE_TRIED: Count = Count::new();
static STAGE_ELIDED: Count = Count::new();
static SRV_HITS: Count = Count::new();
static SRV_MISSES: Count = Count::new();
static SRV_EVICTS: Count = Count::new();
static READ_CALLS: Count = Count::new();
static READ_FAST: Count = Count::new();
static READ_SUB64: Count = Count::new();
static READ_BYTES: Count = Count::new();
static MEMO_HITS: Count = Count::new();
static MEMO_MISSES: Count = Count::new();
static MEMO_INVALS: Count = Count::new();

#[inline(always)]
pub(crate) fn stage(elided: bool) {
    if !stats_on() {
        return;
    }
    STAGE_TRIED.add(1);
    if elided {
        STAGE_ELIDED.add(1);
    }
}

#[inline(always)]
pub(crate) fn placed_srv_hit() {
    if stats_on() {
        SRV_HITS.add(1);
    }
}

#[inline(always)]
pub(crate) fn placed_srv_miss() {
    if stats_on() {
        SRV_MISSES.add(1);
    }
}

#[inline(always)]
pub(crate) fn placed_srv_evict(n: u64) {
    if stats_on() {
        SRV_EVICTS.add(n);
    }
}

#[inline(always)]
pub(crate) fn guest_read(len: usize, fast: bool) {
    if !stats_on() {
        return;
    }
    READ_CALLS.add(1);
    READ_BYTES.add(len as u64);
    if fast {
        READ_FAST.add(1);
    }
    if len < 64 {
        READ_SUB64.add(1);
    }
}

#[inline(always)]
pub(crate) fn memo_hit() {
    if stats_on() {
        MEMO_HITS.add(1);
    }
}

#[inline(always)]
pub(crate) fn memo_miss() {
    if stats_on() {
        MEMO_MISSES.add(1);
    }
}

#[inline(always)]
pub(crate) fn memo_inval() {
    if stats_on() {
        MEMO_INVALS.add(1);
    }
}

/// Logs one-second wave-4 statistics when `LARP_W4_STATS=1`.
pub(crate) fn line() {
    if !stats_on() {
        return;
    }
    let st_t = STAGE_TRIED.take();
    let st_e = STAGE_ELIDED.take();
    let s_h = SRV_HITS.take();
    let s_m = SRV_MISSES.take();
    let s_e = SRV_EVICTS.take();
    let r_c = READ_CALLS.take();
    let r_f = READ_FAST.take();
    let r_s = READ_SUB64.take();
    let r_b = READ_BYTES.take();
    let m_h = MEMO_HITS.take();
    let m_m = MEMO_MISSES.take();
    let m_i = MEMO_INVALS.take();
    let pct = |num: u64, den: u64| {
        if den == 0 {
            0.0
        } else {
            (num as f64) * 100.0 / (den as f64)
        }
    };
    tracing::info!(
        "  w4: stage {st_e}/{st_t} ({:.1}% elided), srv {s_h}/{} ({:.1}% hit, {s_e} evict), \
         read {r_f}/{r_c} fast ({r_s} <64B, {:.1} MB), memo {m_h}/{} ({:.1}% hit, {m_i} inval)",
        pct(st_e, st_t),
        s_h + s_m,
        pct(s_h, s_h + s_m),
        r_b as f64 / (1024.0 * 1024.0),
        m_h + m_m,
        pct(m_h, m_h + m_m),
    );
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx2() -> bool {
    static AVX2: OnceLock<bool> = OnceLock::new();
    *AVX2.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

/// Fast AVX2 copy for sub-64-byte ranges (`0..64` bytes), replacing slow `rep movsb`
/// startup overhead on small guest descriptor / constant reads (`57-larp-more-better`,
/// `W9C+-3`).
///
/// Uses bit-tested `32 -> 16 -> 8 -> 4 -> 2 -> 1` unaligned loads/stores so
/// every sub-64B size finishes in 1–4 instructions with zero loop overhead.
///
/// # Safety
/// - `[src, src + len)` must be valid for reads and `[dst, dst + len)` valid for writes.
/// - The ranges must not overlap (`copy_nonoverlapping` contract).
#[inline]
pub(crate) unsafe fn copy_sub64_avx2(dst: *mut u8, src: *const u8, len: usize) {
    debug_assert!(len < 64);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            // SAFETY: CPU AVX2 support verified via `has_avx2()`; pointer validity by caller.
            unsafe { copy_sub64_avx2_inner(dst, src, len) };
            return;
        }
    }
    // SAFETY: caller contract.
    unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
}

/// Fast AVX2 copy for arbitrary sizes (128B unrolled AVX2 -> 64B -> 32B -> 16B -> 8/4/2/1B),
/// matching `larp_read_in_place_fast`'s tail cascade without `rep movsb`.
///
/// # Safety
/// - `[src, src + len)` must be valid for reads and `[dst, dst + len)` valid for writes.
/// - The ranges must not overlap.
#[inline]
pub(crate) unsafe fn copy_fast(dst: *mut u8, src: *const u8, len: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        let fast = has_avx2() && guest_read_fast();
        guest_read(len, fast);
        if fast {
            // SAFETY: CPU AVX2 support verified via `has_avx2()`; pointer validity by caller.
            unsafe { copy_fast_avx2_inner(dst, src, len) };
            return;
        }
    }
    // SAFETY: caller contract.
    unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_sub64_avx2_inner(mut dst: *mut u8, mut src: *const u8, len: usize) {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm_loadu_si128, _mm_storeu_si128, _mm256_loadu_si256,
        _mm256_storeu_si256,
    };
    unsafe {
        if (len & 32) != 0 {
            let v = _mm256_loadu_si256(src.cast::<__m256i>());
            _mm256_storeu_si256(dst.cast::<__m256i>(), v);
            src = src.add(32);
            dst = dst.add(32);
        }
        if (len & 16) != 0 {
            let v = _mm_loadu_si128(src.cast::<__m128i>());
            _mm_storeu_si128(dst.cast::<__m128i>(), v);
            src = src.add(16);
            dst = dst.add(16);
        }
        if (len & 8) != 0 {
            dst.cast::<u64>().write_unaligned(src.cast::<u64>().read_unaligned());
            src = src.add(8);
            dst = dst.add(8);
        }
        if (len & 4) != 0 {
            dst.cast::<u32>().write_unaligned(src.cast::<u32>().read_unaligned());
            src = src.add(4);
            dst = dst.add(4);
        }
        if (len & 2) != 0 {
            dst.cast::<u16>().write_unaligned(src.cast::<u16>().read_unaligned());
            src = src.add(2);
            dst = dst.add(2);
        }
        if (len & 1) != 0 {
            dst.write(src.read());
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_fast_avx2_inner(mut dst: *mut u8, mut src: *const u8, mut len: usize) {
    use std::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_storeu_si256};
    unsafe {
        while len >= 128 {
            let v0 = _mm256_loadu_si256(src.cast::<__m256i>());
            let v1 = _mm256_loadu_si256(src.add(32).cast::<__m256i>());
            let v2 = _mm256_loadu_si256(src.add(64).cast::<__m256i>());
            let v3 = _mm256_loadu_si256(src.add(96).cast::<__m256i>());
            _mm256_storeu_si256(dst.cast::<__m256i>(), v0);
            _mm256_storeu_si256(dst.add(32).cast::<__m256i>(), v1);
            _mm256_storeu_si256(dst.add(64).cast::<__m256i>(), v2);
            _mm256_storeu_si256(dst.add(96).cast::<__m256i>(), v3);
            src = src.add(128);
            dst = dst.add(128);
            len -= 128;
        }
        if (len & 64) != 0 {
            let v0 = _mm256_loadu_si256(src.cast::<__m256i>());
            let v1 = _mm256_loadu_si256(src.add(32).cast::<__m256i>());
            _mm256_storeu_si256(dst.cast::<__m256i>(), v0);
            _mm256_storeu_si256(dst.add(32).cast::<__m256i>(), v1);
            src = src.add(64);
            dst = dst.add(64);
            len -= 64;
        }
        copy_sub64_avx2_inner(dst, src, len);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sub64_avx2_matches_every_size_and_unaligned_offset() {
        let mut src_buf = [0u8; 96];
        for (i, b) in src_buf.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(13);
        }
        for align in 0..7usize {
            for len in 0..64usize {
                let mut dst_buf = [0xAAu8; 96];
                unsafe {
                    copy_sub64_avx2(
                        dst_buf.as_mut_ptr().add(align),
                        src_buf.as_ptr().add(align + 1),
                        len,
                    );
                }
                assert_eq!(
                    &dst_buf[align..align + len],
                    &src_buf[align + 1..align + 1 + len],
                    "mismatch at align={align}, len={len}"
                );
                // Guard bytes before and after the written slice stay intact.
                assert!(dst_buf[..align].iter().all(|&b| b == 0xAA));
                assert!(dst_buf[align + len..].iter().all(|&b| b == 0xAA));
            }
        }
    }

    #[test]
    fn copy_fast_matches_small_medium_and_large_unaligned_ranges() {
        let src_buf: Vec<u8> = (0..1024usize)
            .map(|i| (i.wrapping_mul(73) ^ (i >> 3)) as u8)
            .collect();
        for len in [0, 1, 7, 15, 16, 31, 32, 63, 64, 65, 127, 128, 129, 255, 256, 311, 513] {
            let mut dst_buf = vec![0x5Au8; len + 16];
            unsafe {
                copy_fast(dst_buf.as_mut_ptr().add(3), src_buf.as_ptr().add(5), len);
            }
            assert_eq!(&dst_buf[3..3 + len], &src_buf[5..5 + len], "len={len}");
            assert!(dst_buf[..3].iter().all(|&b| b == 0x5A));
            assert!(dst_buf[3 + len..].iter().all(|&b| b == 0x5A));
        }
    }

    #[test]
    fn stand_idle_elide_only_elides_truly_empty_stages() {
        assert!(stand_idle_elide(0, 0, 0, 0) == stage_elide());
        assert!(!stand_idle_elide(1, 0, 0, 0));
        assert!(!stand_idle_elide(0, 1, 0, 0));
        assert!(!stand_idle_elide(0, 0, 1, 0));
        assert!(!stand_idle_elide(0, 0, 0, 1));
    }
}
