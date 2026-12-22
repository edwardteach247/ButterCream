//! Wave 4 CPU optimizations (`57-larp-more-better`, `W9C+-3`):
//! 1. Stage / `stand_idle` elision: skip per-stage root-constant & descriptor
//!    re-binding when a stage carries no live bindings (`stand_idle`).
//! 2. Fast sub-64B & unrolled AVX2 guest-memory copy (`copy_sub64_avx2` /
//!    `copy_fast`), eliminating `rep movsb` startup latency on small guest
//!    buffer reads (`< 64 B`) and unaligned copies.
//!
//! Dead scaffolding `LARP_W4_PLACED_SRV_CACHE` and `LARP_W4_MEMO_V2` were
//! deleted (0 callers, `srv 0/0`, `memo 0/0`; see `regressions-and-decisions.md`).
//! Active switches default to ON and can be disabled individually via
//! `LARP_W4_STAGE_ELIDE=0` or `LARP_W4_GUEST_READ_FAST=0`.
//! `LARP_W4_STATS=1` prints per-second elision & copy statistics.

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
static GUEST_READ_FAST: Gate = Gate::new("LARP_W4_GUEST_READ_FAST", "wave4 fast AVX2 sub-64B guest read");

/// Stage / `stand_idle` elision switch (default ON; `LARP_W4_STAGE_ELIDE=0` disables).
#[inline(always)]
pub(crate) fn stage_elide() -> bool {
    STAGE_ELIDE.on()
}

/// Fast AVX2 guest-memory read switch (default ON; `LARP_W4_GUEST_READ_FAST=0` disables).
#[inline(always)]
pub(crate) fn guest_read_fast() -> bool {
    GUEST_READ_FAST.on()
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
static READ_CALLS: Count = Count::new();
static READ_FAST: Count = Count::new();
static READ_SUB64: Count = Count::new();
static READ_BYTES: Count = Count::new();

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

/// Logs one-second wave-4 statistics when `LARP_W4_STATS=1`.
pub(crate) fn line() {
    if !stats_on() {
        return;
    }
    let st_t = STAGE_TRIED.take();
    let st_e = STAGE_ELIDED.take();
    let r_c = READ_CALLS.take();
    let r_f = READ_FAST.take();
    let r_s = READ_SUB64.take();
    let r_b = READ_BYTES.take();
    let pct = |num: u64, den: u64| {
        if den == 0 {
            0.0
        } else {
            (num as f64) * 100.0 / (den as f64)
        }
    };
    tracing::info!(
        "  w4: stage {st_e}/{st_t} ({:.1}% elided), read {r_f}/{r_c} fast ({r_s} <64B, {:.1} MB)",
        pct(st_e, st_t),
        r_b as f64 / (1024.0 * 1024.0),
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

/// Fast AVX2 copy for `< 64 B` slices (`larp_read_in_place_fast` tail cascade).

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
    fn stand_idle_elide_only_elides_truly_empty_stages() {
        assert!(stand_idle_elide(0, 0, 0, 0) == stage_elide());
        assert!(!stand_idle_elide(1, 0, 0, 0));
        assert!(!stand_idle_elide(0, 1, 0, 0));
        assert!(!stand_idle_elide(0, 0, 1, 0));
        assert!(!stand_idle_elide(0, 0, 0, 1));
    }
}
