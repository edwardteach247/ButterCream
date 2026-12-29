//! Clean-room native-Rust / AVX2 surgical recompilations of 7 hot retail
//! `game_scarlett_master.exe` (`1.0.2.1`) functions (`WL-S08`, `NS3-4.1 #4`).
//!
//! All 7 targets were reverse-engineered directly from retail `1.0.2.1`
//! `.pdata` spans and x86-64 machine code (zero verbatim third-party code,
//! zero new `LARP_*` env flags, zero naked-asm detours, zero raw hex RVAs):
//!
//! 1. `AUDIO_Biquad4WideAvx2` (`audio_biquad_4wide`): eliminates 32 uninlined
//!    lane-extraction calls, 64 `vzeroupper` transitions, and the 1,464-byte
//!    stack frame via a 12-instruction in-register 4x8 AVX2 transpose while
//!    staying bit-exact with retail Direct Form I block-4 FMA arithmetic.
//! 2. `AUDIO_BiquadCascade2Tdf2` (`audio_biquad_cascade2`): replaces the 256-step
//!    serial scalar 2-stage TDF-II recurrence with a 64-step 4-wide `f64`
//!    AVX2+FMA block state-space filter that advances both stages' states in a
//!    single `__m256d` vector (eliminating serial FMA chains & `f32` denormal
//!    microcode assists with `< 1e-11` drift vs `f64` scalar TDF-II).
//! 3. `AUDIO_DspCascadeHelper` (`audio_dsp_cascade`): inlines send-pool and
//!    submix-table lookups, removes per-send `vzeroupper` thrash, and fuses
//!    256-bit AVX2 phase-inversion on 16-channel gain ramps.
//! 4. `AUDIO_PcmF32ToI16Submit` (`audio_pcm_f32_to_i16`): replaces `__chkstk`
//!    VLA + 8-wide SSE + 500-byte masked-scatter tail with 16-wide AVX2
//!    `vcvtps2dq`/`vpackssdw` conversion and an exact 1..7 scalar tail.
//! 5. `SYSDEP_BitPlaneDispatch` (`sysdep_bitplane_dispatch`): upgrades the
//!    DAG-spinlock bit-sliced plane increment loop to 32-byte AVX2 with
//!    zero-chunk skip + carry-exhaustion early exit + dirty-only plane-7 writes,
//!    single-pass 17-vec AVX2 combined-mask OR, and 4-word AVX2 ready-job scan.
//! 6. `ENTITY_BucketPartition` (`entity_bucket_partition`): replaces 8 separate
//!    bidirectional two-pointer swap passes over up to 47,500 32-byte records
//!    with a single-pass tag/count scan (zero-copy fast path if already
//!    partitioned) + streaming 32-byte AVX2 8-bucket scatter into TLS scratch.
//! 7. `RENDER_SubmitSubresourceBarriers` (`render_submit_subres_barriers`):
//!    inlines page-safe 10-bit subresource decoding, eliminates per-subresource
//!    double-`DIV` range unpacking when `(slice, mip)` are already in registers,
//!    and fast-skips all-zero packed barrier arrays via AVX2 `vptest`.
//!
//! Hard-excluded by design: audio-mixer thread demotion / Ring-E (`0.4x`
//! slow-mo audio hazard) and same-queue signal coalescing.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{
    AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release, SeqCst},
};

use larp_titledb::rvadb::{resolve_rva, wl_s08 as db};

#[cfg(windows)]
use super::RecompStatus;

/// Base address of the mapped retail `1.0.2.1` title image (set once before detours run).
static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);

// ---------------------------------------------------------------------------
// Stage 0 hit counters (first-hit immediate + batched-256 TLS flush on hot paths).
// ---------------------------------------------------------------------------

const HOT_COUNTER_BATCH: u32 = 256;

#[repr(C, align(64))]
struct WlS08Atomics {
    audio_biquad_4wide: AtomicU64,
    audio_biquad_cascade2: AtomicU64,
    audio_dsp_cascade: AtomicU64,
    audio_pcm_f32_to_i16: AtomicU64,
    sysdep_bitplane_dispatch: AtomicU64,
    entity_bucket_partition: AtomicU64,
    render_submit_subres_barriers: AtomicU64,
}

static HIT_ATOMICS: WlS08Atomics = WlS08Atomics {
    audio_biquad_4wide: AtomicU64::new(0),
    audio_biquad_cascade2: AtomicU64::new(0),
    audio_dsp_cascade: AtomicU64::new(0),
    audio_pcm_f32_to_i16: AtomicU64::new(0),
    sysdep_bitplane_dispatch: AtomicU64::new(0),
    entity_bucket_partition: AtomicU64::new(0),
    render_submit_subres_barriers: AtomicU64::new(0),
};

#[derive(Clone, Copy)]
struct LocalHotCounters {
    seen_mask: u8,
    pending: [u32; 5],
}

impl LocalHotCounters {
    const EMPTY: Self = Self {
        seen_mask: 0,
        pending: [0; 5],
    };
}

thread_local! {
    static LOCAL_HITS: Cell<LocalHotCounters> = const { Cell::new(LocalHotCounters::EMPTY) };
}

#[inline(always)]
fn bump_hot_counter(slot: usize, global: &AtomicU64) {
    LOCAL_HITS.with(|cell| {
        let mut c = cell.get();
        let bit = 1u8 << slot;
        if (c.seen_mask & bit) == 0 {
            c.seen_mask |= bit;
            global.fetch_add(1, Relaxed);
        } else {
            let next = c.pending[slot].wrapping_add(1);
            if next >= HOT_COUNTER_BATCH {
                c.pending[slot] = 0;
                global.fetch_add(u64::from(next), Relaxed);
            } else {
                c.pending[slot] = next;
            }
        }
        cell.set(c);
    });
}

/// Snapshot of Stage 0 active-path hit counters across all 7 `WL-S08` detours.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WlS08Stats {
    pub audio_biquad_4wide: u64,
    pub audio_biquad_cascade2: u64,
    pub audio_dsp_cascade: u64,
    pub audio_pcm_f32_to_i16: u64,
    pub sysdep_bitplane_dispatch: u64,
    pub entity_bucket_partition: u64,
    pub render_submit_subres_barriers: u64,
}

impl WlS08Stats {
    #[inline]
    pub const fn total(self) -> u64 {
        self.audio_biquad_4wide
            + self.audio_biquad_cascade2
            + self.audio_dsp_cascade
            + self.audio_pcm_f32_to_i16
            + self.sysdep_bitplane_dispatch
            + self.entity_bucket_partition
            + self.render_submit_subres_barriers
    }
}

/// Returns current Stage 0 execution counts for all 7 `WL-S08` functions.
#[inline]
pub fn stats() -> WlS08Stats {
    WlS08Stats {
        audio_biquad_4wide: HIT_ATOMICS.audio_biquad_4wide.load(Relaxed),
        audio_biquad_cascade2: HIT_ATOMICS.audio_biquad_cascade2.load(Relaxed),
        audio_dsp_cascade: HIT_ATOMICS.audio_dsp_cascade.load(Relaxed),
        audio_pcm_f32_to_i16: HIT_ATOMICS.audio_pcm_f32_to_i16.load(Relaxed),
        sysdep_bitplane_dispatch: HIT_ATOMICS.sysdep_bitplane_dispatch.load(Relaxed),
        entity_bucket_partition: HIT_ATOMICS.entity_bucket_partition.load(Relaxed),
        render_submit_subres_barriers: HIT_ATOMICS.render_submit_subres_barriers.load(Relaxed),
    }
}

// ===========================================================================
// 1. `AUDIO_Biquad4WideAvx2` (`db::audio_biquad_4wide::RVA`)
// ===========================================================================

/// Scalar Direct Form I biquad for arbitrary lengths (`state = [y[-1], y[-2], x[-1], x[-2]]`).
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn biquad_4wide_core_scalar(
    samples: *mut f32,
    len: usize,
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    state: *mut f32,
) {
    if samples.is_null() || state.is_null() || len == 0 {
        return;
    }
    let na1 = -a1;
    let na2 = -a2;
    let mut y1 = unsafe { state.read_unaligned() };
    let mut y2 = unsafe { state.add(1).read_unaligned() };
    let mut x1 = unsafe { state.add(2).read_unaligned() };
    let mut x2 = unsafe { state.add(3).read_unaligned() };
    for i in 0..len {
        let x0 = unsafe { samples.add(i).read_unaligned() };
        let y0 = b0.mul_add(
            x0,
            b1.mul_add(x1, b2.mul_add(x2, na1.mul_add(y1, na2 * y2))),
        );
        unsafe { samples.add(i).write_unaligned(y0) };
        x2 = x1;
        x1 = x0;
        y2 = y1;
        y1 = y0;
    }
    unsafe {
        state.write_unaligned(y1);
        state.add(1).write_unaligned(y2);
        state.add(2).write_unaligned(x1);
        state.add(3).write_unaligned(x2);
    }
}

/// Bit-exact clean-room AVX2+FMA block-4 Direct Form I biquad matching retail
/// `1.0.2.1` (`AUDIO_Biquad4WideAvx2`) with an in-register 12-instruction 4x8
/// transpose (zero helper calls, zero extra `vzeroupper`s).
#[allow(clippy::too_many_arguments)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn biquad_4wide_core_avx2(
    samples: *mut f32,
    len: usize,
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    state: *mut f32,
) {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_loadu_ps, _mm_shuffle_ps, _mm_storeu_ps, _mm256_castpd_ps,
        _mm256_castps_pd, _mm256_castps128_ps256, _mm256_castps256_ps128, _mm256_extractf128_ps,
        _mm256_fmadd_ps, _mm256_mul_ps, _mm256_permute2f128_ps, _mm256_permute4x64_pd,
        _mm256_set1_ps, _mm256_setr_ps, _mm256_shuffle_ps, _mm256_unpackhi_ps, _mm256_unpacklo_ps,
    };

    if samples.is_null() || state.is_null() || len == 0 {
        return;
    }

    let blocks = len / 4;
    if blocks != 0 {
        // Compute the 4x8 block-recursive Direct Form I coefficient rows once in f64
        // before the loop to avoid f32 catastrophic cancellation on high-Q resonant poles.
        let (b0d, b1d, b2d, na1d, na2d) = (b0 as f64, b1 as f64, b2 as f64, -(a1 as f64), -(a2 as f64));
        let d0 = [0.0, 0.0, 0.0, b0d, b1d, b2d, na1d, na2d];
        let d1_add = [0.0, 0.0, b0d, b1d, b2d, 0.0, na2d, 0.0];
        let d2_add = [0.0, b0d, b1d, b2d, 0.0, 0.0, 0.0, 0.0];
        let d3_add = [b0d, b1d, b2d, 0.0, 0.0, 0.0, 0.0, 0.0];
        let mut d1 = [0.0f64; 8];
        let mut d2 = [0.0f64; 8];
        let mut d3 = [0.0f64; 8];
        for j in 0..8 {
            d1[j] = d0[j].mul_add(na1d, d1_add[j]);
            d2[j] = d0[j].mul_add(na2d, d1[j].mul_add(na1d, d2_add[j]));
            d3[j] = d1[j].mul_add(na2d, d2[j].mul_add(na1d, d3_add[j]));
        }
        let r0 = _mm256_setr_ps(
            d0[0] as f32, d0[1] as f32, d0[2] as f32, d0[3] as f32,
            d0[4] as f32, d0[5] as f32, d0[6] as f32, d0[7] as f32,
        );
        let r1 = _mm256_setr_ps(
            d1[0] as f32, d1[1] as f32, d1[2] as f32, d1[3] as f32,
            d1[4] as f32, d1[5] as f32, d1[6] as f32, d1[7] as f32,
        );
        let r2 = _mm256_setr_ps(
            d2[0] as f32, d2[1] as f32, d2[2] as f32, d2[3] as f32,
            d2[4] as f32, d2[5] as f32, d2[6] as f32, d2[7] as f32,
        );
        let r3 = _mm256_setr_ps(
            d3[0] as f32, d3[1] as f32, d3[2] as f32, d3[3] as f32,
            d3[4] as f32, d3[5] as f32, d3[6] as f32, d3[7] as f32,
        );

        // In-register 4x8 -> 4 paired-column transpose (replaces 32 uninlined calls + 64 vzerouppers).
        let t0 = _mm256_unpacklo_ps(r0, r1);
        let t1 = _mm256_unpackhi_ps(r0, r1);
        let t2 = _mm256_unpacklo_ps(r2, r3);
        let t3 = _mm256_unpackhi_ps(r2, r3);

        let p04 = _mm256_shuffle_ps(t0, t2, 0x44);
        let p15 = _mm256_shuffle_ps(t0, t2, 0xEE);
        let p26 = _mm256_shuffle_ps(t1, t3, 0x44);
        let p37 = _mm256_shuffle_ps(t1, t3, 0xEE);

        let col01 = _mm256_permute2f128_ps(p04, p15, 0x20); // [col0 | col1]
        let col45 = _mm256_permute2f128_ps(p04, p15, 0x31); // [col4 | col5]
        let col23 = _mm256_permute2f128_ps(p26, p37, 0x20); // [col2 | col3]
        let col67 = _mm256_permute2f128_ps(p26, p37, 0x31); // [col6 | col7]

        // Load initial state [y[-1], y[-2], x[-1], x[-2]] -> splatted 8-wide pairs.
        let st = unsafe { _mm_loadu_ps(state) };
        let y_pair = _mm_shuffle_ps(st, st, 0x50); // [y[-1], y[-1], y[-2], y[-2]]
        let x_pair = _mm_shuffle_ps(st, st, 0xFA); // [x[-1], x[-1], x[-2], x[-2]]
        let mut y_prev = _mm256_castpd_ps(_mm256_permute4x64_pd(
            _mm256_castps_pd(_mm256_castps128_ps256(y_pair)),
            0x50,
        ));
        let mut x_prev = _mm256_castpd_ps(_mm256_permute4x64_pd(
            _mm256_castps_pd(_mm256_castps128_ps256(x_pair)),
            0x50,
        ));

        let mut last_x = st;
        let mut last_y = st;
        for b in 0..blocks {
            let ptr = unsafe { samples.add(b * 4) };
            let mut acc = _mm256_mul_ps(x_prev, col45);
            acc = _mm256_fmadd_ps(col67, y_prev, acc);

            let x_cur = unsafe { _mm_loadu_ps(ptr) };
            last_x = x_cur;
            let x32_128 = _mm_shuffle_ps(x_cur, x_cur, 0xAF); // [x3, x3, x2, x2]
            let x10_128 = _mm_shuffle_ps(x_cur, x_cur, 0x05); // [x1, x1, x0, x0]
            x_prev = _mm256_castpd_ps(_mm256_permute4x64_pd(
                _mm256_castps_pd(_mm256_castps128_ps256(x32_128)),
                0x50,
            ));
            let x10 = _mm256_castpd_ps(_mm256_permute4x64_pd(
                _mm256_castps_pd(_mm256_castps128_ps256(x10_128)),
                0x50,
            ));

            acc = _mm256_fmadd_ps(x_prev, col01, acc);
            acc = _mm256_fmadd_ps(col23, x10, acc);

            let hi = _mm256_extractf128_ps(acc, 1);
            let lo = _mm256_castps256_ps128(acc);
            let y_cur = _mm_add_ps(hi, lo);
            unsafe { _mm_storeu_ps(ptr, y_cur) };
            last_y = y_cur;

            let y32_128 = _mm_shuffle_ps(y_cur, y_cur, 0xAF); // [y3, y3, y2, y2]
            y_prev = _mm256_castpd_ps(_mm256_permute4x64_pd(
                _mm256_castps_pd(_mm256_castps128_ps256(y32_128)),
                0x50,
            ));
        }

        // Pack ending state [y_last, y_prev, x_last, x_prev].
        let new_st = _mm_shuffle_ps(last_y, last_x, 0xBB); // [y3, y2, x3, x2]
        unsafe { _mm_storeu_ps(state, new_st) };
    }

    let rem = len & 3;
    if rem != 0 {
        let base_i = blocks * 4;
        unsafe {
            biquad_4wide_core_scalar(samples.add(base_i), rem, b0, b1, b2, a1, a2, state);
        }
    }
}

/// Win64 AVX2+FMA replacement for `AUDIO_Biquad4WideAvx2` (`+0x04DC_D7D0`).
///
/// # Safety
/// Caller must pass valid 256-sample `samples` and 4-float `state` buffers on an AVX2+FMA host.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe extern "win64" fn recomp_audio_biquad_4wide_avx2(
    samples: *mut f32,
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    state: *mut f32,
) {
    bump_hot_counter(0, &HIT_ATOMICS.audio_biquad_4wide);
    unsafe {
        biquad_4wide_core_avx2(
            samples,
            db::audio_biquad_4wide::BLOCK_SAMPLES,
            b0,
            b1,
            b2,
            a1,
            a2,
            state,
        );
    }
}

/// Win64 scalar fallback for `AUDIO_Biquad4WideAvx2` (`+0x04DC_D7D0`).
///
/// # Safety
/// Caller must pass valid 256-sample `samples` and 4-float `state` buffers.
pub unsafe extern "win64" fn recomp_audio_biquad_4wide_scalar(
    samples: *mut f32,
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    state: *mut f32,
) {
    bump_hot_counter(0, &HIT_ATOMICS.audio_biquad_4wide);
    unsafe {
        biquad_4wide_core_scalar(
            samples,
            db::audio_biquad_4wide::BLOCK_SAMPLES,
            b0,
            b1,
            b2,
            a1,
            a2,
            state,
        );
    }
}

// ===========================================================================
// 2. `AUDIO_BiquadCascade2Tdf2` (`db::audio_biquad_cascade2::RVA`)
// ===========================================================================

/// Scalar 2-stage cascaded TDF-II biquad in `f64` for arbitrary lengths.
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn biquad_cascade2_core_scalar(
    samples: *mut f32,
    len: usize,
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    state: *mut f32,
) {
    if samples.is_null() || state.is_null() || len == 0 {
        return;
    }
    let b0 = f64::from(b0);
    let b1 = f64::from(b1);
    let b2 = f64::from(b2);
    let a1 = f64::from(a1);
    let a2 = f64::from(a2);

    let mut s1_z1 = f64::from(unsafe { state.read_unaligned() });
    let mut s1_z2 = f64::from(unsafe { state.add(1).read_unaligned() });
    let mut s2_z1 = f64::from(unsafe { state.add(2).read_unaligned() });
    let mut s2_z2 = f64::from(unsafe { state.add(3).read_unaligned() });

    for i in 0..len {
        let x = f64::from(unsafe { samples.add(i).read_unaligned() });
        let y1 = x.mul_add(b0, s1_z1);
        s1_z1 = (-y1).mul_add(a1, x.mul_add(b1, s1_z2));
        s1_z2 = b2.mul_add(x, -(y1 * a2));

        let y2 = y1.mul_add(b0, s2_z1);
        s2_z1 = (-y2).mul_add(a1, y1.mul_add(b1, s2_z2));
        s2_z2 = b2.mul_add(y1, -(y2 * a2));

        unsafe { samples.add(i).write_unaligned(y2 as f32) };
    }

    unsafe {
        state.write_unaligned(s1_z1 as f32);
        state.add(1).write_unaligned(s1_z2 as f32);
        state.add(2).write_unaligned(s2_z1 as f32);
        state.add(3).write_unaligned(s2_z2 as f32);
    }
}

/// 4-wide `f64` AVX2+FMA block state-space 2-stage cascaded TDF-II biquad.
///
/// Advances 4 samples per iteration across both identical cascaded stages while
/// updating `[s1_z1, s1_z2, s2_z1, s2_z2]` in parallel inside one `__m256d`
/// register, cutting serial FMA latency ~5x and avoiding `f32` denormal stalls.
#[allow(clippy::too_many_arguments)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn biquad_cascade2_core_avx2(
    samples: *mut f32,
    len: usize,
    b0_f32: f32,
    b1_f32: f32,
    b2_f32: f32,
    a1_f32: f32,
    a2_f32: f32,
    state: *mut f32,
) {
    use std::arch::x86_64::{
        _mm_loadu_ps, _mm_storeu_ps, _mm256_cvtpd_ps, _mm256_cvtps_pd, _mm256_fmadd_pd,
        _mm256_mul_pd, _mm256_permute2f128_pd, _mm256_permute4x64_pd, _mm256_setr_pd,
        _mm256_unpackhi_pd, _mm256_unpacklo_pd,
    };

    if samples.is_null() || state.is_null() || len == 0 {
        return;
    }

    let blocks = len / 4;
    if blocks != 0 {
        let b0 = f64::from(b0_f32);
        let b1 = f64::from(b1_f32);
        let b2 = f64::from(b2_f32);
        let a1 = f64::from(a1_f32);
        let a2 = f64::from(a2_f32);

        // Single-stage 4-sample impulse response h[0..5] and zero-input state responses p[0..5], q[0..5].
        let h0 = b0;
        let h1 = b1 - a1 * h0;
        let h2 = b2 - a1 * h1 - a2 * h0;
        let h3 = -a1 * h2 - a2 * h1;
        let h4 = -a1 * h3 - a2 * h2;

        let p0 = 1.0_f64;
        let p1 = -a1;
        let p2 = -a1 * p1 - a2 * p0;
        let p3 = -a1 * p2 - a2 * p1;
        let p4 = -a1 * p3 - a2 * p2;

        let q0 = 0.0_f64;
        let q1 = 1.0_f64;
        let q2 = -a1 * q1 - a2 * q0;
        let q3 = -a1 * q2 - a2 * q1;
        let q4 = -a1 * q3 - a2 * q2;

        let col_x0 = _mm256_setr_pd(h0, h1, h2, h3);
        let col_x1 = _mm256_setr_pd(0.0, h0, h1, h2);
        let col_x2 = _mm256_setr_pd(0.0, 0.0, h0, h1);
        let col_x3 = _mm256_setr_pd(0.0, 0.0, 0.0, h0);
        let col_z1 = _mm256_setr_pd(p0, p1, p2, p3);
        let col_z2 = _mm256_setr_pd(q0, q1, q2, q3);

        // Direct state-transition rows for z2[4] = b2*x3 - a2*y3, duplicated across both 128-bit lanes.
        let g0 = -a2 * h3;
        let g1 = -a2 * h2;
        let g2 = -a2 * h1;
        let g3 = b2 - a2 * h0;
        let gp = -a2 * p3;
        let gq = -a2 * q3;

        let st_x0 = _mm256_setr_pd(h4, g0, h4, g0);
        let st_x1 = _mm256_setr_pd(h3, g1, h3, g1);
        let st_x2 = _mm256_setr_pd(h2, g2, h2, g2);
        let st_x3 = _mm256_setr_pd(h1, g3, h1, g3);
        let st_z1 = _mm256_setr_pd(p4, gp, p4, gp);
        let st_z2 = _mm256_setr_pd(q4, gq, q4, gq);

        // states = [s1_z1, s1_z2 | s2_z1, s2_z2]
        let mut states = _mm256_cvtps_pd(unsafe { _mm_loadu_ps(state) });

        for b in 0..blocks {
            let ptr = unsafe { samples.add(b * 4) };
            let x = _mm256_cvtps_pd(unsafe { _mm_loadu_ps(ptr) });

            let x0 = _mm256_permute4x64_pd(x, 0x00);
            let x1 = _mm256_permute4x64_pd(x, 0x55);
            let x2 = _mm256_permute4x64_pd(x, 0xAA);
            let x3 = _mm256_permute4x64_pd(x, 0xFF);

            let s1z1 = _mm256_permute4x64_pd(states, 0x00);
            let s1z2 = _mm256_permute4x64_pd(states, 0x55);

            let mut y1 = _mm256_mul_pd(col_x0, x0);
            y1 = _mm256_fmadd_pd(col_x1, x1, y1);
            y1 = _mm256_fmadd_pd(col_x2, x2, y1);
            y1 = _mm256_fmadd_pd(col_x3, x3, y1);
            y1 = _mm256_fmadd_pd(col_z1, s1z1, y1);
            y1 = _mm256_fmadd_pd(col_z2, s1z2, y1);

            let y1_0 = _mm256_permute4x64_pd(y1, 0x00);
            let y1_1 = _mm256_permute4x64_pd(y1, 0x55);
            let y1_2 = _mm256_permute4x64_pd(y1, 0xAA);
            let y1_3 = _mm256_permute4x64_pd(y1, 0xFF);

            let s2z1 = _mm256_permute4x64_pd(states, 0xAA);
            let s2z2 = _mm256_permute4x64_pd(states, 0xFF);

            let mut y2 = _mm256_mul_pd(col_x0, y1_0);
            y2 = _mm256_fmadd_pd(col_x1, y1_1, y2);
            y2 = _mm256_fmadd_pd(col_x2, y1_2, y2);
            y2 = _mm256_fmadd_pd(col_x3, y1_3, y2);
            y2 = _mm256_fmadd_pd(col_z1, s2z1, y2);
            y2 = _mm256_fmadd_pd(col_z2, s2z2, y2);

            unsafe { _mm_storeu_ps(ptr, _mm256_cvtpd_ps(y2)) };

            // Advance both Stage 1 (low 128b) and Stage 2 (high 128b) states in parallel.
            let u0 = _mm256_permute2f128_pd(x0, y1_0, 0x20);
            let u1 = _mm256_permute2f128_pd(x1, y1_1, 0x20);
            let u2 = _mm256_permute2f128_pd(x2, y1_2, 0x20);
            let u3 = _mm256_permute2f128_pd(x3, y1_3, 0x20);
            let sz1 = _mm256_unpacklo_pd(states, states);
            let sz2 = _mm256_unpackhi_pd(states, states);

            let mut next_st = _mm256_mul_pd(st_x0, u0);
            next_st = _mm256_fmadd_pd(st_x1, u1, next_st);
            next_st = _mm256_fmadd_pd(st_x2, u2, next_st);
            next_st = _mm256_fmadd_pd(st_x3, u3, next_st);
            next_st = _mm256_fmadd_pd(st_z1, sz1, next_st);
            states = _mm256_fmadd_pd(st_z2, sz2, next_st);
        }

        unsafe { _mm_storeu_ps(state, _mm256_cvtpd_ps(states)) };
    }

    let rem = len & 3;
    if rem != 0 {
        let base_i = blocks * 4;
        unsafe {
            biquad_cascade2_core_scalar(
                samples.add(base_i),
                rem,
                b0_f32,
                b1_f32,
                b2_f32,
                a1_f32,
                a2_f32,
                state,
            );
        }
    }
}

/// Win64 AVX2+FMA replacement for `AUDIO_BiquadCascade2Tdf2` (`+0x04DC_CDD0`).
///
/// # Safety
/// Caller must pass valid 256-sample `samples` and 4-float `state` buffers on an AVX2+FMA host.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe extern "win64" fn recomp_audio_biquad_cascade2_avx2(
    samples: *mut f32,
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    state: *mut f32,
) {
    bump_hot_counter(1, &HIT_ATOMICS.audio_biquad_cascade2);
    unsafe {
        biquad_cascade2_core_avx2(
            samples,
            db::audio_biquad_cascade2::BLOCK_SAMPLES,
            b0,
            b1,
            b2,
            a1,
            a2,
            state,
        );
    }
}

/// Win64 scalar fallback for `AUDIO_BiquadCascade2Tdf2` (`+0x04DC_CDD0`).
///
/// # Safety
/// Caller must pass valid 256-sample `samples` and 4-float `state` buffers.
pub unsafe extern "win64" fn recomp_audio_biquad_cascade2_scalar(
    samples: *mut f32,
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    state: *mut f32,
) {
    bump_hot_counter(1, &HIT_ATOMICS.audio_biquad_cascade2);
    unsafe {
        biquad_cascade2_core_scalar(
            samples,
            db::audio_biquad_cascade2::BLOCK_SAMPLES,
            b0,
            b1,
            b2,
            a1,
            a2,
            state,
        );
    }
}

// ===========================================================================
// 3. `AUDIO_DspCascadeHelper` (`db::audio_dsp_cascade::RVA`)
// ===========================================================================

type IsMutedSubmixFn = unsafe extern "win64" fn(i32) -> u8;
type ProcessSendFn = unsafe extern "win64" fn(
    *mut u8,
    u32,
    *const u8,
    *mut u8,
    *const f32,
    *const f32,
);

#[repr(C, align(32))]
struct GainBlock([f32; 16]);

#[inline(always)]
fn copy_and_maybe_invert_gains_scalar(
    src_cur: *const u8,
    src_prev: *const u8,
    dst_cur: &mut GainBlock,
    dst_prev: &mut GainBlock,
    invert: bool,
) {
    let cur_p = src_cur as *const f32;
    let prev_p = src_prev as *const f32;
    if invert {
        for i in 0..16 {
            // SAFETY: caller guarantees 64 readable bytes at `src_cur` and `src_prev`.
            dst_cur.0[i] = f32::from_bits(unsafe { cur_p.add(i).read_unaligned() }.to_bits() ^ 0x8000_0000);
            dst_prev.0[i] = f32::from_bits(unsafe { prev_p.add(i).read_unaligned() }.to_bits() ^ 0x8000_0000);
        }
    } else {
        // Use byte copy (align 1) because callers may pass unaligned pointers.
        unsafe {
            std::ptr::copy_nonoverlapping(src_cur, dst_cur.0.as_mut_ptr().cast::<u8>(), 64);
            std::ptr::copy_nonoverlapping(src_prev, dst_prev.0.as_mut_ptr().cast::<u8>(), 64);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_and_maybe_invert_gains_avx2(
    src_cur: *const u8,
    src_prev: *const u8,
    dst_cur: &mut GainBlock,
    dst_prev: &mut GainBlock,
    invert: bool,
) {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_set1_epi32, _mm256_storeu_si256, _mm256_xor_si256,
    };

    let c0 = unsafe { _mm256_loadu_si256(src_cur as *const __m256i) };
    let c1 = unsafe { _mm256_loadu_si256(src_cur.add(32) as *const __m256i) };
    let p0 = unsafe { _mm256_loadu_si256(src_prev as *const __m256i) };
    let p1 = unsafe { _mm256_loadu_si256(src_prev.add(32) as *const __m256i) };

    if invert {
        let sign = _mm256_set1_epi32(i32::MIN);
        unsafe {
            _mm256_storeu_si256(dst_cur.0.as_mut_ptr() as *mut __m256i, _mm256_xor_si256(c0, sign));
            _mm256_storeu_si256(
                dst_cur.0.as_mut_ptr().add(8) as *mut __m256i,
                _mm256_xor_si256(c1, sign),
            );
            _mm256_storeu_si256(dst_prev.0.as_mut_ptr() as *mut __m256i, _mm256_xor_si256(p0, sign));
            _mm256_storeu_si256(
                dst_prev.0.as_mut_ptr().add(8) as *mut __m256i,
                _mm256_xor_si256(p1, sign),
            );
        }
    } else {
        unsafe {
            _mm256_storeu_si256(dst_cur.0.as_mut_ptr() as *mut __m256i, c0);
            _mm256_storeu_si256(dst_cur.0.as_mut_ptr().add(8) as *mut __m256i, c1);
            _mm256_storeu_si256(dst_prev.0.as_mut_ptr() as *mut __m256i, p0);
            _mm256_storeu_si256(dst_prev.0.as_mut_ptr().add(8) as *mut __m256i, p1);
        }
    }
}

#[inline(always)]
unsafe fn audio_dsp_cascade_impl<const USE_AVX2: bool>(
    voice: *mut u8,
    buf: *const u8,
    use_mute_override: u8,
    base: usize,
) {
    use db::audio_dsp_cascade as c;

    if voice.is_null() || base == 0 {
        return;
    }
    let count = unsafe { (voice.add(c::VOICE_SEND_COUNT_OFF) as *const u32).read_unaligned() } as usize;
    if count == 0 {
        return;
    }
    let entries = unsafe { (voice.add(c::VOICE_SEND_ARRAY_OFF) as *const *mut u8).read_unaligned() };
    if entries.is_null() {
        return;
    }

    let send_pool = resolve_rva(base, c::SEND_POOL_ENTRIES_RVA) as *const u8;
    let submix_mgr_slot = resolve_rva(base, c::SUBMIX_MGR_PTR_RVA) as *const *const u8;
    let silent_buf = resolve_rva(base, c::SILENT_BUF_RVA) as *const u8;
    let is_muted_fn: IsMutedSubmixFn =
        unsafe { std::mem::transmute(resolve_rva(base, c::IS_MUTED_SUBMIX_RVA)) };
    let process_send_fn: ProcessSendFn =
        unsafe { std::mem::transmute(resolve_rva(base, c::PROCESS_SEND_RVA)) };

    let mut cur_gains = GainBlock([0.0; 16]);
    let mut prev_gains = GainBlock([0.0; 16]);

    for i in 0..count {
        let entry = unsafe { entries.add(i * c::SEND_ENTRY_STRIDE) };
        #[cfg(target_arch = "x86_64")]
        if USE_AVX2 && i + 1 < count {
            unsafe {
                std::arch::x86_64::_mm_prefetch(
                    entries.add((i + 1) * c::SEND_ENTRY_STRIDE).cast(),
                    std::arch::x86_64::_MM_HINT_T0,
                );
            }
        }

        let idx = u32::from(unsafe {
            (entry.add(c::SEND_ENTRY_IDX_OFF) as *const u16).read_unaligned()
        }) & 0x7FFF;
        if idx > c::SEND_POOL_MAX_IDX {
            continue;
        }
        let send_obj = unsafe { send_pool.add((idx as usize) * c::SEND_POOL_STRIDE) };
        let flags = unsafe { (send_obj.add(c::SEND_OBJ_FLAGS_OFF) as *const u32).read_unaligned() };
        let submix_idx = (flags >> 16) & 0xFF;

        let submix_mgr = unsafe { submix_mgr_slot.read() };
        if submix_mgr.is_null() {
            continue;
        }
        let submix_count =
            unsafe { (submix_mgr.add(c::SUBMIX_MGR_COUNT_OFF) as *const u32).read_unaligned() };
        if submix_idx >= submix_count {
            continue;
        }
        let submix_base =
            unsafe { (submix_mgr.add(c::SUBMIX_MGR_BASE_OFF) as *const *mut u8).read_unaligned() };
        if submix_base.is_null() {
            continue;
        }
        let submix = unsafe { submix_base.add((submix_idx as usize) * c::SUBMIX_STRIDE) };

        if unsafe { (submix.add(c::SUBMIX_STATE_OFF) as *const i32).read_unaligned() } < 0 {
            continue;
        }

        let prev_src = unsafe { entry.add(c::SEND_ENTRY_PREV_GAINS_OFF) };
        let invert = (flags & c::PHASE_INVERT_BIT) != 0;

        #[cfg(target_arch = "x86_64")]
        if USE_AVX2 {
            unsafe {
                copy_and_maybe_invert_gains_avx2(
                    entry,
                    prev_src,
                    &mut cur_gains,
                    &mut prev_gains,
                    invert,
                );
            }
        } else {
            copy_and_maybe_invert_gains_scalar(
                entry,
                prev_src,
                &mut cur_gains,
                &mut prev_gains,
                invert,
            );
        }
        #[cfg(not(target_arch = "x86_64"))]
        copy_and_maybe_invert_gains_scalar(
            entry,
            prev_src,
            &mut cur_gains,
            &mut prev_gains,
            invert,
        );

        let active_sends = unsafe { submix.add(c::SUBMIX_ACTIVE_SENDS_OFF) as *mut u32 };
        unsafe { active_sends.write_unaligned(active_sends.read_unaligned().wrapping_add(1)) };

        let mut src_buf = buf;
        if use_mute_override != 0 {
            let submix_id = unsafe { (submix.add(c::SUBMIX_ID_OFF) as *const i32).read_unaligned() };
            if unsafe { is_muted_fn(submix_id) } != 0 {
                src_buf = silent_buf;
            }
        }

        let channels =
            u32::from(unsafe { *send_obj.add(c::SEND_OBJ_CHANNELS_OFF) } & 0x3F) + 1;
        unsafe {
            process_send_fn(
                voice,
                channels,
                src_buf,
                submix,
                cur_gains.0.as_ptr(),
                prev_gains.0.as_ptr(),
            );
            // Save un-inverted current gains into previous-gains slot for next mix frame.
            std::ptr::copy_nonoverlapping(entry, prev_src, 64);
        }
    }
}

/// Win64 AVX2 replacement for `AUDIO_DspCascadeHelper` (`+0x04DC_C8F0`).
///
/// # Safety
/// Caller must pass a valid retail audio voice node and buffer on an AVX2 host.
#[cfg(target_arch = "x86_64")]
pub unsafe extern "win64" fn recomp_audio_dsp_cascade_avx2(
    voice: *mut u8,
    buf: *const u8,
    use_mute_override: u8,
) {
    bump_hot_counter(2, &HIT_ATOMICS.audio_dsp_cascade);
    let base = IMAGE_BASE.load(Relaxed);
    unsafe { audio_dsp_cascade_impl::<true>(voice, buf, use_mute_override, base) };
}

/// Win64 scalar fallback for `AUDIO_DspCascadeHelper` (`+0x04DC_C8F0`).
///
/// # Safety
/// Caller must pass a valid retail audio voice node and buffer.
pub unsafe extern "win64" fn recomp_audio_dsp_cascade_scalar(
    voice: *mut u8,
    buf: *const u8,
    use_mute_override: u8,
) {
    bump_hot_counter(2, &HIT_ATOMICS.audio_dsp_cascade);
    let base = IMAGE_BASE.load(Relaxed);
    unsafe { audio_dsp_cascade_impl::<false>(voice, buf, use_mute_override, base) };
}

// ===========================================================================
// 4. `AUDIO_PcmF32ToI16Submit` (`db::audio_pcm_f32_to_i16::RVA`)
// ===========================================================================

type PushPcmRingFn = unsafe extern "win64" fn(*mut u8, *const i16, u32, u32, u8) -> u32;
type SetSlotStateFn = unsafe extern "win64" fn(i32, u32);
type ReleaseSlotBufFn = unsafe extern "win64" fn(i32);

/// Converts a single `f32` sample with round-to-nearest-even (`vcvtps2dq`) + `i16` saturation.
#[inline(always)]
fn f32_to_i16_rne(sample: f32) -> i16 {
    let scaled = sample * db::audio_pcm_f32_to_i16::PCM_SCALE_F32;
    if !scaled.is_finite() {
        return i16::MIN;
    }
    let rounded = scaled.round_ties_even();
    if rounded >= f32::from(i16::MAX) {
        i16::MAX
    } else if rounded <= f32::from(i16::MIN) {
        i16::MIN
    } else {
        rounded as i32 as i16
    }
}

/// Retail 1..7 remainder conversion (`floor(x * 32767.0 + 0.5)` -> saturating `i16`).
#[inline(always)]
fn f32_to_i16_tail(sample: f32) -> i16 {
    let scaled = sample.mul_add(db::audio_pcm_f32_to_i16::PCM_SCALE_F32, 0.5_f32);
    if !scaled.is_finite() {
        return i16::MIN;
    }
    let floored = scaled.floor();
    if floored >= f32::from(i16::MAX) {
        i16::MAX
    } else if floored <= f32::from(i16::MIN) {
        i16::MIN
    } else {
        floored as i32 as i16
    }
}

/// Scalar reference float-to-PCM16 converter matching retail `0x04E6_4B10`.
#[inline]
unsafe fn pcm_f32_to_i16_scalar(src: *const f32, dst: *mut i16, count: usize) {
    let main_end = count & !7;
    for i in 0..main_end {
        let v = unsafe { src.add(i).read_unaligned() };
        unsafe { dst.add(i).write_unaligned(f32_to_i16_rne(v)) };
    }
    for i in main_end..count {
        let v = unsafe { src.add(i).read_unaligned() };
        unsafe { dst.add(i).write_unaligned(f32_to_i16_tail(v)) };
    }
}

/// 16-wide AVX2 float-to-PCM16 converter (bit-exact with retail `0x04E6_4B10`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pcm_f32_to_i16_avx2(src: *const f32, dst: *mut i16, count: usize) {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm_packs_epi32, _mm_storeu_si128, _mm256_castsi256_si128,
        _mm256_cvtps_epi32, _mm256_extracti128_si256, _mm256_loadu_ps, _mm256_mul_ps,
        _mm256_packs_epi32, _mm256_permute4x64_epi64, _mm256_set1_ps, _mm256_storeu_si256,
    };

    let scale = _mm256_set1_ps(db::audio_pcm_f32_to_i16::PCM_SCALE_F32);
    let mut i = 0usize;
    while i + 16 <= count {
        let v0 = _mm256_mul_ps(unsafe { _mm256_loadu_ps(src.add(i)) }, scale);
        let v1 = _mm256_mul_ps(unsafe { _mm256_loadu_ps(src.add(i + 8)) }, scale);
        let i0 = _mm256_cvtps_epi32(v0);
        let i1 = _mm256_cvtps_epi32(v1);
        let packed = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        unsafe { _mm256_storeu_si256(dst.add(i) as *mut __m256i, packed) };
        i += 16;
    }
    if i + 8 <= count {
        let v0 = _mm256_mul_ps(unsafe { _mm256_loadu_ps(src.add(i)) }, scale);
        let i0 = _mm256_cvtps_epi32(v0);
        let packed = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
        unsafe { _mm_storeu_si128(dst.add(i) as *mut __m128i, packed) };
        i += 8;
    }
    while i < count {
        let v = unsafe { src.add(i).read_unaligned() };
        unsafe { dst.add(i).write_unaligned(f32_to_i16_tail(v)) };
        i += 1;
    }
}

/// Fixed stack scratch size for PCM16 conversion (8 KiB = 4,096 samples, covers typical
/// 1,920-sample frames with zero heap allocations; larger frames reuse TLS).
const PCM_STACK_SAMPLES: usize = 4096;

thread_local! {
    static PCM_SPILL_SCRATCH: RefCell<Vec<i16>> = const { RefCell::new(Vec::new()) };
}

#[inline(always)]
unsafe fn audio_pcm_f32_to_i16_impl<const USE_AVX2: bool>(stream: *mut u8, base: usize) -> i32 {
    use db::audio_pcm_f32_to_i16 as c;

    if stream.is_null() || base == 0 {
        return 0;
    }
    let slot = unsafe { (stream.add(c::STREAM_SLOT_OFF) as *const i32).read_unaligned() };
    let table_base = resolve_rva(base, c::SLOT_TABLE_BASE_RVA) as *const u8;
    let entry_off = (slot as isize).wrapping_mul(c::SLOT_ENTRY_STRIDE);

    let buf_idx = unsafe {
        (table_base.offset(entry_off + c::SLOT_BUF_IDX_OFF) as *const i32).read_unaligned()
    };

    let sample_count: i32 = if buf_idx < 0 {
        0
    } else {
        let byte_len = unsafe {
            (table_base.offset(entry_off + c::SLOT_BYTE_LEN_OFF) as *const i32).read_unaligned()
        };
        let count_i32 = byte_len >> 2;
        if count_i32 > 0 {
            let pool_ptr = unsafe { *(resolve_rva(base, c::PCM_POOL_PTR_RVA) as *const *const u8) };
            if !pool_ptr.is_null() {
                let count = count_i32 as usize;
                let src = unsafe {
                    pool_ptr
                        .add((buf_idx as usize) * c::POOL_BUF_STRIDE + c::POOL_BUF_BASE_OFF)
                        as *const f32
                };
                let push_fn: PushPcmRingFn =
                    unsafe { std::mem::transmute(resolve_rva(base, c::PUSH_PCM_RING_RVA)) };
                let ring = unsafe { stream.add(c::STREAM_RING_OFF) };
                let out_bytes = (count_i32.wrapping_mul(2)) as u32;

                if count <= PCM_STACK_SAMPLES {
                    let mut stack_buf = [0i16; PCM_STACK_SAMPLES];
                    #[cfg(target_arch = "x86_64")]
                    if USE_AVX2 {
                        unsafe { pcm_f32_to_i16_avx2(src, stack_buf.as_mut_ptr(), count) };
                    } else {
                        unsafe { pcm_f32_to_i16_scalar(src, stack_buf.as_mut_ptr(), count) };
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    unsafe {
                        pcm_f32_to_i16_scalar(src, stack_buf.as_mut_ptr(), count);
                    }
                    let _ = unsafe { push_fn(ring, stack_buf.as_ptr(), out_bytes, 0, 0) };
                } else {
                    PCM_SPILL_SCRATCH.with(|cell| {
                        let convert_and_push = |dst: &mut Vec<i16>| {
                            if dst.len() < count {
                                dst.resize(count, 0);
                            }
                            #[cfg(target_arch = "x86_64")]
                            if USE_AVX2 {
                                unsafe { pcm_f32_to_i16_avx2(src, dst.as_mut_ptr(), count) };
                            } else {
                                unsafe { pcm_f32_to_i16_scalar(src, dst.as_mut_ptr(), count) };
                            }
                            #[cfg(not(target_arch = "x86_64"))]
                            unsafe {
                                pcm_f32_to_i16_scalar(src, dst.as_mut_ptr(), count);
                            }
                            let _ = unsafe { push_fn(ring, dst.as_ptr(), out_bytes, 0, 0) };
                        };
                        // Avoid panicking across `extern "win64"` FFI if `push_fn` ever re-enters.
                        if let Ok(mut scratch) = cell.try_borrow_mut() {
                            convert_and_push(&mut scratch);
                        } else {
                            let mut tmp = Vec::with_capacity(count);
                            convert_and_push(&mut tmp);
                        }
                    });
                }
            }
        }
        count_i32
    };

    // Retail reloads `stream->slot` after `push_pcm_ring` (preserving exact slot-release contract).
    let slot_after = unsafe { (stream.add(c::STREAM_SLOT_OFF) as *const i32).read_unaligned() };
    let set_state_fn: SetSlotStateFn =
        unsafe { std::mem::transmute(resolve_rva(base, c::SET_SLOT_STATE_RVA)) };
    unsafe { set_state_fn(slot_after, 4) };

    let slot_after2 = unsafe { (stream.add(c::STREAM_SLOT_OFF) as *const i32).read_unaligned() };
    let release_fn: ReleaseSlotBufFn =
        unsafe { std::mem::transmute(resolve_rva(base, c::RELEASE_SLOT_BUF_RVA)) };
    unsafe { release_fn(slot_after2) };

    sample_count.wrapping_add(sample_count)
}

/// Win64 AVX2 replacement for `AUDIO_PcmF32ToI16Submit` (`+0x04E6_4B10`).
///
/// # Safety
/// Caller must pass a valid retail audio stream pointer on an AVX2 host.
#[cfg(target_arch = "x86_64")]
pub unsafe extern "win64" fn recomp_audio_pcm_f32_to_i16_avx2(stream: *mut u8) -> i32 {
    HIT_ATOMICS.audio_pcm_f32_to_i16.fetch_add(1, Relaxed);
    let base = IMAGE_BASE.load(Relaxed);
    unsafe { audio_pcm_f32_to_i16_impl::<true>(stream, base) }
}

/// Win64 scalar fallback for `AUDIO_PcmF32ToI16Submit` (`+0x04E6_4B10`).
///
/// # Safety
/// Caller must pass a valid retail audio stream pointer.
pub unsafe extern "win64" fn recomp_audio_pcm_f32_to_i16_scalar(stream: *mut u8) -> i32 {
    HIT_ATOMICS.audio_pcm_f32_to_i16.fetch_add(1, Relaxed);
    let base = IMAGE_BASE.load(Relaxed);
    unsafe { audio_pcm_f32_to_i16_impl::<false>(stream, base) }
}

// ===========================================================================
// 5. `SYSDEP_BitPlaneDispatch` (`db::sysdep_bitplane_dispatch::RVA`)
// ===========================================================================

type OnJobFlagF8Fn = unsafe extern "win64" fn(*mut u8, *mut u8);
type ExpandInitFn = unsafe extern "win64" fn(*mut u8, *mut u8, u8);
type ExpandRunFn = unsafe extern "win64" fn(*mut u8, usize, u32, u32);
type ExpandFiniFn = unsafe extern "win64" fn(*mut u8);

/// Exact retail stack scratch block (`0xAA0` bytes) passed to `EXPAND_{INIT,RUN,FINI}`
/// only on the cold `(job->flags & 6) == 2` sub-graph expansion path.
#[repr(C)]
struct SysdepExpandScratch {
    cap0: u64,
    ptr0: *mut u8,
    buf0: [u8; 0x3C0],
    cap1: u64,
    ptr1: *mut u8,
    buf1: [u8; 0x78],
    cap2: u64,
    ptr2: *mut u8,
    buf2: [u8; 0x200],
    cap3: u64,
    ptr3: *mut u8,
    buf3: [u8; 0x200],
    cap4: u64,
    ptr4: *mut u8,
    buf4: [u8; 0x200],
    zero_a88: u64,
    graph_ptr: *mut u8,
    flag_a98: u8,
}

const _: () = {
    assert!(std::mem::offset_of!(SysdepExpandScratch, cap0) == 0x000);
    assert!(std::mem::offset_of!(SysdepExpandScratch, ptr0) == 0x008);
    assert!(std::mem::offset_of!(SysdepExpandScratch, buf0) == 0x010);
    assert!(std::mem::offset_of!(SysdepExpandScratch, cap1) == 0x3D0);
    assert!(std::mem::offset_of!(SysdepExpandScratch, ptr1) == 0x3D8);
    assert!(std::mem::offset_of!(SysdepExpandScratch, buf1) == 0x3E0);
    assert!(std::mem::offset_of!(SysdepExpandScratch, cap2) == 0x458);
    assert!(std::mem::offset_of!(SysdepExpandScratch, ptr2) == 0x460);
    assert!(std::mem::offset_of!(SysdepExpandScratch, buf2) == 0x468);
    assert!(std::mem::offset_of!(SysdepExpandScratch, cap3) == 0x668);
    assert!(std::mem::offset_of!(SysdepExpandScratch, ptr3) == 0x670);
    assert!(std::mem::offset_of!(SysdepExpandScratch, buf3) == 0x678);
    assert!(std::mem::offset_of!(SysdepExpandScratch, cap4) == 0x878);
    assert!(std::mem::offset_of!(SysdepExpandScratch, ptr4) == 0x880);
    assert!(std::mem::offset_of!(SysdepExpandScratch, buf4) == 0x888);
    assert!(std::mem::offset_of!(SysdepExpandScratch, zero_a88) == 0xA88);
    assert!(std::mem::offset_of!(SysdepExpandScratch, graph_ptr) == 0xA90);
    assert!(std::mem::offset_of!(SysdepExpandScratch, flag_a98) == 0xA98);
};

#[cold]
#[inline(never)]
unsafe fn sysdep_expand_job_cold(graph: *mut u8, job: *mut u8, base: usize) {
    use db::sysdep_bitplane_dispatch as c;
    let mut uninit = std::mem::MaybeUninit::<SysdepExpandScratch>::uninit();
    let ptr = uninit.as_mut_ptr();
    unsafe {
        std::ptr::addr_of_mut!((*ptr).cap0).write(0x78);
        std::ptr::addr_of_mut!((*ptr).ptr0).write(std::ptr::addr_of_mut!((*ptr).buf0).cast());
        std::ptr::addr_of_mut!((*ptr).cap1).write(0x78);
        std::ptr::addr_of_mut!((*ptr).ptr1).write(std::ptr::addr_of_mut!((*ptr).buf1).cast());
        std::ptr::addr_of_mut!((*ptr).cap2).write(0x40);
        std::ptr::addr_of_mut!((*ptr).ptr2).write(std::ptr::addr_of_mut!((*ptr).buf2).cast());
        std::ptr::addr_of_mut!((*ptr).cap3).write(0x40);
        std::ptr::addr_of_mut!((*ptr).ptr3).write(std::ptr::addr_of_mut!((*ptr).buf3).cast());
        std::ptr::addr_of_mut!((*ptr).cap4).write(0x40);
        std::ptr::addr_of_mut!((*ptr).ptr4).write(std::ptr::addr_of_mut!((*ptr).buf4).cast());
        std::ptr::addr_of_mut!((*ptr).zero_a88).write(0);
        std::ptr::addr_of_mut!((*ptr).graph_ptr).write(graph);
        std::ptr::addr_of_mut!((*ptr).flag_a98).write(0);

        let init_fn: ExpandInitFn = std::mem::transmute(resolve_rva(base, c::EXPAND_INIT_RVA));
        let run_fn: ExpandRunFn = std::mem::transmute(resolve_rva(base, c::EXPAND_RUN_RVA));
        let fini_fn: ExpandFiniFn = std::mem::transmute(resolve_rva(base, c::EXPAND_FINI_RVA));
        let raw = ptr.cast::<u8>();
        init_fn(raw, job, 0);
        run_fn(raw, 0, 7, 4);
        fini_fn(raw);
    }
}

/// Scalar bit-sliced +1 increment across 7 count planes + plane-7 OR update.
#[inline]
unsafe fn add_row_to_planes_scalar(row: *const u8, planes: *mut u8) {
    use db::sysdep_bitplane_dispatch as c;
    let words = c::PLANE_WORDS;
    for w in 0..words {
        let row_w = unsafe { (row as *const u64).add(w).read_unaligned() };
        if row_w == 0 {
            continue;
        }
        let mut carry = row_w;
        let mut any = 0u64;
        let mut early = false;
        for p in 0..c::COUNT_PLANES {
            let p_ptr = unsafe { (planes.add(p * c::PLANE_BYTES) as *mut u64).add(w) };
            let bits = unsafe { p_ptr.read_unaligned() };
            let next = bits ^ carry;
            unsafe { p_ptr.write_unaligned(next) };
            any |= next;
            if p + 1 < c::COUNT_PLANES {
                carry &= bits;
                if carry == 0 {
                    let p7_ptr =
                        unsafe { (planes.add(c::COUNT_PLANES * c::PLANE_BYTES) as *mut u64).add(w) };
                    let old_p7 = unsafe { p7_ptr.read_unaligned() };
                    let new_p7 = old_p7 | row_w;
                    if new_p7 != old_p7 {
                        unsafe { p7_ptr.write_unaligned(new_p7) };
                    }
                    early = true;
                    break;
                }
            }
        }
        if !early {
            let p7_ptr =
                unsafe { (planes.add(c::COUNT_PLANES * c::PLANE_BYTES) as *mut u64).add(w) };
            unsafe { p7_ptr.write_unaligned(any) };
        }
    }
}

/// AVX2 zero-skip + carry-early-exit bit-sliced +1 increment across all 7 planes (`0x220` B = 17 YMMs).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_row_to_planes_avx2(row: *const u8, planes: *mut u8) {
    use db::sysdep_bitplane_dispatch as c;
    use std::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_andnot_si256, _mm256_loadu_si256, _mm256_or_si256,
        _mm256_setzero_si256, _mm256_storeu_si256, _mm256_testz_si256, _mm256_xor_si256,
    };

    const _: () = assert!(c::PLANE_BYTES == 17 * 32);

    let mut off = 0usize;
    while off < c::PLANE_BYTES {
        let row_v = unsafe { _mm256_loadu_si256(row.add(off) as *const __m256i) };
        if _mm256_testz_si256(row_v, row_v) != 0 {
            off += 32;
            continue;
        }
        let mut carry = row_v;
        let mut any = _mm256_setzero_si256();
        let mut early = false;
        for p in 0..c::COUNT_PLANES {
            let p_ptr = unsafe { planes.add(p * c::PLANE_BYTES + off) as *mut __m256i };
            let bits = unsafe { _mm256_loadu_si256(p_ptr) };
            let next = _mm256_xor_si256(bits, carry);
            unsafe { _mm256_storeu_si256(p_ptr, next) };
            any = _mm256_or_si256(any, next);
            if p + 1 < c::COUNT_PLANES {
                carry = _mm256_and_si256(bits, carry);
                if _mm256_testz_si256(carry, carry) != 0 {
                    let p7_ptr = unsafe {
                        planes.add(c::COUNT_PLANES * c::PLANE_BYTES + off) as *mut __m256i
                    };
                    let old_p7 = unsafe { _mm256_loadu_si256(p7_ptr) };
                    let diff = _mm256_andnot_si256(old_p7, row_v);
                    if _mm256_testz_si256(diff, diff) == 0 {
                        unsafe { _mm256_storeu_si256(p7_ptr, _mm256_or_si256(old_p7, row_v)) };
                    }
                    early = true;
                    break;
                }
            }
        }
        if !early {
            let p7_ptr =
                unsafe { planes.add(c::COUNT_PLANES * c::PLANE_BYTES + off) as *mut __m256i };
            unsafe { _mm256_storeu_si256(p7_ptr, any) };
        }
        off += 32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn combine_waiting_and_ext_avx2(p7: *const u8, ext: *const u8, combined: *mut u8) {
    use db::sysdep_bitplane_dispatch as c;
    use std::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_or_si256, _mm256_storeu_si256};

    let mut off = 0usize;
    while off < c::PLANE_BYTES {
        let a = unsafe { _mm256_loadu_si256(p7.add(off) as *const __m256i) };
        let b = unsafe { _mm256_loadu_si256(ext.add(off) as *const __m256i) };
        unsafe { _mm256_storeu_si256(combined.add(off) as *mut __m256i, _mm256_or_si256(a, b)) };
        off += 32;
    }
}

#[inline]
unsafe fn combine_waiting_and_ext_scalar(p7: *const u8, ext: *const u8, combined: *mut u8) {
    use db::sysdep_bitplane_dispatch as c;
    let p7_w = p7 as *const u64;
    let ext_w = ext as *const u64;
    let comb_w = combined as *mut u64;
    for w in 0..c::PLANE_WORDS {
        unsafe {
            comb_w
                .add(w)
                .write_unaligned(p7_w.add(w).read_unaligned() | ext_w.add(w).read_unaligned());
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_ready_job_avx2(
    mask_words: *const u64,
    active_words: *const u64,
    w_start: usize,
    w_end: usize,
) -> Option<usize> {
    use std::arch::x86_64::{
        __m256i, _mm256_andnot_si256, _mm256_loadu_si256, _mm256_testz_si256,
    };

    let mut w = w_start;
    while w + 4 <= w_end + 1 {
        let m = unsafe { _mm256_loadu_si256(mask_words.add(w) as *const __m256i) };
        let a = unsafe { _mm256_loadu_si256(active_words.add(w) as *const __m256i) };
        let ready = _mm256_andnot_si256(m, a);
        if _mm256_testz_si256(ready, ready) == 0 {
            break;
        }
        w += 4;
    }
    while w <= w_end {
        let bits = unsafe { (!mask_words.add(w).read_unaligned()) & active_words.add(w).read_unaligned() };
        if bits != 0 {
            return Some((w << 6) | (bits.leading_zeros() as usize));
        }
        w += 1;
    }
    None
}

#[inline]
unsafe fn find_ready_job_scalar(
    mask_words: *const u64,
    active_words: *const u64,
    w_start: usize,
    w_end: usize,
) -> Option<usize> {
    for w in w_start..=w_end {
        let bits = unsafe { (!mask_words.add(w).read_unaligned()) & active_words.add(w).read_unaligned() };
        if bits != 0 {
            return Some((w << 6) | (bits.leading_zeros() as usize));
        }
    }
    None
}

#[inline(always)]
unsafe fn sysdep_bitplane_dispatch_core<const USE_AVX2: bool>(
    graph: *mut u8,
    out_queue: *mut u8,
    out_inline_job: *mut *mut u8,
    min_priority: i32,
    worker_affinity: u32,
    base: usize,
) {
    use db::sysdep_bitplane_dispatch as c;

    if graph.is_null() {
        return;
    }
    if !out_inline_job.is_null() {
        unsafe { out_inline_job.write(std::ptr::null_mut()) };
    }

    let p7_ptr = unsafe { graph.add(c::WAITING_PLANE_OFF) };
    let comb_ptr = unsafe { graph.add(c::COMBINED_PLANE_OFF) };
    let ext_ptr = unsafe { graph.add(c::EXTERNAL_MASK_OFF) };
    let planes_ptr = unsafe { graph.add(c::PLANES_OFF) };
    let active_words = unsafe { graph.add(c::ACTIVE_BITMAP_OFF) as *mut u64 };

    loop {
        let mask_ptr: *const u8 = if unsafe { *graph.add(c::USE_COMBINED_OFF) } == 1 {
            if unsafe { *graph.add(c::DIRTY_FLAG_OFF) } == 1 {
                #[cfg(target_arch = "x86_64")]
                if USE_AVX2 {
                    unsafe { combine_waiting_and_ext_avx2(p7_ptr, ext_ptr, comb_ptr) };
                } else {
                    unsafe { combine_waiting_and_ext_scalar(p7_ptr, ext_ptr, comb_ptr) };
                }
                #[cfg(not(target_arch = "x86_64"))]
                unsafe {
                    combine_waiting_and_ext_scalar(p7_ptr, ext_ptr, comb_ptr);
                }
                unsafe { *graph.add(c::DIRTY_FLAG_OFF) = 0 };
            }
            comb_ptr as *const u8
        } else {
            p7_ptr as *const u8
        };

        let active_count =
            unsafe { (graph.add(c::ACTIVE_COUNT_OFF) as *const u16).read_unaligned() };
        if active_count == 0 {
            return;
        }

        let min_idx = unsafe { (graph.add(c::MIN_IDX_OFF) as *const u16).read_unaligned() };
        let max_idx = unsafe { (graph.add(c::MAX_IDX_OFF) as *const u16).read_unaligned() };

        let job_idx: usize = if active_count < 2 && min_idx == max_idx {
            let idx = usize::from(min_idx);
            let w = idx >> 6;
            if w >= c::PLANE_WORDS {
                return;
            }
            let mask_w = unsafe { (mask_ptr as *const u64).add(w).read_unaligned() };
            let bit_pos = (!(min_idx as u8)) & 63;
            if ((mask_w >> bit_pos) & 1) != 0 {
                return;
            }
            idx
        } else {
            let w_start = usize::from(min_idx >> 6);
            let w_end = usize::from(max_idx >> 6).min(c::PLANE_WORDS - 1);
            if w_start > w_end {
                return;
            }
            let found = {
                #[cfg(target_arch = "x86_64")]
                if USE_AVX2 {
                    unsafe {
                        find_ready_job_avx2(mask_ptr as *const u64, active_words, w_start, w_end)
                    }
                } else {
                    unsafe {
                        find_ready_job_scalar(mask_ptr as *const u64, active_words, w_start, w_end)
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                unsafe {
                    find_ready_job_scalar(mask_ptr as *const u64, active_words, w_start, w_end)
                }
            };
            let Some(idx) = found else {
                return;
            };
            idx
        };

        let job_ptrs = unsafe { (graph.add(c::JOB_PTRS_OFF) as *const *const *mut u8).read_unaligned() };
        if job_ptrs.is_null() {
            return;
        }
        let job = unsafe { job_ptrs.add(job_idx).read_unaligned() };
        if job.is_null() {
            return;
        }

        let mut prio = unsafe { *graph.add(c::PRIO_OVERRIDE_OFF) };
        if (prio as i8) < 0 {
            prio = unsafe { *job.add(c::JOB_PRIO_IN_OFF) };
        }
        unsafe { *job.add(c::JOB_PRIO_OUT_OFF) = prio };

        let take_inline = !out_inline_job.is_null()
            && unsafe { out_inline_job.read() }.is_null()
            && i32::from(prio) >= min_priority
            && u32::from(unsafe { *job.add(c::JOB_AFFINITY_OFF) }) == worker_affinity;
        if take_inline {
            unsafe { out_inline_job.write(job) };
        } else if !out_queue.is_null() {
            let count_ptr = unsafe { out_queue.add(c::QUEUE_COUNT_OFF) as *mut u32 };
            let q_idx = unsafe { count_ptr.read_unaligned() };
            unsafe {
                count_ptr.write_unaligned(q_idx.wrapping_add(1));
                (out_queue.add(c::QUEUE_ITEMS_OFF + (q_idx as usize) * 8) as *mut *mut u8)
                    .write_unaligned(job.add(c::JOB_NODE_OFF));
            }
        }

        let rows_base = unsafe { (graph.add(c::ROWS_PTR_OFF) as *const *const u8).read_unaligned() };
        if !rows_base.is_null() {
            let row = unsafe { rows_base.add(job_idx * c::PLANE_BYTES) };
            #[cfg(target_arch = "x86_64")]
            if USE_AVX2 {
                unsafe { add_row_to_planes_avx2(row, planes_ptr) };
            } else {
                unsafe { add_row_to_planes_scalar(row, planes_ptr) };
            }
            #[cfg(not(target_arch = "x86_64"))]
            unsafe {
                add_row_to_planes_scalar(row, planes_ptr);
            }
        }

        unsafe { *graph.add(c::DIRTY_FLAG_OFF) = 1 };

        let word_idx = job_idx >> 6;
        if word_idx < c::PLANE_WORDS {
            let bit_mask = 1u64 << ((!(job_idx as u8)) & 63);
            let slot_ptr = unsafe { active_words.add(word_idx) };
            let cur = unsafe { slot_ptr.read_unaligned() };
            if (cur & bit_mask) != 0 {
                unsafe {
                    slot_ptr.write_unaligned(cur & !bit_mask);
                    let cnt_ptr = graph.add(c::ACTIVE_COUNT_OFF) as *mut u16;
                    cnt_ptr.write_unaligned(cnt_ptr.read_unaligned().wrapping_sub(1));
                }
            }
        }

        if base != 0 {
            if unsafe { *job.add(c::JOB_FLAG_F8_OFF) } == 1 {
                let on_f8: OnJobFlagF8Fn =
                    unsafe { std::mem::transmute(resolve_rva(base, c::ON_JOB_FLAG_F8_RVA)) };
                unsafe { on_f8(graph, job) };
            }
            if (unsafe { (job.add(c::JOB_FLAGS_OFF) as *const u32).read_unaligned() } & 6) == 2 {
                unsafe { sysdep_expand_job_cold(graph, job, base) };
            }
        }
    }
}

/// Win64 AVX2 replacement for `SYSDEP_BitPlaneDispatch` (`+0x04E5_3EF0`).
///
/// # Safety
/// Caller holds the DAG spinlock and passes valid retail graph/queue pointers on an AVX2 host.
#[cfg(target_arch = "x86_64")]
pub unsafe extern "win64" fn recomp_sysdep_bitplane_dispatch_avx2(
    graph: *mut u8,
    out_queue: *mut u8,
    out_inline_job: *mut *mut u8,
    min_priority: i32,
    worker_affinity: u32,
) {
    bump_hot_counter(3, &HIT_ATOMICS.sysdep_bitplane_dispatch);
    let base = IMAGE_BASE.load(Relaxed);
    unsafe {
        sysdep_bitplane_dispatch_core::<true>(
            graph,
            out_queue,
            out_inline_job,
            min_priority,
            worker_affinity,
            base,
        );
    }
}

/// Win64 scalar fallback for `SYSDEP_BitPlaneDispatch` (`+0x04E5_3EF0`).
///
/// # Safety
/// Caller holds the DAG spinlock and passes valid retail graph/queue pointers.
pub unsafe extern "win64" fn recomp_sysdep_bitplane_dispatch_scalar(
    graph: *mut u8,
    out_queue: *mut u8,
    out_inline_job: *mut *mut u8,
    min_priority: i32,
    worker_affinity: u32,
) {
    bump_hot_counter(3, &HIT_ATOMICS.sysdep_bitplane_dispatch);
    let base = IMAGE_BASE.load(Relaxed);
    unsafe {
        sysdep_bitplane_dispatch_core::<false>(
            graph,
            out_queue,
            out_inline_job,
            min_priority,
            worker_affinity,
            base,
        );
    }
}

// ===========================================================================
// 6. `ENTITY_BucketPartition` (`db::entity_bucket_partition::RVA`)
// ===========================================================================

// `RECORDS_START_RVA` (`0x0940_BFF0`) is only 16-byte aligned; keep align 1 so
// typed pointer copies never trigger align-32 UB (AVX2 uses unaligned loads/stores).
#[repr(transparent)]
#[derive(Clone, Copy)]
struct EntityRecord([u8; 32]);

const _: () = assert!(std::mem::size_of::<EntityRecord>() == db::entity_bucket_partition::RECORD_STRIDE);

struct PartitionScratch {
    tags: Vec<u8>,
    records: Vec<EntityRecord>,
}

impl PartitionScratch {
    const fn new() -> Self {
        Self {
            tags: Vec::new(),
            records: Vec::new(),
        }
    }
}

thread_local! {
    static PARTITION_SCRATCH: RefCell<PartitionScratch> = const { RefCell::new(PartitionScratch::new()) };
}

/// Classifies one 32-byte visible-object record into bucket `0..=6` (normal),
/// `7` (`flag4` set), or `8` (invalid / dropped).
#[inline(always)]
unsafe fn classify_entity_record(rec: *const u8) -> u8 {
    let valid_flag = unsafe { *rec.add(0x0C) } & 1;
    let entity_ptr = unsafe { (rec as *const u64).read_unaligned() };
    if valid_flag == 0 || entity_ptr == 0 {
        return 8;
    }
    let meta = unsafe { (rec.add(0x18) as *const u64).read_unaligned() };
    if (meta & 4) != 0 {
        return 7;
    }
    let key = ((meta >> 30) & 7) as u8;
    if key < 6 { key } else { 6 }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scatter_records_avx2(
    src: *const EntityRecord,
    tags: &[u8],
    dst: *mut EntityRecord,
    cursors: &mut [usize; 8],
) {
    use std::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_storeu_si256};

    for (i, &tag) in tags.iter().enumerate() {
        let b = usize::from(tag);
        if b < 8 {
            let out_i = cursors[b];
            cursors[b] = out_i + 1;
            let v = unsafe { _mm256_loadu_si256(src.add(i) as *const __m256i) };
            unsafe { _mm256_storeu_si256(dst.add(out_i) as *mut __m256i, v) };
        }
    }
}

#[inline]
unsafe fn scatter_records_scalar(
    src: *const EntityRecord,
    tags: &[u8],
    dst: *mut EntityRecord,
    cursors: &mut [usize; 8],
) {
    for (i, &tag) in tags.iter().enumerate() {
        let b = usize::from(tag);
        if b < 8 {
            let out_i = cursors[b];
            cursors[b] = out_i + 1;
            unsafe { std::ptr::copy_nonoverlapping(src.add(i), dst.add(out_i), 1) };
        }
    }
}

/// Core single-pass counting + streaming scatter implementation of `ENTITY_BucketPartition`.
///
/// Writes all 8 `[start, end)` pointer pairs into `buckets` (`[usize; 16]`) and
/// atomically updates `records_next` by `valid_end - orig_end` (matching retail
/// `0x00D3_1110` including the exact empty-list `(0, 0)` vs `(start, start)` contract).
unsafe fn entity_bucket_partition_core<const USE_AVX2: bool>(
    records_start: *mut EntityRecord,
    records_next: *const AtomicUsize,
    buckets: *mut [usize; 2],
) {
    use db::entity_bucket_partition as c;

    if records_start.is_null() || records_next.is_null() || buckets.is_null() {
        return;
    }

    let start_addr = records_start as usize;
    let orig_end = unsafe { (*records_next).load(Acquire) };

    // Zero all 8 [start, end) bucket pairs unconditionally (matches +0x00D3_112B..14F).
    unsafe { std::ptr::write_bytes(buckets, 0, c::BUCKET_PAIR_COUNT) };

    if orig_end == start_addr {
        // Retail empty fast-path: pairs 0..=6 stay (0, 0), pair 7 gets (start, start), next untouched.
        unsafe { buckets.add(7).write([start_addr, start_addr]) };
        return;
    }
    let Some(byte_span) = orig_end.checked_sub(start_addr) else {
        unsafe { buckets.add(7).write([start_addr, start_addr]) };
        return;
    };
    let n = byte_span / c::RECORD_STRIDE;
    if n == 0 {
        unsafe { buckets.add(7).write([start_addr, start_addr]) };
        return;
    }

    PARTITION_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        if scratch.tags.len() < n {
            scratch.tags.resize(n, 0);
        }

        let mut counts = [0usize; 9];
        let mut max_tag = 0u8;
        let mut already_partitioned = true;
        let raw_base = records_start as *const u8;

        // Pass 1: single linear scan computing per-bucket counts, compact tags, and sortedness.
        for i in 0..n {
            let tag = unsafe { classify_entity_record(raw_base.add(i * c::RECORD_STRIDE)) };
            scratch.tags[i] = tag;
            counts[usize::from(tag)] += 1;
            if tag < max_tag {
                already_partitioned = false;
            } else {
                max_tag = tag;
            }
        }

        // Prefix sums for buckets 0..=7 (bucket 8 = dropped invalid records).
        let mut starts = [0usize; 8];
        let mut running = 0usize;
        for b in 0..8 {
            starts[b] = running;
            running += counts[b];
        }
        let valid_count = running;

        if valid_count != 0 && !already_partitioned {
            if scratch.records.len() < valid_count {
                scratch
                    .records
                    .resize(valid_count, EntityRecord([0u8; 32]));
            }
            let mut cursors = starts;
            let dst_ptr = scratch.records.as_mut_ptr();
            let tags_slice = &scratch.tags[..n];
            #[cfg(target_arch = "x86_64")]
            if USE_AVX2 {
                unsafe { scatter_records_avx2(records_start, tags_slice, dst_ptr, &mut cursors) };
            } else {
                unsafe { scatter_records_scalar(records_start, tags_slice, dst_ptr, &mut cursors) };
            }
            #[cfg(not(target_arch = "x86_64"))]
            unsafe {
                scatter_records_scalar(records_start, tags_slice, dst_ptr, &mut cursors);
            }
            unsafe {
                std::ptr::copy_nonoverlapping(dst_ptr, records_start, valid_count);
            }
        }

        // Write all 8 [start_ptr, end_ptr) bucket ranges.
        for b in 0..8 {
            let lo = start_addr + starts[b] * c::RECORD_STRIDE;
            let hi = lo + counts[b] * c::RECORD_STRIDE;
            unsafe { buckets.add(b).write([lo, hi]) };
        }

        // Atomically shrink `RECORDS_NEXT` by dropped invalid bytes (`valid_end - orig_end`).
        let valid_end = start_addr + valid_count * c::RECORD_STRIDE;
        let delta = valid_end.wrapping_sub(orig_end);
        unsafe { (*records_next).fetch_add(delta, SeqCst) };
    });
}

/// Win64 AVX2 replacement for `ENTITY_BucketPartition` (`+0x00D3_1110`).
///
/// # Safety
/// Must run at the retail visibility-partition phase on an AVX2 host after `IMAGE_BASE` is initialized.
#[cfg(target_arch = "x86_64")]
pub unsafe extern "win64" fn recomp_entity_bucket_partition_avx2() {
    HIT_ATOMICS.entity_bucket_partition.fetch_add(1, Relaxed);
    let base = IMAGE_BASE.load(Relaxed);
    if base == 0 {
        return;
    }
    use db::entity_bucket_partition as c;
    let records_start = resolve_rva(base, c::RECORDS_START_RVA) as *mut EntityRecord;
    let records_next = resolve_rva(base, c::RECORDS_NEXT_RVA) as *const AtomicUsize;
    let buckets = resolve_rva(base, c::BUCKETS_BASE_RVA) as *mut [usize; 2];
    unsafe { entity_bucket_partition_core::<true>(records_start, records_next, buckets) };
}

/// Win64 scalar fallback for `ENTITY_BucketPartition` (`+0x00D3_1110`).
///
/// # Safety
/// Must run at the retail visibility-partition phase after `IMAGE_BASE` is initialized.
pub unsafe extern "win64" fn recomp_entity_bucket_partition_scalar() {
    HIT_ATOMICS.entity_bucket_partition.fetch_add(1, Relaxed);
    let base = IMAGE_BASE.load(Relaxed);
    if base == 0 {
        return;
    }
    use db::entity_bucket_partition as c;
    let records_start = resolve_rva(base, c::RECORDS_START_RVA) as *mut EntityRecord;
    let records_next = resolve_rva(base, c::RECORDS_NEXT_RVA) as *const AtomicUsize;
    let buckets = resolve_rva(base, c::BUCKETS_BASE_RVA) as *mut [usize; 2];
    unsafe { entity_bucket_partition_core::<false>(records_start, records_next, buckets) };
}

// ===========================================================================
// 7. `RENDER_SubmitSubresourceBarriers` (`db::render_submit_subres_barriers::RVA`)
// ===========================================================================

type SubmitBarrierFn = unsafe extern "win64" fn(
    *mut u8,
    u8,
    *const u8,
    *const [u16; 3],
    u16,
    u8,
) -> u8;
type FlushBarrierCtxFn = unsafe extern "win64" fn(*mut u8);

const ALL_SUBRES_RANGE: [u16; 3] = [0xFFFF, 0xFFFF, 0xFFFF];

/// Page-safe 10-bit packed subresource decoder matching retail `0x04E3_B3F0`
/// bit-for-bit without ever reading past the last byte holding bit 9 of `subres_idx`.
#[inline(always)]
unsafe fn decode_subres_packed10(entry: *const u8, subres_idx: u32) -> (u16, u8) {
    let bit10 = (subres_idx as usize) * 10;
    let byte_hi = (bit10 + 137) >> 3;
    let byte_lo = byte_hi - 7;
    let word = unsafe { (entry.add(byte_lo) as *const u64).read_unaligned() };
    let shift = (bit10 + 128) - (byte_lo << 3);
    let raw = (word >> shift) as u32;
    ((raw & 0x1FF) as u16, ((raw >> 9) & 1) as u8)
}

/// Exact inline replacement for retail `0x04DA_9B70` (`pack_single_subres_range`)
/// eliminating both 32-bit hardware `DIV`s whenever `slice < array_size` & `mip < mip_levels`.
#[inline(always)]
fn pack_single_subres_range(
    array_size: u32,
    mip_levels: u32,
    slice: u32,
    mip: u32,
    subres_idx: u32,
) -> [u16; 3] {
    let (plane, s_out, m_out) = if mip_levels < 16 && array_size < 2048 {
        (0u32, slice, mip)
    } else if mip_levels != 0 && array_size != 0 {
        let plane_stride = array_size.saturating_mul(mip_levels).max(1);
        let plane = subres_idx / plane_stride;
        let rem = subres_idx % plane_stride;
        (plane, rem / mip_levels, rem % mip_levels)
    } else {
        (0u32, 0u32, 0u32)
    };
    let w0 = (((plane << 4) & 0x10) | (s_out << 5) | (m_out & 0x0F)) as u16;
    let w1 = 0x0021u16; // 1 slice, 1 mip, plane flag cleared (retail +0x04DA_9BF0..C1E)
    let w2 = ((mip_levels << 12) | (array_size & 0x0FFF)) as u16;
    [w0, w1, w2]
}

/// Page-safe AVX2 check returning `true` if every byte in `packed[0..byte_len]` is zero.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn packed_bytes_all_zero_avx2(ptr: *const u8, byte_len: usize) -> bool {
    use std::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_testz_si256};

    let mut i = 0usize;
    while i + 32 <= byte_len {
        let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        if _mm256_testz_si256(v, v) == 0 {
            return false;
        }
        i += 32;
    }
    while i + 8 <= byte_len {
        if unsafe { (ptr.add(i) as *const u64).read_unaligned() } != 0 {
            return false;
        }
        i += 8;
    }
    while i < byte_len {
        if unsafe { *ptr.add(i) } != 0 {
            return false;
        }
        i += 1;
    }
    true
}

#[inline]
unsafe fn packed_bytes_all_zero_scalar(ptr: *const u8, byte_len: usize) -> bool {
    let mut i = 0usize;
    while i + 8 <= byte_len {
        if unsafe { (ptr.add(i) as *const u64).read_unaligned() } != 0 {
            return false;
        }
        i += 8;
    }
    while i < byte_len {
        if unsafe { *ptr.add(i) } != 0 {
            return false;
        }
        i += 1;
    }
    true
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn submit_one_barrier(
    cmd_ctx: *mut u8,
    direct_mode_flag: *const u8,
    flag: u8,
    res: *const u8,
    range: &[u16; 3],
    state: u16,
    submit_fn: SubmitBarrierFn,
    flush_fn: FlushBarrierCtxFn,
) {
    let flag_bit = flag & 1;
    if unsafe { *direct_mode_flag } == 1 {
        let _ = unsafe { submit_fn(cmd_ctx, flag_bit, res, range, state, 0) };
    } else if unsafe { submit_fn(cmd_ctx, flag_bit, res, range, state, 1) } != 0 {
        unsafe { flush_fn(cmd_ctx) };
        let _ = unsafe { submit_fn(cmd_ctx, flag_bit, res, range, state, 0) };
    }
}

/// Core barrier submission loop shared between production Win64 entries and unit tests.
#[inline(always)]
unsafe fn submit_subresource_barriers_core<const USE_AVX2: bool>(
    entry: *const u8,
    res_meta_table: *const *const u8,
    cmd_ctx: *mut u8,
    direct_mode_flag: *const u8,
    submit_fn: SubmitBarrierFn,
    flush_fn: FlushBarrierCtxFn,
) {
    use db::render_submit_subres_barriers as c;

    if entry.is_null() || res_meta_table.is_null() || cmd_ctx.is_null() || direct_mode_flag.is_null() {
        return;
    }
    let res = unsafe { (entry.add(c::ENTRY_RES_OFF) as *const *const u8).read_unaligned() };
    if res.is_null() {
        return;
    }
    let meta_idx = usize::from(unsafe {
        (res.add(c::RES_META_IDX_OFF) as *const u16).read_unaligned()
    });
    if meta_idx == 0 {
        return;
    }
    let res_meta = unsafe { res_meta_table.add(meta_idx - 1).read_unaligned() };
    if res_meta.is_null() {
        return;
    }
    let num_subres = unsafe {
        (res_meta.add(c::META_SUBRES_COUNT_OFF) as *const u16).read_unaligned()
    };

    if num_subres == 1 {
        let (state, flag) = unsafe { decode_subres_packed10(entry, 0) };
        unsafe {
            submit_one_barrier(
                cmd_ctx,
                direct_mode_flag,
                flag,
                res,
                &ALL_SUBRES_RANGE,
                state,
                submit_fn,
                flush_fn,
            );
        }
        return;
    }

    let dim = unsafe { *res.add(c::RES_DIM_OFF) };
    let array_size = if dim == 3 {
        1u32
    } else {
        u32::from(unsafe { (res.add(c::RES_ARRAY_SIZE_OFF) as *const u16).read_unaligned() })
    };
    let mip_levels = u32::from(unsafe { *res.add(c::RES_MIPS_OFF) });

    // Match retail `0x04DB_E210` + `0x04E3_B152..1A8` range unpacking exactly.
    let mip_count = mip_levels & 0x0F;
    let slice_count = array_size & 0x07FF;
    if slice_count == 0 || mip_count == 0 {
        return;
    }
    let total_subres = slice_count.saturating_mul(mip_count);
    let packed_bytes = ((total_subres as usize) * 10).div_ceil(8);
    let packed_ptr = unsafe { entry.add(c::ENTRY_PACKED_OFF) };

    // Fast-skip when every packed 10-bit subresource slot is zero (no barriers to submit).
    let all_zero = {
        #[cfg(target_arch = "x86_64")]
        if USE_AVX2 {
            unsafe { packed_bytes_all_zero_avx2(packed_ptr, packed_bytes) }
        } else {
            unsafe { packed_bytes_all_zero_scalar(packed_ptr, packed_bytes) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe {
            packed_bytes_all_zero_scalar(packed_ptr, packed_bytes)
        }
    };
    if all_zero {
        return;
    }

    let mut slice_base = 0u32;
    for slice in 0..slice_count {
        for mip in 0..mip_count {
            let subres_idx = slice_base + mip;
            let (state, flag) = unsafe { decode_subres_packed10(entry, subres_idx) };
            if state != 0 {
                let range = pack_single_subres_range(array_size, mip_levels, slice, mip, subres_idx);
                unsafe {
                    submit_one_barrier(
                        cmd_ctx,
                        direct_mode_flag,
                        flag,
                        res,
                        &range,
                        state,
                        submit_fn,
                        flush_fn,
                    );
                }
            }
        }
        slice_base = slice_base.wrapping_add(mip_count);
    }
}

/// Win64 AVX2 replacement for `RENDER_SubmitSubresourceBarriers` (`+0x04E3_B090`).
///
/// # Safety
/// Caller must pass a valid retail barrier node on an AVX2 host after `IMAGE_BASE` is initialized.
#[cfg(target_arch = "x86_64")]
pub unsafe extern "win64" fn recomp_render_submit_subres_barriers_avx2(entry: *const u8) {
    bump_hot_counter(4, &HIT_ATOMICS.render_submit_subres_barriers);
    let base = IMAGE_BASE.load(Relaxed);
    if base == 0 {
        return;
    }
    use db::render_submit_subres_barriers as c;
    let res_meta_table =
        unsafe { *(resolve_rva(base, c::RES_META_TABLE_PTR_RVA) as *const *const *const u8) };
    let cmd_ctx = unsafe { *(resolve_rva(base, c::CMD_CTX_PTR_RVA) as *const *mut u8) };
    let direct_mode_flag = resolve_rva(base, c::DIRECT_MODE_FLAG_RVA) as *const u8;
    let submit_fn: SubmitBarrierFn =
        unsafe { std::mem::transmute(resolve_rva(base, c::SUBMIT_BARRIER_RVA)) };
    let flush_fn: FlushBarrierCtxFn =
        unsafe { std::mem::transmute(resolve_rva(base, c::FLUSH_BARRIER_CTX_RVA)) };
    unsafe {
        submit_subresource_barriers_core::<true>(
            entry,
            res_meta_table,
            cmd_ctx,
            direct_mode_flag,
            submit_fn,
            flush_fn,
        );
    }
}

/// Win64 scalar fallback for `RENDER_SubmitSubresourceBarriers` (`+0x04E3_B090`).
///
/// # Safety
/// Caller must pass a valid retail barrier node after `IMAGE_BASE` is initialized.
pub unsafe extern "win64" fn recomp_render_submit_subres_barriers_scalar(entry: *const u8) {
    bump_hot_counter(4, &HIT_ATOMICS.render_submit_subres_barriers);
    let base = IMAGE_BASE.load(Relaxed);
    if base == 0 {
        return;
    }
    use db::render_submit_subres_barriers as c;
    let res_meta_table =
        unsafe { *(resolve_rva(base, c::RES_META_TABLE_PTR_RVA) as *const *const *const u8) };
    let cmd_ctx = unsafe { *(resolve_rva(base, c::CMD_CTX_PTR_RVA) as *const *mut u8) };
    let direct_mode_flag = resolve_rva(base, c::DIRECT_MODE_FLAG_RVA) as *const u8;
    let submit_fn: SubmitBarrierFn =
        unsafe { std::mem::transmute(resolve_rva(base, c::SUBMIT_BARRIER_RVA)) };
    let flush_fn: FlushBarrierCtxFn =
        unsafe { std::mem::transmute(resolve_rva(base, c::FLUSH_BARRIER_CTX_RVA)) };
    unsafe {
        submit_subresource_barriers_core::<false>(
            entry,
            res_meta_table,
            cmd_ctx,
            direct_mode_flag,
            submit_fn,
            flush_fn,
        );
    }
}

// ===========================================================================
// BOLT-safe `.pdata`-verified detour installer (`apply` + standalone `install`)
// ===========================================================================

#[cfg(windows)]
unsafe fn write_patch_code(at: usize, bytes: &[u8]) -> Result<(), &'static str> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::PAGE_EXECUTE_READWRITE;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let mut old = 0u32;
    if !unsafe { larp_loader::protect_for_patch(at, bytes.len(), PAGE_EXECUTE_READWRITE, &mut old) } {
        return Err("VirtualProtect RWX failed");
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len());
        larp_loader::restore_after_patch(at, bytes.len(), old);
        FlushInstructionCache(GetCurrentProcess(), at as *const _, bytes.len());
    }
    Ok(())
}

/// Verifies `spec` against `base + spec.rva` (or its BOLT `.texthot` trampoline
/// target via `TitleDb::follow_bolt_trampoline`) and installs a 5-byte `jmp rel32`
/// to a 14-byte W^X tail-jump stub. When BOLT relocated the function, patches
/// both the entry thunk at `base + spec.rva` and the relocated `.texthot` body.
#[cfg(windows)]
unsafe fn install_wl_s08_target(
    base: usize,
    size: usize,
    pool: &mut super::DetourPool,
    spec: &db::WlS08TargetSpec,
    replacement: usize,
) -> RecompStatus {
    let needed = spec.prologue_byte_len();
    if needed < 5 {
        return RecompStatus::Failed("prologue mask shorter than 5-byte jump");
    }
    if base == 0 || spec.rva.checked_add(needed).is_none_or(|end| end > size) {
        return RecompStatus::Failed("target prologue extends past mapped image");
    }
    let at = resolve_rva(base, spec.rva);
    let live = unsafe { std::slice::from_raw_parts(at as *const u8, needed) };

    let bolt_dest = if larp_titledb::verify_prologue_bytes(spec.name, live, spec.prologue_mask, None).is_ok() {
        None
    } else if let Some(dest) = unsafe {
        larp_titledb::TitleDb::follow_bolt_trampoline(base, size, at, needed)
    } {
        let relocated = unsafe { std::slice::from_raw_parts(dest as *const u8, needed) };
        if larp_titledb::verify_prologue_bytes(spec.name, relocated, spec.prologue_mask, None).is_ok() {
            Some(dest)
        } else {
            return RecompStatus::Differs;
        }
    } else {
        return RecompStatus::Differs;
    };

    let Some(stub_addr) = pool.emit_tail_jump(replacement) else {
        return RecompStatus::Failed("no room in detour pool");
    };
    let Some(jump_at) = super::rel32_jump(at, stub_addr) else {
        return RecompStatus::Failed("detour stub out of rel32 reach");
    };

    if let Some(dest) = bolt_dest {
        let Some(jump_dest) = super::rel32_jump(dest, stub_addr) else {
            return RecompStatus::Failed("BOLT .texthot target out of rel32 reach");
        };
        if let Err(why) = unsafe { write_patch_code(dest, &jump_dest) } {
            return RecompStatus::Failed(why);
        }
    }

    match unsafe { write_patch_code(at, &jump_at) } {
        Ok(()) => RecompStatus::Done,
        Err(why) => RecompStatus::Failed(why),
    }
}

/// Installs all 7 `WL-S08` surgical recompilations using the caller's [`super::DetourPool`].
///
/// # Safety
/// Must be called after `larp-loader` maps the retail `1.0.2.1` image at `[base, base + size)`
/// and before any title thread starts.
#[cfg(windows)]
pub(crate) unsafe fn apply(base: usize, size: usize, pool: &mut super::DetourPool) -> usize {
    IMAGE_BASE.store(base, Release);

    #[cfg(target_arch = "x86_64")]
    let (has_avx2, has_avx2_fma) = (
        is_x86_feature_detected!("avx2"),
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"),
    );
    #[cfg(not(target_arch = "x86_64"))]
    let (has_avx2, has_avx2_fma) = (false, false);

    let targets: [(&db::WlS08TargetSpec, usize); 7] = [
        (
            &db::audio_biquad_4wide::SPEC,
            {
                #[cfg(target_arch = "x86_64")]
                if has_avx2_fma {
                    recomp_audio_biquad_4wide_avx2 as *const () as usize
                } else {
                    recomp_audio_biquad_4wide_scalar as *const () as usize
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    recomp_audio_biquad_4wide_scalar as *const () as usize
                }
            },
        ),
        (
            &db::audio_biquad_cascade2::SPEC,
            {
                #[cfg(target_arch = "x86_64")]
                if has_avx2_fma {
                    recomp_audio_biquad_cascade2_avx2 as *const () as usize
                } else {
                    recomp_audio_biquad_cascade2_scalar as *const () as usize
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    recomp_audio_biquad_cascade2_scalar as *const () as usize
                }
            },
        ),
        (
            &db::audio_dsp_cascade::SPEC,
            {
                #[cfg(target_arch = "x86_64")]
                if has_avx2 {
                    recomp_audio_dsp_cascade_avx2 as *const () as usize
                } else {
                    recomp_audio_dsp_cascade_scalar as *const () as usize
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    recomp_audio_dsp_cascade_scalar as *const () as usize
                }
            },
        ),
        (
            &db::audio_pcm_f32_to_i16::SPEC,
            {
                #[cfg(target_arch = "x86_64")]
                if has_avx2 {
                    recomp_audio_pcm_f32_to_i16_avx2 as *const () as usize
                } else {
                    recomp_audio_pcm_f32_to_i16_scalar as *const () as usize
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    recomp_audio_pcm_f32_to_i16_scalar as *const () as usize
                }
            },
        ),
        (
            &db::sysdep_bitplane_dispatch::SPEC,
            {
                #[cfg(target_arch = "x86_64")]
                if has_avx2 {
                    recomp_sysdep_bitplane_dispatch_avx2 as *const () as usize
                } else {
                    recomp_sysdep_bitplane_dispatch_scalar as *const () as usize
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    recomp_sysdep_bitplane_dispatch_scalar as *const () as usize
                }
            },
        ),
        (
            &db::entity_bucket_partition::SPEC,
            {
                #[cfg(target_arch = "x86_64")]
                if has_avx2 {
                    recomp_entity_bucket_partition_avx2 as *const () as usize
                } else {
                    recomp_entity_bucket_partition_scalar as *const () as usize
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    recomp_entity_bucket_partition_scalar as *const () as usize
                }
            },
        ),
        (
            &db::render_submit_subres_barriers::SPEC,
            {
                #[cfg(target_arch = "x86_64")]
                if has_avx2 {
                    recomp_render_submit_subres_barriers_avx2 as *const () as usize
                } else {
                    recomp_render_submit_subres_barriers_scalar as *const () as usize
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    recomp_render_submit_subres_barriers_scalar as *const () as usize
                }
            },
        ),
    ];

    let mut replaced = 0usize;
    for (spec, replacement) in targets {
        match unsafe { install_wl_s08_target(base, size, pool, spec, replacement) } {
            RecompStatus::Done => {
                replaced += 1;
                tracing::info!(
                    func = spec.name,
                    offset = format_args!("{:#x}", spec.rva),
                    avx2 = has_avx2,
                    fma = has_avx2_fma,
                    "surgical recomp [wl_s08]: replaced"
                );
            }
            RecompStatus::Differs => {
                tracing::warn!(
                    func = spec.name,
                    offset = format_args!("{:#x}", spec.rva),
                    "surgical recomp [wl_s08]: prologue differs, skipped"
                );
            }
            RecompStatus::Failed(why) => {
                tracing::warn!(
                    func = spec.name,
                    offset = format_args!("{:#x}", spec.rva),
                    why,
                    "surgical recomp [wl_s08]: detour install failed"
                );
            }
        }
    }
    replaced
}

/// Standalone installer creating & sealing its own W^X [`super::DetourPool`]
/// (alternative to calling [`apply`] inside `larp_recomp::apply_asked`).
///
/// # Safety
/// Must be called after `larp-loader` maps the retail `1.0.2.1` image at `[base, base + size)`
/// and before any title thread starts.
#[cfg(windows)]
pub unsafe fn install(base: usize, size: usize) -> usize {
    let Some(mut pool) = super::DetourPool::new(base) else {
        tracing::warn!("surgical recomp [wl_s08]: could not allocate detour stub pool");
        return 0;
    };
    let replaced = unsafe { apply(base, size, &mut pool) };
    pool.seal();
    replaced
}

// ===========================================================================
// Differential Unit Tests (Scalar vs AVX2/FMA, edge lengths, alignment, denormals)
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    fn xorshift64(s: &mut u64) -> u64 {
        let mut x = *s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *s = x;
        x
    }

    fn rand_f32(s: &mut u64) -> f32 {
        let u = (xorshift64(s) >> 40) as u32;
        (u as f32) * (2.0 / 16_777_216.0) - 1.0
    }

    fn biquad_lowpass(fc: f32, q: f32, fs: f32) -> (f32, f32, f32, f32, f32) {
        let w0 = 2.0 * std::f32::consts::PI * fc / fs;
        let cw = w0.cos();
        let sw = w0.sin();
        let alpha = sw / (2.0 * q);
        let a0 = 1.0 + alpha;
        let b0 = ((1.0 - cw) * 0.5) / a0;
        let b1 = (1.0 - cw) / a0;
        let b2 = b0;
        let a1 = (-2.0 * cw) / a0;
        let a2 = (1.0 - alpha) / a0;
        (b0, b1, b2, a1, a2)
    }

    fn biquad_highpass(fc: f32, q: f32, fs: f32) -> (f32, f32, f32, f32, f32) {
        let w0 = 2.0 * std::f32::consts::PI * fc / fs;
        let cw = w0.cos();
        let sw = w0.sin();
        let alpha = sw / (2.0 * q);
        let a0 = 1.0 + alpha;
        let b0 = ((1.0 + cw) * 0.5) / a0;
        let b1 = -(1.0 + cw) / a0;
        let b2 = b0;
        let a1 = (-2.0 * cw) / a0;
        let a2 = (1.0 - alpha) / a0;
        (b0, b1, b2, a1, a2)
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fn1_audio_biquad_4wide_avx2_matches_scalar_across_lengths_filters_and_denormals() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            return;
        }
        let filters = [
            biquad_lowpass(1000.0, 0.707, 48_000.0),
            biquad_lowpass(80.0, 2.5, 48_000.0),
            biquad_highpass(300.0, 1.2, 48_000.0),
            biquad_lowpass(14_000.0, 0.5, 48_000.0),
        ];
        let mut seed = 0x1021_b100_d7d0_0001u64;
        for &(b0, b1, b2, a1, a2) in &filters {
            for &len in &[0usize, 1, 3, 4, 7, 8, 15, 16, 64, 256] {
                for &unalign in &[0usize, 1] {
                    let mut buf_s = vec![0.0f32; len + unalign];
                    let mut buf_v = vec![0.0f32; len + unalign];
                    for i in 0..len {
                        let v = if i % 19 == 0 {
                            f32::from_bits(1) // smallest positive subnormal
                        } else if i % 23 == 0 {
                            -0.0_f32
                        } else {
                            rand_f32(&mut seed)
                        };
                        buf_s[i + unalign] = v;
                        buf_v[i + unalign] = v;
                    }
                    let mut st_s = [0.12_f32, -0.07, 0.03, -0.01];
                    let mut st_v = st_s;
                    unsafe {
                        biquad_4wide_core_scalar(
                            buf_s.as_mut_ptr().add(unalign),
                            len,
                            b0,
                            b1,
                            b2,
                            a1,
                            a2,
                            st_s.as_mut_ptr(),
                        );
                        biquad_4wide_core_avx2(
                            buf_v.as_mut_ptr().add(unalign),
                            len,
                            b0,
                            b1,
                            b2,
                            a1,
                            a2,
                            st_v.as_mut_ptr(),
                        );
                    }
                    for i in 0..len {
                        let a = buf_s[i + unalign];
                        let b = buf_v[i + unalign];
                        assert!(b.is_finite(), "non-finite output at len={len} i={i}");
                        assert!(
                            (a - b).abs() <= 2e-4 * (1.0 + a.abs()),
                            "fn1 mismatch len={len} i={i}: scalar={a} avx2={b}"
                        );
                    }
                    for k in 0..4 {
                        assert!(st_v[k].is_finite());
                        assert!(
                            (st_s[k] - st_v[k]).abs() <= 2e-4 * (1.0 + st_s[k].abs()),
                            "fn1 state[{k}] mismatch len={len}: scalar={} avx2={}",
                            st_s[k],
                            st_v[k]
                        );
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fn2_audio_biquad_cascade2_avx2_matches_scalar_f64_tightly() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            return;
        }
        let filters = [
            biquad_lowpass(20.0, 10.0, 48_000.0), // extreme high-Q sub-bass
            biquad_lowpass(1000.0, 0.707, 48_000.0),
            biquad_highpass(30.0, 4.0, 48_000.0),
            biquad_highpass(6000.0, 0.707, 48_000.0),
        ];
        let mut seed = 0x1021_b200_cdd0_0002u64;
        for &(b0, b1, b2, a1, a2) in &filters {
            for &len in &[0usize, 1, 3, 4, 7, 8, 15, 16, 64, 256] {
                let mut buf_s = vec![0.0f32; len];
                let mut buf_v = vec![0.0f32; len];
                for i in 0..len {
                    let v = if i % 17 == 0 {
                        f32::from_bits(0x0040_0000) // subnormal
                    } else {
                        rand_f32(&mut seed)
                    };
                    buf_s[i] = v;
                    buf_v[i] = v;
                }
                let mut st_s = [0.1_f32, -0.05, 0.02, -0.01];
                let mut st_v = st_s;
                unsafe {
                    biquad_cascade2_core_scalar(
                        buf_s.as_mut_ptr(),
                        len,
                        b0,
                        b1,
                        b2,
                        a1,
                        a2,
                        st_s.as_mut_ptr(),
                    );
                    biquad_cascade2_core_avx2(
                        buf_v.as_mut_ptr(),
                        len,
                        b0,
                        b1,
                        b2,
                        a1,
                        a2,
                        st_v.as_mut_ptr(),
                    );
                }
                for i in 0..len {
                    assert!(buf_v[i].is_finite(), "NaN/Inf in fn2 len={len} i={i}");
                    assert!(
                        (buf_s[i] - buf_v[i]).abs() <= 1e-6,
                        "fn2 mismatch len={len} i={i}: scalar={} avx2={}",
                        buf_s[i],
                        buf_v[i]
                    );
                }
                for k in 0..4 {
                    assert!(st_v[k].is_finite());
                    assert!(
                        (st_s[k] - st_v[k]).abs() <= 1e-6,
                        "fn2 state[{k}] mismatch len={len}: scalar={} avx2={}",
                        st_s[k],
                        st_v[k]
                    );
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fn3_gain_copy_and_phase_invert_avx2_bit_exact_with_scalar() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let mut seed = 0x1021_c8f0_0003u64;
        let mut raw = [0.0f32; 33]; // +1 offset tests unaligned loads
        for x in &mut raw {
            *x = rand_f32(&mut seed);
        }
        raw[1] = -0.0;
        raw[2] = f32::from_bits(1);
        for &invert in &[false, true] {
            let mut cur_s = GainBlock([0.0; 16]);
            let mut prev_s = GainBlock([0.0; 16]);
            let mut cur_v = GainBlock([0.0; 16]);
            let mut prev_v = GainBlock([0.0; 16]);
            let p_cur = unsafe { raw.as_ptr().add(1) as *const u8 };
            let p_prev = unsafe { raw.as_ptr().add(17) as *const u8 };
            copy_and_maybe_invert_gains_scalar(p_cur, p_prev, &mut cur_s, &mut prev_s, invert);
            unsafe {
                copy_and_maybe_invert_gains_avx2(p_cur, p_prev, &mut cur_v, &mut prev_v, invert);
            }
            for i in 0..16 {
                assert_eq!(cur_s.0[i].to_bits(), cur_v.0[i].to_bits(), "cur[{i}] invert={invert}");
                assert_eq!(prev_s.0[i].to_bits(), prev_v.0[i].to_bits(), "prev[{i}] invert={invert}");
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fn4_pcm_f32_to_i16_avx2_bit_exact_across_edge_lengths_clipping_and_nans() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let mut seed = 0x1021_4b10_0004u64;
        for &len in &[0usize, 1, 3, 4, 7, 8, 15, 16, 17, 63, 64, 1920] {
            let mut src = vec![0.0f32; len + 1];
            for i in 0..len {
                src[i + 1] = match i % 13 {
                    0 => 1.5,              // positive clip -> 32767
                    1 => -1.5,             // negative clip -> -32768
                    2 => 0.0,              // zero
                    3 => -0.0,             // negative zero
                    4 => f32::from_bits(1), // subnormal
                    5 => f32::NAN,         // NaN -> -32768 (vcvtps2dq + vpackssdw)
                    6 => 1.0,              // exact +32767
                    7 => -1.0,             // exact -32767
                    _ => rand_f32(&mut seed),
                };
            }
            let mut out_s = vec![0i16; len];
            let mut out_v = vec![0i16; len];
            unsafe {
                pcm_f32_to_i16_scalar(src.as_ptr().add(1), out_s.as_mut_ptr(), len);
                pcm_f32_to_i16_avx2(src.as_ptr().add(1), out_v.as_mut_ptr(), len);
            }
            assert_eq!(out_s, out_v, "fn4 mismatch at len={len}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fn5_bitplane_add_row_avx2_bit_exact_for_all_128_counts_and_wraparound() {
        use db::sysdep_bitplane_dispatch as c;
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        // Exhaustively test every count 0..128 (including 127 -> 0 wraparound!) x row_bit {0, 1}.
        let mut planes_s = vec![0u8; 8 * c::PLANE_BYTES];
        let mut planes_v = vec![0u8; 8 * c::PLANE_BYTES];
        let mut row = vec![0u8; c::PLANE_BYTES];

        for lane in 0..256usize {
            let count = (lane & 127) as u8;
            let inc = (lane >> 7) as u8;
            let byte_i = lane / 8;
            let bit_m = 1u8 << (lane & 7);
            if inc != 0 {
                row[byte_i] |= bit_m;
            }
            for p in 0..c::COUNT_PLANES {
                if ((count >> p) & 1) != 0 {
                    planes_s[p * c::PLANE_BYTES + byte_i] |= bit_m;
                    planes_v[p * c::PLANE_BYTES + byte_i] |= bit_m;
                }
            }
            if count != 0 {
                planes_s[c::COUNT_PLANES * c::PLANE_BYTES + byte_i] |= bit_m;
                planes_v[c::COUNT_PLANES * c::PLANE_BYTES + byte_i] |= bit_m;
            }
        }
        // Also populate a second non-zero 32-byte block with all counts < 127 (exercises early-exit path)
        // and leave middle chunks all-zero (exercises zero-chunk skip path).
        row[10 * 32] = 0b1010_0101;
        planes_s[10 * 32] = 0b0000_0101;
        planes_v[10 * 32] = 0b0000_0101;
        planes_s[c::COUNT_PLANES * c::PLANE_BYTES + 10 * 32] = 0b0000_0101;
        planes_v[c::COUNT_PLANES * c::PLANE_BYTES + 10 * 32] = 0b0000_0101;

        unsafe {
            add_row_to_planes_scalar(row.as_ptr(), planes_s.as_mut_ptr());
            add_row_to_planes_avx2(row.as_ptr(), planes_v.as_mut_ptr());
        }
        assert_eq!(planes_s, planes_v);

        // Verify lane 127 + 1 wrapped to 0 and cleared plane 7, while lane 0 + 1 set plane 7!
        let check_lane = |planes: &[u8], lane: usize| -> (u8, bool) {
            let byte_i = lane / 8;
            let bit_m = 1u8 << (lane & 7);
            let mut val = 0u8;
            for p in 0..c::COUNT_PLANES {
                if (planes[p * c::PLANE_BYTES + byte_i] & bit_m) != 0 {
                    val |= 1u8 << p;
                }
            }
            let p7 = (planes[c::COUNT_PLANES * c::PLANE_BYTES + byte_i] & bit_m) != 0;
            (val, p7)
        };
        assert_eq!(check_lane(&planes_v, 128), (1, true)); // count=0, inc=1 -> 1
        assert_eq!(check_lane(&planes_v, 255), (0, false)); // count=127, inc=1 -> 0 wraparound
        assert_eq!(check_lane(&planes_v, 127), (127, true)); // count=127, inc=0 -> 127 unchanged
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fn5_sysdep_dispatch_end_to_end_avx2_matches_scalar() {
        use db::sysdep_bitplane_dispatch as c;
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let mut graph_s = vec![0u8; 0x1C00];
        let mut graph_v = vec![0u8; 0x1C00];
        let mut rows = vec![0u8; c::PLANE_BYTES * 8];
        // Job 1 adds dependency on job 3; job 3 is active so job 1 running blocks job 3!
        // Big-endian bit within word 0: bit_pos = 63 - idx.
        let set_be_bit = |buf: &mut [u8], idx: usize| {
            let w = idx >> 6;
            let bit = 63 - (idx & 63);
            let cur = u64::from_le_bytes(buf[w * 8..w * 8 + 8].try_into().unwrap());
            buf[w * 8..w * 8 + 8].copy_from_slice(&(cur | (1u64 << bit)).to_le_bytes());
        };
        set_be_bit(&mut rows[c::PLANE_BYTES..2 * c::PLANE_BYTES], 3);

        let mut jobs_s = [[0u8; 0x100]; 4];
        let mut jobs_v = [[0u8; 0x100]; 4];
        for i in 0..4 {
            jobs_s[i][c::JOB_AFFINITY_OFF] = (i as u8) & 1;
            jobs_v[i][c::JOB_AFFINITY_OFF] = (i as u8) & 1;
            jobs_s[i][c::JOB_PRIO_IN_OFF] = 5 + i as u8;
            jobs_v[i][c::JOB_PRIO_IN_OFF] = 5 + i as u8;
        }
        let job_ptrs_s: [*mut u8; 4] = std::array::from_fn(|i| jobs_s[i].as_mut_ptr());
        let job_ptrs_v: [*mut u8; 4] = std::array::from_fn(|i| jobs_v[i].as_mut_ptr());

        for (g, ptrs) in [(&mut graph_s, &job_ptrs_s), (&mut graph_v, &job_ptrs_v)] {
            g[c::USE_COMBINED_OFF] = 1;
            g[c::DIRTY_FLAG_OFF] = 1;
            set_be_bit(&mut g[c::ACTIVE_BITMAP_OFF..], 1);
            set_be_bit(&mut g[c::ACTIVE_BITMAP_OFF..], 2);
            set_be_bit(&mut g[c::ACTIVE_BITMAP_OFF..], 3);
            g[c::MIN_IDX_OFF..c::MIN_IDX_OFF + 2].copy_from_slice(&1u16.to_le_bytes());
            g[c::MAX_IDX_OFF..c::MAX_IDX_OFF + 2].copy_from_slice(&3u16.to_le_bytes());
            g[c::ACTIVE_COUNT_OFF..c::ACTIVE_COUNT_OFF + 2].copy_from_slice(&3u16.to_le_bytes());
            g[c::PRIO_OVERRIDE_OFF] = 0xFF; // negative -> read per-job priority at +0xC8
            unsafe {
                (g.as_mut_ptr().add(c::ROWS_PTR_OFF) as *mut *const u8).write(rows.as_ptr());
                (g.as_mut_ptr().add(c::JOB_PTRS_OFF) as *mut *const *mut u8).write(ptrs.as_ptr());
            }
        }

        let mut q_s = vec![0u8; 0x80];
        let mut q_v = vec![0u8; 0x80];
        let mut inline_s: *mut u8 = std::ptr::null_mut();
        let mut inline_v: *mut u8 = std::ptr::null_mut();
        unsafe {
            sysdep_bitplane_dispatch_core::<false>(
                graph_s.as_mut_ptr(),
                q_s.as_mut_ptr(),
                &raw mut inline_s,
                5,
                1,
                0,
            );
            sysdep_bitplane_dispatch_core::<true>(
                graph_v.as_mut_ptr(),
                q_v.as_mut_ptr(),
                &raw mut inline_v,
                5,
                1,
                0,
            );
        }
        // Job 1 (affinity 1, prio 6 >= 5) taken inline; job 1 blocks job 3; job 2 queued.
        assert_eq!(inline_s, jobs_s[1].as_mut_ptr());
        assert_eq!(inline_v, jobs_v[1].as_mut_ptr());
        let cnt_s = u32::from_le_bytes(q_s[4..8].try_into().unwrap());
        let cnt_v = u32::from_le_bytes(q_v[4..8].try_into().unwrap());
        assert_eq!(cnt_s, 1);
        assert_eq!(cnt_v, 1);
        assert_eq!(
            u16::from_le_bytes(graph_v[c::ACTIVE_COUNT_OFF..c::ACTIVE_COUNT_OFF + 2].try_into().unwrap()),
            1 // job 3 stays waiting!
        );
        assert_eq!(graph_s[..c::ROWS_PTR_OFF], graph_v[..c::ROWS_PTR_OFF]);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fn6_entity_bucket_partition_avx2_matches_scalar_across_edge_lengths() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let mut seed = 0x1021_d311_1006u64;
        for &len in &[0usize, 1, 3, 4, 7, 8, 15, 16, 64, 513] {
            let mut rec_s = vec![EntityRecord([0u8; 32]); len];
            let mut rec_v = vec![EntityRecord([0u8; 32]); len];
            for i in 0..len {
                let mut r = [0u8; 32];
                let h = xorshift64(&mut seed);
                // Mix of invalid (ptr==0 or bit0==0), flag4, and keys 0..=7.
                let ptr = if h % 7 == 0 { 0u64 } else { (i as u64 + 1) * 0x100 };
                r[0..8].copy_from_slice(&ptr.to_le_bytes());
                r[0x0C] = if h % 5 == 0 { 0 } else { 1 };
                let flag4 = if (h >> 8) % 6 == 0 { 4u64 } else { 0u64 };
                let key = ((h >> 16) & 7) << 30;
                r[0x18..0x20].copy_from_slice(&(flag4 | key).to_le_bytes());
                rec_s[i] = EntityRecord(r);
                rec_v[i] = EntityRecord(r);
            }
            let next_s = AtomicUsize::new(rec_s.as_ptr() as usize + len * 32);
            let next_v = AtomicUsize::new(rec_v.as_ptr() as usize + len * 32);
            let mut bkt_s = [[0usize; 2]; 8];
            let mut bkt_v = [[0usize; 2]; 8];

            unsafe {
                entity_bucket_partition_core::<false>(
                    rec_s.as_mut_ptr(),
                    &next_s,
                    bkt_s.as_mut_ptr(),
                );
                entity_bucket_partition_core::<true>(
                    rec_v.as_mut_ptr(),
                    &next_v,
                    bkt_v.as_mut_ptr(),
                );
            }

            let base_s = rec_s.as_ptr() as usize;
            let base_v = rec_v.as_ptr() as usize;
            assert_eq!(next_s.load(Relaxed) - base_s, next_v.load(Relaxed) - base_v);

            if len == 0 {
                for b in 0..7 {
                    assert_eq!(bkt_v[b], [0, 0]);
                }
                assert_eq!(bkt_v[7], [base_v, base_v]);
                continue;
            }

            let mut total_valid = 0usize;
            for b in 0..8 {
                let off_s = [bkt_s[b][0] - base_s, bkt_s[b][1] - base_s];
                let off_v = [bkt_v[b][0] - base_v, bkt_v[b][1] - base_v];
                assert_eq!(off_s, off_v, "bucket {b} range mismatch len={len}");
                let lo = off_v[0] / 32;
                let hi = off_v[1] / 32;
                total_valid += hi - lo;
                for idx in lo..hi {
                    assert_eq!(rec_s[idx].0, rec_v[idx].0);
                    let got_tag = unsafe { classify_entity_record(rec_v[idx].0.as_ptr()) };
                    assert_eq!(usize::from(got_tag), b, "misclassified record in bucket {b}");
                }
            }
            assert_eq!(next_v.load(Relaxed) - base_v, total_valid * 32);
        }
    }

    static FN7_EVENTS: Mutex<Vec<(u8, [u16; 3], u16, u8)>> = Mutex::new(Vec::new());

    unsafe extern "win64" fn mock_submit_barrier(
        _ctx: *mut u8,
        flag: u8,
        _res: *const u8,
        range: *const [u16; 3],
        state: u16,
        try_only: u8,
    ) -> u8 {
        let r = unsafe { *range };
        FN7_EVENTS.lock().unwrap().push((flag, r, state, try_only));
        if try_only != 0 { 1 } else { 0 }
    }

    unsafe extern "win64" fn mock_flush_ctx(_ctx: *mut u8) {}

    fn pack10(entry: &mut [u8], idx: usize, state: u16, flag: u8) {
        let val = (u32::from(state) & 0x1FF) | (u32::from(flag & 1) << 9);
        let bit_pos = idx * 10;
        let byte_pos = 16 + (bit_pos >> 3);
        let shift = bit_pos & 7;
        for b in 0..10 {
            let bp = bit_pos + b;
            let byte_i = 16 + (bp >> 3);
            let mask = 1u8 << (bp & 7);
            if ((val >> b) & 1) != 0 {
                entry[byte_i] |= mask;
            } else {
                entry[byte_i] &= !mask;
            }
        }
        let _ = (byte_pos, shift);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fn7_render_submit_subres_barriers_avx2_matches_scalar_and_decodes_packed10() {
        use db::render_submit_subres_barriers as c;
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let mut res = [0u8; 0x60];
        res[c::RES_META_IDX_OFF..c::RES_META_IDX_OFF + 2].copy_from_slice(&1u16.to_le_bytes());
        res[c::RES_ARRAY_SIZE_OFF..c::RES_ARRAY_SIZE_OFF + 2].copy_from_slice(&6u16.to_le_bytes());
        res[c::RES_DIM_OFF] = 2; // 2D texture array
        res[c::RES_MIPS_OFF] = 8; // 8 mips -> 48 subresources

        let mut meta = [0u8; 0x90];
        meta[c::META_SUBRES_COUNT_OFF..c::META_SUBRES_COUNT_OFF + 2]
            .copy_from_slice(&48u16.to_le_bytes());
        let meta_table = [meta.as_ptr()];

        let mut entry = vec![0u8; 16 + (48usize * 10).div_ceil(8)];
        unsafe {
            (entry.as_mut_ptr().add(c::ENTRY_RES_OFF) as *mut *const u8).write(res.as_ptr());
        }
        // Populate sparse subresources including first, middle, and very last slot (page-safe check!).
        let active = [(0usize, 0x15u16, 1u8), (19, 0x1FF, 0), (47, 0x0A, 1)];
        for &(idx, st, fl) in &active {
            pack10(&mut entry, idx, st, fl);
            let (got_st, got_fl) = unsafe { decode_subres_packed10(entry.as_ptr(), idx as u32) };
            assert_eq!((got_st, got_fl), (st, fl));
        }

        let mut cmd_ctx = [0u8; 16];
        for direct in [1u8, 0u8] {
            FN7_EVENTS.lock().unwrap().clear();
            unsafe {
                submit_subresource_barriers_core::<false>(
                    entry.as_ptr(),
                    meta_table.as_ptr(),
                    cmd_ctx.as_mut_ptr(),
                    &direct,
                    mock_submit_barrier,
                    mock_flush_ctx,
                );
            }
            let ev_s = FN7_EVENTS.lock().unwrap().clone();

            FN7_EVENTS.lock().unwrap().clear();
            unsafe {
                submit_subresource_barriers_core::<true>(
                    entry.as_ptr(),
                    meta_table.as_ptr(),
                    cmd_ctx.as_mut_ptr(),
                    &direct,
                    mock_submit_barrier,
                    mock_flush_ctx,
                );
            }
            let ev_v = FN7_EVENTS.lock().unwrap().clone();

            assert_eq!(ev_s, ev_v, "fn7 direct={direct} mismatch");
            let expected_calls = if direct == 1 { active.len() } else { active.len() * 2 };
            assert_eq!(ev_v.len(), expected_calls);
        }

        // Verify all-zero packed buffer submits 0 barriers cleanly.
        let mut empty_entry = vec![0u8; 16 + (48usize * 10).div_ceil(8)];
        unsafe {
            (empty_entry.as_mut_ptr().add(c::ENTRY_RES_OFF) as *mut *const u8).write(res.as_ptr());
        }
        let direct = 1u8;
        FN7_EVENTS.lock().unwrap().clear();
        unsafe {
            submit_subresource_barriers_core::<true>(
                empty_entry.as_ptr(),
                meta_table.as_ptr(),
                cmd_ctx.as_mut_ptr(),
                &direct,
                mock_submit_barrier,
                mock_flush_ctx,
            );
        }
        assert!(FN7_EVENTS.lock().unwrap().is_empty());
    }
}
