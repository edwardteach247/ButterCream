//! `NS4-4C` Guest RAGE top-hotspot clean-room recompilations and in-place
//! copy-on-write patches (`game_scarlett_master.exe` `1.0.2.1`, zero new
//! `LARP_*` env flags, zero `larp-shader` edits):
//!
//! 1. `CRIT_SECTION_LOCK` (`+0x4B40`, 201 B — #1 hottest Guest function):
//!    43-byte **in-place** TTAS + inline `pause` patch at `+0x4B8A..0x4BB5`
//!    (zero cross-module detour, avoids Wave A's L1i/iTLB regression, leaves
//!    `.pdata` 12-byte prolog and `tls.rs` `0x4B52` thunk window untouched).
//!    Fails closed unless all 201 stock bytes match via `same_code` (which also
//!    cleanly defers if `LARP_RECOMP_COLD_LOCKS=1` already detoured `+0x4B40`).
//! 2. `MATH_BestAxisSelect` (`+0x04DA_09D0`, 715 B pure leaf — `0` calls,
//!    `0` globals, `0` atomics): clean-room 8-wide AVX2+FMA SoA implementation
//!    (runtime-dispatched with scalar fallback) eliminating per-matrix 3x3
//!    transpose, hoisting `dir`/`count`/`mats` with full alias fallback, and
//!    preserving bit-exact `vminps`, negative-component tie-break, `vrsqrtps`+NR,
//!    and `vrcpps`+NR semantics.
//! 3. `STREAM_TestResidencyBit` (`+0x04E5_1F40`, 115 B read-only twin of
//!    `vic_MarkStreamingBit`): **in-place** rewrite preserving the exact
//!    5-byte `.pdata` prolog (`push rsi; sub rsp, 0x20`) and single epilog,
//!    inlining `mov rax, [streaming_mgr]` (removes `call 0x4D9EDA0`), and
//!    replacing `mov 1; shlx; and; test; setne` with `xor eax, eax; bt; setc`.
//!
//! Note: `#9` (`+0x0538_3290..0x0538_3BA0`, 2,320 B OBB/AABB merge) is
//! intentionally deferred rather than force-detoured cross-module without
//! full cold-path disassembly and live `A-B-A-B` profiling.
//!
//! Reuses existing `LARP_RECOMP=0`, `LARP_RECOMP_SYNC=0` (`#1`, `#19`), and
//! `LARP_RECOMP_SPATIAL=0` (`#4`) bisect switches.

use std::cell::Cell;
use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{Relaxed, Release},
};

use larp_titledb::rvadb::{ns4_4c as db, resolve_rva};

use super::RecompStatus;

// ---------------------------------------------------------------------------
// Stage 0 hit counters & first-hit log (batched-256 TLS flush on hot path).
// ---------------------------------------------------------------------------

const HOT_COUNTER_BATCH: u32 = 256;

#[repr(C, align(64))]
struct Ns44cAtomics {
    best_axis_hits: AtomicU64,
    crit_section_lock_patched: AtomicU64,
    streaming_bit_test_patched: AtomicU64,
}

static HIT_ATOMICS: Ns44cAtomics = Ns44cAtomics {
    best_axis_hits: AtomicU64::new(0),
    crit_section_lock_patched: AtomicU64::new(0),
    streaming_bit_test_patched: AtomicU64::new(0),
};

static BEST_AXIS_LOGGED: AtomicBool = AtomicBool::new(false);

thread_local! {
    static LOCAL_BEST_AXIS_SEEN: Cell<bool> = const { Cell::new(false) };
    static LOCAL_BEST_AXIS_PENDING: Cell<u32> = const { Cell::new(0) };
}

#[cold]
fn log_first_best_axis_hit(mode: u32, avx2: bool) {
    if !BEST_AXIS_LOGGED.swap(true, Relaxed) {
        tracing::info!(
            mode,
            avx2,
            "ns4_4c [MATH_BestAxisSelect]: Stage-0 first hit confirmed"
        );
    }
}

#[inline(always)]
fn bump_best_axis_hit(mode: u32, avx2: bool) {
    LOCAL_BEST_AXIS_SEEN.with(|seen| {
        if !seen.get() {
            seen.set(true);
            HIT_ATOMICS.best_axis_hits.fetch_add(1, Relaxed);
            log_first_best_axis_hit(mode, avx2);
        } else {
            LOCAL_BEST_AXIS_PENDING.with(|pending| {
                let next = pending.get().wrapping_add(1);
                if next >= HOT_COUNTER_BATCH {
                    pending.set(0);
                    HIT_ATOMICS
                        .best_axis_hits
                        .fetch_add(u64::from(next), Relaxed);
                } else {
                    pending.set(next);
                }
            });
        }
    });
}

/// Stage-0 snapshot for `NS4-4C` patches and detours.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Ns44cStats {
    pub best_axis_hits: u64,
    pub crit_section_lock_patched: bool,
    pub streaming_bit_test_patched: bool,
}

/// Returns current Stage-0 counters for `NS4-4C`.
#[inline]
pub fn stats() -> Ns44cStats {
    Ns44cStats {
        best_axis_hits: HIT_ATOMICS.best_axis_hits.load(Relaxed),
        crit_section_lock_patched: HIT_ATOMICS.crit_section_lock_patched.load(Relaxed) != 0,
        streaming_bit_test_patched: HIT_ATOMICS.streaming_bit_test_patched.load(Relaxed) != 0,
    }
}

// ---------------------------------------------------------------------------
// 2. `MATH_BestAxisSelect` (`+0x04DA_09D0`, 715 B pure leaf)
// ---------------------------------------------------------------------------

/// Retail `[r8]` matrix-array descriptor passed to `MATH_BestAxisSelect`.
#[repr(C)]
pub struct MatrixList {
    pub _unk0: u32,
    pub count: i32,
    pub mats: *const [[f32; 4]; 3],
}

/// Matches x86 `vminps(a, b)` semantics bit-for-bit: returns `b` when `!(a < b)`
/// (including NaN and `(-0.0, +0.0)` tie cases).
#[inline(always)]
fn min_ps_scalar(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

/// Exact match to retail `vcmpneqps(x, 0.0) & (x | 1.0)` sign-bit selection:
/// returns `1.0` when `x` is non-zero (unordered, so `-NaN` counts) and negative.
#[inline(always)]
fn lane_neg_flag(x: f32) -> f32 {
    let bits = x.to_bits();
    if (bits & 0x7FFF_FFFF) != 0 && (bits & db::best_axis_select::SIGN_MASK_BITS) != 0 {
        1.0
    } else {
        0.0
    }
}

#[inline(always)]
unsafe fn out_aliases_inputs(
    out: *mut [f32; 4],
    dir: *const [f32; 4],
    list: *const MatrixList,
    count: i32,
) -> bool {
    let out_addr = out as usize;
    let out_end = out_addr.saturating_add(16);
    let dir_addr = dir as usize;
    let list_addr = list as usize;
    if (out_addr < dir_addr.saturating_add(16) && dir_addr < out_end)
        || (out_addr < list_addr.saturating_add(16) && list_addr < out_end)
    {
        return true;
    }
    if count <= 0 {
        return false;
    }
    let mats_addr = unsafe { (*list).mats } as usize;
    (count as usize)
        .checked_mul(48)
        .and_then(|n| mats_addr.checked_add(n))
        .is_some_and(|mats_end| out_addr < mats_end && mats_addr < out_end)
}

#[inline(always)]
fn dot_mat3x3_fma(mat: &[[f32; 4]; 3], d: [f32; 4]) -> [f32; 4] {
    let vx = d[2].mul_add(mat[0][2], d[1].mul_add(mat[0][1], d[0] * mat[0][0]));
    let vy = d[2].mul_add(mat[1][2], d[1].mul_add(mat[1][1], d[0] * mat[1][0]));
    let vz = d[2].mul_add(mat[2][2], d[1].mul_add(mat[2][1], d[0] * mat[2][0]));
    [vx, vy, vz, 0.0]
}

/// Alias-safe scalar implementation of `MATH_BestAxisSelect` (also used as the
/// non-AVX2/FMA fallback).
unsafe fn best_axis_select_scalar_impl(
    mode: u32,
    dir: *const [f32; 4],
    list: *const MatrixList,
    out: *mut [f32; 4],
) -> i32 {
    unsafe { out.write_unaligned([0.0, 0.0, 0.0, 0.0]) };
    let mut best_idx = -1i32;

    if (mode & !2) == 0 {
        let mut count = unsafe { (*list).count };
        if count <= 0 {
            return -1;
        }
        let mut best_min = f32::from_bits(db::best_axis_select::NEG_FLT_MAX_BITS);
        let mut best_neg = f32::from_bits(db::best_axis_select::THREE_BITS);
        let mut d = unsafe { dir.read_unaligned() };
        let mut i = 0isize;
        let mut ret_i = 0i32;
        while i < count as isize {
            let mats = unsafe { (*list).mats };
            let mat = unsafe { mats.offset(i).read_unaligned() };
            let v = dot_mat3x3_fma(&mat, d);
            let m = min_ps_scalar(min_ps_scalar(v[0], v[1]), v[2]);
            if best_min < m {
                let neg = (lane_neg_flag(v[0]) + lane_neg_flag(v[1])) + lane_neg_flag(v[2]);
                if neg <= best_neg {
                    unsafe { out.write_unaligned(v) };
                    best_idx = ret_i;
                    best_min = m;
                    best_neg = neg;
                    d = unsafe { dir.read_unaligned() };
                    count = unsafe { (*list).count };
                }
            }
            i += 1;
            ret_i = ret_i.wrapping_add(3);
        }
        best_idx
    } else if mode == 1 {
        let mut count = unsafe { (*list).count };
        if count <= 0 {
            return -1;
        }
        let flt_min = f32::from_bits(db::best_axis_select::FLT_MIN_BITS);
        let eps = f32::from_bits(db::best_axis_select::EPS_1E6_BITS);
        let mut d = unsafe { dir.read_unaligned() };
        let mut i = 0isize;
        let mut ret_i = 0i32;
        while i < count as isize {
            let mats = unsafe { (*list).mats };
            let mat = unsafe { mats.offset(i).read_unaligned() };
            let v = dot_mat3x3_fma(&mat, d);
            let len_sq = (v[0] * v[0] + v[1] * v[1]) + v[2] * v[2];
            let len = if flt_min <= len_sq { len_sq.sqrt() } else { 0.0 };
            let vn = if len != 0.0 {
                let inv = 1.0 / len;
                [inv * v[0], inv * v[1], inv * v[2], 0.0]
            } else {
                [0.0, 0.0, 0.0, 0.0]
            };
            if eps < vn[0] && eps < vn[1] && eps < vn[2] {
                unsafe { out.write_unaligned(vn) };
                best_idx = ret_i;
                d = unsafe { dir.read_unaligned() };
                count = unsafe { (*list).count };
            }
            i += 1;
            ret_i = ret_i.wrapping_add(3);
        }
        best_idx
    } else {
        -1
    }
}

/// Loads 8 row-major matrices starting at `mats` (`12 f32` stride per matrix)
/// and transposes row `row_floats` (`0`, `4`, or `8`) into SoA `(col_x, col_y, col_z)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn load_8_row_soa(
    mats: *const f32,
    row_floats: usize,
) -> (
    std::arch::x86_64::__m256,
    std::arch::x86_64::__m256,
    std::arch::x86_64::__m256,
) {
    use std::arch::x86_64::{
        _mm_loadu_ps, _mm256_set_m128, _mm256_shuffle_ps, _mm256_unpackhi_ps, _mm256_unpacklo_ps,
    };
    let q0 = unsafe {
        _mm256_set_m128(
            _mm_loadu_ps(mats.add(4 * 12 + row_floats)),
            _mm_loadu_ps(mats.add(row_floats)),
        )
    };
    let q1 = unsafe {
        _mm256_set_m128(
            _mm_loadu_ps(mats.add(5 * 12 + row_floats)),
            _mm_loadu_ps(mats.add(12 + row_floats)),
        )
    };
    let q2 = unsafe {
        _mm256_set_m128(
            _mm_loadu_ps(mats.add(6 * 12 + row_floats)),
            _mm_loadu_ps(mats.add(2 * 12 + row_floats)),
        )
    };
    let q3 = unsafe {
        _mm256_set_m128(
            _mm_loadu_ps(mats.add(7 * 12 + row_floats)),
            _mm_loadu_ps(mats.add(3 * 12 + row_floats)),
        )
    };
    let t0 = _mm256_unpacklo_ps(q0, q1);
    let t1 = _mm256_unpackhi_ps(q0, q1);
    let t2 = _mm256_unpacklo_ps(q2, q3);
    let t3 = _mm256_unpackhi_ps(q2, q3);
    let cx = _mm256_shuffle_ps(t0, t2, 0x44);
    let cy = _mm256_shuffle_ps(t0, t2, 0xEE);
    let cz = _mm256_shuffle_ps(t1, t3, 0x44);
    (cx, cy, cz)
}

/// Bit-exact single-matrix SSE/FMA tail matching retail `0x4DA09D0` operand order.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn eval_one_mat_avx(
    mat: *const f32,
    dx: std::arch::x86_64::__m128,
    dy: std::arch::x86_64::__m128,
    dz: std::arch::x86_64::__m128,
) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::{
        _mm_fmadd_ps, _mm_loadu_ps, _mm_mul_ps, _mm_setzero_ps, _mm_unpackhi_ps, _mm_unpacklo_ps,
    };
    let r0 = unsafe { _mm_loadu_ps(mat) };
    let r1 = unsafe { _mm_loadu_ps(mat.add(4)) };
    let r2 = unsafe { _mm_loadu_ps(mat.add(8)) };
    let zero = _mm_setzero_ps();
    let t02_lo = _mm_unpacklo_ps(r0, r2);
    let t1z_lo = _mm_unpacklo_ps(r1, zero);
    let t02_hi = _mm_unpackhi_ps(r0, r2);
    let t1z_hi = _mm_unpackhi_ps(r1, zero);
    let col0 = _mm_unpacklo_ps(t02_lo, t1z_lo);
    let col1 = _mm_unpackhi_ps(t02_lo, t1z_lo);
    let col2 = _mm_unpacklo_ps(t02_hi, t1z_hi);
    let acc = _mm_mul_ps(dx, col0);
    let acc = _mm_fmadd_ps(dy, col1, acc);
    _mm_fmadd_ps(dz, col2, acc)
}

/// Bit-exact clean-room 8-wide AVX2+FMA implementation of `MATH_BestAxisSelect`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn best_axis_select_avx2_impl(
    mode: u32,
    dir: *const [f32; 4],
    list: *const MatrixList,
    out: *mut [f32; 4],
) -> i32 {
    use std::arch::x86_64::{
        _CMP_LE_OS, _CMP_LT_OS, _CMP_NEQ_UQ, _mm_and_ps, _mm_blend_ps, _mm_blendv_ps, _mm_cmp_ps,
        _mm_cvtss_f32, _mm_fmadd_ps, _mm_fmsub_ps, _mm_fnmadd_ps, _mm_hadd_ps, _mm_loadu_ps,
        _mm_min_ps, _mm_movemask_ps, _mm_mul_ps, _mm_or_ps, _mm_rcp_ps, _mm_rsqrt_ps, _mm_set1_ps,
        _mm_setzero_ps, _mm_shuffle_ps, _mm_storeu_ps, _mm_xor_ps, _mm256_add_ps, _mm256_and_ps,
        _mm256_cmp_ps, _mm256_fmadd_ps, _mm256_fmsub_ps, _mm256_fnmadd_ps, _mm256_min_ps,
        _mm256_movemask_ps, _mm256_mul_ps, _mm256_rcp_ps, _mm256_rsqrt_ps, _mm256_set1_ps,
        _mm256_storeu_ps, _mm256_xor_ps,
    };

    unsafe { _mm_storeu_ps(out.cast::<f32>(), _mm_setzero_ps()) };
    let is_mode02 = (mode & !2) == 0;
    if !is_mode02 && mode != 1 {
        return -1;
    }
    let count = unsafe { (*list).count };
    if count <= 0 {
        return -1;
    }
    if unsafe { out_aliases_inputs(out, dir, list, count) } {
        return unsafe { best_axis_select_scalar_alias_avx(mode, dir, list, out) };
    }

    let n = count as usize;
    let mats = unsafe { (*list).mats }.cast::<f32>();
    let d_vec = unsafe { _mm_loadu_ps(dir.cast::<f32>()) };
    let dx1 = _mm_shuffle_ps(d_vec, d_vec, 0x00);
    let dy1 = _mm_shuffle_ps(d_vec, d_vec, 0x55);
    let dz1 = _mm_shuffle_ps(d_vec, d_vec, 0xAA);
    let dx8 = _mm256_set1_ps(_mm_cvtss_f32(dx1));
    let dy8 = _mm256_set1_ps(_mm_cvtss_f32(dy1));
    let dz8 = _mm256_set1_ps(_mm_cvtss_f32(dz1));

    let mut best_idx = -1i32;

    if is_mode02 {
        let mut best_min = f32::from_bits(db::best_axis_select::NEG_FLT_MAX_BITS);
        let mut best_neg = f32::from_bits(db::best_axis_select::THREE_BITS);
        let mut best_out = [0.0f32; 4];
        let mut best_min_v8 = _mm256_set1_ps(best_min);
        let mut i = 0usize;

        while i + 8 <= n {
            let base_p = unsafe { mats.add(i * 12) };
            let (r0x, r0y, r0z) = unsafe { load_8_row_soa(base_p, 0) };
            let (r1x, r1y, r1z) = unsafe { load_8_row_soa(base_p, 4) };
            let (r2x, r2y, r2z) = unsafe { load_8_row_soa(base_p, 8) };

            let vx = _mm256_fmadd_ps(dz8, r0z, _mm256_fmadd_ps(dy8, r0y, _mm256_mul_ps(dx8, r0x)));
            let vy = _mm256_fmadd_ps(dz8, r1z, _mm256_fmadd_ps(dy8, r1y, _mm256_mul_ps(dx8, r1x)));
            let vz = _mm256_fmadd_ps(dz8, r2z, _mm256_fmadd_ps(dy8, r2y, _mm256_mul_ps(dx8, r2x)));

            let min_xyz = _mm256_min_ps(_mm256_min_ps(vx, vy), vz);
            let mut mask = _mm256_movemask_ps(_mm256_cmp_ps(best_min_v8, min_xyz, _CMP_LT_OS)) as u32;
            if mask != 0 {
                let mut vx_a = [0.0f32; 8];
                let mut vy_a = [0.0f32; 8];
                let mut vz_a = [0.0f32; 8];
                let mut mn_a = [0.0f32; 8];
                unsafe {
                    _mm256_storeu_ps(vx_a.as_mut_ptr(), vx);
                    _mm256_storeu_ps(vy_a.as_mut_ptr(), vy);
                    _mm256_storeu_ps(vz_a.as_mut_ptr(), vz);
                    _mm256_storeu_ps(mn_a.as_mut_ptr(), min_xyz);
                }
                while mask != 0 {
                    let k = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let m = mn_a[k];
                    if best_min < m {
                        let v = [vx_a[k], vy_a[k], vz_a[k], 0.0];
                        let neg = (lane_neg_flag(v[0]) + lane_neg_flag(v[1])) + lane_neg_flag(v[2]);
                        if neg <= best_neg {
                            best_out = v;
                            best_idx = (i + k).wrapping_mul(3) as i32;
                            best_min = m;
                            best_neg = neg;
                            best_min_v8 = _mm256_set1_ps(best_min);
                        }
                    }
                }
            }
            i += 8;
        }

        let one1 = _mm_set1_ps(f32::from_bits(db::best_axis_select::ONE_BITS));
        let zero1 = _mm_setzero_ps();
        let mut best_min1 = _mm_set1_ps(best_min);
        let mut best_neg1 = _mm_set1_ps(best_neg);
        while i < n {
            let v = unsafe { eval_one_mat_avx(mats.add(i * 12), dx1, dy1, dz1) };
            let vx1 = _mm_shuffle_ps(v, v, 0x00);
            let vy1 = _mm_shuffle_ps(v, v, 0x55);
            let vz1 = _mm_shuffle_ps(v, v, 0xAA);
            let m1 = _mm_min_ps(_mm_min_ps(vx1, vy1), vz1);
            if (_mm_movemask_ps(_mm_cmp_ps(best_min1, m1, _CMP_LT_OS)) & 1) != 0 {
                let neq = _mm_cmp_ps(v, zero1, _CMP_NEQ_UQ);
                let flagged = _mm_and_ps(neq, _mm_or_ps(v, one1));
                let ones = _mm_blendv_ps(zero1, one1, flagged);
                let sum = _mm_hadd_ps(ones, ones);
                let neg1 = _mm_hadd_ps(sum, sum);
                if (_mm_movemask_ps(_mm_cmp_ps(neg1, best_neg1, _CMP_LE_OS)) & 1) != 0 {
                    unsafe { _mm_storeu_ps(best_out.as_mut_ptr(), v) };
                    best_idx = i.wrapping_mul(3) as i32;
                    best_min1 = m1;
                    best_neg1 = neg1;
                }
            }
            i += 1;
        }
        if best_idx != -1 {
            unsafe { out.write_unaligned(best_out) };
        }
        best_idx
    } else {
        // mode == 1: normalize v via vrsqrtps+NR and vrcpps+NR, return LAST index where all xyz > eps.
        let neg_half8 = _mm256_set1_ps(f32::from_bits(db::best_axis_select::NEG_HALF_BITS));
        let flt_min8 = _mm256_set1_ps(f32::from_bits(db::best_axis_select::FLT_MIN_BITS));
        let sign_mask8 = _mm256_set1_ps(f32::from_bits(db::best_axis_select::SIGN_MASK_BITS));
        let one8 = _mm256_set1_ps(f32::from_bits(db::best_axis_select::ONE_BITS));
        let eps8 = _mm256_set1_ps(f32::from_bits(db::best_axis_select::EPS_1E6_BITS));
        let mut best_out = [0.0f32; 4];
        let mut i = 0usize;

        while i + 8 <= n {
            let base_p = unsafe { mats.add(i * 12) };
            let (r0x, r0y, r0z) = unsafe { load_8_row_soa(base_p, 0) };
            let (r1x, r1y, r1z) = unsafe { load_8_row_soa(base_p, 4) };
            let (r2x, r2y, r2z) = unsafe { load_8_row_soa(base_p, 8) };

            let vx = _mm256_fmadd_ps(dz8, r0z, _mm256_fmadd_ps(dy8, r0y, _mm256_mul_ps(dx8, r0x)));
            let vy = _mm256_fmadd_ps(dz8, r1z, _mm256_fmadd_ps(dy8, r1y, _mm256_mul_ps(dx8, r1x)));
            let vz = _mm256_fmadd_ps(dz8, r2z, _mm256_fmadd_ps(dy8, r2y, _mm256_mul_ps(dx8, r2x)));

            let x2 = _mm256_mul_ps(vx, vx);
            let y2 = _mm256_mul_ps(vy, vy);
            let z2 = _mm256_mul_ps(vz, vz);
            let len_sq = _mm256_add_ps(_mm256_add_ps(x2, y2), z2);

            let rs = _mm256_rsqrt_ps(len_sq);
            let t_rs = _mm256_mul_ps(_mm256_mul_ps(rs, rs), len_sq);
            let t_rs = _mm256_fmsub_ps(t_rs, neg_half8, neg_half8);
            let rs = _mm256_fmadd_ps(t_rs, rs, rs);
            let len = _mm256_mul_ps(rs, len_sq);
            let ge_min = _mm256_cmp_ps(flt_min8, len_sq, _CMP_LE_OS);
            let len = _mm256_and_ps(len, ge_min);

            let rcp = _mm256_rcp_ps(len);
            let neg_len = _mm256_xor_ps(len, sign_mask8);
            let t_rcp = _mm256_fmsub_ps(rcp, len, one8);
            let nz = _mm256_cmp_ps(neg_len, len, _CMP_NEQ_UQ);
            let rcp = _mm256_fnmadd_ps(t_rcp, rcp, rcp);

            let vnx = _mm256_and_ps(_mm256_mul_ps(rcp, vx), nz);
            let vny = _mm256_and_ps(_mm256_mul_ps(rcp, vy), nz);
            let vnz = _mm256_and_ps(_mm256_mul_ps(rcp, vz), nz);

            let pass = _mm256_and_ps(
                _mm256_and_ps(
                    _mm256_cmp_ps(eps8, vnx, _CMP_LT_OS),
                    _mm256_cmp_ps(eps8, vny, _CMP_LT_OS),
                ),
                _mm256_cmp_ps(eps8, vnz, _CMP_LT_OS),
            );
            let mask = _mm256_movemask_ps(pass) as u32;
            if mask != 0 {
                let k = (31 - mask.leading_zeros()) as usize;
                let mut vnx_a = [0.0f32; 8];
                let mut vny_a = [0.0f32; 8];
                let mut vnz_a = [0.0f32; 8];
                unsafe {
                    _mm256_storeu_ps(vnx_a.as_mut_ptr(), vnx);
                    _mm256_storeu_ps(vny_a.as_mut_ptr(), vny);
                    _mm256_storeu_ps(vnz_a.as_mut_ptr(), vnz);
                }
                best_out = [vnx_a[k], vny_a[k], vnz_a[k], 0.0];
                best_idx = (i + k).wrapping_mul(3) as i32;
            }
            i += 8;
        }

        let neg_half1 = _mm_set1_ps(f32::from_bits(db::best_axis_select::NEG_HALF_BITS));
        let flt_min1 = _mm_set1_ps(f32::from_bits(db::best_axis_select::FLT_MIN_BITS));
        let sign_mask1 = _mm_set1_ps(f32::from_bits(db::best_axis_select::SIGN_MASK_BITS));
        let one1 = _mm_set1_ps(f32::from_bits(db::best_axis_select::ONE_BITS));
        let eps1 = _mm_set1_ps(f32::from_bits(db::best_axis_select::EPS_1E6_BITS));
        let zero1 = _mm_setzero_ps();
        while i < n {
            let v = unsafe { eval_one_mat_avx(mats.add(i * 12), dx1, dy1, dz1) };
            let sq = _mm_blend_ps(_mm_mul_ps(v, v), zero1, 0x8);
            let sum = _mm_hadd_ps(sq, sq);
            let len_sq = _mm_hadd_ps(sum, sum);
            let rs = _mm_rsqrt_ps(len_sq);
            let t_rs = _mm_mul_ps(_mm_mul_ps(rs, rs), len_sq);
            let t_rs = _mm_fmsub_ps(t_rs, neg_half1, neg_half1);
            let rs = _mm_fmadd_ps(t_rs, rs, rs);
            let len = _mm_mul_ps(rs, len_sq);
            let len = _mm_and_ps(len, _mm_cmp_ps(flt_min1, len_sq, _CMP_LE_OS));
            let rcp = _mm_rcp_ps(len);
            let neg_len = _mm_xor_ps(len, sign_mask1);
            let t_rcp = _mm_fmsub_ps(rcp, len, one1);
            let nz = _mm_cmp_ps(neg_len, len, _CMP_NEQ_UQ);
            let rcp = _mm_fnmadd_ps(t_rcp, rcp, rcp);
            let vn = _mm_and_ps(_mm_mul_ps(rcp, v), nz);
            let mask = _mm_movemask_ps(_mm_cmp_ps(eps1, vn, _CMP_LT_OS));
            if (mask & 7) == 7 {
                unsafe { _mm_storeu_ps(best_out.as_mut_ptr(), vn) };
                best_idx = i.wrapping_mul(3) as i32;
            }
            i += 1;
        }
        if best_idx != -1 {
            unsafe { out.write_unaligned(best_out) };
        }
        best_idx
    }
}

/// Exact 1:1 SSE/FMA instruction-for-instruction fallback when `out` aliases
/// `dir`, `list`, or `mats` (also serves as the golden differential test oracle).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn best_axis_select_scalar_alias_avx(
    mode: u32,
    dir: *const [f32; 4],
    list: *const MatrixList,
    out: *mut [f32; 4],
) -> i32 {
    use std::arch::x86_64::{
        _CMP_LE_OS, _CMP_LT_OS, _CMP_NEQ_UQ, _mm_and_ps, _mm_blend_ps, _mm_blendv_ps, _mm_cmp_ps,
        _mm_fmadd_ps, _mm_fmsub_ps, _mm_fnmadd_ps, _mm_hadd_ps, _mm_loadu_ps, _mm_min_ps,
        _mm_movemask_ps, _mm_mul_ps, _mm_or_ps, _mm_rcp_ps, _mm_rsqrt_ps, _mm_set1_ps,
        _mm_setzero_ps, _mm_shuffle_ps, _mm_storeu_ps, _mm_xor_ps,
    };

    let zero = _mm_setzero_ps();
    unsafe { _mm_storeu_ps(out.cast::<f32>(), zero) };
    let mut best_idx = -1i32;

    if (mode & !2) == 0 {
        let mut count = unsafe { (*list).count };
        if count <= 0 {
            return -1;
        }
        let mut d = unsafe { _mm_loadu_ps(dir.cast::<f32>()) };
        let mut best_min = _mm_set1_ps(f32::from_bits(db::best_axis_select::NEG_FLT_MAX_BITS));
        let mut best_neg = _mm_set1_ps(f32::from_bits(db::best_axis_select::THREE_BITS));
        let one = _mm_set1_ps(f32::from_bits(db::best_axis_select::ONE_BITS));
        let mut i = 0isize;
        let mut ret_i = 0i32;
        while i < count as isize {
            let mats = unsafe { (*list).mats }.cast::<f32>();
            let dx = _mm_shuffle_ps(d, d, 0x00);
            let dy = _mm_shuffle_ps(d, d, 0x55);
            let dz = _mm_shuffle_ps(d, d, 0xAA);
            let v = unsafe { eval_one_mat_avx(mats.offset(i * 12), dx, dy, dz) };
            let vx = _mm_shuffle_ps(v, v, 0x00);
            let vy = _mm_shuffle_ps(v, v, 0x55);
            let vz = _mm_shuffle_ps(v, v, 0xAA);
            let m = _mm_min_ps(_mm_min_ps(vx, vy), vz);
            if (_mm_movemask_ps(_mm_cmp_ps(best_min, m, _CMP_LT_OS)) & 1) != 0 {
                let neq = _mm_cmp_ps(v, zero, _CMP_NEQ_UQ);
                let flagged = _mm_and_ps(neq, _mm_or_ps(v, one));
                let ones = _mm_blendv_ps(zero, one, flagged);
                let sum = _mm_hadd_ps(ones, ones);
                let neg = _mm_hadd_ps(sum, sum);
                if (_mm_movemask_ps(_mm_cmp_ps(neg, best_neg, _CMP_LE_OS)) & 1) != 0 {
                    unsafe { _mm_storeu_ps(out.cast::<f32>(), v) };
                    best_idx = ret_i;
                    best_min = m;
                    best_neg = neg;
                    d = unsafe { _mm_loadu_ps(dir.cast::<f32>()) };
                    count = unsafe { (*list).count };
                }
            }
            i += 1;
            ret_i = ret_i.wrapping_add(3);
        }
        best_idx
    } else if mode == 1 {
        let mut count = unsafe { (*list).count };
        if count <= 0 {
            return -1;
        }
        let mut d = unsafe { _mm_loadu_ps(dir.cast::<f32>()) };
        let neg_half = _mm_set1_ps(f32::from_bits(db::best_axis_select::NEG_HALF_BITS));
        let flt_min = _mm_set1_ps(f32::from_bits(db::best_axis_select::FLT_MIN_BITS));
        let sign_mask = _mm_set1_ps(f32::from_bits(db::best_axis_select::SIGN_MASK_BITS));
        let one = _mm_set1_ps(f32::from_bits(db::best_axis_select::ONE_BITS));
        let eps = _mm_set1_ps(f32::from_bits(db::best_axis_select::EPS_1E6_BITS));
        let mut i = 0isize;
        let mut ret_i = 0i32;
        while i < count as isize {
            let mats = unsafe { (*list).mats }.cast::<f32>();
            let dx = _mm_shuffle_ps(d, d, 0x00);
            let dy = _mm_shuffle_ps(d, d, 0x55);
            let dz = _mm_shuffle_ps(d, d, 0xAA);
            let v = unsafe { eval_one_mat_avx(mats.offset(i * 12), dx, dy, dz) };
            let sq = _mm_blend_ps(_mm_mul_ps(v, v), zero, 0x8);
            let sum = _mm_hadd_ps(sq, sq);
            let len_sq = _mm_hadd_ps(sum, sum);
            let rs = _mm_rsqrt_ps(len_sq);
            let t_rs = _mm_mul_ps(_mm_mul_ps(rs, rs), len_sq);
            let t_rs = _mm_fmsub_ps(t_rs, neg_half, neg_half);
            let rs = _mm_fmadd_ps(t_rs, rs, rs);
            let len = _mm_mul_ps(rs, len_sq);
            let len = _mm_and_ps(len, _mm_cmp_ps(flt_min, len_sq, _CMP_LE_OS));
            let rcp = _mm_rcp_ps(len);
            let neg_len = _mm_xor_ps(len, sign_mask);
            let t_rcp = _mm_fmsub_ps(rcp, len, one);
            let nz = _mm_cmp_ps(neg_len, len, _CMP_NEQ_UQ);
            let rcp = _mm_fnmadd_ps(t_rcp, rcp, rcp);
            let vn = _mm_and_ps(_mm_mul_ps(rcp, v), nz);
            let mask = _mm_movemask_ps(_mm_cmp_ps(eps, vn, _CMP_LT_OS));
            if (mask & 7) == 7 {
                unsafe { _mm_storeu_ps(out.cast::<f32>(), vn) };
                best_idx = ret_i;
                d = unsafe { _mm_loadu_ps(dir.cast::<f32>()) };
                count = unsafe { (*list).count };
            }
            i += 1;
            ret_i = ret_i.wrapping_add(3);
        }
        best_idx
    } else {
        -1
    }
}

/// Win64 detour entry (AVX2+FMA fast path) for `MATH_BestAxisSelect` (`+0x04DA_09D0`).
#[cfg(target_arch = "x86_64")]
pub unsafe extern "win64" fn recomp_best_axis_select_avx2(
    mode: u32,
    dir: *const [f32; 4],
    list: *const MatrixList,
    out: *mut [f32; 4],
) -> i32 {
    bump_best_axis_hit(mode, true);
    unsafe { best_axis_select_avx2_impl(mode, dir, list, out) }
}

/// Win64 detour entry (scalar fallback) for `MATH_BestAxisSelect` (`+0x04DA_09D0`).
pub unsafe extern "win64" fn recomp_best_axis_select_scalar(
    mode: u32,
    dir: *const [f32; 4],
    list: *const MatrixList,
    out: *mut [f32; 4],
) -> i32 {
    bump_best_axis_hit(mode, false);
    unsafe { best_axis_select_scalar_impl(mode, dir, list, out) }
}

// ---------------------------------------------------------------------------
// Installers (in-place patches #1 & #19 + detour #4)
// ---------------------------------------------------------------------------

/// Installs `#1` (`0x4B8A` in-place TTAS + inline `pause` patch).
/// Verifies all 201 bytes of `0x4B40..0x4C09` via `same_code` (tolerating
/// `LARP_TLS_DIRECT=1` and VIper thunks at `0x4B52..0x4B5B`) and leaves
/// `0x4B40..0x4B89` completely untouched.
#[cfg(windows)]
unsafe fn install_crit_section_lock_patch(base: usize, size: usize) -> RecompStatus {
    use db::crit_section_lock as c;
    if base == 0 || c::RVA.checked_add(c::BODY_LEN).is_none_or(|end| end > size) {
        return RecompStatus::Failed("CRIT_SECTION_LOCK extends past mapped image");
    }
    let fn_addr = resolve_rva(base, c::RVA);
    let live = unsafe { std::slice::from_raw_parts(fn_addr as *const u8, c::BODY_LEN) };
    if !super::same_code(live, c::STOCK_BODY) {
        return RecompStatus::Differs;
    }
    let patch_addr = resolve_rva(base, c::PATCH_RVA);
    match unsafe { larp_loader::patch(patch_addr, c::STOCK_PATCH, c::NEW_PATCH) } {
        Ok(()) => {
            HIT_ATOMICS.crit_section_lock_patched.store(1, Release);
            tracing::info!(
                rva = format_args!("{:#x}", c::RVA),
                patch_rva = format_args!("{:#x}", c::PATCH_RVA),
                len = c::PATCH_LEN,
                "ns4_4c [#1 CRIT_SECTION_LOCK]: verified 201B stock body OK (0x4b52 TLS untouched); in-place TTAS + inline pause active"
            );
            RecompStatus::Done
        }
        Err(err) => {
            tracing::warn!(%err, "ns4_4c [#1 CRIT_SECTION_LOCK]: in-place patch failed");
            RecompStatus::Failed("larp_loader::patch failed on CRIT_SECTION_LOCK")
        }
    }
}

/// Installs `#19` (`0x4E51F40` in-place inline streaming-mgr + `bt/setc`).
/// Preserves the exact 5-byte `.pdata` prolog (`push rsi; sub rsp, 0x20`) and
/// single epilog, eliminating `call 0x4D9EDA0`.
#[cfg(windows)]
unsafe fn install_streaming_bit_test_patch(base: usize, size: usize) -> RecompStatus {
    use db::streaming_bit_test as c;
    if base == 0 || c::RVA.checked_add(c::BODY_LEN).is_none_or(|end| end > size) {
        return RecompStatus::Failed("STREAM_TestResidencyBit extends past mapped image");
    }
    let fn_addr = resolve_rva(base, c::RVA);
    match unsafe { larp_loader::patch(fn_addr, c::STOCK_BODY, c::NEW_BODY) } {
        Ok(()) => {
            HIT_ATOMICS.streaming_bit_test_patched.store(1, Release);
            tracing::info!(
                rva = format_args!("{:#x}", c::RVA),
                len = c::BODY_LEN,
                "ns4_4c [#19 STREAM_TestResidencyBit]: verified 115B stock body OK (.pdata 5B prolog preserved); in-place inline mgr + bt/setc active"
            );
            RecompStatus::Done
        }
        Err(err) => {
            tracing::warn!(%err, "ns4_4c [#19 STREAM_TestResidencyBit]: body differs or patch failed");
            RecompStatus::Differs
        }
    }
}

/// Installs `#4` (`MATH_BestAxisSelect`, `+0x04DA_09D0`) with BOLT-safe prologue check.
#[cfg(windows)]
unsafe fn install_best_axis_detour(
    base: usize,
    size: usize,
    pool: &mut super::DetourPool,
) -> RecompStatus {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::PAGE_EXECUTE_READWRITE;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let spec = &db::best_axis_select::SPEC;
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
    } else if let Some(dest) =
        unsafe { larp_titledb::TitleDb::follow_bolt_trampoline(base, size, at, needed) }
    {
        let relocated = unsafe { std::slice::from_raw_parts(dest as *const u8, needed) };
        if larp_titledb::verify_prologue_bytes(spec.name, relocated, spec.prologue_mask, None).is_ok() {
            Some(dest)
        } else {
            return RecompStatus::Differs;
        }
    } else {
        return RecompStatus::Differs;
    };

    #[cfg(target_arch = "x86_64")]
    let has_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2_fma = false;

    let replacement = {
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma {
            recomp_best_axis_select_avx2 as *const () as usize
        } else {
            recomp_best_axis_select_scalar as *const () as usize
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            recomp_best_axis_select_scalar as *const () as usize
        }
    };

    let Some(stub_addr) = pool.emit_tail_jump(replacement) else {
        return RecompStatus::Failed("no room in detour pool");
    };
    let Some(jump_at) = super::rel32_jump(at, stub_addr) else {
        return RecompStatus::Failed("detour stub out of rel32 reach");
    };

    let write_jump = |dst: usize, bytes: &[u8; 5]| -> Result<(), &'static str> {
        let mut old = 0u32;
        if !unsafe { larp_loader::protect_for_patch(dst, bytes.len(), PAGE_EXECUTE_READWRITE, &mut old) } {
            return Err("VirtualProtect RWX failed");
        }
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst as *mut u8, bytes.len());
            larp_loader::restore_after_patch(dst, bytes.len(), old);
            FlushInstructionCache(GetCurrentProcess(), dst as *const _, bytes.len());
        }
        Ok(())
    };

    if let Some(dest) = bolt_dest {
        let Some(jump_dest) = super::rel32_jump(dest, stub_addr) else {
            return RecompStatus::Failed("BOLT .texthot target out of rel32 reach");
        };
        if let Err(why) = write_jump(dest, &jump_dest) {
            return RecompStatus::Failed(why);
        }
    }
    match write_jump(at, &jump_at) {
        Ok(()) => {
            tracing::info!(
                func = spec.name,
                rva = format_args!("{:#x}", spec.rva),
                avx2_fma = has_avx2_fma,
                "ns4_4c [#4 MATH_BestAxisSelect]: verified 24B prologue OK; clean-room detour active"
            );
            RecompStatus::Done
        }
        Err(why) => RecompStatus::Failed(why),
    }
}

/// Applies all enabled `NS4-4C` lifts inside `larp_recomp::apply_asked` (after
/// `sync::apply` and before `pool.seal()`).
///
/// Reuses existing `cfg.sync` (gates `#1`, `#19`) and `cfg.spatial` (gates `#4`)
/// so zero new `LARP_*` env flags are introduced.
///
/// # Safety
/// Caller guarantees `[base, base + size)` is mapped readable retail `1.0.2.1`
/// image memory and no guest thread is executing yet.
#[cfg(windows)]
pub(crate) unsafe fn apply(
    base: usize,
    size: usize,
    pool: &mut super::DetourPool,
    enable_sync: bool,
    enable_spatial: bool,
) -> usize {
    let mut installed = 0usize;
    if enable_sync {
        if unsafe { install_crit_section_lock_patch(base, size) } == RecompStatus::Done {
            installed += 1;
        }
        if unsafe { install_streaming_bit_test_patch(base, size) } == RecompStatus::Done {
            installed += 1;
        }
    }
    if enable_spatial
        && unsafe { install_best_axis_detour(base, size, pool) } == RecompStatus::Done
    {
        installed += 1;
    }
    installed
}

// ---------------------------------------------------------------------------
// Differential & Machine-Code Execution Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn xorshift64(s: &mut u64) -> u64 {
        let mut x = *s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *s = x;
        x
    }

    fn rand_f32(s: &mut u64, scale: f32) -> f32 {
        let u = (xorshift64(s) >> 40) as u32;
        ((u as f32) * (2.0 / 16_777_216.0) - 1.0) * scale
    }

    #[test]
    fn matrix_list_layout_matches_retail_offsets() {
        assert_eq!(std::mem::offset_of!(MatrixList, count), 4);
        assert_eq!(std::mem::offset_of!(MatrixList, mats), 8);
        assert_eq!(std::mem::size_of::<MatrixList>(), 16);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn best_axis_select_avx2_bit_exact_against_reference_oracle() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            return;
        }

        let mut seed = 0x1021_4DA0_09D0_4C01u64;
        for &count in &[0i32, -1, -5, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 64, 129] {
            let n = count.max(0) as usize;
            let mut mats = vec![[[0.0f32; 4]; 3]; n];
            for (idx, m) in mats.iter_mut().enumerate() {
                for r in 0..3 {
                    for c in 0..4 {
                        m[r][c] = rand_f32(&mut seed, 4.0);
                    }
                }
                // Inject edge cases: degenerate zero, negative, tiny subnormal, NaN, Inf, -0.0.
                match idx % 17 {
                    0 => *m = [[0.0; 4]; 3],
                    3 => *m = [[-0.0; 4]; 3],
                    5 => {
                        m[0][0] = 1e-22;
                        m[1][1] = 1e-22;
                        m[2][2] = 1e-22;
                    }
                    7 => {
                        m[0] = [1.0, 0.0, 0.0, 99.0];
                        m[1] = [0.0, 1.0, 0.0, -99.0];
                        m[2] = [0.0, 0.0, 1.0, f32::NAN];
                    }
                    11 => {
                        m[0][0] = f32::NAN;
                    }
                    13 => {
                        m[0][0] = -f32::NAN;
                        m[1][1] = 2.0;
                        m[2][2] = 2.0;
                    }
                    15 => {
                        m[0][0] = f32::INFINITY;
                    }
                    _ => {}
                }
            }
            // Also inject deliberate positive tie-breaks matching mode 0/2 and mode 1.
            if n >= 10 {
                mats[2] = [
                    [0.5, 0.0, 0.0, 0.0],
                    [0.0, 0.5, 0.0, 0.0],
                    [0.0, 0.0, 0.5, 0.0],
                ];
                mats[9] = [
                    [0.5, 0.0, 0.0, 0.0],
                    [0.0, 0.5, 0.0, 0.0],
                    [0.0, 0.0, 0.5, 0.0],
                ];
            }
            let list = MatrixList {
                _unk0: 0,
                count,
                mats: mats.as_ptr(),
            };
            let dirs: [[f32; 4]; 5] = [
                [0.577_350_26, 0.577_350_26, 0.577_350_26, 0.0],
                [1.0, 0.5, 0.25, 123.0],
                [-1.0, -2.0, 3.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [1e-6, 1e-6, 1e-6, 0.0],
            ];
            for &mode in &[0u32, 1, 2, 3, 0xFF] {
                for dir in &dirs {
                    let mut out_ref = [f32::from_bits(0xDEAD_BEEF); 4];
                    let mut out_opt = [f32::from_bits(0xDEAD_BEEF); 4];
                    let idx_ref = unsafe {
                        best_axis_select_scalar_alias_avx(mode, dir, &list, &mut out_ref)
                    };
                    let idx_opt = unsafe {
                        best_axis_select_avx2_impl(mode, dir, &list, &mut out_opt)
                    };
                    assert_eq!(
                        idx_opt, idx_ref,
                        "idx mismatch mode={mode} count={count} dir={dir:?}"
                    );
                    for lane in 0..4 {
                        assert_eq!(
                            out_opt[lane].to_bits(),
                            out_ref[lane].to_bits(),
                            "lane {lane} mismatch mode={mode} count={count} dir={dir:?}: opt={} ref={}",
                            out_opt[lane],
                            out_ref[lane]
                        );
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn best_axis_select_handles_out_aliasing_dir() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            return;
        }
        let mats = [
            [[2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0]],
            [[3.0, 0.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0], [0.0, 0.0, 3.0, 0.0]],
        ];
        let list = MatrixList {
            _unk0: 0,
            count: mats.len() as i32,
            mats: mats.as_ptr(),
        };
        for &mode in &[0u32, 1, 2] {
            let mut dir_ref = [0.5f32, 0.5, 0.5, 0.0];
            let mut dir_opt = dir_ref;
            let idx_ref = unsafe {
                best_axis_select_scalar_alias_avx(mode, &dir_ref, &list, &mut dir_ref)
            };
            let idx_opt = unsafe {
                best_axis_select_avx2_impl(mode, &dir_opt, &list, &mut dir_opt)
            };
            assert_eq!(idx_opt, idx_ref);
            for lane in 0..4 {
                assert_eq!(dir_opt[lane].to_bits(), dir_ref[lane].to_bits());
            }
        }
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn crit_section_lock_patch_preserves_spin_and_fallthrough_semantics() {
        use db::crit_section_lock as c;
        use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
            VirtualFree,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        // Harness ABI: fn(lock_ptr: *mut u64, spin_count: u32, entry_rbx: u64, tid_shift: u64) -> u64
        // Returns (exit_kind << 62) | (remaining_ebp << 32) | (final_rbx_lo)
        // Sets rsi=rcx, ebp=edx, rbx=r8, r15=r9; runs PATCH (43B); jumps to won (0x4BDF) or fallthrough (0x4BB5).
        let mut harness = Vec::<u8>::new();
        // push rbx; push rbp; push rsi; push r14; push r15
        harness.extend([0x53, 0x55, 0x56, 0x41, 0x56, 0x41, 0x57]);
        // mov rsi, rcx; mov ebp, edx; mov rbx, r8; mov r15, r9
        harness.extend([0x48, 0x89, 0xCE, 0x89, 0xD5, 0x4C, 0x89, 0xC3, 0x4D, 0x89, 0xCF]);
        let patch_off = harness.len();
        harness.extend_from_slice(c::NEW_PATCH);
        // Fallthrough target (0x4BB5): check r14 == UNLOCKED, return rbx
        // mov rax, rbx; jmp epilog
        let fallthrough_off = harness.len();
        assert_eq!(fallthrough_off - patch_off, c::PATCH_LEN);
        harness.extend([0x48, 0x89, 0xD8, 0xEB, 0x2F]); // placeholder patched below
        let ft_jmp_pos = harness.len() - 1;
        // Pad up to 0x4BDF equivalent (patch_off + 0x55 = patch_off + 85)
        let won_off = patch_off + (0x4BDF - c::PATCH_RVA);
        harness.resize(won_off, 0xCC);
        // Won target (0x4BDF): mov rax, 1; or rax, (r14 != UNLOCKED ? 2 : 0)
        harness.extend([0xB8, 0x01, 0x00, 0x00, 0x00]);
        let epilog_off = harness.len();
        harness.extend([0x41, 0x5F, 0x41, 0x5E, 0x5E, 0x5D, 0x5B, 0xC3]);
        harness[ft_jmp_pos] = (epilog_off - (ft_jmp_pos + 1)) as u8;

        type HarnessFn = unsafe extern "win64" fn(*mut u64, u32, u64, u64) -> u64;
        unsafe {
            let page = VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
            .cast::<u8>();
            assert!(!page.is_null());
            std::ptr::copy_nonoverlapping(harness.as_ptr(), page, harness.len());
            FlushInstructionCache(GetCurrentProcess(), page.cast(), harness.len());
            let f: HarnessFn = std::mem::transmute(page);

            let unlocked = 0xFFFF_FFFF_0000_0000u64;
            let owner = (7u64 << 32) | 1;
            let other = (9u64 << 32) | 1;

            // 1. Uncontended with spin=10 -> acquires lock and jumps to won (returns 1).
            let mut lock = unlocked;
            assert_eq!(f(&mut lock, 10, unlocked, owner), 1);
            assert_eq!(lock, owner);

            // 2. spin=0 -> skips loop, returns entry_rbx unchanged, lock untouched.
            let mut lock2 = unlocked;
            assert_eq!(f(&mut lock2, 0, 0x1234_5678_9ABC_DEF0, owner), 0x1234_5678_9ABC_DEF0);
            assert_eq!(lock2, unlocked);

            // 3. Contended for all 4 spins -> falls through with freshest [rsi] == other.
            let mut lock3 = other;
            assert_eq!(f(&mut lock3, 4, unlocked, owner), other);
            assert_eq!(lock3, other);

            assert_ne!(VirtualFree(page.cast(), 0, MEM_RELEASE), 0);
        }
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn streaming_bit_test_new_body_matches_stock_logic() {
        use db::streaming_bit_test as c;
        use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
            VirtualFree,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        // Replace `mov rax, [rip+disp32]` (bytes 5..12) with `mov rax, rdx` (48 89 D0) + nop4
        // so we can execute the exact patched bit-hash/bt/setc/sentinel body against mock tables!
        let mut code = *c::NEW_BODY;
        code[5..12].copy_from_slice(&[0x48, 0x89, 0xD0, 0x0F, 0x1F, 0x40, 0x00]);

        const NUM_BUCKETS: usize = 503;
        const BUCKET_STRIDE: usize = 160; // 5 * 32
        let mut mgr = vec![0u8; NUM_BUCKETS * BUCKET_STRIDE + 0x7690];
        let mut words = vec![vec![0u32; 4096]; NUM_BUCKETS];
        for b in 0..NUM_BUCKETS {
            let p = words[b].as_ptr() as usize;
            mgr[b * BUCKET_STRIDE + 0x68..b * BUCKET_STRIDE + 0x70]
                .copy_from_slice(&p.to_le_bytes());
        }
        let mut sentinel_obj = vec![0u8; 0x10_4950];
        let sent_ptr = sentinel_obj.as_ptr() as usize;

        // Set a few deterministic bits.
        let mut expected_set = Vec::new();
        for handle in [0u32, 1, 31, 32, 502, 503, 12345, 0x1000_0042] {
            let h = handle & 0x0FFF_FFFF;
            let prod = u64::from(h).wrapping_mul(0x1049_49CD);
            let word = (prod >> 42) as usize;
            let bit = (prod >> 37) as u32;
            let bucket = h.wrapping_sub(bit.wrapping_mul(0x1F7)) as usize;
            words[bucket][word] |= 1u32 << (bit & 31);
            expected_set.push(handle);
        }

        type TestFn = unsafe extern "win64" fn(u32, *const u8) -> u64;
        unsafe {
            let page = VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
            .cast::<u8>();
            assert!(!page.is_null());
            std::ptr::copy_nonoverlapping(code.as_ptr(), page, code.len());
            FlushInstructionCache(GetCurrentProcess(), page.cast(), code.len());
            let f: TestFn = std::mem::transmute(page);

            for &h in &expected_set {
                assert_eq!(f(h, mgr.as_ptr()), 1, "handle {h:#x} should be set");
            }
            for &h in &[2u32, 3, 30, 33, 501, 504, 12346] {
                assert_eq!(f(h, mgr.as_ptr()), 0, "handle {h:#x} should be clear");
            }
            // Write sentinel pointer after normal-handle checks (`0x7688` overlaps bucket 189+0x68 in mock array).
            mgr[0x7688..0x7690].copy_from_slice(&sent_ptr.to_le_bytes());
            // Sentinel path (0x0FFF_FFFF and masked 0xFFFF_FFFF).
            assert_eq!(f(0x0FFF_FFFF, mgr.as_ptr()), 0);
            assert_eq!(f(0xFFFF_FFFF, mgr.as_ptr()), 0);
            sentinel_obj[0x10_4948..0x10_494C].copy_from_slice(&0x4000u32.to_le_bytes());
            assert_eq!(f(0x0FFF_FFFF, mgr.as_ptr()), 1);
            assert_eq!(f(0xFFFF_FFFF, mgr.as_ptr()), 1);

            assert_ne!(VirtualFree(page.cast(), 0, MEM_RELEASE), 0);
        }
    }
}
