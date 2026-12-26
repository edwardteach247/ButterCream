//! Clean-room Rust surgical recompilation of hot spatial culling kernels
//! (`game_scarlett_master.exe` 1.0.2.1):
//!
//! - `vic_SpatialRadiusCullAvx2` (`+0x54c03e0`, 71 insns — #18 hottest self
//!   across the entire title binary): SoA 3D radius cull emitting indices and
//!   squared distances for entities with `dist_sq <= r_sq[i]` and `i < count`.
//!
//! Improvements over the title's AVX2 loop:
//! 1. Hoists all 4 SoA base pointers (`xs`, `ys`, `zs`, `r_sq`) out of the
//!    inner loop (the title reloads all 4 pointers from `[r9 + 0x08..0x20]` on
//!    every 8-entity iteration).
//! 2. Uses full 512-bit AVX-512 (`avx512f`) on Zen 5 / AVX-512 hosts to process
//!    16 entities per iteration with native hardware `_mm512_mask_compressstoreu_*`
//!    (zero 8 KiB permutation LUT loads, zero `VPERMPS`, zero stores on culled
//!    chunks).
//! 3. On AVX2+FMA hosts (and for an odd trailing chunk), skips output writes
//!    completely when the 8-lane match mask is zero and scatters only active
//!    lanes via `trailing_zeros()`.

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use super::{FunctionTarget, RecompStatus};

use larp_titledb::rvadb::recomp::spatial as rvadb;

/// Image RVA of `vic_SpatialRadiusCullAvx2` (`RVA 0x054C_03E0`).
pub const SPATIAL_RADIUS_CULL_RVA: usize = rvadb::SPATIAL_RADIUS_CULL_RVA;
/// Image RVA of `CULL_AdvanceSpatialGridIterator` (`RVA 0x04EA_A760`).
pub const ADVANCE_SPATIAL_GRID_ITER_RVA: usize = rvadb::ADVANCE_SPATIAL_GRID_ITER_RVA;

use rvadb::{BITSET_VTABLE_FN_A_RVA, BITSET_VTABLE_FN_B_RVA};

static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);

/// Verified 24-byte prologue of `vic_SpatialRadiusCullAvx2` (`RVA 0x054C_03E0..0x054C_03F8`).
pub(crate) const SPATIAL_RADIUS_CULL_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x48, 0x83, 0xec, 0x48, 0xc5, 0x78, 0x29, 0x4c, 0x24, 0x30,
    0xc5, 0x78, 0x29, 0x44, 0x24, 0x20, 0xc5, 0xf8, 0x29, 0x7c, 0x24, 0x10,
];

pub(crate) const ADVANCE_SPATIAL_GRID_ITER_PROLOGUE: &[u8] = &[
    0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xc8,
    0x48, 0x8d, 0x35, 0xcd,
];

/// Title SoA spatial grid descriptor passed in `r9`.
#[repr(C)]
pub struct SpatialGrid {
    pub count: i32,
    pub _pad: u32,
    pub xs: *const f32,
    pub ys: *const f32,
    pub zs: *const f32,
    pub r_sq: *const f32,
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
#[allow(clippy::incompatible_msrv)]
unsafe fn emit_cull_hits_avx512(
    out_indices: *mut u32,
    out_dist_sq: *mut f32,
    out_pos: &mut u32,
    elem_off_base: i32,
    lane_iota: std::arch::x86_64::__m512i,
    d2: std::arch::x86_64::__m512,
    mask: u16,
) {
    use std::arch::x86_64::{
        _mm512_add_epi32, _mm512_mask_storeu_epi32, _mm512_mask_storeu_ps,
        _mm512_maskz_compress_epi32, _mm512_maskz_compress_ps, _mm512_set1_epi32,
    };
    let n = mask.count_ones();
    let store_mask = ((1u32 << n) - 1) as u16;
    let v_idx = _mm512_add_epi32(_mm512_set1_epi32(elem_off_base), lane_iota);
    let comp_idx = _mm512_maskz_compress_epi32(mask, v_idx);
    let comp_d2 = _mm512_maskz_compress_ps(mask, d2);
    let pos = *out_pos as usize;
    unsafe {
        _mm512_mask_storeu_epi32(out_indices.add(pos).cast(), store_mask, comp_idx);
        _mm512_mask_storeu_ps(out_dist_sq.add(pos), store_mask, comp_d2);
    }
    *out_pos = out_pos.wrapping_add(n);
}

/// Evaluates `len` elements (`1..=16 - sh`) lying inside a single 64-byte cache
/// line at lanes `sh..sh + len` using strictly 64-byte-aligned masked loads
/// (`vmovaps zmm{k}{z}`), avoiding any 64B split-line loads or lane shifts.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
#[allow(clippy::incompatible_msrv, clippy::too_many_arguments)]
unsafe fn cull_masked_line_avx512(
    out_indices: *mut u32,
    out_dist_sq: *mut f32,
    out_pos: &mut u32,
    ax: *const f32,
    ay: *const f32,
    az: *const f32,
    ar: *const f32,
    sh: usize,
    len: usize,
    elem_off: usize,
    cx: std::arch::x86_64::__m512,
    cy: std::arch::x86_64::__m512,
    cz: std::arch::x86_64::__m512,
    lane_iota: std::arch::x86_64::__m512i,
) {
    use std::arch::x86_64::{
        _CMP_LE_OQ, _mm512_fmadd_ps, _mm512_mask_cmp_ps_mask, _mm512_maskz_load_ps, _mm512_mul_ps,
        _mm512_sub_ps,
    };
    debug_assert!(len >= 1 && sh + len <= 16);
    debug_assert_eq!((ax as usize | ay as usize | az as usize | ar as usize) & 63, 0);
    let active_mask = (((1u32 << len) - 1) << sh) as u16;
    let vx = unsafe { _mm512_maskz_load_ps(active_mask, ax) };
    let vy = unsafe { _mm512_maskz_load_ps(active_mask, ay) };
    let vz = unsafe { _mm512_maskz_load_ps(active_mask, az) };
    let vr = unsafe { _mm512_maskz_load_ps(active_mask, ar) };
    let dx = _mm512_sub_ps(vx, cx);
    let dy = _mm512_sub_ps(vy, cy);
    let dz = _mm512_sub_ps(vz, cz);
    let d2 = _mm512_fmadd_ps(dz, dz, _mm512_fmadd_ps(dy, dy, _mm512_mul_ps(dx, dx)));
    let mask = _mm512_mask_cmp_ps_mask::<_CMP_LE_OQ>(active_mask, d2, vr);
    if mask != 0 {
        unsafe {
            emit_cull_hits_avx512(
                out_indices,
                out_dist_sq,
                out_pos,
                elem_off.wrapping_sub(sh) as i32,
                lane_iota,
                d2,
                mask,
            );
        }
    }
}

/// 32-byte-aligned AVX2+FMA path for mismatched mod-64 SoA phases (e.g. `xs` at
/// `64k + 0`, `ys` at `64k + 32`). Kept `#[inline(never)]` without `avx512f` so
/// LLVM cannot coalesce two 32-byte aligned loads back into a 64B-splitting ZMM load.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn spatial_radius_cull_avx2_aligned32(
    out_indices: *mut u32,
    out_dist_sq: *mut f32,
    mut out_pos: u32,
    xs: *const f32,
    ys: *const f32,
    zs: *const f32,
    r_sq_ptr: *const f32,
    mut elem_off: usize,
    limit: usize,
    center: [f32; 3],
) -> u32 {
    use std::arch::x86_64::{
        _CMP_LE_OQ, _MM_HINT_T0, _mm_prefetch, _mm256_cmp_ps, _mm256_fmadd_ps, _mm256_load_ps,
        _mm256_movemask_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps, _mm256_sub_ps,
    };

    const PREFETCH_ELEMS: usize = 96; // 6 cache lines (384 B) ahead per SoA stream.
    let cx = _mm256_set1_ps(center[0]);
    let cy = _mm256_set1_ps(center[1]);
    let cz = _mm256_set1_ps(center[2]);

    while elem_off + 16 <= limit {
        if elem_off + PREFETCH_ELEMS < limit {
            let pf = elem_off + PREFETCH_ELEMS;
            unsafe {
                _mm_prefetch(xs.add(pf).cast(), _MM_HINT_T0);
                _mm_prefetch(ys.add(pf).cast(), _MM_HINT_T0);
                _mm_prefetch(zs.add(pf).cast(), _MM_HINT_T0);
                _mm_prefetch(r_sq_ptr.add(pf).cast(), _MM_HINT_T0);
            }
        }
        let vx0 = unsafe { _mm256_load_ps(xs.add(elem_off)) };
        let vy0 = unsafe { _mm256_load_ps(ys.add(elem_off)) };
        let vz0 = unsafe { _mm256_load_ps(zs.add(elem_off)) };
        let vr0 = unsafe { _mm256_load_ps(r_sq_ptr.add(elem_off)) };

        let vx1 = unsafe { _mm256_load_ps(xs.add(elem_off + 8)) };
        let vy1 = unsafe { _mm256_load_ps(ys.add(elem_off + 8)) };
        let vz1 = unsafe { _mm256_load_ps(zs.add(elem_off + 8)) };
        let vr1 = unsafe { _mm256_load_ps(r_sq_ptr.add(elem_off + 8)) };

        let dx0 = _mm256_sub_ps(vx0, cx);
        let dy0 = _mm256_sub_ps(vy0, cy);
        let dz0 = _mm256_sub_ps(vz0, cz);
        let d2_0 = _mm256_fmadd_ps(dz0, dz0, _mm256_fmadd_ps(dy0, dy0, _mm256_mul_ps(dx0, dx0)));
        let mask0 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OQ>(d2_0, vr0)) as u32;

        let dx1 = _mm256_sub_ps(vx1, cx);
        let dy1 = _mm256_sub_ps(vy1, cy);
        let dz1 = _mm256_sub_ps(vz1, cz);
        let d2_1 = _mm256_fmadd_ps(dz1, dz1, _mm256_fmadd_ps(dy1, dy1, _mm256_mul_ps(dx1, dx1)));
        let mask1 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OQ>(d2_1, vr1)) as u32;

        let mut combined = mask0 | (mask1 << 8);
        if combined != 0 {
            let mut d2_arr = [0.0f32; 16];
            unsafe {
                _mm256_storeu_ps(d2_arr.as_mut_ptr(), d2_0);
                _mm256_storeu_ps(d2_arr.as_mut_ptr().add(8), d2_1);
            }
            let base_idx = elem_off as u32;
            while combined != 0 {
                let lane = combined.trailing_zeros() as usize;
                combined &= combined - 1;
                unsafe {
                    *out_indices.add(out_pos as usize) = base_idx.wrapping_add(lane as u32);
                    *out_dist_sq.add(out_pos as usize) = *d2_arr.get_unchecked(lane);
                }
                out_pos = out_pos.wrapping_add(1);
            }
        }
        elem_off += 16;
    }

    if elem_off + 8 <= limit {
        let vx = unsafe { _mm256_load_ps(xs.add(elem_off)) };
        let vy = unsafe { _mm256_load_ps(ys.add(elem_off)) };
        let vz = unsafe { _mm256_load_ps(zs.add(elem_off)) };
        let vr = unsafe { _mm256_load_ps(r_sq_ptr.add(elem_off)) };
        let dx = _mm256_sub_ps(vx, cx);
        let dy = _mm256_sub_ps(vy, cy);
        let dz = _mm256_sub_ps(vz, cz);
        let d2 = _mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx)));
        let mut mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OQ>(d2, vr)) as u32;
        if mask != 0 {
            let mut d2_arr = [0.0f32; 8];
            unsafe { _mm256_storeu_ps(d2_arr.as_mut_ptr(), d2) };
            let base_idx = elem_off as u32;
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                unsafe {
                    *out_indices.add(out_pos as usize) = base_idx.wrapping_add(lane as u32);
                    *out_dist_sq.add(out_pos as usize) = *d2_arr.get_unchecked(lane);
                }
                out_pos = out_pos.wrapping_add(1);
            }
        }
        elem_off += 8;
    }

    while elem_off < limit {
        unsafe {
            let dx = *xs.add(elem_off) - center[0];
            let dy = *ys.add(elem_off) - center[1];
            let dz = *zs.add(elem_off) - center[2];
            let d2 = dz.mul_add(dz, dy.mul_add(dy, dx * dx));
            if d2 <= *r_sq_ptr.add(elem_off) {
                *out_indices.add(out_pos as usize) = elem_off as u32;
                *out_dist_sq.add(out_pos as usize) = d2;
                out_pos = out_pos.wrapping_add(1);
            }
        }
        elem_off += 1;
    }
    out_pos
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
#[allow(clippy::incompatible_msrv)]
unsafe fn load_realigned_tail_avx512(
    ps: *const f32,
    rem: usize,
    lane_iota: std::arch::x86_64::__m512i,
) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::{
        _mm512_add_epi32, _mm512_maskz_load_ps, _mm512_permutex2var_ps, _mm512_permutexvar_ps,
        _mm512_set1_epi32,
    };
    debug_assert!((1..16).contains(&rem));
    debug_assert_eq!(ps as usize & 3, 0);
    let sh = ((ps as usize) & 63) >> 2;
    let ap = ps.wrapping_sub(sh);
    if sh == 0 {
        return unsafe { _mm512_maskz_load_ps(((1u32 << rem) - 1) as u16, ap) };
    }
    let perm = _mm512_add_epi32(_mm512_set1_epi32(sh as i32), lane_iota);
    if sh + rem <= 16 {
        let m = (((1u32 << rem) - 1) << sh) as u16;
        let v0 = unsafe { _mm512_maskz_load_ps(m, ap) };
        _mm512_permutexvar_ps(perm, v0)
    } else {
        let m0 = 0xffffu16 << sh;
        let second = sh + rem - 16;
        let m1 = ((1u32 << second) - 1) as u16;
        let v0 = unsafe { _mm512_maskz_load_ps(m0, ap) };
        let v1 = unsafe { _mm512_maskz_load_ps(m1, ap.wrapping_add(16)) };
        _mm512_permutex2var_ps(v0, perm, v1)
    }
}

/// Strictly 64-byte-aligned sliding-window AVX-512F path for arbitrary 4-byte-aligned
/// mismatched SoA phases (e.g. 16B-aligned pools at distinct mod-64 offsets).
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx512f")]
#[allow(clippy::incompatible_msrv, clippy::too_many_arguments)]
unsafe fn spatial_radius_cull_avx512_realign(
    out_indices: *mut u32,
    out_dist_sq: *mut f32,
    mut out_pos: u32,
    xs: *const f32,
    ys: *const f32,
    zs: *const f32,
    r_sq_ptr: *const f32,
    mut elem_off: usize,
    limit: usize,
    center: [f32; 3],
) -> u32 {
    use std::arch::x86_64::{
        _CMP_LE_OQ, _MM_HINT_T0, _mm_prefetch, _mm512_add_epi32, _mm512_cmp_ps_mask,
        _mm512_fmadd_ps, _mm512_load_ps, _mm512_mask_cmp_ps_mask, _mm512_maskz_load_ps,
        _mm512_mul_ps, _mm512_permutex2var_ps, _mm512_set_epi32, _mm512_set1_epi32,
        _mm512_set1_ps, _mm512_sub_ps,
    };

    const PREFETCH_ELEMS: usize = 96; // 6 cache lines ahead per stream.
    let cx = _mm512_set1_ps(center[0]);
    let cy = _mm512_set1_ps(center[1]);
    let cz = _mm512_set1_ps(center[2]);
    let lane_iota = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);

    if elem_off + 16 <= limit {
        let px0 = unsafe { xs.add(elem_off) };
        let py0 = unsafe { ys.add(elem_off) };
        let pz0 = unsafe { zs.add(elem_off) };
        let pr0 = unsafe { r_sq_ptr.add(elem_off) };

        let sh_x = ((px0 as usize) & 63) >> 2;
        let sh_y = ((py0 as usize) & 63) >> 2;
        let sh_z = ((pz0 as usize) & 63) >> 2;
        let sh_r = ((pr0 as usize) & 63) >> 2;

        let mut ax = px0.wrapping_sub(sh_x);
        let mut ay = py0.wrapping_sub(sh_y);
        let mut az = pz0.wrapping_sub(sh_z);
        let mut ar = pr0.wrapping_sub(sh_r);

        let perm_x = _mm512_add_epi32(_mm512_set1_epi32(sh_x as i32), lane_iota);
        let perm_y = _mm512_add_epi32(_mm512_set1_epi32(sh_y as i32), lane_iota);
        let perm_z = _mm512_add_epi32(_mm512_set1_epi32(sh_z as i32), lane_iota);
        let perm_r = _mm512_add_epi32(_mm512_set1_epi32(sh_r as i32), lane_iota);

        let mut prev_x = unsafe { _mm512_maskz_load_ps(0xffffu16 << sh_x, ax) };
        let mut prev_y = unsafe { _mm512_maskz_load_ps(0xffffu16 << sh_y, ay) };
        let mut prev_z = unsafe { _mm512_maskz_load_ps(0xffffu16 << sh_z, az) };
        let mut prev_r = unsafe { _mm512_maskz_load_ps(0xffffu16 << sh_r, ar) };

        // While at least 32 elements remain, `ap.add(16)` is strictly in bounds for every `sh in 0..16`.
        while elem_off + 32 <= limit {
            if elem_off + PREFETCH_ELEMS < limit {
                _mm_prefetch(ax.wrapping_add(PREFETCH_ELEMS).cast(), _MM_HINT_T0);
                _mm_prefetch(ay.wrapping_add(PREFETCH_ELEMS).cast(), _MM_HINT_T0);
                _mm_prefetch(az.wrapping_add(PREFETCH_ELEMS).cast(), _MM_HINT_T0);
                _mm_prefetch(ar.wrapping_add(PREFETCH_ELEMS).cast(), _MM_HINT_T0);
            }
            ax = ax.wrapping_add(16);
            ay = ay.wrapping_add(16);
            az = az.wrapping_add(16);
            ar = ar.wrapping_add(16);
            let cur_x = unsafe { _mm512_load_ps(ax) };
            let cur_y = unsafe { _mm512_load_ps(ay) };
            let cur_z = unsafe { _mm512_load_ps(az) };
            let cur_r = unsafe { _mm512_load_ps(ar) };

            let vx = _mm512_permutex2var_ps(prev_x, perm_x, cur_x);
            let vy = _mm512_permutex2var_ps(prev_y, perm_y, cur_y);
            let vz = _mm512_permutex2var_ps(prev_z, perm_z, cur_z);
            let vr = _mm512_permutex2var_ps(prev_r, perm_r, cur_r);

            prev_x = cur_x;
            prev_y = cur_y;
            prev_z = cur_z;
            prev_r = cur_r;

            let dx = _mm512_sub_ps(vx, cx);
            let dy = _mm512_sub_ps(vy, cy);
            let dz = _mm512_sub_ps(vz, cz);
            let d2 = _mm512_fmadd_ps(dz, dz, _mm512_fmadd_ps(dy, dy, _mm512_mul_ps(dx, dx)));
            let mask = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(d2, vr);
            if mask != 0 {
                unsafe {
                    emit_cull_hits_avx512(out_indices, out_dist_sq, &mut out_pos, elem_off as i32, lane_iota, d2, mask);
                }
            }
            elem_off += 16;
        }

        // Final full 16-element vector (16 <= limit - elem_off < 32); mask the second line strictly to `sh` lanes.
        let vx = if sh_x == 0 {
            prev_x
        } else {
            let cur = unsafe { _mm512_maskz_load_ps(((1u32 << sh_x) - 1) as u16, ax.wrapping_add(16)) };
            _mm512_permutex2var_ps(prev_x, perm_x, cur)
        };
        let vy = if sh_y == 0 {
            prev_y
        } else {
            let cur = unsafe { _mm512_maskz_load_ps(((1u32 << sh_y) - 1) as u16, ay.wrapping_add(16)) };
            _mm512_permutex2var_ps(prev_y, perm_y, cur)
        };
        let vz = if sh_z == 0 {
            prev_z
        } else {
            let cur = unsafe { _mm512_maskz_load_ps(((1u32 << sh_z) - 1) as u16, az.wrapping_add(16)) };
            _mm512_permutex2var_ps(prev_z, perm_z, cur)
        };
        let vr = if sh_r == 0 {
            prev_r
        } else {
            let cur = unsafe { _mm512_maskz_load_ps(((1u32 << sh_r) - 1) as u16, ar.wrapping_add(16)) };
            _mm512_permutex2var_ps(prev_r, perm_r, cur)
        };
        let dx = _mm512_sub_ps(vx, cx);
        let dy = _mm512_sub_ps(vy, cy);
        let dz = _mm512_sub_ps(vz, cz);
        let d2 = _mm512_fmadd_ps(dz, dz, _mm512_fmadd_ps(dy, dy, _mm512_mul_ps(dx, dx)));
        let mask = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(d2, vr);
        if mask != 0 {
            unsafe {
                emit_cull_hits_avx512(out_indices, out_dist_sq, &mut out_pos, elem_off as i32, lane_iota, d2, mask);
            }
        }
        elem_off += 16;
    }

    let rem = limit - elem_off;
    if rem != 0 {
        let vx = unsafe { load_realigned_tail_avx512(xs.add(elem_off), rem, lane_iota) };
        let vy = unsafe { load_realigned_tail_avx512(ys.add(elem_off), rem, lane_iota) };
        let vz = unsafe { load_realigned_tail_avx512(zs.add(elem_off), rem, lane_iota) };
        let vr = unsafe { load_realigned_tail_avx512(r_sq_ptr.add(elem_off), rem, lane_iota) };
        let dx = _mm512_sub_ps(vx, cx);
        let dy = _mm512_sub_ps(vy, cy);
        let dz = _mm512_sub_ps(vz, cz);
        let d2 = _mm512_fmadd_ps(dz, dz, _mm512_fmadd_ps(dy, dy, _mm512_mul_ps(dx, dx)));
        let active = ((1u32 << rem) - 1) as u16;
        let mask = _mm512_mask_cmp_ps_mask::<_CMP_LE_OQ>(active, d2, vr);
        if mask != 0 {
            unsafe {
                emit_cull_hits_avx512(out_indices, out_dist_sq, &mut out_pos, elem_off as i32, lane_iota, d2, mask);
            }
        }
    }
    out_pos
}

/// Cold byte-unaligned fallback when any SoA pointer is not 4-byte aligned.
#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f")]
#[allow(clippy::incompatible_msrv, clippy::too_many_arguments)]
unsafe fn spatial_radius_cull_avx512_unaligned(
    out_indices: *mut u32,
    out_dist_sq: *mut f32,
    mut out_pos: u32,
    xs: *const f32,
    ys: *const f32,
    zs: *const f32,
    r_sq_ptr: *const f32,
    mut elem_off: usize,
    limit: usize,
    center: [f32; 3],
) -> u32 {
    use std::arch::x86_64::{
        _CMP_LE_OQ, _mm512_cmp_ps_mask, _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_mask_cmp_ps_mask,
        _mm512_maskz_loadu_ps, _mm512_mul_ps, _mm512_set_epi32, _mm512_set1_ps, _mm512_sub_ps,
    };
    let cx = _mm512_set1_ps(center[0]);
    let cy = _mm512_set1_ps(center[1]);
    let cz = _mm512_set1_ps(center[2]);
    let lane_iota = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);

    while elem_off + 16 <= limit {
        let vx = unsafe { _mm512_loadu_ps(xs.add(elem_off)) };
        let vy = unsafe { _mm512_loadu_ps(ys.add(elem_off)) };
        let vz = unsafe { _mm512_loadu_ps(zs.add(elem_off)) };
        let vr = unsafe { _mm512_loadu_ps(r_sq_ptr.add(elem_off)) };
        let dx = _mm512_sub_ps(vx, cx);
        let dy = _mm512_sub_ps(vy, cy);
        let dz = _mm512_sub_ps(vz, cz);
        let d2 = _mm512_fmadd_ps(dz, dz, _mm512_fmadd_ps(dy, dy, _mm512_mul_ps(dx, dx)));
        let mask = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(d2, vr);
        if mask != 0 {
            unsafe {
                emit_cull_hits_avx512(out_indices, out_dist_sq, &mut out_pos, elem_off as i32, lane_iota, d2, mask);
            }
        }
        elem_off += 16;
    }

    let rem = limit - elem_off;
    if rem != 0 {
        let active = ((1u32 << rem) - 1) as u16;
        let vx = unsafe { _mm512_maskz_loadu_ps(active, xs.add(elem_off)) };
        let vy = unsafe { _mm512_maskz_loadu_ps(active, ys.add(elem_off)) };
        let vz = unsafe { _mm512_maskz_loadu_ps(active, zs.add(elem_off)) };
        let vr = unsafe { _mm512_maskz_loadu_ps(active, r_sq_ptr.add(elem_off)) };
        let dx = _mm512_sub_ps(vx, cx);
        let dy = _mm512_sub_ps(vy, cy);
        let dz = _mm512_sub_ps(vz, cz);
        let d2 = _mm512_fmadd_ps(dz, dz, _mm512_fmadd_ps(dy, dy, _mm512_mul_ps(dx, dx)));
        let mask = _mm512_mask_cmp_ps_mask::<_CMP_LE_OQ>(active, d2, vr);
        if mask != 0 {
            unsafe {
                emit_cull_hits_avx512(out_indices, out_dist_sq, &mut out_pos, elem_off as i32, lane_iota, d2, mask);
            }
        }
    }
    out_pos
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::incompatible_msrv)]
unsafe fn spatial_radius_cull_avx512(
    out_indices: *mut u32,
    out_dist_sq: *mut f32,
    mut out_pos: u32,
    grid: &SpatialGrid,
    start_chunk: u32,
    end_chunk: u32,
    center: [f32; 3],
) -> u32 {
    use std::arch::x86_64::{
        _CMP_LE_OQ, _MM_HINT_T0, _mm_prefetch, _mm512_cmp_ps_mask, _mm512_fmadd_ps, _mm512_load_ps,
        _mm512_mul_ps, _mm512_set_epi32, _mm512_set1_ps, _mm512_sub_ps,
    };

    const PREFETCH_ELEMS: usize = 96; // 6-7 cache lines (384-448 B) ahead per SoA stream.

    let xs = grid.xs;
    let ys = grid.ys;
    let zs = grid.zs;
    let r_sq_ptr = grid.r_sq;

    let mut elem_off = (start_chunk as usize) << 3;
    let end_off = (end_chunk as usize) << 3;
    let limit = end_off.min(grid.count.max(0) as usize);
    if elem_off >= limit {
        return out_pos;
    }

    let px = unsafe { xs.add(elem_off) } as usize;
    let py = unsafe { ys.add(elem_off) } as usize;
    let pz = unsafe { zs.add(elem_off) } as usize;
    let pr = unsafe { r_sq_ptr.add(elem_off) } as usize;
    let phase_diff = ((px ^ py) | (pz ^ pr) | (px ^ pz)) & 63;

    if phase_diff != 0 || (px & 3) != 0 {
        let low_or = px | py | pz | pr;
        if (low_or & 31) == 0 {
            return unsafe {
                spatial_radius_cull_avx2_aligned32(
                    out_indices, out_dist_sq, out_pos, xs, ys, zs, r_sq_ptr, elem_off, limit, center,
                )
            };
        }
        if (low_or & 3) == 0 {
            return unsafe {
                spatial_radius_cull_avx512_realign(
                    out_indices, out_dist_sq, out_pos, xs, ys, zs, r_sq_ptr, elem_off, limit, center,
                )
            };
        }
        return unsafe {
            spatial_radius_cull_avx512_unaligned(
                out_indices, out_dist_sq, out_pos, xs, ys, zs, r_sq_ptr, elem_off, limit, center,
            )
        };
    }

    let cx = _mm512_set1_ps(center[0]);
    let cy = _mm512_set1_ps(center[1]);
    let cz = _mm512_set1_ps(center[2]);
    let lane_iota = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);

    // Peel a single 64B-aligned masked head when all 4 streams start at a shared
    // non-zero mod-64 offset (e.g. 32B-aligned arrays or odd `start_chunk`), bringing
    // every subsequent main-loop load onto a 64-byte cache-line boundary (0 ma64 splits).
    let rem_bytes = px & 63;
    if rem_bytes != 0 {
        let sh = rem_bytes >> 2;
        let head = (16 - sh).min(limit - elem_off);
        unsafe {
            cull_masked_line_avx512(
                out_indices,
                out_dist_sq,
                &mut out_pos,
                xs.add(elem_off).wrapping_sub(sh),
                ys.add(elem_off).wrapping_sub(sh),
                zs.add(elem_off).wrapping_sub(sh),
                r_sq_ptr.add(elem_off).wrapping_sub(sh),
                sh,
                head,
                elem_off,
                cx,
                cy,
                cz,
                lane_iota,
            );
        }
        elem_off += head;
        if elem_off >= limit {
            return out_pos;
        }
    }

    // 2x16 = 32-entity 64B-aligned interior loop: avoids 64B cache-line splits
    // (`_mm512_load_ps`), stays within volatile ZMMs & Zen 4 MAB capacity (8 lines/iter
    // instead of 16-20), prefetches 6-7 cache lines ahead, and avoids the 44% 50/50
    // fused-4-mask branch mispredict.
    while elem_off + 32 <= limit {
        if elem_off + PREFETCH_ELEMS < limit {
            let pf = elem_off + PREFETCH_ELEMS;
            unsafe {
                _mm_prefetch(xs.add(pf).cast(), _MM_HINT_T0);
                _mm_prefetch(ys.add(pf).cast(), _MM_HINT_T0);
                _mm_prefetch(zs.add(pf).cast(), _MM_HINT_T0);
                _mm_prefetch(r_sq_ptr.add(pf).cast(), _MM_HINT_T0);
                _mm_prefetch(xs.wrapping_add(pf + 16).cast(), _MM_HINT_T0);
                _mm_prefetch(ys.wrapping_add(pf + 16).cast(), _MM_HINT_T0);
                _mm_prefetch(zs.wrapping_add(pf + 16).cast(), _MM_HINT_T0);
                _mm_prefetch(r_sq_ptr.wrapping_add(pf + 16).cast(), _MM_HINT_T0);
            }
        }

        let vx0 = unsafe { _mm512_load_ps(xs.add(elem_off)) };
        let vy0 = unsafe { _mm512_load_ps(ys.add(elem_off)) };
        let vz0 = unsafe { _mm512_load_ps(zs.add(elem_off)) };
        let vr0 = unsafe { _mm512_load_ps(r_sq_ptr.add(elem_off)) };

        let vx1 = unsafe { _mm512_load_ps(xs.add(elem_off + 16)) };
        let vy1 = unsafe { _mm512_load_ps(ys.add(elem_off + 16)) };
        let vz1 = unsafe { _mm512_load_ps(zs.add(elem_off + 16)) };
        let vr1 = unsafe { _mm512_load_ps(r_sq_ptr.add(elem_off + 16)) };

        let dx0 = _mm512_sub_ps(vx0, cx);
        let dy0 = _mm512_sub_ps(vy0, cy);
        let dz0 = _mm512_sub_ps(vz0, cz);
        let d2_0 = _mm512_fmadd_ps(dz0, dz0, _mm512_fmadd_ps(dy0, dy0, _mm512_mul_ps(dx0, dx0)));
        let mask0 = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(d2_0, vr0);

        let dx1 = _mm512_sub_ps(vx1, cx);
        let dy1 = _mm512_sub_ps(vy1, cy);
        let dz1 = _mm512_sub_ps(vz1, cz);
        let d2_1 = _mm512_fmadd_ps(dz1, dz1, _mm512_fmadd_ps(dy1, dy1, _mm512_mul_ps(dx1, dx1)));
        let mask1 = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(d2_1, vr1);

        if (mask0 | mask1) != 0 {
            if mask0 != 0 {
                unsafe {
                    emit_cull_hits_avx512(out_indices, out_dist_sq, &mut out_pos, elem_off as i32, lane_iota, d2_0, mask0);
                }
                if mask1 != 0 {
                    unsafe {
                        emit_cull_hits_avx512(out_indices, out_dist_sq, &mut out_pos, (elem_off + 16) as i32, lane_iota, d2_1, mask1);
                    }
                }
            } else {
                unsafe {
                    emit_cull_hits_avx512(out_indices, out_dist_sq, &mut out_pos, (elem_off + 16) as i32, lane_iota, d2_1, mask1);
                }
            }
        }

        elem_off += 32;
    }

    if elem_off + 16 <= limit {
        let vx = unsafe { _mm512_load_ps(xs.add(elem_off)) };
        let vy = unsafe { _mm512_load_ps(ys.add(elem_off)) };
        let vz = unsafe { _mm512_load_ps(zs.add(elem_off)) };
        let vr = unsafe { _mm512_load_ps(r_sq_ptr.add(elem_off)) };

        let dx = _mm512_sub_ps(vx, cx);
        let dy = _mm512_sub_ps(vy, cy);
        let dz = _mm512_sub_ps(vz, cz);
        let d2 = _mm512_fmadd_ps(dz, dz, _mm512_fmadd_ps(dy, dy, _mm512_mul_ps(dx, dx)));
        let mask = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(d2, vr);

        if mask != 0 {
            unsafe {
                emit_cull_hits_avx512(out_indices, out_dist_sq, &mut out_pos, elem_off as i32, lane_iota, d2, mask);
            }
        }

        elem_off += 16;
    }

    let tail = limit - elem_off;
    if tail != 0 {
        unsafe {
            cull_masked_line_avx512(
                out_indices,
                out_dist_sq,
                &mut out_pos,
                xs.add(elem_off),
                ys.add(elem_off),
                zs.add(elem_off),
                r_sq_ptr.add(elem_off),
                0,
                tail,
                elem_off,
                cx,
                cy,
                cz,
                lane_iota,
            );
        }
    }

    out_pos
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn spatial_radius_cull_avx2(
    out_indices: *mut u32,
    out_dist_sq: *mut f32,
    mut out_pos: u32,
    grid: &SpatialGrid,
    start_chunk: u32,
    end_chunk: u32,
    center: [f32; 3],
) -> u32 {
    use std::arch::x86_64::{
        _CMP_LE_OQ, _mm256_add_epi32, _mm256_and_ps, _mm256_castsi256_ps, _mm256_cmp_ps,
        _mm256_cmpgt_epi32, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_movemask_ps, _mm256_mul_ps,
        _mm256_set_epi32, _mm256_set1_epi32, _mm256_set1_ps, _mm256_storeu_ps, _mm256_sub_ps,
    };

    let xs = grid.xs;
    let ys = grid.ys;
    let zs = grid.zs;
    let r_sq_ptr = grid.r_sq;

    let cx = _mm256_set1_ps(center[0]);
    let cy = _mm256_set1_ps(center[1]);
    let cz = _mm256_set1_ps(center[2]);
    let v_count = _mm256_set1_epi32(grid.count);
    let step8 = _mm256_set1_epi32(8);

    let mut elem_off = (start_chunk as usize) << 3;
    let mut v_idx = _mm256_add_epi32(
        _mm256_set1_epi32((start_chunk.wrapping_mul(8)) as i32),
        _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0),
    );

    let mut rem = end_chunk - start_chunk;
    while rem != 0 {
        let vx = unsafe { _mm256_loadu_ps(xs.add(elem_off)) };
        let vy = unsafe { _mm256_loadu_ps(ys.add(elem_off)) };
        let vz = unsafe { _mm256_loadu_ps(zs.add(elem_off)) };
        let vr = unsafe { _mm256_loadu_ps(r_sq_ptr.add(elem_off)) };

        let dx = _mm256_sub_ps(vx, cx);
        let dy = _mm256_sub_ps(vy, cy);
        let dz = _mm256_sub_ps(vz, cz);

        let d2 = _mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx)));

        let m_rad = _mm256_cmp_ps::<_CMP_LE_OQ>(d2, vr);
        let m_cnt = _mm256_castsi256_ps(_mm256_cmpgt_epi32(v_count, v_idx));
        let mut mask = _mm256_movemask_ps(_mm256_and_ps(m_cnt, m_rad)) as u32;

        if mask != 0 {
            let mut d2_arr = [0.0f32; 8];
            unsafe { _mm256_storeu_ps(d2_arr.as_mut_ptr(), d2) };
            let base_idx = elem_off as u32;
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                unsafe {
                    *out_indices.add(out_pos as usize) = base_idx.wrapping_add(lane as u32);
                    *out_dist_sq.add(out_pos as usize) = *d2_arr.get_unchecked(lane);
                }
                out_pos = out_pos.wrapping_add(1);
            }
        }

        elem_off += 8;
        v_idx = _mm256_add_epi32(v_idx, step8);
        rem -= 1;
    }

    out_pos
}

unsafe fn spatial_radius_cull_scalar(
    out_indices: *mut u32,
    out_dist_sq: *mut f32,
    mut out_pos: u32,
    grid: &SpatialGrid,
    start_chunk: u32,
    end_chunk: u32,
    center: [f32; 3],
) -> u32 {
    let start = (start_chunk as usize) << 3;
    let end = (end_chunk as usize) << 3;
    for idx in start..end {
        if grid.count <= idx as i32 {
            continue;
        }
        unsafe {
            let dx = *grid.xs.add(idx) - center[0];
            let dy = *grid.ys.add(idx) - center[1];
            let dz = *grid.zs.add(idx) - center[2];
            let d2 = dz.mul_add(dz, dy.mul_add(dy, dx * dx));
            if d2 <= *grid.r_sq.add(idx) {
                *out_indices.add(out_pos as usize) = idx as u32;
                *out_dist_sq.add(out_pos as usize) = d2;
                out_pos = out_pos.wrapping_add(1);
            }
        }
    }
    out_pos
}

/// Direct AVX-512F detour entry installed at load time on AVX-512 hosts
/// (eliminates per-call runtime feature checks and wrapper frame overhead).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::incompatible_msrv)]
pub unsafe extern "win64" fn recomp_spatial_radius_cull_avx512(
    out_indices: *mut u32,
    out_dist_sq: *mut f32,
    dst_base_idx: u32,
    grid: *const SpatialGrid,
    start_chunk: u32,
    end_chunk: u32,
    center: *const [f32; 3],
) -> u32 {
    if start_chunk >= end_chunk {
        return dst_base_idx;
    }
    // SAFETY: ABI and pointer validity match `vic_SpatialRadiusCullAvx2` (`+0x54c03e0`).
    unsafe {
        let g = &*grid;
        if g.count <= 0 {
            return dst_base_idx;
        }
        spatial_radius_cull_avx512(out_indices, out_dist_sq, dst_base_idx, g, start_chunk, end_chunk, *center)
    }
}

/// Replacement for `vic_SpatialRadiusCullAvx2` (`+0x54c03e0`).
pub extern "win64" fn recomp_spatial_radius_cull(
    out_indices: *mut u32,
    out_dist_sq: *mut f32,
    dst_base_idx: u32,
    grid: *const SpatialGrid,
    start_chunk: u32,
    end_chunk: u32,
    center: *const [f32; 3],
) -> u32 {
    if start_chunk >= end_chunk {
        return dst_base_idx;
    }
    // SAFETY: ABI and pointer validity match `vic_SpatialRadiusCullAvx2` (`+0x54c03e0`).
    unsafe {
        let g = &*grid;
        if g.count <= 0 {
            return dst_base_idx;
        }
        let c = *center;
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                return spatial_radius_cull_avx512(
                    out_indices,
                    out_dist_sq,
                    dst_base_idx,
                    g,
                    start_chunk,
                    end_chunk,
                    c,
                );
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                return spatial_radius_cull_avx2(
                    out_indices,
                    out_dist_sq,
                    dst_base_idx,
                    g,
                    start_chunk,
                    end_chunk,
                    c,
                );
            }
        }
        spatial_radius_cull_scalar(out_indices, out_dist_sq, dst_base_idx, g, start_chunk, end_chunk, c)
    }
}

type SpatialGridCheckFn = unsafe extern "win64" fn(*const u8, u32) -> u8;

/// Fast 64-bit `trailing_zeros()` bitset scan used by `CULL_AdvanceSpatialGridIterator`
/// for the inline occupancy bitset path (`vtable[+0xf0]` is `BITSET_VTABLE_FN_A_RVA` or `BITSET_VTABLE_FN_B_RVA`).
#[inline]
unsafe fn advance_bitset_scan(bitset: *const u8, mut idx: u32, limit: u32) -> Option<u32> {
    while idx < limit {
        let masked = idx & 0x3f_ffff;
        if masked == 0x3f_ffff {
            idx = idx.wrapping_add(1);
            continue;
        }
        // Scan up to the end of this 4M-element chunk or `limit`, whichever comes first.
        let chunk_rem = 0x3f_ffff - masked;
        let run_end = idx.saturating_add(chunk_rem).min(limit);
        let max_masked_exclusive = (run_end - idx) + masked;
        let last_valid_byte = ((max_masked_exclusive - 1) >> 3) as usize;

        let mut cur_bit = masked as usize;
        let end_bit = max_masked_exclusive as usize;
        while cur_bit < end_bit {
            let byte_idx = cur_bit >> 3;
            let bit_in_byte = cur_bit & 7;
            // Read 8 bytes via `u64` whenever 8 full bytes lie within `[0..=last_valid_byte]`.
            if byte_idx + 7 <= last_valid_byte {
                // SAFETY: `byte_idx + 7 <= last_valid_byte` guarantees all 8 bytes are in bounds.
                let word = unsafe { (bitset.add(byte_idx) as *const u64).read_unaligned() } >> bit_in_byte;
                if word != 0 {
                    let found_bit = cur_bit + word.trailing_zeros() as usize;
                    if found_bit < end_bit {
                        return Some(idx + (found_bit as u32 - masked));
                    }
                    return None;
                }
                cur_bit += 64 - bit_in_byte;
            } else {
                // SAFETY: `byte_idx <= last_valid_byte`.
                let b = unsafe { bitset.add(byte_idx).read() } >> bit_in_byte;
                if b != 0 {
                    let found_bit = cur_bit + b.trailing_zeros() as usize;
                    if found_bit < end_bit {
                        return Some(idx + (found_bit as u32 - masked));
                    }
                    return None;
                }
                cur_bit += 8 - bit_in_byte;
            }
        }
        idx = run_end;
    }
    None
}

/// Replacement for `CULL_AdvanceSpatialGridIterator` (`+0x4eaa760`, 68 xrefs):
/// replaces bit-by-bit occupancy scanning with 64-bit `TZCNT` word scanning.
pub extern "win64" fn recomp_advance_spatial_grid_iter(iter: *mut u8) {
    let base = IMAGE_BASE.load(Relaxed);
    let fast_a = base + BITSET_VTABLE_FN_A_RVA;
    let fast_b = base + BITSET_VTABLE_FN_B_RVA;
    // SAFETY: verified instruction-by-instruction against `+0x4eaa760`.
    unsafe {
        let grid = (iter as *const *const u8).read();
        let limit = (grid.add(0x10) as *const u32).read();
        let next_idx = (iter.add(0x08) as *const u32).read().wrapping_add(1);
        if next_idx >= limit {
            (iter as *mut u64).write(0);
            (iter.add(0x08) as *mut u64).write(0xffff_ffffu64);
            return;
        }
        let vtable = (grid as *const *const usize).read();
        let check_fn_addr = vtable.add(0xf0 / 8).read();
        if check_fn_addr == fast_a || check_fn_addr == fast_b {
            let bitset = (grid.add(0x60) as *const *const u8).read();
            if let Some(found) = advance_bitset_scan(bitset, next_idx, limit) {
                (iter.add(0x08) as *mut u32).write(found);
            } else {
                (iter as *mut u64).write(0);
                (iter.add(0x08) as *mut u64).write(0xffff_ffffu64);
            }
            return;
        }

        let check_fn: SpatialGridCheckFn = std::mem::transmute(check_fn_addr);
        let mut idx = next_idx;
        loop {
            (iter.add(0x08) as *mut u32).write(idx);
            let cur_grid = (iter as *const *const u8).read();
            let cur_limit = (cur_grid.add(0x10) as *const u32).read();
            if idx >= cur_limit {
                (iter as *mut u64).write(0);
                (iter.add(0x08) as *mut u64).write(0xffff_ffffu64);
                return;
            }
            let handle = (((cur_grid.add(0x0c) as *const u32).read() & 0x3f) << 22) | (idx & 0x3f_ffff);
            if check_fn(cur_grid, handle) != 0 {
                return;
            }
            idx = (iter.add(0x08) as *const u32).read().wrapping_add(1);
        }
    }
}

#[cfg(windows)]
pub(crate) unsafe fn apply(base: usize, size: usize, pool: &mut super::DetourPool) -> usize {
    IMAGE_BASE.store(base, Relaxed);
    let cull_entry = {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx512f") {
            recomp_spatial_radius_cull_avx512 as *const () as usize
        } else {
            recomp_spatial_radius_cull as *const () as usize
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            recomp_spatial_radius_cull as *const () as usize
        }
    };
    let targets = [
        FunctionTarget {
            name: "vic_SpatialRadiusCullAvx2",
            offset: SPATIAL_RADIUS_CULL_RVA,
            prologue: SPATIAL_RADIUS_CULL_PROLOGUE,
            replacement: cull_entry,
        },
        FunctionTarget {
            name: "CULL_AdvanceSpatialGridIterator",
            offset: ADVANCE_SPATIAL_GRID_ITER_RVA,
            prologue: ADVANCE_SPATIAL_GRID_ITER_PROLOGUE,
            replacement: recomp_advance_spatial_grid_iter as *const () as usize,
        },
    ];
    let mut replaced = 0usize;
    for target in &targets {
        // SAFETY: delegated to caller.
        match unsafe { super::install_detour(base, size, pool, target) } {
            RecompStatus::Done => {
                replaced += 1;
                tracing::info!(
                    func = target.name,
                    offset = format_args!("{:#x}", target.offset),
                    "surgical recomp [spatial]: replaced"
                );
            }
            RecompStatus::Differs => {
                tracing::warn!(
                    func = target.name,
                    offset = format_args!("{:#x}", target.offset),
                    "surgical recomp [spatial]: prologue differs, skipped"
                );
            }
            RecompStatus::Failed(why) => {
                tracing::warn!(
                    func = target.name,
                    offset = format_args!("{:#x}", target.offset),
                    why,
                    "surgical recomp [spatial]: install failed"
                );
            }
        }
    }
    replaced
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spatial_cull_matches_scalar_across_edge_cases() {
        // 40 entities (5 chunks: tests even 16-wide AVX-512 pairs + odd 8-wide tail)
        let n_chunks = 5u32;
        let cap = (n_chunks * 8) as usize;
        let mut xs = vec![0.0f32; cap];
        let mut ys = vec![0.0f32; cap];
        let mut zs = vec![0.0f32; cap];
        let mut r_sq = vec![0.0f32; cap];

        for i in 0..cap {
            xs[i] = (i as f32) * 1.5 - 20.0;
            ys[i] = ((i % 7) as f32) * 2.0 - 6.0;
            zs[i] = ((i % 5) as f32) * 3.0 - 6.0;
            r_sq[i] = if i % 4 == 0 {
                500.0
            } else if i % 9 == 0 {
                f32::NAN
            } else {
                120.0
            };
        }
        // Make entity 13 sit exactly on the radius boundary (d2 == r_sq).
        let center = [1.0f32, -2.0, 3.0];
        xs[13] = 4.0;
        ys[13] = 2.0;
        zs[13] = 3.0;
        r_sq[13] = 25.0; // (3)^2 + (4)^2 + 0^2 == 25.0

        // Test partial `count` cutting into the last chunk (count = 37 < 40).
        let grid = SpatialGrid {
            count: 37,
            _pad: 0,
            xs: xs.as_ptr(),
            ys: ys.as_ptr(),
            zs: zs.as_ptr(),
            r_sq: r_sq.as_ptr(),
        };

        for (start_chunk, end_chunk, base_dst) in [
            (0, 5, 0),
            (1, 5, 3),
            (0, 1, 0),
            (2, 2, 7),
            (4, 2, 7),
            (0, 4, 2),
        ] {
            let mut ref_idx = vec![0xdead_beefu32; cap + 16];
            let mut ref_d2 = vec![-1.0f32; cap + 16];
            let ref_end = if start_chunk >= end_chunk {
                base_dst
            } else {
                unsafe {
                    spatial_radius_cull_scalar(
                        ref_idx.as_mut_ptr(),
                        ref_d2.as_mut_ptr(),
                        base_dst,
                        &grid,
                        start_chunk,
                        end_chunk,
                        center,
                    )
                }
            };

            let mut got_idx = vec![0xdead_beefu32; cap + 16];
            let mut got_d2 = vec![-1.0f32; cap + 16];
            let got_end = recomp_spatial_radius_cull(
                got_idx.as_mut_ptr(),
                got_d2.as_mut_ptr(),
                base_dst,
                &grid,
                start_chunk,
                end_chunk,
                &center,
            );
            assert_eq!(got_end, ref_end, "count mismatch for {start_chunk}..{end_chunk}");
            assert_eq!(
                &got_idx[..got_end as usize],
                &ref_idx[..ref_end as usize],
                "indices mismatch for {start_chunk}..{end_chunk}"
            );
            for k in (base_dst as usize)..(got_end as usize) {
                assert_eq!(
                    got_d2[k].to_bits(),
                    ref_d2[k].to_bits(),
                    "dist_sq bit mismatch at {k} for {start_chunk}..{end_chunk}"
                );
            }
            // Verify zero out-of-bounds writes past `got_end`!
            assert_eq!(got_idx[got_end as usize], 0xdead_beef);

            // Also explicitly test AVX2 path on x86_64 if supported.
            #[cfg(target_arch = "x86_64")]
            if start_chunk < end_chunk
                && std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                let mut avx2_idx = vec![0xdead_beefu32; cap + 16];
                let mut avx2_d2 = vec![-1.0f32; cap + 16];
                let avx2_end = unsafe {
                    spatial_radius_cull_avx2(
                        avx2_idx.as_mut_ptr(),
                        avx2_d2.as_mut_ptr(),
                        base_dst,
                        &grid,
                        start_chunk,
                        end_chunk,
                        center,
                    )
                };
                assert_eq!(avx2_end, ref_end);
                assert_eq!(&avx2_idx[..avx2_end as usize], &ref_idx[..ref_end as usize]);
                for k in (base_dst as usize)..(avx2_end as usize) {
                    assert_eq!(avx2_d2[k].to_bits(), ref_d2[k].to_bits());
                }
            }
        }
    }

    #[test]
    fn spatial_cull_aligned_and_unaligned_offsets_lengths_and_radii() {
        const MAX_LEN: usize = 257;
        const MAX_CHUNKS: usize = MAX_LEN.div_ceil(8);
        const CAP: usize = MAX_CHUNKS * 8;
        let center = [1.25f32, -2.5, 3.75];

        let mut src_x = vec![0.0f32; CAP];
        let mut src_y = vec![0.0f32; CAP];
        let mut src_z = vec![0.0f32; CAP];
        let mut src_r = vec![0.0f32; CAP];
        for i in 0..CAP {
            src_x[i] = ((i * 17) % 41) as f32 * 0.5 - 10.0;
            src_y[i] = ((i * 13) % 37) as f32 * 0.5 - 9.0;
            src_z[i] = ((i * 11) % 31) as f32 * 0.5 - 7.0;
            let dx = src_x[i] - center[0];
            let dy = src_y[i] - center[1];
            let dz = src_z[i] - center[2];
            let exact = dz.mul_add(dz, dy.mul_add(dy, dx * dx));
            src_r[i] = match i % 11 {
                0 => exact,
                1 => exact.next_down(),
                2 => exact.next_up(),
                3 => 0.0,
                4 => -0.0,
                5 => -1.0,
                6 => f32::INFINITY,
                7 => f32::NAN,
                8 => {
                    src_x[i] = f32::NAN;
                    100.0
                }
                9 => {
                    src_x[i] = center[0];
                    src_y[i] = center[1];
                    src_z[i] = center[2];
                    0.0
                }
                _ => {
                    src_x[i] = center[0];
                    src_y[i] = center[1];
                    src_z[i] = center[2];
                    -0.0
                }
            };
        }

        // 64-byte-aligned backing slabs so `base + off` has exact alignment `off mod 64`.
        #[repr(align(64))]
        struct Slab([u8; CAP * 4 + 128]);
        let mut bx = Box::new(Slab([0u8; CAP * 4 + 128]));
        let mut by = Box::new(Slab([0u8; CAP * 4 + 128]));
        let mut bz = Box::new(Slab([0u8; CAP * 4 + 128]));
        let mut br = Box::new(Slab([0u8; CAP * 4 + 128]));

        let copy_at = |slab: &mut Slab, off: usize, src: &[f32]| -> *const f32 {
            slab.0.fill(0xcd);
            let dst = unsafe { slab.0.as_mut_ptr().add(off) };
            for (k, &v) in src.iter().enumerate() {
                unsafe {
                    std::ptr::copy_nonoverlapping(v.to_le_bytes().as_ptr(), dst.add(k * 4), 4);
                }
            }
            dst.cast::<f32>()
        };

        let run_case = |px: *const f32,
                        py: *const f32,
                        pz: *const f32,
                        pr: *const f32,
                        count: usize,
                        start_chunk: u32,
                        end_chunk: u32,
                        base_dst: u32,
                        tag: &str| {
            let mut ref_idx = vec![0xdead_beefu32; CAP + 24];
            let mut ref_d2 = vec![f32::from_bits(0x7fc0_1234); CAP + 24];
            let mut ref_end = base_dst;
            let start = (start_chunk as usize) << 3;
            let limit = ((end_chunk as usize) << 3).min(count);
            for idx in start..limit {
                let dx = src_x[idx] - center[0];
                let dy = src_y[idx] - center[1];
                let dz = src_z[idx] - center[2];
                let d2 = dz.mul_add(dz, dy.mul_add(dy, dx * dx));
                if d2 <= src_r[idx] {
                    ref_idx[ref_end as usize] = idx as u32;
                    ref_d2[ref_end as usize] = d2;
                    ref_end += 1;
                }
            }
            let grid = SpatialGrid { count: count as i32, _pad: 0, xs: px, ys: py, zs: pz, r_sq: pr };
            let mut got_idx = vec![0xdead_beefu32; CAP + 24];
            let mut got_d2 = vec![f32::from_bits(0x7fc0_1234); CAP + 24];
            let got_end = recomp_spatial_radius_cull(
                got_idx.as_mut_ptr(),
                got_d2.as_mut_ptr(),
                base_dst,
                &grid,
                start_chunk,
                end_chunk,
                &center,
            );
            assert_eq!(got_end, ref_end, "{tag}: len mismatch");
            assert_eq!(&got_idx[..got_end as usize], &ref_idx[..ref_end as usize], "{tag}: idx mismatch");
            for k in (base_dst as usize)..(got_end as usize) {
                assert_eq!(got_d2[k].to_bits(), ref_d2[k].to_bits(), "{tag}: d2 mismatch at {k}");
            }
            for k in (got_end as usize)..got_idx.len() {
                assert_eq!(got_idx[k], 0xdead_beef, "{tag}: idx OOB write at {k}");
                assert_eq!(got_d2[k].to_bits(), 0x7fc0_1234, "{tag}: d2 OOB write at {k}");
            }
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && ((px as usize | py as usize | pz as usize | pr as usize) & 31) == 0
                && start_chunk < end_chunk
            {
                let mut a_idx = vec![0xdead_beefu32; CAP + 24];
                let mut a_d2 = vec![f32::from_bits(0x7fc0_1234); CAP + 24];
                let a_end = unsafe {
                    spatial_radius_cull_avx2_aligned32(
                        a_idx.as_mut_ptr(),
                        a_d2.as_mut_ptr(),
                        base_dst,
                        px,
                        py,
                        pz,
                        pr,
                        start,
                        limit,
                        center,
                    )
                };
                assert_eq!(a_end, ref_end, "{tag} (avx2_aligned32): len mismatch");
                assert_eq!(&a_idx[..a_end as usize], &ref_idx[..ref_end as usize], "{tag} (avx2_aligned32): idx mismatch");
                for k in (base_dst as usize)..(a_end as usize) {
                    assert_eq!(a_d2[k].to_bits(), ref_d2[k].to_bits(), "{tag} (avx2_aligned32): d2 mismatch at {k}");
                }
            }
        };

        // 1. Every byte offset 0..64 (same phase across all 4 arrays) across representative lengths.
        for off in 0usize..64 {
            let px = copy_at(&mut bx, off, &src_x);
            let py = copy_at(&mut by, off, &src_y);
            let pz = copy_at(&mut bz, off, &src_z);
            let pr = copy_at(&mut br, off, &src_r);
            for len in [0usize, 1, 2, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 47, 48, 63, 64, 65, 127, 128, 129, 255, 256, 257] {
                let end_c = len.div_ceil(8) as u32;
                run_case(px, py, pz, pr, len, 0, end_c, (off & 7) as u32, &format!("same off={off} len={len}"));
                if end_c >= 1 {
                    run_case(px, py, pz, pr, len, 1, end_c, 3, &format!("same-odd off={off} len={len}"));
                }
            }
        }

        // 2. Every length 0..=257 across key aligned, 32B-mismatched, 16B-mismatched, 4B-mismatched, and byte-unaligned phases.
        let phase_tuples = [
            (0usize, 0usize, 0usize, 0usize),
            (32, 32, 32, 32),
            (16, 16, 16, 16),
            (4, 4, 4, 4),
            (60, 60, 60, 60),
            (0, 32, 0, 32),
            (32, 0, 32, 0),
            (0, 16, 32, 48),
            (4, 12, 28, 60),
            (1, 2, 3, 5),
        ];
        for (ox, oy, oz, or) in phase_tuples {
            let px = copy_at(&mut bx, ox, &src_x);
            let py = copy_at(&mut by, oy, &src_y);
            let pz = copy_at(&mut bz, oz, &src_z);
            let pr = copy_at(&mut br, or, &src_r);
            for len in 0usize..=MAX_LEN {
                let end_c = len.div_ceil(8) as u32;
                run_case(px, py, pz, pr, len, 0, end_c, 0, &format!("phase=({ox},{oy},{oz},{or}) len={len}"));
                if end_c >= 2 {
                    run_case(px, py, pz, pr, len, 1, end_c, 5, &format!("phase-s1=({ox},{oy},{oz},{or}) len={len}"));
                    run_case(px, py, pz, pr, len, 0, end_c - 1, 2, &format!("phase-trim=({ox},{oy},{oz},{or}) len={len}"));
                }
            }
        }
    }

    #[test]
    fn advance_bitset_scan_matches_bit_by_bit_across_word_and_tail_boundaries() {
        let mut bits = [0u8; 32]; // 256 bits
        let set_positions = [0u32, 1, 7, 8, 63, 64, 65, 130, 199, 250, 255];
        for &p in &set_positions {
            bits[(p >> 3) as usize] |= 1u8 << (p & 7);
        }
        let mut got = Vec::new();
        let mut cur = 0u32;
        while let Some(next) = unsafe { advance_bitset_scan(bits.as_ptr(), cur, 256) } {
            got.push(next);
            cur = next + 1;
        }
        assert_eq!(got, set_positions);

        // Truncated limit excludes bits >= limit.
        assert_eq!(unsafe { advance_bitset_scan(bits.as_ptr(), 131, 200) }, Some(199));
        assert_eq!(unsafe { advance_bitset_scan(bits.as_ptr(), 200, 250) }, None);
    }
}

