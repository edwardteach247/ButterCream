// GIMZZY - modified build, 2026-12-05 (unified 512/1024 AVX2 + Arc<IrSpectrum>, WP-BC12)
// Wave 5C: mixed radix-4/2 AVX2+FMA FFT, sparse-partition skipping, and 2-pair tiled
// AVX2+FMA complex MAC adapted from victory-xmem (`08-victory-xmem`, GPL-3.0).
//! The DSP's convolution, computed on the CPU for both 512- and 1024-sample blocks.
//!
//! The title hands over each impulse response already in the coprocessor's
//! layout: blocks of `2 * block` floats (`1024` or `2048`), each the unscaled
//! FFT of a `2 * block`-sample window of the response that starts one block
//! before that block's own samples. The bins are interleaved re/im, `0..block`
//! in natural order; bin 0's imaginary slot carries the real Nyquist coefficient
//! (`86-aetos 5e36e7b84`, upstream #5132), unpacked into `h_nyquist`/`x_nyquist`
//! so complex bin 0 keeps `Im = 0`.
//! A last block starting with `0xFFFFACE1` holds the hardware's reduction
//! schedule and is not response data.
//!
//! Both 512- and 1024-sample paths run a half-size mixed radix-4/2 complex FFT
//! (`512` = 1 radix-2 + 4 radix-4 stages, `1024` = 5 radix-4 stages), sparse
//! non-zero partition skipping, and 2-pair tiled AVX2/FMA complex MAC respecting
//! `larp-simd`'s `FloatKernels` switches (`LARP_SIMD`, `LARP_SIMD_AUDIO`, `LARP_SIMD_FMA`).

use std::sync::{Arc, OnceLock};

use larp_simd::float::FloatKernels;

const MAX_HALF_FFT: usize = 1024;
const TRAILER: u32 = 0xFFFF_ACE1;

struct StageTwiddles {
    stride: usize,
    w1_re: Vec<f32>,
    w1_im: [Vec<f32>; 2],
    w2_re: Vec<f32>,
    w2_im: [Vec<f32>; 2],
    w3_re: Vec<f32>,
    w3_im: [Vec<f32>; 2],
}

#[inline(always)]
fn zero_f32(dst: &mut [f32]) {
    // SAFETY: IEEE-754 +0.0f32 has all-zero bit representation.
    unsafe { std::ptr::write_bytes(dst.as_mut_ptr(), 0, dst.len()) };
}

/// A half-size mixed radix-4/2 complex FFT plan (`block` points: `512` for
/// 512-block / 1024-pt RFFT, `1024` for 1024-block / 2048-pt RFFT) paired with
/// real-FFT pack/unpack twiddles.
struct Plan {
    fft_size: usize,
    first_radix2: bool,
    perm: Vec<u16>,
    /// Pre-widened `i32` gather indices matching `perm` for 16-wide AVX-512 / 8-wide AVX2 gathers.
    perm_i32: Vec<i32>,
    stages: Vec<StageTwiddles>,
    /// Length-`fft_size` twiddles `exp(-i * 2*pi*k / (2*fft_size))` for real-FFT unpack/pack.
    rfft_cos: Vec<f32>,
    rfft_sin: Vec<f32>,
}

impl Plan {
    fn build(fft_size: usize) -> Self {
        assert!(fft_size.is_power_of_two() && fft_size >= 8);
        let log2 = fft_size.trailing_zeros() as usize;
        let first_radix2 = (log2 & 1) == 1;
        let mut radices = Vec::new();
        if first_radix2 {
            radices.push(2usize);
        }
        radices.extend(std::iter::repeat_n(4usize, log2 / 2));

        let mut perm = vec![0u16; fft_size];
        for (dst, slot) in perm.iter_mut().enumerate() {
            let mut idx = dst;
            let mut src = 0usize;
            for &r in &radices {
                src = src * r + (idx % r);
                idx /= r;
            }
            *slot = src as u16;
        }

        let mut stages = Vec::new();
        let mut stride = if first_radix2 { 2 } else { 1 };
        while stride * 4 <= fft_size {
            let m = stride * 4;
            let mut w1_re = Vec::with_capacity(stride);
            let mut w1_im_fwd = Vec::with_capacity(stride);
            let mut w1_im_inv = Vec::with_capacity(stride);
            let mut w2_re = Vec::with_capacity(stride);
            let mut w2_im_fwd = Vec::with_capacity(stride);
            let mut w2_im_inv = Vec::with_capacity(stride);
            let mut w3_re = Vec::with_capacity(stride);
            let mut w3_im_fwd = Vec::with_capacity(stride);
            let mut w3_im_inv = Vec::with_capacity(stride);
            for k in 0..stride {
                let a1 = -2.0 * std::f64::consts::PI * k as f64 / m as f64;
                let a2 = 2.0 * a1;
                let a3 = 3.0 * a1;
                let (s1, s2, s3) = (a1.sin() as f32, a2.sin() as f32, a3.sin() as f32);
                w1_re.push(a1.cos() as f32);
                w1_im_fwd.push(s1);
                w1_im_inv.push(-s1);
                w2_re.push(a2.cos() as f32);
                w2_im_fwd.push(s2);
                w2_im_inv.push(-s2);
                w3_re.push(a3.cos() as f32);
                w3_im_fwd.push(s3);
                w3_im_inv.push(-s3);
            }
            stages.push(StageTwiddles {
                stride,
                w1_re,
                w1_im: [w1_im_fwd, w1_im_inv],
                w2_re,
                w2_im: [w2_im_fwd, w2_im_inv],
                w3_re,
                w3_im: [w3_im_fwd, w3_im_inv],
            });
            stride *= 4;
        }

        let full_n = 2 * fft_size;
        let (rfft_cos, rfft_sin): (Vec<f32>, Vec<f32>) = (0..fft_size)
            .map(|k| {
                let a = -2.0 * std::f64::consts::PI * k as f64 / full_n as f64;
                (a.cos() as f32, a.sin() as f32)
            })
            .unzip();

        let perm_i32: Vec<i32> = perm.iter().map(|&p| i32::from(p)).collect();

        Self {
            fft_size,
            first_radix2,
            perm,
            perm_i32,
            stages,
            rfft_cos,
            rfft_sin,
        }
    }

    /// Applies `self.perm` from `(src_re, src_im)` into `(dst_re, dst_im)` using
    /// bit-exact 16-wide AVX-512F / 8-wide AVX2 gathers when vector kernels are enabled.
    #[inline]
    fn apply_perm(
        &self,
        src_re: &[f32],
        src_im: &[f32],
        dst_re: &mut [f32],
        dst_im: &mut [f32],
        vector: bool,
    ) {
        let n = self.fft_size;
        debug_assert_eq!(src_re.len(), n);
        debug_assert_eq!(src_im.len(), n);
        debug_assert_eq!(dst_re.len(), n);
        debug_assert_eq!(dst_im.len(), n);
        #[cfg(target_arch = "x86_64")]
        if vector {
            if n >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: AVX-512F verified; `n` is 512 or 1024 (multiple of 16), every `perm_i32[i] < n`.
                unsafe {
                    apply_perm_avx512(
                        &self.perm_i32,
                        src_re.as_ptr(),
                        src_im.as_ptr(),
                        dst_re.as_mut_ptr(),
                        dst_im.as_mut_ptr(),
                        n,
                    );
                }
                return;
            }
            if n >= 8 && larp_simd::cpu().avx2 {
                // SAFETY: AVX2 verified; `n` is 512 or 1024 (multiple of 8), every `perm_i32[i] < n`.
                unsafe {
                    apply_perm_avx2(
                        &self.perm_i32,
                        src_re.as_ptr(),
                        src_im.as_ptr(),
                        dst_re.as_mut_ptr(),
                        dst_im.as_mut_ptr(),
                        n,
                    );
                }
                return;
            }
        }
        let _ = vector;
        // SAFETY: `self.perm.len() == n`, every `src < n`.
        unsafe {
            let rr = src_re.as_ptr();
            let ri = src_im.as_ptr();
            let ur = dst_re.as_mut_ptr();
            let ui = dst_im.as_mut_ptr();
            for (dst, &src) in self.perm.iter().enumerate() {
                let s = usize::from(src);
                *ur.add(dst) = *rr.add(s);
                *ui.add(dst) = *ri.add(s);
            }
        }
    }

    #[cfg(test)]
    fn run(&self, re: &mut [f32], im: &mut [f32], inverse: bool) {
        self.run_with(re, im, inverse, larp_simd::float::float_kernels());
    }

    #[cfg(test)]
    fn run_with(&self, re: &mut [f32], im: &mut [f32], inverse: bool, kernels: FloatKernels) {
        let n = self.fft_size;
        debug_assert_eq!(re.len(), n);
        debug_assert_eq!(im.len(), n);
        let mut tmp_re = [0f32; MAX_HALF_FFT];
        let mut tmp_im = [0f32; MAX_HALF_FFT];
        for (dst, &src) in self.perm.iter().enumerate() {
            let s = usize::from(src);
            tmp_re[dst] = re[s];
            tmp_im[dst] = im[s];
        }
        re.copy_from_slice(&tmp_re[..n]);
        im.copy_from_slice(&tmp_im[..n]);
        self.run_permuted(re, im, inverse, kernels);
    }

    /// Runs butterflies in place assuming `(re, im)` is already in `perm` order.
    fn run_permuted(&self, re: &mut [f32], im: &mut [f32], inverse: bool, kernels: FloatKernels) {
        let n = self.fft_size;
        debug_assert_eq!(re.len(), n);
        debug_assert_eq!(im.len(), n);

        if self.first_radix2 {
            let mut i = 0;
            while i < n {
                let (ar, ai) = (re[i], im[i]);
                let (br, bi) = (re[i + 1], im[i + 1]);
                re[i] = ar + br;
                im[i] = ai + bi;
                re[i + 1] = ar - br;
                im[i + 1] = ai - bi;
                i += 2;
            }
        }

        for stage in &self.stages {
            let stride = stage.stride;
            if stride == 1 {
                if inverse {
                    let mut i = 0;
                    while i < n {
                        let (r0, i0) = (re[i], im[i]);
                        let (r1, i1) = (re[i + 1], im[i + 1]);
                        let (r2, i2) = (re[i + 2], im[i + 2]);
                        let (r3, i3) = (re[i + 3], im[i + 3]);
                        let (u0r, u0i) = (r0 + r2, i0 + i2);
                        let (u1r, u1i) = (r0 - r2, i0 - i2);
                        let (u2r, u2i) = (r1 + r3, i1 + i3);
                        let (u3r, u3i) = (r1 - r3, i1 - i3);
                        re[i] = u0r + u2r;
                        im[i] = u0i + u2i;
                        re[i + 2] = u0r - u2r;
                        im[i + 2] = u0i - u2i;
                        re[i + 1] = u1r - u3i;
                        im[i + 1] = u1i + u3r;
                        re[i + 3] = u1r + u3i;
                        im[i + 3] = u1i - u3r;
                        i += 4;
                    }
                } else {
                    let mut i = 0;
                    while i < n {
                        let (r0, i0) = (re[i], im[i]);
                        let (r1, i1) = (re[i + 1], im[i + 1]);
                        let (r2, i2) = (re[i + 2], im[i + 2]);
                        let (r3, i3) = (re[i + 3], im[i + 3]);
                        let (u0r, u0i) = (r0 + r2, i0 + i2);
                        let (u1r, u1i) = (r0 - r2, i0 - i2);
                        let (u2r, u2i) = (r1 + r3, i1 + i3);
                        let (u3r, u3i) = (r1 - r3, i1 - i3);
                        re[i] = u0r + u2r;
                        im[i] = u0i + u2i;
                        re[i + 2] = u0r - u2r;
                        im[i + 2] = u0i - u2i;
                        re[i + 1] = u1r + u3i;
                        im[i + 1] = u1i - u3r;
                        re[i + 3] = u1r - u3i;
                        im[i + 3] = u1i + u3r;
                        i += 4;
                    }
                }
                continue;
            }

            #[cfg(target_arch = "x86_64")]
            if kernels.vector {
                if stride >= 16 && kernels.fma && std::arch::is_x86_feature_detected!("avx512f") {
                    // SAFETY: AVX-512F + FMA verified; `stride` is a power of 2 >= 16.
                    unsafe { radix4_stage_avx512_fma(re, im, stage, inverse) };
                    continue;
                }
                if stride >= 8 {
                    if kernels.fma {
                        // SAFETY: `kernels.vector && kernels.fma` verified AVX+FMA; `stride` is a power of 2 >= 8.
                        unsafe { radix4_stage_avx_fma(re, im, stage, inverse) };
                    } else {
                        // SAFETY: `kernels.vector` verified AVX; `stride` is a power of 2 >= 8.
                        unsafe { radix4_stage_avx(re, im, stage, inverse) };
                    }
                    continue;
                }
                if stride == 4 {
                    if kernels.fma {
                        // SAFETY: `kernels.vector && kernels.fma` verified AVX+FMA; `stride == 4`.
                        unsafe { radix4_stage_sse4_fma(re, im, stage, inverse) };
                    } else {
                        // SAFETY: `kernels.vector` verified AVX (VEX-128 non-FMA, bit-exact with scalar).
                        unsafe { radix4_stage_sse4_avx(re, im, stage, inverse) };
                    }
                    continue;
                }
            }
            let _ = kernels;

            radix4_stage_scalar(re, im, stage, inverse);
        }
    }

    /// Unpacks a size-`B` forward complex DFT of even/odd packed real samples into
    /// bins `0..B` of the size-`2B` real DFT (bin 0 imaginary is 0; Nyquist omitted).
    #[inline]
    fn unpack_rfft(
        &self,
        z_re: &[f32],
        z_im: &[f32],
        out_re: &mut [f32],
        out_im: &mut [f32],
        kernels: FloatKernels,
    ) {
        let b = self.fft_size;
        out_re[0] = z_re[0] + z_im[0];
        out_im[0] = 0.0;
        let wr_tab = &self.rfft_cos;
        let wi_tab = &self.rfft_sin;
        let mut k = 1usize;
        #[cfg(target_arch = "x86_64")]
        if kernels.vector && b >= 16 && larp_simd::cpu().avx2 {
            if kernels.fma {
                // SAFETY: `kernels.vector && kernels.fma` + `avx2` verified; `b >= 16`.
                k = unsafe { unpack_rfft_avx2_fma(z_re, z_im, wr_tab, wi_tab, out_re, out_im, b) };
            } else {
                // SAFETY: `kernels.vector` + `avx2` verified; non-FMA is bit-exact with scalar.
                k = unsafe { unpack_rfft_avx2(z_re, z_im, wr_tab, wi_tab, out_re, out_im, b) };
            }
        }
        let _ = kernels;
        while k < b {
            let bk = b - k;
            let (ar, ai) = (z_re[k], z_im[k]);
            let (br, bi) = (z_re[bk], z_im[bk]);
            let zer = 0.5 * (ar + br);
            let zei = 0.5 * (ai - bi);
            let zor = 0.5 * (ai + bi);
            let zoi = 0.5 * (br - ar);
            let (wr, wi) = (wr_tab[k], wi_tab[k]);
            out_re[k] = zer + (wr * zor - wi * zoi);
            out_im[k] = zei + (wr * zoi + wi * zor);
            k += 1;
        }
    }

    /// Packs bins `0..B` of a conjugate-symmetric size-`2B` real spectrum (with
    /// `Im(Y[0]) = 0` and real Nyquist `y_nyq = Y[B]`) into a size-`B` complex
    /// spectrum `2U` whose unscaled size-`B` inverse DFT produces `u[m] = y[2m] + i*y[2m+1]`,
    /// writing directly into `perm` order so `run_permuted` avoids an extra copy.
    #[inline]
    fn pack_irfft_permuted(
        &self,
        y_re: &[f32],
        y_im: &[f32],
        y_nyq: f32,
        u_re: &mut [f32],
        u_im: &mut [f32],
        kernels: FloatKernels,
    ) {
        let b = self.fft_size;
        let mut raw_re_u = [std::mem::MaybeUninit::<f32>::uninit(); MAX_HALF_FFT];
        let mut raw_im_u = [std::mem::MaybeUninit::<f32>::uninit(); MAX_HALF_FFT];
        // SAFETY: `raw_re[..b]` and `raw_im[..b]` are written completely (`0` and `1..b`) before reading.
        let raw_re = unsafe { std::slice::from_raw_parts_mut(raw_re_u.as_mut_ptr().cast::<f32>(), b) };
        let raw_im = unsafe { std::slice::from_raw_parts_mut(raw_im_u.as_mut_ptr().cast::<f32>(), b) };
        raw_re[0] = y_re[0] + y_nyq;
        raw_im[0] = y_re[0] - y_nyq;
        let wr_tab = &self.rfft_cos;
        let wi_tab = &self.rfft_sin;
        let mut k = 1usize;
        #[cfg(target_arch = "x86_64")]
        if kernels.vector && b >= 16 && larp_simd::cpu().avx2 {
            if kernels.fma {
                // SAFETY: `kernels.vector && kernels.fma` + `avx2` verified; `b >= 16`.
                k = unsafe {
                    pack_irfft_avx2_fma(y_re, y_im, wr_tab, wi_tab, raw_re, raw_im, b)
                };
            } else {
                // SAFETY: `kernels.vector` + `avx2` verified; non-FMA is bit-exact with scalar.
                k = unsafe {
                    pack_irfft_avx2(y_re, y_im, wr_tab, wi_tab, raw_re, raw_im, b)
                };
            }
        }
        let _ = kernels;
        while k < b {
            let bk = b - k;
            let (ar, ai) = (y_re[k], y_im[k]);
            let (br, bi) = (y_re[bk], y_im[bk]);
            let sr = ar + br;
            let si = ai - bi;
            let dr = ar - br;
            let di = ai + bi;
            let (wr, wi) = (wr_tab[k], wi_tab[k]);
            raw_re[k] = sr + (wi * dr - wr * di);
            raw_im[k] = si + (wr * dr + wi * di);
            k += 1;
        }
        self.apply_perm(raw_re, raw_im, u_re, u_im, kernels.vector);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::incompatible_msrv)]
unsafe fn apply_perm_avx512(
    perm_i32: &[i32],
    src_re: *const f32,
    src_im: *const f32,
    dst_re: *mut f32,
    dst_im: *mut f32,
    n: usize,
) {
    use std::arch::x86_64::*;
    let idx_ptr = perm_i32.as_ptr();
    let mut dst = 0usize;
    while dst < n {
        unsafe {
            let idx = _mm512_loadu_si512(idx_ptr.add(dst).cast());
            let vr = _mm512_i32gather_ps::<4>(idx, src_re.cast());
            let vi = _mm512_i32gather_ps::<4>(idx, src_im.cast());
            _mm512_storeu_ps(dst_re.add(dst), vr);
            _mm512_storeu_ps(dst_im.add(dst), vi);
        }
        dst += 16;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_perm_avx2(
    perm_i32: &[i32],
    src_re: *const f32,
    src_im: *const f32,
    dst_re: *mut f32,
    dst_im: *mut f32,
    n: usize,
) {
    use std::arch::x86_64::*;
    let idx_ptr = perm_i32.as_ptr();
    let mut dst = 0usize;
    while dst < n {
        unsafe {
            let idx = _mm256_loadu_si256(idx_ptr.add(dst).cast());
            let vr = _mm256_i32gather_ps::<4>(src_re, idx);
            let vi = _mm256_i32gather_ps::<4>(src_im, idx);
            _mm256_storeu_ps(dst_re.add(dst), vr);
            _mm256_storeu_ps(dst_im.add(dst), vi);
        }
        dst += 8;
    }
}

/// Bit-exact non-FMA AVX2 `unpack_rfft` (`k = 1..b-7`, returning next scalar `k`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn unpack_rfft_avx2(
    z_re: &[f32],
    z_im: &[f32],
    wr_tab: &[f32],
    wi_tab: &[f32],
    out_re: &mut [f32],
    out_im: &mut [f32],
    b: usize,
) -> usize {
    use std::arch::x86_64::*;
    let rev = _mm256_set_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let half = _mm256_set1_ps(0.5);
    let zr = z_re.as_ptr();
    let zi = z_im.as_ptr();
    let wrp = wr_tab.as_ptr();
    let wip = wi_tab.as_ptr();
    let orp = out_re.as_mut_ptr();
    let oip = out_im.as_mut_ptr();
    let mut k = 1usize;
    while k + 8 <= b {
        let rev_off = b - k - 7;
        unsafe {
            let ar = _mm256_loadu_ps(zr.add(k));
            let ai = _mm256_loadu_ps(zi.add(k));
            let br = _mm256_permutevar8x32_ps(_mm256_loadu_ps(zr.add(rev_off)), rev);
            let bi = _mm256_permutevar8x32_ps(_mm256_loadu_ps(zi.add(rev_off)), rev);
            let zer = _mm256_mul_ps(half, _mm256_add_ps(ar, br));
            let zei = _mm256_mul_ps(half, _mm256_sub_ps(ai, bi));
            let zor = _mm256_mul_ps(half, _mm256_add_ps(ai, bi));
            let zoi = _mm256_mul_ps(half, _mm256_sub_ps(br, ar));
            let wr = _mm256_loadu_ps(wrp.add(k));
            let wi = _mm256_loadu_ps(wip.add(k));
            let tr = _mm256_sub_ps(_mm256_mul_ps(wr, zor), _mm256_mul_ps(wi, zoi));
            let ti = _mm256_add_ps(_mm256_mul_ps(wr, zoi), _mm256_mul_ps(wi, zor));
            _mm256_storeu_ps(orp.add(k), _mm256_add_ps(zer, tr));
            _mm256_storeu_ps(oip.add(k), _mm256_add_ps(zei, ti));
        }
        k += 8;
    }
    k
}

/// Fused AVX2+FMA `unpack_rfft` (`k = 1..b-7`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn unpack_rfft_avx2_fma(
    z_re: &[f32],
    z_im: &[f32],
    wr_tab: &[f32],
    wi_tab: &[f32],
    out_re: &mut [f32],
    out_im: &mut [f32],
    b: usize,
) -> usize {
    use std::arch::x86_64::*;
    let rev = _mm256_set_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let half = _mm256_set1_ps(0.5);
    let zr = z_re.as_ptr();
    let zi = z_im.as_ptr();
    let wrp = wr_tab.as_ptr();
    let wip = wi_tab.as_ptr();
    let orp = out_re.as_mut_ptr();
    let oip = out_im.as_mut_ptr();
    let mut k = 1usize;
    while k + 8 <= b {
        let rev_off = b - k - 7;
        unsafe {
            let ar = _mm256_loadu_ps(zr.add(k));
            let ai = _mm256_loadu_ps(zi.add(k));
            let br = _mm256_permutevar8x32_ps(_mm256_loadu_ps(zr.add(rev_off)), rev);
            let bi = _mm256_permutevar8x32_ps(_mm256_loadu_ps(zi.add(rev_off)), rev);
            let zer = _mm256_mul_ps(half, _mm256_add_ps(ar, br));
            let zei = _mm256_mul_ps(half, _mm256_sub_ps(ai, bi));
            let zor = _mm256_mul_ps(half, _mm256_add_ps(ai, bi));
            let zoi = _mm256_mul_ps(half, _mm256_sub_ps(br, ar));
            let wr = _mm256_loadu_ps(wrp.add(k));
            let wi = _mm256_loadu_ps(wip.add(k));
            let tr = _mm256_fmsub_ps(wr, zor, _mm256_mul_ps(wi, zoi));
            let ti = _mm256_fmadd_ps(wr, zoi, _mm256_mul_ps(wi, zor));
            _mm256_storeu_ps(orp.add(k), _mm256_add_ps(zer, tr));
            _mm256_storeu_ps(oip.add(k), _mm256_add_ps(zei, ti));
        }
        k += 8;
    }
    k
}

/// Bit-exact non-FMA AVX2 `pack_irfft` (`k = 1..b-7`, returning next scalar `k`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_irfft_avx2(
    y_re: &[f32],
    y_im: &[f32],
    wr_tab: &[f32],
    wi_tab: &[f32],
    raw_re: &mut [f32],
    raw_im: &mut [f32],
    b: usize,
) -> usize {
    use std::arch::x86_64::*;
    let rev = _mm256_set_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let yr = y_re.as_ptr();
    let yi = y_im.as_ptr();
    let wrp = wr_tab.as_ptr();
    let wip = wi_tab.as_ptr();
    let rrp = raw_re.as_mut_ptr();
    let rip = raw_im.as_mut_ptr();
    let mut k = 1usize;
    while k + 8 <= b {
        let rev_off = b - k - 7;
        unsafe {
            let ar = _mm256_loadu_ps(yr.add(k));
            let ai = _mm256_loadu_ps(yi.add(k));
            let br = _mm256_permutevar8x32_ps(_mm256_loadu_ps(yr.add(rev_off)), rev);
            let bi = _mm256_permutevar8x32_ps(_mm256_loadu_ps(yi.add(rev_off)), rev);
            let sr = _mm256_add_ps(ar, br);
            let si = _mm256_sub_ps(ai, bi);
            let dr = _mm256_sub_ps(ar, br);
            let di = _mm256_add_ps(ai, bi);
            let wr = _mm256_loadu_ps(wrp.add(k));
            let wi = _mm256_loadu_ps(wip.add(k));
            let tr = _mm256_sub_ps(_mm256_mul_ps(wi, dr), _mm256_mul_ps(wr, di));
            let ti = _mm256_add_ps(_mm256_mul_ps(wr, dr), _mm256_mul_ps(wi, di));
            _mm256_storeu_ps(rrp.add(k), _mm256_add_ps(sr, tr));
            _mm256_storeu_ps(rip.add(k), _mm256_add_ps(si, ti));
        }
        k += 8;
    }
    k
}

/// Fused AVX2+FMA `pack_irfft` (`k = 1..b-7`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn pack_irfft_avx2_fma(
    y_re: &[f32],
    y_im: &[f32],
    wr_tab: &[f32],
    wi_tab: &[f32],
    raw_re: &mut [f32],
    raw_im: &mut [f32],
    b: usize,
) -> usize {
    use std::arch::x86_64::*;
    let rev = _mm256_set_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let yr = y_re.as_ptr();
    let yi = y_im.as_ptr();
    let wrp = wr_tab.as_ptr();
    let wip = wi_tab.as_ptr();
    let rrp = raw_re.as_mut_ptr();
    let rip = raw_im.as_mut_ptr();
    let mut k = 1usize;
    while k + 8 <= b {
        let rev_off = b - k - 7;
        unsafe {
            let ar = _mm256_loadu_ps(yr.add(k));
            let ai = _mm256_loadu_ps(yi.add(k));
            let br = _mm256_permutevar8x32_ps(_mm256_loadu_ps(yr.add(rev_off)), rev);
            let bi = _mm256_permutevar8x32_ps(_mm256_loadu_ps(yi.add(rev_off)), rev);
            let sr = _mm256_add_ps(ar, br);
            let si = _mm256_sub_ps(ai, bi);
            let dr = _mm256_sub_ps(ar, br);
            let di = _mm256_add_ps(ai, bi);
            let wr = _mm256_loadu_ps(wrp.add(k));
            let wi = _mm256_loadu_ps(wip.add(k));
            let tr = _mm256_fmsub_ps(wi, dr, _mm256_mul_ps(wr, di));
            let ti = _mm256_fmadd_ps(wr, dr, _mm256_mul_ps(wi, di));
            _mm256_storeu_ps(rrp.add(k), _mm256_add_ps(sr, tr));
            _mm256_storeu_ps(rip.add(k), _mm256_add_ps(si, ti));
        }
        k += 8;
    }
    k
}

#[inline]
fn radix4_stage_scalar(re: &mut [f32], im: &mut [f32], stage: &StageTwiddles, inverse: bool) {
    let n = re.len();
    let s = stage.stride;
    let m = 4 * s;
    let inv = usize::from(inverse);
    let (w1i_tab, w2i_tab, w3i_tab) = (&stage.w1_im[inv], &stage.w2_im[inv], &stage.w3_im[inv]);
    let mut start = 0;
    while start < n {
        for k in 0..s {
            let (i0, i1, i2, i3) = (start + k, start + k + s, start + k + 2 * s, start + k + 3 * s);
            let (t0r, t0i) = (re[i0], im[i0]);

            let (w1r, w1i) = (stage.w1_re[k], w1i_tab[k]);
            let (a1r, a1i) = (re[i1], im[i1]);
            let t1r = a1r * w1r - a1i * w1i;
            let t1i = a1r * w1i + a1i * w1r;

            let (w2r, w2i) = (stage.w2_re[k], w2i_tab[k]);
            let (a2r, a2i) = (re[i2], im[i2]);
            let t2r = a2r * w2r - a2i * w2i;
            let t2i = a2r * w2i + a2i * w2r;

            let (w3r, w3i) = (stage.w3_re[k], w3i_tab[k]);
            let (a3r, a3i) = (re[i3], im[i3]);
            let t3r = a3r * w3r - a3i * w3i;
            let t3i = a3r * w3i + a3i * w3r;

            let (u0r, u0i) = (t0r + t2r, t0i + t2i);
            let (u1r, u1i) = (t0r - t2r, t0i - t2i);
            let (u2r, u2i) = (t1r + t3r, t1i + t3i);
            let (u3r, u3i) = (t1r - t3r, t1i - t3i);

            re[i0] = u0r + u2r;
            im[i0] = u0i + u2i;
            re[i2] = u0r - u2r;
            im[i2] = u0i - u2i;
            if inverse {
                re[i1] = u1r - u3i;
                im[i1] = u1i + u3r;
                re[i3] = u1r + u3i;
                im[i3] = u1i - u3r;
            } else {
                re[i1] = u1r + u3i;
                im[i1] = u1i - u3r;
                re[i3] = u1r - u3i;
                im[i3] = u1i + u3r;
            }
        }
        start += m;
    }
}

/// Non-FMA VEX-128 `stride == 4` radix-4 stage matching `radix4_stage_scalar` bit-for-bit.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn radix4_stage_sse4_avx(re: &mut [f32], im: &mut [f32], stage: &StageTwiddles, inverse: bool) {
    use std::arch::x86_64::*;

    let n = re.len();
    let inv = usize::from(inverse);
    let re_ptr = re.as_mut_ptr();
    let im_ptr = im.as_mut_ptr();
    unsafe {
        let w1r = _mm_loadu_ps(stage.w1_re.as_ptr());
        let w1i = _mm_loadu_ps(stage.w1_im[inv].as_ptr());
        let w2r = _mm_loadu_ps(stage.w2_re.as_ptr());
        let w2i = _mm_loadu_ps(stage.w2_im[inv].as_ptr());
        let w3r = _mm_loadu_ps(stage.w3_re.as_ptr());
        let w3i = _mm_loadu_ps(stage.w3_im[inv].as_ptr());

        let mut start = 0usize;
        while start < n {
            let p0 = start;
            let p1 = start + 4;
            let p2 = start + 8;
            let p3 = start + 12;

            let t0r = _mm_loadu_ps(re_ptr.add(p0));
            let t0i = _mm_loadu_ps(im_ptr.add(p0));
            let a1r = _mm_loadu_ps(re_ptr.add(p1));
            let a1i = _mm_loadu_ps(im_ptr.add(p1));
            let t1r = _mm_sub_ps(_mm_mul_ps(a1r, w1r), _mm_mul_ps(a1i, w1i));
            let t1i = _mm_add_ps(_mm_mul_ps(a1r, w1i), _mm_mul_ps(a1i, w1r));

            let a2r = _mm_loadu_ps(re_ptr.add(p2));
            let a2i = _mm_loadu_ps(im_ptr.add(p2));
            let t2r = _mm_sub_ps(_mm_mul_ps(a2r, w2r), _mm_mul_ps(a2i, w2i));
            let t2i = _mm_add_ps(_mm_mul_ps(a2r, w2i), _mm_mul_ps(a2i, w2r));

            let a3r = _mm_loadu_ps(re_ptr.add(p3));
            let a3i = _mm_loadu_ps(im_ptr.add(p3));
            let t3r = _mm_sub_ps(_mm_mul_ps(a3r, w3r), _mm_mul_ps(a3i, w3i));
            let t3i = _mm_add_ps(_mm_mul_ps(a3r, w3i), _mm_mul_ps(a3i, w3r));

            let u0r = _mm_add_ps(t0r, t2r);
            let u0i = _mm_add_ps(t0i, t2i);
            let u1r = _mm_sub_ps(t0r, t2r);
            let u1i = _mm_sub_ps(t0i, t2i);
            let u2r = _mm_add_ps(t1r, t3r);
            let u2i = _mm_add_ps(t1i, t3i);
            let u3r = _mm_sub_ps(t1r, t3r);
            let u3i = _mm_sub_ps(t1i, t3i);

            _mm_storeu_ps(re_ptr.add(p0), _mm_add_ps(u0r, u2r));
            _mm_storeu_ps(im_ptr.add(p0), _mm_add_ps(u0i, u2i));
            _mm_storeu_ps(re_ptr.add(p2), _mm_sub_ps(u0r, u2r));
            _mm_storeu_ps(im_ptr.add(p2), _mm_sub_ps(u0i, u2i));
            if inverse {
                _mm_storeu_ps(re_ptr.add(p1), _mm_sub_ps(u1r, u3i));
                _mm_storeu_ps(im_ptr.add(p1), _mm_add_ps(u1i, u3r));
                _mm_storeu_ps(re_ptr.add(p3), _mm_add_ps(u1r, u3i));
                _mm_storeu_ps(im_ptr.add(p3), _mm_sub_ps(u1i, u3r));
            } else {
                _mm_storeu_ps(re_ptr.add(p1), _mm_add_ps(u1r, u3i));
                _mm_storeu_ps(im_ptr.add(p1), _mm_sub_ps(u1i, u3r));
                _mm_storeu_ps(re_ptr.add(p3), _mm_sub_ps(u1r, u3i));
                _mm_storeu_ps(im_ptr.add(p3), _mm_add_ps(u1i, u3r));
            }
            start += 16;
        }
    }
}

/// Fused VEX-128+FMA `stride == 4` radix-4 stage (twiddles hoisted in XMM registers).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
unsafe fn radix4_stage_sse4_fma(re: &mut [f32], im: &mut [f32], stage: &StageTwiddles, inverse: bool) {
    use std::arch::x86_64::*;

    let n = re.len();
    let re_ptr = re.as_mut_ptr();
    let im_ptr = im.as_mut_ptr();
    unsafe {
        let w1r = _mm_loadu_ps(stage.w1_re.as_ptr());
        let w1i = _mm_loadu_ps(stage.w1_im[0].as_ptr());
        let w2r = _mm_loadu_ps(stage.w2_re.as_ptr());
        let w2i = _mm_loadu_ps(stage.w2_im[0].as_ptr());
        let w3r = _mm_loadu_ps(stage.w3_re.as_ptr());
        let w3i = _mm_loadu_ps(stage.w3_im[0].as_ptr());

        let mut start = 0usize;
        if inverse {
            while start < n {
                let (p0, p1, p2, p3) = (start, start + 4, start + 8, start + 12);
                let t0r = _mm_loadu_ps(re_ptr.add(p0));
                let t0i = _mm_loadu_ps(im_ptr.add(p0));
                let a1r = _mm_loadu_ps(re_ptr.add(p1));
                let a1i = _mm_loadu_ps(im_ptr.add(p1));
                let t1r = _mm_fmadd_ps(a1r, w1r, _mm_mul_ps(a1i, w1i));
                let t1i = _mm_fmsub_ps(a1i, w1r, _mm_mul_ps(a1r, w1i));
                let a2r = _mm_loadu_ps(re_ptr.add(p2));
                let a2i = _mm_loadu_ps(im_ptr.add(p2));
                let t2r = _mm_fmadd_ps(a2r, w2r, _mm_mul_ps(a2i, w2i));
                let t2i = _mm_fmsub_ps(a2i, w2r, _mm_mul_ps(a2r, w2i));
                let a3r = _mm_loadu_ps(re_ptr.add(p3));
                let a3i = _mm_loadu_ps(im_ptr.add(p3));
                let t3r = _mm_fmadd_ps(a3r, w3r, _mm_mul_ps(a3i, w3i));
                let t3i = _mm_fmsub_ps(a3i, w3r, _mm_mul_ps(a3r, w3i));

                let u0r = _mm_add_ps(t0r, t2r);
                let u0i = _mm_add_ps(t0i, t2i);
                let u1r = _mm_sub_ps(t0r, t2r);
                let u1i = _mm_sub_ps(t0i, t2i);
                let u2r = _mm_add_ps(t1r, t3r);
                let u2i = _mm_add_ps(t1i, t3i);
                let u3r = _mm_sub_ps(t1r, t3r);
                let u3i = _mm_sub_ps(t1i, t3i);

                _mm_storeu_ps(re_ptr.add(p0), _mm_add_ps(u0r, u2r));
                _mm_storeu_ps(im_ptr.add(p0), _mm_add_ps(u0i, u2i));
                _mm_storeu_ps(re_ptr.add(p2), _mm_sub_ps(u0r, u2r));
                _mm_storeu_ps(im_ptr.add(p2), _mm_sub_ps(u0i, u2i));
                _mm_storeu_ps(re_ptr.add(p1), _mm_sub_ps(u1r, u3i));
                _mm_storeu_ps(im_ptr.add(p1), _mm_add_ps(u1i, u3r));
                _mm_storeu_ps(re_ptr.add(p3), _mm_add_ps(u1r, u3i));
                _mm_storeu_ps(im_ptr.add(p3), _mm_sub_ps(u1i, u3r));
                start += 16;
            }
        } else {
            while start < n {
                let (p0, p1, p2, p3) = (start, start + 4, start + 8, start + 12);
                let t0r = _mm_loadu_ps(re_ptr.add(p0));
                let t0i = _mm_loadu_ps(im_ptr.add(p0));
                let a1r = _mm_loadu_ps(re_ptr.add(p1));
                let a1i = _mm_loadu_ps(im_ptr.add(p1));
                let t1r = _mm_fmsub_ps(a1r, w1r, _mm_mul_ps(a1i, w1i));
                let t1i = _mm_fmadd_ps(a1r, w1i, _mm_mul_ps(a1i, w1r));
                let a2r = _mm_loadu_ps(re_ptr.add(p2));
                let a2i = _mm_loadu_ps(im_ptr.add(p2));
                let t2r = _mm_fmsub_ps(a2r, w2r, _mm_mul_ps(a2i, w2i));
                let t2i = _mm_fmadd_ps(a2r, w2i, _mm_mul_ps(a2i, w2r));
                let a3r = _mm_loadu_ps(re_ptr.add(p3));
                let a3i = _mm_loadu_ps(im_ptr.add(p3));
                let t3r = _mm_fmsub_ps(a3r, w3r, _mm_mul_ps(a3i, w3i));
                let t3i = _mm_fmadd_ps(a3r, w3i, _mm_mul_ps(a3i, w3r));

                let u0r = _mm_add_ps(t0r, t2r);
                let u0i = _mm_add_ps(t0i, t2i);
                let u1r = _mm_sub_ps(t0r, t2r);
                let u1i = _mm_sub_ps(t0i, t2i);
                let u2r = _mm_add_ps(t1r, t3r);
                let u2i = _mm_add_ps(t1i, t3i);
                let u3r = _mm_sub_ps(t1r, t3r);
                let u3i = _mm_sub_ps(t1i, t3i);

                _mm_storeu_ps(re_ptr.add(p0), _mm_add_ps(u0r, u2r));
                _mm_storeu_ps(im_ptr.add(p0), _mm_add_ps(u0i, u2i));
                _mm_storeu_ps(re_ptr.add(p2), _mm_sub_ps(u0r, u2r));
                _mm_storeu_ps(im_ptr.add(p2), _mm_sub_ps(u0i, u2i));
                _mm_storeu_ps(re_ptr.add(p1), _mm_add_ps(u1r, u3i));
                _mm_storeu_ps(im_ptr.add(p1), _mm_sub_ps(u1i, u3r));
                _mm_storeu_ps(re_ptr.add(p3), _mm_sub_ps(u1r, u3i));
                _mm_storeu_ps(im_ptr.add(p3), _mm_add_ps(u1i, u3r));
                start += 16;
            }
        }
    }
}

/// Fused 16-wide AVX-512F+FMA radix-4 stage for `stride >= 16`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[allow(clippy::incompatible_msrv)]
unsafe fn radix4_stage_avx512_fma(re: &mut [f32], im: &mut [f32], stage: &StageTwiddles, inverse: bool) {
    use std::arch::x86_64::*;

    let n = re.len();
    let s = stage.stride;
    let m = 4 * s;
    let re_ptr = re.as_mut_ptr();
    let im_ptr = im.as_mut_ptr();
    let w1r_ptr = stage.w1_re.as_ptr();
    let w1i_ptr = stage.w1_im[0].as_ptr();
    let w2r_ptr = stage.w2_re.as_ptr();
    let w2i_ptr = stage.w2_im[0].as_ptr();
    let w3r_ptr = stage.w3_re.as_ptr();
    let w3i_ptr = stage.w3_im[0].as_ptr();

    let mut start = 0;
    if inverse {
        while start < n {
            let mut k = 0;
            while k < s {
                let p0 = start + k;
                let p1 = p0 + s;
                let p2 = p1 + s;
                let p3 = p2 + s;
                unsafe {
                    let t0r = _mm512_loadu_ps(re_ptr.add(p0));
                    let t0i = _mm512_loadu_ps(im_ptr.add(p0));
                    let a1r = _mm512_loadu_ps(re_ptr.add(p1));
                    let a1i = _mm512_loadu_ps(im_ptr.add(p1));
                    let w1r = _mm512_loadu_ps(w1r_ptr.add(k));
                    let w1i = _mm512_loadu_ps(w1i_ptr.add(k));
                    let t1r = _mm512_fmadd_ps(a1r, w1r, _mm512_mul_ps(a1i, w1i));
                    let t1i = _mm512_fmsub_ps(a1i, w1r, _mm512_mul_ps(a1r, w1i));

                    let a2r = _mm512_loadu_ps(re_ptr.add(p2));
                    let a2i = _mm512_loadu_ps(im_ptr.add(p2));
                    let w2r = _mm512_loadu_ps(w2r_ptr.add(k));
                    let w2i = _mm512_loadu_ps(w2i_ptr.add(k));
                    let t2r = _mm512_fmadd_ps(a2r, w2r, _mm512_mul_ps(a2i, w2i));
                    let t2i = _mm512_fmsub_ps(a2i, w2r, _mm512_mul_ps(a2r, w2i));

                    let a3r = _mm512_loadu_ps(re_ptr.add(p3));
                    let a3i = _mm512_loadu_ps(im_ptr.add(p3));
                    let w3r = _mm512_loadu_ps(w3r_ptr.add(k));
                    let w3i = _mm512_loadu_ps(w3i_ptr.add(k));
                    let t3r = _mm512_fmadd_ps(a3r, w3r, _mm512_mul_ps(a3i, w3i));
                    let t3i = _mm512_fmsub_ps(a3i, w3r, _mm512_mul_ps(a3r, w3i));

                    let u0r = _mm512_add_ps(t0r, t2r);
                    let u0i = _mm512_add_ps(t0i, t2i);
                    let u1r = _mm512_sub_ps(t0r, t2r);
                    let u1i = _mm512_sub_ps(t0i, t2i);
                    let u2r = _mm512_add_ps(t1r, t3r);
                    let u2i = _mm512_add_ps(t1i, t3i);
                    let u3r = _mm512_sub_ps(t1r, t3r);
                    let u3i = _mm512_sub_ps(t1i, t3i);

                    _mm512_storeu_ps(re_ptr.add(p0), _mm512_add_ps(u0r, u2r));
                    _mm512_storeu_ps(im_ptr.add(p0), _mm512_add_ps(u0i, u2i));
                    _mm512_storeu_ps(re_ptr.add(p2), _mm512_sub_ps(u0r, u2r));
                    _mm512_storeu_ps(im_ptr.add(p2), _mm512_sub_ps(u0i, u2i));
                    _mm512_storeu_ps(re_ptr.add(p1), _mm512_sub_ps(u1r, u3i));
                    _mm512_storeu_ps(im_ptr.add(p1), _mm512_add_ps(u1i, u3r));
                    _mm512_storeu_ps(re_ptr.add(p3), _mm512_add_ps(u1r, u3i));
                    _mm512_storeu_ps(im_ptr.add(p3), _mm512_sub_ps(u1i, u3r));
                }
                k += 16;
            }
            start += m;
        }
    } else {
        while start < n {
            let mut k = 0;
            while k < s {
                let p0 = start + k;
                let p1 = p0 + s;
                let p2 = p1 + s;
                let p3 = p2 + s;
                unsafe {
                    let t0r = _mm512_loadu_ps(re_ptr.add(p0));
                    let t0i = _mm512_loadu_ps(im_ptr.add(p0));
                    let a1r = _mm512_loadu_ps(re_ptr.add(p1));
                    let a1i = _mm512_loadu_ps(im_ptr.add(p1));
                    let w1r = _mm512_loadu_ps(w1r_ptr.add(k));
                    let w1i = _mm512_loadu_ps(w1i_ptr.add(k));
                    let t1r = _mm512_fmsub_ps(a1r, w1r, _mm512_mul_ps(a1i, w1i));
                    let t1i = _mm512_fmadd_ps(a1r, w1i, _mm512_mul_ps(a1i, w1r));

                    let a2r = _mm512_loadu_ps(re_ptr.add(p2));
                    let a2i = _mm512_loadu_ps(im_ptr.add(p2));
                    let w2r = _mm512_loadu_ps(w2r_ptr.add(k));
                    let w2i = _mm512_loadu_ps(w2i_ptr.add(k));
                    let t2r = _mm512_fmsub_ps(a2r, w2r, _mm512_mul_ps(a2i, w2i));
                    let t2i = _mm512_fmadd_ps(a2r, w2i, _mm512_mul_ps(a2i, w2r));

                    let a3r = _mm512_loadu_ps(re_ptr.add(p3));
                    let a3i = _mm512_loadu_ps(im_ptr.add(p3));
                    let w3r = _mm512_loadu_ps(w3r_ptr.add(k));
                    let w3i = _mm512_loadu_ps(w3i_ptr.add(k));
                    let t3r = _mm512_fmsub_ps(a3r, w3r, _mm512_mul_ps(a3i, w3i));
                    let t3i = _mm512_fmadd_ps(a3r, w3i, _mm512_mul_ps(a3i, w3r));

                    let u0r = _mm512_add_ps(t0r, t2r);
                    let u0i = _mm512_add_ps(t0i, t2i);
                    let u1r = _mm512_sub_ps(t0r, t2r);
                    let u1i = _mm512_sub_ps(t0i, t2i);
                    let u2r = _mm512_add_ps(t1r, t3r);
                    let u2i = _mm512_add_ps(t1i, t3i);
                    let u3r = _mm512_sub_ps(t1r, t3r);
                    let u3i = _mm512_sub_ps(t1i, t3i);

                    _mm512_storeu_ps(re_ptr.add(p0), _mm512_add_ps(u0r, u2r));
                    _mm512_storeu_ps(im_ptr.add(p0), _mm512_add_ps(u0i, u2i));
                    _mm512_storeu_ps(re_ptr.add(p2), _mm512_sub_ps(u0r, u2r));
                    _mm512_storeu_ps(im_ptr.add(p2), _mm512_sub_ps(u0i, u2i));
                    _mm512_storeu_ps(re_ptr.add(p1), _mm512_add_ps(u1r, u3i));
                    _mm512_storeu_ps(im_ptr.add(p1), _mm512_sub_ps(u1i, u3r));
                    _mm512_storeu_ps(re_ptr.add(p3), _mm512_sub_ps(u1r, u3i));
                    _mm512_storeu_ps(im_ptr.add(p3), _mm512_add_ps(u1i, u3r));
                }
                k += 16;
            }
            start += m;
        }
    }
}

/// Non-FMA AVX radix-4 stage matching `radix4_stage_scalar` bit-for-bit.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn radix4_stage_avx(re: &mut [f32], im: &mut [f32], stage: &StageTwiddles, inverse: bool) {
    use std::arch::x86_64::*;

    let n = re.len();
    let s = stage.stride;
    let m = 4 * s;
    let inv = usize::from(inverse);
    let re_ptr = re.as_mut_ptr();
    let im_ptr = im.as_mut_ptr();
    let w1r_ptr = stage.w1_re.as_ptr();
    let w1i_ptr = stage.w1_im[inv].as_ptr();
    let w2r_ptr = stage.w2_re.as_ptr();
    let w2i_ptr = stage.w2_im[inv].as_ptr();
    let w3r_ptr = stage.w3_re.as_ptr();
    let w3i_ptr = stage.w3_im[inv].as_ptr();

    let mut start = 0;
    while start < n {
        let mut k = 0;
        while k < s {
            let p0 = start + k;
            let p1 = p0 + s;
            let p2 = p1 + s;
            let p3 = p2 + s;
            unsafe {
                let t0r = _mm256_loadu_ps(re_ptr.add(p0));
                let t0i = _mm256_loadu_ps(im_ptr.add(p0));

                let a1r = _mm256_loadu_ps(re_ptr.add(p1));
                let a1i = _mm256_loadu_ps(im_ptr.add(p1));
                let w1r = _mm256_loadu_ps(w1r_ptr.add(k));
                let w1i = _mm256_loadu_ps(w1i_ptr.add(k));
                let t1r = _mm256_sub_ps(_mm256_mul_ps(a1r, w1r), _mm256_mul_ps(a1i, w1i));
                let t1i = _mm256_add_ps(_mm256_mul_ps(a1r, w1i), _mm256_mul_ps(a1i, w1r));

                let a2r = _mm256_loadu_ps(re_ptr.add(p2));
                let a2i = _mm256_loadu_ps(im_ptr.add(p2));
                let w2r = _mm256_loadu_ps(w2r_ptr.add(k));
                let w2i = _mm256_loadu_ps(w2i_ptr.add(k));
                let t2r = _mm256_sub_ps(_mm256_mul_ps(a2r, w2r), _mm256_mul_ps(a2i, w2i));
                let t2i = _mm256_add_ps(_mm256_mul_ps(a2r, w2i), _mm256_mul_ps(a2i, w2r));

                let a3r = _mm256_loadu_ps(re_ptr.add(p3));
                let a3i = _mm256_loadu_ps(im_ptr.add(p3));
                let w3r = _mm256_loadu_ps(w3r_ptr.add(k));
                let w3i = _mm256_loadu_ps(w3i_ptr.add(k));
                let t3r = _mm256_sub_ps(_mm256_mul_ps(a3r, w3r), _mm256_mul_ps(a3i, w3i));
                let t3i = _mm256_add_ps(_mm256_mul_ps(a3r, w3i), _mm256_mul_ps(a3i, w3r));

                let u0r = _mm256_add_ps(t0r, t2r);
                let u0i = _mm256_add_ps(t0i, t2i);
                let u1r = _mm256_sub_ps(t0r, t2r);
                let u1i = _mm256_sub_ps(t0i, t2i);
                let u2r = _mm256_add_ps(t1r, t3r);
                let u2i = _mm256_add_ps(t1i, t3i);
                let u3r = _mm256_sub_ps(t1r, t3r);
                let u3i = _mm256_sub_ps(t1i, t3i);

                _mm256_storeu_ps(re_ptr.add(p0), _mm256_add_ps(u0r, u2r));
                _mm256_storeu_ps(im_ptr.add(p0), _mm256_add_ps(u0i, u2i));
                _mm256_storeu_ps(re_ptr.add(p2), _mm256_sub_ps(u0r, u2r));
                _mm256_storeu_ps(im_ptr.add(p2), _mm256_sub_ps(u0i, u2i));
                if inverse {
                    _mm256_storeu_ps(re_ptr.add(p1), _mm256_sub_ps(u1r, u3i));
                    _mm256_storeu_ps(im_ptr.add(p1), _mm256_add_ps(u1i, u3r));
                    _mm256_storeu_ps(re_ptr.add(p3), _mm256_add_ps(u1r, u3i));
                    _mm256_storeu_ps(im_ptr.add(p3), _mm256_sub_ps(u1i, u3r));
                } else {
                    _mm256_storeu_ps(re_ptr.add(p1), _mm256_add_ps(u1r, u3i));
                    _mm256_storeu_ps(im_ptr.add(p1), _mm256_sub_ps(u1i, u3r));
                    _mm256_storeu_ps(re_ptr.add(p3), _mm256_sub_ps(u1r, u3i));
                    _mm256_storeu_ps(im_ptr.add(p3), _mm256_add_ps(u1i, u3r));
                }
            }
            k += 8;
        }
        start += m;
    }
}

/// Fused AVX+FMA radix-4 stage (default on FMA-capable x86-64 CPUs).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
unsafe fn radix4_stage_avx_fma(re: &mut [f32], im: &mut [f32], stage: &StageTwiddles, inverse: bool) {
    use std::arch::x86_64::*;

    let n = re.len();
    let s = stage.stride;
    let m = 4 * s;
    let re_ptr = re.as_mut_ptr();
    let im_ptr = im.as_mut_ptr();
    let w1r_ptr = stage.w1_re.as_ptr();
    let w1i_ptr = stage.w1_im[0].as_ptr();
    let w2r_ptr = stage.w2_re.as_ptr();
    let w2i_ptr = stage.w2_im[0].as_ptr();
    let w3r_ptr = stage.w3_re.as_ptr();
    let w3i_ptr = stage.w3_im[0].as_ptr();

    let mut start = 0;
    if inverse {
        while start < n {
            let mut k = 0;
            while k < s {
                let p0 = start + k;
                let p1 = p0 + s;
                let p2 = p1 + s;
                let p3 = p2 + s;
                unsafe {
                    let t0r = _mm256_loadu_ps(re_ptr.add(p0));
                    let t0i = _mm256_loadu_ps(im_ptr.add(p0));

                    let a1r = _mm256_loadu_ps(re_ptr.add(p1));
                    let a1i = _mm256_loadu_ps(im_ptr.add(p1));
                    let w1r = _mm256_loadu_ps(w1r_ptr.add(k));
                    let w1i = _mm256_loadu_ps(w1i_ptr.add(k));
                    let t1r = _mm256_fmadd_ps(a1r, w1r, _mm256_mul_ps(a1i, w1i));
                    let t1i = _mm256_fmsub_ps(a1i, w1r, _mm256_mul_ps(a1r, w1i));

                    let a2r = _mm256_loadu_ps(re_ptr.add(p2));
                    let a2i = _mm256_loadu_ps(im_ptr.add(p2));
                    let w2r = _mm256_loadu_ps(w2r_ptr.add(k));
                    let w2i = _mm256_loadu_ps(w2i_ptr.add(k));
                    let t2r = _mm256_fmadd_ps(a2r, w2r, _mm256_mul_ps(a2i, w2i));
                    let t2i = _mm256_fmsub_ps(a2i, w2r, _mm256_mul_ps(a2r, w2i));

                    let a3r = _mm256_loadu_ps(re_ptr.add(p3));
                    let a3i = _mm256_loadu_ps(im_ptr.add(p3));
                    let w3r = _mm256_loadu_ps(w3r_ptr.add(k));
                    let w3i = _mm256_loadu_ps(w3i_ptr.add(k));
                    let t3r = _mm256_fmadd_ps(a3r, w3r, _mm256_mul_ps(a3i, w3i));
                    let t3i = _mm256_fmsub_ps(a3i, w3r, _mm256_mul_ps(a3r, w3i));

                    let u0r = _mm256_add_ps(t0r, t2r);
                    let u0i = _mm256_add_ps(t0i, t2i);
                    let u1r = _mm256_sub_ps(t0r, t2r);
                    let u1i = _mm256_sub_ps(t0i, t2i);
                    let u2r = _mm256_add_ps(t1r, t3r);
                    let u2i = _mm256_add_ps(t1i, t3i);
                    let u3r = _mm256_sub_ps(t1r, t3r);
                    let u3i = _mm256_sub_ps(t1i, t3i);

                    _mm256_storeu_ps(re_ptr.add(p0), _mm256_add_ps(u0r, u2r));
                    _mm256_storeu_ps(im_ptr.add(p0), _mm256_add_ps(u0i, u2i));
                    _mm256_storeu_ps(re_ptr.add(p2), _mm256_sub_ps(u0r, u2r));
                    _mm256_storeu_ps(im_ptr.add(p2), _mm256_sub_ps(u0i, u2i));
                    _mm256_storeu_ps(re_ptr.add(p1), _mm256_sub_ps(u1r, u3i));
                    _mm256_storeu_ps(im_ptr.add(p1), _mm256_add_ps(u1i, u3r));
                    _mm256_storeu_ps(re_ptr.add(p3), _mm256_add_ps(u1r, u3i));
                    _mm256_storeu_ps(im_ptr.add(p3), _mm256_sub_ps(u1i, u3r));
                }
                k += 8;
            }
            start += m;
        }
    } else {
        while start < n {
            let mut k = 0;
            while k < s {
                let p0 = start + k;
                let p1 = p0 + s;
                let p2 = p1 + s;
                let p3 = p2 + s;
                unsafe {
                    let t0r = _mm256_loadu_ps(re_ptr.add(p0));
                    let t0i = _mm256_loadu_ps(im_ptr.add(p0));

                    let a1r = _mm256_loadu_ps(re_ptr.add(p1));
                    let a1i = _mm256_loadu_ps(im_ptr.add(p1));
                    let w1r = _mm256_loadu_ps(w1r_ptr.add(k));
                    let w1i = _mm256_loadu_ps(w1i_ptr.add(k));
                    let t1r = _mm256_fmsub_ps(a1r, w1r, _mm256_mul_ps(a1i, w1i));
                    let t1i = _mm256_fmadd_ps(a1r, w1i, _mm256_mul_ps(a1i, w1r));

                    let a2r = _mm256_loadu_ps(re_ptr.add(p2));
                    let a2i = _mm256_loadu_ps(im_ptr.add(p2));
                    let w2r = _mm256_loadu_ps(w2r_ptr.add(k));
                    let w2i = _mm256_loadu_ps(w2i_ptr.add(k));
                    let t2r = _mm256_fmsub_ps(a2r, w2r, _mm256_mul_ps(a2i, w2i));
                    let t2i = _mm256_fmadd_ps(a2r, w2i, _mm256_mul_ps(a2i, w2r));

                    let a3r = _mm256_loadu_ps(re_ptr.add(p3));
                    let a3i = _mm256_loadu_ps(im_ptr.add(p3));
                    let w3r = _mm256_loadu_ps(w3r_ptr.add(k));
                    let w3i = _mm256_loadu_ps(w3i_ptr.add(k));
                    let t3r = _mm256_fmsub_ps(a3r, w3r, _mm256_mul_ps(a3i, w3i));
                    let t3i = _mm256_fmadd_ps(a3r, w3i, _mm256_mul_ps(a3i, w3r));

                    let u0r = _mm256_add_ps(t0r, t2r);
                    let u0i = _mm256_add_ps(t0i, t2i);
                    let u1r = _mm256_sub_ps(t0r, t2r);
                    let u1i = _mm256_sub_ps(t0i, t2i);
                    let u2r = _mm256_add_ps(t1r, t3r);
                    let u2i = _mm256_add_ps(t1i, t3i);
                    let u3r = _mm256_sub_ps(t1r, t3r);
                    let u3i = _mm256_sub_ps(t1i, t3i);

                    _mm256_storeu_ps(re_ptr.add(p0), _mm256_add_ps(u0r, u2r));
                    _mm256_storeu_ps(im_ptr.add(p0), _mm256_add_ps(u0i, u2i));
                    _mm256_storeu_ps(re_ptr.add(p2), _mm256_sub_ps(u0r, u2r));
                    _mm256_storeu_ps(im_ptr.add(p2), _mm256_sub_ps(u0i, u2i));
                    _mm256_storeu_ps(re_ptr.add(p1), _mm256_add_ps(u1r, u3i));
                    _mm256_storeu_ps(im_ptr.add(p1), _mm256_sub_ps(u1i, u3r));
                    _mm256_storeu_ps(re_ptr.add(p3), _mm256_sub_ps(u1r, u3i));
                    _mm256_storeu_ps(im_ptr.add(p3), _mm256_add_ps(u1i, u3r));
                }
                k += 8;
            }
            start += m;
        }
    }
}

#[inline]
fn is_all_zero(samples: &[f32], vector: bool) -> bool {
    #[cfg(target_arch = "x86_64")]
    if vector && samples.len() >= 32 && larp_simd::cpu().avx2 {
        // SAFETY: `larp_simd::cpu().avx2` verified AVX2 at runtime.
        return unsafe { is_all_zero_avx2(samples) };
    }
    let _ = vector;
    samples.iter().all(|&s| s == 0.0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn is_all_zero_avx2(samples: &[f32]) -> bool {
    use std::arch::x86_64::*;
    let mask = _mm256_set1_epi32(0x7fff_ffff_u32 as i32);
    let ptr = samples.as_ptr().cast::<__m256i>();
    let n = samples.len();
    let mut i = 0;
    // Early-exit every 32 floats (128 B) so active audio skips scanning all 4 KiB
    // twice (once here and once in `deinterleave_finite_avx2`).
    while i + 32 <= n {
        unsafe {
            let v0 = _mm256_loadu_si256(ptr.add(i / 8));
            let v1 = _mm256_loadu_si256(ptr.add(i / 8 + 1));
            let v2 = _mm256_loadu_si256(ptr.add(i / 8 + 2));
            let v3 = _mm256_loadu_si256(ptr.add(i / 8 + 3));
            let acc = _mm256_or_si256(_mm256_or_si256(v0, v1), _mm256_or_si256(v2, v3));
            if _mm256_testz_si256(acc, mask) == 0 {
                return false;
            }
        }
        i += 32;
    }
    while i + 8 <= n {
        unsafe {
            let v = _mm256_loadu_si256(ptr.add(i / 8));
            if _mm256_testz_si256(v, mask) == 0 {
                return false;
            }
        }
        i += 8;
    }
    samples[i..].iter().all(|&s| s == 0.0)
}

#[allow(clippy::too_many_arguments)]
fn mac_scalar(
    h_re: &[f32],
    h_im: &[f32],
    x_re: &[f32],
    x_im: &[f32],
    pairs: &[(usize, usize, usize, usize)],
    yr: &mut [f32],
    yi: &mut [f32],
    b: usize,
) {
    zero_f32(yr);
    zero_f32(yi);
    for &(h_off, x_off, _, _) in pairs {
        let (hr, hi) = (&h_re[h_off..h_off + b], &h_im[h_off..h_off + b]);
        let (xr, xi) = (&x_re[x_off..x_off + b], &x_im[x_off..x_off + b]);
        for bin in 0..b {
            yr[bin] += xr[bin] * hr[bin] - xi[bin] * hi[bin];
            yi[bin] += xr[bin] * hi[bin] + xi[bin] * hr[bin];
        }
    }
}

/// 2-pair tiled non-FMA AVX complex MAC matching `mac_scalar` bit-for-bit.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
#[allow(clippy::too_many_arguments)]
unsafe fn mac_tiled_avx(
    h_re: &[f32],
    h_im: &[f32],
    x_re: &[f32],
    x_im: &[f32],
    pairs: &[(usize, usize, usize, usize)],
    yr: &mut [f32],
    yi: &mut [f32],
    b: usize,
) {
    use std::arch::x86_64::*;

    let hr_base = h_re.as_ptr();
    let hi_base = h_im.as_ptr();
    let xr_base = x_re.as_ptr();
    let xi_base = x_im.as_ptr();
    let sr = yr.as_mut_ptr();
    let si = yi.as_mut_ptr();

    let mut p_idx = 0;
    if pairs.len() >= 2 {
        let (h0, x0, _, _) = pairs[0];
        let (h1, x1, _, _) = pairs[1];
        let mut k = 0;
        while k < b {
            unsafe {
                let (hr0, hi0, xr0, xi0) = (
                    _mm256_loadu_ps(hr_base.add(h0 + k)),
                    _mm256_loadu_ps(hi_base.add(h0 + k)),
                    _mm256_loadu_ps(xr_base.add(x0 + k)),
                    _mm256_loadu_ps(xi_base.add(x0 + k)),
                );
                // Add into +0.0 first to preserve exact IEEE-754 sign of -0.0 like `mac_scalar`.
                let zero = _mm256_setzero_ps();
                let mut ar = _mm256_add_ps(
                    zero,
                    _mm256_sub_ps(_mm256_mul_ps(xr0, hr0), _mm256_mul_ps(xi0, hi0)),
                );
                let mut ai = _mm256_add_ps(
                    zero,
                    _mm256_add_ps(_mm256_mul_ps(xr0, hi0), _mm256_mul_ps(xi0, hr0)),
                );

                let (hr1, hi1, xr1, xi1) = (
                    _mm256_loadu_ps(hr_base.add(h1 + k)),
                    _mm256_loadu_ps(hi_base.add(h1 + k)),
                    _mm256_loadu_ps(xr_base.add(x1 + k)),
                    _mm256_loadu_ps(xi_base.add(x1 + k)),
                );
                ar = _mm256_add_ps(
                    ar,
                    _mm256_sub_ps(_mm256_mul_ps(xr1, hr1), _mm256_mul_ps(xi1, hi1)),
                );
                ai = _mm256_add_ps(
                    ai,
                    _mm256_add_ps(_mm256_mul_ps(xr1, hi1), _mm256_mul_ps(xi1, hr1)),
                );
                _mm256_storeu_ps(sr.add(k), ar);
                _mm256_storeu_ps(si.add(k), ai);
            }
            k += 8;
        }
        p_idx = 2;
    } else {
        zero_f32(yr);
        zero_f32(yi);
    }

    while p_idx + 2 <= pairs.len() {
        let (h0, x0, _, _) = pairs[p_idx];
        let (h1, x1, _, _) = pairs[p_idx + 1];
        let mut k = 0;
        while k < b {
            unsafe {
                let mut ar = _mm256_loadu_ps(sr.add(k));
                let mut ai = _mm256_loadu_ps(si.add(k));
                let (hr0, hi0, xr0, xi0) = (
                    _mm256_loadu_ps(hr_base.add(h0 + k)),
                    _mm256_loadu_ps(hi_base.add(h0 + k)),
                    _mm256_loadu_ps(xr_base.add(x0 + k)),
                    _mm256_loadu_ps(xi_base.add(x0 + k)),
                );
                ar = _mm256_add_ps(
                    ar,
                    _mm256_sub_ps(_mm256_mul_ps(xr0, hr0), _mm256_mul_ps(xi0, hi0)),
                );
                ai = _mm256_add_ps(
                    ai,
                    _mm256_add_ps(_mm256_mul_ps(xr0, hi0), _mm256_mul_ps(xi0, hr0)),
                );
                let (hr1, hi1, xr1, xi1) = (
                    _mm256_loadu_ps(hr_base.add(h1 + k)),
                    _mm256_loadu_ps(hi_base.add(h1 + k)),
                    _mm256_loadu_ps(xr_base.add(x1 + k)),
                    _mm256_loadu_ps(xi_base.add(x1 + k)),
                );
                ar = _mm256_add_ps(
                    ar,
                    _mm256_sub_ps(_mm256_mul_ps(xr1, hr1), _mm256_mul_ps(xi1, hi1)),
                );
                ai = _mm256_add_ps(
                    ai,
                    _mm256_add_ps(_mm256_mul_ps(xr1, hi1), _mm256_mul_ps(xi1, hr1)),
                );
                _mm256_storeu_ps(sr.add(k), ar);
                _mm256_storeu_ps(si.add(k), ai);
            }
            k += 8;
        }
        p_idx += 2;
    }

    while p_idx < pairs.len() {
        let (h0, x0, _, _) = pairs[p_idx];
        let mut k = 0;
        while k < b {
            unsafe {
                let mut ar = _mm256_loadu_ps(sr.add(k));
                let mut ai = _mm256_loadu_ps(si.add(k));
                let (hr0, hi0, xr0, xi0) = (
                    _mm256_loadu_ps(hr_base.add(h0 + k)),
                    _mm256_loadu_ps(hi_base.add(h0 + k)),
                    _mm256_loadu_ps(xr_base.add(x0 + k)),
                    _mm256_loadu_ps(xi_base.add(x0 + k)),
                );
                ar = _mm256_add_ps(
                    ar,
                    _mm256_sub_ps(_mm256_mul_ps(xr0, hr0), _mm256_mul_ps(xi0, hi0)),
                );
                ai = _mm256_add_ps(
                    ai,
                    _mm256_add_ps(_mm256_mul_ps(xr0, hi0), _mm256_mul_ps(xi0, hr0)),
                );
                _mm256_storeu_ps(sr.add(k), ar);
                _mm256_storeu_ps(si.add(k), ai);
            }
            k += 8;
        }
        p_idx += 1;
    }
}

/// Scoped RAII guard enabling x86-64 MXCSR Flush-To-Zero (FTZ, bit 15) and
/// Denormals-Are-Zero (DAZ, bit 6) strictly inside FMA audio convolution MAC
/// kernels so decaying reverb tails (`< 1e-38`, >600 dB below 24-bit PCM)
/// never trigger ~100-cycle Zen 4 subnormal microcode assist traps (`CPI = 8.93`).
#[cfg(target_arch = "x86_64")]
struct FtzDazGuard(u32);

#[cfg(target_arch = "x86_64")]
impl FtzDazGuard {
    const FTZ_DAZ: u32 = 0x8040;

    #[cold]
    #[inline(never)]
    unsafe fn write_mxcsr(val: u32) {
        // SAFETY: `ldmxcsr` is a standard SSE/x86-64 instruction; omitting
        // `pure`/`nomem` ensures LLVM never hoists FP ops across the MXCSR boundary.
        unsafe {
            core::arch::asm!("ldmxcsr [{}]", in(reg) &val, options(nostack, preserves_flags));
        }
    }

    #[inline(always)]
    unsafe fn enter() -> Self {
        let mut prev = 0u32;
        // SAFETY: `stmxcsr` is a standard SSE/x86-64 instruction; skip `ldmxcsr`
        // completely when FTZ+DAZ are already enabled on this thread.
        unsafe {
            core::arch::asm!("stmxcsr [{}]", in(reg) &mut prev, options(nostack, preserves_flags));
            if (prev & Self::FTZ_DAZ) != Self::FTZ_DAZ {
                Self::write_mxcsr(prev | Self::FTZ_DAZ);
            }
        }
        Self(prev)
    }
}

#[cfg(target_arch = "x86_64")]
impl Drop for FtzDazGuard {
    #[inline(always)]
    fn drop(&mut self) {
        if (self.0 & Self::FTZ_DAZ) != Self::FTZ_DAZ {
            // SAFETY: restores exact caller MXCSR state only when modified on entry.
            unsafe { Self::write_mxcsr(self.0) };
        }
    }
}

/// 64-byte-aligned 16-float cache line backing `h_tiled`, `x_re`, `x_im` so
/// AVX-512F `_mm512_load_ps` never splits a 64-byte cache line.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct AlignedLine([f32; 16]);

struct AlignedF32Buf {
    lines: Vec<AlignedLine>,
    len: usize,
}

impl AlignedF32Buf {
    fn zeroed(len: usize) -> Self {
        let n_lines = len.div_ceil(16);
        Self {
            lines: vec![AlignedLine([0.0; 16]); n_lines],
            len,
        }
    }
}

impl std::ops::Deref for AlignedF32Buf {
    type Target = [f32];
    #[inline(always)]
    fn deref(&self) -> &[f32] {
        // SAFETY: `lines` has `>= len` contiguous initialized `f32` elements.
        unsafe { std::slice::from_raw_parts(self.lines.as_ptr().cast::<f32>(), self.len) }
    }
}

impl std::ops::DerefMut for AlignedF32Buf {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [f32] {
        // SAFETY: `lines` has `>= len` contiguous initialized `f32` elements.
        unsafe { std::slice::from_raw_parts_mut(self.lines.as_mut_ptr().cast::<f32>(), self.len) }
    }
}

#[repr(C, align(64))]
struct AlignedHalfFft([std::mem::MaybeUninit<f32>; MAX_HALF_FFT]);

/// Bin-tiled fused AVX+FMA complex MAC: keeps 16 bins (`ar0/ai0/ar1/ai1`) in YMM
/// registers across all active partitions, eliminating intermediate `yr/yi` loads/stores.
/// Caller (`Convolver::process_with`) establishes FTZ+DAZ via [`FtzDazGuard`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn mac_tiled_avx_fma(
    h_re: &[f32],
    h_im: &[f32],
    x_re: &[f32],
    x_im: &[f32],
    pairs: &[(usize, usize, usize, usize)],
    yr: &mut [f32],
    yi: &mut [f32],
    b: usize,
) {
    use std::arch::x86_64::*;

    if pairs.is_empty() {
        zero_f32(yr);
        zero_f32(yi);
        return;
    }

    let hr_base = h_re.as_ptr();
    let hi_base = h_im.as_ptr();
    let xr_base = x_re.as_ptr();
    let xi_base = x_im.as_ptr();
    let sr = yr.as_mut_ptr();
    let si = yi.as_mut_ptr();
    let (h_first, x_first, _, _) = pairs[0];
    let rest = &pairs[1..];

    let mut k = 0;
    while k + 16 <= b {
        unsafe {
            let hr0 = _mm256_loadu_ps(hr_base.add(h_first + k));
            let hi0 = _mm256_loadu_ps(hi_base.add(h_first + k));
            let xr0 = _mm256_loadu_ps(xr_base.add(x_first + k));
            let xi0 = _mm256_loadu_ps(xi_base.add(x_first + k));
            let mut ar0 = _mm256_fnmadd_ps(xi0, hi0, _mm256_mul_ps(xr0, hr0));
            let mut ai0 = _mm256_fmadd_ps(xi0, hr0, _mm256_mul_ps(xr0, hi0));

            let hr1 = _mm256_loadu_ps(hr_base.add(h_first + k + 8));
            let hi1 = _mm256_loadu_ps(hi_base.add(h_first + k + 8));
            let xr1 = _mm256_loadu_ps(xr_base.add(x_first + k + 8));
            let xi1 = _mm256_loadu_ps(xi_base.add(x_first + k + 8));
            let mut ar1 = _mm256_fnmadd_ps(xi1, hi1, _mm256_mul_ps(xr1, hr1));
            let mut ai1 = _mm256_fmadd_ps(xi1, hr1, _mm256_mul_ps(xr1, hi1));

            for &(hp, xp, _, _) in rest {
                let hr0 = _mm256_loadu_ps(hr_base.add(hp + k));
                let hi0 = _mm256_loadu_ps(hi_base.add(hp + k));
                let xr0 = _mm256_loadu_ps(xr_base.add(xp + k));
                let xi0 = _mm256_loadu_ps(xi_base.add(xp + k));
                ar0 = _mm256_fmadd_ps(xr0, hr0, ar0);
                ai0 = _mm256_fmadd_ps(xr0, hi0, ai0);
                ar0 = _mm256_fnmadd_ps(xi0, hi0, ar0);
                ai0 = _mm256_fmadd_ps(xi0, hr0, ai0);

                let hr1 = _mm256_loadu_ps(hr_base.add(hp + k + 8));
                let hi1 = _mm256_loadu_ps(hi_base.add(hp + k + 8));
                let xr1 = _mm256_loadu_ps(xr_base.add(xp + k + 8));
                let xi1 = _mm256_loadu_ps(xi_base.add(xp + k + 8));
                ar1 = _mm256_fmadd_ps(xr1, hr1, ar1);
                ai1 = _mm256_fmadd_ps(xr1, hi1, ai1);
                ar1 = _mm256_fnmadd_ps(xi1, hi1, ar1);
                ai1 = _mm256_fmadd_ps(xi1, hr1, ai1);
            }

            _mm256_storeu_ps(sr.add(k), ar0);
            _mm256_storeu_ps(si.add(k), ai0);
            _mm256_storeu_ps(sr.add(k + 8), ar1);
            _mm256_storeu_ps(si.add(k + 8), ai1);
        }
        k += 16;
    }

    while k < b {
        unsafe {
            let hr0 = _mm256_loadu_ps(hr_base.add(h_first + k));
            let hi0 = _mm256_loadu_ps(hi_base.add(h_first + k));
            let xr0 = _mm256_loadu_ps(xr_base.add(x_first + k));
            let xi0 = _mm256_loadu_ps(xi_base.add(x_first + k));
            let mut ar0 = _mm256_fnmadd_ps(xi0, hi0, _mm256_mul_ps(xr0, hr0));
            let mut ai0 = _mm256_fmadd_ps(xi0, hr0, _mm256_mul_ps(xr0, hi0));
            for &(hp, xp, _, _) in rest {
                let hr0 = _mm256_loadu_ps(hr_base.add(hp + k));
                let hi0 = _mm256_loadu_ps(hi_base.add(hp + k));
                let xr0 = _mm256_loadu_ps(xr_base.add(xp + k));
                let xi0 = _mm256_loadu_ps(xi_base.add(xp + k));
                ar0 = _mm256_fmadd_ps(xr0, hr0, ar0);
                ai0 = _mm256_fmadd_ps(xr0, hi0, ai0);
                ar0 = _mm256_fnmadd_ps(xi0, hi0, ar0);
                ai0 = _mm256_fmadd_ps(xi0, hr0, ai0);
            }
            _mm256_storeu_ps(sr.add(k), ar0);
            _mm256_storeu_ps(si.add(k), ai0);
        }
        k += 8;
    }
}

/// Bin-tiled 256-bit AVX2+FMA complex MAC reading BOTH tile-major `h_tiled`
/// AND tile-major `x_tiled` in cache-line-interleaved
/// `[tile_32][part][line0(re_8, im_8), line1(re_8, im_8), line2(re_8, im_8), line3(re_8, im_8)]`
/// layout (256 B = 4 strictly linear 64B cache lines per partition, each holding
/// a self-contained 8-bin complex pair so lines stream 0 -> 1 -> 2 -> 3 with
/// half the cache-line latency to start `ar0`/`ai0`).
///
/// Uses a two-tier cross-tile prefetch schedule:
/// - Near L1D (`PF_L1 = 2` partitions = 1 KiB ahead via `_MM_HINT_T0`), wrapping
///   seamlessly into tile `t + 1`'s `pairs[0..PF_L1]` so every partition `p >= 1`
///   and tile `>= 1` arrives in L1D before its MAC (fixing prior L2-only `_MM_HINT_T1`
///   thrash that caused 28.3% L1D misses).
/// - Far L2 (`PF_L2 = 12` partitions ahead via `_MM_HINT_T1`) gated to `pairs_len > 16`
///   to avoid an extra 8-prefetch burst per partition on short IRs.
/// Preserves the exact FMA summation order of the prior AVX2+FMA kernel.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn mac_tiled_avx2_fma(
    h_tiled: &[f32],
    x_tiled: &[f32],
    tile_stride: usize,
    pairs: &[(u32, u32)],
    yr: &mut [f32],
    yi: &mut [f32],
    b: usize,
) {
    use std::arch::x86_64::*;

    const PF_L1: usize = 2;
    const PF_L2: usize = 12;

    if pairs.is_empty() {
        zero_f32(yr);
        zero_f32(yi);
        return;
    }

    let ht_base = h_tiled.as_ptr();
    let xt_base = x_tiled.as_ptr();
    let sr = yr.as_mut_ptr();
    let si = yi.as_mut_ptr();
    debug_assert_eq!(ht_base as usize & 63, 0);
    debug_assert_eq!(xt_base as usize & 63, 0);
    debug_assert_eq!(sr as usize & 63, 0);
    debug_assert_eq!(si as usize & 63, 0);

    let pairs_len = pairs.len();
    let (ht_first, xt_first) = pairs[0];
    let use_far_pf = pairs_len > 16;
    let l1_steady_end = pairs_len.saturating_sub(PF_L1);
    let l2_steady_end = pairs_len.saturating_sub(PF_L2);
    let num_tiles = b / TILE_BINS;

    macro_rules! mac32 {
        ($hp:expr, $xp:expr, $ar0:ident, $ai0:ident, $ar1:ident, $ai1:ident, $ar2:ident, $ai2:ident, $ar3:ident, $ai3:ident) => {{
            let hr0 = _mm256_load_ps($hp);
            let hi0 = _mm256_load_ps($hp.add(8));
            let xr0 = _mm256_load_ps($xp);
            let xi0 = _mm256_load_ps($xp.add(8));
            $ar0 = _mm256_fmadd_ps(xr0, hr0, $ar0);
            $ai0 = _mm256_fmadd_ps(xr0, hi0, $ai0);
            $ar0 = _mm256_fnmadd_ps(xi0, hi0, $ar0);
            $ai0 = _mm256_fmadd_ps(xi0, hr0, $ai0);

            let hr1 = _mm256_load_ps($hp.add(16));
            let hi1 = _mm256_load_ps($hp.add(24));
            let xr1 = _mm256_load_ps($xp.add(16));
            let xi1 = _mm256_load_ps($xp.add(24));
            $ar1 = _mm256_fmadd_ps(xr1, hr1, $ar1);
            $ai1 = _mm256_fmadd_ps(xr1, hi1, $ai1);
            $ar1 = _mm256_fnmadd_ps(xi1, hi1, $ar1);
            $ai1 = _mm256_fmadd_ps(xi1, hr1, $ai1);

            let hr2 = _mm256_load_ps($hp.add(32));
            let hi2 = _mm256_load_ps($hp.add(40));
            let xr2 = _mm256_load_ps($xp.add(32));
            let xi2 = _mm256_load_ps($xp.add(40));
            $ar2 = _mm256_fmadd_ps(xr2, hr2, $ar2);
            $ai2 = _mm256_fmadd_ps(xr2, hi2, $ai2);
            $ar2 = _mm256_fnmadd_ps(xi2, hi2, $ar2);
            $ai2 = _mm256_fmadd_ps(xi2, hr2, $ai2);

            let hr3 = _mm256_load_ps($hp.add(48));
            let hi3 = _mm256_load_ps($hp.add(56));
            let xr3 = _mm256_load_ps($xp.add(48));
            let xi3 = _mm256_load_ps($xp.add(56));
            $ar3 = _mm256_fmadd_ps(xr3, hr3, $ar3);
            $ai3 = _mm256_fmadd_ps(xr3, hi3, $ai3);
            $ar3 = _mm256_fnmadd_ps(xi3, hi3, $ar3);
            $ai3 = _mm256_fmadd_ps(xi3, hr3, $ai3);
        }};
    }

    macro_rules! pf_part_hint {
        ($ht_tile:expr, $xt_tile:expr, $pair:expr, $hint:expr) => {{
            let (htp, xtp) = $pair;
            let hp = $ht_tile.add(htp as usize);
            let xp = $xt_tile.add(xtp as usize);
            _mm_prefetch(hp.cast(), $hint);
            _mm_prefetch(hp.add(16).cast(), $hint);
            _mm_prefetch(hp.add(32).cast(), $hint);
            _mm_prefetch(hp.add(48).cast(), $hint);
            _mm_prefetch(xp.cast(), $hint);
            _mm_prefetch(xp.add(16).cast(), $hint);
            _mm_prefetch(xp.add(32).cast(), $hint);
            _mm_prefetch(xp.add(48).cast(), $hint);
        }};
    }

    // Prime tile 0 once before entering the tile loop: `pairs[0..min(pairs_len, PF_L1)]`
    // to L1D (`T0`), and on longer IRs (`pairs_len > 16`) `pairs[PF_L1..PF_L2]` to L2 (`T1`).
    // Subsequent tiles are prefetched seamlessly during the preceding tile's tail.
    if num_tiles > 0 {
        unsafe {
            let prime_l1 = pairs_len.min(PF_L1);
            for p in 0..prime_l1 {
                pf_part_hint!(ht_base, xt_base, *pairs.get_unchecked(p), _MM_HINT_T0);
            }
            if use_far_pf {
                let prime_l2 = pairs_len.min(PF_L2);
                for p in prime_l1..prime_l2 {
                    pf_part_hint!(ht_base, xt_base, *pairs.get_unchecked(p), _MM_HINT_T1);
                }
            }
        }
    }

    for tile_idx in 0..num_tiles {
        let k = tile_idx * TILE_BINS;
        let has_next_tile = tile_idx + 1 < num_tiles;
        unsafe {
            let ht_tile = ht_base.add(tile_idx * tile_stride);
            let xt_tile = xt_base.add(tile_idx * tile_stride);
            let next_ht = ht_tile.add(tile_stride);
            let next_xt = xt_tile.add(tile_stride);

            if use_far_pf {
                pf_part_hint!(ht_tile, xt_tile, *pairs.get_unchecked(PF_L1), _MM_HINT_T0);
                pf_part_hint!(ht_tile, xt_tile, *pairs.get_unchecked(PF_L2), _MM_HINT_T1);
            } else if l1_steady_end > 0 {
                pf_part_hint!(ht_tile, xt_tile, *pairs.get_unchecked(PF_L1), _MM_HINT_T0);
            } else if has_next_tile {
                pf_part_hint!(next_ht, next_xt, (ht_first, xt_first), _MM_HINT_T0);
            }

            let h0 = ht_tile.add(ht_first as usize);
            let x0 = xt_tile.add(xt_first as usize);

            let hr0 = _mm256_load_ps(h0);
            let hi0 = _mm256_load_ps(h0.add(8));
            let xr0 = _mm256_load_ps(x0);
            let xi0 = _mm256_load_ps(x0.add(8));
            let mut ar0 = _mm256_fmsub_ps(xr0, hr0, _mm256_mul_ps(xi0, hi0));
            let mut ai0 = _mm256_fmadd_ps(xr0, hi0, _mm256_mul_ps(xi0, hr0));

            let hr1 = _mm256_load_ps(h0.add(16));
            let hi1 = _mm256_load_ps(h0.add(24));
            let xr1 = _mm256_load_ps(x0.add(16));
            let xi1 = _mm256_load_ps(x0.add(24));
            let mut ar1 = _mm256_fmsub_ps(xr1, hr1, _mm256_mul_ps(xi1, hi1));
            let mut ai1 = _mm256_fmadd_ps(xr1, hi1, _mm256_mul_ps(xi1, hr1));

            let hr2 = _mm256_load_ps(h0.add(32));
            let hi2 = _mm256_load_ps(h0.add(40));
            let xr2 = _mm256_load_ps(x0.add(32));
            let xi2 = _mm256_load_ps(x0.add(40));
            let mut ar2 = _mm256_fmsub_ps(xr2, hr2, _mm256_mul_ps(xi2, hi2));
            let mut ai2 = _mm256_fmadd_ps(xr2, hi2, _mm256_mul_ps(xi2, hr2));

            let hr3 = _mm256_load_ps(h0.add(48));
            let hi3 = _mm256_load_ps(h0.add(56));
            let xr3 = _mm256_load_ps(x0.add(48));
            let xi3 = _mm256_load_ps(x0.add(56));
            let mut ar3 = _mm256_fmsub_ps(xr3, hr3, _mm256_mul_ps(xi3, hi3));
            let mut ai3 = _mm256_fmadd_ps(xr3, hi3, _mm256_mul_ps(xi3, hr3));

            if use_far_pf {
                for p in 1..l2_steady_end {
                    pf_part_hint!(ht_tile, xt_tile, *pairs.get_unchecked(p + PF_L1), _MM_HINT_T0);
                    pf_part_hint!(ht_tile, xt_tile, *pairs.get_unchecked(p + PF_L2), _MM_HINT_T1);
                    let (htp, xtp) = *pairs.get_unchecked(p);
                    let hp = ht_tile.add(htp as usize);
                    let xp = xt_tile.add(xtp as usize);
                    mac32!(hp, xp, ar0, ai0, ar1, ai1, ar2, ai2, ar3, ai3);
                }
                if has_next_tile {
                    for p in l2_steady_end..l1_steady_end {
                        pf_part_hint!(ht_tile, xt_tile, *pairs.get_unchecked(p + PF_L1), _MM_HINT_T0);
                        pf_part_hint!(next_ht, next_xt, *pairs.get_unchecked(p - l2_steady_end), _MM_HINT_T1);
                        let (htp, xtp) = *pairs.get_unchecked(p);
                        let hp = ht_tile.add(htp as usize);
                        let xp = xt_tile.add(xtp as usize);
                        mac32!(hp, xp, ar0, ai0, ar1, ai1, ar2, ai2, ar3, ai3);
                    }
                    for p in l1_steady_end..pairs_len {
                        pf_part_hint!(next_ht, next_xt, *pairs.get_unchecked(p - l1_steady_end), _MM_HINT_T0);
                        pf_part_hint!(next_ht, next_xt, *pairs.get_unchecked(p - l2_steady_end), _MM_HINT_T1);
                        let (htp, xtp) = *pairs.get_unchecked(p);
                        let hp = ht_tile.add(htp as usize);
                        let xp = xt_tile.add(xtp as usize);
                        mac32!(hp, xp, ar0, ai0, ar1, ai1, ar2, ai2, ar3, ai3);
                    }
                } else {
                    for p in l2_steady_end..l1_steady_end {
                        pf_part_hint!(ht_tile, xt_tile, *pairs.get_unchecked(p + PF_L1), _MM_HINT_T0);
                        let (htp, xtp) = *pairs.get_unchecked(p);
                        let hp = ht_tile.add(htp as usize);
                        let xp = xt_tile.add(xtp as usize);
                        mac32!(hp, xp, ar0, ai0, ar1, ai1, ar2, ai2, ar3, ai3);
                    }
                    for p in l1_steady_end..pairs_len {
                        let (htp, xtp) = *pairs.get_unchecked(p);
                        let hp = ht_tile.add(htp as usize);
                        let xp = xt_tile.add(xtp as usize);
                        mac32!(hp, xp, ar0, ai0, ar1, ai1, ar2, ai2, ar3, ai3);
                    }
                }
            } else {
                for p in 1..l1_steady_end {
                    pf_part_hint!(ht_tile, xt_tile, *pairs.get_unchecked(p + PF_L1), _MM_HINT_T0);
                    let (htp, xtp) = *pairs.get_unchecked(p);
                    let hp = ht_tile.add(htp as usize);
                    let xp = xt_tile.add(xtp as usize);
                    mac32!(hp, xp, ar0, ai0, ar1, ai1, ar2, ai2, ar3, ai3);
                }
                let tail_start = l1_steady_end.max(1);
                if has_next_tile {
                    for p in tail_start..pairs_len {
                        pf_part_hint!(next_ht, next_xt, *pairs.get_unchecked(p - l1_steady_end), _MM_HINT_T0);
                        let (htp, xtp) = *pairs.get_unchecked(p);
                        let hp = ht_tile.add(htp as usize);
                        let xp = xt_tile.add(xtp as usize);
                        mac32!(hp, xp, ar0, ai0, ar1, ai1, ar2, ai2, ar3, ai3);
                    }
                } else {
                    for p in tail_start..pairs_len {
                        let (htp, xtp) = *pairs.get_unchecked(p);
                        let hp = ht_tile.add(htp as usize);
                        let xp = xt_tile.add(xtp as usize);
                        mac32!(hp, xp, ar0, ai0, ar1, ai1, ar2, ai2, ar3, ai3);
                    }
                }
            }

            _mm256_store_ps(sr.add(k), ar0);
            _mm256_store_ps(si.add(k), ai0);
            _mm256_store_ps(sr.add(k + 8), ar1);
            _mm256_store_ps(si.add(k + 8), ai1);
            _mm256_store_ps(sr.add(k + 16), ar2);
            _mm256_store_ps(si.add(k + 16), ai2);
            _mm256_store_ps(sr.add(k + 24), ar3);
            _mm256_store_ps(si.add(k + 24), ai3);
        }
    }
}

/// Bit-exact AVX2 input deinterleave + NaN/Inf flush-to-zero (`pairs` pairs of floats).
/// Returns `(pairs_done, any_nonzero)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn deinterleave_finite_avx2(
    input: &[f32],
    raw_re: &mut [f32],
    raw_im: &mut [f32],
    pairs: usize,
) -> (usize, bool) {
    use std::arch::x86_64::*;
    let exp_mask = _mm256_set1_epi32(0x7f80_0000_u32 as i32);
    let abs_mask = _mm256_set1_epi32(0x7fff_ffff_u32 as i32);
    let mut nz_acc = _mm256_setzero_si256();
    let inp = input.as_ptr();
    let rp = raw_re.as_mut_ptr();
    let ip = raw_im.as_mut_ptr();
    let mut m = 0usize;
    while m + 8 <= pairs {
        unsafe {
            let v0 = _mm256_loadu_ps(inp.add(2 * m));
            let v1 = _mm256_loadu_ps(inp.add(2 * m + 8));
            let ev = _mm256_shuffle_ps(v0, v1, 0x88);
            let od = _mm256_shuffle_ps(v0, v1, 0xDD);
            let a = _mm256_castsi256_ps(_mm256_permute4x64_epi64(_mm256_castps_si256(ev), 0xD8));
            let c = _mm256_castsi256_ps(_mm256_permute4x64_epi64(_mm256_castps_si256(od), 0xD8));
            // `is_finite` <=> `(bits & 0x7f800000) != 0x7f800000`; flush non-finite to +0.0.
            let ai = _mm256_castps_si256(a);
            let ci = _mm256_castps_si256(c);
            let a_inf = _mm256_cmpeq_epi32(_mm256_and_si256(ai, exp_mask), exp_mask);
            let c_inf = _mm256_cmpeq_epi32(_mm256_and_si256(ci, exp_mask), exp_mask);
            let fa = _mm256_andnot_si256(a_inf, ai);
            let fc = _mm256_andnot_si256(c_inf, ci);
            nz_acc = _mm256_or_si256(nz_acc, _mm256_and_si256(_mm256_or_si256(fa, fc), abs_mask));
            _mm256_storeu_ps(rp.add(m), _mm256_castsi256_ps(fa));
            _mm256_storeu_ps(ip.add(m), _mm256_castsi256_ps(fc));
        }
        m += 8;
    }
    (m, _mm256_testz_si256(nz_acc, nz_acc) == 0)
}

/// Bit-exact AVX2 output scale and re-interleave (`ur[half_b..], ui[half_b..] * scale -> output`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn interleave_scale_avx2(
    ur: &[f32],
    ui: &[f32],
    output: &mut [f32],
    out_pairs: usize,
    scale: f32,
) -> usize {
    use std::arch::x86_64::*;
    let vscale = _mm256_set1_ps(scale);
    let rp = ur.as_ptr();
    let ip = ui.as_ptr();
    let op = output.as_mut_ptr();
    let mut j = 0usize;
    while j + 8 <= out_pairs {
        unsafe {
            let r = _mm256_mul_ps(_mm256_loadu_ps(rp.add(j)), vscale);
            let i = _mm256_mul_ps(_mm256_loadu_ps(ip.add(j)), vscale);
            let lo = _mm256_unpacklo_ps(r, i);
            let hi = _mm256_unpackhi_ps(r, i);
            _mm256_storeu_ps(op.add(2 * j), _mm256_permute2f128_ps(lo, hi, 0x20));
            _mm256_storeu_ps(op.add(2 * j + 8), _mm256_permute2f128_ps(lo, hi, 0x31));
        }
        j += 8;
    }
    j
}

fn plan(block: usize) -> &'static Plan {
    static PLAN_512: OnceLock<Plan> = OnceLock::new();
    static PLAN_1024: OnceLock<Plan> = OnceLock::new();
    match block {
        512 => PLAN_512.get_or_init(|| Plan::build(512)),
        1024 => PLAN_1024.get_or_init(|| Plan::build(1024)),
        other => unreachable!("unsupported convolution block size {other}"),
    }
}

/// Per-partition padding (16 floats = 64B cache line) so `block == 1024`
/// partitions (`1040 * 4 = 4160B`) never alias on the exact same 4 KiB L1D set.
const PART_PAD: usize = 16;
/// Tile width (`32` complex bins = `64` floats = 256 B = 4 adjacent 64B lines)
/// matching `mac_tiled_avx2_fma`'s 4x8-float accumulator set in a single pass.
/// Stored as `[re_8, im_8] x 4` so each 64B line holds one self-contained complex vector.
const TILE_BINS: usize = 32;
const TILE_PART_FLOATS: usize = TILE_BINS * 2;

#[inline(always)]
fn scatter_tile_32(dst: &mut [f32], re: &[f32], im: &[f32]) {
    for sub in 0..4 {
        let d = sub << 4;
        let s = sub << 3;
        dst[d..d + 8].copy_from_slice(&re[s..s + 8]);
        dst[d + 8..d + 16].copy_from_slice(&im[s..s + 8]);
    }
}

#[inline(always)]
fn gather_tile_32(src: &[f32], re: &mut [f32], im: &mut [f32]) {
    for sub in 0..4 {
        let s = sub << 4;
        let d = sub << 3;
        re[d..d + 8].copy_from_slice(&src[s..s + 8]);
        im[d..d + 8].copy_from_slice(&src[s + 8..s + 16]);
    }
}

/// Threshold below which every partition spectrum bin is treated as zero-energy
/// silence (`WL2-L1 #3`, clean-room silent-IR fast bypass).
pub(super) const SILENT_IR_BYPASS_EPS: f32 = 1e-12;

/// Immutable partitioned frequency-domain impulse response shared across channels
/// and cached across repeated stream activations.
pub(super) struct IrSpectrum {
    pub(super) block: usize,
    stride: usize,
    tile_stride: usize,
    pub(super) parts: usize,
    /// True when every finite bin across all valid partitions satisfies `max_abs <= 1e-12`,
    /// letting `Convolver` skip FFT/MAC/IFFT entirely and emit zeros.
    pub(super) silent: bool,
    #[cfg(test)]
    pub(super) valid_blocks: usize,
    /// RAII working-set pins (`LARP_AUDIO_LOCK=1|report`, `W12E-5e`); declared BEFORE
    /// the backing buffers so Rust drops pins (unlocking pages) before freeing memory.
    _pins: Vec<crate::modules::audio::PinnedBuffer>,
    h_re: Vec<f32>,
    h_im: Vec<f32>,
    /// Real Nyquist bin unpacked from bin 0's imaginary slot per partition (`86-aetos 5e36e7b84`).
    h_nyquist: Vec<f32>,
    /// Tile-major `[tile_32][part][re_32, im_32]` 64B-aligned layout for single-pass AVX2+FMA MAC.
    h_tiled: AlignedF32Buf,
    nonzero: Vec<bool>,
}

impl IrSpectrum {
    /// Parses a hardware-layout partitioned IR for `block` (`512` or `1024`),
    /// stripping any trailing `0xFFFFACE1` schedule block. Returns `None` if no
    /// valid partition remains.
    pub(super) fn parse(ir: &[f32], block: usize) -> Option<Arc<Self>> {
        if !matches!(block, 512 | 1024) {
            return None;
        }
        let fft_size = 2 * block;
        let num_blocks = ir.len() / fft_size;
        if num_blocks == 0 {
            return None;
        }
        let mut blocks = num_blocks;
        if ir[(blocks - 1) * fft_size].to_bits() == TRAILER {
            blocks -= 1;
        }
        if blocks == 0 {
            return None;
        }
        #[cfg(test)]
        let valid_blocks = blocks;
        // Trailing windows of zeros add nothing.
        while blocks > 0 && ir[(blocks - 1) * fft_size..blocks * fft_size].iter().all(|&v| v == 0.0) {
            blocks -= 1;
        }
        let parts = blocks.max(1);
        let stride = block + PART_PAD;
        let mut h_re = vec![0f32; parts * stride];
        let mut h_im = vec![0f32; parts * stride];
        let mut h_nyquist = vec![0f32; parts];
        let tiles = block / TILE_BINS;
        // Pad by 1 partition when `parts` is a multiple of 16 (`16 * 256 B = 4 KiB`)
        // so consecutive tiles do not alias the same 4 KiB L1D set during scatter.
        let tile_parts = if parts.is_multiple_of(16) { parts + 1 } else { parts };
        let tile_stride = tile_parts * TILE_PART_FLOATS;
        let mut h_tiled = AlignedF32Buf::zeroed(tiles * tile_stride);
        let mut nonzero = vec![false; parts];
        let mut max_abs = 0.0f32;
        let mut sum_sq = 0.0f64;
        for k in 0..blocks {
            let win = &ir[k * fft_size..(k + 1) * fft_size];
            let base = k * stride;
            let mut any = false;
            for bin in 0..block {
                let (r, i) = (win[2 * bin], win[2 * bin + 1]);
                let fr = if r.is_finite() { r } else { 0.0 };
                let fi_raw = if i.is_finite() { i } else { 0.0 };
                // Bin 0's imaginary slot carries the real Nyquist coefficient;
                // store it separately so complex bin 0 stays purely real (DC).
                let fi = if bin == 0 {
                    h_nyquist[k] = fi_raw;
                    0.0
                } else {
                    fi_raw
                };
                h_re[base + bin] = fr;
                h_im[base + bin] = fi;
                let tile = bin / TILE_BINS;
                let lane = bin & (TILE_BINS - 1);
                let dst = tile * tile_stride + k * TILE_PART_FLOATS + ((lane >> 3) << 4);
                let off = lane & 7;
                h_tiled[dst + off] = fr;
                h_tiled[dst + 8 + off] = fi;
                max_abs = max_abs.max(fr.abs()).max(fi_raw.abs());
                sum_sq += f64::from(fr) * f64::from(fr) + f64::from(fi_raw) * f64::from(fi_raw);
                any |= fr.abs() > SILENT_IR_BYPASS_EPS || fi_raw.abs() > SILENT_IR_BYPASS_EPS;
            }
            nonzero[k] = any;
        }
        // Reject finite freelist/uninitialized IR garbage whose RMS exceeds 16.0 (`B-32`).
        let total_coeffs = (blocks * fft_size) as f64;
        if total_coeffs > 0.0 && (sum_sq / total_coeffs) > 16.0 * 16.0 {
            tracing::warn!(
                rms = (sum_sq / total_coeffs).sqrt(),
                blocks,
                "audio DSP: impulse response RMS exceeds 16.0; rejecting corrupt IR"
            );
            return None;
        }
        let silent = max_abs <= SILENT_IR_BYPASS_EPS;
        let mut pins = Vec::new();
        for (ptr, bytes) in [
            (h_re.as_ptr().cast::<u8>(), std::mem::size_of_val(h_re.as_slice())),
            (h_im.as_ptr().cast::<u8>(), std::mem::size_of_val(h_im.as_slice())),
            (h_tiled.as_ptr().cast::<u8>(), std::mem::size_of_val(&*h_tiled)),
        ] {
            if let Some(pin) = crate::modules::audio::hold_buffer(ptr, bytes) {
                pins.push(pin);
            }
        }
        Some(Arc::new(Self {
            block,
            stride,
            tile_stride,
            parts,
            silent,
            #[cfg(test)]
            valid_blocks,
            _pins: pins,
            h_re,
            h_im,
            h_nyquist,
            h_tiled,
            nonzero,
        }))
    }
}

/// One channel's partitioned frequency-domain convolution state.
pub(super) struct Convolver {
    ir: Arc<IrSpectrum>,
    /// RAII working-set pins (`LARP_AUDIO_LOCK=1|report`, `W12E-5e`); declared BEFORE
    /// `x_re`/`x_im`/`x_tiled` so Drop unlocks pages before the backing buffers free.
    _pins: Vec<crate::modules::audio::PinnedBuffer>,
    /// Lazily-allocated 64B-aligned dense ring (strided by `ir.stride`), populated
    /// only when a non-tiled kernel (`mac_tiled_avx`, `mac_tiled_avx_fma`, or
    /// `mac_scalar`) runs; stays empty on the AVX2+FMA tiled path.
    x_re: AlignedF32Buf,
    x_im: AlignedF32Buf,
    dense_synced: bool,
    /// 64B-aligned tile-major ring `[tile_32][part][re_32, im_32]` matching
    /// `ir.h_tiled` so `mac_tiled_avx2_fma` streams BOTH `H` and `X` sequentially.
    x_tiled: AlignedF32Buf,
    /// Real Nyquist input bin per partition (`Z_re[0] - Z_im[0]`, `86-aetos 5e36e7b84`).
    x_nyquist: Vec<f32>,
    inputs_nonzero: Vec<bool>,
    active_inputs: usize,
    active_pairs: Vec<(usize, usize, usize, usize)>,
    #[cfg(target_arch = "x86_64")]
    active_tiled_pairs: Vec<(u32, u32)>,
    head: usize,
}

impl Convolver {
    pub(super) fn from_spectrum(ir: Arc<IrSpectrum>) -> Self {
        let parts = ir.parts;
        let tiled_len = if ir.block.is_multiple_of(TILE_BINS) && !ir.h_tiled.is_empty() {
            (ir.block / TILE_BINS) * ir.tile_stride
        } else {
            0
        };
        let dense_len = if tiled_len == 0 { parts * ir.stride } else { 0 };
        let x_re = AlignedF32Buf::zeroed(dense_len);
        let x_im = AlignedF32Buf::zeroed(dense_len);
        let x_tiled = AlignedF32Buf::zeroed(tiled_len);
        let mut pins = Vec::new();
        for (ptr, bytes) in [
            (x_re.as_ptr().cast::<u8>(), std::mem::size_of_val(&*x_re)),
            (x_im.as_ptr().cast::<u8>(), std::mem::size_of_val(&*x_im)),
            (x_tiled.as_ptr().cast::<u8>(), std::mem::size_of_val(&*x_tiled)),
        ] {
            if let Some(pin) = crate::modules::audio::hold_buffer(ptr, bytes) {
                pins.push(pin);
            }
        }
        Self {
            ir,
            _pins: pins,
            x_re,
            x_im,
            dense_synced: tiled_len == 0,
            x_tiled,
            x_nyquist: vec![0.0; parts],
            inputs_nonzero: vec![false; parts],
            active_inputs: 0,
            active_pairs: Vec::with_capacity(if tiled_len == 0 { parts } else { 0 }),
            #[cfg(target_arch = "x86_64")]
            active_tiled_pairs: Vec::with_capacity(if tiled_len > 0 { parts } else { 0 }),
            head: 0,
        }
    }

    #[cold]
    #[inline(never)]
    fn ensure_dense_synced(&mut self) {
        let b = self.ir.block;
        let stride = self.ir.stride;
        let parts = self.ir.parts;
        if self.x_re.is_empty() {
            self.x_re = AlignedF32Buf::zeroed(parts * stride);
            self.x_im = AlignedF32Buf::zeroed(parts * stride);
            for (ptr, bytes) in [
                (self.x_re.as_ptr().cast::<u8>(), std::mem::size_of_val(&*self.x_re)),
                (self.x_im.as_ptr().cast::<u8>(), std::mem::size_of_val(&*self.x_im)),
            ] {
                if let Some(pin) = crate::modules::audio::hold_buffer(ptr, bytes) {
                    self._pins.push(pin);
                }
            }
        }
        if !self.x_tiled.is_empty() && self.active_inputs != 0 {
            let tile_stride = self.ir.tile_stride;
            for p in 0..parts {
                if !self.inputs_nonzero[p] {
                    continue;
                }
                let dst_slot = p * stride;
                let part_off = p * TILE_PART_FLOATS;
                for t in 0..(b / TILE_BINS) {
                    let src = t * tile_stride + part_off;
                    let dst = dst_slot + t * TILE_BINS;
                    gather_tile_32(
                        &self.x_tiled[src..src + TILE_PART_FLOATS],
                        &mut self.x_re[dst..dst + TILE_BINS],
                        &mut self.x_im[dst..dst + TILE_BINS],
                    );
                }
            }
        }
        self.dense_synced = true;
    }

    /// Returns true if the parsed IR spectrum has zero usable energy (`max_abs <= 1e-12`).
    pub(super) fn is_silent(&self) -> bool {
        self.ir.silent
    }

    /// Clears all delay-line history and sparse active-partition tracking while
    /// preserving the parsed IR spectrum and any working-set pins.
    pub(super) fn reset(&mut self) {
        if !self.x_re.is_empty() {
            zero_f32(&mut self.x_re);
        }
        if !self.x_im.is_empty() {
            zero_f32(&mut self.x_im);
        }
        if !self.x_tiled.is_empty() {
            zero_f32(&mut self.x_tiled);
        }
        self.dense_synced = self.x_tiled.is_empty();
        self.x_nyquist.fill(0.0);
        self.inputs_nonzero.fill(false);
        self.active_inputs = 0;
        self.active_pairs.clear();
        #[cfg(target_arch = "x86_64")]
        self.active_tiled_pairs.clear();
        self.head = 0;
    }

    #[cfg(test)]
    pub(super) fn corrupt_state_for_test(&mut self, value: f32) {
        if !self.x_tiled.is_empty() {
            self.x_tiled.fill(value);
        }
        if !self.x_re.is_empty() {
            self.x_re.fill(value);
        }
        if !self.x_im.is_empty() {
            self.x_im.fill(value);
        }
        self.inputs_nonzero.fill(true);
        self.active_inputs = self.ir.parts;
    }

    #[cfg(test)]
    pub(super) fn is_state_clean(&self) -> bool {
        self.active_inputs == 0
            && self.head == 0
            && self.inputs_nonzero.iter().all(|&nz| !nz)
            && self.x_re.iter().all(|&x| x == 0.0)
            && self.x_im.iter().all(|&x| x == 0.0)
            && self.x_tiled.iter().all(|&x| x == 0.0)
    }

    #[cfg(test)]
    pub(super) fn spectrum_ptr(&self) -> *const IrSpectrum {
        Arc::as_ptr(&self.ir)
    }

    #[cfg(test)]
    pub(super) fn new_with_block(ir: &[f32], block: usize) -> Option<Self> {
        Some(Self::from_spectrum(IrSpectrum::parse(ir, block)?))
    }

    #[cfg(test)]
    pub(super) fn new(ir: &[f32]) -> Option<Self> {
        Self::new_with_block(ir, 1024)
    }

    /// One block: `block` input samples in, `block` output samples out, times `gain`.
    pub(super) fn process(&mut self, input: &[f32], output: &mut [f32], gain: f32) {
        self.process_with(input, output, gain, larp_simd::float::float_kernels());
    }

    fn process_with(&mut self, input: &[f32], output: &mut [f32], gain: f32, kernels: FloatKernels) {
        let b = self.ir.block;
        let out_n = output.len().min(b);
        if self.ir.silent {
            zero_f32(&mut output[..out_n]);
            return;
        }
        let stride = self.ir.stride;
        let n = 2 * b;
        let half_b = b / 2;
        let parts = self.ir.parts;
        let fft = plan(b);

        #[cfg(target_arch = "x86_64")]
        let use_tiled = kernels.vector
            && kernels.fma
            && !self.x_tiled.is_empty()
            && larp_simd::cpu().avx2
            && b.is_multiple_of(TILE_BINS);
        #[cfg(not(target_arch = "x86_64"))]
        let use_tiled = false;

        let in_len = input.len().min(b);
        let silent = is_all_zero(&input[..in_len], kernels.vector);
        self.head += 1;
        if self.head == parts {
            self.head = 0;
        }
        if self.inputs_nonzero[self.head] {
            self.active_inputs -= 1;
            self.inputs_nonzero[self.head] = false;
            self.x_nyquist[self.head] = 0.0;
        }
        if !use_tiled && !self.dense_synced {
            self.ensure_dense_synced();
        }
        // Four 64B-aligned stack scratch buffers (16 KiB total, down from six unaligned
        // 24 KiB buffers): `buf_a` holds `raw` -> `unpacked` -> `u`, `buf_b` holds `re/im` -> `y`.
        let mut buf_a_re = AlignedHalfFft([std::mem::MaybeUninit::<f32>::uninit(); MAX_HALF_FFT]);
        let mut buf_a_im = AlignedHalfFft([std::mem::MaybeUninit::<f32>::uninit(); MAX_HALF_FFT]);
        let mut buf_b_re = AlignedHalfFft([std::mem::MaybeUninit::<f32>::uninit(); MAX_HALF_FFT]);
        let mut buf_b_im = AlignedHalfFft([std::mem::MaybeUninit::<f32>::uninit(); MAX_HALF_FFT]);

        if !silent {
            // Pack real input `x[0..b]` (with zero-padded second half `x[b..2b] = 0`)
            // into a size-`b` complex array `z[m] = x[2m] + i*x[2m+1]` for `m < b/2`.
            // SAFETY: `[0..pairs]` is populated below and `[pairs..b]` is explicitly zeroed before reading.
            let raw_re = unsafe { std::slice::from_raw_parts_mut(buf_a_re.0.as_mut_ptr().cast::<f32>(), b) };
            let raw_im = unsafe { std::slice::from_raw_parts_mut(buf_a_im.0.as_mut_ptr().cast::<f32>(), b) };
            let pairs = in_len / 2;
            let (mut m, mut any_nonzero) = (0usize, false);
            #[cfg(target_arch = "x86_64")]
            if kernels.vector && pairs >= 8 && larp_simd::cpu().avx2 {
                // SAFETY: `avx2` verified; `2 * pairs <= in_len <= input.len()`, `pairs <= b/2 <= MAX_HALF_FFT`.
                let (done, nz) = unsafe { deinterleave_finite_avx2(input, raw_re, raw_im, pairs) };
                m = done;
                any_nonzero = nz;
            }
            while m < pairs {
                let a = input[2 * m];
                let c = input[2 * m + 1];
                let fa = if a.is_finite() { a } else { 0.0 };
                let fc = if c.is_finite() { c } else { 0.0 };
                raw_re[m] = fa;
                raw_im[m] = fc;
                any_nonzero |= fa != 0.0 || fc != 0.0;
                m += 1;
            }
            let zero_re_from = if in_len % 2 == 1 {
                let a = input[in_len - 1];
                let fa = if a.is_finite() { a } else { 0.0 };
                raw_re[pairs] = fa;
                any_nonzero |= fa != 0.0;
                pairs + 1
            } else {
                pairs
            };
            if any_nonzero {
                zero_f32(&mut raw_re[zero_re_from..b]);
                zero_f32(&mut raw_im[pairs..b]);
                // SAFETY: `fft.apply_perm` writes every `dst in 0..b` from initialized `raw_re/raw_im[0..b]`.
                let re = unsafe { std::slice::from_raw_parts_mut(buf_b_re.0.as_mut_ptr().cast::<f32>(), b) };
                let im = unsafe { std::slice::from_raw_parts_mut(buf_b_im.0.as_mut_ptr().cast::<f32>(), b) };
                fft.apply_perm(raw_re, raw_im, re, im, kernels.vector);
                fft.run_permuted(re, im, false, kernels);
                self.x_nyquist[self.head] = re[0] - im[0];
                if use_tiled {
                    // Unpack into L1-hot aligned scratch and scatter directly into `x_tiled`,
                    // skipping the cold dense `x_re`/`x_im` ring entirely.
                    fft.unpack_rfft(re, im, raw_re, raw_im, kernels);
                    let tile_stride = self.ir.tile_stride;
                    let head_off = self.head * TILE_PART_FLOATS;
                    for t in 0..(b / TILE_BINS) {
                        let dst = t * tile_stride + head_off;
                        let src = t * TILE_BINS;
                        scatter_tile_32(
                            &mut self.x_tiled[dst..dst + TILE_PART_FLOATS],
                            &raw_re[src..src + TILE_BINS],
                            &raw_im[src..src + TILE_BINS],
                        );
                    }
                    self.dense_synced = false;
                } else {
                    let slot = self.head * stride;
                    fft.unpack_rfft(
                        re,
                        im,
                        &mut self.x_re[slot..slot + b],
                        &mut self.x_im[slot..slot + b],
                        kernels,
                    );
                    if !self.x_tiled.is_empty() {
                        let tile_stride = self.ir.tile_stride;
                        let head_off = self.head * TILE_PART_FLOATS;
                        for t in 0..(b / TILE_BINS) {
                            let dst = t * tile_stride + head_off;
                            let src = slot + t * TILE_BINS;
                            scatter_tile_32(
                                &mut self.x_tiled[dst..dst + TILE_PART_FLOATS],
                                &self.x_re[src..src + TILE_BINS],
                                &self.x_im[src..src + TILE_BINS],
                            );
                        }
                    }
                }
                self.inputs_nonzero[self.head] = true;
                self.active_inputs += 1;
            }
        }

        if gain == 0.0 || self.active_inputs == 0 {
            zero_f32(&mut output[..out_n]);
            return;
        }

        // Gather only `(H[k], X[t-k])` pairs where both partitions are non-zero,
        // stepping `x_slot` backward with a wrap branch instead of `% parts`,
        // and accumulate the real Nyquist bin across the same active pairs.
        let mut y_nyq = 0.0f64;
        #[cfg(target_arch = "x86_64")]
        let has_pairs = if use_tiled {
            self.active_tiled_pairs.clear();
            let mut x_slot = self.head;
            for k in 0..parts {
                if self.ir.nonzero[k] && self.inputs_nonzero[x_slot] {
                    self.active_tiled_pairs.push((
                        (k * TILE_PART_FLOATS) as u32,
                        (x_slot * TILE_PART_FLOATS) as u32,
                    ));
                    y_nyq += f64::from(self.ir.h_nyquist[k]) * f64::from(self.x_nyquist[x_slot]);
                }
                x_slot = if x_slot == 0 { parts - 1 } else { x_slot - 1 };
            }
            !self.active_tiled_pairs.is_empty()
        } else {
            self.active_pairs.clear();
            let mut x_slot = self.head;
            for k in 0..parts {
                if self.ir.nonzero[k] && self.inputs_nonzero[x_slot] {
                    self.active_pairs.push((k * stride, x_slot * stride, 0, 0));
                    y_nyq += f64::from(self.ir.h_nyquist[k]) * f64::from(self.x_nyquist[x_slot]);
                }
                x_slot = if x_slot == 0 { parts - 1 } else { x_slot - 1 };
            }
            !self.active_pairs.is_empty()
        };
        #[cfg(not(target_arch = "x86_64"))]
        let has_pairs = {
            self.active_pairs.clear();
            let mut x_slot = self.head;
            for k in 0..parts {
                if self.ir.nonzero[k] && self.inputs_nonzero[x_slot] {
                    self.active_pairs.push((k * stride, x_slot * stride, 0, 0));
                    y_nyq += f64::from(self.ir.h_nyquist[k]) * f64::from(self.x_nyquist[x_slot]);
                }
                x_slot = if x_slot == 0 { parts - 1 } else { x_slot - 1 };
            }
            !self.active_pairs.is_empty()
        };

        if !has_pairs {
            zero_f32(&mut output[..out_n]);
            return;
        }

        // SAFETY: `mac_*` unconditionally initializes all `0..b` elements of `yr` and `yi`.
        let yr = unsafe { std::slice::from_raw_parts_mut(buf_b_re.0.as_mut_ptr().cast::<f32>(), b) };
        let yi = unsafe { std::slice::from_raw_parts_mut(buf_b_im.0.as_mut_ptr().cast::<f32>(), b) };
        #[cfg(target_arch = "x86_64")]
        let used_vector = if kernels.vector && b >= 8 {
            if kernels.fma {
                // SAFETY: hoisted outside VEX-enabled `mac_tiled_*` kernels so legacy
                // `stmxcsr`/`ldmxcsr` stays out of AVX2/FMA codegen; skips `ldmxcsr` when
                // FTZ+DAZ are already set and restores only if modified.
                let _ftz = unsafe { FtzDazGuard::enter() };
                if use_tiled {
                    // SAFETY: `avx2 + fma` verified; `b` is multiple of 32; `h_tiled` and `x_tiled` 64B-aligned.
                    unsafe {
                        mac_tiled_avx2_fma(
                            &self.ir.h_tiled,
                            &self.x_tiled,
                            self.ir.tile_stride,
                            &self.active_tiled_pairs,
                            yr,
                            yi,
                            b,
                        );
                    }
                } else {
                    // SAFETY: `kernels.vector && kernels.fma` verified AVX+FMA; `b` is 512 or 1024.
                    unsafe {
                        mac_tiled_avx_fma(
                            &self.ir.h_re,
                            &self.ir.h_im,
                            &self.x_re,
                            &self.x_im,
                            &self.active_pairs,
                            yr,
                            yi,
                            b,
                        );
                    }
                }
            } else {
                // SAFETY: `kernels.vector` verified AVX; `b` is 512 or 1024.
                unsafe {
                    mac_tiled_avx(
                        &self.ir.h_re,
                        &self.ir.h_im,
                        &self.x_re,
                        &self.x_im,
                        &self.active_pairs,
                        yr,
                        yi,
                        b,
                    );
                }
            }
            true
        } else {
            false
        };
        #[cfg(not(target_arch = "x86_64"))]
        let used_vector = false;
        if !used_vector {
            mac_scalar(
                &self.ir.h_re,
                &self.ir.h_im,
                &self.x_re,
                &self.x_im,
                &self.active_pairs,
                yr,
                yi,
                b,
            );
        }

        // Inverse half-size RFFT (exact scale; `Im(Y[0]) = 0`, Nyquist = `y_nyq`).
        yi[0] = 0.0;
        // SAFETY: `pack_irfft_permuted` initializes all `0..b` elements of `ur` and `ui` (disjoint from `yr`/`yi`).
        let ur = unsafe { std::slice::from_raw_parts_mut(buf_a_re.0.as_mut_ptr().cast::<f32>(), b) };
        let ui = unsafe { std::slice::from_raw_parts_mut(buf_a_im.0.as_mut_ptr().cast::<f32>(), b) };
        fft.pack_irfft_permuted(yr, yi, y_nyq as f32, ur, ui, kernels);
        fft.run_permuted(ur, ui, true, kernels);
        let scale = gain / n as f32;
        let out_pairs = out_n / 2;
        let mut j = 0usize;
        #[cfg(target_arch = "x86_64")]
        if kernels.vector && out_pairs >= 8 && larp_simd::cpu().avx2 {
            // SAFETY: `avx2` verified; `out_pairs <= half_b`, `2 * out_pairs <= output.len()`.
            j = unsafe { interleave_scale_avx2(&ur[half_b..b], &ui[half_b..b], output, out_pairs, scale) };
        }
        while j < out_pairs {
            output[2 * j] = ur[half_b + j] * scale;
            output[2 * j + 1] = ui[half_b + j] * scale;
            j += 1;
        }
        if out_n % 2 == 1 {
            output[out_n - 1] = ur[half_b + out_pairs] * scale;
        }
    }
}

/// Builds a response in the hardware layout from time-domain samples for `block` (`512` or `1024`).
#[cfg(test)]
pub(super) fn layout_for(ir: &[f32], block: usize) -> Vec<f32> {
    let n = 2 * block;
    let fft = plan(block);
    let blocks = ir.len().div_ceil(block) + 1;
    let mut out = vec![0f32; (blocks + 1) * n];
    for k in 0..blocks {
        let mut z_re = vec![0f32; block];
        let mut z_im = vec![0f32; block];
        for m in 0..block {
            let t0 = (k * block + 2 * m) as isize - block as isize;
            let t1 = t0 + 1;
            if t0 >= 0 && (t0 as usize) < ir.len() {
                z_re[m] = ir[t0 as usize];
            }
            if t1 >= 0 && (t1 as usize) < ir.len() {
                z_im[m] = ir[t1 as usize];
            }
        }
        fft.run(&mut z_re, &mut z_im, false);
        let mut re = vec![0f32; block];
        let mut im = vec![0f32; block];
        fft.unpack_rfft(&z_re, &z_im, &mut re, &mut im, larp_simd::float::float_kernels());
        for bin in 0..block {
            out[k * n + 2 * bin] = re[bin];
            out[k * n + 2 * bin + 1] = if bin == 0 { 0.0 } else { im[bin] };
        }
    }
    out[blocks * n] = f32::from_bits(TRAILER);
    out
}

#[cfg(test)]
pub(super) fn layout(ir: &[f32]) -> Vec<f32> {
    layout_for(ir, 1024)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_a_direct_convolution_across_blocks() {
        for block in [512usize, 1024] {
            let ir: Vec<f32> = (0..1300)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 400.0 * (-(i as f32) / 500.0).exp())
                .collect();
            let mut c = Convolver::new_with_block(&layout_for(&ir, block), block).unwrap();
            let input: Vec<f32> = (0..block * 5).map(|i| ((i * 13 % 29) as f32 - 14.0) / 20.0).collect();
            let mut got = vec![0f32; block * 5];
            for (i, o) in input.chunks(block).zip(got.chunks_mut(block)) {
                c.process(i, o, 1.0);
            }
            for n in 0..block * 5 {
                let want: f32 = (0..=n).filter(|&m| n - m < ir.len()).map(|m| input[m] * ir[n - m]).sum();
                assert!((got[n] - want).abs() < 2e-3, "block {block} sample {n}: {} vs {want}", got[n]);
            }
        }
    }

    #[test]
    fn the_vector_kernels_give_the_scalar_output_to_the_bit() {
        let Some(vector) = larp_simd::float::vector_kernels(false) else { return };
        let scalar = larp_simd::float::SCALAR;
        for block in [512usize, 1024] {
            let n = block;
            for inverse in [false, true] {
                let mut re: Vec<f32> = (0..n).map(|i| ((i * 7919 % 257) as f32 - 128.0) / 37.0).collect();
                let mut im: Vec<f32> = (0..n)
                    .map(|i| if i % 97 == 3 { f32::MIN_POSITIVE / 8.0 } else { (i % 13) as f32 * 0.25 })
                    .collect();
                let (mut re2, mut im2) = (re.clone(), im.clone());
                plan(block).run_with(&mut re, &mut im, inverse, scalar);
                plan(block).run_with(&mut re2, &mut im2, inverse, vector);
                assert!(
                    re.iter().zip(&re2).chain(im.iter().zip(&im2)).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "block {block} inverse {inverse}"
                );
            }
            let ir: Vec<f32> = (0..2200).map(|i| ((i * 53 % 89) as f32 - 44.0) / 300.0).collect();
            let (mut a, mut b) = (
                Convolver::new_with_block(&layout_for(&ir, block), block).unwrap(),
                Convolver::new_with_block(&layout_for(&ir, block), block).unwrap(),
            );
            for blk in 0..6 {
                let input: Vec<f32> = (0..block)
                    .map(|i| match blk {
                        2 => 0.0,
                        4 if i == 17 => f32::NAN,
                        _ => ((i * 31 + blk * 7) % 61) as f32 / 30.0 - 1.0,
                    })
                    .collect();
                let (mut out_a, mut out_b) = (vec![0f32; block], vec![0f32; block]);
                a.process_with(&input, &mut out_a, 0.75, scalar);
                b.process_with(&input, &mut out_b, 0.75, vector);
                assert!(out_a.iter().zip(&out_b).all(|(x, y)| x.to_bits() == y.to_bits()), "block {block} blk {blk}");
            }
        }
    }

    #[test]
    fn fma_kernels_match_scalar_within_rounding() {
        let Some(fma) = larp_simd::float::vector_kernels(true) else { return };
        let scalar = larp_simd::float::SCALAR;
        for block in [512usize, 1024] {
            // Include sparse zero partitions inside the IR so sparse skipping + 2-pair tiling both run.
            let mut ir = vec![0f32; block * 5];
            for i in 0..block {
                ir[i] = ((i * 19 % 53) as f32 - 26.0) / 250.0;
                ir[3 * block + i] = ((i * 23 % 47) as f32 - 23.0) / 300.0;
            }
            let laid = layout_for(&ir, block);
            let (mut a, mut b) = (
                Convolver::new_with_block(&laid, block).unwrap(),
                Convolver::new_with_block(&laid, block).unwrap(),
            );
            for blk in 0..8 {
                let input: Vec<f32> = (0..block)
                    .map(|i| if blk % 3 == 1 { 0.0 } else { ((i * 17 + blk * 11) % 59) as f32 / 30.0 - 1.0 })
                    .collect();
                let (mut out_a, mut out_b) = (vec![0f32; block], vec![0f32; block]);
                a.process_with(&input, &mut out_a, 1.0, scalar);
                b.process_with(&input, &mut out_b, 1.0, fma);
                for (n, (&sa, &sb)) in out_a.iter().zip(&out_b).enumerate() {
                    assert!(
                        (sa - sb).abs() < 1e-4,
                        "block {block} blk {blk} sample {n}: scalar={sa} fma={sb}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_silent_ring_gives_silence() {
        let mut c = Convolver::new(&layout(&[1.0, 0.5])).unwrap();
        let mut out = vec![1f32; 1024];
        for _ in 0..4 {
            c.process(&[0.0; 1024], &mut out, 1.0);
        }
        assert!(out.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn tiled_avx2_fma_long_sparse_and_dense_wraparound() {
        let Some(fma) = larp_simd::float::vector_kernels(true) else { return };
        let scalar = larp_simd::float::SCALAR;
        // Exercise both 128 (multiple of 16 -> 4K-alias pad) and 130 (unpadded, > 119 retail max)
        // across both 512 and 1024 block sizes, sparse+dense partitions, ring wraparound,
        // silence, NaN/Inf/-0.0, non-unit gain, odd short slices, and dynamic kernel switch.
        for &(block, parts, sparse) in &[(512usize, 130usize, true), (1024, 130, false), (512, 128, true)] {
            let fft_size = 2 * block;
            let mut laid = vec![0f32; (parts + 1) * fft_size];
            for k in 0..parts {
                if sparse && (k % 5 == 1 || k % 7 == 3) && k + 1 != parts {
                    continue;
                }
                for bin in 0..block {
                    let s = ((k * 37 + bin * 13) % 97) as f32 - 48.0;
                    let c = ((k * 19 + bin * 29) % 89) as f32 - 44.0;
                    let scale = 1.0 / ((block as f32) * (parts as f32) * 8.0);
                    laid[k * fft_size + 2 * bin] = s * scale;
                    laid[k * fft_size + 2 * bin + 1] = if bin == 0 { 0.0 } else { c * scale };
                }
            }
            laid[parts * fft_size] = f32::from_bits(TRAILER);
            let spec = IrSpectrum::parse(&laid, block).unwrap();
            assert_eq!(spec.parts, parts);
            let mut ref_c = Convolver::from_spectrum(Arc::clone(&spec));
            let mut fast_c = Convolver::from_spectrum(spec);
            assert!(fast_c.x_re.is_empty());

            let total_blocks = parts + 12;
            let mut input = vec![0f32; block];
            let mut out_ref = vec![0f32; block];
            let mut out_fast = vec![0f32; block];
            for blk in 0..total_blocks {
                let (in_len, out_len) = if blk == parts + 3 { (block - 7, block - 5) } else { (block, block) };
                for (i, dst) in input[..in_len].iter_mut().enumerate() {
                    *dst = if blk % 11 == 2 {
                        0.0
                    } else if blk == 5 && i == 31 {
                        f32::NAN
                    } else if blk == 9 && i == 0 {
                        f32::INFINITY
                    } else if blk == 13 && i == 64 {
                        -0.0
                    } else {
                        (((blk * 41 + i * 17) % 101) as f32 - 50.0) / 50.0
                    };
                }
                let k_fast = if blk == parts + 7 { scalar } else { fma };
                ref_c.process_with(&input[..in_len], &mut out_ref[..out_len], 0.625, scalar);
                fast_c.process_with(&input[..in_len], &mut out_fast[..out_len], 0.625, k_fast);
                if blk < parts + 7 {
                    assert!(fast_c.x_re.is_empty(), "dense ring allocated on pure tiled path");
                }
                for i in 0..out_len {
                    assert!(
                        (out_ref[i] - out_fast[i]).abs() < 1e-4,
                        "block={block} parts={parts} sparse={sparse} blk={blk} i={i}: ref={} fast={}",
                        out_ref[i],
                        out_fast[i]
                    );
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn tiled_avx2_fma_prefetch_boundary_part_counts_exact() {
        let Some(fma) = larp_simd::float::vector_kernels(true) else { return };
        let scalar = larp_simd::float::SCALAR;
        for &parts in &[1usize, 4, 11, 12, 13, 25] {
            let block = 512usize;
            let fft_size = 2 * block;
            let mut laid = vec![0f32; parts * fft_size];
            for k in 0..parts {
                for bin in 0..block {
                    let s = ((k * 29 + bin * 11) % 71) as f32 - 35.0;
                    let c = ((k * 17 + bin * 23) % 67) as f32 - 33.0;
                    let scale = 1.0 / ((block as f32) * (parts as f32) * 4.0);
                    laid[k * fft_size + 2 * bin] = s * scale;
                    laid[k * fft_size + 2 * bin + 1] = if bin == 0 { 0.0 } else { c * scale };
                }
            }
            let spec = IrSpectrum::parse(&laid, block).unwrap();
            let mut ref_c = Convolver::from_spectrum(Arc::clone(&spec));
            let mut fast_c = Convolver::from_spectrum(spec);
            let mut input = vec![0f32; block];
            let mut out_ref = vec![0f32; block];
            let mut out_fast = vec![0f32; block];
            for blk in 0..(parts + 3) {
                for (i, dst) in input.iter_mut().enumerate() {
                    *dst = (((blk * 31 + i * 13) % 83) as f32 - 41.0) / 41.0;
                }
                ref_c.process_with(&input, &mut out_ref, 0.75, scalar);
                fast_c.process_with(&input, &mut out_fast, 0.75, fma);
                for i in 0..block {
                    assert!(
                        (out_ref[i] - out_fast[i]).abs() < 1e-4,
                        "parts={parts} blk={blk} i={i}: ref={} fast={}",
                        out_ref[i],
                        out_fast[i]
                    );
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn ftz_daz_guard_sets_and_restores_mxcsr() {
        let read_mxcsr = || -> u32 {
            let mut v = 0u32;
            unsafe { core::arch::asm!("stmxcsr [{}]", in(reg) &mut v, options(nostack, preserves_flags)) };
            v
        };
        let orig = read_mxcsr();
        {
            let _outer = unsafe { FtzDazGuard::enter() };
            assert_eq!(read_mxcsr() & FtzDazGuard::FTZ_DAZ, FtzDazGuard::FTZ_DAZ);
            // Nested entry when FTZ+DAZ are already set must leave MXCSR untouched on drop.
            let mid = read_mxcsr();
            {
                let _inner = unsafe { FtzDazGuard::enter() };
                assert_eq!(read_mxcsr(), mid);
            }
            assert_eq!(read_mxcsr(), mid);
        }
        assert_eq!(read_mxcsr(), orig);
    }

    #[test]
    fn silent_ir_fast_bypass_skips_fft_and_outputs_zeros() {
        for block in [512usize, 1024] {
            let fft_size = 2 * block;
            let mut near_zero = vec![0.0f32; fft_size];
            near_zero[2] = SILENT_IR_BYPASS_EPS;
            near_zero[5] = -SILENT_IR_BYPASS_EPS * 0.5;
            let spec = IrSpectrum::parse(&near_zero, block).expect("parse near-zero IR");
            assert!(spec.silent, "block {block}: expected silent=true");
            let mut conv = Convolver::from_spectrum(spec);
            assert!(conv.is_silent());
            let input = vec![1.0f32; block];
            let mut out = vec![42.0f32; block];
            conv.process(&input, &mut out, 2.0);
            assert!(out.iter().all(|&s| s == 0.0));
            assert_eq!(conv.active_inputs, 0, "silent IR must bypass FFT input push");

            // Slightly above threshold must NOT bypass.
            let mut active = vec![0.0f32; fft_size];
            active[2] = SILENT_IR_BYPASS_EPS * 10.0;
            let spec_active = IrSpectrum::parse(&active, block).expect("parse active IR");
            assert!(!spec_active.silent);
            let mut conv_active = Convolver::from_spectrum(spec_active);
            conv_active.process(&input, &mut out, 2.0);
            assert!(conv_active.active_inputs > 0);
        }
    }

    #[test]
    fn packed_nyquist_bin_is_preserved_in_ir_and_ring() {
        for block in [512usize, 1024] {
            let n = 2 * block;
            let mut packed = vec![0f32; 2 * n];
            // Pure Nyquist response packed into bin 0's imaginary slot (`win[1]`):
            // `H[0] = 0`, `H[B] = 1.0` -> `Y[B] = B`, IDFT / (2B) = +-0.5 on alternating +1/-1 input.
            let nyq_gain = 1.0f32;
            packed[1] = nyq_gain;
            packed[n] = f32::from_bits(TRAILER);
            let spec = IrSpectrum::parse(&packed, block).expect("pure Nyquist IR must not be silent");
            assert!(!spec.silent);
            assert_eq!(spec.h_nyquist[0], nyq_gain);
            assert_eq!(spec.h_im[0], 0.0, "complex bin 0 imaginary must stay zero");

            let mut conv = Convolver::from_spectrum(spec);
            let input: Vec<f32> = (0..block).map(|i| if i & 1 == 0 { 1.0 } else { -1.0 }).collect();
            let mut out = vec![0f32; block];
            conv.process(&input, &mut out, 1.0);
            assert!(out.iter().enumerate().all(|(i, &v)| {
                let want = if i & 1 == 0 { 0.5 } else { -0.5 };
                (v - want).abs() < 1e-4
            }), "block {block}: out[0]={} out[1]={}", out[0], out[1]);
        }
    }

    #[test]
    fn zero_gain_skips_ifft_while_preserving_bit_exact_history() {
        // Multi-partition IR: block 0 impulse at offset 0, block 1 tail at offset `block`.
        let block = 512usize;
        let mut ir = vec![0.0f32; block + 4];
        ir[0] = 0.5;
        ir[block + 1] = 0.25;
        let spec = IrSpectrum::parse(&layout_for(&ir, block), block).expect("parse multi-part IR");
        let mut fast = Convolver::from_spectrum(Arc::clone(&spec));
        let mut ref_conv = Convolver::from_spectrum(spec);

        let b0: Vec<f32> = (0..block).map(|i| ((i as f32) * 0.03).sin()).collect();
        let b1: Vec<f32> = (0..block).map(|i| ((i as f32) * 0.07).cos()).collect();
        let mut out_fast0 = vec![9.0f32; block];
        let mut out_ref0 = vec![9.0f32; block];
        let mut out_fast1 = vec![0.0f32; block];
        let mut out_ref1 = vec![0.0f32; block];

        fast.process(&b0, &mut out_fast0, 0.0);
        ref_conv.process(&b0, &mut out_ref0, 2.0);
        assert!(out_fast0.iter().all(|&s| s == 0.0), "zero gain outputs clean zeros");
        assert!(fast.active_inputs > 0, "zero gain must still push input FFT into history ring");

        fast.process(&b1, &mut out_fast1, 2.0);
        ref_conv.process(&b1, &mut out_ref1, 2.0);
        assert_eq!(out_fast1, out_ref1, "subsequent block after zero-gain skip must be bit-exact");
    }
}
