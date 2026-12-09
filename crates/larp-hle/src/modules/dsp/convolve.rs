// GIMZZY - modified build, 2026-12-05 (unified 512/1024 AVX2 + Arc<IrSpectrum>, WP-BC12)
//! The DSP's convolution, computed on the CPU for both 512- and 1024-sample blocks.
//!
//! The title hands over each impulse response already in the coprocessor's
//! layout: blocks of `2 * block` floats (`1024` or `2048`), each the unscaled
//! FFT of a `2 * block`-sample window of the response that starts one block
//! before that block's own samples. The bins are interleaved re/im, `0..block`
//! in natural order; bin 0's imaginary slot is 0 (the Nyquist bin is not kept).
//! A last block starting with `0xFFFFACE1` holds the hardware's reduction
//! schedule and is not response data.
//!
//! Both 512- and 1024-sample paths share `larp-simd`'s AVX2/FMA float kernels
//! (`complex_mac`, `butterflies`, `scale`), since both 512 and 1024 are exact
//! multiples of 8 lanes. Immutable IR spectra (`IrSpectrum`) are wrapped in
//! `Arc` so mono-IR stereo streams share one spectrum across L and R channels.

use std::sync::{Arc, OnceLock};

use larp_simd::float::FloatKernels;

const MAX_HALF_FFT: usize = 1024;
const TRAILER: u32 = 0xFFFF_ACE1;

/// The fewest butterflies in a group that go to the vector kernel: one vector's.
const WIDE_STAGE: usize = 8;

/// A half-size complex radix-2 FFT plan (`block` points: `512` for 512-block / 1024-pt RFFT,
/// `1024` for 1024-block / 2048-pt RFFT) paired with real-FFT pack/unpack twiddles.
struct Plan {
    fft_size: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
    rev: Vec<u16>,
    stage_cos: Vec<f32>,
    stage_sin: [Vec<f32>; 2],
    /// Length-`fft_size` twiddles `exp(-i * 2*pi*k / (2*fft_size))` for real-FFT unpack/pack.
    rfft_cos: Vec<f32>,
    rfft_sin: Vec<f32>,
}

impl Plan {
    fn build(fft_size: usize) -> Self {
        let bits = fft_size.trailing_zeros();
        let rev = (0..fft_size)
            .map(|i| (i.reverse_bits() >> (usize::BITS - bits)) as u16)
            .collect();
        let (cos, sin): (Vec<f32>, Vec<f32>) = (0..fft_size / 2)
            .map(|k| {
                let a = -2.0 * std::f64::consts::PI * k as f64 / fft_size as f64;
                (a.cos() as f32, a.sin() as f32)
            })
            .unzip();
        let full_n = 2 * fft_size;
        let (rfft_cos, rfft_sin): (Vec<f32>, Vec<f32>) = (0..fft_size)
            .map(|k| {
                let a = -2.0 * std::f64::consts::PI * k as f64 / full_n as f64;
                (a.cos() as f32, a.sin() as f32)
            })
            .unzip();
        let mut stage_cos = vec![0f32; fft_size - 1];
        let mut stage_sin = [vec![0f32; fft_size - 1], vec![0f32; fft_size - 1]];
        let mut half = 1;
        while half < fft_size {
            let step = fft_size / (2 * half);
            for k in 0..half {
                stage_cos[half - 1 + k] = cos[k * step];
                stage_sin[0][half - 1 + k] = sin[k * step];
                stage_sin[1][half - 1 + k] = -sin[k * step];
            }
            half *= 2;
        }
        Self { fft_size, cos, sin, rev, stage_cos, stage_sin, rfft_cos, rfft_sin }
    }

    #[cfg(test)]
    fn run(&self, re: &mut [f32], im: &mut [f32], inverse: bool) {
        self.run_with(re, im, inverse, larp_simd::float::float_kernels());
    }

    fn run_with(&self, re: &mut [f32], im: &mut [f32], inverse: bool, kernels: FloatKernels) {
        let n = self.fft_size;
        debug_assert_eq!(re.len(), n);
        debug_assert_eq!(im.len(), n);
        for i in 0..n {
            let j = self.rev[i] as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let sign = if inverse { -1.0 } else { 1.0 };
        let mut len = 2;
        while len <= n {
            let half = len / 2;
            let step = n / len;
            if kernels.vector && half >= WIDE_STAGE {
                let (wr, wi) = (
                    &self.stage_cos[half - 1..len - 1],
                    &self.stage_sin[usize::from(inverse)][half - 1..len - 1],
                );
                for start in (0..n).step_by(len) {
                    let (ar, br) = re[start..start + len].split_at_mut(half);
                    let (ai, bi) = im[start..start + len].split_at_mut(half);
                    (kernels.butterflies)(ar, ai, br, bi, wr, wi);
                }
                len *= 2;
                continue;
            }
            for start in (0..n).step_by(len) {
                for k in 0..half {
                    let (wr, wi) = (self.cos[k * step], sign * self.sin[k * step]);
                    let (a, b) = (start + k, start + k + half);
                    let (br, bi) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                    re[b] = re[a] - br;
                    im[b] = im[a] - bi;
                    re[a] += br;
                    im[a] += bi;
                }
            }
            len *= 2;
        }
    }
    /// Unpacks a size-`B` forward complex DFT of even/odd packed real samples into
    /// bins `0..B` of the size-`2B` real DFT (bin 0 imaginary is 0; Nyquist omitted).
    #[inline]
    fn unpack_rfft(&self, z_re: &[f32], z_im: &[f32], out_re: &mut [f32], out_im: &mut [f32]) {
        let b = self.fft_size;
        out_re[0] = z_re[0] + z_im[0];
        out_im[0] = 0.0;
        let wr_tab = &self.rfft_cos;
        let wi_tab = &self.rfft_sin;
        for k in 1..b {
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
        }
    }

    /// Packs bins `0..B` of a conjugate-symmetric size-`2B` real spectrum (with
    /// `Im(Y[0]) = 0` and Nyquist `Y[B] = 0`) into a size-`B` complex spectrum `2U`
    /// whose unscaled size-`B` inverse DFT produces `u[m] = y[2m] + i*y[2m+1]`.
    #[inline]
    fn pack_irfft(&self, y_re: &[f32], y_im: &[f32], u_re: &mut [f32], u_im: &mut [f32]) {
        let b = self.fft_size;
        u_re[0] = y_re[0];
        u_im[0] = y_re[0];
        let wr_tab = &self.rfft_cos;
        let wi_tab = &self.rfft_sin;
        for k in 1..b {
            let bk = b - k;
            let (ar, ai) = (y_re[k], y_im[k]);
            let (br, bi) = (y_re[bk], y_im[bk]);
            let sr = ar + br;
            let si = ai - bi;
            let dr = ar - br;
            let di = ai + bi;
            let (wr, wi) = (wr_tab[k], wi_tab[k]);
            u_re[k] = sr + (wi * dr - wr * di);
            u_im[k] = si + (wr * dr + wi * di);
        }
    }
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

/// Immutable partitioned frequency-domain impulse response shared across channels.
pub(super) struct IrSpectrum {
    pub(super) block: usize,
    pub(super) parts: usize,
    #[cfg(test)]
    pub(super) valid_blocks: usize,
    h_re: Vec<f32>,
    h_im: Vec<f32>,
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
        let mut h_re = vec![0f32; parts * block];
        let mut h_im = vec![0f32; parts * block];
        for k in 0..blocks {
            let win = &ir[k * fft_size..(k + 1) * fft_size];
            for bin in 0..block {
                let (r, i) = (win[2 * bin], win[2 * bin + 1]);
                h_re[k * block + bin] = if r.is_finite() { r } else { 0.0 };
                h_im[k * block + bin] = if i.is_finite() { i } else { 0.0 };
            }
        }
        Some(Arc::new(Self {
            block,
            parts,
            #[cfg(test)]
            valid_blocks,
            h_re,
            h_im,
        }))
    }
}

/// One channel's partitioned frequency-domain convolution state.
pub(super) struct Convolver {
    ir: Arc<IrSpectrum>,
    /// The last `parts` input spectra, a ring; `head` is the newest.
    x_re: Vec<f32>,
    x_im: Vec<f32>,
    head: usize,
    /// Consecutive silent input blocks; skips FFT/IFFT once the ring is silent.
    quiet: usize,
}

impl Convolver {
    pub(super) fn from_spectrum(ir: Arc<IrSpectrum>) -> Self {
        let len = ir.parts * ir.block;
        Self {
            ir,
            x_re: vec![0f32; len],
            x_im: vec![0f32; len],
            head: 0,
            quiet: usize::MAX,
        }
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
        let n = 2 * b;
        let half_b = b / 2;
        let parts = self.ir.parts;
        let fft = plan(b);

        let silent = input.iter().take(b).all(|&v| v == 0.0 || !v.is_finite());
        self.quiet = if silent { self.quiet.saturating_add(1) } else { 0 };
        self.head = (self.head + 1) % parts;
        let slot = self.head * b;
        if silent {
            self.x_re[slot..slot + b].fill(0.0);
            self.x_im[slot..slot + b].fill(0.0);
            if self.quiet >= parts {
                let out_len = output.len().min(b);
                output[..out_len].fill(0.0);
                return;
            }
        } else {
            // Pack real input `x[0..b]` (with zero-padded second half `x[b..2b] = 0`)
            // into a size-`b` complex array `z[m] = x[2m] + i*x[2m+1]` for `m < b/2`.
            let mut re = [0f32; MAX_HALF_FFT];
            let mut im = [0f32; MAX_HALF_FFT];
            let in_len = input.len().min(b);
            let pairs = in_len / 2;
            for m in 0..pairs {
                let a = input[2 * m];
                let c = input[2 * m + 1];
                re[m] = if a.is_finite() { a } else { 0.0 };
                im[m] = if c.is_finite() { c } else { 0.0 };
            }
            if in_len % 2 == 1 {
                let a = input[in_len - 1];
                re[pairs] = if a.is_finite() { a } else { 0.0 };
            }
            fft.run_with(&mut re[..b], &mut im[..b], false, kernels);
            fft.unpack_rfft(
                &re[..b],
                &im[..b],
                &mut self.x_re[slot..slot + b],
                &mut self.x_im[slot..slot + b],
            );
        }
        // Sum over k of X[t-k] * H[k]
        let mut yr = [0f32; MAX_HALF_FFT];
        let mut yi = [0f32; MAX_HALF_FFT];
        for k in 0..parts {
            let x = ((self.head + parts - k) % parts) * b;
            let h = k * b;
            let (xr, xi) = (&self.x_re[x..x + b], &self.x_im[x..x + b]);
            let (hr, hi) = (&self.ir.h_re[h..h + b], &self.ir.h_im[h..h + b]);
            (kernels.complex_mac)(&mut yr[..b], &mut yi[..b], xr, xi, hr, hi);
        }
        // Inverse half-size RFFT (exact scale; `Im(Y[0]) = 0`, Nyquist = 0).
        yi[0] = 0.0;
        let mut ur = [0f32; MAX_HALF_FFT];
        let mut ui = [0f32; MAX_HALF_FFT];
        fft.pack_irfft(&yr[..b], &yi[..b], &mut ur[..b], &mut ui[..b]);
        fft.run_with(&mut ur[..b], &mut ui[..b], true, kernels);
        let scale = gain / n as f32;
        let out_n = output.len().min(b);
        let out_pairs = out_n / 2;
        for j in 0..out_pairs {
            output[2 * j] = ur[half_b + j] * scale;
            output[2 * j + 1] = ui[half_b + j] * scale;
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
        fft.unpack_rfft(&z_re, &z_im, &mut re, &mut im);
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
    fn a_silent_ring_gives_silence() {
        let mut c = Convolver::new(&layout(&[1.0, 0.5])).unwrap();
        let mut out = vec![1f32; 1024];
        for _ in 0..4 {
            c.process(&[0.0; 1024], &mut out, 1.0);
        }
        assert!(out.iter().all(|&v| v == 0.0));
    }
}
