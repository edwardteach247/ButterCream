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

const MAX_FFT: usize = 2048;
const TRAILER: u32 = 0xFFFF_ACE1;

/// The fewest butterflies in a group that go to the vector kernel: one vector's.
const WIDE_STAGE: usize = 8;

/// A complex radix-2 FFT plan of `fft_size` points (`1024` for 512-block, `2048` for 1024-block).
struct Plan {
    fft_size: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
    rev: Vec<u16>,
    stage_cos: Vec<f32>,
    stage_sin: [Vec<f32>; 2],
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
        Self { fft_size, cos, sin, rev, stage_cos, stage_sin }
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
}

fn plan(block: usize) -> &'static Plan {
    static PLAN_512: OnceLock<Plan> = OnceLock::new();
    static PLAN_1024: OnceLock<Plan> = OnceLock::new();
    match block {
        512 => PLAN_512.get_or_init(|| Plan::build(1024)),
        1024 => PLAN_1024.get_or_init(|| Plan::build(2048)),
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
            let mut re = [0f32; MAX_FFT];
            let mut im = [0f32; MAX_FFT];
            for (r, &v) in re[..b].iter_mut().zip(input.iter().take(b)) {
                *r = if v.is_finite() { v } else { 0.0 };
            }
            fft.run_with(&mut re[..n], &mut im[..n], false, kernels);
            self.x_re[slot..slot + b].copy_from_slice(&re[..b]);
            self.x_im[slot..slot + b].copy_from_slice(&im[..b]);
        }
        // Sum over k of X[t-k] * H[k]
        let mut yr = [0f32; MAX_FFT];
        let mut yi = [0f32; MAX_FFT];
        for k in 0..parts {
            let x = ((self.head + parts - k) % parts) * b;
            let h = k * b;
            let (xr, xi) = (&self.x_re[x..x + b], &self.x_im[x..x + b]);
            let (hr, hi) = (&self.ir.h_re[h..h + b], &self.ir.h_im[h..h + b]);
            (kernels.complex_mac)(&mut yr[..b], &mut yi[..b], xr, xi, hr, hi);
        }
        // Conjugate symmetry of a real signal's spectrum (Nyquist stays 0).
        for bin in 1..b {
            yr[n - bin] = yr[bin];
            yi[n - bin] = -yi[bin];
        }
        yi[0] = 0.0;
        fft.run_with(&mut yr[..n], &mut yi[..n], true, kernels);
        let scale = gain / n as f32;
        let out_n = output.len().min(b);
        (kernels.scale)(&mut output[..out_n], &yr[b..b + out_n], scale);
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
        let mut re = vec![0f32; n];
        let mut im = vec![0f32; n];
        for (i, r) in re.iter_mut().enumerate() {
            let t = (k * block + i) as isize - block as isize;
            if t >= 0 && (t as usize) < ir.len() {
                *r = ir[t as usize];
            }
        }
        fft.run(&mut re, &mut im, false);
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
            let n = 2 * block;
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
