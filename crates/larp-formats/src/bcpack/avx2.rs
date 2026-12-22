//! True 16-lane AVX2 rANS lane decoder + mode-specialized BC6H & 1-pass SWAR
//! BC1/BC3/BC4/BC5/BC7 block rebuilders (off with `LARP_BCPACK_SCALAR=1`).
//!
//! Wired directly behind [`super::wide`] AVX-512VBMI2 in [`super::fast`] with
//! zero extra intermediate output copy:
//! - On AVX-512VBMI2 CPUs, [`super::wide::lanes`] decodes rANS and the SWAR /
//!   mode-specialized rebuilders below (plus BMI2 [`super::bc7_fast`]) rebuild
//!   all BC1..BC7 blocks directly into the caller's destination.
//! - On AVX2-only CPUs (Intel 12th–14th/200S, AMD Zen 2/3), [`lanes`] runs all
//!   12 or 16 rANS lanes in parallel in 256-bit AVX2 registers (`16 × u16`)
//!   with table-free segment search and `mulhi_epu16` reciprocal division.
//!
//! Output, bytes taken, partial writes on error, and error values match
//! [`super::decode`] and [`super::lanes`] bit-for-bit.
//!
//! # Third-Party Notices & Attribution (MIT License Chain)
//!
//! Algorithms and layouts adapted from `fast-bcpack` v0.2.0 (`d796816`,
//! `MIT OR Apache-2.0`) and its upstream MIT attribution chain:
//!
//! - [fast-bcpack](https://github.com/SergeAx/fast-bcpack) — Copyright (c) 2026 Sergey Aksenov
//! - [bcpack-rs](https://github.com/Ahmet-Dedeler/bcpack-rs) — Copyright (c) 2026 Ahmet Dedeler
//! - [silicon-rans](https://github.com/microsoft/silicon-rans) — Copyright (c) Microsoft Corporation.
//! - [Xbox2Windows](https://github.com/R0Y00/Xbox2Windows/pull/3293) — Copyright (c) 2026 Xbox2Windows contributors
//! - [gta6x](https://github.com/HolyRoses/gta6-explorer) — Copyright (c) 2026 HolyRoses
//! - [bcdec](https://github.com/iOrange/bcdec) BC6H field layouts — Copyright (c) 2022 Sergii Kudlai
//!
//! ## MIT License
//!
//! Permission is hereby granted, free of charge, to any person obtaining a copy
//! of this software and associated documentation files (the "Software"), to deal
//! in the Software without restriction, including without limitation the rights
//! to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//! copies of the Software, and to permit persons to whom the Software is
//! furnished to do so, subject to the following conditions:
//!
//! The above copyright notice and this permission notice shall be included in all
//! copies or substantial portions of the Software.
//!
//! THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//! IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//! FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//! AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//! LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//! OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//! SOFTWARE.

use super::{
    ANCHOR2, ANCHOR3A, ANCHOR3B, BC6_BITS, BC6_CODE, BC6_LAYOUT, BC7_INDEX, BUCKETS, Bc6Ep, Bc6Ix,
    Bits, Error, IDLE_ROUNDS, LOW, MODELS, Plain, ROUND_BYTES, Tables, bc6_index_bits,
    bc7_precision, interleave, pbits, references, rotation,
};
use std::arch::x86_64::*;

/// One model's precomputed parameters for both 16-lane AVX2 segment search
/// (`starts`, `freqs`, `magic`) and cold single-lane scalar fallback.
#[derive(Clone, Copy)]
pub(super) struct ModelTable {
    /// Segment starts 1..BUCKETS for signed `vpcmpgtw`: `(start - 1) ^ 0x8000`
    /// (`0x7fff` for buckets absent from the model).
    starts: [u16; BUCKETS - 1],
    /// Per-bucket symbol frequency (`freq[0] - 1` for bucket 0).
    freqs: [u16; BUCKETS],
    /// `(0x10000 / freq).min(0xffff)` for `vpmulhuw` quotient estimate.
    magic: [u16; BUCKETS],
    /// Window hint for cold scalar fallback.
    win: [u8; 256],
    /// Scalar bucket starts (`start[0] = 0`, unused entries = `65536`).
    start: [u32; BUCKETS + 1],
    /// Scalar effective bucket frequencies (`freq[0] - 1` for bucket 0).
    freq: [u32; BUCKETS],
    /// Scalar `ceil(2^32 / freq)` reciprocals (0 for bucket 0).
    recip: [u64; BUCKETS],
}

/// Builds the per-model decode tables from the parsed frequencies and starts.
pub(super) fn models(
    freq: &[[u32; BUCKETS]; MODELS],
    start: &[[u32; BUCKETS + 1]; MODELS],
) -> Box<[ModelTable; MODELS]> {
    let none = ModelTable {
        starts: [0x7fff; BUCKETS - 1],
        freqs: [0; BUCKETS],
        magic: [0; BUCKETS],
        win: [0; 256],
        start: [0; BUCKETS + 1],
        freq: [0; BUCKETS],
        recip: [0; BUCKETS],
    };
    let mut models = Box::new([none; MODELS]);
    for (m, mt) in models.iter_mut().enumerate() {
        let used = m / 16 + 2;
        mt.start = start[m];
        for k in 0..BUCKETS - 1 {
            let s = start[m][k + 1];
            mt.starts[k] = (s.wrapping_sub(1) as u16) ^ 0x8000;
        }
        for b in 0..used {
            let eff = if b == 0 {
                freq[m][0].saturating_sub(1)
            } else {
                freq[m][b]
            };
            mt.freq[b] = eff;
            mt.freqs[b] = eff as u16;
            mt.magic[b] = if eff == 0 {
                0
            } else {
                (0x10000 / eff).min(0xffff) as u16
            };
            mt.recip[b] = if b == 0 || eff == 0 {
                0
            } else {
                (1u64 << 32).div_ceil(u64::from(eff))
            };
        }
        for (window, w) in mt.win.iter_mut().enumerate() {
            let first = (window as u32) << 8;
            let idx = start[m][1..].iter().filter(|&&s| s <= first).count();
            let crosses = start[m][idx + 1] <= first + 255;
            *w = idx as u8 | if crosses { 0x80 } else { 0 };
        }
    }
    models
}

/// One rANS symbol of model `mt` from state `x` (`slot = x & 0xffff != 0`):
/// `(symbol, next state)`. Used by the cold single-lane fallback.
#[inline(always)]
fn decode_symbol_model(mt: &ModelTable, x: u32) -> (u8, u32) {
    let slot = x & 0xffff;
    let entry = mt.win[(slot >> 8) as usize];
    let b = if entry & 0x80 == 0 {
        usize::from(entry)
    } else {
        let mut b = usize::from(entry & 0x7f);
        while mt.start[b + 1] <= slot {
            b += 1;
        }
        b
    };
    let f = mt.freq[b];
    if b == 0 {
        let rem = slot - 1;
        (0, (x >> 16).wrapping_mul(f).wrapping_add(rem))
    } else {
        let offset = slot - mt.start[b];
        let q = ((u64::from(offset) * mt.recip[b]) >> 32) as u32;
        let sym = ((1u32 << (b - 1)) + q) as u8;
        let rem = offset - q * f;
        (sym, (x >> 16).wrapping_mul(f).wrapping_add(rem))
    }
}

/// Whether the 1-pass SWAR / mode-specialized block rebuilders run (always on
/// unless `LARP_BCPACK_SCALAR=1`).
pub(super) fn swar_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("LARP_BCPACK_SCALAR").is_some_and(|v| v == "1"))
}

/// Whether the 16-lane AVX2 rANS decoder runs (read once).
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("bmi1")
            && std::is_x86_feature_detected!("popcnt")
            && std::is_x86_feature_detected!("lzcnt")
            && swar_on()
    })
}

/// Runs the 16-lane AVX2 rANS decoder when enabled and supported.
pub(super) fn lanes(
    t: &Tables,
    widths: &[u8],
    per: usize,
    blocks: usize,
    src: &[u8],
    records: &mut [u8],
) -> Option<Result<usize, Error>> {
    if !on() {
        return None;
    }
    lanes_unchecked(t, widths, per, blocks, src, records)
}

/// Runs the 16-lane AVX2 rANS decoder directly when the CPU supports AVX2
/// (used by tests to exercise the AVX2 path even on AVX-512 hosts).
pub(super) fn lanes_unchecked(
    t: &Tables,
    widths: &[u8],
    per: usize,
    blocks: usize,
    src: &[u8],
    records: &mut [u8],
) -> Option<Result<usize, Error>> {
    if !(std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("bmi1")
        && std::is_x86_feature_detected!("popcnt")
        && std::is_x86_feature_detected!("lzcnt"))
        || records.len() != blocks * widths.len() * per
        || u32::try_from(blocks.checked_mul(per)?).is_err()
    {
        return None;
    }
    // SAFETY: CPU feature flags checked above.
    Some(unsafe {
        match (widths.len(), per) {
            (12, 1) => {
                lanes_slice_avx2::<12, 1>(t, widths.try_into().unwrap(), blocks, src, records)
            }
            (12, 2) => {
                lanes_slice_avx2::<12, 2>(t, widths.try_into().unwrap(), blocks, src, records)
            }
            (16, 2) => {
                lanes_slice_avx2::<16, 2>(t, widths.try_into().unwrap(), blocks, src, records)
            }
            _ => return None,
        }
    })
}

// ============================================================================
// True 16-lane AVX2 rANS lane decoder (`fast-bcpack` `rans/avx2.rs` design)
// ============================================================================

#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct V16([u16; 16]);

/// Per 8-bit mask, how many of its set bits lie below each bit index `0..8`.
const PREFIX: [[u8; 8]; 256] = {
    let mut t = [[0u8; 8]; 256];
    let mut m = 0usize;
    while m < 256 {
        let (mut j, mut below) = (0usize, 0u8);
        while j < 8 {
            t[m][j] = below;
            below += ((m >> j) & 1) as u8;
            j += 1;
        }
        m += 1;
    }
    t
};

/// Per 8-bit mask `m` and budget `k in 0..=8`, keeps only the lowest `k` set bits of `m`.
const KEEP: [[u8; 9]; 256] = {
    let mut t = [[0u8; 9]; 256];
    let mut m = 0usize;
    while m < 256 {
        let (mut j, mut k, mut kept) = (0usize, 1usize, 0u8);
        while j < 8 {
            if (m >> j) & 1 == 1 {
                kept |= 1 << j;
                t[m][k] = kept;
                k += 1;
            }
            j += 1;
        }
        while k < 9 {
            t[m][k] = kept;
            k += 1;
        }
        m += 1;
    }
    t
};

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn expand16(m: u32) -> __m256i {
    let bits = _mm256_setr_epi16(
        1,
        2,
        4,
        8,
        16,
        32,
        64,
        128,
        256,
        512,
        1024,
        2048,
        4096,
        8192,
        16384,
        i16::MIN,
    );
    _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16(m as i16), bits), bits)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn movemask16(a: __m256i, b: __m256i) -> (u32, u32) {
    let m = _mm256_movemask_epi8(_mm256_packs_epi16(a, b)) as u32;
    (
        (m & 0xff) | ((m >> 8) & 0xff00),
        ((m >> 8) & 0xff) | ((m >> 16) & 0xff00),
    )
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load16(v: &V16) -> __m256i {
    // SAFETY: V16 is 32-byte aligned, 16 u16 elements.
    unsafe { _mm256_load_si256(v.0.as_ptr().cast()) }
}

/// Persistent lane state for cold scalar transitions + transposed 16-lane model
/// columns read by the hot AVX2 vector loop.
struct LaneState<'a> {
    x: [u32; 16],
    ib: [u8; 16],
    left: [u32; 16],
    out: [u8; 16],
    remaining: [usize; 16],
    phase: [u8; 16],
    /// Bit 0 = long (3-byte header), bit 1 = reset.
    flags: [u8; 16],
    zeros: [u8; 16],
    model: [&'a ModelTable; 16],
    starts: [V16; BUCKETS - 1],
    freqs: [V16; BUCKETS],
    magic: [V16; BUCKETS],
    ib_full: u32,
    need: u32,
    out_mask: u32,
    in_proc: u32,
    in_drain: u32,
    finished: u32,
}

impl<'a> LaneState<'a> {
    fn new(t: &'a Tables, n: usize, total_pos: usize) -> Self {
        let full = (1u32 << n) - 1;
        let m0 = &t.models[0];
        let mut s = Self {
            x: [0; 16],
            ib: [0; 16],
            left: [0; 16],
            out: [0; 16],
            remaining: [total_pos; 16],
            phase: [0; 16],
            flags: [0; 16],
            zeros: [0; 16],
            model: [m0; 16],
            starts: [V16([0x7fff; 16]); BUCKETS - 1],
            freqs: [V16([0; 16]); BUCKETS],
            magic: [V16([0; 16]); BUCKETS],
            ib_full: 0,
            need: full,
            out_mask: 0,
            in_proc: 0,
            in_drain: 0,
            finished: 0,
        };
        for j in 0..16 {
            s.set_model(j, m0);
        }
        s
    }

    #[inline]
    fn set_model(&mut self, j: usize, mt: &'a ModelTable) {
        self.model[j] = mt;
        for k in 0..BUCKETS - 1 {
            self.starts[k].0[j] = mt.starts[k];
        }
        for b in 0..BUCKETS {
            self.freqs[b].0[j] = mt.freqs[b];
            self.magic[b].0[j] = mt.magic[b];
        }
    }

    /// Cold single-lane step for headers, fragment ends, reset trailing-zero
    /// refills, `left > 65535`, final-row completions, and slot-0 faults.
    /// Returns `Ok(phase_changed)`.
    #[inline]
    fn step_one(&mut self, t: &'a Tables, widths: &[u8], j: usize) -> Result<bool, Error> {
        let bit = 1u32 << j;
        let prev_phase = self.phase[j];
        if prev_phase == 5 {
            return Ok(false);
        }
        if prev_phase < 3 {
            if self.ib_full & bit == 0 {
                return Ok(false);
            }
            let b = self.ib[j];
            self.ib_full &= !bit;
            self.need |= bit;
            match prev_phase {
                0 => {
                    let group = widths[j] - (b >> 6);
                    let m = usize::from(group * 16 + (b & 15));
                    self.set_model(j, &t.models[m]);
                    self.flags[j] = u8::from(b & 0x20 != 0) | (u8::from(b & 0x10 != 0) << 1);
                    self.left[j] = 0;
                    self.phase[j] = 1;
                }
                1 if self.flags[j] & 1 != 0 => {
                    self.left[j] = u32::from(b);
                    self.phase[j] = 2;
                }
                1 => {
                    self.left[j] = u32::from(b) + 1;
                    self.phase[j] = 3;
                    self.in_proc |= bit;
                }
                _ => {
                    self.left[j] = ((u32::from(b) << 8) | self.left[j]) + 257;
                    self.phase[j] = 3;
                    self.in_proc |= bit;
                }
            }
            return Ok(true);
        }
        let mut x = self.x[j];
        if prev_phase == 3 && x < LOW && (self.ib_full & bit) != 0 {
            self.left[j] = self.left[j].wrapping_sub(1);
            x = (x << 8) | u32::from(self.ib[j]);
            self.ib_full &= !bit;
        }
        let is_reset = (self.flags[j] & 2) != 0;
        if is_reset && self.left[j] == 0 {
            while x != 0 && x < LOW && self.zeros[j] < 2 {
                x <<= 8;
                self.zeros[j] += 1;
            }
        }
        if prev_phase == 3 && self.left[j] != 0 && (self.ib_full & bit) == 0 {
            self.need |= bit;
        } else {
            self.need &= !bit;
        }
        let before = x;
        if before > LOW && self.remaining[j] != 0 {
            if (x & 0xffff) == 0 {
                return Err(Error("unused rANS slot"));
            }
            let (sym, next_x) = decode_symbol_model(self.model[j], x);
            self.x[j] = next_x;
            self.out[j] = sym;
            self.out_mask |= bit;
            self.remaining[j] -= 1;
        } else {
            self.x[j] = x;
        }
        let read = prev_phase == 3 && self.left[j] == 0;
        let drained = prev_phase == 4 && before <= LOW;
        if (read || drained) && self.remaining[j] == 0 {
            self.phase[j] = 5;
            self.in_proc &= !bit;
            self.in_drain &= !bit;
            self.finished |= bit;
            self.need &= !bit;
        } else if read && before != LOW {
            self.phase[j] = 4;
            self.in_proc &= !bit;
            self.in_drain |= bit;
        } else if read || drained {
            if is_reset && before != LOW {
                return Err(Error("invalid flushed fragment"));
            }
            self.phase[j] = 0;
            self.zeros[j] = 0;
            self.in_proc &= !bit;
            self.in_drain &= !bit;
            if (self.ib_full & bit) == 0 {
                self.need |= bit;
            } else {
                self.need &= !bit;
            }
            if is_reset {
                self.x[j] = 0;
            }
        }
        Ok(self.phase[j] != prev_phase)
    }

    #[cold]
    #[inline(never)]
    fn step_scalar(
        &mut self,
        t: &'a Tables,
        widths: &[u8],
        mut mask: u32,
        total_pos: usize,
        pos: usize,
        done: u32,
    ) -> Result<bool, Error> {
        for j in 0..widths.len() {
            if self.finished & (1u32 << j) == 0 {
                let delivered = (((done >> j) & 1) + ((self.out_mask >> j) & 1)) as usize;
                self.remaining[j] = total_pos - pos - delivered;
            }
        }
        let mut changed = false;
        while mask != 0 {
            let j = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            changed |= self.step_one(t, widths, j)?;
        }
        Ok(changed)
    }
}

/// Register-resident per-round lane state (16 × u16 per vector).
struct Hot {
    xh: __m256i,
    xl: __m256i,
    ib: __m256i,
    in_rem: __m256i,
    out: __m256i,
    /// Lanes whose `left > 65535` (stepped scalar until `left <= 65535`).
    wide: u32,
    ib_full: u32,
    need: u32,
    out_mask: u32,
    in_proc: u32,
    in_drain: u32,
}

impl Hot {
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load(s: &LaneState<'_>) -> Self {
        let mut v = [V16([0; 16]); 5];
        let mut wide = 0u32;
        for j in 0..16 {
            v[0].0[j] = (s.x[j] >> 16) as u16;
            v[1].0[j] = s.x[j] as u16;
            v[2].0[j] = u16::from(s.ib[j]);
            v[3].0[j] = s.left[j].min(0xffff) as u16;
            v[4].0[j] = u16::from(s.out[j]);
            wide |= u32::from(s.left[j] > 0xffff) << j;
        }
        // SAFETY: V16 arrays are 32-byte aligned; AVX2 enabled.
        unsafe {
            Self {
                xh: load16(&v[0]),
                xl: load16(&v[1]),
                ib: load16(&v[2]),
                in_rem: load16(&v[3]),
                out: load16(&v[4]),
                wide,
                ib_full: s.ib_full,
                need: s.need,
                out_mask: s.out_mask,
                in_proc: s.in_proc,
                in_drain: s.in_drain,
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn store(&self, s: &mut LaneState<'_>) {
        let mut v = [V16([0; 16]); 5];
        // SAFETY: V16 arrays are 32-byte aligned; AVX2 enabled.
        unsafe {
            _mm256_store_si256(v[0].0.as_mut_ptr().cast(), self.xh);
            _mm256_store_si256(v[1].0.as_mut_ptr().cast(), self.xl);
            _mm256_store_si256(v[2].0.as_mut_ptr().cast(), self.ib);
            _mm256_store_si256(v[3].0.as_mut_ptr().cast(), self.in_rem);
            _mm256_store_si256(v[4].0.as_mut_ptr().cast(), self.out);
        }
        for j in 0..16 {
            s.x[j] = (u32::from(v[0].0[j]) << 16) | u32::from(v[1].0[j]);
            s.ib[j] = v[2].0[j] as u8;
            if (self.wide >> j) & 1 == 0 {
                s.left[j] = u32::from(v[3].0[j]);
            }
            s.out[j] = v[4].0[j] as u8;
        }
        s.ib_full = self.ib_full;
        s.need = self.need;
        s.out_mask = self.out_mask;
        s.in_proc = self.in_proc;
        s.in_drain = self.in_drain;
    }

    /// Steps every lane in `run` simultaneously in AVX2 (`16 × u16`), leaving
    /// any lane that hits a fragment end (`proc_end` / `drain_end`) or `slot == 0`
    /// untouched and returning its bit mask for scalar handling.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn step_vector(&mut self, s: &LaneState<'_>, run: u32) -> u32 {
        // SAFETY: AVX2 enabled by target_feature; all table arrays are V16.
        unsafe {
            let zero = _mm256_setzero_si256();
            let one = _mm256_set1_epi16(1);
            let act = expand16(run);
            let proc_ = expand16(self.in_proc);
            let (xh, xl) = (self.xh, self.xl);

            // Active PROC lanes with x < 2^24 consume their latched byte (guaranteed
            // present because any non-stalled PROC lane with left > 0 has ib_full == 1).
            let low = _mm256_cmpeq_epi16(_mm256_srli_epi16::<8>(xh), zero);
            let mut take = _mm256_and_si256(_mm256_and_si256(act, proc_), low);
            let rh = _mm256_or_si256(_mm256_slli_epi16::<8>(xh), _mm256_srli_epi16::<8>(xl));
            let rl = _mm256_or_si256(_mm256_slli_epi16::<8>(xl), self.ib);
            let mut xh1 = _mm256_blendv_epi8(xh, rh, take);
            let mut xl1 = _mm256_blendv_epi8(xl, rl, take);
            // Adding all-ones (-1) decrements in_rem on taken lanes.
            let mut in_rem = _mm256_add_epi16(self.in_rem, take);

            // x <= 2^24 iff (xh1 < 256) || (xh1 == 256 && xl1 == 0).
            let le = _mm256_cmpeq_epi16(
                _mm256_subs_epu16(
                    _mm256_or_si256(xh1, _mm256_min_epu16(xl1, one)),
                    _mm256_set1_epi16(256),
                ),
                zero,
            );
            let mut dec = _mm256_andnot_si256(le, act);
            let proc_end = _mm256_and_si256(_mm256_and_si256(act, proc_), _mm256_cmpeq_epi16(in_rem, zero));
            let drain_end = _mm256_and_si256(_mm256_andnot_si256(proc_, act), le);
            let slot0 = _mm256_and_si256(dec, _mm256_cmpeq_epi16(xl1, zero));
            let bad = _mm256_or_si256(_mm256_or_si256(proc_end, drain_end), slot0);
            let mut bad_lanes = 0u32;
            if _mm256_testz_si256(bad, bad) == 0 {
                take = _mm256_andnot_si256(bad, take);
                dec = _mm256_andnot_si256(bad, dec);
                xh1 = _mm256_blendv_epi8(xh, rh, take);
                xl1 = _mm256_blendv_epi8(xl, rl, take);
                in_rem = _mm256_add_epi16(self.in_rem, take);
                bad_lanes = movemask16(bad, bad).0;
            }

            // Table-free 16-lane segment search (8 bucket boundaries for 9 buckets).
            let slotx = _mm256_xor_si256(xl1, _mm256_set1_epi16(i16::MIN));
            let mut lo = _mm256_set1_epi16(i16::MIN);
            let mut f = load16(&s.freqs[0]);
            let mut m = load16(&s.magic[0]);
            let mut seg = zero;
            for k in 0..BUCKETS - 1 {
                let start = load16(&s.starts[k]);
                let below = _mm256_cmpgt_epi16(slotx, start);
                lo = _mm256_blendv_epi8(lo, start, below);
                f = _mm256_blendv_epi8(f, load16(&s.freqs[k + 1]), below);
                m = _mm256_blendv_epi8(m, load16(&s.magic[k + 1]), below);
                seg = _mm256_sub_epi16(seg, below);
            }
            // Exact quotient & remainder via mulhi_epu16 + single correction step.
            let off = _mm256_sub_epi16(_mm256_sub_epi16(slotx, lo), one);
            let q = _mm256_mulhi_epu16(off, m);
            let r = _mm256_sub_epi16(off, _mm256_mullo_epi16(q, f));
            let short = _mm256_cmpeq_epi16(_mm256_max_epu16(r, f), r);
            let q = _mm256_sub_epi16(q, short);
            let r = _mm256_sub_epi16(r, _mm256_and_si256(f, short));

            // seg in 0..=8 -> base = 0, 1, 2, 4, 8, 16, 32, 64, 128 (high byte reads bases[0] = 0).
            let bases = _mm256_setr_epi8(
                0, 1, 2, 4, 8, 16, 32, 64, -128, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 4, 8, 16, 32, 64,
                -128, 0, 0, 0, 0, 0, 0, 0,
            );
            let sym = _mm256_add_epi16(_mm256_shuffle_epi8(bases, seg), q);

            // next_x = (xh1 * f) + r as two u16 halves with unsigned carry propagation.
            let nxl = _mm256_add_epi16(_mm256_mullo_epi16(xh1, f), r);
            let no_carry = _mm256_cmpeq_epi16(_mm256_max_epu16(nxl, r), nxl);
            let nxh = _mm256_add_epi16(
                _mm256_mulhi_epu16(xh1, f),
                _mm256_add_epi16(no_carry, one),
            );

            self.out = _mm256_blendv_epi8(self.out, sym, dec);
            self.xh = _mm256_blendv_epi8(xh1, nxh, dec);
            self.xl = _mm256_blendv_epi8(xl1, nxl, dec);
            self.in_rem = in_rem;

            let (took, decoded) = movemask16(take, dec);
            let done_vec = run & !bad_lanes;
            self.ib_full &= !took;
            // Every lane finished by step_vector has in_rem > 0 (PROC) or is in DRAIN:
            // it needs a byte iff it just consumed its latched byte.
            self.need = (self.need & !done_vec) | took;
            self.out_mask |= decoded;
            bad_lanes
        }
    }
}

/// Flushes any partially accumulated row symbols on the cold error path so
/// `records` matches scalar [`super::lanes`] byte-for-byte even when a stream fails.
#[cold]
#[target_feature(enable = "avx2")]
unsafe fn flush_partial_records<const N: usize, const PER: usize>(
    records: &mut [u8],
    pos: usize,
    done: u32,
    first: __m128i,
    cur: __m256i,
) {
    let stride = N * PER;
    let block_base = (pos / PER) * stride;
    let sub = pos % PER;
    if PER == 2 && sub == 1 {
        let mut prev = [0u8; 16];
        // SAFETY: 16-byte stack buffer; AVX2 enabled.
        unsafe { _mm_storeu_si128(prev.as_mut_ptr().cast(), first) };
        for (j, &b) in prev[..N].iter().enumerate() {
            records[block_base + j * 2] = b;
        }
    }
    if done != 0 {
        let mut row = [0u16; 16];
        // SAFETY: 32-byte stack buffer; AVX2 enabled.
        unsafe { _mm256_storeu_si256(row.as_mut_ptr().cast(), cur) };
        let mut m = done;
        while m != 0 {
            let j = m.trailing_zeros() as usize;
            m &= m - 1;
            records[block_base + j * PER + sub] = row[j] as u8;
        }
    }
}

#[target_feature(enable = "avx2,bmi1,popcnt,lzcnt")]
unsafe fn lanes_slice_avx2<const N: usize, const PER: usize>(
    t: &Tables,
    widths: &[u8; N],
    blocks: usize,
    src: &[u8],
    records: &mut [u8],
) -> Result<usize, Error> {
    let stride = N * PER;
    let total_pos = blocks * PER;
    debug_assert!(N <= 16);
    debug_assert!(records.len() >= blocks * stride);

    let full = (1u32 << N) - 1;
    let mut s = LaneState::new(t, N, total_pos);
    // SAFETY: target_feature enables AVX2.
    let mut h = unsafe { Hot::load(&s) };

    let mut stalled_mask = 0u32;
    let mut src_pos = 0usize;
    let mut pos = 0usize;
    let mut done = 0u32;
    let mut idle = 0u32;
    let mut cur = _mm256_setzero_si256();
    let mut first = _mm_setzero_si128();

    while pos < total_pos || s.finished != full {
        // Phase A: step every non-stalled lane.
        let active = full & !stalled_mask;
        let exhausted = match total_pos - pos {
            0 | 1 => full,
            2 => done,
            _ => 0,
        };
        let vector = active & (h.in_proc | h.in_drain) & !exhausted & !h.wide;
        let mut scalar = active & !vector & !s.finished;
        if vector != 0 {
            // SAFETY: AVX2 enabled; all `vector` lanes are in PROC/DRAIN with remaining >= 2.
            scalar |= unsafe { h.step_vector(&s, vector) };
        }
        let mut phase_changed = false;
        if scalar != 0 {
            // SAFETY: AVX2 enabled.
            unsafe { h.store(&mut s) };
            match s.step_scalar(t, widths, scalar, total_pos, pos, done) {
                Ok(changed) => phase_changed = changed,
                Err(e) => {
                    // SAFETY: AVX2 enabled.
                    unsafe { flush_partial_records::<N, PER>(records, pos, done, first, cur) };
                    return Err(e);
                }
            }
            // SAFETY: AVX2 enabled.
            h = unsafe { Hot::load(&s) };
        }

        // Phase B: grant up to ROUND_BYTES (8) input bytes in lane order, directly into `h.ib`.
        let waiting = h.out_mask & done;
        let requests = h.need & !waiting & full;
        let avail = (src.len() - src_pos).min(ROUND_BYTES);
        let take_n: usize;
        if requests == 0 || avail == 0 {
            take_n = 0;
            stalled_mask = waiting | requests;
        } else {
            let req_lo = (requests & 0xff) as usize;
            let req_hi = ((requests >> 8) & 0xff) as usize;
            let below_hi = req_lo.count_ones() as usize;
            let lo = KEEP[req_lo][avail];
            let hi = KEEP[req_hi][avail.saturating_sub(below_hi)];
            let fed = u32::from(lo) | (u32::from(hi) << 8);
            take_n = fed.count_ones() as usize;

            let bytes = match src.get(src_pos..src_pos + 8) {
                Some(b) => u64::from_le_bytes(b.try_into().unwrap()),
                None => {
                    let mut tail = [0u8; 8];
                    tail[..src.len() - src_pos].copy_from_slice(&src[src_pos..]);
                    u64::from_le_bytes(tail)
                }
            };
            let index = _mm256_or_si256(
                _mm256_cvtepu8_epi16(_mm_set_epi64x(
                    u64::from_le_bytes(PREFIX[req_hi])
                        .wrapping_add(0x0101_0101_0101_0101u64 * below_hi as u64)
                        as i64,
                    u64::from_le_bytes(PREFIX[req_lo]) as i64,
                )),
                _mm256_set1_epi16(i16::MIN),
            );
            let new = _mm256_shuffle_epi8(_mm256_set1_epi64x(bytes as i64), index);
            // SAFETY: AVX2 enabled.
            h.ib = _mm256_blendv_epi8(h.ib, new, unsafe { expand16(fed) });
            h.ib_full |= fed;
            src_pos += take_n;
            stalled_mask = waiting | (requests & !fed);
        }

        // Phase B2: capture emitted symbols in register `cur`, flushing whole records.
        let emit_mask = h.out_mask & !stalled_mask;
        if emit_mask != 0 {
            // SAFETY: AVX2 enabled.
            cur = _mm256_blendv_epi8(cur, h.out, unsafe { expand16(emit_mask) });
            h.out_mask &= !emit_mask;
            done |= emit_mask;
        }

        let mut moved = phase_changed || emit_mask != 0;
        if done == full {
            let bytes = _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0b11_01_10_00>(
                _mm256_packus_epi16(cur, cur),
            ));
            if PER == 1 {
                let off = pos * stride;
                // SAFETY: `off + 12 <= records.len()` (`N == 12`). Write exact 12 bytes
                // so neither subsequent unwritten blocks (on error) nor bytes past the
                // end of a kept scratch buffer are ever touched.
                unsafe {
                    let lo = _mm_cvtsi128_si64(bytes) as u64;
                    let hi = _mm_extract_epi32::<2>(bytes) as u32;
                    (records.as_mut_ptr().add(off) as *mut u64).write_unaligned(lo);
                    (records.as_mut_ptr().add(off + 8) as *mut u32).write_unaligned(hi);
                }
            } else if (pos & 1) == 0 {
                first = bytes;
            } else {
                let off = (pos / 2) * stride;
                let lo = _mm_unpacklo_epi8(first, bytes);
                let hi = _mm_unpackhi_epi8(first, bytes);
                // SAFETY: `off + stride <= records.len()` (24 for N=12, 32 for N=16).
                unsafe {
                    let at = records.as_mut_ptr().add(off);
                    _mm_storeu_si128(at.cast(), lo);
                    if N == 16 {
                        _mm_storeu_si128(at.add(16).cast(), hi);
                    } else {
                        (at.add(16) as *mut u64).write_unaligned(_mm_cvtsi128_si64(hi) as u64);
                    }
                }
            }
            pos += 1;
            done = 0;
            moved = true;
        }
        idle = if take_n > 0 || moved { 0 } else { idle + 1 };
        if idle > IDLE_ROUNDS {
            // SAFETY: AVX2 enabled.
            unsafe { flush_partial_records::<N, PER>(records, pos, done, first, cur) };
            return Err(Error("the stream ends early or is corrupt"));
        }
    }

    // SAFETY: AVX2 enabled.
    unsafe { h.store(&mut s) };
    for &x in &s.x[..N] {
        if !matches!(x, LOW | 0x10000 | 0x100) {
            return Err(Error("invalid lane terminal state"));
        }
    }
    Ok(src_pos)
}

// ============================================================================
// 1-pass SWAR BC1 / BC3 / BC4 / BC5 block rebuilders (`fast-bcpack` `bcn.rs`)
// ============================================================================

/// One 8-byte BC half-block kept as a single `u64` (endpoints in low bits,
/// pixel positions in high bits) for carry-free SWAR field-wise addition and
/// branchless position-to-code conversion.
#[derive(Clone, Copy)]
struct Half {
    endpoints: u64,
    /// Top bit of every field (carries stay strictly below these bits).
    tops: u64,
    ones: u64,
    mids: u64,
    /// Bits XORed into stored endpoints (`0x8080` for BC4/alpha endpoints).
    flip: u64,
}

const ALPHA_HALF: Half = Half {
    endpoints: 0xffff,
    tops: 0x9249_2492_4924_8080,
    ones: 0x2492_4924_9249_0000,
    mids: 0x4924_9249_2492_0000,
    flip: 0x8080,
};

const COLOUR_HALF: Half = Half {
    endpoints: 0xffff_ffff,
    tops: 0xaaaa_aaaa_8410_8410,
    ones: 0x5555_5555_0000_0000,
    mids: 0,
    flip: 0,
};

impl Half {
    #[inline(always)]
    fn add(self, a: u64, b: u64) -> u64 {
        ((a & !self.tops) + (b & !self.tops)) ^ ((a ^ b) & self.tops)
    }

    /// Converts endpoints + positions directly to the stored 8-byte BC half-block.
    #[inline(always)]
    fn block(self, s: u64) -> u64 {
        let c = self.add(s & !self.endpoints, self.ones);
        let ends = (!(c | ((c >> 1) & self.mids)) >> 1) & self.ones;
        ((s & self.endpoints) ^ self.flip) | (c ^ ends)
    }
}

#[inline(always)]
fn zigzag_u8(v: u8) -> u8 {
    (v >> 1) ^ 0u8.wrapping_sub(v & 1)
}

#[inline(always)]
fn pack_alpha_dict(e0: u8, e1: u8, ix: &[u8]) -> u64 {
    ix[..16].iter().enumerate().fold(
        u64::from(e0) | (u64::from(e1) << 8),
        |acc, (p, &x)| acc | (u64::from(x & 7) << (16 + 3 * p)),
    )
}

#[inline(always)]
fn pack_colour_dict(ep: &[u8], ix: &[u8]) -> u64 {
    let e0 = u64::from(ep[0] & 31) << 11
        | u64::from(ep[1] & 63) << 5
        | u64::from(ep[2] & 31);
    let e1 = u64::from(ep[3] & 31) << 11
        | u64::from(ep[4] & 63) << 5
        | u64::from(ep[5] & 31);
    ix[..16].iter().enumerate().fold(
        e0 | (e1 << 16),
        |acc, (p, &x)| acc | (u64::from(x & 3) << (32 + 2 * p)),
    )
}

/// Converts a 256-entry packed quad rank table into top-left quadrant masks
/// (`pixels (0,0), (1,0), (0,1), (1,1)` at bits `0, 2, 8, 10`).
#[inline]
fn build_quad_table(rank: &[u8; 256]) -> [u32; 256] {
    std::array::from_fn(|s| {
        let v = u32::from(rank[s]);
        (v & 3) | ((v >> 2) & 3) << 2 | ((v >> 4) & 3) << 8 | ((v >> 6) & 3) << 10
    })
}

/// Converts a 64-entry pair rank table into packed 6-bit pixel pairs (`p0 | p1 << 3`).
#[inline]
fn build_pair_table(rank: &[u8; 64]) -> [u8; 64] {
    std::array::from_fn(|s| {
        let v = rank[s];
        (v & 7) | ((v >> 4) & 7) << 3
    })
}

#[inline(always)]
fn swar_pairs(pairs: &[u8; 64], s: &[u8]) -> u64 {
    u64::from(pairs[usize::from(s[0] & 63)]) << 16
        | u64::from(pairs[usize::from(s[1] & 63)]) << 22
        | u64::from(pairs[usize::from(s[2] & 63)]) << 28
        | u64::from(pairs[usize::from(s[3] & 63)]) << 34
        | u64::from(pairs[usize::from(s[4] & 63)]) << 40
        | u64::from(pairs[usize::from(s[5] & 63)]) << 46
        | u64::from(pairs[usize::from(s[6] & 63)]) << 52
        | u64::from(pairs[usize::from(s[7] & 63)]) << 58
}

/// Unzigzags all 6 BC1 endpoint lanes (2..8) in one 64-bit SWAR word and packs
/// them into `c0 | c1 << 16`.
#[inline(always)]
fn bc1_endpoint_delta(r: &[u8]) -> u64 {
    let b = u64::from_le_bytes([r[2], r[3], r[4], r[5], r[6], r[7], 0, 0]);
    let odd = b & 0x0101_0101_0101;
    let v = ((b >> 1) & 0x7f7f_7f7f_7f7f ^ (odd * 0xff)) & 0x1f3f_1f1f_3f1f;
    ((v & 31) << 11)
        | (((v >> 8) & 63) << 5)
        | ((v >> 16) & 31)
        | (((v >> 24) & 31) << 27)
        | (((v >> 32) & 63) << 21)
        | (((v >> 40) & 31) << 16)
}

#[inline(always)]
fn paired_refs(r: &[u8]) -> (usize, usize) {
    let d = interleave(r[0], r[1]);
    let ix = interleave(r[2], r[3]);
    let delta = (d >> 1) ^ (d & 1).wrapping_neg();
    (usize::from(ix.wrapping_add(delta)), usize::from(ix))
}

#[inline(always)]
fn plain_refs(r: &[u8]) -> (usize, usize) {
    let (d, ix) = (r[0], r[1]);
    let delta = (d >> 1) ^ (d & 1).wrapping_neg();
    (usize::from(ix.wrapping_add(delta)), usize::from(ix))
}

/// 1-pass SWAR BC1 rebuild directly from 12-byte records into `dst`.
pub(super) fn rebuild_bc1(t: &Tables, records: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
    let quads = build_quad_table(&t.rank1);
    let mut ring = [0u64; 256];
    for (s, slot) in ring.iter_mut().enumerate().skip(1) {
        let p: &Plain = &t.bc1[255 - s];
        *slot = pack_colour_dict(&p.ep, &p.ix);
    }
    for (i, (r, out)) in records
        .chunks_exact(12)
        .zip(dst.chunks_exact_mut(8))
        .enumerate()
    {
        let (er, xr) = plain_refs(r);
        let e = if er == 0 {
            0
        } else {
            ring[i.wrapping_sub(er) & 255]
        };
        let x = if xr == 0 {
            0
        } else {
            ring[i.wrapping_sub(xr) & 255]
        };
        let q = u64::from(quads[usize::from(r[8])])
            | u64::from(quads[usize::from(r[9])]) << 4
            | u64::from(quads[usize::from(r[10])]) << 16
            | u64::from(quads[usize::from(r[11])]) << 20;
        let res = bc1_endpoint_delta(r) | (q << 32);
        let st = COLOUR_HALF.add(
            (e & COLOUR_HALF.endpoints) | (x & !COLOUR_HALF.endpoints),
            res,
        );
        ring[i & 255] = st;
        out.copy_from_slice(&COLOUR_HALF.block(st).to_le_bytes());
    }
    Ok(dst.len())
}

/// 1-pass SWAR BC3 rebuild directly from 24-byte records into `dst`.
pub(super) fn rebuild_bc3(t: &Tables, records: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
    let pairs = build_pair_table(&t.rank3a);
    let quads = build_quad_table(&t.rank3c);
    let mut ring = [[0u64; 2]; 256];
    for (s, slot) in ring.iter_mut().enumerate().skip(1) {
        let p: &Plain = &t.bc3[255 - s];
        // Note: in `Tables::bc3`, `ep[6..8]` is alpha and `ep[0..6]` is colour.
        *slot = [
            pack_alpha_dict(p.ep[6], p.ep[7], &p.ix[..16]),
            pack_colour_dict(&p.ep[..6], &p.ix[16..]),
        ];
    }
    for (i, (r, out)) in records
        .chunks_exact(24)
        .zip(dst.chunks_exact_mut(16))
        .enumerate()
    {
        let (er, xr) = paired_refs(r);
        let e = if er == 0 {
            [0; 2]
        } else {
            ring[i.wrapping_sub(er) & 255]
        };
        let x = if xr == 0 {
            [0; 2]
        } else {
            ring[i.wrapping_sub(xr) & 255]
        };
        let alpha_res = u64::from(zigzag_u8(r[4]))
            | (u64::from(zigzag_u8(r[5])) << 8)
            | swar_pairs(&pairs, &r[6..14]);
        let c = |o: usize| {
            (u64::from(zigzag_u8(r[14 + o]) & 31) << 11)
                | (u64::from(zigzag_u8(r[16 + o]) & 63) << 5)
                | u64::from(zigzag_u8(r[18 + o]) & 31)
        };
        let q = u64::from(quads[usize::from(r[20])])
            | u64::from(quads[usize::from(r[21])]) << 4
            | u64::from(quads[usize::from(r[22])]) << 16
            | u64::from(quads[usize::from(r[23])]) << 20;
        let colour_res = c(0) | (c(1) << 16) | (q << 32);

        let st0 = ALPHA_HALF.add(
            (e[0] & ALPHA_HALF.endpoints) | (x[0] & !ALPHA_HALF.endpoints),
            alpha_res,
        );
        let st1 = COLOUR_HALF.add(
            (e[1] & COLOUR_HALF.endpoints) | (x[1] & !COLOUR_HALF.endpoints),
            colour_res,
        );
        ring[i & 255] = [st0, st1];
        out[..8].copy_from_slice(&ALPHA_HALF.block(st0).to_le_bytes());
        out[8..16].copy_from_slice(&COLOUR_HALF.block(st1).to_le_bytes());
    }
    Ok(dst.len())
}

/// 1-pass SWAR BC4 rebuild directly from 12-byte records into `dst`.
pub(super) fn rebuild_bc4(t: &Tables, records: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
    let pairs = build_pair_table(&t.rank4);
    let mut ring = [0u64; 256];
    for (s, slot) in ring.iter_mut().enumerate().skip(1) {
        let p: &Plain = &t.bc4[255 - s];
        *slot = pack_alpha_dict(p.ep[0], p.ep[1], &p.ix[..16]);
    }
    for (i, (r, out)) in records
        .chunks_exact(12)
        .zip(dst.chunks_exact_mut(8))
        .enumerate()
    {
        let (er, xr) = plain_refs(r);
        let e = if er == 0 {
            0
        } else {
            ring[i.wrapping_sub(er) & 255]
        };
        let x = if xr == 0 {
            0
        } else {
            ring[i.wrapping_sub(xr) & 255]
        };
        let res = u64::from(zigzag_u8(r[2]))
            | (u64::from(zigzag_u8(r[3])) << 8)
            | swar_pairs(&pairs, &r[4..12]);
        let st = ALPHA_HALF.add(
            (e & ALPHA_HALF.endpoints) | (x & !ALPHA_HALF.endpoints),
            res,
        );
        ring[i & 255] = st;
        out.copy_from_slice(&ALPHA_HALF.block(st).to_le_bytes());
    }
    Ok(dst.len())
}

/// 1-pass SWAR BC5 rebuild directly from 24-byte records into `dst`.
pub(super) fn rebuild_bc5(t: &Tables, records: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
    let pairs = build_pair_table(&t.rank5);
    let mut ring = [[0u64; 2]; 256];
    for (s, slot) in ring.iter_mut().enumerate().skip(1) {
        let p: &Plain = &t.bc5[255 - s];
        *slot = [
            pack_alpha_dict(p.ep[0], p.ep[1], &p.ix[..16]),
            pack_alpha_dict(p.ep[2], p.ep[3], &p.ix[16..]),
        ];
    }
    for (i, (r, out)) in records
        .chunks_exact(24)
        .zip(dst.chunks_exact_mut(16))
        .enumerate()
    {
        let (er, xr) = paired_refs(r);
        let e = if er == 0 {
            [0; 2]
        } else {
            ring[i.wrapping_sub(er) & 255]
        };
        let x = if xr == 0 {
            [0; 2]
        } else {
            ring[i.wrapping_sub(xr) & 255]
        };
        let red_res = u64::from(zigzag_u8(r[4]))
            | (u64::from(zigzag_u8(r[5])) << 8)
            | swar_pairs(&pairs, &r[8..16]);
        let green_res = u64::from(zigzag_u8(r[6]))
            | (u64::from(zigzag_u8(r[7])) << 8)
            | swar_pairs(&pairs, &r[16..24]);
        let st0 = ALPHA_HALF.add(
            (e[0] & ALPHA_HALF.endpoints) | (x[0] & !ALPHA_HALF.endpoints),
            red_res,
        );
        let st1 = ALPHA_HALF.add(
            (e[1] & ALPHA_HALF.endpoints) | (x[1] & !ALPHA_HALF.endpoints),
            green_res,
        );
        ring[i & 255] = [st0, st1];
        out[..8].copy_from_slice(&ALPHA_HALF.block(st0).to_le_bytes());
        out[8..16].copy_from_slice(&ALPHA_HALF.block(st1).to_le_bytes());
    }
    Ok(dst.len())
}

// ============================================================================
// Mode-specialized BC6H resolver + packer (`fast-bcpack` `bc6h.rs` design)
// ============================================================================

/// Bit `k` of a byte spread to bit `2k`.
const SPREAD: [u16; 256] = {
    let mut t = [0u16; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut k = 0usize;
        while k < 8 {
            t[b] |= (((b as u16) >> k) & 1) << (2 * k);
            k += 1;
        }
        b += 1;
    }
    t
};

const NIBBLE_LOW: u64 = 0x1111_1111_1111_1111;
const NIBBLE_TOP: u64 = 0x8888_8888_8888_8888;

/// Precomputed bit offset of every run in `super::BC6_LAYOUT[mode]` (`mode = 1..=14`).
const BC6_OFFSETS: [[u8; 24]; 15] = {
    let mut t = [[0u8; 24]; 15];
    let mut m = 1usize;
    while m <= 14 {
        let mut at = BC6_CODE[m].1 as u8;
        let layout = BC6_LAYOUT[m];
        let mut k = 0usize;
        while k < layout.len() {
            t[m][k] = at;
            at += layout[k].len;
            k += 1;
        }
        m += 1;
    }
    t
};

/// Compact resolved BC6H block handed to [`bc6_pack`] (40 bytes vs 88 bytes scalar).
#[derive(Clone, Copy, Default)]
pub(super) struct Bc6Resolved {
    /// Endpoints in channel-major order: `ep[4 * c + e]` (`c = 0..3`, `e = 0..4`).
    ep: [u16; 12],
    /// Signed 4-bit left-aligned index predictors, one nibble per pixel.
    ix: u64,
    /// Mode `1..=14`.
    mode: u8,
    /// Partition `0..32`.
    part: u8,
}

#[derive(Clone, Copy, Default)]
struct Bc6RingEntry {
    ep: [u16; 12],
    ix: u64,
}

#[inline(always)]
fn bc6_unzig(v: u16) -> u16 {
    (v >> 1) ^ 0u16.wrapping_sub(v & 1)
}

type Bc6EpStep = fn(&[u16; 12], &[u8; 32]) -> [u16; 12];
type Bc6PackStep = fn(&[u16; 12], u8) -> u128;

const BC6_EP_STEPS: [Bc6EpStep; 14] = [
    bc6_ep_step::<1>,
    bc6_ep_step::<2>,
    bc6_ep_step::<3>,
    bc6_ep_step::<4>,
    bc6_ep_step::<5>,
    bc6_ep_step::<6>,
    bc6_ep_step::<7>,
    bc6_ep_step::<8>,
    bc6_ep_step::<9>,
    bc6_ep_step::<10>,
    bc6_ep_step::<11>,
    bc6_ep_step::<12>,
    bc6_ep_step::<13>,
    bc6_ep_step::<14>,
];

const BC6_PACK_STEPS: [Bc6PackStep; 14] = [
    bc6_pack_header::<1>,
    bc6_pack_header::<2>,
    bc6_pack_header::<3>,
    bc6_pack_header::<4>,
    bc6_pack_header::<5>,
    bc6_pack_header::<6>,
    bc6_pack_header::<7>,
    bc6_pack_header::<8>,
    bc6_pack_header::<9>,
    bc6_pack_header::<10>,
    bc6_pack_header::<11>,
    bc6_pack_header::<12>,
    bc6_pack_header::<13>,
    bc6_pack_header::<14>,
];

fn bc6_ep_step<const M: usize>(prior: &[u16; 12], r: &[u8; 32]) -> [u16; 12] {
    let merge = |a: u8, b: u8| SPREAD[usize::from(a)] | (SPREAD[usize::from(b)] << 1);
    let sh0 = 16 - u32::from(BC6_BITS[M][0]);
    let mut v = [0u16; 12];
    for c in 0..3 {
        let shc = 16 - u32::from(BC6_BITS[M][1 + c]);
        let d0 = bc6_unzig(merge(r[4 + 2 * c], r[5 + 2 * c]));
        let d1 = bc6_unzig(merge(r[10 + 2 * c], r[11 + 2 * c]));
        v[4 * c] = prior[4 * c].wrapping_add(d0 << sh0) & (u16::MAX << sh0);
        v[4 * c + 1] = prior[4 * c + 1].wrapping_add(d1 << shc) & (u16::MAX << shc);
        if M < 11 {
            let d2 = bc6_unzig(u16::from(r[16 + 2 * c]));
            let d3 = bc6_unzig(u16::from(r[17 + 2 * c]));
            v[4 * c + 2] = prior[4 * c + 2].wrapping_add(d2 << shc) & (u16::MAX << shc);
            v[4 * c + 3] = prior[4 * c + 3].wrapping_add(d3 << shc) & (u16::MAX << shc);
        } else {
            let sh1 = 16 - u32::from(BC6_BITS[M][1]);
            v[4 * c + 2] = (v[4 * c] >> sh0) << sh1;
            v[4 * c + 3] = v[4 * c + 1];
        }
    }
    v
}

#[inline(always)]
fn bc6_put<const M: usize, const K: usize>(word: &mut u128, v: &[u16; 12], part: u8) {
    let layout = BC6_LAYOUT[M];
    if K >= layout.len() {
        return;
    }
    let run = layout[K];
    let val = if run.ch == 3 {
        u16::from(part)
    } else {
        let c = usize::from(run.ch);
        let e = usize::from(run.ep);
        let sh = 16 - u32::from(BC6_BITS[M][if e == 0 { 0 } else { 1 + c }]);
        ((v[4 * c + e] ^ 0x8000) >> sh) >> run.first
    };
    *word |= (u128::from(val) & ((1u128 << run.len) - 1)) << BC6_OFFSETS[M][K];
}

fn bc6_pack_header<const M: usize>(v: &[u16; 12], part: u8) -> u128 {
    let mut word = u128::from(BC6_CODE[M].0);
    macro_rules! put {
        ($($k:literal)*) => { $(bc6_put::<M, $k>(&mut word, v, part);)* };
    }
    put!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23);
    word
}

#[inline(always)]
fn bc6_add_indices(prior: u64, r: &[u8; 32], wide: bool) -> u64 {
    let mut x = u64::from_le_bytes(r[22..30].try_into().unwrap());
    // Deinterleave each byte's even bits to its low nibble and odd bits to its high nibble.
    let t = (x ^ (x >> 1)) & 0x2222_2222_2222_2222;
    x ^= t ^ (t << 1);
    let t = (x ^ (x >> 2)) & 0x0c0c_0c0c_0c0c_0c0c;
    x ^= t ^ (t << 2);
    // Rows 0..3 (first 6 bytes) place odd bits first.
    let swapped = ((x >> 4) & 0x0f0f_0f0f_0f0f_0f0f) | ((x << 4) & 0xf0f0_f0f0_f0f0_f0f0);
    x = (x & (0xffffu64 << 48)) | (swapped & 0xffff_ffff_ffff);
    let mut d = ((x >> 1) & !NIBBLE_TOP) ^ ((x & NIBBLE_LOW) * 15);
    let mut p = prior;
    if !wide {
        d = (d << 1) & !NIBBLE_LOW;
        p &= !NIBBLE_LOW;
    }
    ((p & !NIBBLE_TOP) + (d & !NIBBLE_TOP)) ^ ((p ^ d) & NIBBLE_TOP)
}

#[inline(always)]
fn bc6_index_bits_pack(indices: u64, wide: bool, part: u8) -> u128 {
    let codes = indices ^ NIBBLE_TOP;
    if wide {
        return u128::from((codes & 7) | ((codes >> 4) << 3)) << 65;
    }
    let c = (codes >> 1) & !NIBBLE_TOP;
    let c = (c & 0x0707_0707_0707_0707) | ((c >> 1) & 0x3838_3838_3838_3838);
    let c = (c & 0x003f_003f_003f_003f) | ((c >> 2) & 0x0fc0_0fc0_0fc0_0fc0);
    let c = (c & 0x0000_0fff_0000_0fff) | ((c >> 4) & 0x00ff_f000_00ff_f000);
    let c = (c & 0xff_ffff) | ((c >> 8) & 0xffff_ff00_0000);
    let drop = |x: u64, k: u32| (x & ((1u64 << k) - 1)) | ((x >> 1) & !((1u64 << k) - 1));
    let c = drop(drop(c, 3 * u32::from(ANCHOR2[usize::from(part)]) + 2), 2);
    u128::from(c) << 82
}

/// Serial BC6H resolver using a 256-entry L1 ring + mode-specialized endpoint
/// updates + SWAR 4-bit nibble index accumulation.
pub(super) fn bc6_resolver(
    dictionary: &[(Bc6Ep, Bc6Ix)],
) -> impl FnMut(usize, &[u8]) -> Result<Bc6Resolved, Error> + '_ {
    let mut ring = [Bc6RingEntry::default(); 256];
    for (s, slot) in ring.iter_mut().enumerate().skip(1) {
        let (ep, ix) = &dictionary[255 - s];
        for c in 0..3 {
            for e in 0..4 {
                slot.ep[4 * c + e] = ep.e[e][c];
            }
        }
        let ref_bits = bc6_index_bits(ix.mode);
        if ref_bits != 0 {
            let mut packed = 0u64;
            for (p, &v) in ix.ix.iter().enumerate() {
                let nib = u64::from(((v as u16) << (16 - ref_bits)) >> 12) & 0xf;
                packed |= nib << (4 * p);
            }
            slot.ix = packed;
        }
    }
    move |i, s| {
        let r: &[u8; 32] = s
            .try_into()
            .map_err(|_| Error("BC6H record is not 32 bytes"))?;
        let (ep_ref, ix_ref) = references(r, true);
        let mode = r[30].wrapping_add(1);
        if !(1..=14).contains(&mode) {
            return Err(Error("BC6H mode out of range"));
        }
        let prior_ep = if ep_ref == 0 {
            [0u16; 12]
        } else {
            ring[i.wrapping_sub(ep_ref) & 255].ep
        };
        let prior_ix = if ix_ref == 0 {
            0u64
        } else {
            ring[i.wrapping_sub(ix_ref) & 255].ix
        };
        let ep = BC6_EP_STEPS[usize::from(mode - 1)](&prior_ep, r);
        let ix = bc6_add_indices(prior_ix, r, mode >= 11);
        ring[i & 255] = Bc6RingEntry { ep, ix };
        Ok(Bc6Resolved {
            ep,
            ix,
            mode,
            part: r[31] & 31,
        })
    }
}

/// Mode-specialized BC6H packer (zero dynamic layout loop, zero heap).
#[inline]
pub(super) fn bc6_pack(v: &Bc6Resolved, out: &mut [u8]) {
    let header = BC6_PACK_STEPS[usize::from(v.mode - 1)](&v.ep, v.part);
    let word = header | bc6_index_bits_pack(v.ix, v.mode >= 11, v.part);
    out.copy_from_slice(&word.to_le_bytes());
}

// ============================================================================
// 1-pass SWAR BC7 resolver + packer (fast non-PEXT path for Zen 1/2 & fallback)
// ============================================================================

/// Precomputed per-index-width nibble residuals (`bits in 2..=4`, `row == 3`, `byte`).
const BC7_INDEX_NIBBLES: [[[u8; 256]; 2]; 3] = {
    let mut table = [[[0u8; 256]; 2]; 3];
    let mut b = 0usize;
    while b < 3 {
        let bits = b + 2;
        let mut s = 0usize;
        while s < 256 {
            let (mut even, mut odd) = (0u8, 0u8);
            let mut k = 0usize;
            while k < 4 {
                even |= (((s >> (2 * k)) & 1) as u8) << k;
                odd |= (((s >> (2 * k + 1)) & 1) as u8) << k;
                k += 1;
            }
            let even = ((even >> 1) ^ 0u8.wrapping_sub(even & 1)) << (4 - bits) & 0xf;
            let odd = ((odd >> 1) ^ 0u8.wrapping_sub(odd & 1)) << (4 - bits) & 0xf;
            // `row < 3` puts odd pixel in low nibble; `row == 3` puts even pixel first.
            table[b][0][s] = odd | (even << 4);
            table[b][1][s] = even | (odd << 4);
            s += 1;
        }
        b += 1;
    }
    table
};

#[derive(Clone, Copy, Default)]
pub(super) struct Bc7SwarResolved {
    ctrl: u16,
    /// Three subset endpoint rows, each 8 top-aligned bytes packed in a `u64`.
    rows: [u64; 3],
    /// Two index sets, 16 pixels × 4 top-aligned bits packed in a `u64`.
    ix: [u64; 2],
}

#[inline(always)]
fn bc7_swar_row_res(raw: [u8; 8], prec: [u8; 4]) -> u64 {
    let mut res = 0u64;
    for c in 0..8 {
        let p = prec[c / 2];
        if p != 0 {
            let v = zigzag_u8(raw[c]).wrapping_shl(8 - u32::from(p));
            res |= u64::from(v) << (8 * c);
        }
    }
    res
}

#[inline(always)]
fn bc7_swar_indices(s: &[u8; 32], set: usize, bits: u8, base: u64) -> u64 {
    let order = if set == 0 {
        [22, 23, 24, 25, 26, 27, 28, 29]
    } else {
        [12, 13, 14, 15, 16, 17, 20, 21]
    };
    let t = &BC7_INDEX_NIBBLES[usize::from(bits - 2)];
    let residual = u64::from_le_bytes(std::array::from_fn(|p| {
        t[usize::from(p >= 6)][usize::from(s[order[p]])]
    }));
    let live = u64::from((15u8 << (4 - bits)) & 15) * 0x1111_1111_1111_1111;
    let sum = ((base & !NIBBLE_TOP) + (residual & !NIBBLE_TOP)) ^ ((base ^ residual) & NIBBLE_TOP);
    sum & live
}

/// Serial SWAR BC7 resolver (handles every `ctrl != 0`, including arbitrary
/// custom-table control words).
pub(super) fn bc7_swar_resolver(
    t: &Tables,
) -> impl FnMut(usize, &[u8]) -> Result<Bc7SwarResolved, Error> + '_ {
    let mut ring = [Bc7SwarResolved::default(); 256];
    for (s, slot) in ring.iter_mut().enumerate().skip(1) {
        let (ep, ix) = &t.bc7[255 - s];
        let mut rows = [0u64; 3];
        for r in 0..3 {
            rows[r] = u64::from_le_bytes(std::array::from_fn(|c| (ep.rows[r][c] >> 8) as u8));
        }
        let packed_ix = std::array::from_fn(|set| {
            let width = ix.bits[set];
            if !(1..=16).contains(&width) {
                return 0u64;
            }
            ix.ix[set].iter().enumerate().fold(0u64, |acc, (p, &v)| {
                let nib = u64::from(((v as u16) << (16 - width)) >> 12) & 0xf;
                acc | (nib << (4 * p))
            })
        });
        *slot = Bc7SwarResolved {
            ctrl: ep.ctrl,
            rows,
            ix: packed_ix,
        };
    }
    move |i, s| {
        let r: &[u8; 32] = s
            .try_into()
            .map_err(|_| Error("BC7 record is not 32 bytes"))?;
        let (ep_ref, ix_ref) = references(r, true);
        let ctrl = t.ctrl7[usize::from(r[31] & 15) << 5 | usize::from(r[30] & 31)];
        if ctrl == 0 {
            return Err(Error("unused BC7 control code"));
        }
        let mode = usize::from(ctrl & 7);
        let subsets = usize::from((ctrl & 0xff) >> 6);
        let prec = bc7_precision(ctrl);
        let three = subsets == 3;
        let ep_mask = u64::from_le_bytes(std::array::from_fn(|c| {
            let p = prec[c / 2];
            if p == 0 { 0 } else { 0xffu8 << (8 - p) }
        }));
        let base_ep = if ep_ref == 0 {
            Bc7SwarResolved::default()
        } else {
            ring[i.wrapping_sub(ep_ref) & 255]
        };
        let common = subsets.min(usize::from((base_ep.ctrl & 0xff) >> 6));
        const TOPS: u64 = 0x8080_8080_8080_8080;
        let mut rows = [0u64; 3];
        if subsets > 0 {
            let raw = [
                r[4],
                r[5],
                r[6],
                r[7],
                r[8],
                r[9],
                if three { 0 } else { r[10] },
                if three { 0 } else { r[11] },
            ];
            let base = base_ep.rows[0] & ep_mask;
            let res = bc7_swar_row_res(raw, prec);
            rows[0] = ((base & !TOPS) + (res & !TOPS)) ^ ((base ^ res) & TOPS);
        }
        if subsets > 1 {
            let raw = [
                r[12],
                r[13],
                r[14],
                r[15],
                r[16],
                r[17],
                if three { 0 } else { r[18] },
                if three { 0 } else { r[19] },
            ];
            let base = base_ep.rows[usize::from(common > 1)] & ep_mask;
            let res = bc7_swar_row_res(raw, prec);
            rows[1] = ((base & !TOPS) + (res & !TOPS)) ^ ((base ^ res) & TOPS);
        }
        if three {
            let raw = [r[20], r[21], r[10], r[11], r[18], r[19], 0, 0];
            let base = base_ep.rows[if common == 3 { 2 } else { 0 }] & ep_mask;
            let res = bc7_swar_row_res(raw, prec);
            rows[2] = ((base & !TOPS) + (res & !TOPS)) ^ ((base ^ res) & TOPS);
        }
        let base_ix = if ix_ref == 0 {
            [0u64; 2]
        } else {
            ring[i.wrapping_sub(ix_ref) & 255].ix
        };
        let bits = BC7_INDEX[mode];
        let ix = std::array::from_fn(|set| {
            if bits[set] != 0 {
                bc7_swar_indices(r, set, bits[set], base_ix[set])
            } else {
                0
            }
        });
        let resolved = Bc7SwarResolved { ctrl, rows, ix };
        ring[i & 255] = resolved;
        Ok(resolved)
    }
}

/// Compacts 16 `b`-bit BC7 indices (top-aligned in 4-bit nibbles of `ix`)
/// into consecutive bit fields and removes anchor top bits without `PEXT`.
#[inline(always)]
fn bc7_index_fields_swar(ix: u64, b: u32, anchors: u16) -> u64 {
    let mut v = match b {
        4 => ix,
        3 => {
            let c = (ix >> 1) & 0x7777_7777_7777_7777;
            let c = (c & 0x0707_0707_0707_0707) | ((c >> 1) & 0x3838_3838_3838_3838);
            let c = (c & 0x003f_003f_003f_003f) | ((c >> 2) & 0x0fc0_0fc0_0fc0_0fc0);
            let c = (c & 0x0000_0fff_0000_0fff) | ((c >> 4) & 0x00ff_f000_00ff_f000);
            (c & 0xff_ffff) | ((c >> 8) & 0xffff_ff00_0000)
        }
        _ => {
            // b == 2
            let c = (ix >> 2) & 0x3333_3333_3333_3333;
            let c = (c & 0x0303_0303_0303_0303) | ((c >> 2) & 0x0c0c_0c0c_0c0c_0c0c);
            let c = (c & 0x000f_000f_000f_000f) | ((c >> 4) & 0x00f0_00f0_00f0_00f0);
            let c = (c & 0x0000_00ff_0000_00ff) | ((c >> 8) & 0x0000_ff00_0000_ff00);
            (c & 0xffff) | ((c >> 16) & 0xffff_0000)
        }
    };
    let mut left = anchors;
    while left != 0 {
        let p = 15 - left.leading_zeros();
        left &= !(1 << p);
        let top = p * b + b - 1;
        // The highest anchor can sit at bit 63 (mode 6, `b == 4`, `p == 15`):
        // there are no bits above it to shift down, and `v >> 64` would panic
        // in debug builds / wrap in release. Just drop the top bit.
        if top == 63 {
            v &= (1u64 << 63) - 1;
        } else {
            v = (v & ((1u64 << top) - 1)) | ((v >> (top + 1)) << top);
        }
    }
    v
}

/// SWAR BC7 block packer (no `PEXT` dependency).
pub(super) fn bc7_swar_pack(v: &Bc7SwarResolved, out: &mut [u8]) {
    let ctrl = v.ctrl;
    let mode = ctrl & 7;
    let subsets = usize::from((ctrl & 0xff) >> 6);
    let part = usize::from((ctrl >> 8) & if mode == 0 { 15 } else { 63 });
    let rot = rotation(ctrl);
    let prec = bc7_precision(ctrl);
    let mut w = Bits::default();
    w.put(1 << mode, u32::from(mode) + 1);
    match mode {
        0 => w.put(part as u64, 4),
        1 | 2 | 3 | 7 => w.put(part as u64, 6),
        4 => {
            w.put(rot as u64, 2);
            w.put(u64::from((ctrl >> 5) & 1), 1);
        }
        5 => w.put(rot as u64, 2),
        _ => {}
    }
    let ends = 2 * subsets;
    let field = |row: usize, col: usize, p: u8| ((v.rows[row] >> (8 * col)) & 0xff) >> (8 - p);
    let mut order = [0usize, 1, 2, 3];
    if rot != 0 {
        order.swap(3, rot - 1);
    }
    for ch in order {
        let p = prec[ch];
        if p == 0 {
            continue;
        }
        let drop = u32::from(ch == 0 && pbits(mode));
        let n = u32::from(p) - drop;
        for e in 0..ends {
            w.put(field(e / 2, 2 * ch + e % 2, p) >> drop, n);
        }
    }
    match mode {
        1 => (0..subsets).for_each(|row| w.put(field(row, 0, prec[0]) & 1, 1)),
        m if pbits(m) => (0..ends).for_each(|e| w.put(field(e / 2, e % 2, prec[0]) & 1, 1)),
        _ => {}
    }
    let anchors: u16 = match subsets {
        2 => 1 | (1u16 << ANCHOR2[part]),
        3 => 1 | (1u16 << ANCHOR3A[part]) | (1u16 << ANCHOR3B[part]),
        _ => 1,
    };
    let anchor_count = anchors.count_ones();
    let ix_bits = BC7_INDEX[usize::from(mode)];
    let mut emit_ix = |set: usize| {
        let b = u32::from(ix_bits[set]);
        let packed = bc7_index_fields_swar(v.ix[set], b, anchors);
        w.put(packed, 16 * b - anchor_count);
    };
    match mode {
        4 => {
            emit_ix(1);
            emit_ix(0);
        }
        5 => {
            emit_ix(0);
            emit_ix(1);
        }
        _ => emit_ix(0),
    }
    out.copy_from_slice(&w.v.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bcpack::{decode, synth};

    #[test]
    #[test]
    fn index_fields_swar_drops_top_anchor_at_bit_63() {
        // Mode 6 uses `b == 4` and `ANCHOR2` selects index 15 for many
        // partitions: the anchor bit is bit 63, with nothing above it to
        // shift down. Previously `v >> 64` panicked in debug builds and
        // corrupted the packed indices in release.
        // Nibble 15 = 0xA (bits 60..64), nibble 0 = 0x5, anchors at 15 and 0.
        assert_eq!(
            bc7_index_fields_swar(0xA000_0000_0000_0005, 4, 1 | (1 << 15)),
            0x1000_0000_0000_0005
        );
        // Anchor only at 15: just clear bit 63.
        assert_eq!(
            bc7_index_fields_swar(0xF000_0000_0000_0005, 4, 1 << 15),
            0x7000_0000_0000_0005
        );
        // Anchor only at 0: low field drops its top bit, rest shifts down 1.
        assert_eq!(bc7_index_fields_swar(0x0000_0000_0000_000F, 4, 1), 0x7);
    }

    fn avx2_segment_search_matches_scalar_all_models_and_slots() {
        if !(std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("bmi1")
            && std::is_x86_feature_detected!("popcnt")
            && std::is_x86_feature_detected!("lzcnt"))
        {
            return;
        }
        for t in [synth::uniform_tables(), Tables::builtin().unwrap()] {
            for m in 0..MODELS {
                let mt = &t.models[m];
                // Sweep all 65536 slots in groups of 16 across 16 DRAIN lanes.
                for first in (0u32..65536).step_by(16) {
                    let mut st = LaneState::new(&t, 16, 4);
                    for j in 0..16 {
                        st.set_model(j, mt);
                        st.phase[j] = 4;
                        st.x[j] = 0x0123_0000 | (first + j as u32);
                    }
                    st.in_drain = 0xffff;
                    // SAFETY: AVX2 checked above.
                    let bad = unsafe {
                        let mut hot = Hot::load(&st);
                        let bad = hot.step_vector(&st, 0xffff);
                        hot.store(&mut st);
                        bad
                    };
                    assert_eq!(
                        bad,
                        u32::from(first == 0),
                        "model {m}, first={first}: only slot 0 should defer to scalar"
                    );
                    for j in usize::from(first == 0)..16 {
                        let x = 0x0123_0000 | (first + j as u32);
                        let (want_sym, want_next) = decode_symbol_model(mt, x);
                        assert_eq!(st.out[j], want_sym, "model {m}, slot {}", first + j as u32);
                        assert_eq!(st.x[j], want_next, "model {m}, slot {}", first + j as u32);
                    }
                }
            }
        }
    }

    #[test]
    fn swar_rebuilders_and_bc6_bc7_match_scalar_decode_bit_for_bit() {
        for t in [synth::uniform_tables(), Tables::builtin().unwrap()] {
            for bc in [1u8, 3, 4, 5, 6, 7] {
                let (widths, per, block) = synth::layout(bc);
                for blocks in [1usize, 17, 255, 256, 513] {
                    let (src, _) =
                        synth::stream(&t, bc, blocks, 0xfa57_0000 + u64::from(bc) * 1000 + blocks as u64);
                    let mut want = vec![0xCCu8; blocks * block];
                    assert_eq!(decode(bc, &src, &mut want, &t), Ok(blocks * block));

                    let mut records = vec![0u8; blocks * widths.len() * per];
                    let mut next = src.iter().copied();
                    super::super::lanes(&t, widths, per, blocks, |_| next.next(), &mut records)
                        .unwrap();

                    let mut got = vec![0xCCu8; blocks * block];
                    match bc {
                        1 => {
                            rebuild_bc1(&t, &records, &mut got).unwrap();
                        }
                        3 => {
                            rebuild_bc3(&t, &records, &mut got).unwrap();
                        }
                        4 => {
                            rebuild_bc4(&t, &records, &mut got).unwrap();
                        }
                        5 => {
                            rebuild_bc5(&t, &records, &mut got).unwrap();
                        }
                        6 => {
                            let mut resolve = bc6_resolver(&t.bc6);
                            for (i, (r, o)) in records
                                .chunks_exact(32)
                                .zip(got.chunks_exact_mut(16))
                                .enumerate()
                            {
                                let v = resolve(i, r).unwrap();
                                bc6_pack(&v, o);
                            }
                        }
                        7 => {
                            let mut resolve = bc7_swar_resolver(&t);
                            for (i, (r, o)) in records
                                .chunks_exact(32)
                                .zip(got.chunks_exact_mut(16))
                                .enumerate()
                            {
                                let v = resolve(i, r).unwrap();
                                bc7_swar_pack(&v, o);
                            }
                        }
                        _ => unreachable!(),
                    }
                    assert_eq!(got, want, "SWAR BC{bc} {blocks} blocks mismatch");
                }
            }
        }
    }

    #[test]
    fn avx2_16lane_rans_matches_scalar_lanes_on_valid_and_corrupt_streams() {
        if !(std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("bmi1")
            && std::is_x86_feature_detected!("popcnt")
            && std::is_x86_feature_detected!("lzcnt"))
        {
            return;
        }
        let mut rng = synth::Rng(0x16_a7c2);
        for t in [synth::uniform_tables(), Tables::builtin().unwrap()] {
            for bc in [1u8, 3, 4, 5, 6, 7] {
                let (widths, per, _) = synth::layout(bc);
                for blocks in [1usize, 2, 3, 17, 300, 1025] {
                    let (src, _) =
                        synth::stream(&t, bc, blocks, 0x2026_0000 + u64::from(bc) * 100 + blocks as u64);
                    for (what, slice) in [
                        ("whole", src.as_slice()),
                        ("truncated", &src[..src.len() * 2 / 3]),
                    ] {
                        let mut want = vec![0x5Au8; blocks * widths.len() * per];
                        let mut next = slice.iter().copied();
                        let exp =
                            super::super::lanes(&t, widths, per, blocks, |_| next.next(), &mut want);
                        let mut got = vec![0x5Au8; want.len()];
                        let res = lanes_unchecked(&t, widths, per, blocks, slice, &mut got).unwrap();
                        assert_eq!(res, exp, "BC{bc} {blocks} {what}: result");
                        assert_eq!(got, want, "BC{bc} {blocks} {what}: records");
                    }
                    let mut flipped = src.clone();
                    let at = rng.below(flipped.len() as u64) as usize;
                    flipped[at] ^= 1 << rng.below(8);
                    let mut want = vec![0x5Au8; blocks * widths.len() * per];
                    let mut next = flipped.iter().copied();
                    let exp =
                        super::super::lanes(&t, widths, per, blocks, |_| next.next(), &mut want);
                    let mut got = vec![0x5Au8; want.len()];
                    let res = lanes_unchecked(&t, widths, per, blocks, &flipped, &mut got).unwrap();
                    assert_eq!(res, exp, "BC{bc} {blocks} flipped: result");
                    assert_eq!(got, want, "BC{bc} {blocks} flipped: records");
                }
            }
        }
    }
}
