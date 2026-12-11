//! SSE4.1 / SSSE3 accelerated block packing and residual index unpacking for
//! BCPack (`bc1`..`bc7`), ported from `victory-formats` (`08-victory-xmem`).
//!
//! Runs on all x86-64 CPUs with SSE4.1 + SSSE3 (including AVX-512 CPUs) inside
//! [`super::fast`]'s parallel `Pool`, speeding up both the sequential resolver
//! (`pairs`, `quads`, `index_residuals`) and the parallel block packers
//! (`bc1_pack`..`bc7_pack`). Off with `LARP_BCPACK_SCALAR=1`.

use std::arch::x86_64::*;

use super::fast::Bc6Value;
use super::{
    ANCHOR2, ANCHOR3A, ANCHOR3B, BC6_BITS, BC6_CODE, BC6_LAYOUT, Bc7Ep, Bc7Ix, Bits, Plain,
    bc6_index_bits, pbits, rotation,
};

/// Whether the SSE4.1/SSSE3 block packers run (read once).
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
            && !std::env::var_os("LARP_BCPACK_SCALAR").is_some_and(|v| v == "1")
    })
}

/// The 2-bit BC1 codes of the 16 index values.
const CODE1: [u8; 16] = [0, 2, 3, 1, 0, 2, 3, 1, 0, 2, 3, 1, 0, 2, 3, 1];
/// The 3-bit BC4 codes of the 16 index values.
const CODE3: [u8; 16] = [0, 2, 3, 4, 5, 6, 7, 1, 0, 2, 3, 4, 5, 6, 7, 1];
/// Pairs of 2-, 3- and 4-bit codes summed by `pmaddubsw`.
const PAIRS2: [u8; 16] = [1, 4, 1, 4, 1, 4, 1, 4, 1, 4, 1, 4, 1, 4, 1, 4];
const PAIRS3: [u8; 16] = [1, 8, 1, 8, 1, 8, 1, 8, 1, 8, 1, 8, 1, 8, 1, 8];
const PAIRS4: [u8; 16] = [1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16];
/// Pairs of those summed by `pmaddwd`: 8, 12 and 16 bits a lane.
const QUADS2: [i16; 8] = [1, 16, 1, 16, 1, 16, 1, 16];
const QUADS3: [i16; 8] = [1, 64, 1, 64, 1, 64, 1, 64];
const QUADS4: [i16; 8] = [1, 256, 1, 256, 1, 256, 1, 256];

/// Four 32-bit lanes of codes, each `S` bits wide, into one word.
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn codes_word<const S: i32>(quads: __m128i) -> u64 {
    if S == 16 {
        let packed = _mm_shuffle_epi8(
            quads,
            _mm_setr_epi8(
                0, 1, 4, 5, 8, 9, 12, 13, -128, -128, -128, -128, -128, -128, -128, -128,
            ),
        );
        return _mm_cvtsi128_si64(packed) as u64;
    }
    let m = 1i64 << S;
    let even = _mm_mul_epu32(quads, _mm_set_epi64x(m, 1));
    let odd = _mm_mul_epu32(_mm_srli_epi64(quads, 32), _mm_set_epi64x(m * m, m));
    let both = _mm_add_epi64(even, odd);
    let high = _mm_unpackhi_epi64(both, _mm_setzero_si128());
    _mm_cvtsi128_si64(_mm_add_epi64(both, _mm_slli_epi64(high, S))) as u64
}

/// Sixteen codes of 2, 3 or 4 bits (bytes below `2^bits`), from bit 0.
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn pack_codes(bytes: __m128i, bits: u8) -> u64 {
    unsafe {
        let (pairs, quads) = match bits {
            2 => (PAIRS2.as_ptr(), QUADS2.as_ptr()),
            3 => (PAIRS3.as_ptr(), QUADS3.as_ptr()),
            _ => (PAIRS4.as_ptr(), QUADS4.as_ptr()),
        };
        let pairs = _mm_maddubs_epi16(bytes, _mm_loadu_si128(pairs as *const _));
        let quads = _mm_madd_epi16(pairs, _mm_loadu_si128(quads as *const _));
        match bits {
            2 => codes_word::<8>(quads),
            3 => codes_word::<12>(quads),
            _ => codes_word::<16>(quads),
        }
    }
}

/// The low bytes of sixteen 16-bit words.
#[target_feature(enable = "sse4.1")]
unsafe fn low_bytes(words: *const i16) -> __m128i {
    unsafe {
        let low = _mm_set1_epi16(0xff);
        let (a, b) = (
            _mm_loadu_si128(words as *const _),
            _mm_loadu_si128(words.add(8) as *const _),
        );
        _mm_packus_epi16(_mm_and_si128(a, low), _mm_and_si128(b, low))
    }
}

/// Sixteen indices of `bits` bits as BC6H and BC7 write them: one bit less at
/// pixel 0 and, from each anchor (`second`, `third`; 16 for none) on, one more.
#[inline]
fn anchored(packed: u64, bits: u8, second: u8, third: u8) -> u64 {
    let (second, third) = if third < second {
        (third, second)
    } else {
        (second, third)
    };
    let low = (1u64 << (bits - 1)) - 1;
    let w = u32::from(bits);
    let below = if second < 16 {
        (1u64 << (w * u32::from(second))) - 1
    } else {
        !0
    };
    let mut r = (packed & below) >> 1 & !low | packed & low;
    if second < 16 {
        let at = w * u32::from(second);
        r |= (packed >> at & low) << (at - 1);
        let after = at + w;
        let mask = if third < 16 {
            (1u64 << (w * u32::from(third) - after)) - 1
        } else {
            !0
        };
        if after < 64 {
            r |= (packed >> after & mask) << (after - 2);
        }
        if third < 16 {
            let at = w * u32::from(third);
            r |= (packed >> at & low) << (at - 2);
            if at + w < 64 {
                r |= packed >> (at + w) << (at + w - 3);
            }
        }
    }
    r
}

/// [`super::bc4_alpha`]: endpoints are kept 128 below their stored value.
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn pack_alpha(e0: u8, e1: u8, ix: *const u8, out: *mut u8) {
    unsafe {
        let codes = _mm_shuffle_epi8(
            _mm_loadu_si128(CODE3.as_ptr() as *const _),
            _mm_and_si128(_mm_loadu_si128(ix as *const _), _mm_set1_epi8(7)),
        );
        let value =
            u64::from(e0 ^ 0x80) | u64::from(e1 ^ 0x80) << 8 | pack_codes(codes, 3) << 16;
        (out as *mut u64).write_unaligned(value.to_le());
    }
}

/// [`super::bc1_color`].
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn pack_color(ep: &[u8], ix: *const u8, out: *mut u8) {
    unsafe {
        let c0 = u16::from(ep[0]) << 11 | u16::from(ep[1]) << 5 | u16::from(ep[2]);
        let c1 = u16::from(ep[3]) << 11 | u16::from(ep[4]) << 5 | u16::from(ep[5]);
        let codes = _mm_shuffle_epi8(
            _mm_loadu_si128(CODE1.as_ptr() as *const _),
            _mm_and_si128(_mm_loadu_si128(ix as *const _), _mm_set1_epi8(3)),
        );
        let value = u64::from(c0) | u64::from(c1) << 16 | pack_codes(codes, 2) << 32;
        (out as *mut u64).write_unaligned(value.to_le());
    }
}

/// [`super::pairs`] for eight symbols: two 3-bit residuals each from `rank`
/// (64 entries), added to `reference` mod 8.
#[target_feature(enable = "sse4.1,ssse3")]
pub(super) unsafe fn pairs_add(rank: &[u8; 64], s: *const u8, reference: *const u8, ix: *mut u8) {
    unsafe {
        let syms = _mm_and_si128(_mm_loadl_epi64(s as *const _), _mm_set1_epi8(63));
        let lo = _mm_and_si128(syms, _mm_set1_epi8(15));
        let hi = _mm_and_si128(_mm_srli_epi16(syms, 4), _mm_set1_epi8(15));
        let table = |k: usize| _mm_loadu_si128(rank.as_ptr().add(16 * k) as *const _);
        let v = _mm_shuffle_epi8(table(0), lo);
        let v = _mm_blendv_epi8(
            v,
            _mm_shuffle_epi8(table(1), lo),
            _mm_cmpeq_epi8(hi, _mm_set1_epi8(1)),
        );
        let v = _mm_blendv_epi8(
            v,
            _mm_shuffle_epi8(table(2), lo),
            _mm_cmpeq_epi8(hi, _mm_set1_epi8(2)),
        );
        let v = _mm_blendv_epi8(
            v,
            _mm_shuffle_epi8(table(3), lo),
            _mm_cmpeq_epi8(hi, _mm_set1_epi8(3)),
        );
        let seven = _mm_set1_epi8(7);
        let pairs = _mm_unpacklo_epi8(
            _mm_and_si128(v, seven),
            _mm_and_si128(_mm_srli_epi16(v, 4), seven),
        );
        let sum = _mm_add_epi8(pairs, _mm_loadu_si128(reference as *const _));
        _mm_storeu_si128(ix as *mut _, _mm_and_si128(sum, seven));
    }
}

/// [`super::quads`] for four symbols: four 2-bit residuals each from `rank`
/// (256 entries), added to `reference` mod 4.
#[target_feature(enable = "sse4.1")]
pub(super) unsafe fn quads_add(rank: &[u8; 256], s: *const u8, reference: *const u8, ix: *mut u8) {
    unsafe {
        let ranks = [
            rank[usize::from(*s)],
            rank[usize::from(*s.add(1))],
            rank[usize::from(*s.add(2))],
            rank[usize::from(*s.add(3))],
        ];
        let v = _mm_cvtsi32_si128(i32::from_le_bytes(ranks));
        let three = _mm_set1_epi8(3);
        let a = _mm_and_si128(v, three);
        let b = _mm_and_si128(_mm_srli_epi16(v, 2), three);
        let c = _mm_and_si128(_mm_srli_epi16(v, 4), three);
        let d = _mm_and_si128(_mm_srli_epi16(v, 6), three);
        let ab = _mm_unpacklo_epi8(a, b);
        let cd = _mm_unpacklo_epi8(c, d);
        let quads = _mm_shuffle_epi32(_mm_unpacklo_epi64(ab, cd), 0xd8);
        let sum = _mm_add_epi8(quads, _mm_loadu_si128(reference as *const _));
        _mm_storeu_si128(ix as *mut _, _mm_and_si128(sum, three));
    }
}

/// BC7 and BC6H index residuals: 8 bytes at `s` unpack to 16 zigzag residuals
/// (odd bits first for the first 6 bytes, even first for the last 2), added to
/// `reference` at `ref_bits` width and shifted back to `bits`.
#[target_feature(enable = "sse4.1,ssse3")]
pub(super) unsafe fn index_residuals(
    s: *const u8,
    bits: u8,
    reference: *const i16,
    ref_bits: u8,
    ix: *mut i16,
) {
    unsafe {
        let x = _mm_loadl_epi64(s as *const _);
        let compact = |v: __m128i| {
            let v = _mm_and_si128(_mm_or_si128(v, _mm_srli_epi16(v, 1)), _mm_set1_epi8(0x33));
            _mm_and_si128(_mm_or_si128(v, _mm_srli_epi16(v, 2)), _mm_set1_epi8(0x0f))
        };
        let five = _mm_set1_epi8(0x55);
        let even = compact(_mm_and_si128(x, five));
        let odd = compact(_mm_and_si128(_mm_srli_epi16(x, 1), five));
        let zigzag = |u: __m128i| {
            let neg = _mm_sub_epi8(_mm_setzero_si128(), _mm_and_si128(u, _mm_set1_epi8(1)));
            _mm_xor_si128(
                _mm_and_si128(_mm_srli_epi16(u, 1), _mm_set1_epi8(0x7f)),
                neg,
            )
        };
        let (even, odd) = (zigzag(even), zigzag(odd));
        let lo = _mm_unpacklo_epi8(odd, even);
        let hi = _mm_unpacklo_epi8(_mm_srli_si128(odd, 4), _mm_srli_si128(even, 4));
        let hi = _mm_shuffle_epi8(
            hi,
            _mm_setr_epi8(
                0, 1, 2, 3, 5, 4, 7, 6, -128, -128, -128, -128, -128, -128, -128, -128,
            ),
        );
        let (mut a, mut b) = (_mm_cvtepi8_epi16(lo), _mm_cvtepi8_epi16(hi));
        let up = _mm_cvtsi32_si128(i32::from(16 - bits));
        a = _mm_sll_epi16(a, up);
        b = _mm_sll_epi16(b, up);
        if ref_bits != 0 && ref_bits <= 16 {
            let up = _mm_cvtsi32_si128(i32::from(16 - ref_bits));
            a = _mm_add_epi16(a, _mm_sll_epi16(_mm_loadu_si128(reference as *const _), up));
            b = _mm_add_epi16(
                b,
                _mm_sll_epi16(_mm_loadu_si128(reference.add(8) as *const _), up),
            );
        }
        let down = _mm_cvtsi32_si128(i32::from(16 - bits));
        _mm_storeu_si128(ix as *mut _, _mm_sra_epi16(a, down));
        _mm_storeu_si128(ix.add(8) as *mut _, _mm_sra_epi16(b, down));
    }
}

/// Safe wrappers for parallel block packing (caller verifies `on()`).
pub(super) fn bc1_pack(v: &Plain, out: &mut [u8]) {
    debug_assert!(out.len() >= 8);
    // SAFETY: `on()` checked SSE4.1+SSSE3 before selecting this function pointer.
    unsafe { pack_color(&v.ep, v.ix.as_ptr(), out.as_mut_ptr()) };
}

pub(super) fn bc3_pack(v: &Plain, out: &mut [u8]) {
    debug_assert!(out.len() >= 16);
    // SAFETY: `on()` checked SSE4.1+SSSE3 before selecting this function pointer.
    unsafe {
        pack_alpha(v.ep[6], v.ep[7], v.ix.as_ptr(), out.as_mut_ptr());
        pack_color(&v.ep, v.ix.as_ptr().add(16), out.as_mut_ptr().add(8));
    }
}

pub(super) fn bc4_pack(v: &Plain, out: &mut [u8]) {
    debug_assert!(out.len() >= 8);
    // SAFETY: `on()` checked SSE4.1+SSSE3 before selecting this function pointer.
    unsafe { pack_alpha(v.ep[0], v.ep[1], v.ix.as_ptr(), out.as_mut_ptr()) };
}

pub(super) fn bc5_pack(v: &Plain, out: &mut [u8]) {
    debug_assert!(out.len() >= 16);
    // SAFETY: `on()` checked SSE4.1+SSSE3 before selecting this function pointer.
    unsafe {
        pack_alpha(v.ep[0], v.ep[1], v.ix.as_ptr(), out.as_mut_ptr());
        pack_alpha(
            v.ep[2],
            v.ep[3],
            v.ix.as_ptr().add(16),
            out.as_mut_ptr().add(8),
        );
    }
}

#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn bc7_pack_inner(ep: &Bc7Ep, ix: &Bc7Ix, prec: [u8; 4], out: &mut [u8]) {
    let ctrl = ep.ctrl;
    let mode = ctrl & 7;
    let subsets = usize::from((ctrl & 0xff) >> 6);
    let part = usize::from(ctrl >> 8 & if mode == 0 { 15 } else { 63 });
    let rot = rotation(ctrl);
    let mut w = Bits::default();
    w.put(1 << mode, u32::from(mode) + 1);
    match mode {
        0 => w.put(part as u64, 4),
        1 | 2 | 3 | 7 => w.put(part as u64, 6),
        4 => {
            w.put(rot as u64, 2);
            w.put(u64::from(ctrl >> 5 & 1), 1);
        }
        5 => w.put(rot as u64, 2),
        _ => {}
    }
    let ends = 2 * subsets;
    let field = |row: usize, col: usize, p: u8| u64::from(ep.rows[row][col] >> (16 - p));
    let mut order = [0, 1, 2, 3];
    if rot != 0 {
        order.swap(3, rot - 1);
    }
    for ch in order {
        let p = prec[ch];
        if p == 0 {
            continue;
        }
        let drop = u32::from(ch == 0 && pbits(mode));
        for e in 0..ends {
            w.put(field(e / 2, 2 * ch + e % 2, p) >> drop, u32::from(p) - drop);
        }
    }
    match mode {
        1 => (0..subsets).for_each(|row| w.put(field(row, 0, prec[0]) & 1, 1)),
        m if pbits(m) => (0..ends).for_each(|e| w.put(field(e / 2, e % 2, prec[0]) & 1, 1)),
        _ => {}
    }
    let (second, third, anchor_count) = match subsets {
        2 => (ANCHOR2[part], 16u8, 2u32),
        3 => (ANCHOR3A[part], ANCHOR3B[part], 3u32),
        _ => (16u8, 16u8, 1u32),
    };
    let mut indices = |set: usize| {
        let bits = ix.bits[set];
        // SAFETY: target_feature sse4.1,ssse3 is active.
        let packed = unsafe {
            let codes = _mm_and_si128(
                low_bytes(ix.ix[set].as_ptr()),
                _mm_set1_epi8((1 << bits) - 1),
            );
            pack_codes(codes, bits)
        };
        let n = 16 * u32::from(bits) - anchor_count;
        w.put(anchored(packed, bits, second, third), n);
    };
    match mode {
        4 => {
            indices(1);
            indices(0);
        }
        5 => {
            indices(0);
            indices(1);
        }
        _ => indices(0),
    }
    out.copy_from_slice(&w.v.to_le_bytes());
}

pub(super) fn bc7_pack(ep: &Bc7Ep, ix: &Bc7Ix, prec: [u8; 4], out: &mut [u8]) {
    // SAFETY: `on()` checked SSE4.1+SSSE3 before selecting this packer.
    unsafe { bc7_pack_inner(ep, ix, prec, out) };
}

#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn bc6_pack_inner(v: &Bc6Value, block: &mut [u8]) {
    let (ep, ix, mode) = (&v.ep, &v.ix, v.ix.mode);
    let two = mode < 11;
    let shift = BC6_BITS[usize::from(mode)].map(|b| 16 - u32::from(b));
    let bits = bc6_index_bits(mode);
    let field = |k: usize, c: usize| {
        let sh = if k == 0 { shift[0] } else { shift[1 + c] };
        u64::from((ep.e[k][c] ^ 0x8000) >> sh)
    };
    let mut w = Bits::default();
    let (code, n) = BC6_CODE[usize::from(mode)];
    w.put(code, n);
    let part = v.part;
    for run in BC6_LAYOUT[usize::from(mode)] {
        if run.ch == 3 {
            w.put(part.into(), 5);
        } else {
            w.put(
                field(run.ep.into(), run.ch.into()) >> run.first,
                run.len.into(),
            );
        }
    }
    let anchor = if two { ANCHOR2[usize::from(part)] } else { 16 };
    // SAFETY: target_feature sse4.1,ssse3 is active.
    let packed = unsafe {
        let raise = _mm_set1_epi16(1 << (bits - 1));
        let low = _mm_set1_epi16(0xff);
        let (a, b) = (
            _mm_loadu_si128(ix.ix.as_ptr() as *const _),
            _mm_loadu_si128(ix.ix.as_ptr().add(8) as *const _),
        );
        let codes = _mm_packus_epi16(
            _mm_and_si128(_mm_add_epi16(a, raise), low),
            _mm_and_si128(_mm_add_epi16(b, raise), low),
        );
        let codes = _mm_and_si128(codes, _mm_set1_epi8((1 << bits) - 1));
        pack_codes(codes, bits)
    };
    let index_bits = 16 * u32::from(bits) - if two { 2 } else { 1 };
    w.put(anchored(packed, bits, anchor, 16), index_bits);
    block.copy_from_slice(&w.v.to_le_bytes());
}

pub(super) fn bc6_pack(v: &Bc6Value, block: &mut [u8]) {
    // SAFETY: `on()` checked SSE4.1+SSSE3 before selecting this packer.
    unsafe { bc6_pack_inner(v, block) };
}
