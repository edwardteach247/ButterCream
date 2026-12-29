//! Linear RT local-shadow atlas lighting-byte repack (`S-24`, `NS3-8.3`, adapted from
//! `03-gimzzy` `60894256` / `JaxeMaster/Jaxe#364` by DexterZoo after `Vodka Continued` `fce3f097`,
//! GPL-3.0-or-later; `0` new `LARP_*` flags, `0` `.hlsl`/`.dxil`/`dxc.exe`, `0` SM6 `isfinite()`).
//!
//! ## Why Adapted to ButterCream's Linear Layout
//! The console packs each 8x8 local-shadow tile byte as `round(63 * sqrt(v)) << 2 | class`
//! (or `class << 6 | round(63 * sqrt(v))` before `emit/atlas.rs`), whereas ButterCream's linear
//! shadow-mask atlas (`emit/atlas.rs`, `by_hash::SHADOW_ATLAS_LINEAR_IR`, and
//! `by_hash/shadow_atlas_linear.rs`) stores **`round(63 * v) << 2 | min(class, 3)`** with NO
//! `sqrt(v)` on write and NO `s * s` square on read.
//!
//! Even in linear form, storing the class bits in the low 2 bits of the lighting atlas causes
//! fully shadowed pixels (`v = 0`) to read `class / 255` (up to `3/255`), while empty uniform
//! tiles (absent from the atlas) read `0`, drawing visible 8x8 tile edges near lamps.
//!
//! So the lighting atlas instead stores `b ≈ round(255 * v)` with the class encoded in `b`'s
//! low bits (pure integer math — zero `sqrt`, zero float casts):
//! - classes 2 and 3 (settled): even bytes `0, 2, ..., 254`, plus `255` when `q == 63`
//!   (tracers treat both 2 and 3 as 3 on history readback);
//! - class 0 (new): bytes `1 mod 4` (`1, 5, ..., 253`);
//! - class 1 (young): bytes `3 mod 8` from `11` on (`11, 19, ..., 251`); below `7/255`,
//!   falls back to class 3's even byte so shadowed pixels read `0`.
//!
//! Known gap (matching upstream): the two screen-only writers in `by_hash/shadow_atlas_linear.rs`
//! (`eb9a057a81d18c42`, `e6ac855a4cddb16d`) remain on the packed byte (always class 0, so no
//! tile edges).
//!
//! ## Integrator Wire-Up (`emit/mod.rs`, `build.rs`, `emit/by_hash.rs`, `emit/lower.rs`)
//! - `emit/mod.rs`: add `pub(super) mod shadow_lit;`
//! - `build.rs::SCOPED_SOURCES`: add `"emit/shadow_lit.rs"`
//! - `emit/by_hash.rs::scoped_gates_with_lowering`: add `("emit/shadow_lit.rs", l.shadow_atlas)`
//!   (bumping array length alongside `lens.rs`/`sun_cull.rs`)
//! - `emit/lower.rs`:
//!   1. Add `shadow_lit: Option<ShadowLit>` (`Denoiser` if `want[0] == 0`, else `Tracer`) on
//!      `Lower`, populated right after `atlas::find(p)` using `shadow_lit::SHADOW_LIT_COUNTS`
//!      (fail-closed: leave shader untouched if `[stores, packs, reads] != want`).
//!   2. In `lit_atlas_store`: match `image_store` with `d16: false, dmask: 0xF` writing table
//!      dword `shadow_lit::LIT_ATLAS_DWORD` (`0x260 / 4`).
//!   3. In `atlas::Part::Byte` pack site: on `Denoiser`, pass packed byte through
//!      `shadow_lit::lit_byte(&mut self.s, c, packed)`.
//!   4. In `atlas::Part::Value` / `Part::Class` read sites: on `Tracer`, pass `b` through
//!      `shadow_lit::packed_byte(&mut self.s, self.cur, b)` before unpacking.
//!   5. In `image_store` data loop: on `Tracer && lit_atlas_store`, pass `x` through
//!      `shadow_lit::lit_byte(&mut self.s, self.cur, x)`.

use super::bitcode::{Bin, V, pred};
use super::shader::Shader;

/// Table offset, in dwords, of the lighting-read shadow atlas in the tracers (`+0x260`).
#[allow(dead_code)] // Wired by integrator in `emit/lower.rs`.
pub(super) const LIT_ATLAS_DWORD: u32 = 0x260 / 4;

/// Fail-closed `[stores_to_lit_atlas, packs, unpacks]` counts for the 7 shaders in
/// `by_hash::SHADOW_ATLAS_LINEAR_IR` (`stores == 0` identifies the two denoisers).
#[allow(dead_code)] // Wired by integrator in `emit/lower.rs`.
pub(super) const SHADOW_LIT_COUNTS: &[(u64, [u8; 3])] = &[
    (0x002e_93a6_cc2a_a355, [2, 2, 2]),
    (0x07c9_3bfb_77fe_cebb, [1, 1, 1]),
    (0x0e64_f14f_ae06_0d04, [4, 4, 4]),
    (0x96cc_b14e_f981_fd85, [4, 4, 8]),
    (0xdbdb_f362_9872_7135, [2, 2, 2]),
    (0xb1eb_5db3_61c1_0621, [0, 2, 9]),
    (0xc078_2359_1d4c_66c0, [0, 2, 9]),
];

/// Fixed-point denominator for ButterCream's linear `q = round(63 * v)` packing.
const ONE: u32 = 63;

/// Converts ButterCream's linear packed shadow-atlas byte `p = (q << 2) | class` into the
/// lighting atlas byte `b ≈ round(255 * (q / 63))` with class encoded in `b`'s low bits.
#[allow(dead_code)] // Wired by integrator in `emit/lower.rs`.
pub(super) fn lit_byte(s: &mut Shader, c: usize, p: V) -> V {
    let [k1, k2, k3, k63, k255] = [1, 2, 3, 63, 255].map(|x| s.m.i32(x));
    let q = s.m.bin(c, Bin::LShr, p, k2);
    let q = s.m.bin(c, Bin::And, q, k63);
    let class = s.m.bin(c, Bin::And, p, k3);
    // `255 * v`, scaled by `ONE = 63` (max `63 * 255 = 16,065`, well below `u32::MAX`).
    let n = s.m.bin(c, Bin::Mul, q, k255);
    // Nearest of `most + 1` values spaced `step` apart starting at `rest`.
    let mut step = |step: u32, most: u32, rest: u32| {
        let [half, whole, most, step, rest] =
            [ONE, step * ONE, most, step, rest].map(|x| s.m.i32(x));
        let x = s.m.bin(c, Bin::Add, n, half);
        let x = s.m.bin(c, Bin::UDiv, x, whole);
        let over = s.m.cmp(c, pred::IULT, most, x);
        let x = s.m.select(c, over, most, x);
        let x = s.m.bin(c, Bin::Mul, x, step);
        s.m.bin(c, Bin::Add, x, rest)
    };
    let new = step(4, 63, 1);
    let young = step(8, 31, 3);
    let old = step(2, 127, 0);
    let full = s.m.cmp(c, pred::EQ, q, k63);
    let old = s.m.select(c, full, k255, old);
    let dark = s.m.i32(7 * ONE);
    let seen = s.m.cmp(c, pred::IUGE, n, dark);
    let young = s.m.select(c, seen, young, old);
    let once = s.m.cmp(c, pred::EQ, class, k1);
    let settled = s.m.select(c, once, young, old);
    let zero = s.m.i32(0);
    let first = s.m.cmp(c, pred::EQ, class, zero);
    s.m.select(c, first, new, settled)
}

/// Converts a lighting-atlas history byte `b` back into ButterCream's linear packed byte
/// `(q << 2) | class` using pure integer arithmetic (zero `sqrt`, zero float casts).
#[allow(dead_code)] // Wired by integrator in `emit/lower.rs`.
pub(super) fn packed_byte(s: &mut Shader, c: usize, b: V) -> V {
    let [k0, k1, k2, k3, k63, k127, k247, k255] =
        [0, 1, 2, 3, 63, 127, 247, 255].map(|x| s.m.i32(x));
    let odd = s.m.bin(c, Bin::And, b, k1);
    let odd = s.m.cmp(c, pred::NE, odd, k0);
    let lit = s.m.cmp(c, pred::NE, b, k255);
    let young = s.m.bin(c, Bin::And, odd, lit);
    let low = s.m.bin(c, Bin::And, b, k3);
    let new = s.m.cmp(c, pred::EQ, low, k1);
    let class = s.m.select(c, new, k0, k1);
    let class = s.m.select(c, young, class, k3);

    // `round(63 * b / 255)` (max `255 * 63 + 127 = 16,192`, well below `u32::MAX`).
    let q = s.m.bin(c, Bin::Mul, b, k63);
    let q = s.m.bin(c, Bin::Add, q, k127);
    let q = s.m.bin(c, Bin::UDiv, q, k255);
    let bright = s.m.cmp(c, pred::IUGE, b, k247);
    let own = s.m.select(c, bright, k63, q);
    let black = s.m.cmp(c, pred::EQ, b, k1);
    let own = s.m.select(c, black, k0, own);
    let q = s.m.select(c, young, own, q);
    let q = s.m.bin(c, Bin::Shl, q, k2);
    s.m.bin(c, Bin::Or, q, class)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::Term;

    /// Minimal DXIL bitcode walker matching `emit/atlas.rs::tests::dxil_records`.
    fn dxil_records(dxil: &[u8], mut visit: impl FnMut(u64, u64, &[u64])) {
        let start = dxil
            .windows(4)
            .position(|w| w == b"BC\xc0\xde")
            .expect("BC magic");
        let bc = &dxil[start + 4..];
        struct Bits<'a> {
            data: &'a [u8],
            pos: usize,
        }
        impl Bits<'_> {
            fn read(&mut self, n: usize) -> u64 {
                let mut v = 0u64;
                for i in 0..n {
                    let byte = self.data[self.pos / 8];
                    let bit = (byte >> (self.pos % 8)) & 1;
                    v |= u64::from(bit) << i;
                    self.pos += 1;
                }
                v
            }
            fn vbr(&mut self, width: usize) -> u64 {
                let mask = (1u64 << (width - 1)) - 1;
                let mut v = 0u64;
                let mut shift = 0;
                loop {
                    let chunk = self.read(width);
                    v |= (chunk & mask) << shift;
                    if chunk >> (width - 1) == 0 {
                        return v;
                    }
                    shift += width - 1;
                }
            }
            fn align32(&mut self) {
                let rem = self.pos % 32;
                if rem != 0 {
                    self.pos += 32 - rem;
                }
            }
        }
        let mut b = Bits { data: bc, pos: 0 };
        let mut stack: Vec<(u64, usize)> = Vec::new();
        while b.pos + 2 <= bc.len() * 8 {
            let width = stack.last().map_or(2, |s| s.1);
            match b.read(width) {
                0 => {
                    b.align32();
                    if stack.pop().is_none() {
                        break;
                    }
                }
                1 => {
                    let id = b.vbr(8);
                    let new_width = b.vbr(4) as usize;
                    b.align32();
                    let _len_words = b.read(32);
                    stack.push((id, new_width));
                }
                3 => {
                    let code = b.vbr(6);
                    let n = b.vbr(6) as usize;
                    let mut ops = Vec::with_capacity(n);
                    for _ in 0..n {
                        ops.push(b.vbr(6));
                    }
                    visit(stack.last().unwrap().0, code, &ops);
                }
                _ => break,
            }
        }
    }

    fn eval(input: u32, build: impl FnOnce(&mut Shader, usize, V) -> V) -> u32 {
        let mut shader = Shader::new(false);
        let c = shader.entry;
        let x = shader.m.i32(input);
        let result = build(&mut shader, c, x);
        shader.m.terminate(c, Term::Ret);
        let (mut values, mut constants) = (Vec::<u32>::new(), 0);
        dxil_records(&shader.m.write(), |block, code, ops| {
            let read = |i: usize| values[values.len() - ops[i] as usize];
            let bits = match (block, code) {
                (11, 4) => {
                    if ops[0] & 1 == 0 {
                        (ops[0] >> 1) as u32
                    } else {
                        ((ops[0] >> 1) as u32).wrapping_neg()
                    }
                }
                (11, 2) => 0,
                (12, 1) => {
                    constants = values.len();
                    return;
                }
                (12, 2) if ops[2] == Bin::Add as u64 => read(0).wrapping_add(read(1)),
                (12, 2) if ops[2] == Bin::Mul as u64 => read(0).wrapping_mul(read(1)),
                (12, 2) if ops[2] == Bin::UDiv as u64 => read(0) / read(1),
                (12, 2) if ops[2] == Bin::Shl as u64 => read(0) << read(1),
                (12, 2) if ops[2] == Bin::LShr as u64 => read(0) >> read(1),
                (12, 2) if ops[2] == Bin::And as u64 => read(0) & read(1),
                (12, 2) if ops[2] == Bin::Or as u64 => read(0) | read(1),
                (12, 28) if ops[2] == u64::from(pred::EQ) => u32::from(read(0) == read(1)),
                (12, 28) if ops[2] == u64::from(pred::NE) => u32::from(read(0) != read(1)),
                (12, 28) if ops[2] == u64::from(pred::IULT) => u32::from(read(0) < read(1)),
                (12, 28) if ops[2] == u64::from(pred::IUGE) => u32::from(read(0) >= read(1)),
                (12, 29) => read(usize::from((read(2) & 1) == 0)),
                (12, 10) => return,
                (12, _) => panic!("unexpected non-integer opcode {code}: {ops:?}"),
                _ => return,
            };
            values.push(bits);
        });
        match result {
            V::Inst(i) => values[constants + i as usize],
            V::Const(i) => values[i as usize],
            _ => unreachable!(),
        }
    }

    #[test]
    fn shadow_lit_counts_match_seven_unique_atlas_programs() {
        assert_eq!(LIT_ATLAS_DWORD, 0x260 / 4);
        assert_eq!(SHADOW_LIT_COUNTS.len(), 7);
        let mut seen = std::collections::HashSet::new();
        let mut denoisers = 0usize;
        let mut tracers = 0usize;
        for &(h, [stores, packs, reads]) in SHADOW_LIT_COUNTS {
            assert!(seen.insert(h), "duplicate hash {h:#018x}");
            assert!(packs > 0 && reads > 0, "{h:#018x}");
            if stores == 0 {
                denoisers += 1;
            } else {
                tracers += 1;
            }
        }
        assert_eq!((denoisers, tracers), (2, 5));
    }

    #[test]
    fn linear_lighting_byte_eliminates_shadow_floor_and_roundtrips_history() {
        let visibility = |p: u32| (p >> 2) as f32 / 63.0;
        let lit_tol = [0.008, 0.016, 0.004, 0.004];
        let back_tol = [0.016, 0.016, 0.001, 0.001];
        for p in 0..256u32 {
            let (k, v) = ((p & 3) as usize, visibility(p));
            let b = eval(p, lit_byte);
            assert!(
                b < 256 && (b as f32 / 255.0 - v).abs() < lit_tol[k],
                "lit_byte({p}) = {b} (v={v})"
            );
            let again = eval(b, packed_byte);
            assert!(
                again < 256 && (visibility(again) - v).abs() < back_tol[k],
                "packed_byte({b}) = {again} (from p={p}, v={v})"
            );
            // Classes 2 and 3 both settle as 3; dark class 1 (< 7/255) folds into 3.
            let expected_class = match k {
                0 => 0,
                1 if v * 255.0 >= 7.0 => 1,
                _ => 3,
            };
            assert_eq!(again & 3, expected_class, "p={p} b={b} again={again}");
        }
        assert_eq!([0, 1, 2, 3].map(|p| eval(p, lit_byte)), [1, 0, 0, 0]);
        assert_eq!([252, 253, 254, 255].map(|p| eval(p, lit_byte)), [253, 251, 255, 255]);
    }
}
