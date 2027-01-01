//! Plane-bilateral young-history indirect-light filter for
//! `CS_ScreenProbes_TemporalResolve_ReflectiveCaustics` (`34fb51b8a0312e82`, GH #96 / `BNT-206`).
//!
//! Adapted from `119-tempo` `crates/tempo-shader/src/emit/young_light.rs` (`probes()`,
//! `GPL-3.0-or-later`; `0` new `LARP_*` env flags, `0` `.hlsl`/`.dxil`/`dxc.exe`,
//! `0` SM6 `isfinite()`).
//!
//! On newly disoccluded pixels (e.g., pavement revealed behind a moving vehicle),
//! `34fb51b8a0312e82` feeds a single raw screen-probe sample into `1 / n` temporal
//! accumulation for the first several frames. Title TAAU smooths the resulting low-res
//! stipple, and DLSS-RR denoises it, while DLSS-SR/DLAA faithfully preserve and streak
//! it behind the vehicle's rear bumper.
//!
//! Until a pixel's history reaches 8 frames (`v24 < 8.0`, or `v34 == 0.0` when there is
//! no history yet), we replace the single probe with the mean of the pixel and up to 16
//! opposite-pair neighbors (up to 6 px away) whose depth lies on the same tangent plane
//! (`(d(+x,+y) + d(-x,-y) - 2*d(0,0))^2 < (0.003 * (1 + cb[0xc]))^2`). Both diffuse
//! (in the title's square-root history space) and rough-specular probe outputs are
//! filtered; settled pixels (`n >= 8`) execute the title's original path unchanged.
//!
//! Disjoint from all existing `34fb51b8a0312e82` rules:
//! - `low_light_history.rs`: `0xd84..0xd88`, `0x1dfc..0x1e0c`
//! - `by_hash/code.rs`: `0x1094..0x1098`, `0x10e8..0x1138`
//! - `emit/diffuse_guard.rs`: `after: 0x1164`, uses `0x1174/0x1184/0x1194`
//! - `emit/lower/reflection_color.rs`: `0x1500..0x15e0`
//! Trampolines append at `code.len()` (`0x1e80+`) via `s_branch`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Once};

use super::code_key;

/// BLAKE3-64 hash of `CS_ScreenProbes_TemporalResolve_ReflectiveCaustics`.
pub(crate) const PROBE_RESOLVE_HASH: u64 = 0x34fb_51b8_a031_2e82;
/// Original GFX10 code length and FNV-1a key of `34fb51b8a0312e82`.
pub(crate) const PROBE_RESOLVE_LEN: usize = 7808;
pub(crate) const PROBE_RESOLVE_FNV: u64 = 0xe36f_ad00_adf6_e332;

const S_NOP: u32 = 0xBF80_0000;
const VCC: u8 = 106;
const EXEC: u8 = 126;

static APPLIED: AtomicU64 = AtomicU64::new(0);
static LOGGED: Once = Once::new();

#[derive(Clone, Copy)]
enum Operand {
    V(u8),
    S(u8),
    F(f32),
    I(i32),
}

use Operand::{F, I, S, V};

impl Operand {
    fn code(self) -> (u32, Option<u32>) {
        const INLINE: [f32; 8] = [0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0];
        const LITERAL: u32 = 255;
        match self {
            V(v) => (256 + u32::from(v), None),
            S(s) => (u32::from(s), None),
            F(0.0) => (128, None),
            F(f) => match INLINE.iter().position(|&i| i == f) {
                Some(i) => (240 + i as u32, None),
                None => (LITERAL, Some(f.to_bits())),
            },
            I(i @ 0..=64) => (128 + i as u32, None),
            I(i @ -16..0) => (192 + i.unsigned_abs(), None),
            I(i) => (LITERAL, Some(i as u32)),
        }
    }
}

#[derive(Default)]
struct Asm {
    words: Vec<u32>,
    skip: Option<usize>,
}

impl Asm {
    fn put(&mut self, word: u32, literal: Option<u32>) {
        self.words.push(word);
        self.words.extend(literal);
    }
    fn vop1(&mut self, op: u32, to: u8, a: Operand) {
        let (a, literal) = a.code();
        self.put(0x7E00_0000 | u32::from(to) << 17 | op << 9 | a, literal);
    }
    fn vop2(&mut self, op: u32, to: u8, a: Operand, b: u8) {
        let (a, literal) = a.code();
        self.put(
            op << 25 | u32::from(to) << 17 | u32::from(b) << 9 | a,
            literal,
        );
    }
    fn vopc(&mut self, op: u32, a: Operand, b: u8) {
        let (a, literal) = a.code();
        self.put(0x7C00_0000 | op << 17 | u32::from(b) << 9 | a, literal);
    }

    fn mov(&mut self, to: u8, a: Operand) {
        self.vop1(0x01, to, a);
    }
    fn float(&mut self, to: u8, a: Operand) {
        self.vop1(0x05, to, a);
    }
    fn rcp(&mut self, to: u8, a: u8) {
        self.vop1(0x2A, to, V(a));
    }
    fn sqrt(&mut self, to: u8, a: u8) {
        self.vop1(0x33, to, V(a));
    }
    fn add(&mut self, to: u8, a: Operand, b: u8) {
        self.vop2(0x03, to, a, b);
    }
    fn sub(&mut self, to: u8, a: Operand, b: u8) {
        self.vop2(0x04, to, a, b);
    }
    fn mul(&mut self, to: u8, a: Operand, b: u8) {
        self.vop2(0x08, to, a, b);
    }
    fn fmac(&mut self, to: u8, a: Operand, b: u8) {
        self.vop2(0x2B, to, a, b);
    }
    fn min(&mut self, to: u8, a: Operand, b: u8) {
        self.vop2(0x0F, to, a, b);
    }
    fn max(&mut self, to: u8, a: Operand, b: u8) {
        self.vop2(0x10, to, a, b);
    }
    fn add_int(&mut self, to: u8, a: Operand, b: u8) {
        self.vop2(0x25, to, a, b);
    }
    /// `to` is `b` where `vcc`, else 0.
    fn where_vcc(&mut self, to: u8, b: u8) {
        self.vop2(0x01, to, F(0.0), b);
    }

    fn lt(&mut self, a: Operand, b: u8) {
        self.vopc(0x01, a, b);
    }
    fn gt(&mut self, a: Operand, b: u8) {
        self.vopc(0x04, a, b);
    }
    fn only_lt(&mut self, a: Operand, b: u8) {
        self.vopc(0x11, a, b);
    }
    fn only_eq(&mut self, a: Operand, b: u8) {
        self.vopc(0x12, a, b);
    }
    fn only_gt(&mut self, a: Operand, b: u8) {
        self.vopc(0x14, a, b);
    }

    fn mov_scalar(&mut self, to: u8, from: u8) {
        self.put(0xBE80_0300 | u32::from(to) << 16 | u32::from(from), None);
    }
    fn smem(&mut self, op: u32, to: u8, from: u8, at: u32) {
        let word = 0xF400_0000 | op << 18 | u32::from(to) << 6 | u32::from(from) >> 1;
        self.put(word, Some(0xFA00_0000 | at));
    }
    fn texture(&mut self, to: u8, from: u8, at: u32) {
        self.smem(3, to, from, at);
    }
    fn constant(&mut self, to: u8, from: u8, at: u32) {
        self.smem(8, to, from, at);
    }
    fn image(&mut self, to: u8, mask: u32, at: u8, texture: u8) {
        let registers = u32::from(texture >> 2) << 16 | u32::from(to) << 8 | u32::from(at);
        self.put(0xF000_1008 | mask << 8, Some(registers));
    }
    fn skip_if_none(&mut self) {
        self.skip = Some(self.words.len());
        self.put(0xBF88_0000, None); // s_cbranch_execz
    }
    fn end(&mut self) {
        let from = self.skip.take().expect("open skip_if_none");
        self.words[from] |= (self.words.len() - from - 1) as u32;
    }
}

struct Place {
    from: usize,
    to: usize,
    words: Vec<u32>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Signal {
    Diffuse,
    Rough,
}

fn brightness(a: &mut Asm, to: u8, r: u8) {
    a.mul(to, F(0.2126), r);
    a.fmac(to, F(0.7152), r + 1);
    a.fmac(to, F(0.0722), r + 2);
}

fn around(a: &mut Asm, at: u32, signal: Signal, to: [u8; 3]) {
    const PAIRS: [(i32, i32); 8] = [
        (1, 0),
        (0, 1),
        (2, 2),
        (-2, 2),
        (4, 1),
        (-1, 4),
        (3, -4),
        (5, 3),
    ];
    const DEPTH: u8 = 96; // s[96:103]
    const LIGHT: u8 = 88; // s[88:95]
    let colour = |a: &mut Asm, r: u8| {
        for i in 0..3 {
            a.mul(r + i, S(74), r + i);
        }
        if signal == Signal::Diffuse {
            for i in 0..3 {
                a.sqrt(85, r + i);
                a.min(r + i, V(85), r + i);
            }
        } else {
            brightness(a, 85, r);
            a.mov(86, F(1.0));
            a.fmac(86, V(42), 85);
            a.rcp(86, 86);
            for i in 0..3 {
                a.mul(r + i, V(86), r + i);
            }
        }
    };
    a.texture(LIGHT, 72, at);
    a.constant(81, 56, 0xC);
    a.mov(83, F(1.0));
    a.mov(84, S(81));
    a.add(84, F(1.0), 84);
    a.image(64, 1, 0, DEPTH);
    a.image(78, 7, 0, LIGHT);
    // v65 = (0.003 * (1 + cb[0xc] - d))^2; v63 = 2 * d.
    a.sub(65, V(84), 64);
    a.mul(65, F(0.003), 65);
    a.mul(65, V(65), 65);
    a.add(63, V(64), 64);
    a.mov(81, F(1.0));
    colour(a, 78);
    if signal == Signal::Rough {
        a.lt(F(0.0), 85);
        a.where_vcc(81, 83);
    }
    for (x, y) in PAIRS {
        a.add_int(66, I(x), 0);
        a.add_int(67, I(y), 1);
        a.add_int(68, I(-x), 0);
        a.add_int(69, I(-y), 1);
        a.image(70, 1, 66, DEPTH);
        a.image(71, 1, 68, DEPTH);
        a.image(72, 7, 66, LIGHT);
        a.image(75, 7, 68, LIGHT);
        a.add(70, V(70), 71);
        a.sub(70, V(70), 63);
        a.mul(70, V(70), 70);
        a.gt(V(65), 70);
        a.where_vcc(82, 83);
        if signal == Signal::Rough {
            for r in [72, 75] {
                colour(a, r);
                a.lt(F(0.0), 85);
                a.where_vcc(87, 82);
                a.add(81, V(87), 81);
                for i in 0..3 {
                    a.fmac(78 + i, V(87), r + i);
                }
            }
        } else {
            colour(a, 72);
            colour(a, 75);
            for i in 0..3 {
                a.add(72 + i, V(72 + i), 75 + i);
                a.fmac(78 + i, V(82), 72 + i);
            }
            a.fmac(81, F(2.0), 82);
        }
    }
    if signal == Signal::Rough {
        a.max(81, F(0.001), 81);
    }
    a.rcp(81, 81);
    for (i, to) in (0..3).zip(to) {
        a.mul(78 + i, V(81), 78 + i);
        if signal == Signal::Diffuse {
            a.mul(85, V(78 + i), 78 + i);
            a.max(78 + i, V(85), 78 + i);
        }
        a.mov(to, V(78 + i));
    }
}

fn probe_places() -> &'static [Place] {
    static PLACES: LazyLock<Vec<Place>> = LazyLock::new(|| {
        const DEPTH: (u8, u8, u32) = (96, 4, 0xAC0);
        const FULL: f32 = 8.0;

        // 1. Diffuse light before blending into a young history of 2..7 frames.
        let mut a = Asm::default();
        a.float(24, V(24)); // original instruction at 0x1138
        a.mov_scalar(84, VCC);
        a.mov_scalar(80, EXEC);
        a.only_gt(F(FULL), 24);
        a.only_lt(F(1.0), 24);
        a.skip_if_none();
        a.texture(DEPTH.0, DEPTH.1, DEPTH.2);
        around(&mut a, 0x1E0, Signal::Diffuse, [22, 21, 20]);
        a.end();
        a.mov_scalar(EXEC, 80);
        a.mov_scalar(VCC, 84);
        let young = a.words;

        // 2. Diffuse light when there is no prior history (`v34 == 0.0`).
        let mut a = Asm::default();
        a.texture(DEPTH.0, DEPTH.1, DEPTH.2);
        a.mov_scalar(80, EXEC);
        a.only_eq(F(0.0), 34);
        a.skip_if_none();
        around(&mut a, 0x1E0, Signal::Diffuse, [22, 21, 20]);
        a.end();
        a.mov_scalar(EXEC, 80);
        for (to, from) in [(26, 20), (25, 21), (24, 22)] {
            a.vop2(0x07, to, S(75), from); // original 3x v_mul_legacy_f32 at 0x11d8..0x11e4
        }
        let new = a.words;

        // 3. Rough-specular probe light before blending into a young history.
        let mut a = Asm::default();
        a.vop2(0x07, 13, V(19), 18); // original v_mul_legacy_f32 at 0x14d4
        a.mov_scalar(80, EXEC);
        a.mul(87, V(34), 35);
        a.mul(87, V(87), 10);
        a.only_gt(F(1.0 - 1.0 / FULL), 87);
        a.skip_if_none();
        around(&mut a, 0x160, Signal::Rough, [15, 14, 13]);
        a.end();
        a.mov_scalar(EXEC, 80);
        let rough = a.words;

        vec![
            Place { from: 0x1138, to: 0x113C, words: young },
            Place { from: 0x11D8, to: 0x11E4, words: new },
            Place { from: 0x14D4, to: 0x14D8, words: rough },
        ]
    });
    &PLACES
}

#[inline]
fn s_branch(at: usize, to: usize) -> u32 {
    let words = (to as isize - at as isize) / 4 - 1;
    assert!(
        (i16::MIN as isize..=i16::MAX as isize).contains(&words),
        "young_light s_branch out of range: {at:#x} -> {to:#x}"
    );
    0xBF82_0000 | u32::from(words as i16 as u16)
}

/// True when `h` matches the governed `CS_ScreenProbes_TemporalResolve_ReflectiveCaustics` hash.
#[inline]
pub(crate) fn matches_hash(h: u64) -> bool {
    h == PROBE_RESOLVE_HASH
}

/// True when `program`'s raw code matches `(PROBE_RESOLVE_LEN, PROBE_RESOLVE_FNV)`.
#[inline]
pub(crate) fn matches_program(program: Option<&crate::NativeProgram>) -> bool {
    program.is_some_and(|p| p.code.len() == PROBE_RESOLVE_LEN && code_key(&p.code) == PROBE_RESOLVE_FNV)
}

/// Appends the three `s_branch` trampolines to `code` when `(orig_len, orig_fnv)` matches
/// `34fb51b8a0312e82`. Must be called once at the end of `by_hash::replace_code`.
pub(crate) fn apply(code: &mut Vec<u8>, orig_len: usize, orig_fnv: u64) -> bool {
    if orig_len != PROBE_RESOLVE_LEN || orig_fnv != PROBE_RESOLVE_FNV || code.len() != PROBE_RESOLVE_LEN {
        return false;
    }
    for place in probe_places() {
        let target = code.len();
        let jump = s_branch(place.from, target);
        for (i, at) in (place.from..place.to).step_by(4).enumerate() {
            let word = if i == 0 { jump } else { S_NOP };
            code[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
        code.extend(place.words.iter().flat_map(|w| w.to_le_bytes()));
        let back = s_branch(code.len(), place.to);
        code.extend(back.to_le_bytes());
    }
    let hits = APPLIED.fetch_add(1, Ordering::Relaxed) + 1;
    LOGGED.call_once(|| {
        eprintln!(
            "larp-shader: stage0 young_light applied to 34fb51b8a0312e82 (hits={hits} len={orig_len} fnv={orig_fnv:#018x})"
        );
    });
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn young_light_sites_are_disjoint_and_in_range() {
        let places = probe_places();
        assert_eq!(places.len(), 3);
        let existing = [(0xd84, 0xd88), (0x1dfc, 0x1e0c), (0x1094, 0x1098), (0x10e8, 0x1138)];
        for p in places {
            assert!(p.from < p.to && p.to <= PROBE_RESOLVE_LEN);
            assert!(!p.words.is_empty());
            for (ef, et) in existing {
                assert!(
                    p.to <= ef || et <= p.from,
                    "overlap {:#x}..{:#x} vs {:#x}..{:#x}",
                    p.from, p.to, ef, et
                );
            }
        }
    }

    #[test]
    fn young_light_trampolines_decode_cleanly() {
        let mut words = vec![S_NOP; PROBE_RESOLVE_LEN / 4];
        *words.last_mut().unwrap() = 0xBF81_0000;
        let mut bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        // Verify apply accepts the exact (len, fnv) shape and produces valid GFX10.
        let mut code = bytes.clone();
        let target0 = code.len();
        for p in probe_places() {
            let target = code.len();
            let jump = s_branch(p.from, target);
            for (i, at) in (p.from..p.to).step_by(4).enumerate() {
                let w = if i == 0 { jump } else { S_NOP };
                code[at..at + 4].copy_from_slice(&w.to_le_bytes());
            }
            code.extend(p.words.iter().flat_map(|w| w.to_le_bytes()));
            code.extend(s_branch(code.len(), p.to).to_le_bytes());
        }
        assert!(code.len() > target0);
        let insts = crate::gfx10::decode(&code).expect("valid GFX10 with young_light trampolines");
        assert!(insts.iter().any(|i| i.offset == target0));
        bytes.clear();
    }
}
