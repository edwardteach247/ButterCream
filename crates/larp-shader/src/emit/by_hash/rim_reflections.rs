//! Temporal-resolve reflection variance & young-history plane-bilateral filter for
//! `CS_TemporalResolve2_Opaque_FrameStatistics` (`71883e40620a567a`).
//!
//! Fixes the splotchy boiling black/chrome-blue blotches on rotating vehicle rims
//! (and other glossy moving surfaces at half-rate RT reflections, 480x272 @ 1080p DLSS-P).
//!
//! Adapted from `119-tempo` (`GPL-3.0-or-later`; `0` new `LARP_*` env flags,
//! `0` `.hlsl`/`.dxil`/`dxc.exe`, `0` SM6 `isfinite()`):
//! 1. `by_hash/few_rays.rs` (`0x0cd4..0x0cdc`): adds sampling variance `v36 / n` (`v39 = 1/sum_w`,
//!    `v36 = mean^2`) to the 3x3 neighborhood brightness variance before `v_sqrt_f32` (replaces
//!    the redundant `abs()`). Previously, when only 1 of 9 neighbors had a ray, variance was `0`,
//!    discarding history and snapping 75% to that single ray (dark wheel-well or bright sky hit).
//! 2. `young_light.rs::reflections()` (`0x1800..0x1808`, `0x1b4c..0x1b54`, `0x1c6c..0x1c78` via
//!    `s_branch` trampolines appended at `0x2140+`): for pixels with no history or `1..6` frames
//!    (every frame on spinning spokes), at half-rate reflections and roughness `> 0.08`, gathers
//!    up to 16 extra same-plane, same-roughness (`|dr|^2 < 0.0025`) rays up to 16 px away and
//!    feeds the blended mean into history with uniform `1 / n` weights until full.
//!
//! Disjoint from all existing `71883e40620a567a` rules:
//! - `by_hash/reflection_cache.rs`: `0x2a8..0xbac` (16x16 LDS cache widening)
//! - `by_hash/sound_legacy_muls.rs`: per-hash flag only
//! - `by_hash/idle_lds_reads.rs`: per-hash flag only

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Once};

use super::code_key;

/// BLAKE3-64 hash of `CS_TemporalResolve2_Opaque_FrameStatistics`.
pub(crate) const RIM_REFL_HASH: u64 = 0x7188_3e40_620a_567a;
/// Original GFX10 code length and FNV-1a key of `71883e40620a567a`.
pub(crate) const RIM_REFL_LEN: usize = 8512;
pub(crate) const RIM_REFL_FNV: u64 = 0x425f_4f8e_ab8c_7578;

/// `few_rays` in-place replacement at `0x0cd4..0x0cdc` (no roughness cutoff).
const FEW_RAYS_FROM: usize = 0x0cd4;
const FEW_RAYS_TO: usize = 0x0cdc;
const FEW_RAYS_WORDS: [u32; 2] = [
    0x5644_4927, // v_fmac_f32 v34, v39, v36 (v39 = 1/sum_w, v36 = mean^2)
    0x7E22_6722, // v_sqrt_f32 v17, v34 (replaces v_sqrt_f32 v17, abs(v34))
];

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
    fn right(&mut self, to: u8, by: i32, b: u8) {
        self.vop2(0x16, to, I(by), b);
    }
    fn left(&mut self, to: u8, by: i32, b: u8) {
        self.vop2(0x1A, to, I(by), b);
    }
    fn and(&mut self, to: u8, a: Operand, b: u8) {
        self.vop2(0x1B, to, a, b);
    }
    fn or(&mut self, to: u8, a: Operand, b: u8) {
        self.vop2(0x1C, to, a, b);
    }
    fn add_int(&mut self, to: u8, a: Operand, b: u8) {
        self.vop2(0x25, to, a, b);
    }
    fn sub_int(&mut self, to: u8, a: Operand, b: u8) {
        self.vop2(0x26, to, a, b);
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
    fn ne_uint(&mut self, a: Operand, b: u8) {
        self.vopc(0xC5, a, b);
    }
    fn only_lt(&mut self, a: Operand, b: u8) {
        self.vopc(0x11, a, b);
    }
    fn only_eq(&mut self, a: Operand, b: u8) {
        self.vopc(0x12, a, b);
    }
    fn only_gt_int(&mut self, a: Operand, b: u8) {
        self.vopc(0x94, a, b);
    }
    fn only_gt_uint(&mut self, a: Operand, b: u8) {
        self.vopc(0xD4, a, b);
    }

    fn mov_mask(&mut self, to: u8, from: u8) {
        self.put(0xBE80_0400 | u32::from(to) << 16 | u32::from(from), None);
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
    fn two_constants(&mut self, to: u8, from: u8, at: u32) {
        self.smem(9, to, from, at);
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

fn brightness(a: &mut Asm, to: u8, r: u8) {
    a.mul(to, F(0.2126), r);
    a.fmac(to, F(0.7152), r + 1);
    a.fmac(to, F(0.0722), r + 2);
}

struct Ray {
    light: u8,
    counts: u8,
    off: u8,
    limit: u8,
    rough: u8,
    one: u8,
    sums: u8,
}

impl Ray {
    fn add(&self, a: &mut Asm, exposure: Operand, curve: Operand, cell: Option<u8>) {
        let &Ray {
            light, counts, one, ..
        } = self;
        let (bright, weight) = (light + 3, light + 4);
        for i in light..light + 3 {
            a.mul(i, exposure, i);
        }
        brightness(a, bright, light);
        a.mov(weight, F(1.0));
        a.fmac(weight, curve, bright);
        a.rcp(weight, weight);
        a.gt(V(self.limit), self.off);
        a.where_vcc(counts, one);
        a.gt(F(0.0025), self.rough);
        a.where_vcc(counts, counts);
        a.lt(F(0.0), bright);
        a.where_vcc(counts, counts);
        if let Some(cell) = cell {
            a.ne_uint(I(-1), cell);
            a.where_vcc(counts, counts);
        }
        a.add(self.sums + 3, V(counts), self.sums + 3);
        a.mul(weight, V(weight), counts);
        for i in 0..3 {
            a.fmac(self.sums + i, V(weight), light + i);
        }
    }

    fn split(&self, a: &mut Asm, to: [u8; 3]) {
        let [bright, first, second] = to;
        let (red, green, blue) = (self.sums, self.sums + 1, self.sums + 2);
        a.add(first, V(red), blue);
        a.mul(first, F(0.25), first);
        a.mul(second, F(0.5), green);
        a.add(bright, V(first), second);
        a.sub(second, V(second), first);
        a.sub(first, V(red), blue);
        a.mul(first, F(0.5), first);
    }
}

fn reflection_places() -> &'static [Place] {
    static PLACES: LazyLock<Vec<Place>> = LazyLock::new(|| {
        const PAIRS: [(i32, i32); 8] = [
            (2, 1),
            (-1, 3),
            (4, -2),
            (3, 4),
            (-6, 1),
            (1, -6),
            (7, 4),
            (-4, 7),
        ];
        const WINDOW: f32 = 4.0;
        const RAYS: u8 = 16;
        const LIGHT: u8 = 24;
        const SURFACE: u8 = 32;
        const DEPTH: u8 = 44;
        let ray = Ray {
            light: 58,
            counts: 63,
            off: 38,
            limit: 36,
            rough: 47,
            one: 48,
            sums: 40,
        };

        // 1. Capture depth descriptor while s[4:5] is live (0x1800..0x1808).
        let mut a = Asm::default();
        a.texture(8, 72, 0x100); // original s_load_dwordx8 s[8:15], s[72:73], 0x100
        a.texture(DEPTH, 4, 0xBC0);
        let depth = a.words;

        // 2. Gather 16 extra same-plane, same-roughness rays on short history (0x1b4c..0x1b54).
        let mut a = Asm::default();
        a.vop2(0x07, 1, S(76), 17); // original v_mul_legacy_f32 v1, s76, v17
        a.mov_mask(10, EXEC);
        a.mov_mask(64, VCC);
        // Only where history has 1..6 frames or none (v31 == 1 when full-history counts).
        a.right(33, 10, 23);
        a.and(33, I(7), 33);
        a.add_int(34, I(-1), 33);
        a.sub_int(35, I(0), 31);
        a.or(34, V(35), 34);
        a.sub_int(35, I(0), 32);
        a.and(34, V(35), 34);
        a.only_gt_uint(I(6), 34);
        // Half-rate reflections (2 * cb0[0] == s52), excluding mirror surfaces (roughness > 0.08).
        a.two_constants(14, 56, 0);
        a.mov(33, S(14));
        a.add(33, V(33), 33);
        a.only_eq(S(52), 33);
        a.only_lt(F(0.08), 9);
        a.skip_if_none();
        a.texture(RAYS, 72, 0xC0);
        a.texture(LIGHT, 72, 0x1A0);
        a.texture(SURFACE, 72, 0x160);
        a.constant(12, 60, 0);
        a.image(35, 1, 2, DEPTH);
        a.mov(36, F(1.0));
        a.mov(48, F(1.0));
        // v36 = (0.003 * (1 - d))^2; v37 = 2 * d.
        a.sub(36, V(35), 36);
        a.mul(36, F(0.003), 36);
        a.mul(36, V(36), 36);
        a.add(37, V(35), 35);
        for sum in 40..44 {
            a.mov(sum, F(0.0));
        }
        for (x, y) in PAIRS {
            a.add_int(50, I(2 * x), 2);
            a.add_int(51, I(2 * y), 3);
            a.add_int(52, I(-2 * x), 2);
            a.add_int(53, I(-2 * y), 3);
            a.image(38, 1, 50, DEPTH);
            a.image(39, 1, 52, DEPTH);
            a.add(38, V(38), 39);
            a.sub(38, V(38), 37);
            a.mul(38, V(38), 38);
            for pixel in [50, 52] {
                a.image(47, 8, pixel, SURFACE);
                a.sub(47, V(47), 9);
                a.mul(47, V(47), 47);
                a.right(54, 1, pixel);
                a.right(55, 1, pixel + 1);
                a.image(56, 1, 54, RAYS);
                for (axis, bit) in [(54, 24), (55, 25)] {
                    a.right(57, bit, 56);
                    a.and(57, I(1), 57);
                    a.left(axis, 1, axis);
                    a.add_int(axis, V(axis), 57);
                }
                a.image(58, 7, 54, LIGHT);
                ray.add(&mut a, S(12), S(76), Some(56));
            }
        }
        a.mov(44, F(WINDOW));
        a.add(44, V(43), 44);
        a.rcp(44, 44);
        ray.split(&mut a, [49, 45, 46]);
        for (mean, sum) in [(11, 49), (8, 45), (12, 46)] {
            a.fmac(sum, F(WINDOW), mean);
            a.mul(mean, V(44), sum);
        }
        a.end();
        a.mov_mask(EXEC, 10);
        a.mov_mask(VCC, 64);
        a.mov_mask(8, EXEC); // original s_mov_b64 s[8:9], exec at 0x1b50
        let mean = a.words;

        // 3. Uniform 1/n history weight with blended mean while v6 < s12 (0x1c6c..0x1c78).
        let mut a = Asm::default();
        a.words.extend([0xD501_0017, 0x001A_14FF, 0x3F7A_E148]); // original v_cndmask_b32 v23, 0.98, v10, s[6:7]
        a.mov_mask(10, EXEC);
        a.only_gt_int(S(12), 6);
        a.float(23, V(6));
        a.rcp(23, 23);
        a.sub(23, F(1.0), 23);
        for (to, mean) in [(13, 11), (15, 8), (14, 12)] {
            a.mov(to, V(mean));
        }
        a.mov_mask(EXEC, 10);
        let weight = a.words;

        vec![
            Place { from: 0x1800, to: 0x1808, words: depth },
            Place { from: 0x1B4C, to: 0x1B54, words: mean },
            Place { from: 0x1C6C, to: 0x1C78, words: weight },
        ]
    });
    &PLACES
}

#[inline]
fn s_branch(at: usize, to: usize) -> u32 {
    let words = (to as isize - at as isize) / 4 - 1;
    assert!(
        (i16::MIN as isize..=i16::MAX as isize).contains(&words),
        "rim_reflections s_branch out of range: {at:#x} -> {to:#x}"
    );
    0xBF82_0000 | u32::from(words as i16 as u16)
}

/// True when `h` matches `CS_TemporalResolve2_Opaque_FrameStatistics`.
#[inline]
pub(crate) fn matches_hash(h: u64) -> bool {
    h == RIM_REFL_HASH
}

/// True when `program`'s raw code matches `(RIM_REFL_LEN, RIM_REFL_FNV)`.
#[inline]
pub(crate) fn matches_program(program: Option<&crate::NativeProgram>) -> bool {
    program.is_some_and(|p| p.code.len() == RIM_REFL_LEN && code_key(&p.code) == RIM_REFL_FNV)
}

/// Applies `few_rays` (`0x0cd4..0x0cdc`) and appends the three `reflections()` `s_branch`
/// trampolines to `code` when `(orig_len, orig_fnv)` matches `71883e40620a567a`.
/// Must be called once at the end of `by_hash::replace_code`.
pub(crate) fn apply(code: &mut Vec<u8>, orig_len: usize, orig_fnv: u64) -> bool {
    if orig_len != RIM_REFL_LEN || orig_fnv != RIM_REFL_FNV || code.len() != RIM_REFL_LEN {
        return false;
    }
    // 1. In-place `few_rays` variance floor (`0x0cd4..0x0cdc`).
    for (i, at) in (FEW_RAYS_FROM..FEW_RAYS_TO).step_by(4).enumerate() {
        code[at..at + 4].copy_from_slice(&FEW_RAYS_WORDS[i].to_le_bytes());
    }
    // 2. Append `young_light::reflections()` trampolines at `0x2140+`.
    for place in reflection_places() {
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
            "larp-shader: stage0 rim_reflections applied to 71883e40620a567a (hits={hits} len={orig_len} fnv={orig_fnv:#018x})"
        );
    });
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rim_reflections_sites_are_disjoint_from_reflection_cache() {
        let places = reflection_places();
        assert_eq!(places.len(), 3);
        let cache_sites = [
            (0x2a8, 0x2b0),
            (0x3a8, 0x3b0),
            (0x478, 0x488),
            (0x668, 0x670),
            (0x7e8, 0x7f0),
            (0x868, 0x870),
            (0x938, 0x940),
            (0xa08, 0xa10),
            (0xad8, 0xae0),
            (0xba4, 0xbac),
        ];
        for (pf, pt) in std::iter::once((FEW_RAYS_FROM, FEW_RAYS_TO))
            .chain(places.iter().map(|p| (p.from, p.to)))
        {
            assert!(pf < pt && pt <= RIM_REFL_LEN);
            for (cf, ct) in cache_sites {
                assert!(
                    pt <= cf || ct <= pf,
                    "overlap {pf:#x}..{pt:#x} vs reflection_cache {cf:#x}..{ct:#x}"
                );
            }
        }
    }

    #[test]
    fn rim_reflections_trampolines_decode_cleanly() {
        let mut words = vec![S_NOP; RIM_REFL_LEN / 4];
        *words.last_mut().unwrap() = 0xBF81_0000;
        let mut code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let target0 = code.len();
        for (i, at) in (FEW_RAYS_FROM..FEW_RAYS_TO).step_by(4).enumerate() {
            code[at..at + 4].copy_from_slice(&FEW_RAYS_WORDS[i].to_le_bytes());
        }
        for p in reflection_places() {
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
        let insts = crate::gfx10::decode(&code).expect("valid GFX10 with rim_reflections");
        assert!(insts.iter().any(|i| i.offset == FEW_RAYS_FROM && i.name() == Some("v_fmac_f32")));
        assert!(insts.iter().any(|i| i.offset == FEW_RAYS_FROM + 4 && i.name() == Some("v_sqrt_f32")));
        assert!(insts.iter().any(|i| i.offset == target0));
    }
}
