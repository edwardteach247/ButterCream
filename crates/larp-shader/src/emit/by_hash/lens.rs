//! `PS_LensDistortion` (`9932994fa054f8b4`) ultrawide (`>16:9`) scope-lens width clamp
//! (`NS3-8.3`, `WL-B01`, owner-approved `WL7`, ported from `09-darner` `4bf45591`,
//! GPL-3.0-or-later; `0` new env flags, `0` `.hlsl`/`.dxil`/`dxc.exe`).
//!
//! `PS_LensDistortion` bends the picture inside a square sized by height while sizing its round
//! mask by width. On 21:9/32:9 monitors, the square ends inside the mask and one column repeats
//! outward with chromatic separation (bright RGB streaks at scope edges). Clamping the effective
//! width to `min(width, 1.78 * height)` and scaling the vertical distance by the same ratio fixes
//! ultrawide scopes while leaving `16:9` and narrower displays bit-identical:
//!
//! ```text
//! 0x01f8  + v_mul_f32 v23, 1.78, v9      (v9: height, v8: width, s10: 1 / width)
//!         + v_min_f32 v8, v8, v23
//!         + v_mul_f32 v23, s10, v8       (1.0 at <=16:9, or clamped_width / width)
//! 0x0264  + v_mul_f32 v18, v18, v23      (before squaring, first colour radius)
//! 0x02d8  + v_mul_f32 v7, v7, v23        (before squaring, last colour radius)
//! ```
//!
//! `v23` is unused by the stock program (`vgprs` bumped to `max(24)`).
//!
//! ## Integrator Wiring (`emit/mod.rs`, `build.rs`, `emit/by_hash.rs::scoped_gates_eval`)
//! - In `emit/mod.rs::translate` right after `postfx::apply(&mut native);`:
//!   `by_hash::lens::apply(&c, &mut native);`
//! - Add `"emit/by_hash/lens.rs"` to `build.rs::SCOPED_SOURCES` and
//!   `("emit/by_hash/lens.rs", lens::has_wide_lens(h))` to `emit/by_hash.rs::scoped_gates_eval`.

use crate::dxbc::Container;
use crate::native::{HwStage, NativeProgram, StageIo};

/// Container hash of `PS_LensDistortion`.
pub(crate) const PROGRAM: u64 = 0x9932_994f_a054_f8b4;
/// GFX10 code size in bytes.
const CODE_BYTES: usize = 1088;
/// Widest aspect ratio left unchanged (slightly above 16/9 for rounding).
const WIDEST: f32 = 1.78;
/// Words spliced before each target offset in `PS_LensDistortion`.
const ADDED: [(usize, &[u32]); 3] = [
    (0x1f8, &[0x102E_12FF, WIDEST.to_bits(), 0x1E10_2F08, 0x102E_100A]),
    (0x264, &[0x1024_2F12]),
    (0x2d8, &[0x100E_2F07]),
];
/// Expected stock title words verified before splicing.
const FOUND: [u32; 3] = [0xd54b_0003, 0x0e24_2512, 0x0e0e_0f07];
/// `s_cbranch_execz` jumping past all three splice sites.
const BRANCH: usize = 0x14c;
const BRANCH_WORD: u32 = 0xbf88_0084;

fn word(code: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(code.get(at..at + 4)?.try_into().ok()?))
}

/// Applies the ultrawide lens clamp to `native` when `c` is `PS_LensDistortion`; returns whether
/// it modified `native`.
#[allow(dead_code)] // Wired by integrator in `emit/mod.rs::translate`.
pub(crate) fn apply(c: &Container, native: &mut NativeProgram) -> bool {
    super::hash(c) == PROGRAM && native.stage == HwStage::Ps && put_in(native)
}

/// Whether container `hash` is `PS_LensDistortion` (`9932994fa054f8b4`).
#[inline]
#[allow(dead_code)] // Wired by integrator in `emit/by_hash.rs::scoped_gates_eval`.
pub(crate) fn has_wide_lens(hash: u64) -> bool {
    hash == PROGRAM
}

/// Verifies title words and splices the clamp instructions, adjusting branch & export offsets.
fn put_in(native: &mut NativeProgram) -> bool {
    let code = &mut native.code;
    let known = code.len() == CODE_BYTES
        && word(code, BRANCH) == Some(BRANCH_WORD)
        && ADDED.iter().zip(FOUND).all(|(&(at, _), found)| word(code, at) == Some(found));
    if !known {
        return false;
    }
    let words = ADDED.iter().map(|(_, words)| words.len()).sum::<usize>() as u32;
    code[BRANCH..BRANCH + 4].copy_from_slice(&(BRANCH_WORD + words).to_le_bytes());
    // Splice from highest offset to lowest so earlier offsets stay valid.
    for (at, words) in ADDED.iter().rev() {
        code.splice(at..at, words.iter().flat_map(|w| w.to_le_bytes()));
    }
    native.vgprs = native.vgprs.max(24);
    if let StageIo::Ps { patches, .. } = &mut native.io {
        patches.iter_mut().for_each(|p| p.offset += words);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx10;
    use crate::native::ExportPatch;

    fn synthetic_lens_program() -> NativeProgram {
        let mut code: Vec<u8> = std::iter::repeat(0xbf80_0000u32)
            .take(CODE_BYTES / 4 - 1)
            .chain([0xbf81_0000])
            .flat_map(u32::to_le_bytes)
            .collect();
        let whole = [
            (0x1f8, 0xd54b_0003),
            (0x1fc, 0x03fd_eb02),
            (0x200, 0x4040_0000),
            (0x264, 0x0e24_2512),
            (0x2d8, 0x0e0e_0f07),
            (BRANCH, BRANCH_WORD),
        ];
        for (at, w) in whole {
            code[at..at + 4].copy_from_slice(&w.to_le_bytes());
        }
        NativeProgram {
            stage: HwStage::Ps,
            wave64: true,
            vgprs: 23,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ps {
                inputs: Vec::new(),
                input_addr: 0,
                db_shader_control: 0,
                cb_shader_mask: 0xF,
                patches: vec![ExportPatch {
                    mrt: 0,
                    offset: 0x374 / 4,
                    code: vec![0],
                }],
            },
            code,
        }
    }

    #[test]
    fn the_width_is_held_and_the_rest_moves_on() {
        assert!(has_wide_lens(PROGRAM));
        assert!(!has_wide_lens(PROGRAM ^ 1));

        let before = synthetic_lens_program();
        let mut after = synthetic_lens_program();
        assert!(put_in(&mut after));

        let text = |p: &NativeProgram| -> Vec<(usize, String)> {
            gfx10::decode(&p.code)
                .unwrap()
                .iter()
                .map(|i| (i.offset, i.text(true)))
                .collect()
        };
        let (was, now) = (text(&before), text(&after));
        let added: Vec<&str> = [0x1f8, 0x200, 0x204, 0x274, 0x2ec]
            .map(|at| now.iter().find(|i| i.0 == at).unwrap().1.as_str())
            .to_vec();
        assert!(
            added[0].starts_with("v_mul_f32 v23, ") && added[0].ends_with(", v9"),
            "{}",
            added[0]
        );
        assert_eq!(
            added[1..],
            [
                "v_min_f32 v8, v8, v23",
                "v_mul_f32 v23, s10, v8",
                "v_mul_f32 v18, v18, v23",
                "v_mul_f32 v7, v7, v23",
            ]
        );
        assert_eq!(now.len(), was.len() + 5);

        let target = |p: &NativeProgram| {
            BRANCH + 4 + 4 * (word(&p.code, BRANCH).unwrap() & 0xFFFF) as usize
        };
        assert_eq!((target(&before), target(&after)), (0x360, 0x378));
        let StageIo::Ps { patches, .. } = &after.io else {
            panic!("expected PS StageIo");
        };
        assert_eq!(patches[0].offset, 0x38c / 4);
        assert_eq!(after.vgprs, 24);
        assert!(!put_in(&mut after), "must apply at most once");
    }

    #[test]
    fn other_code_stays_untouched() {
        for at in [0x1f8, 0x264, 0x2d8, BRANCH] {
            let mut other = synthetic_lens_program();
            other.code[at] ^= 1;
            let was = other.clone();
            assert!(!put_in(&mut other));
            assert_eq!(other, was);
        }
    }

    #[test]
    fn a_wide_picture_bends_as_one_of_16_to_9_does() {
        let held = |w: f32, h: f32| w.min(WIDEST * h);
        for (w, h) in [
            (1280.0, 720.0),
            (1920.0, 1080.0),
            (2560.0, 1440.0),
            (3840.0, 2160.0),
            (1920.0, 1200.0),
            (1024.0, 768.0),
        ] {
            assert_eq!(held(w, h), w, "{w}x{h} must stay unchanged");
        }
        let radius =
            |w: f32, h: f32, x: f32, y: f32| (x * held(w, h) / h).hypot(y / h * held(w, h) / w);
        for (x, y) in [(0.35, 0.0), (0.2, 0.1), (0.0, 0.14)] {
            let usual = radius(2560.0, 1440.0, x, y * 2560.0);
            for (w, h) in [(3440.0, 1440.0), (5120.0, 1440.0)] {
                assert!(
                    (radius(w, h, x, y * w) - usual).abs() < 0.002,
                    "{w}x{h} at ({x}, {y})"
                );
            }
        }
    }
}
