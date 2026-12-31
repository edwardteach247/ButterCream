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

use super::Code;
use crate::dxbc::Container;
use crate::native::{HwStage, NativeProgram, StageIo};

/// The 13 missing ultrawide (`>16:9`) lens/blur/footage/UI-alpha GFX10 bytecode patches
/// (`W37-SH13`, ported from `50-larp-nerr` `272bf2d3`, GPL-3.0-or-later; `crates/larp-wide/`
/// hard-excluded; `PS_LensDistortion_69cf700d` / `0x034d950b8851e23d` omitted because
/// [`apply`] already clamps `9932994fa054f8b4`). Bit-identical for `<=16:9`.
pub(crate) const UW_RULES: &[Code] = &[
    // PS_BlackOverlay_Clamp_WithMask_53fd901f (4feb144b)
    Code {
        len: 448,
        fnv: 0xbebc_0b7f_cb19_f686,
        from: 0,
        to: 0x100,
        every_host: true,
        words: &[
            0xbf800000, 0xbf800000, 0xbf800000, 0xbf800000, 0xbf800000, 0xbfa00003,
            0xbe880309, 0xbe890380, 0xbefc030a, 0xf40c0304, 0xfa000020, 0xf40c0004,
            0xfa000040, 0xf4080604, 0xfa000000, 0xf4080504, 0xfa000060, 0xf4080704,
            0xfa000080, 0xc8080000, 0xc8000100, 0xbe8a03ff, 0x14500000, 0xbe8b0380,
            0xc8090001, 0xc8010101, 0xbf8cc07f, 0xf424020e, 0xfa000000, 0xf424060c,
            0xfa000048, 0xbf8cc07f, 0xd5070005, 0x00003218, 0x0e020aff, 0x3fe38e39,
            0x1e0202f2, 0x7e025501, 0x060404f1, 0x0e040302, 0x060404f0, 0x060000f1,
            0x0e000300, 0x0e000b00, 0x060000f0, 0x06060408, 0x060c0009, 0xb0080092,
            0xbe8903ff, 0x00c00000, 0xf09c010a, 0x00430303, 0x00000006, 0xf424030a,
            0xfa000000, 0xbf8cc07f, 0x060e000d, 0x0608040c, 0xf09c010a, 0x00400004,
            0x00000007, 0xbf8c3f70, 0x0e040700, 0x7e060280,
        ],
    },
    // PS_Overlay_BorderTransparentBlack_WithMask_53fd901f (c5ed13ea)
    Code {
        len: 448,
        fnv: 0x3c42_7277_0e90_b152,
        from: 0,
        to: 0xf8,
        every_host: true,
        words: &[
            0xbf800000, 0xbf800000, 0xbf800000, 0xbf800000, 0xbf800000, 0xbfa00003,
            0xbe880309, 0xbe890380, 0xbefc030a, 0xf40c0304, 0xfa000020, 0xf40c0004,
            0xfa000040, 0xf4080604, 0xfa000000, 0xf4080504, 0xfa000060, 0xf4080704,
            0xfa000080, 0xc8080000, 0xc8000100, 0xbe8a03ff, 0x18500000, 0xbe8b0380,
            0xc8090001, 0xc8010101, 0xbf8cc07f, 0xf424020e, 0xfa000000, 0xf424060c,
            0xfa000048, 0xbf8cc07f, 0xd5070005, 0x00003218, 0x0e020aff, 0x3fe38e39,
            0x1e0202f2, 0x7e025501, 0x060404f1, 0x0e040302, 0x060404f0, 0x060000f1,
            0x0e000300, 0x0e000b00, 0x060000f0, 0x06060408, 0x060c0009, 0xb00801b6,
            0xbe8903ff, 0x00c00000, 0xf09c010a, 0x00430403, 0x00000006, 0xf424030a,
            0xfa000000, 0xbf8cc07f, 0x0606000d, 0x0604040c, 0xf09c0f08, 0x00400002,
            0xbf8c3f70, 0x0e0e0903,
        ],
    },
    // PS_Overlay_Clamp_53fd901f (768b3b09)
    Code {
        len: 384,
        fnv: 0x4e83_8529_bccc_0319,
        from: 0,
        to: 0xb0,
        every_host: true,
        words: &[
            0xbfa00003, 0xbe880309, 0xbe890380, 0xbefc030a, 0xf40c0004, 0xfa000040,
            0xf4080304, 0xfa000000, 0xf4080404, 0xfa000060, 0xc8080000, 0xc8000100,
            0xc8090001, 0xc8010101, 0xbf8cc07f, 0xf4240288, 0xfa000000, 0xf4240206,
            0xfa000048, 0xbf8cc07f, 0xd5070005, 0x00001208, 0x0e020aff, 0x3fe38e39,
            0x1e0202f2, 0x7e025501, 0x060404f1, 0x0e040302, 0x060404f0, 0x060000f1,
            0x0e000300, 0x0e000b00, 0x060000f0, 0x0606000b, 0x0604040a, 0xb0080092,
            0xbe8a03ff, 0x14500000, 0xbe8b0380, 0xbe8903ff, 0x00c00000, 0xf09c0f08,
            0x00400002, 0xbf8c3f70,
        ],
    },
    // PS_CopyWithMask_5876bead (d7754b8e)
    Code {
        len: 448,
        fnv: 0xe58a_7edc_2d95_1432,
        from: 0,
        to: 0xbc,
        every_host: true,
        words: &[
            0xbf800000, 0xbfa00003, 0xbe900309, 0xbe910380, 0xbefc030a, 0xf40c0008,
            0xfa000020, 0xf4080308, 0xfa000060, 0xc81c0000, 0xc8180100, 0xbe92047e,
            0xc81d0001, 0xc8190101, 0xbf8cc07f, 0xf4240206, 0xfa000000, 0xbf8cc07f,
            0xf4080308, 0xfa000000, 0xbf8cc07f, 0xf4240386, 0xfa000048, 0xbe8a03ff,
            0x18500000, 0xbe8b0380, 0xbf8cc07f, 0xd5070002, 0x00001e0e, 0x0e0204ff,
            0x3fe38e39, 0x1e0202f2, 0x7e025501, 0x06060ef1, 0x0e060303, 0x060606f0,
            0x06080cf1, 0x0e080304, 0x0e080504, 0x060808f0, 0x06060608, 0x06080809,
            0xb00801b6, 0xbe8903ff, 0x00c00000, 0xf09c0108, 0x00400103,
        ],
    },
    // PS_Overlay_BorderTransparentBlack_53fd901f (67f588b1)
    Code {
        len: 384,
        fnv: 0x9c59_a45a_e5be_ea9b,
        from: 0,
        to: 0xb0,
        every_host: true,
        words: &[
            0xbfa00003, 0xbe880309, 0xbe890380, 0xbefc030a, 0xf40c0004, 0xfa000040,
            0xf4080304, 0xfa000000, 0xf4080404, 0xfa000060, 0xc8080000, 0xc8000100,
            0xc8090001, 0xc8010101, 0xbf8cc07f, 0xf4240288, 0xfa000000, 0xf4240206,
            0xfa000048, 0xbf8cc07f, 0xd5070005, 0x00001208, 0x0e020aff, 0x3fe38e39,
            0x1e0202f2, 0x7e025501, 0x060404f1, 0x0e040302, 0x060404f0, 0x060000f1,
            0x0e000300, 0x0e000b00, 0x060000f0, 0x0606000b, 0x0604040a, 0xb00801b6,
            0xbe8a03ff, 0x18500000, 0xbe8b0380, 0xbe8903ff, 0x00c00000, 0xf09c0f08,
            0x00400002, 0xbf8c3f70,
        ],
    },
    // PS_BlackOverlay_BorderTransparentBlack_53fd901f (d70ec263)
    Code {
        len: 384,
        fnv: 0xce91_21cb_8767_210d,
        from: 0,
        to: 0xb0,
        every_host: true,
        words: &[
            0xbfa00003, 0xbe880309, 0xbe890380, 0xbefc030a, 0xf40c0004, 0xfa000040,
            0xf4080304, 0xfa000000, 0xf4080404, 0xfa000060, 0xc8080000, 0xc8000100,
            0xc8090001, 0xc8010101, 0xbf8cc07f, 0xf4240288, 0xfa000000, 0xf4240206,
            0xfa000048, 0xbf8cc07f, 0xd5070005, 0x00001208, 0x0e020aff, 0x3fe38e39,
            0x1e0202f2, 0x7e025501, 0x060404f1, 0x0e040302, 0x060404f0, 0x060000f1,
            0x0e000300, 0x0e000b00, 0x060000f0, 0x0606000b, 0x0604040a, 0xb00801b6,
            0xbe8a03ff, 0x18500000, 0xbe8b0380, 0xbe8903ff, 0x00c00000, 0xf09c0108,
            0x00400202, 0x7e060280,
        ],
    },
    // PS_BlackOverlay_Clamp_53fd901f (640b1ce3)
    Code {
        len: 384,
        fnv: 0x5422_5e9e_7324_07da,
        from: 0,
        to: 0xb0,
        every_host: true,
        words: &[
            0xbfa00003, 0xbe880309, 0xbe890380, 0xbefc030a, 0xf40c0004, 0xfa000040,
            0xf4080304, 0xfa000000, 0xf4080404, 0xfa000060, 0xc8080000, 0xc8000100,
            0xc8090001, 0xc8010101, 0xbf8cc07f, 0xf4240288, 0xfa000000, 0xf4240206,
            0xfa000048, 0xbf8cc07f, 0xd5070005, 0x00001208, 0x0e020aff, 0x3fe38e39,
            0x1e0202f2, 0x7e025501, 0x060404f1, 0x0e040302, 0x060404f0, 0x060000f1,
            0x0e000300, 0x0e000b00, 0x060000f0, 0x0606000b, 0x0604040a, 0xb0080092,
            0xbe8a03ff, 0x14500000, 0xbe8b0380, 0xbe8903ff, 0x00c00000, 0xf09c0108,
            0x00400202, 0x7e060280,
        ],
    },
    // PS_BlackOverlay_BorderTransparentBlack_WithMask_53fd901f (48753c13)
    Code {
        len: 448,
        fnv: 0x06b9_8b8b_3e29_bc83,
        from: 0,
        to: 0x100,
        every_host: true,
        words: &[
            0xbf800000, 0xbf800000, 0xbf800000, 0xbf800000, 0xbf800000, 0xbfa00003,
            0xbe880309, 0xbe890380, 0xbefc030a, 0xf40c0304, 0xfa000020, 0xf40c0004,
            0xfa000040, 0xf4080604, 0xfa000000, 0xf4080504, 0xfa000060, 0xf4080704,
            0xfa000080, 0xc8080000, 0xc8000100, 0xbe8a03ff, 0x18500000, 0xbe8b0380,
            0xc8090001, 0xc8010101, 0xbf8cc07f, 0xf424020e, 0xfa000000, 0xf424060c,
            0xfa000048, 0xbf8cc07f, 0xd5070005, 0x00003218, 0x0e020aff, 0x3fe38e39,
            0x1e0202f2, 0x7e025501, 0x060404f1, 0x0e040302, 0x060404f0, 0x060000f1,
            0x0e000300, 0x0e000b00, 0x060000f0, 0x06060408, 0x060c0009, 0xb00801b6,
            0xbe8903ff, 0x00c00000, 0xf09c010a, 0x00430303, 0x00000006, 0xf424030a,
            0xfa000000, 0xbf8cc07f, 0x060e000d, 0x0608040c, 0xf09c010a, 0x00400004,
            0x00000007, 0xbf8c3f70, 0x0e040700, 0x7e060280,
        ],
    },
    // PS_Overlay_Clamp_WithMask_53fd901f (0fe2a2b5)
    Code {
        len: 448,
        fnv: 0x0450_86e4_1b2c_f679,
        from: 0,
        to: 0xf8,
        every_host: true,
        words: &[
            0xbf800000, 0xbf800000, 0xbf800000, 0xbf800000, 0xbf800000, 0xbfa00003,
            0xbe880309, 0xbe890380, 0xbefc030a, 0xf40c0304, 0xfa000020, 0xf40c0004,
            0xfa000040, 0xf4080604, 0xfa000000, 0xf4080504, 0xfa000060, 0xf4080704,
            0xfa000080, 0xc8080000, 0xc8000100, 0xbe8a03ff, 0x14500000, 0xbe8b0380,
            0xc8090001, 0xc8010101, 0xbf8cc07f, 0xf424020e, 0xfa000000, 0xf424060c,
            0xfa000048, 0xbf8cc07f, 0xd5070005, 0x00003218, 0x0e020aff, 0x3fe38e39,
            0x1e0202f2, 0x7e025501, 0x060404f1, 0x0e040302, 0x060404f0, 0x060000f1,
            0x0e000300, 0x0e000b00, 0x060000f0, 0x06060408, 0x060c0009, 0xb0080092,
            0xbe8903ff, 0x00c00000, 0xf09c010a, 0x00430403, 0x00000006, 0xf424030a,
            0xfa000000, 0xbf8cc07f, 0x0606000d, 0x0604040c, 0xf09c0f08, 0x00400002,
            0xbf8c3f70, 0x0e0e0903,
        ],
    },
    // PS_GaussianSeparableHorizontalWithMask_c7c1a839 (a8c15d25)
    Code {
        len: 832,
        fnv: 0x8ef3_16e9_ad1b_1c54,
        from: 0,
        to: 0x260,
        every_host: true,
        words: &[
            0xbf800000, 0xbfa00003, 0xbe820309, 0xbe890380, 0xbefc0302, 0xf40c0504,
            0xfa000040, 0xf40c0304, 0xfa0000a0, 0xf4080104, 0xfa0000c0, 0xc83c0000,
            0xc8400100, 0xb01c0092, 0xbe9d03ff, 0x00c00000, 0xbe9e03ff, 0x14500000,
            0xc83d0001, 0xc8410101, 0xbe9f0380, 0xbf8cc07f, 0xf4280002, 0xfa000080,
            0xf4240282, 0xfa000090, 0xbf8cc07f, 0x7e0a5403, 0x0e0a0a02, 0x0e0a0aff,
            0x3f100000, 0x200a0af2, 0xd54b0000, 0x03c20af1, 0xd54b0001, 0x04021f05,
            0x56002105, 0xd54b0003, 0x002a0202, 0xd54b0002, 0x002e0003, 0xd4050002,
            0x00010001, 0xf09c070a, 0x00e50303, 0x00000002, 0x87ea027e, 0xbf870008,
            0xbf8c3f70, 0x0e0408ff, 0x3f372474, 0x560406ff, 0x3e59999a, 0x56040aff,
            0x3d93a92a, 0x7e060302, 0xf4200042, 0xfa000014, 0xbf8c3f70, 0xd5108001,
            0x00020703, 0xd5048003, 0x000206f2, 0xd405006a, 0x00010000, 0xbe98047e,
            0x02020701, 0xbf8cc07f, 0xd5078001, 0x00000301, 0x7c2802ff, 0x38d1b717,
            0xbf880007, 0xb0280092, 0xbea9031d, 0xbeaa0ba8, 0xbeab0380, 0xf09c0708,
            0x0143010f, 0xbf8c3f70, 0x8afe7e18, 0xbf880049, 0xf4080504, 0xfa000020,
            0xf4280002, 0xfa000000, 0x0e0202f0, 0xbf8cc07f, 0xd5030003, 0x000006ff,
            0xc0400000, 0xbe82047e, 0x0e020701, 0x7e021101, 0x4a060281, 0xe0302000,
            0x80050101, 0xe0302000, 0x80050403, 0x7e060280, 0x7e260303, 0x7e0c0303,
            0xbf8c3f70, 0x7d220901, 0xbf88002f, 0xf4200042, 0xfa000078, 0xf4080104,
            0xfa000000, 0x7e060280, 0xbe94047e, 0xbe96047e, 0xbe8a031e, 0xbe8b0380,
            0x7e260303, 0x7e0c0303, 0xbf8cc07f, 0x7e1c0201, 0xbf820001, 0x87fe1608,
            0xe0302000, 0x80010801, 0xe0302004, 0x80011101, 0xb0080092, 0xbe8903ff,
            0x00c00000, 0x4a020281, 0xbf8c3f71, 0xd54b0009, 0x043c0108, 0xd54b000b,
            0x443e1000, 0xf090070a, 0x00430809, 0x00000e10, 0xf090070a, 0x00430b0b,
            0x00000e10, 0x7e000000, 0xbe88047e, 0xbf8c3f70, 0x0610110b, 0x0604130c,
            0x0614150d, 0x560c2308, 0x56262302, 0x5606230a, 0x7da40901, 0xbf800000,
            0x8a967e16, 0xbf85ffdf,
        ],
    },
    // PS_GaussianSeparableVerticalWithMask_c7c1a839 (467e87cc)
    Code {
        len: 832,
        fnv: 0x8dcb_da3b_f141_feb8,
        from: 0,
        to: 0x260,
        every_host: true,
        words: &[
            0xbf800000, 0xbfa00003, 0xbe820309, 0xbe890380, 0xbefc0302, 0xf40c0504,
            0xfa000040, 0xf40c0304, 0xfa0000a0, 0xf4080104, 0xfa0000c0, 0xc83c0000,
            0xc8480100, 0xb01c0092, 0xbe9d03ff, 0x00c00000, 0xbe9e03ff, 0x14500000,
            0xc83d0001, 0xc8490101, 0xbe9f0380, 0xbf8cc07f, 0xf4280002, 0xfa000080,
            0xf4240282, 0xfa000090, 0xbf8cc07f, 0x7e0a5403, 0x0e0a0a02, 0x0e0a0aff,
            0x3f100000, 0x200a0af2, 0xd54b0000, 0x03c20af1, 0xd54b0001, 0x04021f05,
            0x56002505, 0xd54b0003, 0x002a0202, 0xd54b0004, 0x002e0003, 0xd4050002,
            0x00010001, 0xf09c0708, 0x00e50303, 0x87ea027e, 0xbf870008, 0xbf8c3f70,
            0x0e0408ff, 0x3f372474, 0x560406ff, 0x3e59999a, 0x56040aff, 0x3d93a92a,
            0x7e060302, 0xf4200042, 0xfa000014, 0xbf8c3f70, 0xd5108001, 0x00020703,
            0xd5048003, 0x000206f2, 0xd405006a, 0x00010000, 0xbe98047e, 0x02020701,
            0xbf8cc07f, 0xd5078001, 0x00000301, 0x7c2802ff, 0x38d1b717, 0xbf880008,
            0xb0280092, 0xbea9031d, 0xbeaa0ba8, 0xbeab0380, 0xf09c070a, 0x0143010f,
            0x00000012, 0xbf8c3f70, 0x8afe7e18, 0xbf880049, 0xf4080504, 0xfa000020,
            0xf4280002, 0xfa000004, 0x0e0202f0, 0xbf8cc07f, 0xd5030003, 0x000004ff,
            0xc0400000, 0xbe82047e, 0x0e020701, 0x7e021101, 0x4a060281, 0xe0302000,
            0x80050101, 0xe0302000, 0x80050403, 0x7e060280, 0x7e0e0303, 0x7e0c0303,
            0xbf8c3f70, 0x7d220901, 0xbf88002f, 0xf4200042, 0xfa000078, 0xf4080104,
            0xfa000000, 0x7e060280, 0xbe94047e, 0xbe96047e, 0xbe8a031e, 0xbe8b0380,
            0x7e0e0303, 0x7e0c0303, 0xbf8cc07f, 0x7e040201, 0xbf820001, 0x87fe1608,
            0xe0302000, 0x80010801, 0xe0302004, 0x80011101, 0xb0080092, 0xbe8903ff,
            0x00c00000, 0x4a020281, 0xbf8c3f71, 0xd54b0009, 0x04480108, 0xd54b000d,
            0x444a1000, 0xf090070a, 0x0043080f, 0x00000209, 0xf090070a, 0x00430b0f,
            0x0000020d, 0x7e000000, 0xbe88047e, 0xbf8c3f70, 0x0610110b, 0x061c130c,
            0x0614150d, 0x560c2308, 0x560e230e, 0x5606230a, 0x7da40901, 0xbf800000,
            0x8a967e16, 0xbf85ffdf,
        ],
    },
    // PS_PostFXFootage_LinearDodge_TexSingleRGBA_24ae57cf (46cb8297)
    // Skip first 31 tape-edge noise columns only when stretched wide (s16 > 1.0).
    Code {
        len: 1280,
        fnv: 0x00d9_bd1b_6429_60bf,
        from: 0,
        to: 0x88,
        every_host: true,
        words: &[
            0xbf800000, 0xbfa00003, 0xbea8047e, 0xbefe0a7e, 0xbe880309, 0xbe890380,
            0xbe82030b, 0xf4080704, 0xfa0000a0, 0xf40c0504, 0xfa000040, 0xbe8b0380,
            0xbefc0302, 0xc8100000, 0xc81c0100, 0xc8200200, 0xc82c0300, 0xc8110001,
            0xc81d0101, 0xc8210201, 0xc82d0301, 0xbf8cc07f, 0xf42c030e, 0xfa000050,
            0xf428080e, 0xfa000190, 0xbf8cc07f, 0xd54b0004, 0x004a0810, 0xd54b8000,
            0x03ddec10, 0x0e0000ff, 0x3c780000, 0x20080900,
        ],
    },
    // CS_UIOverlayAlphaCompensation_a4006c24 (47631473)
    // Preserve overlay alpha directly in opening credits (no log/mul/exp darkening halo).
    Code {
        len: 256,
        fnv: 0xfd98_614a_5020_d51d,
        from: 0x4c,
        to: 0x58,
        every_host: true,
        words: &[0xbf800000, 0xbf800000, 0xbf800000],
    },
];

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
pub(crate) fn apply(c: &Container, native: &mut NativeProgram) -> bool {
    super::hash(c) == PROGRAM && native.stage == HwStage::Ps && put_in(native)
}

/// Whether container `hash` is `PS_LensDistortion` (`9932994fa054f8b4`).
#[inline]
pub(crate) fn has_wide_lens(hash: u64) -> bool {
    hash == PROGRAM
}

/// Scoped cache-key gate covering `PS_LensDistortion` (`9932994fa054f8b4`) and all 13
/// [`UW_RULES`] shaders without invalidating unrelated shaders.
#[inline]
pub(crate) fn matches_scoped(hash: u64, program: Option<&NativeProgram>) -> bool {
    if has_wide_lens(hash) {
        return true;
    }
    program.is_some_and(|p| {
        let (len, fnv) = (p.code.len(), super::code_key(&p.code));
        UW_RULES.iter().any(|r| r.len == len && r.fnv == fnv)
    })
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

    #[test]
    fn uw_rules_are_13_unique_valid_gfx10_patches_excluding_lens_distortion() {
        assert_eq!(UW_RULES.len(), 13);
        let mut seen = std::collections::HashSet::new();
        for r in UW_RULES {
            assert_ne!(
                r.fnv, 0x034d_950b_8851_e23d,
                "must not double-patch PS_LensDistortion handled by lens::apply"
            );
            assert!(seen.insert((r.len, r.fnv, r.from)), "duplicate UW rule {:#018x}", r.fnv);
            assert!(r.every_host && r.from < r.to && r.to <= r.len);
            assert_eq!(r.from % 4, 0);
            assert_eq!(r.to % 4, 0);
            assert_eq!(r.words.len() * 4, r.to - r.from, "{:#018x}", r.fnv);
            let mut bytes: Vec<u8> = std::iter::repeat(0xBF80_0000u32.to_le_bytes())
                .take(r.len / 4)
                .flatten()
                .collect();
            bytes[r.len - 4..].copy_from_slice(&0xBF81_0000u32.to_le_bytes());
            for (at, &w) in (r.from..r.to).step_by(4).zip(r.words) {
                bytes[at..at + 4].copy_from_slice(&w.to_le_bytes());
            }
            crate::gfx10::decode(&bytes)
                .unwrap_or_else(|e| panic!("UW rule {:#018x} decode failed: {e}", r.fnv));
        }
        assert!(matches_scoped(PROGRAM, None));
        assert!(!matches_scoped(PROGRAM ^ 1, None));
    }
}
