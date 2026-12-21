//! Stationary lighting dropout diffuse-history guard (`67-moist-larp` `0b06b117`,
//! `GPL-3.0-or-later`). Reuses 7/8 of mature reprojected diffuse history for a single-frame
//! sharp dip on `0x34fb_51b8_a031_2e82` without altering stored sample age.

use super::bitcode::pred;
use super::by_hash::{Splice, Step};
use crate::ir::Reg;

/// Splice definition for the game's diffuse lighting history pass (`0x34fb_51b8_a031_2e82`).
pub(super) const DIFFUSE_GUARD: Splice = Splice {
    hash: 0x34fb_51b8_a031_2e82,
    after: 0x1164,
    steps: &[
        /* 0 */ Step::F32 { at: 0x4bc, reg: Reg::S(2) },
        /* 1 */ Step::F32 { at: 0x4bc, reg: Reg::V(7) },
        /* 2 */ Step::FMul(0, 1), // motion in UV, x
        /* 3 */ Step::F32 { at: 0x4c4, reg: Reg::S(3) },
        /* 4 */ Step::F32 { at: 0x4c4, reg: Reg::V(8) },
        /* 5 */ Step::FMul(3, 4), // motion in UV, y
        /* 6 */ Step::F32 { at: 0x4cc, reg: Reg::S(52) },
        /* 7 */ Step::F32 { at: 0x4d4, reg: Reg::S(53) },
        /* 8 */ Step::FMul(2, 6), // in pixels, x
        /* 9 */ Step::FMul(5, 7), // in pixels, y
        /* 10 */ Step::FMul(8, 8),
        /* 11 */ Step::FMul(9, 9),
        /* 12 */ Step::FAdd(10, 11),
        /* 13 */ Step::F32Const(0x3d80_0000), // 0.0625 = 0.25 px squared
        /* 14 */ Step::Cmp(pred::OLT, 12, 13), // still
        /* 15 */ Step::F32 { at: 0xd58, reg: Reg::V(43) },
        /* 16 */ Step::F32 { at: 0x109c, reg: Reg::V(35) },
        /* 17 */ Step::F32Const(0x3f60_0000), // 0.875
        /* 18 */ Step::Cmp(pred::OGE, 15, 17), // coverage
        /* 19 */ Step::Cmp(pred::OGE, 16, 17), // geometry quality
        /* 20 */ Step::And(18, 19),
        /* 21 */ Step::And(20, 14), // the same, still surface
        /* 22 */ Step::I32 { at: 0x110c, reg: Reg::V(37) },
        /* 23 */ Step::I32 { at: 0x1128, reg: Reg::V(36) },
        /* 24 */ Step::I32 { at: 0x1128, reg: Reg::V(27) },
        /* 25 */ Step::I32Const(6),
        /* 26 */ Step::I32Const(3),
        /* 27 */ Step::I32Const(4),
        /* 28 */ Step::Cmp(pred::SGE, 22, 25), // mature
        /* 29 */ Step::Cmp(pred::SLE, 23, 26), // short now
        /* 30 */ Step::Cmp(pred::SGE, 24, 27), // allowed
        /* 31 */ Step::And(28, 29),
        /* 32 */ Step::And(30, 31),
        /* 33 */ Step::And(21, 32), // valid
        /* 34 */ Step::F32 { at: 0x1118, reg: Reg::V(41) },
        /* 35 */ Step::F32 { at: 0x1124, reg: Reg::V(43) },
        /* 36 */ Step::F32 { at: 0x1134, reg: Reg::V(42) },
        /* 37 */ Step::FAdd(36, 35),
        /* 38 */ Step::FAdd(37, 34), // history's exposed sum
        /* 39 */ Step::F32 { at: 0x1144, reg: Reg::V(22) },
        /* 40 */ Step::F32 { at: 0x1154, reg: Reg::V(21) },
        /* 41 */ Step::F32 { at: 0x1160, reg: Reg::V(20) },
        /* 42 */ Step::FAdd(41, 40),
        /* 43 */ Step::FAdd(42, 39), // this frame's sum
        /* 44 */ Step::F32Const(0x3fc0_0000), // 1.5: new < 2/3 old
        /* 45 */ Step::FMul(43, 44),
        /* 46 */ Step::Cmp(pred::OLT, 45, 38), // a drop
        /* 47 */ Step::F32Const(0),
        /* 48 */ Step::Cmp(pred::OGE, 43, 47), // nonnegative
        /* 49 */ Step::F32Const(0x4040_0000), // 3.0
        /* 50 */ Step::Cmp(pred::OLT, 38, 49), // in range
        /* 51 */ Step::And(50, 48),
        /* 52 */ Step::And(51, 46), // a dip
        /* 53 */ Step::And(33, 52),
        /* 54 */ Step::F32 { at: 0x1174, reg: Reg::V(34) }, // the weight 0x1164 made
        /* 55 */ Step::Select(53, 17, 54),
    ],
    uses: &[(0x1174, Reg::V(34)), (0x1184, Reg::V(34)), (0x1194, Reg::V(34))],
};

/// Canonical fingerprint of the splice data for per-program cache keys.
pub(super) const DIGEST_SOURCE: &str = include_str!("diffuse_guard.rs");
