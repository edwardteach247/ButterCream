//! Full alpha-cutout leaf testing inside RT reflection V-buffer walks (`NS3-8.3`, after
//! `119-tempo` `444cd6f`, `0` new env flags, `0` `.hlsl`/`.dxil`/`dxc.exe`).
//!
//! Six `CS_RaytraceVBuffer_*` programs (12 AnyHit walks total) gate alpha-texture sampling on
//! two limits, falling back to solid triangle cards once either trips:
//! 1. Leaf-hit count compare (`v_cmpx_lt_u32 limit, v19/v22`) — rewritten to
//!    `v_cmpx_ne_u32 0, v19/v22` so tiers that disable alpha testing (`limit == 0`) keep it off
//!    while enabled tiers test every leaf hit.
//! 2. Instance-ID bit 23 (~48 m near-camera flag) — replaced with `s_nop 0`.
//!
//! ## Compatibility with `emit/sites` and `emit/bvh_lift.rs`
//! `NativeProgram::patched_code()` runs `by_hash::replace_code()` before `spill::build()` and
//! `sites::substituted()` / `bvh_lift::discover_sites()`, so both `sites::plan` and automatic
//! BVH4 lifting replay the patched AnyHit body words verbatim. Every one of the 24 offsets sits
//! strictly inside `body.c < offset < body.j` and avoids all `body.loads` (`Field::InstanceId`),
//! `own_lanes`, `body.decision`, `output` registers, `image_bvh*`, and `ds_*` ops.
//!
//! ## Lane E Wiring (`emit/by_hash.rs`)
//! - Declare:
//!   ```rust
//!   #[path = "by_hash/reflected_leaves.rs"]
//!   pub(crate) mod reflected_leaves;
//!   ```
//! - Chain `reflected_leaves::RULES` inside `code_rules_for`.
//! - Optional Stage 0 call inside `replace_code`: `reflected_leaves::note_hit(rule.fnv);`
//! - Add `"emit/by_hash/reflected_leaves.rs"` to `build.rs::SCOPED_SOURCES` and its tag-47 gate
//!   in `emit/by_hash.rs::scoped_gates_eval` (`reflected_leaves::matches_program`).
//! - Coordinator check: verify `sites::substituted` + `LARP_AUTO_BVH_LIFT=all` parity and run
//!   `shader_ab ~b` + `sx2k` visual check over foliage-in-water reflections.

use std::sync::Once;
use std::sync::atomic::{AtomicU64, Ordering};

use super::Code;

const ANY_COUNT_V19: &[u32] = &[
    0x7DAA_2680, // v_cmpx_ne_u32 exec_lo, 0, v19
];
const ANY_COUNT_V22: &[u32] = &[
    0x7DAA_2C80, // v_cmpx_ne_u32 exec_lo, 0, v22
];
const ANY_INSTANCE: &[u32] = &[
    0xBF80_0000, // s_nop 0 (removes bit-23 ~48 m cut)
];

const T_6D7F: Code = Code { len: 57_152, fnv: 0x819b_5549_368a_f520, from: 0, to: 0, every_host: true, words: ANY_INSTANCE };
const T_41D9: Code = Code { len: 30_464, fnv: 0xc46a_e4d2_728f_03c6, from: 0, to: 0, every_host: true, words: ANY_INSTANCE };
const T_08E5: Code = Code { len: 34_048, fnv: 0x1e77_5929_6a0c_3ea4, from: 0, to: 0, every_host: true, words: ANY_INSTANCE };
const T_0FA0: Code = Code { len: 34_240, fnv: 0xb45b_79d0_6f09_7bca, from: 0, to: 0, every_host: true, words: ANY_INSTANCE };
const T_381E: Code = Code { len: 65_472, fnv: 0xb1ff_1c27_7dc8_54c6, from: 0, to: 0, every_host: true, words: ANY_INSTANCE };
const T_8E5D: Code = Code { len: 65_216, fnv: 0x4c04_45ee_d773_4714, from: 0, to: 0, every_host: true, words: ANY_INSTANCE };

/// All 24 x 4-byte patches across the 6 RT reflection V-buffer shaders (12 AnyHit walks).
pub(crate) const RULES: &[Code] = &[
    // 6d7fe7745ab9c6d8 (sites 0, 1, 4)
    Code { from: 0x1398, to: 0x139c, words: ANY_COUNT_V19, ..T_6D7F },
    Code { from: 0x13cc, to: 0x13d0, ..T_6D7F },
    Code { from: 0x2e58, to: 0x2e5c, words: ANY_COUNT_V19, ..T_6D7F },
    Code { from: 0x2e8c, to: 0x2e90, ..T_6D7F },
    Code { from: 0x6aa8, to: 0x6aac, words: ANY_COUNT_V19, ..T_6D7F },
    Code { from: 0x6adc, to: 0x6ae0, ..T_6D7F },
    // 41d9434155880e8a (site 0)
    Code { from: 0x1468, to: 0x146c, words: ANY_COUNT_V22, ..T_41D9 },
    Code { from: 0x149c, to: 0x14a0, ..T_41D9 },
    // 08e50a381bf0a55d (site 0)
    Code { from: 0x15e8, to: 0x15ec, words: ANY_COUNT_V22, ..T_08E5 },
    Code { from: 0x1620, to: 0x1624, ..T_08E5 },
    // 0fa0a1fcb90a8d21 (site 0)
    Code { from: 0x16c0, to: 0x16c4, words: ANY_COUNT_V22, ..T_0FA0 },
    Code { from: 0x16f8, to: 0x16fc, ..T_0FA0 },
    // 381ef16494cc782d (sites 0, 2, 3)
    Code { from: 0x15c0, to: 0x15c4, words: ANY_COUNT_V19, ..T_381E },
    Code { from: 0x15f8, to: 0x15fc, ..T_381E },
    Code { from: 0x4bd0, to: 0x4bd4, words: ANY_COUNT_V19, ..T_381E },
    Code { from: 0x4c08, to: 0x4c0c, ..T_381E },
    Code { from: 0x6228, to: 0x622c, words: ANY_COUNT_V19, ..T_381E },
    Code { from: 0x6260, to: 0x6264, ..T_381E },
    // 8e5d070d8d4793ea (sites 0, 2, 3)
    Code { from: 0x14d8, to: 0x14dc, words: ANY_COUNT_V19, ..T_8E5D },
    Code { from: 0x1510, to: 0x1514, ..T_8E5D },
    Code { from: 0x4ad8, to: 0x4adc, words: ANY_COUNT_V19, ..T_8E5D },
    Code { from: 0x4b10, to: 0x4b14, ..T_8E5D },
    Code { from: 0x6130, to: 0x6134, words: ANY_COUNT_V19, ..T_8E5D },
    Code { from: 0x6168, to: 0x616c, ..T_8E5D },
];

static APPLIED: AtomicU64 = AtomicU64::new(0);
static LOGGED: Once = Once::new();

/// True when `(len, fnv)` matches one of the 6 RT reflection V-buffer shaders.
#[inline]
pub(crate) fn matches_key(len: usize, fnv: u64) -> bool {
    matches!(
        (len, fnv),
        (57_152, 0x819b_5549_368a_f520)
            | (30_464, 0xc46a_e4d2_728f_03c6)
            | (34_048, 0x1e77_5929_6a0c_3ea4)
            | (34_240, 0xb45b_79d0_6f09_7bca)
            | (65_472, 0xb1ff_1c27_7dc8_54c6)
            | (65_216, 0x4c04_45ee_d773_4714)
    )
}

/// True when `program` matches one of the 6 patched RT reflection V-buffer shaders.
#[inline]
#[allow(dead_code)]
pub(crate) fn matches_program(program: Option<&crate::NativeProgram>) -> bool {
    program.is_some_and(|p| matches_key(p.code.len(), super::code_key(&p.code)))
}

/// Stage 0 activation counter.
#[allow(dead_code)]
pub(crate) fn applied_count() -> u64 {
    APPLIED.load(Ordering::Relaxed)
}

/// Notes one matched rule application during `replace_code`.
pub(crate) fn note_hit(fnv: u64) {
    if matches!(
        fnv,
        0x819b_5549_368a_f520
            | 0xc46a_e4d2_728f_03c6
            | 0x1e77_5929_6a0c_3ea4
            | 0xb45b_79d0_6f09_7bca
            | 0xb1ff_1c27_7dc8_54c6
            | 0x4c04_45ee_d773_4714
    ) {
        let hits = APPLIED.fetch_add(1, Ordering::Relaxed) + 1;
        LOGGED.call_once(|| {
            eprintln!("larp-shader: stage0 reflected_leaves hits={hits} first_fnv={fnv:#018x}");
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflected_leaves_have_twelve_disjoint_pairs_decoding_cleanly() {
        assert_eq!(RULES.len(), 24);
        assert!(matches_key(57_152, 0x819b_5549_368a_f520));
        assert!(matches_key(65_216, 0x4c04_45ee_d773_4714));
        assert!(!matches_key(57_152, 0x4c04_45ee_d773_4714));

        for walk in RULES.chunks_exact(2) {
            assert_eq!(walk[0].len, walk[1].len);
            assert_eq!(walk[0].fnv, walk[1].fnv);
            assert!(walk[0].every_host && walk[1].every_host);
            assert_eq!(walk[0].to - walk[0].from, 4);
            assert_eq!(walk[1].to - walk[1].from, 4);
            assert_eq!(walk[0].words.len(), 1);
            assert_eq!(walk[1].words.len(), 1);
            assert!(walk[1].from > walk[0].from && walk[1].from - walk[0].from < 0x40);
            assert!(walk[1].to <= walk[1].len);

            let bytes: Vec<u8> = [walk[0].words[0], walk[1].words[0], 0xBF81_0000]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect();
            let insts = crate::gfx10::decode(&bytes).expect("walk patch pair decodes cleanly");
            assert_eq!(insts.len(), 3);
            assert_eq!(insts[0].name(), Some("v_cmpx_ne_u32"));
            assert!(matches!(insts[0].words[0], 0x7DAA_2680 | 0x7DAA_2C80));
            assert_eq!(insts[1].name(), Some("s_nop"));
            assert_eq!(insts[1].words[0], 0xBF80_0000);
            assert_eq!(insts[2].name(), Some("s_endpgm"));
        }

        for pair in RULES.windows(2) {
            assert!(pair[0].fnv != pair[1].fnv || pair[0].to <= pair[1].from);
        }

        // Verify all 24 offsets sit strictly inside each shader's AnyHit `body.c < off < body.j`
        // and never touch `Field::InstanceId` load offsets or `own_lanes` from `emit/sites/table/*.rs`
        // (`sites::TABLE` is private to `emit/sites.rs`).
        const ANYHIT_BODIES: &[(u64, usize, usize, &[usize])] = &[
            (T_6D7F.fnv, 0x11bc, 0x1a8c, &[0x12f4, 0x13b0, 0x1768]),
            (T_6D7F.fnv, 0x2b54, 0x355c, &[0x2c84, 0x2dd4, 0x2e70, 0x3228]),
            (T_6D7F.fnv, 0x68cc, 0x71ac, &[0x6a3c, 0x6ac0, 0x6e78]),
            (
                T_41D9.fnv,
                0x1164,
                0x1b9c,
                &[0x1294, 0x13e4, 0x1480, 0x1620, 0x1838, 0x186c, 0x1870, 0x188c, 0x18a8, 0x18ac],
            ),
            (T_08E5.fnv, 0x12d8, 0x1d14, &[0x1410, 0x1564, 0x1608, 0x19c0, 0x19f8]),
            (T_0FA0.fnv, 0x13b0, 0x1dec, &[0x14e8, 0x163c, 0x16e0, 0x1a98, 0x1ad0]),
            (T_381E.fnv, 0x13d8, 0x1cc4, &[0x1514, 0x15d8, 0x19a0]),
            (T_381E.fnv, 0x48c0, 0x52d4, &[0x49f8, 0x4b50, 0x4bf0, 0x4fa8]),
            (T_381E.fnv, 0x6048, 0x692c, &[0x61c0, 0x6240, 0x6600]),
            (T_8E5D.fnv, 0x12f0, 0x1bdc, &[0x142c, 0x14f0, 0x18b8]),
            (T_8E5D.fnv, 0x47c8, 0x51dc, &[0x4900, 0x4a54, 0x4af8, 0x4eb0]),
            (T_8E5D.fnv, 0x5f50, 0x6834, &[0x60c4, 0x6148, 0x6508]),
        ];
        for (walk, &(_, body_c, body_j, protected)) in RULES.chunks_exact(2).zip(ANYHIT_BODIES) {
            for r in walk {
                assert!(
                    body_c < r.from && r.to <= body_j,
                    "fnv={:#018x} patch {:#x}..{:#x} outside body {:#x}..{:#x}",
                    r.fnv,
                    r.from,
                    r.to,
                    body_c,
                    body_j
                );
                assert!(
                    !protected.iter().any(|&o| r.from <= o && o < r.to),
                    "fnv={:#018x} patch {:#x} collides with protected offset",
                    r.fnv,
                    r.from
                );
            }
        }

        let before = applied_count();
        note_hit(T_6D7F.fnv);
        assert_eq!(applied_count(), before + 1);
    }
}
