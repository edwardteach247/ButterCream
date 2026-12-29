//! Deterministic R2 screen-probe sequence ordering (`NS3-8.3`, after `119-tempo` `3581546`,
//! `0` extra instructions, `0` new env flags, `0` `.hlsl`/`.dxil`/`dxc.exe`).
//!
//! Each frame a GI screen probe picks a pixel inside its 32x32 tile from the R2 sequence,
//! indexed by the low bits of a hash of `(tile.xy, probe_slot, frame)`. Hashing the frame
//! randomizes temporal order so the 16-frame history leaves pulsing waves on walls and neon
//! signs (`50-80%` lower temporal wave once ordered). These 12 word-exact RDNA2 patches drop
//! the frame from the spatial hash and add `frame & 15` to the hash output so every probe
//! walks 16 even R2 places in order across the 16-frame history window.
//!
//! Offset-disjoint from `by_hash/gi_ultra_probes.rs` (checked by unit test).
//!
//! ## Lane E Wiring (`emit/by_hash.rs`)
//! - Declare:
//!   ```rust
//!   #[path = "by_hash/probe_places.rs"]
//!   pub(crate) mod probe_places;
//!   ```
//! - Chain `probe_places::RULES` inside `code_rules_for`.
//! - Optional Stage 0 call inside `replace_code`: `probe_places::note_hit(rule.fnv);`
//! - Add `"emit/by_hash/probe_places.rs"` to `build.rs::SCOPED_SOURCES` and its tag-47 gate
//!   in `emit/by_hash.rs::scoped_gates_eval` (`probe_places::matches_program`).

use std::sync::Once;
use std::sync::atomic::{AtomicU64, Ordering};

use super::Code;

/// `CS_ScreenProbes_ActivateProbes` (`b538852f58c99307`).
pub(crate) const ACTIVATE_PROBES_LEN: usize = 488_960;
pub(crate) const ACTIVATE_PROBES_FNV: u64 = 0xcd23_0f7c_c5d9_725e;

/// `CS_ScreenProbes_ActivateRays` (`39f0e9aeb156a61c`).
pub(crate) const ACTIVATE_RAYS_LEN: usize = 333_760;
pub(crate) const ACTIVATE_RAYS_FNV: u64 = 0x8631_d364_a1b0_2e46;

const ACTIVATE_PROBES: Code = Code {
    len: ACTIVATE_PROBES_LEN,
    fnv: ACTIVATE_PROBES_FNV,
    from: 0,
    to: 0,
    every_host: true,
    words: &[],
};

const ACTIVATE_RAYS: Code = Code {
    len: ACTIVATE_RAYS_LEN,
    fnv: ACTIVATE_RAYS_FNV,
    from: 0,
    to: 0,
    every_host: true,
    words: &[],
};

pub(crate) const RULES: &[Code] = &[
    // b538852f58c99307: tile's first probe (and neighbours from 0x6c0).
    // s1 / s34 are the hash multiplier; s45 carries `frame & 15`.
    Code {
        from: 0x00f0,
        to: 0x00f4,
        words: &[0x872D_8F02], // s_and_b32 s45, s2, 15 (was frame * s1)
        ..ACTIVATE_PROBES
    },
    Code {
        from: 0x0188,
        to: 0x018c,
        words: &[0xBF80_0000], // s_nop (was hash addition to s45)
        ..ACTIVATE_PROBES
    },
    Code {
        from: 0x01d0,
        to: 0x01d8,
        words: &[0xD569_0006, 0x0000_0304], // v_mul_lo_u32 v6, v4, s1 (was by s45)
        ..ACTIVATE_PROBES
    },
    Code {
        from: 0x0220,
        to: 0x0224,
        words: &[0x3A0C_0D0F], // v_xor_b32 v6, v15, v6 (dropped s45 add)
        ..ACTIVATE_PROBES
    },
    Code {
        from: 0x024c,
        to: 0x0254,
        words: &[0xD76D_0006, 0x00B6_1306], // v_add3_u32 v6, v6, v9, s45
        ..ACTIVATE_PROBES
    },
    Code {
        from: 0x0704,
        to: 0x070c,
        words: &[0xD569_0013, 0x0000_4510], // v_mul_lo_u32 v19, v16, s34 (was by s45)
        ..ACTIVATE_PROBES
    },
    Code {
        from: 0x0750,
        to: 0x0770,
        words: &[
            0x3A26_26F9, 0x0605_0613, // v_xor_b32 v19, v19, v19 >> 16
            0xD569_0010, 0x0002_2710, // v_mul_lo_u32 v16, v16, v19
            0x3A24_24F9, 0x0605_0612, // v_xor_b32 v18, v18, v18 >> 16
            0xD76D_0010, 0x00B6_2112, // v_add3_u32 v16, v18, v16, s45
        ],
        ..ACTIVATE_PROBES
    },
    // 39f0e9aeb156a61c: additional probes activated per tile.
    // s13 is the hash multiplier; s67 carries `frame & 15`.
    Code {
        from: 0x0fd4,
        to: 0x0fdc,
        words: &[
            0x8743_8F07, // s_and_b32 s67, s7, 15 (was frame * s8)
            0xBF80_0000, // s_nop (was hash addition to s67)
        ],
        ..ACTIVATE_RAYS
    },
    Code {
        from: 0x10a0,
        to: 0x10a4,
        words: &[0x930F_0D45], // s_mul_i32 s15, s69, s13 (was by s67)
        ..ACTIVATE_RAYS
    },
    Code {
        from: 0x10dc,
        to: 0x10e0,
        words: &[0x895F_460E], // s_xor_b32 s95, s14, s70 (dropped s67 add)
        ..ACTIVATE_RAYS
    },
    Code {
        from: 0x10e8,
        to: 0x10ec,
        words: &[0x815F_435F], // s_add_i32 s95, s95, s67
        ..ACTIVATE_RAYS
    },
    Code {
        from: 0x2_a138,
        to: 0x2_a13c,
        words: &[0xBF80_0000], // s_nop (was s67 added to s8)
        ..ACTIVATE_RAYS
    },
];

static APPLIED: AtomicU64 = AtomicU64::new(0);
static LOGGED: Once = Once::new();

/// True when `(len, fnv)` matches one of the two GI screen-probe activation shaders.
#[inline]
pub(crate) fn matches_key(len: usize, fnv: u64) -> bool {
    (len == ACTIVATE_PROBES_LEN && fnv == ACTIVATE_PROBES_FNV)
        || (len == ACTIVATE_RAYS_LEN && fnv == ACTIVATE_RAYS_FNV)
}

/// True when `program` matches one of the two patched GI screen-probe shaders.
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
    if matches!(fnv, ACTIVATE_PROBES_FNV | ACTIVATE_RAYS_FNV) {
        let hits = APPLIED.fetch_add(1, Ordering::Relaxed) + 1;
        LOGGED.call_once(|| {
            eprintln!("larp-shader: stage0 probe_places hits={hits} first_fnv={fnv:#018x}");
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_exact(e: &Code) -> Vec<String> {
        assert_eq!(e.words.len() * 4, e.to - e.from, "{:#x}..{:#x}", e.from, e.to);
        let bytes: Vec<u8> = e
            .words
            .iter()
            .chain(&[0xBF81_0000]) // s_endpgm sentinel
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let insts = crate::gfx10::decode(&bytes).expect("patch words must decode cleanly as GFX10");
        insts
            .iter()
            .map(|i| i.name().expect("known GFX10 opcode").to_owned())
            .collect()
    }

    #[test]
    fn probe_places_rules_are_exact_sorted_disjoint_from_gi_ultra_probes() {
        assert_eq!(RULES.len(), 12);
        assert!(matches_key(ACTIVATE_PROBES_LEN, ACTIVATE_PROBES_FNV));
        assert!(matches_key(ACTIVATE_RAYS_LEN, ACTIVATE_RAYS_FNV));
        assert!(!matches_key(ACTIVATE_PROBES_LEN, ACTIVATE_RAYS_FNV));

        for (i, r) in RULES.iter().enumerate() {
            assert!(r.every_host);
            assert!(r.from < r.to && r.to <= r.len);
            assert_eq!(r.from % 4, 0);
            assert_eq!(r.to % 4, 0);
            assert_eq!(r.words.len() * 4, r.to - r.from);
            // Pairwise sorted & non-overlapping within the same shader.
            if let Some(next) = RULES.get(i + 1) {
                assert!(r.fnv != next.fnv || r.to <= next.from);
            }
            // Disjoint from live `by_hash/gi_ultra_probes.rs`.
            for g in super::super::GI_ULTRA_PROBES {
                if (g.len, g.fnv) == (r.len, r.fnv) {
                    assert!(
                        r.to <= g.from || g.to <= r.from,
                        "probe_places {:#x}..{:#x} overlaps gi_ultra_probes {:#x}..{:#x}",
                        r.from,
                        r.to,
                        g.from,
                        g.to
                    );
                }
            }
        }

        let op_at = |from: usize| {
            decode_exact(RULES.iter().find(|e| e.from == from).expect("entry present"))
        };
        assert_eq!(op_at(0x00f0), vec!["s_and_b32", "s_endpgm"]);
        assert_eq!(op_at(0x0188), vec!["s_nop", "s_endpgm"]);
        assert_eq!(op_at(0x01d0), vec!["v_mul_lo_u32", "s_endpgm"]);
        assert_eq!(op_at(0x0220), vec!["v_xor_b32", "s_endpgm"]);
        assert_eq!(op_at(0x024c), vec!["v_add3_u32", "s_endpgm"]);
        assert_eq!(op_at(0x0704), vec!["v_mul_lo_u32", "s_endpgm"]);
        assert_eq!(
            op_at(0x0750),
            vec!["v_xor_b32", "v_mul_lo_u32", "v_xor_b32", "v_add3_u32", "s_endpgm"]
        );
        assert_eq!(op_at(0x0fd4), vec!["s_and_b32", "s_nop", "s_endpgm"]);
        assert_eq!(op_at(0x10a0), vec!["s_mul_i32", "s_endpgm"]);
        assert_eq!(op_at(0x10dc), vec!["s_xor_b32", "s_endpgm"]);
        assert_eq!(op_at(0x10e8), vec!["s_add_i32", "s_endpgm"]);
        assert_eq!(op_at(0x2_a138), vec!["s_nop", "s_endpgm"]);

        let before = applied_count();
        note_hit(ACTIVATE_PROBES_FNV);
        assert_eq!(applied_count(), before + 1);
    }
}
