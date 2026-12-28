//! Two-pixel minimum ray-march offset for lamp contact shadows (`NS3-8.3`, after `119-tempo`
//! `44bab7f`, jump `1.39 -> 0.58`, `0` new env flags, `0` `.hlsl`/`.dxil`/`dxc.exe`).
//!
//! Three lamp shadow-mask compute shaders start their depth-buffer contact-shadow march only
//! `cb[0x104] * (0.5 + 0.5 * noise)` (2-4 mm) off the surface, which is smaller than one pixel on
//! distant walls and at upscaled render resolutions, causing self-shadowing dashes that jump
//! every frame. The patched sequence raises the bias to:
//!
//!   `max(cb[0x104], 4.0 * cb[0x004] * v10 * cb[0x050]) * v43`
//!
//! (`cb[0x004]` = `tan(fov_y / 2)`, `v10` = view distance, `cb[0x050]` = `1 / height`,
//! `4.0` = `2 pixels * 2 * tan(fov_y / 2)`). `s20` and `s21` are dead at all three patch sites.
//!
//! ## Critical Trampoline Design (`48 B > 16 B` window)
//! ButterCream's `by_hash::replace_code()` zips `(rule.from..rule.to).step_by(4)` with
//! `rule.words` (truncating oversized slices) and resizes `code` up to `rule.to` when appending
//! behind the program end. A 20-byte `s_getpc_b64`/`s_add_u32`/`s_addc_u32`/`s_setpc_b64` jump
//! would overflow the 16-byte patch window and clobber `from + 16`, so each shader uses a 4-byte
//! `s_branch` (zero extra SGPRs, displacement `<= 0x2380 B << 0x1FFFC B` limit) padded with 3
//! `s_nop`s jumping to a 52-byte appended stub (`48 B` body + `4 B` return `s_branch` to
//! `from + 16`). Every `Code` entry satisfies `rule.words.len() * 4 == rule.to - rule.from`.
//!
//! ## Lane E Wiring (`emit/by_hash.rs`)
//! - Declare:
//!   ```rust
//!   #[path = "by_hash/contact_shadows.rs"]
//!   pub(crate) mod contact_shadows;
//!   ```
//! - Chain `contact_shadows::RULES` inside `code_rules_for`.
//! - Optional Stage 0 call inside `replace_code`: `contact_shadows::note_hit(rule.fnv);`
//! - Add `"emit/by_hash/contact_shadows.rs"` to `build.rs::SCOPED_SOURCES` and its tag-47 gate
//!   in `emit/by_hash.rs::scoped_gates_eval` (`contact_shadows::matches_program`).

use std::sync::Once;
use std::sync::atomic::{AtomicU64, Ordering};

use super::Code;

const S_NOP: u32 = 0xBF80_0000;

/// Exact 4-byte `SOPP` `s_branch` encoding from byte offset `at` to `to`, bounds-checked at
/// compile time against the signed 16-bit dword displacement limit.
const fn s_branch(at: usize, to: usize) -> u32 {
    let diff = to as i64 - at as i64 - 4;
    assert!(diff % 4 == 0, "s_branch offset must be 4-byte aligned");
    let disp = diff / 4;
    assert!(disp >= i16::MIN as i64 && disp <= i16::MAX as i64, "s_branch out of range");
    0xBF82_0000 | (disp as i16 as u16 as u32)
}

/// 12-word (48 B) body: `max(cb[0x104], 4.0 * cb[0x004] * v10 * cb[0x050]) * v43`.
const STUB_LEN: usize = 13 * 4; // 12 body words + 1 return `s_branch` word = 52 B

// CS_GenerateShadowMasks_Checkerboard_NoHair (`5cf00dc39042edaf`)
const S_5CF0_LEN: usize = 35_712; // 0x8b80
const S_5CF0_FNV: u64 = 0xb6e6_48d7_6401_6f9a;
const S_5CF0_AT: usize = 0x6824;

// `208e39fafbdf639d`
const S_208E_LEN: usize = 35_648; // 0x8b40
const S_208E_FNV: u64 = 0x12d7_c9c6_f710_dfbd;
const S_208E_AT: usize = 0x67f4;

// `b53dd5baea7ac7da`
const S_B53D_LEN: usize = 35_264; // 0x89c0
const S_B53D_FNV: u64 = 0x2dd6_71a2_93de_3418;
const S_B53D_AT: usize = 0x6f64;

const fn stub_words(len: usize, from: usize) -> [u32; 13] {
    [
        0xF420_0508, 0xFA00_0004, // +0x00: s_buffer_load_dword s20, s[16:19], 0x004 (tan fov_y/2)
        0xF420_0548, 0xFA00_0050, // +0x08: s_buffer_load_dword s21, s[16:19], 0x050 (1 / height)
        0xF420_0408, 0xFA00_0104, // +0x10: s_buffer_load_dword s16, s[16:19], 0x104 (title bias)
        0xBF8C_C07F,              // +0x18: s_waitcnt lgkmcnt(0)
        0x0E5C_1414,              // +0x1c: v_mul_legacy_f32 v46, s20, v10
        0x0E5C_5C15,              // +0x20: v_mul_legacy_f32 v46, s21, v46
        0x0E5C_5CF6,              // +0x24: v_mul_legacy_f32 v46, 4.0, v46
        0x205C_5C10,              // +0x28: v_max_f32 v46, s16, v46
        0x0E5C_5D2B,              // +0x2c: v_mul_legacy_f32 v46, v43, v46
        s_branch(len + 0x30, from + 16), // +0x30: return to instruction after 16 B window
    ]
}

const T_5CF0: [u32; 4] = [s_branch(S_5CF0_AT, S_5CF0_LEN), S_NOP, S_NOP, S_NOP];
const B_5CF0: [u32; 13] = stub_words(S_5CF0_LEN, S_5CF0_AT);

const T_208E: [u32; 4] = [s_branch(S_208E_AT, S_208E_LEN), S_NOP, S_NOP, S_NOP];
const B_208E: [u32; 13] = stub_words(S_208E_LEN, S_208E_AT);

const T_B53D: [u32; 4] = [s_branch(S_B53D_AT, S_B53D_LEN), S_NOP, S_NOP, S_NOP];
const B_B53D: [u32; 13] = stub_words(S_B53D_LEN, S_B53D_AT);

/// Exact-length trampoline + appended stub pairs for all 3 lamp shadow-mask compute shaders.
pub(crate) const RULES: &[Code] = &[
    // CS_GenerateShadowMasks_Checkerboard_NoHair (5cf00dc39042edaf)
    Code {
        len: S_5CF0_LEN,
        fnv: S_5CF0_FNV,
        from: S_5CF0_AT,
        to: S_5CF0_AT + 16,
        every_host: true,
        words: &T_5CF0,
    },
    Code {
        len: S_5CF0_LEN,
        fnv: S_5CF0_FNV,
        from: S_5CF0_LEN,
        to: S_5CF0_LEN + STUB_LEN,
        every_host: true,
        words: &B_5CF0,
    },
    // 208e39fafbdf639d
    Code {
        len: S_208E_LEN,
        fnv: S_208E_FNV,
        from: S_208E_AT,
        to: S_208E_AT + 16,
        every_host: true,
        words: &T_208E,
    },
    Code {
        len: S_208E_LEN,
        fnv: S_208E_FNV,
        from: S_208E_LEN,
        to: S_208E_LEN + STUB_LEN,
        every_host: true,
        words: &B_208E,
    },
    // b53dd5baea7ac7da
    Code {
        len: S_B53D_LEN,
        fnv: S_B53D_FNV,
        from: S_B53D_AT,
        to: S_B53D_AT + 16,
        every_host: true,
        words: &T_B53D,
    },
    Code {
        len: S_B53D_LEN,
        fnv: S_B53D_FNV,
        from: S_B53D_LEN,
        to: S_B53D_LEN + STUB_LEN,
        every_host: true,
        words: &B_B53D,
    },
];

static APPLIED: AtomicU64 = AtomicU64::new(0);
static LOGGED: Once = Once::new();

/// True when `(len, fnv)` matches one of the 3 lamp shadow-mask shaders.
#[inline]
pub(crate) fn matches_key(len: usize, fnv: u64) -> bool {
    (len == S_5CF0_LEN && fnv == S_5CF0_FNV)
        || (len == S_208E_LEN && fnv == S_208E_FNV)
        || (len == S_B53D_LEN && fnv == S_B53D_FNV)
}

/// True when `program` matches one of the 3 patched lamp shadow-mask shaders.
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
    if matches!(fnv, S_5CF0_FNV | S_208E_FNV | S_B53D_FNV) {
        let hits = APPLIED.fetch_add(1, Ordering::Relaxed) + 1;
        LOGGED.call_once(|| {
            eprintln!("larp-shader: stage0 contact_shadows hits={hits} first_fnv={fnv:#018x}");
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contact_shadow_trampolines_and_stubs_round_trip_through_gfx10_decode() {
        assert_eq!(RULES.len(), 6);
        assert!(matches_key(S_5CF0_LEN, S_5CF0_FNV));
        assert!(matches_key(S_208E_LEN, S_208E_FNV));
        assert!(matches_key(S_B53D_LEN, S_B53D_FNV));
        assert!(!matches_key(S_5CF0_LEN, S_208E_FNV));

        let expected_ops = [
            "s_buffer_load_dword",
            "s_buffer_load_dword",
            "s_buffer_load_dword",
            "s_waitcnt",
            "v_mul_legacy_f32",
            "v_mul_legacy_f32",
            "v_mul_legacy_f32",
            "v_max_f32",
            "v_mul_legacy_f32",
            "s_branch",
        ];

        for pair in RULES.chunks_exact(2) {
            let (tramp, stub) = (&pair[0], &pair[1]);
            assert_eq!(tramp.len, stub.len);
            assert_eq!(tramp.fnv, stub.fnv);
            assert!(tramp.every_host && stub.every_host);
            assert_eq!(tramp.to - tramp.from, 16);
            assert_eq!(tramp.words.len() * 4, tramp.to - tramp.from);
            assert_eq!(stub.from, stub.len);
            assert_eq!(stub.to - stub.from, STUB_LEN);
            assert_eq!(stub.words.len() * 4, stub.to - stub.from);

            // Simulate `by_hash::replace_code` on a synthetic buffer with `s_endpgm` at `from + 16`.
            let mut code = vec![0u8; tramp.len];
            for off in (0..code.len()).step_by(4) {
                code[off..off + 4].copy_from_slice(&S_NOP.to_le_bytes());
            }
            code[tramp.from + 16..tramp.from + 20].copy_from_slice(&0xBF81_0000u32.to_le_bytes());
            for rule in [tramp, stub] {
                if rule.to > code.len() {
                    code.resize(rule.to, 0);
                }
                for (at, &word) in (rule.from..rule.to).step_by(4).zip(rule.words) {
                    code[at..at + 4].copy_from_slice(&word.to_le_bytes());
                }
            }

            let insns = crate::gfx10::decode(&code).expect("trampoline + stub decode cleanly");
            let stub_insns: Vec<_> = insns.iter().filter(|i| i.offset >= stub.from).collect();
            assert_eq!(stub_insns.len(), expected_ops.len());
            for (ins, want) in stub_insns.iter().zip(expected_ops) {
                assert_eq!(ins.name(), Some(want), "at {:#x}", ins.offset);
            }
            assert!(
                insns.iter().any(|i| i.offset == tramp.from + 16 && i.name() == Some("s_endpgm")),
                "return s_branch must land back at {:#x}",
                tramp.from + 16
            );
        }

        let before = applied_count();
        note_hit(S_5CF0_FNV);
        assert_eq!(applied_count(), before + 1);
    }
}
