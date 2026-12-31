//! Lamp contact-shadow control for the six `CS_GenerateShadowMasks*` compute shaders
//! (`NS3-8.3`, `BNT-172` Set 5b, `BNT-175` Set 2; `0` new env flags, `0` `.hlsl`/`.dxil`/`dxc.exe`).
//!
//! Each `CS_GenerateShadowMasks*` shader marches 12 samples through the screen depth buffer with
//! per-pixel, per-frame randomized jitter. The title's own TAAU (`LARP_UPSCALER=off`) averages
//! this out, so on `upscaler=off` we keep the two-pixel minimum normal bias (after `119-tempo`
//! `44bab7f`, now reloading `cb[0x104]` into dead `s20` instead of clobbering CBV base `s16`):
//!
//!   `max(cb[0x104], 4.0 * cb[0x004] * v10 * cb[0x050]) * v43`
//!
//! Under any external upscaler (`dlss`, `fsr`, `xess`, `dittosr`, `dlss-rr`, ButterCream's
//! default), randomized 12-sample contact shadows produce severe grazing-angle diagonal acne
//! (`BNT-175` Set 2 patio chair back) and horizontal-dashed magenta temporal stipple (`BNT-172`
//! Set 5b painting/wall). Following `02-larpcity` `lamp_contact.rs`, we take the title's own
//! unconditional `s_branch` past the 12-sample march in all six `CS_GenerateShadowMasks*`
//! programs when an external upscaler is active.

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

/// 13-word (52 B) body + 1 return `s_branch` word = 56 B.
/// Uses only dead SGPRs `s20` and `s21`, keeping CBV descriptor base `s[16:19]` intact.
const STUB_LEN: usize = 14 * 4;

// Six `CS_GenerateShadowMasks*` shader hashes.
const H_0A5E: u64 = 0x0a5e_cfee_6b79_e13b; // CS_GenerateShadowMasks_HairOnly
const H_12B0: u64 = 0x12b0_005a_30bc_18a9; // CS_GenerateShadowMasks_Raytraced
const H_208E: u64 = 0x208e_39fa_fbdf_639d; // CS_GenerateShadowMasks_Checkerboard
const H_5CF0: u64 = 0x5cf0_0dc3_9042_edaf; // CS_GenerateShadowMasks_Checkerboard_NoHair
const H_B53D: u64 = 0xb53d_d5ba_ea7a_c7da; // CS_GenerateShadowMasks_RaytracedCheckerboard
const H_BC76: u64 = 0xbc76_c37f_9fa3_672b; // CS_GenerateShadowMasks

// Three shaders with 2-pixel minimum bias stubs (used when `LARP_UPSCALER=off`).
const S_5CF0_LEN: usize = 35_712; // 0x8b80
const S_5CF0_FNV: u64 = 0xb6e6_48d7_6401_6f9a;
const S_5CF0_AT: usize = 0x6824;

const S_208E_LEN: usize = 35_648; // 0x8b40
const S_208E_FNV: u64 = 0x12d7_c9c6_f710_dfbd;
const S_208E_AT: usize = 0x67f4;

const S_B53D_LEN: usize = 35_264; // 0x89c0
const S_B53D_FNV: u64 = 0x2dd6_71a2_93de_3418;
const S_B53D_AT: usize = 0x6f64;

// Additional three shaders for the external-upscaler march skip.
const S_0A5E_LEN: usize = 32_000;
const S_0A5E_FNV: u64 = 0x8708_60ae_124f_5e52;

const S_12B0_LEN: usize = 31_808;
const S_12B0_FNV: u64 = 0x3fa6_5cf5_3ea5_873a;

const S_BC76_LEN: usize = 31_936;
const S_BC76_FNV: u64 = 0x5dbe_0b93_a1d6_b7b4;

const fn stub_words(len: usize, from: usize) -> [u32; 14] {
    [
        0xF420_0508, 0xFA00_0004, // +0x00: s_buffer_load_dword s20, s[16:19], 0x004 (tan fov_y/2)
        0xF420_0548, 0xFA00_0050, // +0x08: s_buffer_load_dword s21, s[16:19], 0x050 (1 / height)
        0xBF8C_C07F,              // +0x10: s_waitcnt lgkmcnt(0)
        0x0E5C_1414,              // +0x14: v_mul_legacy_f32 v46, s20, v10
        0xF420_0508, 0xFA00_0104, // +0x18: s_buffer_load_dword s20, s[16:19], 0x104 (title bias; preserves s16!)
        0x0E5C_5C15,              // +0x20: v_mul_legacy_f32 v46, s21, v46
        0x0E5C_5CF6,              // +0x24: v_mul_legacy_f32 v46, 4.0, v46
        0xBF8C_C07F,              // +0x28: s_waitcnt lgkmcnt(0)
        0x205C_5C14,              // +0x2c: v_max_f32 v46, s20, v46
        0x0E5C_5D2B,              // +0x30: v_mul_legacy_f32 v46, v43, v46
        s_branch(len + 0x34, from + 16), // +0x34: return to instruction after 16 B window
    ]
}

const T_5CF0: [u32; 4] = [s_branch(S_5CF0_AT, S_5CF0_LEN), S_NOP, S_NOP, S_NOP];
const B_5CF0: [u32; 14] = stub_words(S_5CF0_LEN, S_5CF0_AT);

const T_208E: [u32; 4] = [s_branch(S_208E_AT, S_208E_LEN), S_NOP, S_NOP, S_NOP];
const B_208E: [u32; 14] = stub_words(S_208E_LEN, S_208E_AT);

const T_B53D: [u32; 4] = [s_branch(S_B53D_AT, S_B53D_LEN), S_NOP, S_NOP, S_NOP];
const B_B53D: [u32; 14] = stub_words(S_B53D_LEN, S_B53D_AT);

const SKIP_246: [u32; 1] = [0xBF82_0246];
const SKIP_242: [u32; 1] = [0xBF82_0242];
const SKIP_2C3: [u32; 1] = [0xBF82_02C3];

/// Two-pixel minimum bias rules (active when `LARP_UPSCALER=off`).
pub(crate) const RULES: &[Code] = &[
    Code { len: S_5CF0_LEN, fnv: S_5CF0_FNV, from: S_5CF0_AT, to: S_5CF0_AT + 16, every_host: true, words: &T_5CF0 },
    Code { len: S_5CF0_LEN, fnv: S_5CF0_FNV, from: S_5CF0_LEN, to: S_5CF0_LEN + STUB_LEN, every_host: true, words: &B_5CF0 },
    Code { len: S_208E_LEN, fnv: S_208E_FNV, from: S_208E_AT, to: S_208E_AT + 16, every_host: true, words: &T_208E },
    Code { len: S_208E_LEN, fnv: S_208E_FNV, from: S_208E_LEN, to: S_208E_LEN + STUB_LEN, every_host: true, words: &B_208E },
    Code { len: S_B53D_LEN, fnv: S_B53D_FNV, from: S_B53D_AT, to: S_B53D_AT + 16, every_host: true, words: &T_B53D },
    Code { len: S_B53D_LEN, fnv: S_B53D_FNV, from: S_B53D_LEN, to: S_B53D_LEN + STUB_LEN, every_host: true, words: &B_B53D },
];

/// External-upscaler bypass rules: take the title's own `s_branch` past the 12-sample
/// randomized contact-shadow march (`02-larpcity` `lamp_contact.rs`).
pub(crate) const SKIP_RULES: &[Code] = &[
    // CS_GenerateShadowMasks_HairOnly (0a5ecfee6b79e13b)
    Code { len: S_0A5E_LEN, fnv: S_0A5E_FNV, from: 0x6724, to: 0x6728, every_host: true, words: &SKIP_246 },
    // CS_GenerateShadowMasks_Raytraced (12b0005a30bc18a9)
    Code { len: S_12B0_LEN, fnv: S_12B0_FNV, from: 0x66a4, to: 0x66a8, every_host: true, words: &SKIP_242 },
    // CS_GenerateShadowMasks_Checkerboard (208e39fafbdf639d)
    Code { len: S_208E_LEN, fnv: S_208E_FNV, from: 0x6678, to: 0x667c, every_host: true, words: &SKIP_2C3 },
    // CS_GenerateShadowMasks_Checkerboard_NoHair (5cf00dc39042edaf)
    Code { len: S_5CF0_LEN, fnv: S_5CF0_FNV, from: 0x66a8, to: 0x66ac, every_host: true, words: &SKIP_2C3 },
    // CS_GenerateShadowMasks_RaytracedCheckerboard (b53dd5baea7ac7da)
    Code { len: S_B53D_LEN, fnv: S_B53D_FNV, from: 0x6de8, to: 0x6dec, every_host: true, words: &SKIP_2C3 },
    // CS_GenerateShadowMasks (bc76c37f9fa3672b)
    Code { len: S_BC76_LEN, fnv: S_BC76_FNV, from: 0x66f4, to: 0x66f8, every_host: true, words: &SKIP_246 },
];

/// Pure parser: external upscalers (default when `LARP_UPSCALER` is unset) skip the
/// randomized 12-sample contact-shadow march; only explicit `off`/`0`/`false`/`none` keeps it.
#[inline]
pub(crate) fn skip_march_for_env(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("off" | "0" | "false" | "none")
    )
}

/// True when an external upscaler is selected (ButterCream default), skipping the
/// randomized 12-sample lamp contact-shadow march.
#[inline]
pub(crate) fn skip_march() -> bool {
    static SKIP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SKIP.get_or_init(|| skip_march_for_env(std::env::var("LARP_UPSCALER").ok().as_deref()))
}

/// Active rule slice selected once per process from `LARP_UPSCALER`.
#[inline]
pub(crate) fn active_rules() -> &'static [Code] {
    if skip_march() { SKIP_RULES } else { RULES }
}

/// True when `h` is one of the six `CS_GenerateShadowMasks*` shaders.
#[inline]
pub(crate) fn matches_hash(h: u64) -> bool {
    matches!(h, H_0A5E | H_12B0 | H_208E | H_5CF0 | H_B53D | H_BC76)
}

/// True when `(len, fnv)` matches one of the six `CS_GenerateShadowMasks*` shaders.
#[inline]
pub(crate) fn matches_key(len: usize, fnv: u64) -> bool {
    (len == S_5CF0_LEN && fnv == S_5CF0_FNV)
        || (len == S_208E_LEN && fnv == S_208E_FNV)
        || (len == S_B53D_LEN && fnv == S_B53D_FNV)
        || (len == S_0A5E_LEN && fnv == S_0A5E_FNV)
        || (len == S_12B0_LEN && fnv == S_12B0_FNV)
        || (len == S_BC76_LEN && fnv == S_BC76_FNV)
}

/// True when `program` matches one of the six patched lamp shadow-mask shaders.
#[inline]
#[allow(dead_code)]
pub(crate) fn matches_program(program: Option<&crate::NativeProgram>) -> bool {
    program.is_some_and(|p| matches_key(p.code.len(), super::code_key(&p.code)))
}

static APPLIED: AtomicU64 = AtomicU64::new(0);
static LOGGED: Once = Once::new();

/// Stage 0 activation counter.
#[allow(dead_code)]
pub(crate) fn applied_count() -> u64 {
    APPLIED.load(Ordering::Relaxed)
}

/// Notes one matched rule application during `replace_code`.
pub(crate) fn note_hit(fnv: u64) {
    if matches!(
        fnv,
        S_5CF0_FNV | S_208E_FNV | S_B53D_FNV | S_0A5E_FNV | S_12B0_FNV | S_BC76_FNV
    ) {
        let hits = APPLIED.fetch_add(1, Ordering::Relaxed) + 1;
        LOGGED.call_once(|| {
            eprintln!(
                "larp-shader: stage0 contact_shadows skip_march={} hits={hits} first_fnv={fnv:#018x}",
                skip_march()
            );
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skip_march_env_defaults_on_for_external_upscalers() {
        assert!(skip_march_for_env(None));
        assert!(skip_march_for_env(Some("dlss")));
        assert!(skip_march_for_env(Some("fsr")));
        assert!(skip_march_for_env(Some("xess")));
        assert!(skip_march_for_env(Some("dlss-rr")));
        assert!(!skip_march_for_env(Some("off")));
        assert!(!skip_march_for_env(Some("OFF")));
        assert!(!skip_march_for_env(Some("0")));
        assert!(!skip_march_for_env(Some("false")));
        assert!(!skip_march_for_env(Some("none")));
    }

    #[test]
    fn skip_rules_decode_as_s_branch_for_all_six_shaders() {
        assert_eq!(SKIP_RULES.len(), 6);
        for h in [H_0A5E, H_12B0, H_208E, H_5CF0, H_B53D, H_BC76] {
            assert!(matches_hash(h), "{h:016x}");
        }
        assert!(!matches_hash(0x1171_43a2_78e9_a631));
        for rule in SKIP_RULES {
            assert!(rule.every_host);
            assert_eq!(rule.to - rule.from, 4);
            assert_eq!(rule.words.len(), 1);
            assert!(matches_key(rule.len, rule.fnv));
            let mut code = vec![0u8; rule.len];
            for off in (0..code.len()).step_by(4) {
                code[off..off + 4].copy_from_slice(&S_NOP.to_le_bytes());
            }
            code[rule.from..rule.to].copy_from_slice(&rule.words[0].to_le_bytes());
            code[rule.len - 4..rule.len].copy_from_slice(&0xBF81_0000u32.to_le_bytes());
            let insns = crate::gfx10::decode(&code).expect("skip rule decodes cleanly");
            let ins = insns.iter().find(|i| i.offset == rule.from).expect("branch at rule.from");
            assert_eq!(ins.name(), Some("s_branch"), "at {:#x}", rule.from);
        }
    }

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
            "s_waitcnt",
            "v_mul_legacy_f32",
            "s_buffer_load_dword",
            "v_mul_legacy_f32",
            "v_mul_legacy_f32",
            "s_waitcnt",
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
            // Verify s16 is never written (SMEM sdst = bits 12..6; CBV base s[16:19] stays intact).
            for ins in &stub_insns {
                if ins.name() == Some("s_buffer_load_dword") {
                    let sdst = (ins.words[0] >> 6) & 0x7F;
                    assert_ne!(sdst, 16, "stub must not clobber s16 at {:#x}", ins.offset);
                    assert!(matches!(sdst, 20 | 21), "unexpected sdst s{sdst} at {:#x}", ins.offset);
                }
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
