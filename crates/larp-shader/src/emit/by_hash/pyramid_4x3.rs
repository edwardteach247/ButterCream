//! Ultrawide `4x3` depth-pyramid fix (`W23D-7(a)`, ported from `L12-bloody` `d6e23481`,
//! `victory-shader/src/code_patch/pyramid_4x3.rs`, GPL-3.0-or-later).
//!
//! `depth_pyramid:CS_InitDepthPyramid4x3` (`3935a8f814c8dd55`) and
//! `CS_InitDepthPyramidWithCpuOcclusion4x3` (`3a614259d280901e`) reduce 4x3 depth texels to one,
//! the farthest (reverse Z: the smallest), which occlusion culls test boxes against. The title
//! runs them only at non-16:9 widths (e.g. `3440x1440`, not `2560x1440`). Texels `(3, 0)` and
//! `(3, 1)` are never sampled because `y * 3 + x` overwrites them with `(0, 1)` and `(0, 2)`.
//!
//! Each patch branches from the first sample to a detour appended behind the program, samples the
//! two missing texels, and folds them into the final `min` / `v_max_f32(depth, cpu)` pair. Every
//! expected word is checked verbatim before mutating `code`.
//!
//! `LARP_PYRAMID_4X3` (default ON; `=0` restores title code, `=1` forces ON). Zero effect on
//! 16:9 resolutions since the title never dispatches these two programs there.

use super::{S_NOP, code_key, s_branch};

/// Words inserted in front of the title's `was` at byte `at` via a detour behind `code`.
pub(super) struct Detour {
    pub at: usize,
    pub was: &'static [u32],
    pub extra: &'static [u32],
}

/// One `4x3` depth-pyramid program patched to read all 12 texels.
pub(super) struct Program {
    pub len: usize,
    pub fnv: u64,
    pub detours: &'static [Detour],
    /// Single words replaced in place: `(at, was, now)`.
    pub words: &'static [(usize, u32, u32)],
}

/// The two `4x3` depth-pyramid programs.
pub(super) const PROGRAMS: &[Program] = &[
    // 3935a8f814c8dd55. At 0xb8: v2 = tile left edge, v6/v8 = rows 0/1, s8 = texel width.
    Program {
        len: 832,
        fnv: 0xf3ac_db6b_8372_002c,
        detours: &[
            Detour {
                at: 0xb8,
                was: &[0xF09C_0108, 0x00C3_0905], // image_sample_lz v9, v[5:6]: texel (0, 0)
                extra: &[
                    0x7E16_0302, // v_mov_b32 v11, v2
                    0xD52B_000B, 0x0000_10FF, 0x4060_0000, // v_fmac_f32 v11, 3.5, s8
                    0xF09C_010A, 0x00C3_0C0B, 0x0000_0006, // image_sample_lz v12, [v11, v6]: (3, 0)
                    0xF09C_010A, 0x00C3_0F0B, 0x0000_0008, // image_sample_lz v15, [v11, v8]: (3, 1)
                ],
            },
            Detour {
                at: 0x168,
                was: &[0xD551_0004, 0x040A_1B03], // v_min3_f32 v4, v3, v13, v2
                extra: &[0xD551_0003, 0x043E_1903], // v_min3_f32 v3, v3, v12, v15
            },
        ],
        words: &[],
    },
    // 3a614259d280901e. At 0xe0: v2 = col 3, v6/v4 = rows 0/1. v27 and v28 are unused.
    Program {
        len: 3584,
        fnv: 0x8563_19a9_80cd_8b1d,
        detours: &[Detour {
            at: 0xe0,
            was: &[0xF09C_0108, 0x0027_1103], // image_sample_lz v17, v[3:4]: texel (0, 1)
            extra: &[
                0xF09C_010A, 0x0027_1B02, 0x0000_0006, // image_sample_lz v27, [v2, v6]: (3, 0)
                0xF09C_010A, 0x0027_1C02, 0x0000_0004, // image_sample_lz v28, [v2, v4]: (3, 1)
            ],
        }],
        words: &[
            (0x580, 0x2026_2B11, 0x2026_2B1B), // v_max_f32 v19, v17 -> v27, v21 (CPU occ (3, 0))
            (0x8cc, 0x201C_2106, 0x201C_211C), // v_max_f32 v14, v6 -> v28, v16 (CPU occ (3, 1))
        ],
    },
];

#[cfg(test)]
thread_local! {
    pub(super) static TEST_ENABLED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether `LARP_PYRAMID_4X3` is enabled (default ON; `=0`/`off`/`false`/`no` disables).
pub(super) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ENABLED.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::super::lower::parse_switch_default_on("LARP_PYRAMID_4X3"))
}

/// Returns the matching [`Program`] entry for raw `(len, fnv)`.
pub(super) fn find(len: usize, fnv: u64) -> Option<&'static Program> {
    PROGRAMS.iter().find(|p| p.len == len && p.fnv == fnv)
}

#[inline]
fn word_at(code: &[u8], at: usize) -> Option<u32> {
    let bytes: [u8; 4] = code.get(at..at + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(bytes))
}

#[inline]
fn checked_branch(at: usize, to: usize) -> Option<u32> {
    let delta = (to as i64 - at as i64 - 4) / 4;
    i16::try_from(delta).ok()?;
    Some(s_branch(at, to))
}

/// Patches `code` to sample all 12 texels of `program`, leaving `code` untouched and returning
/// `false` if any expected title word differs or a branch would overflow `i16`.
pub(super) fn read_all(code: &mut Vec<u8>, program: &Program) -> bool {
    let holds = |at: usize, was: &[u32]| {
        was.iter()
            .enumerate()
            .all(|(k, &w)| word_at(code, at + 4 * k) == Some(w))
    };
    if code.len() % 4 != 0
        || !program.detours.iter().all(|d| holds(d.at, d.was))
        || !program.words.iter().all(|&(at, was, _)| holds(at, &[was]))
    {
        return false;
    }
    let mut out = code.clone();
    let put = |buf: &mut Vec<u8>, at: usize, word: u32| {
        buf[at..at + 4].copy_from_slice(&word.to_le_bytes());
    };
    for d in program.detours {
        let start = out.len();
        out.extend(d.extra.iter().chain(d.was).flat_map(|w| w.to_le_bytes()));
        let (Some(there), Some(back)) = (
            checked_branch(d.at, start),
            checked_branch(out.len(), d.at + 4 * d.was.len()),
        ) else {
            return false;
        };
        out.extend(back.to_le_bytes());
        put(&mut out, d.at, there);
        for k in 1..d.was.len() {
            put(&mut out, d.at + 4 * k, S_NOP);
        }
    }
    for &(at, _, now) in program.words {
        put(&mut out, at, now);
    }
    *code = out;
    true
}

/// Applies the `4x3` depth-pyramid fix when enabled and `code` matches one of [`PROGRAMS`].
pub(super) fn apply(code: &mut Vec<u8>) -> bool {
    if !enabled() {
        return false;
    }
    let Some(program) = find(code.len(), code_key(code)) else {
        return false;
    };
    read_all(code, program)
}

/// Iterates the byte offsets inside the stored code replaced by `program`.
#[cfg(test)]
pub(super) fn replaced(program: &Program) -> impl Iterator<Item = usize> + '_ {
    let detours = program
        .detours
        .iter()
        .flat_map(|d| (0..d.was.len()).map(|k| d.at + 4 * k));
    detours.chain(program.words.iter().map(|w| w.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stored(p: &Program) -> Vec<u8> {
        let mut code = vec![0u8; p.len];
        let words = p
            .detours
            .iter()
            .flat_map(|d| d.was.iter().enumerate().map(|(k, &w)| (d.at + 4 * k, w)));
        for (at, w) in words.chain(p.words.iter().map(|&(at, was, _)| (at, was))) {
            code[at..at + 4].copy_from_slice(&w.to_le_bytes());
        }
        code
    }

    #[test]
    fn detours_jump_behind_program_and_back_cleanly() {
        assert_eq!(PROGRAMS.len(), 2);
        for p in PROGRAMS {
            let before = stored(p);
            let mut code = before.clone();
            assert!(read_all(&mut code, p));
            let target = |at: usize| {
                let word = word_at(&code, at).expect("inside");
                assert_eq!(word >> 16, 0xBF82, "s_branch at {at:#x}");
                (at as i64 + 4 + 4 * i64::from(word as u16 as i16)) as usize
            };
            let mut at = p.len;
            for d in p.detours {
                assert_eq!(target(d.at), at);
                at += 4 * (d.extra.len() + d.was.len());
                assert_eq!(target(at), d.at + 4 * d.was.len());
                at += 4;
            }
            assert_eq!(at, code.len(), "nothing else appended");
            for a in (0..p.len).step_by(4).filter(|a| !replaced(p).any(|r| r == *a)) {
                assert_eq!(word_at(&code, a), word_at(&before, a), "{a:#x}");
            }
            for &(a, _, now) in p.words {
                assert_eq!(word_at(&code, a), Some(now), "{a:#x}");
            }
        }
    }

    #[test]
    fn mismatched_words_leave_code_unchanged() {
        for p in PROGRAMS {
            for at in replaced(p) {
                let mut code = stored(p);
                code[at] ^= 1;
                let before = code.clone();
                assert!(!read_all(&mut code, p));
                assert_eq!(code, before);
            }
        }
    }
}
