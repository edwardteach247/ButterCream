//! Lighting past 4096 px (`larp-ultrawide`, Whiskey-0.1.1, GPL-3.0-or-later).
//!
//! The title's lighting tile list packs a 16 px screen tile as
//! `x | y << 8 | flags << 16`, so `x` stops at 255 and everything right of
//! 4096 render px is left unlit. Bit 8 of `x` moves into bit 30 (flags bit 14,
//! which the title neither sets nor tests): entries with `x < 256` stay
//! identical, so <=4096px resolutions are bit-for-bit unchanged.

const NOP: u32 = 0xbf80_0000;
const CODE_END: u32 = 0xbf9f_0000; // s_code_end, the padding after a program
const KEEP_BFE_X: u32 = 0x8_0000; // s_bfe_u32 literals: offset | width << 16
const BFE_Y: u32 = 0x8_0008;
const BFE_FLAGS: u32 = 0x10_0010;

pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_ULTRAWIDE_TILES").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false")
        })
    })
}

fn branch(at: usize, to: usize) -> u32 {
    0xbf82_0000 | (to.wrapping_sub(at + 1) & 0xffff) as u32
}

fn near(at: usize, to: usize) -> bool {
    i16::try_from(to as i64 - at as i64 - 1).is_ok()
}

/// `s_bfe_u32 sD, sS, literal`
fn s_bfe(w: u32) -> bool {
    w & 0xff80_ff00 == 0x9380_ff00
}

enum Site {
    /// `s_bfe_u32 sD, sE, 0x80000`
    Scalar { d: u32, e: u32 },
    /// `v_bfe_u32 vD, vE, 0, 8`
    Vector { d: u32, e: u32 },
    /// `v_or3_b32 vD, vY (y << 8), vX, vF (flags << 16)`
    Writer { d: u32, y: u32, x: u32, f: u32 },
}

impl Site {
    fn stub(&self, old: [u32; 2]) -> Vec<u32> {
        let v = |r: u32| 256 + r;
        match *self {
            // original; s_bitcmp1_b32 sE, 30; s_cbranch_scc0 +1; s_bitset1_b32 sD, 8; s_cmp_lg_u32 sD, 0
            Site::Scalar { d, e } => vec![
                old[0],
                old[1],
                0xbf0d_9e00 | e,
                0xbf84_0001,
                0xbe80_1d88 | d << 16,
                0xbf07_8000 | d,
            ],
            // v_bfe_u32 vD, vE, 30, 1; v_lshlrev_b32 vD, 8, vD; v_and_or_b32 vD, vE, 0xff, vD
            Site::Vector { d, e } => vec![
                0xd548_0000 | d,
                v(e) | 158 << 9 | 129 << 18,
                0x3400_0000 | d << 17 | d << 9 | 136,
                0xd771_0000 | d,
                v(e) | 255 << 9 | v(d) << 18,
                0xff,
            ],
            // v_bfe_u32 vD, vX, 8, 1; v_lshl_or_b32 vD, vD, 30, vF; v_or_b32 vD, vD, vY; v_and_or_b32 vD, vX, 0xff, vD
            Site::Writer { d, y, x, f } => vec![
                0xd548_0000 | d,
                v(x) | 136 << 9 | 129 << 18,
                0xd76f_0000 | d,
                v(d) | 158 << 9 | v(f) << 18,
                0x3800_0000 | d << 17 | y << 9 | v(d),
                0xd771_0000 | d,
                v(x) | 255 << 9 | v(d) << 18,
                0xff,
            ],
        }
    }
}

fn sites(w: &[u32]) -> Vec<(usize, Site)> {
    let mut seen: Vec<((bool, u32), u8, Vec<(usize, u32)>)> = Vec::new();
    for i in 1..w.len() {
        let (op, a) = (w[i - 1], w[i]);
        let found = if s_bfe(op) {
            [KEEP_BFE_X, BFE_Y, BFE_FLAGS]
                .iter()
                .position(|&l| l == a)
                .map(|field| ((false, op & 0xff), field, op >> 16 & 0x7f))
        } else if op & 0xffff_ff00 == 0xd548_0000 && a & 0x1ff >= 256 {
            [(128, 136), (136, 136), (144, 144)]
                .iter()
                .position(|&f| f == (a >> 9 & 0x1ff, a >> 18 & 0x1ff))
                .map(|field| ((true, (a & 0x1ff) - 256), field, op & 0xff))
        } else {
            None
        };
        let Some((key, field, d)) = found else {
            continue;
        };
        let at = seen.iter().position(|s| s.0 == key).unwrap_or_else(|| {
            seen.push((key, 0, Vec::new()));
            seen.len() - 1
        });
        seen[at].1 |= 1 << field;
        if field == 0 && d != key.1 {
            seen[at].2.push((i - 1, d));
        }
    }
    let mut out = Vec::new();
    for ((vector, e), fields, xs) in seen {
        if fields == 0b111 {
            out.extend(xs.into_iter().map(|(i, d)| {
                (
                    i,
                    if vector {
                        Site::Vector { d, e }
                    } else {
                        Site::Scalar { d, e }
                    },
                )
            }));
        }
    }
    for i in 0..w.len().saturating_sub(1) {
        if w[i] & 0xffff_ff00 != 0xd772_0000 {
            continue;
        }
        let src = |shift: u32| (w[i + 1] >> shift & 0x1ff).checked_sub(256);
        let (d, Some(y), Some(x), Some(f)) = (w[i] & 0xff, src(0), src(9), src(18)) else {
            continue;
        };
        let shifted = |r: u32, n: u32| {
            w[i.saturating_sub(6)..i].iter().any(|&s| {
                s & 0xfe00_01ff == 0x3400_0000 | (128 + n)
                    && s >> 17 & 0xff == r
                    && s >> 9 & 0xff == r
            })
        };
        if shifted(y, 8) && shifted(f, 16) && ![y, x, f].contains(&d) {
            out.push((i, Site::Writer { d, y, x, f }));
        }
    }
    out
}

fn patch_code(code: &[u32]) -> Option<Vec<u32>> {
    let sites = sites(code);
    if sites.is_empty() {
        return None;
    }
    let pad = code.len() - code.iter().rev().take_while(|&&w| w == CODE_END).count();
    let mut w = code.to_vec();
    let mut free = pad;
    for (i, site) in &sites {
        let i = *i;
        let mut stub = site.stub([w[i], w[i + 1]]);
        let (start, back) = (free, free + stub.len());
        free = back + 1;
        if free > w.len() {
            return None;
        }
        let mut hop = |w: &mut Vec<u32>, a: usize, b: usize| -> Option<usize> {
            if near(a, b) {
                return Some(b);
            }
            let m = (2..pad.saturating_sub(2)).find(|&m| {
                s_bfe(w[m])
                    && w[m + 1] >> 16 <= 32
                    && sites.iter().all(|s| m + 1 < s.0 || m > s.0 + 1)
                    && near(a, m + 1)
                    && near(m + 1, b)
                    && near(m, free)
                    && near(free + 2, m + 2)
            })?;
            if free + 3 > w.len() {
                return None;
            }
            (w[free], w[free + 1], w[free + 2]) = (w[m], w[m + 1], branch(free + 2, m + 2));
            (w[m], w[m + 1]) = (branch(m, free), branch(m + 1, b));
            free += 3;
            Some(m + 1)
        };
        let ret = hop(&mut w, back, i + 2)?;
        stub.push(branch(back, ret));
        w[start..=back].copy_from_slice(&stub);
        let to = hop(&mut w, i, start)?;
        (w[i], w[i + 1]) = (branch(i, to), NOP);
    }
    Some(w)
}

/// Rewrites tile-list bit-8-to-bit-30 sites in-place in `code` when enabled.
pub(crate) fn patch_gfx10(code: &mut [u8]) -> bool {
    if !enabled() || code.len() < 8 || !code.len().is_multiple_of(4) {
        return false;
    }
    let words: Vec<u32> = code
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let Some(patched) = patch_code(&words) else {
        return false;
    };
    for (to, w) in code.chunks_exact_mut(4).zip(patched) {
        to.copy_from_slice(&w.to_le_bytes());
    }
    true
}

/// Whether `patch_gfx10` will rewrite `code` (for per-program `by_hash::rules_for` caching).
pub(crate) fn would_patch(code: &[u8]) -> bool {
    if !enabled() || code.len() < 8 || !code.len().is_multiple_of(4) {
        return false;
    }
    let words: Vec<u32> = code
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    patch_code(&words).is_some()
}
