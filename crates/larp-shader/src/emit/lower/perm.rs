//! `v_perm_b32` and `v_movrels_b32` for the DXIL emitter (`G5`, ported from larpcity).
//!
//! For `v_perm_b32`, each result byte is a byte of `{src0, src1}` (`src1` the low dword) picked by
//! the matching selector byte of `src2`; 8-11 repeat the sign of bytes 1 and 3 of `src1`, then of
//! `src0`; 12 is `0x00`, higher `0xFF`.
//!
//! For `v_movrels_b32`, `regs[m0]` (or `0` when `M0` names no register in `regs`) lowers as a
//! `log2(regs.len())`-deep binary select tree instead of a linear chain of compares and selects.

use super::{Attr, Bin, Lower, V, pred};

/// What one result byte of `v_perm_b32` is, for a constant selector byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Byte {
    /// Byte `j` of `src0` (`true`) or `src1` (`false`).
    Data(bool, u32),
    /// Sign of bit 15 (`false`) or bit 31 (`true`) of `src0` (`true`) or `src1` (`false`).
    Sign(bool, bool),
    Zero,
    Ones,
}

fn byte(pick: u32) -> Byte {
    match pick {
        0..=3 => Byte::Data(false, pick),
        4..=7 => Byte::Data(true, pick - 4),
        8..=11 => Byte::Sign(pick >= 10, pick % 2 == 1),
        12 => Byte::Zero,
        _ => Byte::Ones,
    }
}

impl Lower<'_> {
    /// `v_perm_b32` with selector `sel` known at translation time: result bytes coming from the
    /// same source moved by the same distance become one shift and one mask (omitted when the shift
    /// already clears every other bit), sign bytes of one source become one arithmetic shift and
    /// a mask (omitted for `0xFFFF_FFFF`), and `0xFF` bytes fold into one constant.
    pub(super) fn perm_constant(&mut self, a: V, b: V, sel: u32) -> V {
        let c = self.cur;
        // (source, left shift in bits, negative right) -> result bit mask
        let mut moves: Vec<(bool, i32, u32)> = Vec::new();
        let mut signs: Vec<(bool, bool, u32)> = Vec::new();
        let mut ones = 0u32;
        for i in 0..4u32 {
            let at = 0xFFu32 << (8 * i);
            match byte(sel >> (8 * i) & 0xFF) {
                Byte::Data(src, j) => {
                    let shift = 8 * (i as i32 - j as i32);
                    match moves.iter_mut().find(|m| m.0 == src && m.1 == shift) {
                        Some(m) => m.2 |= at,
                        None => moves.push((src, shift, at)),
                    }
                }
                Byte::Sign(src, high) => match signs.iter_mut().find(|s| s.0 == src && s.1 == high)
                {
                    Some(s) => s.2 |= at,
                    None => signs.push((src, high, at)),
                },
                Byte::Zero => {}
                Byte::Ones => ones |= at,
            }
        }
        if crate::emit::host_intel_windows() && moves.len() >= 2 && signs.is_empty() {
            // Intel Windows IGC (`51-larp-battlemage a4d2ffb`, WD-3) miscompiles `llvm.bswap.i32`
            // matched from multi-byte shift/mask OR trees. Extract each byte via DXIL `Ubfe`
            // (opcode 52) so InstCombine cannot fold the OR tree back into `bswap`.
            let i32t = self.s.t.i32;
            let k8 = self.s.m.i32(8);
            let mut parts = Vec::with_capacity(5);
            for i in 0..4u32 {
                if let Byte::Data(src, j) = byte(sel >> (8 * i) & 0xFF) {
                    let x = if src { a } else { b };
                    let off = self.s.m.i32(8 * j);
                    let mut bfe =
                        self.s
                            .op(c, "tertiary.i32", Attr::ReadNone, i32t, 52, &[k8, off, x]);
                    if i > 0 {
                        let sh = self.s.m.i32(8 * i);
                        bfe = self.s.m.bin(c, Bin::Shl, bfe, sh);
                    }
                    parts.push(bfe);
                }
            }
            if ones != 0 || parts.is_empty() {
                parts.push(self.s.m.i32(ones));
            }
            let mut r = parts[0];
            for &p in &parts[1..] {
                r = self.s.m.bin(c, Bin::Or, r, p);
            }
            return r;
        }
        let mut parts = Vec::new();
        for (src, shift, mask) in moves {
            let x = if src { a } else { b };
            let (x, live) = match shift {
                0 => (x, u32::MAX),
                s if s > 0 => {
                    let k = self.s.m.i32(s as u32);
                    (self.s.m.bin(c, Bin::Shl, x, k), u32::MAX << s)
                }
                s => {
                    let k = self.s.m.i32((-s) as u32);
                    (self.s.m.bin(c, Bin::LShr, x, k), u32::MAX >> -s)
                }
            };
            parts.push(if live & !mask == 0 {
                x
            } else {
                let m = self.s.m.i32(mask);
                self.s.m.bin(c, Bin::And, x, m)
            });
        }
        for (src, high, mask) in signs {
            let mut x = if src { a } else { b };
            if !high {
                let k16 = self.s.m.i32(16);
                x = self.s.m.bin(c, Bin::Shl, x, k16);
            }
            let k31 = self.s.m.i32(31);
            let x = self.s.m.bin(c, Bin::AShr, x, k31);
            parts.push(if mask == u32::MAX {
                x
            } else {
                let m = self.s.m.i32(mask);
                self.s.m.bin(c, Bin::And, x, m)
            });
        }
        if ones != 0 || parts.is_empty() {
            parts.push(self.s.m.i32(ones));
        }
        let mut r = parts[0];
        for &p in &parts[1..] {
            r = self.s.m.bin(c, Bin::Or, r, p);
        }
        r
    }

    /// `v_perm_b32` with a selector known only at run time. Selector bytes 0-15 index the 16 bytes
    /// of four dwords: `src1`, `src0`, the sign bytes (8-11) and `0xFFFF_FF00` (12 is `0x00`,
    /// 13-15 `0xFF`); a byte above 15 counts as 15. Per result byte: the selector byte, an
    /// unsigned minimum (`UMin`), a choice of dword among the four, a shift and a mask.
    pub(super) fn perm_dynamic(&mut self, a: V, b: V, sv: V) -> V {
        let c = self.cur;
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        // The sign bytes: bit 15 then 31 of src1, then of src0.
        let mut sx = None;
        for (i, (src, high)) in [(b, false), (b, true), (a, false), (a, true)]
            .into_iter()
            .enumerate()
        {
            let mut x = src;
            if !high {
                let k16 = k(self, 16);
                x = self.s.m.bin(c, Bin::Shl, x, k16);
            }
            let k31 = k(self, 31);
            let x = self.s.m.bin(c, Bin::AShr, x, k31);
            let m = k(self, 0xFF << (8 * i));
            let x = self.s.m.bin(c, Bin::And, x, m);
            sx = Some(match sx {
                None => x,
                Some(s) => self.s.m.bin(c, Bin::Or, s, x),
            });
        }
        let sx = sx.expect("four sign bytes");
        let fixed = k(self, 0xFFFF_FF00);
        let (ff, fifteen, seven, four, three, zero) = (
            k(self, 0xFF),
            k(self, 15),
            k(self, 7),
            k(self, 4),
            k(self, 3),
            k(self, 0),
        );
        let mut r = None;
        for i in 0..4u32 {
            let mut s = sv;
            if i > 0 {
                let at = k(self, 8 * i);
                s = self.s.m.bin(c, Bin::LShr, s, at);
            }
            if i < 3 {
                s = self.s.m.bin(c, Bin::And, s, ff);
            }
            let i32t = self.s.t.i32;
            let s = self
                .s
                .op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[s, fifteen]);
            let high = self.s.m.cmp(c, pred::IUGT, s, seven);
            let odd = self.s.m.bin(c, Bin::And, s, four);
            let odd = self.s.m.cmp(c, pred::NE, odd, zero);
            let low_word = self.s.m.select(c, odd, a, b);
            let high_word = self.s.m.select(c, odd, fixed, sx);
            let word = self.s.m.select(c, high, high_word, low_word);
            let n = self.s.m.bin(c, Bin::And, s, three);
            let n = self.s.m.bin(c, Bin::Shl, n, three);
            let x = self.s.m.bin(c, Bin::LShr, word, n);
            let mut x = self.s.m.bin(c, Bin::And, x, ff);
            if i > 0 {
                let at = k(self, 8 * i);
                x = self.s.m.bin(c, Bin::Shl, x, at);
            }
            r = Some(match r {
                None => x,
                Some(r) => self.s.m.bin(c, Bin::Or, r, x),
            });
        }
        r.expect("four bytes")
    }

    /// `regs[m0]`, or 0 when `M0` names no register of `regs` (`v_movrels_b32`): a tree of selects
    /// on `M0`'s bits, `log2(active.len())` deep, rather than a linear compare-and-select chain.
    ///
    /// Adapted from `02-larpcity b55d47b43` (`#309`), using ButterCream's `Module::umax` in place
    /// of `known_u32_max`.
    pub(super) fn indexed_read(&mut self, c: usize, m0: V, regs: Vec<V>) -> V {
        emit_indexed_read(&mut self.s.m, c, m0, regs)
    }
}

/// Pure `indexed_read` IR builder (`02-larpcity #309`):
/// - Constant `M0` selects `regs[k]` (or `0` when out of range) directly.
/// - Dynamic `M0` truncates `regs` to `min(regs.len(), umax(m0) + 1)` reachable elements, tests
///   `(m0 & (1 << bit)) != 0` without shifts, and skips selects whose two arms match.
/// - Because the tree pads missing high leaves with `0` up to `span = 1 << levels`, when
///   `levels < 32` and `umax(m0) < span` every reachable `M0` lands inside `0..span` (either a
///   kept register or zero padding), so omitting the trailing `m0 < span` guard is exact; when
///   `levels == 32`, `0..2^32` covers every `u32`.
pub(super) fn emit_indexed_read(
    m: &mut super::super::bitcode::Module,
    c: usize,
    m0: V,
    regs: Vec<V>,
) -> V {
    let zero = m.i32(0);
    if regs.is_empty() {
        return zero;
    }
    if let Some((_, k)) = m.int_k(m0) {
        return usize::try_from(k)
            .ok()
            .and_then(|idx| regs.get(idx))
            .copied()
            .unwrap_or(zero);
    }
    let mut memo = std::collections::HashMap::new();
    let max_m0 = m.umax(m0, &mut memo, 0).min(u64::from(u32::MAX)) as u32;
    let max_m0_usize = usize::try_from(max_m0).unwrap_or(usize::MAX);
    let active = regs.len().min(max_m0_usize.saturating_add(1));
    let mut level = regs;
    level.truncate(active);
    let levels = level.len().next_power_of_two().trailing_zeros();
    for bit in 0..levels {
        let mut set = None;
        level = level
            .chunks(2)
            .map(|pair| {
                let hi = pair.get(1).copied().unwrap_or(zero);
                if pair[0] == hi {
                    pair[0]
                } else {
                    let cond = *set.get_or_insert_with(|| {
                        let mask = m.i32(1u32 << bit);
                        let masked = m.bin(c, Bin::And, m0, mask);
                        m.cmp(c, pred::NE, masked, zero)
                    });
                    m.select(c, cond, hi, pair[0])
                }
            })
            .collect();
    }
    // Past the last power of two the tree covers: no register.
    let Some(span) = 1u32.checked_shl(levels) else {
        return level[0];
    };
    if max_m0 < span {
        return level[0];
    }
    if level[0] == zero {
        return zero;
    }
    let span = m.i32(span);
    let within = m.cmp(c, pred::IULT, m0, span);
    m.select(c, within, level[0], zero)
}

#[cfg(test)]
mod tests {
    use super::{Byte, byte};

    #[test]
    fn byte_classification_covers_all_selector_codes() {
        for j in 0..4u32 {
            assert_eq!(byte(j), Byte::Data(false, j));
            assert_eq!(byte(4 + j), Byte::Data(true, j));
        }
        assert_eq!(byte(8), Byte::Sign(false, false));
        assert_eq!(byte(9), Byte::Sign(false, true));
        assert_eq!(byte(10), Byte::Sign(true, false));
        assert_eq!(byte(11), Byte::Sign(true, true));
        assert_eq!(byte(12), Byte::Zero);
        for p in 13..=255u32 {
            assert_eq!(byte(p), Byte::Ones);
        }
    }

    #[test]
    fn indexed_read_folds_constants_bounds_and_identical_arms() {
        use super::super::super::bitcode::{Bin, Module};
        use super::emit_indexed_read;

        let mut m = Module::default();
        let c = m.new_block();
        let i32t = m.int(32);
        let ptr = m.global("src", i32t, 3);
        let r0 = m.load(c, ptr);
        let r1 = m.load(c, ptr);
        let r2 = m.load(c, ptr);
        let r3 = m.load(c, ptr);
        let raw_m0 = m.load(c, ptr);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k2 = m.i32(2);
        let k3 = m.i32(3);
        let k9 = m.i32(9);

        // Empty list and constant M0 (in-range and OOB) emit zero instructions.
        let before = m.inst_count();
        assert_eq!(emit_indexed_read(&mut m, c, raw_m0, Vec::new()), k0);
        assert_eq!(emit_indexed_read(&mut m, c, k2, vec![r0, r1, r2, r3]), r2);
        assert_eq!(emit_indexed_read(&mut m, c, k9, vec![r0, r1, r2, r3]), k0);
        assert_eq!(m.inst_count(), before);

        // Bounded M0 (0..=3) over identical registers folds away every select and bounds check.
        let bounded3 = m.bin(c, Bin::And, raw_m0, k3);
        let before = m.inst_count();
        assert_eq!(emit_indexed_read(&mut m, c, bounded3, vec![r0, r0, r0, r0]), r0);
        assert_eq!(m.inst_count(), before);

        // Bounded M0 (0..=1) truncates unreachable high regs and omits the trailing span guard,
        // emitting strictly fewer instructions than an unbounded M0 over the same list.
        let bounded1 = m.bin(c, Bin::And, raw_m0, k1);
        let before_b = m.inst_count();
        let _ = emit_indexed_read(&mut m, c, bounded1, vec![r0, r1, r2, r3]);
        let delta_b = m.inst_count() - before_b;

        let before_u = m.inst_count();
        let _ = emit_indexed_read(&mut m, c, raw_m0, vec![r0, r1, r2, r3]);
        let delta_u = m.inst_count() - before_u;
        assert!(delta_b > 0 && delta_b < delta_u, "bounded={delta_b} unbounded={delta_u}");

        // Unbounded M0 over identical registers keeps only the trailing span compare + select.
        let before_dup = m.inst_count();
        let _ = emit_indexed_read(&mut m, c, raw_m0, vec![r0, r0]);
        assert_eq!(m.inst_count() - before_dup, 2);

        // Unpopulated placeholder phi M0 (as during `Lower` before `fill_phis`) must NOT fold
        // to `r0`: it must keep the full select tree and trailing span guard like `raw_m0`.
        let phi_m0 = m.phi(c, i32t);
        let before_phi = m.inst_count();
        let phi_res = emit_indexed_read(&mut m, c, phi_m0, vec![r0, r1, r2, r3]);
        let delta_phi = m.inst_count() - before_phi;
        assert_ne!(phi_res, r0);
        assert_eq!(delta_phi, delta_u, "empty-phi M0 must emit full select tree + guard");

        // A masked placeholder phi still folds to the mask's upper bound.
        let phi_masked = m.bin(c, Bin::And, phi_m0, k1);
        let before_pm = m.inst_count();
        let _ = emit_indexed_read(&mut m, c, phi_masked, vec![r0, r1, r2, r3]);
        assert_eq!(m.inst_count() - before_pm, delta_b);
    }
}
