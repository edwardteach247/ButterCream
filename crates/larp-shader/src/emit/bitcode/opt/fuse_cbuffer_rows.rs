//! Row-aligned constant-buffer load CSE and dword-lane extract folding (`LARP_FUSE_CBUFFER_ROWS`).
//!
//! Extracted from `57-larp-more-better` `v0.8.1` (`GPL-3.0-or-later`, derived from
//! `larp-frontier`, `crates/larp-shader/src/emit/bitcode/opt/blackwell_reg.rs`).
//!
//! 100% bit-exact (0 ULP), zero `isfinite()`, cross-GPU safe:
//! - Decomposes wrapping 32-bit CBV byte addresses into canonical 16-byte-aligned
//!   base terms plus a constant byte offset (including `or` with `0 < k < 16` when
//!   low 4 bits of the base are proven zero).
//! - Folds constant dword-lane extracts (`ubfe(2, 2, at)` and `(at >> 2) & 3`).
//! - CSEs dominated `dx.op.cbufferLoadLegacy.*` row loads sharing the exact same
//!   function, handle, base terms, and `offset >> 4` row index.

use crate::det::HashMap;
use super::*;

impl Module {
    /// Returns true when the low `bits` bits of `v` are statically proven zero
    /// (modulo 2^32 wrapping arithmetic).
    fn bw_low_bits_zero(&self, v: V, bits: u32, depth: u32) -> bool {
        if bits == 0 {
            return true;
        }
        if let Some((_, k)) = self.int_k(v) {
            return (k & ((1u64 << bits) - 1)) == 0;
        }
        if depth == 0 {
            return false;
        }
        let V::Inst(id) = v else {
            return false;
        };
        match self.insts[id as usize].op {
            Op::Bin(Bin::Shl, _, by) => self
                .int_k(by)
                .is_some_and(|(_, s)| s >= u64::from(bits) && s < 32),
            Op::Bin(Bin::And, a, b) => {
                self.bw_low_bits_zero(a, bits, depth - 1)
                    || self.bw_low_bits_zero(b, bits, depth - 1)
            }
            Op::Bin(Bin::Add | Bin::Sub | Bin::Or | Bin::Xor, a, b) => {
                self.bw_low_bits_zero(a, bits, depth - 1)
                    && self.bw_low_bits_zero(b, bits, depth - 1)
            }
            Op::Bin(Bin::Mul, a, b) => {
                self.bw_low_bits_zero(a, bits, depth - 1)
                    || self.bw_low_bits_zero(b, bits, depth - 1)
            }
            Op::Select(_, t, f) => {
                self.bw_low_bits_zero(t, bits, depth - 1)
                    && self.bw_low_bits_zero(f, bits, depth - 1)
            }
            _ => false,
        }
    }

    fn bw_split_wrapping_sum(&self, v: V, depth: u32, terms: &mut Vec<V>, offset: &mut u32) {
        if let Some((32, k)) = self.int_k(v) {
            *offset = offset.wrapping_add(k as u32);
            return;
        }
        if depth > 0
            && let V::Inst(id) = v
        {
            match self.insts[id as usize].op {
                Op::Bin(Bin::Add, a, b) => {
                    self.bw_split_wrapping_sum(a, depth - 1, terms, offset);
                    self.bw_split_wrapping_sum(b, depth - 1, terms, offset);
                    return;
                }
                Op::Bin(Bin::Or, a, b) => {
                    if let Some((32, k)) = self.int_k(b)
                        && k != 0
                        && k < 16
                        && self.bw_low_bits_zero(a, 4, depth - 1)
                    {
                        *offset = offset.wrapping_add(k as u32);
                        self.bw_split_wrapping_sum(a, depth - 1, terms, offset);
                        return;
                    }
                    if let Some((32, k)) = self.int_k(a)
                        && k != 0
                        && k < 16
                        && self.bw_low_bits_zero(b, 4, depth - 1)
                    {
                        *offset = offset.wrapping_add(k as u32);
                        self.bw_split_wrapping_sum(b, depth - 1, terms, offset);
                        return;
                    }
                }
                _ => {}
            }
        }
        terms.push(v);
    }

    fn bw_row_aligned_address(&self, at: V) -> Option<(Vec<V>, u32)> {
        let mut terms = Vec::new();
        let mut offset = 0u32;
        self.bw_split_wrapping_sum(at, 6, &mut terms, &mut offset);
        if terms.is_empty() || !terms.iter().all(|&t| self.bw_low_bits_zero(t, 4, 6)) {
            return None;
        }
        terms.sort_unstable();
        Some((terms, offset))
    }

    /// Fuses row-aligned `dx.op.cbufferLoadLegacy.*` loads across dominated blocks
    /// and folds constant dword-lane extracts (`ubfe(2,2,at)` / `(at >> 2) & 3`).
    pub(super) fn fuse_cbuffer_rows(&mut self, cross_block: bool) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let is_row_read: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| f.name.starts_with("dx.op.cbufferLoadLegacy."))
            .collect();
        if !is_row_read.iter().any(|&r| r) {
            return false;
        }
        let tree = self.dominator_tree();
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut seen: HashMap<(u32, V, Vec<V>, u32), Vec<(u32, usize)>> = HashMap::default();
        let mut dwords: Vec<(u32, u32)> = Vec::new();
        let mut fused_loads = 0u64;
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                match &self.insts[i as usize].op {
                    Op::Call(f, args) if self.funcs[*f as usize].name == "dx.op.tertiary.i32" => {
                        if let &[opcode, width, by, at] = args.as_slice()
                            && self.int_k(opcode) == Some((32, 52))
                            && self.int_k(width) == Some((32, 2))
                            && self.int_k(by) == Some((32, 2))
                            && let Some((_, offset)) = self.bw_row_aligned_address(at)
                        {
                            dwords.push((i, (offset >> 2) & 3));
                        }
                    }
                    Op::Call(f, args) if is_row_read[*f as usize] => {
                        let &[_, handle, row] = args.as_slice() else {
                            continue;
                        };
                        let at = match row {
                            V::Inst(rid) => match &self.insts[rid as usize].op {
                                &Op::Bin(Bin::LShr, at, by)
                                    if self.int_k(by) == Some((32, 4)) =>
                                {
                                    at
                                }
                                Op::Call(g, a)
                                    if self.funcs[*g as usize].name == "dx.op.tertiary.i32"
                                        && a.len() == 4
                                        && self.int_k(a[0]) == Some((32, 52))
                                        && self.int_k(a[1]) == Some((32, 28))
                                        && self.int_k(a[2]) == Some((32, 4)) =>
                                {
                                    a[3]
                                }
                                _ => continue,
                            },
                            _ => continue,
                        };
                        let Some((terms, offset)) = self.bw_row_aligned_address(at) else {
                            continue;
                        };
                        let reads = seen.entry((*f, handle, terms, offset >> 4)).or_default();
                        let earlier = reads.iter().find(|&&(_, at_b)| {
                            at_b == b || (cross_block && Self::dominates(&tree.idom, at_b, b))
                        });
                        match earlier {
                            Some(&(first, _)) => {
                                repl[i as usize] = Some(V::Inst(first));
                                fused_loads += 1;
                            }
                            None => reads.push((i, b)),
                        }
                    }
                    &Op::Bin(Bin::And, x, y) => {
                        let (shifted, mask) =
                            if self.int_k(y).is_some() { (x, y) } else { (y, x) };
                        if self.int_k(mask) != Some((32, 3)) {
                            continue;
                        }
                        let V::Inst(sid) = shifted else { continue };
                        let Op::Bin(Bin::LShr, at, by) = self.insts[sid as usize].op else {
                            continue;
                        };
                        if self.int_k(by) != Some((32, 2)) {
                            continue;
                        }
                        if let Some((_, offset)) = self.bw_row_aligned_address(at) {
                            dwords.push((i, (offset >> 2) & 3));
                        }
                    }
                    _ => {}
                }
            }
        }
        for (i, dword) in dwords {
            repl[i as usize] = Some(self.i32(dword));
        }
        if repl.iter().all(Option::is_none) {
            return false;
        }
        if fused_loads > 0 {
            record_cbuffer_rows_fused(fused_loads);
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&i| repl[i as usize].is_none());
        }
        self.rewrite_values(&repl);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::shader::Shader;

    fn count_cbv_loads(m: &Module) -> usize {
        m.blocks
            .iter()
            .flat_map(|b| b.body.iter())
            .filter(|&&id| {
                matches!(
                    m.insts[id as usize].op,
                    Op::Call(f, _) if m.funcs[f as usize].name.starts_with("dx.op.cbufferLoadLegacy.")
                )
            })
            .count()
    }

    fn mk_idx_and_base(s: &mut Shader, b: usize) -> V {
        let i32t = s.t.i32;
        let k0 = s.m.i32(0);
        let k4 = s.m.i32(4);
        let raw = s.op(b, "loadInput.i32", Attr::ReadNone, i32t, 4, &[k0, k0]);
        s.m.bin(b, Bin::Shl, raw, k4)
    }

    fn mk_cbv_load(s: &mut Shader, b: usize, h: V, at: V, use_ubfe: bool) -> V {
        let row = if use_ubfe {
            let w = s.m.i32(28);
            let by = s.m.i32(4);
            s.op(b, "tertiary.i32", Attr::ReadNone, s.t.i32, 52, &[w, by, at])
        } else {
            let by = s.m.i32(4);
            s.m.bin(b, Bin::LShr, at, by)
        };
        s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[h, row])
    }

    #[test]
    fn fuses_same_block_row_aligned_loads_and_folds_dword_extracts() {
        let mut s = Shader::new(true);
        let b = s.entry;
        let h = s.user_data_handle();
        let base = mk_idx_and_base(&mut s, b);
        let k4 = s.m.i32(4);
        let k8 = s.m.i32(8);
        let k2 = s.m.i32(2);
        let k3 = s.m.i32(3);
        let at1 = s.m.bin(b, Bin::Or, base, k4);
        let at2 = s.m.bin(b, Bin::Add, base, k8);
        let l1 = mk_cbv_load(&mut s, b, h, at1, false);
        let l2 = mk_cbv_load(&mut s, b, h, at2, true);
        let e1 = s.m.extract(b, l1, 1);
        let e2 = s.m.extract(b, l2, 2);
        let dw_ubfe = s.op(b, "tertiary.i32", Attr::ReadNone, s.t.i32, 52, &[k2, k2, at1]);
        let sh2 = s.m.bin(b, Bin::LShr, at2, k2);
        let dw_and = s.m.bin(b, Bin::And, sh2, k3);
        let s1 = s.m.bin(b, Bin::Add, e1, dw_ubfe);
        let s2 = s.m.bin(b, Bin::Add, e2, dw_and);
        let _ = s.m.bin(b, Bin::Add, s1, s2);
        s.m.terminate(b, Term::Ret);
        s.m.verify().expect("valid before");

        let before = wavec_ir_stage0_stats().2;
        assert!(s.m.fuse_cbuffer_rows(true));
        s.m.verify().expect("valid after");
        assert_eq!(count_cbv_loads(&s.m), 1);
        assert!(wavec_ir_stage0_stats().2 >= before + 1);
        // Check dword extracts folded to constants 1 and 2.
        let V::Inst(s1_id) = s1 else { unreachable!() };
        let V::Inst(s2_id) = s2 else { unreachable!() };
        assert!(matches!(s.m.insts[s1_id as usize].op, Op::Bin(Bin::Add, _, rhs) if s.m.int_k(rhs) == Some((32, 1))));
        assert!(matches!(s.m.insts[s2_id as usize].op, Op::Bin(Bin::Add, _, rhs) if s.m.int_k(rhs) == Some((32, 2))));
    }

    #[test]
    fn fuses_dominated_cross_block_but_not_sibling_non_dominated_blocks() {
        let mut s = Shader::new(true);
        let entry = s.entry;
        let then_b = s.m.new_block();
        let else_b = s.m.new_block();
        let child_b = s.m.new_block();
        let merge_b = s.m.new_block();
        let h = s.user_data_handle();
        let base = mk_idx_and_base(&mut s, entry);
        let k0 = s.m.i32(0);
        let k4 = s.m.i32(4);
        let k16 = s.m.i32(16);
        let k20 = s.m.i32(20);
        let cond = s.m.cmp(entry, pred::NE, base, k0);
        // Row 0 loaded in entry (dominates child_b and then_b/else_b).
        let _l_dom = mk_cbv_load(&mut s, entry, h, base, false);
        s.m.terminate(entry, Term::CondBr(cond, then_b, else_b));
        // Row 1 loaded in sibling then_b (does NOT dominate else_b).
        let at_then = s.m.bin(then_b, Bin::Add, base, k16);
        let _l_then = mk_cbv_load(&mut s, then_b, h, at_then, false);
        // Row 0 + 4 in then_b IS dominated by entry.
        let at_dom_hit = s.m.bin(then_b, Bin::Add, base, k4);
        let _l_dom_hit = mk_cbv_load(&mut s, then_b, h, at_dom_hit, false);
        s.m.terminate(then_b, Term::Br(child_b));
        s.m.terminate(child_b, Term::Br(merge_b));
        // Row 1 + 4 in else_b is NOT dominated by then_b, so must stay!
        let at_else = s.m.bin(else_b, Bin::Add, base, k20);
        let _l_else = mk_cbv_load(&mut s, else_b, h, at_else, false);
        s.m.terminate(else_b, Term::Br(merge_b));
        s.m.terminate(merge_b, Term::Ret);
        s.m.verify().expect("valid before");

        assert!(s.m.fuse_cbuffer_rows(true));
        s.m.verify().expect("valid after");
        // entry row 0 + then_b row 1 + else_b row 1 = 3 (only then_b row 0 fused).
        assert_eq!(count_cbv_loads(&s.m), 3);
    }

    #[test]
    fn refuses_unaligned_base_and_keeps_pixel_derivatives_intact() {
        let mut s = Shader::new(true);
        s.m.set_pixel(true);
        let b = s.entry;
        let h = s.user_data_handle();
        let k0 = s.m.i32(0);
        let k4 = s.m.i32(4);
        let k8 = s.m.i32(8);
        let raw = s.op(b, "loadInput.i32", Attr::ReadNone, s.t.i32, 4, &[k0, k0]);
        // Unaligned dynamic address (low 4 bits unknown).
        let unal1 = s.m.bin(b, Bin::Add, raw, k4);
        let unal2 = s.m.bin(b, Bin::Add, raw, k8);
        let _ = mk_cbv_load(&mut s, b, h, unal1, false);
        let _ = mk_cbv_load(&mut s, b, h, unal2, false);
        // Derivative op must never be deleted or hoisted.
        let coord = s.op(b, "loadInput.f32", Attr::ReadNone, s.t.f32, 4, &[k0, k0]);
        let deriv = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 83, &[coord]);
        let V::Inst(deriv_id) = deriv else { unreachable!() };
        let deriv_i = s.m.cast(b, Cast::Bitcast, deriv, s.t.i32);
        let d_base = s.m.bin(b, Bin::Shl, deriv_i, k4);
        let _ = mk_cbv_load(&mut s, b, h, d_base, false);
        s.m.terminate(b, Term::Ret);
        s.m.verify().expect("valid before");

        assert!(!s.m.fuse_cbuffer_rows(true));
        s.m.verify().expect("valid after");
        assert!(s.m.blocks[b].body.contains(&deriv_id));
        assert_eq!(count_cbv_loads(&s.m), 3);
    }

    #[test]
    fn respects_wrapping_sum_and_same_block_only_mode() {
        let mut s = Shader::new(true);
        let entry = s.entry;
        let child = s.m.new_block();
        let h = s.user_data_handle();
        let base = mk_idx_and_base(&mut s, entry);
        let k4 = s.m.i32(4);
        let k16 = s.m.i32(16);
        let k_neg12 = s.m.i32((-12i32) as u32);
        // (base + 16) + (-12) == base + 4 (same row 0 as base!)
        let t1 = s.m.bin(entry, Bin::Add, base, k16);
        let t2 = s.m.bin(entry, Bin::Add, t1, k_neg12);
        let _l1 = mk_cbv_load(&mut s, entry, h, base, false);
        let _l2 = mk_cbv_load(&mut s, entry, h, t2, false);
        s.m.terminate(entry, Term::Br(child));
        let at_child = s.m.bin(child, Bin::Add, base, k4);
        let _l3 = mk_cbv_load(&mut s, child, h, at_child, false);
        s.m.terminate(child, Term::Ret);
        s.m.verify().expect("valid before");

        // cross_block = false fuses only within entry (3 -> 2).
        assert!(s.m.fuse_cbuffer_rows(false));
        s.m.verify().expect("valid after");
        assert_eq!(count_cbv_loads(&s.m), 2);
        // cross_block = true fuses child against entry (2 -> 1).
        assert!(s.m.fuse_cbuffer_rows(true));
        s.m.verify().expect("valid after");
        assert_eq!(count_cbv_loads(&s.m), 1);
    }

    #[test]
    fn kill_switch_disables_fuse_cbuffer_rows() {
        crate::emit::with_fuse_cbuffer_rows(false, || {
            assert!(!crate::emit::fuse_cbuffer_rows_enabled());
        });
        crate::emit::with_fuse_cbuffer_rows(true, || {
            assert!(crate::emit::fuse_cbuffer_rows_enabled());
        });
    }
}
