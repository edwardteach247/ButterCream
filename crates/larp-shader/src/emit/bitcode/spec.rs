//! Sound post-lowering specialization passes (`Mangrove` `spec.rs`):
//! - `LARP_MAXMIN_PROVE` ([`Module::prove_maxmin_fixes`]): eliminates `v_max_f32` /
//!   `v_min_f32` two-zero ordering fixups whenever [`Fact`] proves `(-0, +0)` is
//!   impossible (supports both the bitmask zero-check shape and `OPT_MINMAX_EQUAL`
//!   `fcmp oeq a, b`).
//! - `LARP_CLAMP_PROVE` ([`Module::prove_clamps`]): eliminates `UMin(x, K)` buffer /
//!   heap-index clamps whenever unsigned upper-bound analysis ([`Module::umax`])
//!   proves `x <= K` for every input.

use std::collections::HashMap;

use super::legacy::Fact;
use super::{Bin, Cast, Const, Module, Op, Term, TypeDef, V, pred};

/// What one run of a pass found in a module.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Found {
    pub seen: u32,
    pub proven: u32,
}

const FMAX: i64 = 35;
const FMIN: i64 = 36;
const UMIN: i64 = 40;
const THREAD_ID_IN_GROUP: i64 = 95;
const FLATTENED_THREAD_ID_IN_GROUP: i64 = 96;
const COUNT_BITS: i64 = 31;

const U32: u64 = 0xFFFF_FFFF;

/// Whether the two-zero fixup is the identity from the facts of FMax/FMin's two operands.
pub(crate) fn fix_is_identity(a: Fact, b: Fact, a_bits: Option<u32>, b_bits: Option<u32>) -> bool {
    let never_zero = |f: Fact, k: Option<u32>| k.map_or(f.nonzero, |k| k & 0x7FFF_FFFF != 0);
    let never_neg_zero = |f: Fact, k: Option<u32>| k.map_or(f.plus_zero, |k| k != 0x8000_0000);
    never_zero(a, a_bits)
        || never_zero(b, b_bits)
        || (never_neg_zero(a, a_bits) && never_neg_zero(b, b_bits))
}

impl Module {
    fn spec_dx_op(&self, f: u32, args: &[V]) -> Option<i64> {
        if !self.funcs[f as usize].name.starts_with("dx.op.") {
            return None;
        }
        let V::Const(c) = *args.first()? else { return None };
        match self.consts[c as usize].1 {
            Const::Int(k) => Some(k),
            _ => None,
        }
    }

    fn spec_float_bits(&self, v: V) -> Option<u32> {
        let V::Const(c) = v else { return None };
        match self.consts[c as usize].1 {
            Const::Float(bits) => Some(bits),
            _ => None,
        }
    }

    fn spec_width(&self, v: V) -> Option<u32> {
        match self.types[self.type_of(v).0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    fn spec_int(&self, v: V) -> Option<u64> {
        let V::Const(c) = v else { return None };
        let bits = self.spec_width(v)?;
        if bits > 32 {
            return None;
        }
        match self.consts[c as usize].1 {
            Const::Int(k) => Some(k as u64 & ((1u64 << bits) - 1)),
            _ => None,
        }
    }

    fn spec_float_of_int(&self, v: V) -> Option<V> {
        let V::Inst(i) = v else { return None };
        match self.insts[i as usize].op {
            Op::Cast(Cast::Bitcast, x)
                if matches!(self.types[self.type_of(x).0 as usize], TypeDef::Float) =>
            {
                Some(x)
            }
            _ => None,
        }
    }

    fn magnitude_nonzero(&self, v: V, memo: &mut HashMap<V, Fact>, depth: u32) -> bool {
        if depth > 16 {
            return false;
        }
        if let Some(k) = self.spec_int(v) {
            return k & 0x7FFF_FFFF != 0;
        }
        if let Some(x) = self.spec_float_of_int(v) {
            return match self.spec_float_bits(x) {
                Some(bits) => bits & 0x7FFF_FFFF != 0,
                None => self.fact(x, memo, 0).nonzero,
            };
        }
        let V::Inst(i) = v else { return false };
        match self.insts[i as usize].op {
            Op::Bin(Bin::Or, a, b) => {
                self.magnitude_nonzero(a, memo, depth + 1)
                    || self.magnitude_nonzero(b, memo, depth + 1)
            }
            _ => false,
        }
    }

    fn maxmin_fix(&self, s: u32, memo: &mut HashMap<V, Fact>) -> Option<(V, V, V, bool, bool)> {
        let Op::Select(c, signed, r) = self.insts[s as usize].op else {
            return None;
        };
        let V::Inst(ri) = r else { return None };
        let Op::Call(f, ref args) = self.insts[ri as usize].op else {
            return None;
        };
        let op = self.spec_dx_op(f, args)?;
        if op != FMAX && op != FMIN {
            return None;
        }
        let (a, b) = (*args.get(1)?, *args.get(2)?);
        let is_bits_of = |v: V, fv: V| -> bool {
            if self.spec_float_of_int(v) == Some(fv) {
                return true;
            }
            let V::Inst(fi) = fv else { return false };
            matches!(self.insts[fi as usize].op, Op::Cast(Cast::Bitcast, y) if y == v)
        };
        let from_operands =
            |v: V| -> bool { is_bits_of(v, a) || is_bits_of(v, b) || self.spec_int(v).is_some() };
        let V::Inst(ci) = c else { return None };
        // Shape A: `OPT_MINMAX_EQUAL` (`fcmp oeq a, b`, `signed = bitcast((and|or)(bits(a), bits(b)))`).
        if let Op::Cmp(pred::OEQ, p, q) = self.insts[ci as usize].op
            && ((p == a && q == b) || (p == b && q == a))
        {
            let expected_bin = if op == FMAX { Bin::And } else { Bin::Or };
            let joined_ok = match signed {
                V::Inst(si) => match self.insts[si as usize].op {
                    Op::Cast(Cast::Bitcast, V::Inst(yi)) => match self.insts[yi as usize].op {
                        Op::Bin(bin, x1, x2) if bin == expected_bin => {
                            (is_bits_of(x1, a) && is_bits_of(x2, b))
                                || (is_bits_of(x1, b) && is_bits_of(x2, a))
                        }
                        _ => false,
                    },
                    _ => false,
                },
                _ => false,
            };
            if joined_ok {
                // When `a == b` and neither is `-0` (or either is nonzero), `signed` == `r`
                // (for any equal finite non-zero pair, `a & a == a | a == a == r`).
                return Some((r, a, b, false, true));
            }
        }
        // Shape B: bitmask zero check (`icmp eq (and X, 0x7FFFFFFF), 0`).
        let Op::Cmp(pred::EQ, p, q) = self.insts[ci as usize].op else {
            return None;
        };
        let masked = if self.spec_int(q) == Some(0) {
            p
        } else if self.spec_int(p) == Some(0) {
            q
        } else {
            return None;
        };
        let V::Inst(mi) = masked else { return None };
        let Op::Bin(Bin::And, x, m) = self.insts[mi as usize].op else {
            return None;
        };
        let x = if self.spec_int(m) == Some(0x7FFF_FFFF) {
            x
        } else if self.spec_int(x) == Some(0x7FFF_FFFF) {
            m
        } else {
            return None;
        };
        let shaped = match x {
            V::Inst(xi) => match self.insts[xi as usize].op {
                Op::Bin(Bin::Or, p, q) => from_operands(p) && from_operands(q),
                _ => from_operands(x),
            },
            _ => false,
        };
        if !shaped {
            return None;
        }
        let zero_bits = |v: V| from_operands(v) && self.spec_int(v).is_none_or(|k| k == 0);
        let zero_at_plus_zeros = self.spec_float_bits(signed) == Some(0)
            || match signed {
                V::Inst(si) => match self.insts[si as usize].op {
                    Op::Cast(Cast::Bitcast, y) => match y {
                        V::Inst(yi) => match self.insts[yi as usize].op {
                            Op::Bin(Bin::And | Bin::Or, p, q) => zero_bits(p) && zero_bits(q),
                            _ => zero_bits(y),
                        },
                        _ => self.spec_int(y) == Some(0),
                    },
                    _ => false,
                },
                _ => false,
            };
        Some((r, a, b, self.magnitude_nonzero(x, memo, 0), zero_at_plus_zeros))
    }

    /// `LARP_MAXMIN_PROVE`: replaces every proven-identity two-zero fixup with its FMax/FMin.
    pub(crate) fn prove_maxmin_fixes(&mut self) -> Found {
        let reached = self.reached();
        let mut memo = HashMap::new();
        let mut repl: HashMap<u32, V> = HashMap::new();
        let mut found = Found::default();
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &s in &blk.body {
                let Some((r, a, b, cond_false, zero_ok)) = self.maxmin_fix(s, &mut memo) else {
                    continue;
                };
                found.seen += 1;
                let ok = cond_false
                    || (zero_ok && {
                        let (fa, fb) = (self.fact(a, &mut memo, 0), self.fact(b, &mut memo, 0));
                        fix_is_identity(fa, fb, self.spec_float_bits(a), self.spec_float_bits(b))
                    });
                if ok {
                    found.proven += 1;
                    repl.insert(s, r);
                }
            }
        }
        self.spec_replace(&repl);
        found
    }

    /// Sound unsigned upper bound of integer value `v` (`U32` when unknown).
    pub(crate) fn umax(&self, v: V, memo: &mut HashMap<V, u64>, depth: u32) -> u64 {
        let Some(width) = self.spec_width(v) else {
            return U32;
        };
        if width > 32 {
            return U32;
        }
        let top = (1u64 << width) - 1;
        if let Some(k) = self.spec_int(v) {
            return k;
        }
        let V::Inst(i) = v else { return top };
        if let Some(&b) = memo.get(&v) {
            return b;
        }
        if depth > 64 {
            return top;
        }
        memo.insert(v, top);
        let b = self.umax_of(i, top, memo, depth + 1).min(top);
        memo.insert(v, b);
        b
    }

    fn umax_of(&self, i: u32, top: u64, memo: &mut HashMap<V, u64>, depth: u32) -> u64 {
        let pow2_below = |m: u64| {
            if m == 0 {
                0
            } else {
                (1u64 << (64 - m.leading_zeros())) - 1
            }
        };
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                let k = self.spec_int(b);
                match op {
                    Bin::LShr => match k {
                        Some(k) if k < 64 => self.umax(a, memo, depth) >> k,
                        _ => self.umax(a, memo, depth),
                    },
                    Bin::Shl => match k {
                        Some(k) if k < 32 => {
                            let m = self.umax(a, memo, depth) << k;
                            if m <= top { m } else { top }
                        }
                        _ => top,
                    },
                    Bin::And => self.umax(a, memo, depth).min(self.umax(b, memo, depth)),
                    Bin::Add => {
                        let s = self.umax(a, memo, depth) + self.umax(b, memo, depth);
                        if s <= top { s } else { top }
                    }
                    Bin::Mul => {
                        let p = self
                            .umax(a, memo, depth)
                            .saturating_mul(self.umax(b, memo, depth));
                        if p <= top { p } else { top }
                    }
                    Bin::Or | Bin::Xor => {
                        pow2_below(self.umax(a, memo, depth).max(self.umax(b, memo, depth)))
                    }
                    Bin::UDiv => match k {
                        Some(d) if d > 0 => self.umax(a, memo, depth) / d,
                        _ => top,
                    },
                    Bin::URem => match k {
                        Some(d) if d > 0 => self.umax(a, memo, depth).min(d - 1),
                        _ => top,
                    },
                    _ => top,
                }
            }
            Op::Cast(Cast::ZExt, x) => match self.spec_width(x) {
                Some(w) if w < 32 => self.umax(x, memo, depth).min((1u64 << w) - 1),
                _ => top,
            },
            Op::Select(_, t, f) => self.umax(t, memo, depth).max(self.umax(f, memo, depth)),
            Op::Phi(ref incoming) => {
                // Unpopulated placeholder phis exist during `Lower` (before `fill_phis`) and
                // for detached scrubbed ops; an empty phi has no proven upper bound.
                if incoming.is_empty() {
                    return top;
                }
                let mut m = 0;
                for &(x, _) in incoming {
                    m = m.max(self.umax(x, memo, depth));
                    if m >= top {
                        return top;
                    }
                }
                m
            }
            Op::Call(f, ref args) => match self.spec_dx_op(f, args) {
                Some(UMIN) if args.len() >= 3 => {
                    self.umax(args[1], memo, depth).min(self.umax(args[2], memo, depth))
                }
                Some(THREAD_ID_IN_GROUP | FLATTENED_THREAD_ID_IN_GROUP) => 1023,
                Some(COUNT_BITS) => 64,
                _ => top,
            },
            _ => top,
        }
    }

    /// `LARP_CLAMP_PROVE`: drops every `UMin(x, K)` whose operand is proved `<= K`.
    pub(crate) fn prove_clamps(&mut self) -> Found {
        let reached = self.reached();
        let mut memo = HashMap::new();
        let mut repl: HashMap<u32, V> = HashMap::new();
        let mut found = Found::default();
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &s in &blk.body {
                let Op::Call(f, ref args) = self.insts[s as usize].op else {
                    continue;
                };
                if self.spec_dx_op(f, args) != Some(UMIN) || args.len() < 3 {
                    continue;
                }
                let (x, k) = match (self.spec_int(args[1]), self.spec_int(args[2])) {
                    (None, Some(k)) => (args[1], k),
                    (Some(k), None) => (args[2], k),
                    _ => continue,
                };
                if self.spec_width(x) != Some(32) {
                    continue;
                }
                found.seen += 1;
                if self.umax(x, &mut memo, 0) <= k {
                    found.proven += 1;
                    repl.insert(s, x);
                }
            }
        }
        self.spec_replace(&repl);
        found
    }

    fn spec_replace(&mut self, repl: &HashMap<u32, V>) {
        if repl.is_empty() {
            return;
        }
        let map = |v: V| match v {
            V::Inst(i) => repl.get(&i).copied().unwrap_or(v),
            _ => v,
        };
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(map(c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                super::opt::map_operands(&mut insts[i as usize].op, map);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NEG_ZERO: u32 = 0x8000_0000;

    #[test]
    fn fix_rule_rejects_neg_zero_and_accepts_nonneg_or_nonzero() {
        let u = Fact::UNKNOWN;
        let k = |x: u32| (Fact::of_bits(x), Some(x));
        let (f1, k1) = k(1.0f32.to_bits());
        let (fnz, knz) = k(NEG_ZERO);
        let (fpz, kpz) = k(0);
        assert!(fix_is_identity(f1, u, k1, None));
        assert!(!fix_is_identity(fnz, u, knz, None));
        assert!(!fix_is_identity(fpz, u, kpz, None));
        assert!(fix_is_identity(fpz, fpz, kpz, kpz));
    }

    #[test]
    fn bounded_clamps_go_and_unknown_stay() {
        use super::super::Attr;
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let f3 = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(f3);
        let f2 = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(f2);
        let binary = m.function("dx.op.binary.i32", f3, Some(Attr::ReadNone), false);
        let tid = m.function("dx.op.threadIdInGroup.i32", f2, Some(Attr::ReadNone), false);
        let reads = m.function("dx.op.bufferLoad.i32", f2, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", f2, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let (k0, k2, k255, k448) = (m.i32(0), m.i32(2), m.i32(255), m.i32(448));
        let (kraw, ksmall, kmin, ktid) = (
            m.i32(0x7FFF_FFC0),
            m.i32(2_097_151),
            m.i32(UMIN as u32),
            m.i32(THREAD_ID_IN_GROUP as u32),
        );
        let x = m.call(b, reads, vec![k0, k0]);
        let t = m.call(b, tid, vec![ktid, k0]);
        let a = m.bin(b, Bin::Shl, t, k2);
        let masked = m.bin(b, Bin::And, x, k255);
        let added = m.bin(b, Bin::Add, masked, k448);
        let divided = m.bin(b, Bin::UDiv, t, x);
        let inputs = [a, x, added, divided];
        let bounds = [kraw, kraw, ksmall, kraw];
        let mut clamps = [k0; 4];
        for k in 0..4 {
            clamps[k] = m.call(b, binary, vec![kmin, inputs[k], bounds[k]]);
            m.call(b, writes, vec![clamps[k], k0]);
        }
        m.terminate(b, Term::Ret);
        let found = m.prove_clamps();
        assert_eq!(found, Found { seen: 4, proven: 2 });
    }

    #[test]
    fn umax_of_empty_phi_is_unbounded() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let b0 = m.new_block();
        let b1 = m.new_block();
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k3 = m.i32(3);
        let k7 = m.i32(7);

        // Unpopulated placeholder phi (as seen during lowering before `fill_phis`).
        let empty = m.phi(b1, i32t);
        let empty_plus_one = m.bin(b1, Bin::Add, empty, k1);
        let empty_masked = m.bin(b1, Bin::And, empty, k7);

        let mut memo = HashMap::new();
        assert_eq!(m.umax(empty, &mut memo, 0), U32);
        assert_eq!(m.umax(empty_plus_one, &mut memo, 0), U32);
        assert_eq!(m.umax(empty_masked, &mut memo, 0), 7);

        // Populated bounded join phi stays bounded; self-incrementing loop phi stays unbounded.
        let bounded = m.phi(b1, i32t);
        m.set_phi(bounded, vec![(k0, b0), (k3, b1)]);
        let loop_iv = m.phi(b1, i32t);
        let next_iv = m.bin(b1, Bin::Add, loop_iv, k1);
        m.set_phi(loop_iv, vec![(k0, b0), (next_iv, b1)]);

        memo.clear();
        assert_eq!(m.umax(bounded, &mut memo, 0), 3);
        assert_eq!(m.umax(loop_iv, &mut memo, 0), U32);
    }
}
