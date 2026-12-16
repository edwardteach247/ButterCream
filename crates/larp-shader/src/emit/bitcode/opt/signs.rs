// Contains work from Larp-Lite (https://git.gtahub.st/oplite/Larp-Lite), GPL-3.0-or-later.
//! Backward use-liveness negative-zero sign-fixup elimination (`drop_zero_signs`,
//! `55-larp-lite` `bf51c70f`, `YakovSSH`, GPL-3.0-or-later).
//!
//! Strips `FMax`/`FMin` `±0.0` sign-fixup `Select`s (`Module::zero_signs`)
//! whenever no downstream use observes the sign of zero (100% bit-exact across
//! all GPUs and stages).

use std::collections::HashMap;

use super::super::{Bin, Cast, Module, Op, Term, TypeDef, V, for_each_operand};

impl Module {
    /// Drops `FMax`/`FMin` `±0.0` sign-fixup selects ([`Module::zero_signs`])
    /// whose result can differ from the plain `FMax`/`FMin` only in the sign of
    /// zero, whenever no downstream instruction can observe `+0.0` vs `-0.0`.
    pub(super) fn drop_zero_signs(&mut self) -> bool {
        if self.zero_signs.is_empty() {
            return false;
        }
        let mut uses: Vec<Vec<u32>> = vec![Vec::new(); self.insts.len()];
        let mut seen: Vec<(bool, bool)> = vec![(false, false); self.insts.len()];
        let mut work = Vec::new();
        for blk in &self.blocks {
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                seen[c as usize] = (true, true);
                work.push(c);
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(x) = v {
                        uses[x as usize].push(i);
                    }
                });
                work.push(i);
            }
        }
        while let Some(i) = work.pop() {
            let mut operands = Vec::new();
            for_each_operand(&self.insts[i as usize].op, |v| operands.push(v));
            for (k, v) in operands.into_iter().enumerate() {
                let V::Inst(x) = v else { continue };
                let (zero, sign) = self.sign_use(i, k, seen[i as usize]);
                let old = seen[x as usize];
                let new = (old.0 | zero, old.1 | sign);
                if new != old {
                    seen[x as usize] = new;
                    work.push(x);
                }
            }
        }
        let mut gone: HashMap<V, V> = HashMap::new();
        for &i in &self.zero_signs {
            if (i as usize) < self.insts.len()
                && let Op::Select(_, _, plain) = self.insts[i as usize].op
                && !uses[i as usize].is_empty()
                && !seen[i as usize].0
            {
                gone.insert(V::Inst(i), plain);
            }
        }
        if gone.is_empty() {
            return false;
        }
        let resolve = |mut v: V| {
            while let Some(&to) = gone.get(&v) {
                v = to;
            }
            v
        };
        for inst in &mut self.insts {
            super::map_operands(&mut inst.op, resolve);
        }
        true
    }

    /// What a change of operand `k` of instruction `i` can show, given what its
    /// result's can (`(zero, sign)`): a change between `+0.0` and `-0.0`, and a
    /// change of bit 31 whatever the rest.
    fn sign_use(&self, i: u32, k: usize, result: (bool, bool)) -> (bool, bool) {
        const SHOWS: (bool, bool) = (true, true);
        const HIDES: (bool, bool) = (false, false);
        let (zero, sign) = result;
        let inst = &self.insts[i as usize];
        let int = self.int_bits(inst.ty) == Some(32);
        let float = matches!(self.types[inst.ty.0 as usize], TypeDef::Float);
        let constant = |v: V| self.int_k(v).filter(|k| k.0 == 32).map(|k| k.1 as u32);
        match &inst.op {
            // The same bits, or one of the operands.
            Op::Cast(Cast::Bitcast, _) | Op::Phi(_) => (zero, sign),
            Op::Select(..) if k == 0 => SHOWS,
            // The fixed zero is taken for two zeros alone.
            Op::Select(..) if k == 1 && self.zero_signs.contains(&i) => (zero, zero),
            Op::Select(..) => (zero, sign),
            // Floats compare without the sign of a zero (`OEQ..=TRUE` are 1..=15).
            Op::Cmp(p, ..) if *p <= 15 => (false, true),
            Op::Cast(Cast::FpToUi | Cast::FpToSi, _) => (false, true),
            // Sums and products of a zero: the same but for the sign of a zero.
            Op::Bin(Bin::Add | Bin::Sub | Bin::Mul, ..) if float => (zero, true),
            // Float division: the dividend alone.
            Op::Bin(Bin::SDiv, ..) if float && k == 0 => (zero, true),
            // A mask without bit 31 (the size of a float), a shift that drops it.
            Op::Bin(Bin::And, a, b) if int => {
                let other = constant(if k == 0 { *b } else { *a });
                if other.is_some_and(|m| m >> 31 == 0) {
                    HIDES
                } else {
                    (sign, sign)
                }
            }
            Op::Bin(Bin::Shl, _, b) if int && k == 0 => match constant(*b) {
                Some(1..=31) => HIDES,
                _ => SHOWS,
            },
            // A sign turned: a zero stays a zero.
            Op::Bin(Bin::Xor, a, b) if int => {
                let other = constant(if k == 0 { *b } else { *a });
                if other == Some(0x8000_0000) {
                    (zero, sign)
                } else {
                    (sign, sign)
                }
            }
            Op::Bin(Bin::Or, ..) if int => (sign, sign),
            Op::Call(f, args) if k > 0 => {
                let Some(func) = self.funcs.get(*f as usize) else {
                    return SHOWS;
                };
                let Some((32, op)) = self.int_k(args[0]) else {
                    return SHOWS;
                };
                match (func.name.as_str(), op) {
                    // FAbs.
                    ("dx.op.unary.f32", 6) => HIDES,
                    // Saturate, Sin, Frc, Sqrt and the roundings: zero to zero.
                    ("dx.op.unary.f32", 7 | 13 | 22 | 24 | 26..=29) => (zero, true),
                    // Cos, Exp, Log: one value for both zeros.
                    ("dx.op.unary.f32", 12 | 21 | 23) => (false, true),
                    // IsNaN, IsInf, IsFinite.
                    ("dx.op.isSpecialFloat.f32", 8..=10) => (false, true),
                    // FMax, FMin.
                    ("dx.op.binary.f32", 35 | 36) => (zero, true),
                    // FMad, Fma; Dot2 to Dot4.
                    ("dx.op.tertiary.f32", 46 | 47) => (zero, true),
                    ("dx.op.dot2.f32" | "dx.op.dot3.f32" | "dx.op.dot4.f32", _) => (zero, true),
                    _ => SHOWS,
                }
            }
            _ => SHOWS,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::Attr;

    fn base_mod() -> (Module, usize) {
        let mut m = Module::default();
        let void = m.void();
        let ty = m.func_ty(void, vec![]);
        m.ptr(ty);
        m.function("main", ty, None, true);
        let b = m.new_block();
        (m, b)
    }

    #[test]
    fn drop_zero_signs_strips_unobserved_fixup_and_keeps_stored_sign() {
        let (mut m, b) = base_mod();
        let f32t = m.float();
        let i32t = m.int(32);
        let arr = m.array(8, f32t);
        let lds = m.global("lds", arr, 3);
        let bin_ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        m.ptr(bin_ty);
        let fmax = m.function("dx.op.binary.f32", bin_ty, Some(Attr::ReadNone), false);
        let un_ty = m.func_ty(f32t, vec![i32t, f32t]);
        m.ptr(un_ty);
        let fabs = m.function("dx.op.unary.f32", un_ty, Some(Attr::ReadNone), false);

        let (op35, op6, zero, one, two, three) = (
            m.i32(35),
            m.i32(6),
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(3),
        );
        let p0 = m.element(b, lds, zero);
        let p1 = m.element(b, lds, one);
        let a = m.load(b, p0);
        let bb = m.load(b, p1);
        let cond = m.cmp(b, super::super::pred::OEQ, a, bb);

        // Fixup 1: consumed only by `FAbs` (hides sign of zero) -> MUST be stripped!
        let fzero = m.f32(0);
        let plain1 = m.call(b, fmax, vec![op35, a, bb]);
        let fix1 = m.select(b, cond, fzero, plain1);
        m.note_zero_sign(fix1);
        let abs1 = m.call(b, fabs, vec![op6, fix1]);
        let p2 = m.element(b, lds, two);
        m.store(b, p2, abs1);

        // Fixup 2: stored directly to LDS (observes sign bit) -> MUST be kept!
        let plain2 = m.call(b, fmax, vec![op35, a, bb]);
        let fix2 = m.select(b, cond, fzero, plain2);
        m.note_zero_sign(fix2);
        let p3 = m.element(b, lds, three);
        m.store(b, p3, fix2);
        m.terminate(b, Term::Ret);

        assert!(m.drop_zero_signs());
        let V::Inst(abs_i) = abs1 else { unreachable!() };
        assert!(
            matches!(&m.insts[abs_i as usize].op, Op::Call(_, args) if args[1] == plain1),
            "FAbs should read plain fmax directly"
        );
        let store2 = m.blocks[b].body.last().copied().unwrap();
        assert!(
            matches!(m.insts[store2 as usize].op, Op::Store(_, val) if val == fix2),
            "Direct store must keep its zero-sign fixup"
        );
        m.write();
    }
}
