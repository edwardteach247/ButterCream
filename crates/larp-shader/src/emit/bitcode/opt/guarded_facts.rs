//! [`FOLD`](super::FOLD): monotone guarded-demand simplification of `select`
//! chains and `and` guards (`Module::simplify_guarded_uses`, ported from
//! `larpcity/larp` #5974).
//!
//! A value's demand is two small sets of `i1` values: those known `true` and
//! those known `false` in every lane where the value is read. Using a monotone
//! lattice instead of a single-polar domain preserves facts when a `select`
//! is reached both as the false arm of another `select` and unguarded.
//!
//! Transfer, from a demand `d = (T, F)`:
//! - `select(c, t, f)`: `c` gets `d`; `t` gets `(T + conj(c), F)`; `f` gets
//!   `(T, F + disj(c))`, where `conj` splits an `and` tree into its leaves and
//!   `disj` an `or` tree. When `d` already says which way `c` goes, only that
//!   arm is read, with `d`, and `c` gets nothing known.
//! - `and(a, b)` (`i1`): `a` gets `d`, `b` gets `(T + conj(a), F)` (operands
//!   in id order) when `b` passes the bounded poison-free cone check.
//! - a phi: the facts whose definition strictly dominates the phi's block
//!   (`gb != b`), on every incoming value.
//! - a pure per-lane operation that cannot trap or touch neighbor lanes: `d` on
//!   every operand; any other: nothing.
//!
//! Every transfer only adds facts up to [`MAX_SET`], computing a sound,
//! deterministic post-fixpoint (work-list order matters only when [`MAX_SET`]
//! saturates, and termination is guaranteed because each value's demand strictly
//! shrinks).

use super::super::{Bin, Cast, Func, Module, Op, Term, TypeDef, V, for_each_operand};
use super::{Effect, dominates, map_operands};

const MAX_SET: usize = 8;

/// Small sorted set of `i1` instruction ids; an insert into a full set is
/// dropped (fewer facts: still exact).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Set {
    items: [u32; MAX_SET],
    len: u8,
}

impl Set {
    const EMPTY: Self = Self {
        items: [0; MAX_SET],
        len: 0,
    };

    fn as_slice(&self) -> &[u32] {
        &self.items[..self.len as usize]
    }

    fn contains(&self, id: u32) -> bool {
        self.as_slice().binary_search(&id).is_ok()
    }

    fn insert(&mut self, id: u32) {
        if let Err(pos) = self.as_slice().binary_search(&id)
            && (self.len as usize) < MAX_SET
        {
            let len = self.len as usize;
            self.items.copy_within(pos..len, pos + 1);
            self.items[pos] = id;
            self.len += 1;
        }
    }

    /// The leaves of `v`'s tree of `bin` (`and` or `or`), at most 8 deep.
    fn leaves(insts: &[super::super::Inst], v: V, bin: Bin) -> Self {
        let mut out = Self::EMPTY;
        let mut stack = [(v, 8u8); 16];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let (cur, depth) = stack[sp];
            let V::Inst(id) = cur else { continue };
            match insts[id as usize].op {
                Op::Bin(b, x, y) if b == bin && depth > 0 && sp + 2 <= stack.len() => {
                    stack[sp] = (y, depth - 1);
                    stack[sp + 1] = (x, depth - 1);
                    sp += 2;
                }
                _ => out.insert(id),
            }
        }
        out
    }

    fn intersect(self, other: Self) -> Self {
        let mut out = Self::EMPTY;
        for &id in self.as_slice() {
            if other.contains(id) {
                out.items[out.len as usize] = id;
                out.len += 1;
            }
        }
        out
    }

    fn union(mut self, other: Self) -> Self {
        for &id in other.as_slice() {
            self.insert(id);
        }
        self
    }

    fn filter_dom(self, def_block: &[usize], idom: &[usize], b: usize) -> Self {
        let mut out = Self::EMPTY;
        for &id in self.as_slice() {
            let gb = def_block[id as usize];
            if gb != usize::MAX && gb != b && dominates(idom, gb, b) {
                out.items[out.len as usize] = id;
                out.len += 1;
            }
        }
        out
    }
}

/// What is known where a value is read: `None` = not read at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Facts {
    t: Set,
    f: Set,
}

impl Facts {
    const NONE: Self = Self {
        t: Set::EMPTY,
        f: Set::EMPTY,
    };

    fn known(&self) -> bool {
        self.t.len > 0 || self.f.len > 0
    }
}

fn join(a: Option<Facts>, b: Facts) -> Facts {
    match a {
        None => b,
        Some(a) => Facts {
            t: a.t.intersect(b.t),
            f: a.f.intersect(b.f),
        },
    }
}

type Insts = [super::super::Inst];

fn implied_true(insts: &Insts, v: V, s: &Set, depth: u8) -> bool {
    let V::Inst(id) = v else { return false };
    if s.contains(id) {
        return true;
    }
    if depth == 0 {
        return false;
    }
    match insts[id as usize].op {
        Op::Bin(Bin::And, a, b) => {
            implied_true(insts, a, s, depth - 1) && implied_true(insts, b, s, depth - 1)
        }
        Op::Bin(Bin::Or, a, b) => {
            implied_true(insts, a, s, depth - 1) || implied_true(insts, b, s, depth - 1)
        }
        _ => false,
    }
}

/// `v` is false: one of its `and` leaves is a known-false value, all of its
/// `or` leaves are, or it is `xor(x, true)` with `x` known true.
fn implied_false(m: &Module, v: V, d: &Facts, depth: u8) -> bool {
    let V::Inst(id) = v else { return false };
    if d.f.contains(id) {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let inst = &m.insts[id as usize];
    match inst.op {
        Op::Bin(Bin::And, a, b) => {
            implied_false(m, a, d, depth - 1) || implied_false(m, b, d, depth - 1)
        }
        Op::Bin(Bin::Or, a, b) => {
            implied_false(m, a, d, depth - 1) && implied_false(m, b, d, depth - 1)
        }
        Op::Bin(Bin::Xor, a, b) if matches!(m.types[inst.ty.0 as usize], TypeDef::Int(1)) => {
            let is_true = |x: V| match x {
                V::Const(c) => matches!(
                    m.consts.get(c as usize),
                    Some((t, super::super::Const::Int(k)))
                        if matches!(m.types[t.0 as usize], TypeDef::Int(1)) && (*k & 1) != 0
                ),
                _ => false,
            };
            (is_true(b) && implied_true(&m.insts, a, &d.t, depth - 1))
                || (is_true(a) && implied_true(&m.insts, b, &d.t, depth - 1))
        }
        _ => false,
    }
}

fn word_test(m: &Module, c: V) -> Option<(V, u32, u32, bool)> {
    use super::pred;
    let &Op::Cmp(p, a, b) = m.op_of(c)? else {
        return None;
    };
    if !matches!(p, pred::EQ | pred::NE) {
        return None;
    }
    let split = |x, y| match (m.int_k(x), m.int_k(y)) {
        (Some((32, k)), None) => Some((y, k as u32)),
        (None, Some((32, k))) => Some((x, k as u32)),
        _ => None,
    };
    let (v, mut bits) = split(a, b)?;
    let &Op::Bin(Bin::And, x, y) = m.op_of(v)? else {
        return None;
    };
    let (mut word, mut mask) = split(x, y)?;
    if mask == 0 || bits & !mask != 0 {
        return None;
    }
    if let Some(&Op::Bin(Bin::LShr, w, k)) = m.op_of(word)
        && let Some((32, s @ 1..=31)) = m.int_k(k)
        && mask <= u32::MAX >> s
    {
        word = w;
        mask <<= s;
        bits <<= s;
    }
    matches!(word, V::Inst(_)).then_some((word, mask, bits, p == pred::EQ))
}

// A failed multi-bit equality does not say which bit was wrong.
// A single contradictory bit disproves an equality. Proving one requires
// every tested bit to be known, on the exact same SSA word.
fn known_word(m: &Module, c: V, d: &Facts) -> Option<bool> {
    let (word, mask, bits, eq) = word_test(m, c)?;
    let mut known = 0;
    for (holds, set) in [(true, d.t), (false, d.f)] {
        for &id in set.as_slice() {
            let Some((w, k, mut val, is_eq)) = word_test(m, V::Inst(id)) else {
                continue;
            };
            if w != word {
                continue;
            }
            if holds != is_eq {
                if !k.is_power_of_two() {
                    continue;
                }
                val ^= k;
            }
            if (bits ^ val) & mask & k != 0 {
                return Some(!eq);
            }
            known |= k;
        }
    }
    (known & mask == mask).then_some(eq)
}

fn implied_cond(m: &Module, c: V, d: &Facts, plan: super::hot4k::Plan) -> Option<bool> {
    if !d.known() {
        return None;
    }
    if plan == super::hot4k::Plan::Word
        && let Some(known) = known_word(m, c, d)
    {
        return Some(known);
    }
    if plan == super::hot4k::Plan::Exec
        && matches!(c, V::Inst(_))
        && m.int_bits(m.type_of(c)) == Some(1)
    {
        for (holds, set) in [(true, d.t), (false, d.f)] {
            for &id in set.as_slice() {
                if let Some(v) = m.guard_implies(V::Inst(id), holds, c, 4) {
                    return Some(v);
                }
            }
        }
    }
    if implied_true(&m.insts, c, &d.t, 8) {
        Some(true)
    } else if implied_false(m, c, d, 8) {
        Some(false)
    } else {
        None
    }
}

/// `c` itself first (a set that is full keeps it), then its leaves.
fn atoms(insts: &Insts, c: V, bin: Bin) -> Set {
    let mut s = Set::EMPTY;
    if let V::Inst(id) = c {
        s.insert(id);
    }
    s.union(Set::leaves(insts, c, bin))
}

fn arm_true(insts: &Insts, d: Facts, c: V) -> Facts {
    Facts {
        t: d.t.union(atoms(insts, c, Bin::And)),
        f: d.f,
    }
}

fn arm_false(insts: &Insts, d: Facts, c: V) -> Facts {
    Facts {
        t: d.t,
        f: d.f.union(atoms(insts, c, Bin::Or)),
    }
}

fn is_i1_and(m: &Module, i: u32) -> Option<(V, V)> {
    match m.insts[i as usize].op {
        Op::Bin(Bin::And, a, b)
            if matches!(m.types[m.insts[i as usize].ty.0 as usize], TypeDef::Int(1)) =>
        {
            Some((a, b))
        }
        _ => None,
    }
}

fn can_propagate(m: &Module, funcs: &[Func], effects: &[Effect], i: u32) -> bool {
    let inst = &m.insts[i as usize];
    match &inst.op {
        Op::Bin(op, _, _) => match m.types[inst.ty.0 as usize] {
            TypeDef::Float | TypeDef::Double => {
                matches!(op, Bin::Add | Bin::Sub | Bin::Mul | Bin::SDiv | Bin::URem)
            }
            TypeDef::Int(_) => {
                matches!(op, Bin::Add | Bin::Sub | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
            }
            _ => false,
        },
        Op::Cast(cast, _) => matches!(
            cast,
            Cast::Trunc | Cast::ZExt | Cast::SExt | Cast::UiToFp | Cast::SiToFp | Cast::Bitcast
        ),
        Op::Cmp(..) | Op::Extract(..) | Op::Select(..) => true,
        Op::Call(f, args) => {
            if effects[*f as usize] != Effect::Pure {
                return false;
            }
            let name = funcs[*f as usize].name.as_str();
            let name = name.strip_prefix("dx.op.").unwrap_or(name);
            m.is_speculatable_pure_call(name, args)
        }
        _ => false,
    }
}

fn is_poison_free_cone(m: &Module, effects: &[Effect], v: V, depth: u8) -> bool {
    match v {
        V::Global(_) | V::Func(_) => true,
        V::Const(c) => {
            !matches!(m.consts.get(c as usize), Some((_, super::super::Const::Undef)) | None)
        }
        V::Inst(id) => {
            if depth == 0 {
                return false;
            }
            let inst = &m.insts[id as usize];
            match &inst.op {
                Op::Load(_) => true,
                Op::Call(f, _) if effects[*f as usize] == Effect::Reads => true,
                _ if can_propagate(m, &m.funcs, effects, id) => {
                    let mut ok = true;
                    for_each_operand(&inst.op, |op_v| {
                        if ok {
                            ok = is_poison_free_cone(m, effects, op_v, depth - 1);
                        }
                    });
                    ok
                }
                _ => false,
            }
        }
    }
}

impl Module {
    /// Monotone guarded-demand simplification over `select` chains and `and` guards.
    /// `hot4k::Plan::Word` / `Plan::Exec` unlock exact Blackwell `sm_120` bit/guard
    /// implications; `Plan::Stock` preserves the exact baseline behavior.
    pub(super) fn simplify_guarded_uses(&mut self, plan: super::hot4k::Plan) -> bool {
        if self.blocks.is_empty() || self.insts.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let effects = self.effects();
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[i as usize] = b;
            }
        }

        let mut demand: Vec<Option<Facts>> = vec![None; self.insts.len()];
        let mut in_work = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let push = |demand: &mut [Option<Facts>],
                    in_work: &mut [bool],
                    work: &mut Vec<u32>,
                    v: V,
                    d: Facts| {
            if let V::Inst(idx) = v {
                let u = idx as usize;
                if def_block[u] != usize::MAX {
                    let merged = join(demand[u], d);
                    if Some(merged) != demand[u] {
                        demand[u] = Some(merged);
                        if !in_work[u] {
                            in_work[u] = true;
                            work.push(idx);
                        }
                    }
                }
            }
        };

        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                if self.has_effect(&effects, i) {
                    push(&mut demand, &mut in_work, &mut work, V::Inst(i), Facts::NONE);
                }
            }
            if let Some(Term::CondBr(c, ..)) = self.blocks[b].term {
                push(&mut demand, &mut in_work, &mut work, c, Facts::NONE);
            }
        }

        while let Some(i) = work.pop() {
            in_work[i as usize] = false;
            let Some(d) = demand[i as usize] else { continue };
            if let Some((a, b)) = is_i1_and(self, i) {
                let (first, second) = if a <= b { (a, b) } else { (b, a) };
                push(&mut demand, &mut in_work, &mut work, first, d);
                let sd = if is_poison_free_cone(self, &effects, second, 8) {
                    arm_true(&self.insts, d, first)
                } else {
                    d
                };
                push(&mut demand, &mut in_work, &mut work, second, sd);
                continue;
            }
            match &self.insts[i as usize].op {
                &Op::Select(c, t, f) => {
                    if let Some(want) = implied_cond(self, c, &d, plan) {
                        push(&mut demand, &mut in_work, &mut work, c, Facts::NONE);
                        push(&mut demand, &mut in_work, &mut work, if want { t } else { f }, d);
                    } else {
                        push(&mut demand, &mut in_work, &mut work, c, d);
                        let td = arm_true(&self.insts, d, c);
                        let fd = arm_false(&self.insts, d, c);
                        push(&mut demand, &mut in_work, &mut work, t, td);
                        push(&mut demand, &mut in_work, &mut work, f, fd);
                    }
                }
                Op::Phi(inc) => {
                    let pb = def_block[i as usize];
                    let prop = Facts {
                        t: d.t.filter_dom(&def_block, &tree.idom, pb),
                        f: d.f.filter_dom(&def_block, &tree.idom, pb),
                    };
                    for &(v, _) in inc {
                        push(&mut demand, &mut in_work, &mut work, v, prop);
                    }
                }
                op => {
                    let prop = if can_propagate(self, &self.funcs, &effects, i) {
                        d
                    } else {
                        Facts::NONE
                    };
                    for_each_operand(op, |v| {
                        push(&mut demand, &mut in_work, &mut work, v, prop);
                    });
                }
            }
        }

        let (true_k, false_k) = (self.bool(true), self.bool(false));
        let subst = |m: &Module, mut v: V, d: &Facts| -> V {
            if !d.known() {
                return v;
            }
            while let V::Inst(s) = v
                && let Op::Select(c, t, f) = m.insts[s as usize].op
                && let Some(want) = implied_cond(m, c, d, plan)
            {
                v = if want { t } else { f };
            }
            match implied_cond(m, v, d, plan) {
                Some(true) => true_k,
                Some(false) => false_k,
                None => v,
            }
        };
        let mut changed = false;

        // Phis first, then bodies in reverse dominator order and reverse
        // instruction order: every consumer reads a select's operands before
        // that select is rewritten.
        for &b in &tree.order {
            for n in 0..self.blocks[b].phis.len() {
                let p = self.blocks[b].phis[n];
                let Some(d) = demand[p as usize] else { continue };
                let pd = Facts {
                    t: d.t.filter_dom(&def_block, &tree.idom, b),
                    f: d.f.filter_dom(&def_block, &tree.idom, b),
                };
                if !pd.known() {
                    continue;
                }
                let Op::Phi(ref inc) = self.insts[p as usize].op else {
                    continue;
                };
                let mut updated: Option<Vec<(V, usize)>> = None;
                for (idx, &(v, _)) in inc.iter().enumerate() {
                    let nv = subst(self, v, &pd);
                    if nv != v {
                        updated.get_or_insert_with(|| inc.clone())[idx].0 = nv;
                    }
                }
                if let Some(buf) = updated {
                    self.insts[p as usize].op = Op::Phi(buf);
                    changed = true;
                }
            }
        }

        for &b in tree.order.iter().rev() {
            for n in (0..self.blocks[b].body.len()).rev() {
                let i = self.blocks[b].body[n];
                let Some(d) = demand[i as usize] else { continue };
                if let Some((a, b2)) = is_i1_and(self, i) {
                    let (a_first, first, second) =
                        if a <= b2 { (true, a, b2) } else { (false, b2, a) };
                    let sd = if is_poison_free_cone(self, &effects, second, 8) {
                        arm_true(&self.insts, d, first)
                    } else {
                        d
                    };
                    let nfirst = subst(self, first, &d);
                    let nsecond = subst(self, second, &sd);
                    let (na, nb) = if a_first {
                        (nfirst, nsecond)
                    } else {
                        (nsecond, nfirst)
                    };
                    if (na, nb) != (a, b2) {
                        self.insts[i as usize].op = Op::Bin(Bin::And, na, nb);
                        changed = true;
                    }
                    continue;
                }
                match self.insts[i as usize].op {
                    Op::Select(c, t, f) => {
                        if implied_cond(self, c, &d, plan).is_some() {
                            // Every live consumer unwraps `i` directly.
                            continue;
                        }
                        let td = arm_true(&self.insts, d, c);
                        let fd = arm_false(&self.insts, d, c);
                        let nc = subst(self, c, &d);
                        let nt = subst(self, t, &td);
                        let nf = subst(self, f, &fd);
                        if (nc, nt, nf) != (c, t, f) {
                            self.insts[i as usize].op = Op::Select(nc, nt, nf);
                            changed = true;
                        }
                    }
                    _ => {
                        if !d.known() || !can_propagate(self, &self.funcs, &effects, i) {
                            continue;
                        }
                        let mut op = self.insts[i as usize].op.clone();
                        let mut inst_changed = false;
                        map_operands(&mut op, |v| {
                            let nv = subst(self, v, &d);
                            inst_changed |= nv != v;
                            nv
                        });
                        if inst_changed {
                            self.insts[i as usize].op = op;
                            changed = true;
                        }
                    }
                }
            }
        }
        changed
    }

    /// Peels select arms implied by the enclosing branch/select guard
    /// (`hot4k::Plan::Branch`, ported from `57-larp-more-better` `v0.8.1`).
    pub(super) fn branch_guards(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            for &i in &self.blocks[b].phis {
                let Op::Phi(ref inc) = self.insts[i as usize].op else {
                    continue;
                };
                let mut edits = Vec::new();
                for (k, &(v, pred)) in inc.iter().enumerate() {
                    if let Some(Term::CondBr(guard, yes, no)) = self.blocks[pred].term
                        && yes != no
                        && (b == yes || b == no)
                        && let Some(&Op::Select(c, t, f)) = self.op_of(v)
                        && matches!(c, V::Inst(_))
                        && matches!(guard, V::Inst(_))
                        && let Some(take) = self.guard_implies(guard, b == yes, c, 6)
                    {
                        edits.push((k, if take { t } else { f }));
                    }
                }
                if let Op::Phi(ref mut inc) = self.insts[i as usize].op {
                    for (k, v) in edits {
                        inc[k].0 = v;
                        changed = true;
                    }
                }
            }
            for &i in &self.blocks[b].body {
                let Op::Select(c, t, f) = self.insts[i as usize].op else {
                    continue;
                };
                let peel = |v, holds| {
                    if let Some(&Op::Select(inner, x, y)) = self.op_of(v)
                        && matches!(c, V::Inst(_))
                        && matches!(inner, V::Inst(_))
                        && let Some(take) = self.guard_implies(c, holds, inner, 6)
                    {
                        if take { x } else { y }
                    } else {
                        v
                    }
                };
                let (nt, nf) = (peel(t, true), peel(f, false));
                if (nt, nf) != (t, f) {
                    self.insts[i as usize].op = Op::Select(c, nt, nf);
                    changed = true;
                }
            }
        }
        changed
    }
}

#[cfg(test)]
mod hot4k_plan_tests {
    use super::super::hot4k::Plan;
    use super::super::pred;
    use super::*;

    fn bit_test(m: &mut Module, word: V, mask: u32, val: u32, p: u8) -> V {
        let k = m.i32(mask);
        let v = m.bin(0, Bin::And, k, word);
        let rhs = m.i32(val);
        m.cmp(0, p, rhs, v)
    }

    #[test]
    fn word_plan_combines_distinct_bits_only_on_same_word() {
        let mut m = Module::default();
        m.new_block();
        let ty = m.int(32);
        let x = m.phi(0, ty);
        let y = m.phi(0, ty);
        let b1 = bit_test(&mut m, x, 4, 4, pred::EQ);
        let b2 = bit_test(&mut m, x, 8, 8, pred::EQ);
        let both = bit_test(&mut m, x, 12, 12, pred::EQ);
        let other = bit_test(&mut m, y, 12, 12, pred::EQ);
        let d = arm_true(&m.insts, arm_true(&m.insts, Facts::NONE, b1), b2);
        assert_eq!(implied_cond(&m, both, &d, Plan::Word), Some(true));
        assert_eq!(implied_cond(&m, other, &d, Plan::Word), None);
        assert_eq!(implied_cond(&m, both, &d, Plan::Stock), None);
    }

    #[test]
    fn exec_plan_uses_guard_implies_only_under_exec() {
        let mut m = Module::default();
        m.new_block();
        let i1 = m.int(1);
        let a = m.phi(0, i1);
        let b = m.phi(0, i1);
        let f = m.bool(false);
        let guard = m.select(0, a, b, f);
        let on = arm_true(&m.insts, Facts::NONE, guard);
        let off = arm_false(&m.insts, Facts::NONE, guard);
        for v in [a, b] {
            assert_eq!(implied_cond(&m, v, &on, Plan::Exec), Some(true));
            assert_eq!(implied_cond(&m, v, &off, Plan::Exec), None);
            assert_eq!(implied_cond(&m, v, &on, Plan::Stock), None);
        }
    }

    #[test]
    fn branch_guards_peels_select_on_incoming_edge() {
        let mut m = Module::default();
        let [entry, yes, no] = [m.new_block(), m.new_block(), m.new_block()];
        let i1 = m.int(1);
        let i32_t = m.int(32);
        let a = m.phi(entry, i1);
        let b = m.phi(entry, i1);
        let x = m.phi(entry, i32_t);
        let y = m.phi(entry, i32_t);
        let f = m.bool(false);
        let guard = m.select(entry, a, b, f);
        let sel = m.select(entry, a, x, y);
        m.terminate(entry, Term::CondBr(guard, yes, no));
        let p = m.phi(yes, i32_t);
        m.set_phi(p, vec![(sel, entry)]);
        m.terminate(yes, Term::Ret);
        m.terminate(no, Term::Ret);
        assert!(m.branch_guards());
        assert!(matches!(m.op_of(p), Some(Op::Phi(inc)) if inc[0].0 == x));
        assert!(!m.branch_guards());
    }
}
