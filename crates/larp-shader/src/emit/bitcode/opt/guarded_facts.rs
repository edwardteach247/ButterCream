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

static GUARDED_FACTS_EXTRA_HITS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Number of `guarded_facts` condition simplifications enabled by `xor(x, true)`
/// or constant-arm `i1` `select` propagation beyond the baseline `and`/`or` rules.
pub(super) fn guarded_facts_extra_hits() -> u64 {
    GUARDED_FACTS_EXTRA_HITS.load(std::sync::atomic::Ordering::Relaxed)
}

fn is_bool_const(m: &Module, v: V, want: bool) -> bool {
    match v {
        V::Const(c) => matches!(
            m.consts.get(c as usize),
            Some((t, super::super::Const::Int(k)))
                if matches!(m.types[t.0 as usize], TypeDef::Int(1)) && ((*k & 1) != 0) == want
        ),
        _ => false,
    }
}

fn i1_not_operand(m: &Module, inst: &super::super::Inst) -> Option<V> {
    match inst.op {
        Op::Bin(Bin::Xor, a, b) if matches!(m.types[inst.ty.0 as usize], TypeDef::Int(1)) => {
            if is_bool_const(m, b, true) {
                Some(a)
            } else if is_bool_const(m, a, true) {
                Some(b)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn implied_true_baseline(insts: &Insts, v: V, s: &Set, depth: u8) -> bool {
    let V::Inst(id) = v else { return false };
    if s.contains(id) {
        return true;
    }
    if depth == 0 {
        return false;
    }
    match insts[id as usize].op {
        Op::Bin(Bin::And, a, b) => {
            implied_true_baseline(insts, a, s, depth - 1)
                && implied_true_baseline(insts, b, s, depth - 1)
        }
        Op::Bin(Bin::Or, a, b) => {
            implied_true_baseline(insts, a, s, depth - 1)
                || implied_true_baseline(insts, b, s, depth - 1)
        }
        _ => false,
    }
}

fn implied_false_baseline(m: &Module, v: V, d: &Facts, depth: u8) -> bool {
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
            implied_false_baseline(m, a, d, depth - 1)
                || implied_false_baseline(m, b, d, depth - 1)
        }
        Op::Bin(Bin::Or, a, b) => {
            implied_false_baseline(m, a, d, depth - 1)
                && implied_false_baseline(m, b, d, depth - 1)
        }
        _ => i1_not_operand(m, inst)
            .is_some_and(|x| implied_true_baseline(&m.insts, x, &d.t, depth - 1)),
    }
}

/// `v` is true under `d` (extending baseline `and`/`or` with `xor(x, true)`
/// and constant-arm `i1` `select`).
fn implied_true(m: &Module, v: V, d: &Facts, depth: u8) -> bool {
    let V::Inst(id) = v else { return false };
    if d.t.contains(id) {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let inst = &m.insts[id as usize];
    match inst.op {
        Op::Bin(Bin::And, a, b) => {
            implied_true(m, a, d, depth - 1) && implied_true(m, b, d, depth - 1)
        }
        Op::Bin(Bin::Or, a, b) => {
            implied_true(m, a, d, depth - 1) || implied_true(m, b, d, depth - 1)
        }
        Op::Select(c, t, f) if matches!(m.types[inst.ty.0 as usize], TypeDef::Int(1)) => {
            if is_bool_const(m, f, false) {
                implied_true(m, c, d, depth - 1) && implied_true(m, t, d, depth - 1)
            } else if is_bool_const(m, t, false) {
                implied_false(m, c, d, depth - 1) && implied_true(m, f, d, depth - 1)
            } else if is_bool_const(m, t, true) {
                implied_true(m, c, d, depth - 1) || implied_true(m, f, d, depth - 1)
            } else if is_bool_const(m, f, true) {
                implied_false(m, c, d, depth - 1) || implied_true(m, t, d, depth - 1)
            } else {
                false
            }
        }
        _ => i1_not_operand(m, inst).is_some_and(|x| implied_false(m, x, d, depth - 1)),
    }
}

/// `v` is false: one of its `and` leaves is a known-false value, all of its
/// `or` leaves are, it is `xor(x, true)` with `x` known true, or it is a
/// constant-arm `i1` `select` forced false.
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
        Op::Select(c, t, f) if matches!(m.types[inst.ty.0 as usize], TypeDef::Int(1)) => {
            if is_bool_const(m, f, false) {
                implied_false(m, c, d, depth - 1) || implied_false(m, t, d, depth - 1)
            } else if is_bool_const(m, t, false) {
                implied_true(m, c, d, depth - 1) || implied_false(m, f, d, depth - 1)
            } else if is_bool_const(m, t, true) {
                implied_false(m, c, d, depth - 1) && implied_false(m, f, d, depth - 1)
            } else if is_bool_const(m, f, true) {
                implied_true(m, c, d, depth - 1) && implied_false(m, t, d, depth - 1)
            } else {
                false
            }
        }
        _ => i1_not_operand(m, inst).is_some_and(|x| implied_true(m, x, d, depth - 1)),
    }
}

fn implied_cond(m: &Module, c: V, d: &Facts) -> Option<bool> {
    if !d.known() {
        return None;
    }
    let res = if implied_true(m, c, d, 8) {
        Some(true)
    } else if implied_false(m, c, d, 8) {
        Some(false)
    } else {
        None
    };
    if res.is_some() {
        let base = if implied_true_baseline(&m.insts, c, &d.t, 8) {
            Some(true)
        } else if implied_false_baseline(m, c, d, 8) {
            Some(false)
        } else {
            None
        };
        if res != base {
            GUARDED_FACTS_EXTRA_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    res
}

/// `c` itself first (a set that is full keeps it), then its leaves.
fn atoms(insts: &Insts, c: V, bin: Bin) -> Set {
    let mut s = Set::EMPTY;
    if let V::Inst(id) = c {
        s.insert(id);
    }
    s.union(Set::leaves(insts, c, bin))
}

/// Recursively collects single-bit `(t, f)` facts implied by `c == holds`
/// (bounded depth 8), keeping `c` itself first.
fn collect_facts(m: &Module, c: V, holds: bool, out: &mut Facts) {
    let mut stack = [(c, holds, 8u8); 16];
    let mut sp = 1usize;
    while sp > 0 {
        sp -= 1;
        let (cur, pol, depth) = stack[sp];
        let V::Inst(id) = cur else { continue };
        if pol {
            out.t.insert(id);
        } else {
            out.f.insert(id);
        }
        if depth == 0 || sp + 2 > stack.len() {
            continue;
        }
        let inst = &m.insts[id as usize];
        match inst.op {
            Op::Bin(Bin::And, a, b) if pol => {
                stack[sp] = (b, true, depth - 1);
                stack[sp + 1] = (a, true, depth - 1);
                sp += 2;
            }
            Op::Bin(Bin::Or, a, b) if !pol => {
                stack[sp] = (b, false, depth - 1);
                stack[sp + 1] = (a, false, depth - 1);
                sp += 2;
            }
            Op::Select(sc, st, sf) if matches!(m.types[inst.ty.0 as usize], TypeDef::Int(1)) => {
                if pol {
                    if is_bool_const(m, sf, false) {
                        stack[sp] = (st, true, depth - 1);
                        stack[sp + 1] = (sc, true, depth - 1);
                        sp += 2;
                    } else if is_bool_const(m, st, false) {
                        stack[sp] = (sf, true, depth - 1);
                        stack[sp + 1] = (sc, false, depth - 1);
                        sp += 2;
                    }
                } else if is_bool_const(m, st, true) {
                    stack[sp] = (sf, false, depth - 1);
                    stack[sp + 1] = (sc, false, depth - 1);
                    sp += 2;
                } else if is_bool_const(m, sf, true) {
                    stack[sp] = (st, false, depth - 1);
                    stack[sp + 1] = (sc, true, depth - 1);
                    sp += 2;
                }
            }
            _ => {
                if let Some(x) = i1_not_operand(m, inst) {
                    stack[sp] = (x, !pol, depth - 1);
                    sp += 1;
                }
            }
        }
    }
}

fn arm_true(m: &Module, d: Facts, c: V) -> Facts {
    let mut out = Facts {
        t: d.t.union(atoms(&m.insts, c, Bin::And)),
        f: d.f,
    };
    collect_facts(m, c, true, &mut out);
    out
}

fn arm_false(m: &Module, d: Facts, c: V) -> Facts {
    let mut out = Facts {
        t: d.t,
        f: d.f.union(atoms(&m.insts, c, Bin::Or)),
    };
    collect_facts(m, c, false, &mut out);
    out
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
    pub(super) fn simplify_guarded_uses(&mut self) -> bool {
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
                    arm_true(self, d, first)
                } else {
                    d
                };
                push(&mut demand, &mut in_work, &mut work, second, sd);
                continue;
            }
            match &self.insts[i as usize].op {
                &Op::Select(c, t, f) => {
                    if let Some(want) = implied_cond(self, c, &d) {
                        push(&mut demand, &mut in_work, &mut work, c, Facts::NONE);
                        push(&mut demand, &mut in_work, &mut work, if want { t } else { f }, d);
                    } else {
                        push(&mut demand, &mut in_work, &mut work, c, d);
                        let td = arm_true(self, d, c);
                        let fd = arm_false(self, d, c);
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
                && let Some(want) = implied_cond(m, c, d)
            {
                v = if want { t } else { f };
            }
            match implied_cond(m, v, d) {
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
                        arm_true(self, d, first)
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
                        if implied_cond(self, c, &d).is_some() {
                            // Every live consumer unwraps `i` directly.
                            continue;
                        }
                        let td = arm_true(self, d, c);
                        let fd = arm_false(self, d, c);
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
}

#[cfg(test)]
mod tests {
    use super::super::super::{Bin, Module, Op, Term, V};

    fn eval_bool(m: &Module, inputs: &[(u32, bool)], v: V) -> bool {
        let V::Inst(id) = v else {
            return super::is_bool_const(m, v, true);
        };
        if let Some(&(_, b)) = inputs.iter().find(|&&(k, _)| k == id) {
            return b;
        }
        match m.insts[id as usize].op {
            Op::Bin(Bin::And, a, b) => eval_bool(m, inputs, a) && eval_bool(m, inputs, b),
            Op::Bin(Bin::Or, a, b) => eval_bool(m, inputs, a) || eval_bool(m, inputs, b),
            Op::Bin(Bin::Xor, a, b) => eval_bool(m, inputs, a) ^ eval_bool(m, inputs, b),
            Op::Select(c, t, f) => {
                if eval_bool(m, inputs, c) {
                    eval_bool(m, inputs, t)
                } else {
                    eval_bool(m, inputs, f)
                }
            }
            ref other => panic!("unexpected op in truth-table check: {other:?}"),
        }
    }

    #[test]
    fn guarded_facts_propagates_xor_and_const_arm_i1_selects_soundly() {
        // Test all four constant-arm i1 select shapes + xor(x, true) exhaustively.
        for case in 0..5u8 {
            let mut m = Module::default();
            let b = m.new_block();
            let i32t = m.int(32);
            let ptr = m.global("g", i32t, 3);
            let v_a = m.load(b, ptr);
            let v_b = m.load(b, ptr);
            let v_c = m.load(b, ptr);
            let zero = m.i32(0);
            let a = m.cmp(b, super::super::super::pred::NE, v_a, zero);
            let b_bit = m.cmp(b, super::super::super::pred::NE, v_b, zero);
            let c_bit = m.cmp(b, super::super::super::pred::NE, v_c, zero);
            let t_k = m.bool(true);
            let f_k = m.bool(false);
            let not_a = m.bin(b, Bin::Xor, a, t_k);

            let (outer_cond, inner_cond, use_false_arm) = match case {
                0 => (m.select(b, a, b_bit, f_k), a, false),       // (a ? b : false) -> true arm knows a=1,b=1
                1 => (m.select(b, a, f_k, b_bit), not_a, false),   // (a ? false : b) -> true arm knows a=0, so !a=1
                2 => (m.select(b, a, t_k, b_bit), b_bit, true),    // (a ? true : b) -> false arm knows a=0,b=0
                3 => (m.select(b, a, b_bit, t_k), a, true),        // (a ? b : true) -> false arm knows a=1,b=0
                _ => (not_a, a, false),                            // (!a) -> true arm knows a=0
            };
            let arm_val = m.select(b, inner_cond, c_bit, f_k);
            let out = if use_false_arm {
                m.select(b, outer_cond, t_k, arm_val)
            } else {
                m.select(b, outer_cond, arm_val, f_k)
            };
            let V::Inst(a_id) = a else { unreachable!() };
            let V::Inst(b_id) = b_bit else { unreachable!() };
            let V::Inst(c_id) = c_bit else { unreachable!() };
            let expected: Vec<bool> = (0..8u8)
                .map(|bits| {
                    let env = [
                        (a_id, (bits & 1) != 0),
                        (b_id, (bits & 2) != 0),
                        (c_id, (bits & 4) != 0),
                    ];
                    eval_bool(&m, &env, out)
                })
                .collect();
            m.terminate(b, Term::CondBr(out, b, b));
            assert!(m.simplify_guarded_uses(), "case {case} should simplify");
            let Term::CondBr(new_out, _, _) = m.blocks[b].term.unwrap() else { unreachable!() };
            for bits in 0..8u8 {
                let env = [
                    (a_id, (bits & 1) != 0),
                    (b_id, (bits & 2) != 0),
                    (c_id, (bits & 4) != 0),
                ];
                assert_eq!(eval_bool(&m, &env, new_out), expected[bits as usize], "case {case} bits {bits}");
            }
        }
    }
}
