//! Cycle-aware temporal divergence and uniformity analysis over DXIL bitcode
//! (`57-larp-more-better` v0.6.1, GPL-3.0-or-later).
//!
//! Tracks `Group` <= `Wave` <= `Divergent` per value and per use block,
//! including temporal divergence when a loop-varying value exits a divergent
//! cycle (preventing unsound folding of `waveReadLaneFirst` / split-wave
//! exchanges that escape a divergent loop).

use std::cell::RefCell;
use std::sync::Arc;

use super::opt::{OptContext, Tree, resolve};
use super::{Const, FxHashMap, Module, Op, Term, TypeDef, V, for_each_operand, successors};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum Level {
    Group,
    Wave,
    Divergent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Scope {
    pub(super) host_tables: bool,
    pub(super) wave_is_group: bool,
}

impl Scope {
    #[allow(dead_code)]
    pub(super) fn tables() -> Self {
        Self {
            host_tables: true,
            wave_is_group: false,
        }
    }

    pub(super) fn of_context(ctx: &OptContext) -> Self {
        let threads = ctx
            .threads
            .map(|t| t[0].saturating_mul(t[1]).saturating_mul(t[2]))
            .unwrap_or(0);
        let wave = ctx.wave_size.unwrap_or(32).min(ctx.host_wave.max(32));
        Self {
            host_tables: true,
            wave_is_group: ctx.is_compute && threads > 0 && threads <= wave,
        }
    }
}

#[derive(Default)]
pub(super) struct UniformityCache(RefCell<Solutions>);

#[derive(Default)]
struct Solutions {
    image: Vec<u64>,
    probe: Vec<u64>,
    solved: Vec<Solved>,
}

struct Solved {
    scope: Scope,
    analysis: Arc<UniformAnalysis>,
}

impl Solutions {
    fn sync(&mut self, m: &Module) {
        let mut probe = std::mem::take(&mut self.probe);
        m.image(&mut probe);
        if probe != self.image {
            self.solved.clear();
            std::mem::swap(&mut self.image, &mut probe);
        }
        self.probe = probe;
    }
}

fn value_word(v: V) -> u64 {
    match v {
        V::Global(i) => u64::from(i),
        V::Func(i) => (1 << 32) | u64::from(i),
        V::Const(i) => (2 << 32) | u64::from(i),
        V::Inst(i) => (3 << 32) | u64::from(i),
    }
}

fn push_text(out: &mut Vec<u64>, text: &str) {
    out.push(text.len() as u64);
    for chunk in text.as_bytes().chunks(8) {
        let mut word = [0u8; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        out.push(u64::from_le_bytes(word));
    }
}

fn push_values(out: &mut Vec<u64>, values: &[V]) {
    out.push(values.len() as u64);
    out.extend(values.iter().map(|&v| value_word(v)));
}

impl Module {
    fn image(&self, out: &mut Vec<u64>) {
        out.clear();
        out.push(self.types.len() as u64);
        for def in &self.types {
            match def {
                TypeDef::Void => out.push(0),
                TypeDef::Int(bits) => out.extend([1, u64::from(*bits)]),
                TypeDef::Float => out.push(2),
                TypeDef::Double => out.push(3),
                TypeDef::Half => out.push(4),
                TypeDef::Ptr(to, space) => out.extend([5, u64::from(to.0), u64::from(*space)]),
                TypeDef::Struct(name, fields) => {
                    out.push(6);
                    match name {
                        Some(name) => {
                            out.push(1);
                            push_text(out, name);
                        }
                        None => out.push(0),
                    }
                    out.push(fields.len() as u64);
                    out.extend(fields.iter().map(|t| u64::from(t.0)));
                }
                TypeDef::Array(len, of) => out.extend([7, u64::from(*len), u64::from(of.0)]),
                TypeDef::Vector(len, of) => out.extend([9, u64::from(*len), u64::from(of.0)]),
                TypeDef::Func(ret, params) => {
                    out.extend([8, u64::from(ret.0), params.len() as u64]);
                    out.extend(params.iter().map(|t| u64::from(t.0)));
                }
            }
        }
        out.push(self.consts.len() as u64);
        for (ty, value) in &self.consts {
            out.push(u64::from(ty.0));
            match value {
                Const::Int(x) => out.extend([0, *x as u64]),
                Const::Half(x) => out.extend([1, u64::from(*x)]),
                Const::Float(x) => out.extend([2, u64::from(*x)]),
                Const::Undef => out.push(3),
                Const::Aggregate(parts) => {
                    out.extend([4, parts.len() as u64]);
                    out.extend(parts.iter().map(|&part| u64::from(part)));
                }
            }
        }
        out.push(self.globals.len() as u64);
        for global in &self.globals {
            push_text(out, &global.name);
            out.extend([
                u64::from(global.ty.0),
                u64::from(global.ptr.0),
                u64::from(global.space),
                global.init.map_or(0, |init| u64::from(init) + 1),
            ]);
        }
        out.push(self.funcs.len() as u64);
        for func in &self.funcs {
            push_text(out, &func.name);
            out.extend([
                u64::from(func.ty.0),
                func.attr.map_or(0, |attr| attr as u64),
                u64::from(func.body),
            ]);
        }
        out.push(self.insts.len() as u64);
        for inst in &self.insts {
            out.push(u64::from(inst.ty.0));
            match &inst.op {
                Op::Bin(op, a, b) => {
                    out.extend([*op as u64, value_word(*a), value_word(*b)]);
                }
                Op::Cast(op, v) => out.extend([(1 << 32) | *op as u64, value_word(*v)]),
                Op::Cmp(pred, a, b) => {
                    out.extend([(2 << 32) | u64::from(*pred), value_word(*a), value_word(*b)]);
                }
                Op::Select(c, t, f) => {
                    out.extend([3 << 32, value_word(*c), value_word(*t), value_word(*f)]);
                }
                Op::Extract(v, field) => out.extend([(4 << 32) | u64::from(*field), value_word(*v)]),
                Op::ExtractElement(v, idx) => {
                    out.extend([9 << 32, value_word(*v), value_word(*idx)]);
                }
                Op::Call(f, args) => {
                    out.push((5 << 32) | u64::from(*f));
                    push_values(out, args);
                }
                Op::Phi(incoming) => {
                    out.extend([6 << 32, incoming.len() as u64]);
                    for &(v, from) in incoming {
                        out.extend([value_word(v), from as u64]);
                    }
                }
                Op::Gep(ty, base, indices) => {
                    out.extend([(7 << 32) | u64::from(ty.0), value_word(*base)]);
                    push_values(out, indices);
                }
                Op::Load(p) => out.extend([8 << 32, value_word(*p)]),
                Op::Store(p, v) => out.extend([9 << 32, value_word(*p), value_word(*v)]),
                Op::AtomicRmw(op, p, v) => {
                    out.extend([(10 << 32) | *op as u64, value_word(*p), value_word(*v)]);
                }
                Op::CmpXchg(p, old, new) => {
                    out.extend([11 << 32, value_word(*p), value_word(*old), value_word(*new)]);
                }
            }
        }
        out.push(self.blocks.len() as u64);
        for block in &self.blocks {
            out.push(block.phis.len() as u64);
            out.extend(block.phis.iter().map(|&i| u64::from(i)));
            out.push(block.body.len() as u64);
            out.extend(block.body.iter().map(|&i| u64::from(i)));
            match block.term {
                None => out.push(0),
                Some(Term::Br(to)) => out.extend([1, to as u64]),
                Some(Term::CondBr(c, t, f)) => {
                    out.extend([2, value_word(c), t as u64, f as u64])
                }
                Some(Term::Ret) => out.push(3),
            }
        }
    }

    pub(super) fn uniform_analysis(&self, scope: Scope) -> Arc<UniformAnalysis> {
        let mut solutions = self.uniform_solutions.0.borrow_mut();
        solutions.sync(self);
        if let Some(hit) = solutions.solved.iter().find(|s| s.scope == scope) {
            return Arc::clone(&hit.analysis);
        }
        drop(solutions);
        let analysis = Arc::new(UniformAnalysis::new(self, scope));
        self.uniform_solutions.0.borrow_mut().solved.push(Solved {
            scope,
            analysis: Arc::clone(&analysis),
        });
        analysis
    }
}

#[derive(PartialEq)]
struct Cycle {
    header: usize,
    parent: Option<usize>,
    depth: u32,
    member: Vec<bool>,
    latches: Vec<usize>,
    exits: Vec<(usize, usize)>,
    rets: Vec<usize>,
}

#[derive(Default, PartialEq)]
struct Spread {
    joins: Vec<usize>,
    cycles: Vec<usize>,
    headers: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Fork {
    Branch(usize),
    Exit(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Class {
    Pure,
    Uniform,
    Ballot,
    Copy,
    LaneAt,
    Reduce,
    Bits,
    RawLoad,
    Varying,
}

fn classify(m: &Module, f: u32, args: &[V]) -> Class {
    let Some(func) = m.funcs.get(f as usize) else {
        return Class::Varying;
    };
    let name = func.name.as_str();
    let Some(short) = name.strip_prefix("dx.op.") else {
        return Class::Varying;
    };
    let family = short.split('.').next().unwrap_or(short);
    let derivative = args
        .first()
        .and_then(|&op| m.int_k(op))
        .is_some_and(|(_, code)| matches!(code, 83..=86));
    match family {
        "groupId" | "waveGetLaneCount" => Class::Uniform,
        "waveActiveBallot" => Class::Ballot,
        "waveReadLaneFirst" | "waveAnyTrue" | "waveAllTrue" | "waveActiveAllEqual" => Class::Copy,
        "waveReadLaneAt" => Class::LaneAt,
        "waveActiveOp" => Class::Reduce,
        "waveActiveBit" => Class::Bits,
        "rawBufferLoad" => Class::RawLoad,
        "unary" if derivative => Class::Varying,
        "unary"
        | "unaryBits"
        | "binary"
        | "binaryWithTwoOuts"
        | "binaryWithCarryOrBorrow"
        | "tertiary"
        | "quaternary"
        | "makeDouble"
        | "splitDouble"
        | "isSpecialFloat"
        | "cbufferLoadLegacy"
        | "cbufferLoad"
        | "getDimensions"
        | "createHandle"
        | "createHandleFromBinding"
        | "createHandleFromHeap"
        | "annotateHandle" => Class::Pure,
        _ if family.starts_with("dot") || family.starts_with("legacyF") => Class::Pure,
        _ => Class::Varying,
    }
}

fn table_handle(m: &Module, args: &[V]) -> bool {
    args.get(1).is_some_and(|&h| m.is_host_table_handle(h))
}

fn lane_op(m: &Module, args: &[V]) -> Option<u64> {
    args.get(2).and_then(|&v| m.int_k(v)).map(|(_, x)| x)
}

fn rlf_source(m: &Module, v: V) -> Option<V> {
    let V::Inst(i) = v else { return None };
    let Op::Call(f, args) = &m.insts[i as usize].op else {
        return None;
    };
    if m.funcs
        .get(*f as usize)
        .is_some_and(|func| func.name.starts_with("dx.op.waveReadLaneFirst."))
    {
        args.get(1).copied()
    } else {
        None
    }
}

fn find_cycles(m: &Module, tree: &Tree) -> (Vec<Cycle>, Vec<Option<usize>>) {
    let n = m.blocks.len();
    let mut cycles: Vec<Cycle> = Vec::new();
    let mut innermost = vec![None; n];
    for &h in &tree.order {
        let mut latches: Vec<usize> = tree.preds[h]
            .iter()
            .copied()
            .filter(|&p| tree.dominates(h, p))
            .collect();
        latches.sort_unstable();
        latches.dedup();
        if latches.is_empty() {
            continue;
        }
        let mut member = vec![false; n];
        member[h] = true;
        let mut stack = latches.clone();
        while let Some(b) = stack.pop() {
            if !member[b] {
                member[b] = true;
                stack.extend(tree.preds[b].iter().copied());
            }
        }
        let id = cycles.len();
        let parent = innermost[h];
        let depth = parent.map_or(1, |p: usize| cycles[p].depth + 1);
        let mut exits = Vec::new();
        let mut rets = Vec::new();
        for &b in &tree.order {
            if !member[b] {
                continue;
            }
            innermost[b] = Some(id);
            match m.blocks[b].term {
                Some(Term::Ret) => rets.push(b),
                term => {
                    for &s in successors(term).iter() {
                        if !member[s] && !exits.contains(&(b, s)) {
                            exits.push((b, s));
                        }
                    }
                }
            }
        }
        cycles.push(Cycle {
            header: h,
            parent,
            depth,
            member,
            latches,
            exits,
            rets,
        });
    }
    (cycles, innermost)
}

#[derive(PartialEq)]
pub(super) struct UniformAnalysis {
    scope: Scope,
    store_free: bool,
    reducible: bool,
    order: Vec<usize>,
    rank: Vec<usize>,
    preds: Vec<Vec<usize>>,
    owner: Vec<usize>,
    def: Vec<Level>,
    uses: Vec<Level>,
    vary: Vec<Option<usize>>,
    cycles: Vec<Cycle>,
    innermost: Vec<Option<usize>>,
    exit_level: Vec<Level>,
    join_level: Vec<Level>,
    spreads: FxHashMap<Fork, Spread>,
}

impl UniformAnalysis {
    pub(super) fn new(m: &Module, scope: Scope) -> Self {
        let blocks = m.blocks.len();
        let insts = m.insts.len();
        let mut ua = Self {
            scope,
            store_free: !m.stores_to_buffers(),
            reducible: true,
            order: Vec::new(),
            rank: vec![usize::MAX; blocks],
            preds: vec![Vec::new(); blocks],
            owner: vec![usize::MAX; insts],
            def: vec![Level::Group; insts],
            uses: vec![Level::Group; insts],
            vary: vec![None; insts],
            cycles: Vec::new(),
            innermost: vec![None; blocks],
            exit_level: Vec::new(),
            join_level: vec![Level::Group; blocks],
            spreads: FxHashMap::default(),
        };
        if blocks == 0 {
            return ua;
        }
        let tree = m.dominator_tree();
        for (k, &b) in tree.order.iter().enumerate() {
            ua.rank[b] = k;
            for &i in m.blocks[b].phis.iter().chain(&m.blocks[b].body) {
                ua.owner[i as usize] = b;
            }
        }
        for &b in &tree.order {
            for &s in successors(m.blocks[b].term).iter() {
                if ua.rank[s] <= ua.rank[b] && !tree.dominates(s, b) {
                    ua.reducible = false;
                }
            }
        }
        if ua.reducible {
            (ua.cycles, ua.innermost) = find_cycles(m, &tree);
        }
        ua.exit_level = vec![Level::Group; ua.cycles.len()];
        ua.order = tree.order;
        ua.preds = tree.preds;
        ua.find_vary(m);
        ua.solve(m);
        ua.collect_uses(m);
        ua
    }

    fn depth(&self, cycle: Option<usize>) -> u32 {
        cycle.map_or(0, |c| self.cycles[c].depth)
    }

    fn lift(&self, mut cycle: Option<usize>, block: usize) -> Option<usize> {
        while let Some(c) = cycle {
            if self.cycles[c].member[block] {
                return Some(c);
            }
            cycle = self.cycles[c].parent;
        }
        None
    }

    fn table_load(&self, m: &Module, args: &[V]) -> bool {
        self.scope.host_tables && table_handle(m, args)
    }

    fn steady(&self, m: &Module, i: u32, b: usize) -> bool {
        match &m.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::ExtractElement(..)
            | Op::Gep(..) => {
                true
            }
            Op::Load(p) => m.is_const_global_ptr(*p),
            Op::Call(f, args) => match classify(m, *f, args) {
                Class::Pure | Class::Uniform => true,
                Class::RawLoad => self.store_free || table_handle(m, args),
                Class::Copy | Class::LaneAt => self.passes_through(args, b),
                Class::Reduce => {
                    matches!(lane_op(m, args), Some(2 | 3)) && self.passes_through(args, b)
                }
                Class::Bits => {
                    matches!(lane_op(m, args), Some(0 | 1)) && self.passes_through(args, b)
                }
                _ => false,
            },
            _ => false,
        }
    }

    fn passes_through(&self, args: &[V], b: usize) -> bool {
        args.get(1).is_some_and(|&v| self.at_raw(v, b) <= Level::Wave)
    }

    fn find_vary(&mut self, m: &Module) {
        for k in 0..self.order.len() {
            let b = self.order[k];
            for &i in &m.blocks[b].phis {
                self.vary[i as usize] = self.innermost[b];
            }
            for &i in &m.blocks[b].body {
                let vary = if self.steady(m, i, b) {
                    let mut deepest = None;
                    for_each_operand(&m.insts[i as usize].op, |v| {
                        if let V::Inst(o) = v {
                            let o = o as usize;
                            let c = if self.owner[o] == usize::MAX {
                                self.innermost[b]
                            } else {
                                self.lift(self.vary[o], b)
                            };
                            if self.depth(c) > self.depth(deepest) {
                                deepest = c;
                            }
                        }
                    });
                    deepest
                } else {
                    self.innermost[b]
                };
                self.vary[i as usize] = vary;
            }
        }
    }

    fn at_raw(&self, v: V, block: usize) -> Level {
        let V::Inst(k) = v else {
            return Level::Group;
        };
        let k = k as usize;
        let home = self.owner[k];
        if home == usize::MAX {
            return Level::Divergent;
        }
        let mut level = self.def[k];
        if level == Level::Divergent || home == block {
            return level;
        }
        let Some(varies) = self.vary[k] else {
            return level;
        };
        let limit = self.cycles[varies].depth;
        let mut cycle = self.innermost[home];
        while let Some(c) = cycle {
            let cy = &self.cycles[c];
            if cy.member[block] {
                break;
            }
            if cy.depth <= limit {
                level = level.max(self.exit_level[c]);
            }
            cycle = cy.parent;
        }
        level
    }

    fn solve(&mut self, m: &Module) {
        loop {
            self.propagate(m);
            let (joins, exits) = self.forks(m);
            let vary = self.vary.clone();
            self.find_vary(m);
            if joins == self.join_level && exits == self.exit_level && vary == self.vary {
                break;
            }
            self.join_level = joins;
            self.exit_level = exits;
        }
    }

    fn propagate(&mut self, m: &Module) {
        loop {
            let mut changed = false;
            for k in 0..self.order.len() {
                let b = self.order[k];
                let blk = &m.blocks[b];
                for &i in blk.phis.iter().chain(&blk.body) {
                    let level = self.define(m, i, b);
                    if level > self.def[i as usize] {
                        self.def[i as usize] = level;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    fn define(&self, m: &Module, i: u32, b: usize) -> Level {
        let op = &m.insts[i as usize].op;
        if !self.reducible && (matches!(op, Op::Phi(_)) || !self.steady(m, i, b)) {
            return Level::Divergent;
        }
        let at = |v: V| self.at_raw(v, b);
        match op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Extract(..)
            | Op::ExtractElement(..)
            | Op::Gep(..) => {
                let mut level = Level::Group;
                for_each_operand(op, |v| level = level.max(at(v)));
                level
            }
            Op::Select(c, t, f) => {
                if t == f {
                    at(*t)
                } else if rlf_source(m, *t) == Some(*f) || rlf_source(m, *f) == Some(*t) {
                    at(*t).max(at(*f))
                } else {
                    at(*c).max(at(*t)).max(at(*f))
                }
            }
            Op::Load(p) => {
                if m.is_const_global_ptr(*p) {
                    at(*p)
                } else if matches!(m.types[m.type_of(*p).0 as usize], TypeDef::Ptr(_, 3)) {
                    at(*p).max(Level::Wave)
                } else {
                    Level::Divergent
                }
            }
            Op::Phi(incoming) => self.merge(incoming, b),
            Op::Call(f, args) => self.call(m, *f, args, b),
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Level::Divergent,
        }
    }

    fn merge(&self, incoming: &[(V, usize)], b: usize) -> Level {
        let mut level = Level::Group;
        let mut first = None;
        let mut same = true;
        for &(v, p) in incoming {
            if p >= self.rank.len() || self.rank[p] == usize::MAX {
                continue;
            }
            match first {
                None => first = Some(v),
                Some(f) => same &= f == v,
            }
            level = level.max(self.at_raw(v, b));
        }
        if same {
            level
        } else {
            level.max(self.join_level[b])
        }
    }

    fn call(&self, m: &Module, f: u32, args: &[V], b: usize) -> Level {
        let arg = |k: usize| args.get(k).map_or(Level::Divergent, |&v| self.at_raw(v, b));
        match classify(m, f, args) {
            Class::Pure => args.iter().fold(Level::Group, |l, &v| l.max(self.at_raw(v, b))),
            Class::Uniform => Level::Group,
            Class::Ballot => Level::Wave,
            Class::Copy => arg(1).min(Level::Wave),
            Class::LaneAt => {
                let value = arg(1);
                if value <= Level::Wave {
                    value
                } else if arg(2) <= Level::Wave {
                    Level::Wave
                } else {
                    Level::Divergent
                }
            }
            Class::Reduce if matches!(lane_op(m, args), Some(2 | 3)) => arg(1).min(Level::Wave),
            Class::Bits if matches!(lane_op(m, args), Some(0 | 1)) => arg(1).min(Level::Wave),
            Class::Reduce | Class::Bits => Level::Wave,
            Class::RawLoad => {
                let Some(&handle) = args.get(1) else {
                    return Level::Divergent;
                };
                let addr = args
                    .iter()
                    .skip(1)
                    .fold(Level::Group, |l, &v| l.max(self.at_raw(v, b)));
                if self.store_free || self.table_load(m, args) {
                    addr
                } else if m.is_uav_handle(handle) {
                    Level::Divergent
                } else {
                    addr.max(Level::Wave)
                }
            }
            Class::Varying => Level::Divergent,
        }
    }

    fn forks(&mut self, m: &Module) -> (Vec<Level>, Vec<Level>) {
        let mut joins = self.join_level.clone();
        let mut exits = self.exit_level.clone();
        if !self.reducible {
            return (joins, exits);
        }
        for k in 0..self.order.len() {
            let d = self.order[k];
            let Some(Term::CondBr(c, t, f)) = m.blocks[d].term else {
                continue;
            };
            if t == f {
                continue;
            }
            let level = self.at_raw(c, d);
            if level == Level::Group {
                continue;
            }
            let spread = self.spread_of(m, Fork::Branch(d));
            raise(spread, level, &mut joins, &mut exits);
        }
        let mut deepest_first: Vec<usize> = (0..self.cycles.len()).collect();
        deepest_first.sort_by_key(|&c| std::cmp::Reverse(self.cycles[c].depth));
        for c in deepest_first {
            let level = exits[c];
            if level == Level::Group {
                continue;
            }
            let spread = self.spread_of(m, Fork::Exit(c));
            raise(spread, level, &mut joins, &mut exits);
        }
        (joins, exits)
    }

    fn spread_of(&mut self, m: &Module, fork: Fork) -> &Spread {
        if !self.spreads.contains_key(&fork) {
            let spread = self.spread(m, fork);
            self.spreads.insert(fork, spread);
        }
        &self.spreads[&fork]
    }

    fn spread(&self, m: &Module, fork: Fork) -> Spread {
        let n = m.blocks.len();
        let (starts, mut candidate) = match fork {
            Fork::Branch(d) => {
                let Some(Term::CondBr(_, t, f)) = m.blocks[d].term else {
                    return Spread::default();
                };
                (vec![(d, t), (d, f)], self.innermost[d])
            }
            Fork::Exit(c) => (self.cycles[c].exits.clone(), self.cycles[c].parent),
        };
        let none = u32::MAX;
        let mut label = vec![none; n];
        let mut into: FxHashMap<usize, Vec<u32>> = FxHashMap::default();
        let mut low = usize::MAX;
        for (k, &(s, x)) in starts.iter().enumerate() {
            low = low.min(self.rank[s]);
            if self.rank[x] > self.rank[s] {
                into.entry(x).or_default().push((n + k) as u32);
            }
        }
        let mut out = Spread::default();
        if low == usize::MAX {
            return out;
        }
        for &b in &self.order[low + 1..] {
            let mut first = none;
            let mut multi = false;
            let mut see = |l: u32| {
                if first == none {
                    first = l;
                } else if first != l {
                    multi = true;
                }
            };
            if let Some(labels) = into.get(&b) {
                labels.iter().for_each(|&l| see(l));
            }
            for &p in &self.preds[b] {
                if self.rank[p] < self.rank[b] && label[p] != none {
                    see(label[p]);
                }
            }
            if multi {
                label[b] = b as u32;
                out.joins.push(b);
            } else {
                label[b] = first;
            }
        }
        while let Some(c) = candidate {
            let cy = &self.cycles[c];
            let mut stay: Vec<u32> = cy
                .latches
                .iter()
                .map(|&t| label[t])
                .filter(|&l| l != none)
                .collect();
            let mut leave: Vec<u32> = cy
                .exits
                .iter()
                .map(|&(u, _)| label[u])
                .chain(cy.rets.iter().map(|&r| label[r]))
                .filter(|&l| l != none)
                .collect();
            for (k, &(s, x)) in starts.iter().enumerate() {
                if !cy.member[s] {
                    continue;
                }
                if x == cy.header {
                    stay.push((n + k) as u32);
                } else if !cy.member[x] {
                    leave.push((n + k) as u32);
                }
            }
            stay.sort_unstable();
            stay.dedup();
            leave.sort_unstable();
            leave.dedup();
            let mut all = stay.clone();
            all.extend_from_slice(&leave);
            all.sort_unstable();
            all.dedup();
            if !stay.is_empty() && !leave.is_empty() && all.len() >= 2 {
                out.cycles.push(c);
            }
            if stay.len() >= 2 {
                out.headers.push(cy.header);
            }
            candidate = cy.parent;
        }
        out
    }

    fn collect_uses(&mut self, m: &Module) {
        let mut uses = self.def.clone();
        for &b in &self.order {
            let blk = &m.blocks[b];
            let mut note = |v: V| {
                if let V::Inst(k) = v {
                    let level = self.at_raw(v, b);
                    let slot = &mut uses[k as usize];
                    *slot = (*slot).max(level);
                }
            };
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&m.insts[i as usize].op, &mut note);
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                note(c);
            }
        }
        self.uses = uses;
    }

    fn map(&self, level: Level) -> Level {
        if self.scope.wave_is_group && level == Level::Wave {
            Level::Group
        } else {
            level
        }
    }

    pub(super) fn reached(&self, v: V) -> bool {
        match v {
            V::Inst(k) => self.owner.get(k as usize).is_some_and(|&b| b != usize::MAX),
            _ => true,
        }
    }

    pub(super) fn at(&self, v: V, block: usize) -> Level {
        if block >= self.rank.len() {
            return Level::Divergent;
        }
        self.map(self.at_raw(v, block))
    }

    pub(super) fn level(&self, v: V) -> Level {
        match v {
            V::Inst(_) if !self.reached(v) => Level::Divergent,
            V::Inst(k) => self.map(self.uses[k as usize]),
            _ => Level::Group,
        }
    }

    #[allow(dead_code)]
    pub(super) fn is_group(&self, v: V) -> bool {
        self.level(v) == Level::Group
    }

    #[allow(dead_code)]
    pub(super) fn is_wave(&self, v: V) -> bool {
        self.level(v) <= Level::Wave
    }

    fn holds_at(&self, value: V, block: usize, level: Level) -> bool {
        !matches!(value, V::Inst(_)) || (self.reached(value) && self.at(value, block) <= level)
    }

    pub(super) fn resolves_at(&self, repl: &[Option<V>], v: V, block: usize, level: Level) -> bool {
        let value = resolve(repl, v);
        let mut link = v;
        while let V::Inst(id) = link
            && let Some(next) = repl[id as usize]
        {
            let home = self.owner[id as usize];
            if home != usize::MAX && !self.holds_at(value, home, Level::Wave) {
                return false;
            }
            link = next;
        }
        self.holds_at(value, block, level)
    }

    pub(super) fn keep_uniform_substitutions(&self, repl: &mut [Option<V>], substituted: &[u32]) {
        loop {
            let mut dropped = false;
            for &id in substituted {
                let home = self.owner[id as usize];
                if repl[id as usize].is_none() || home == usize::MAX {
                    continue;
                }
                let value = resolve(repl, V::Inst(id));
                if !self.holds_at(value, home, Level::Wave) {
                    repl[id as usize] = None;
                    dropped = true;
                }
            }
            if !dropped {
                break;
            }
        }
    }
}

fn raise(spread: &Spread, level: Level, joins: &mut [Level], exits: &mut [Level]) {
    for &b in spread.joins.iter().chain(&spread.headers) {
        joins[b] = joins[b].max(level);
    }
    for &c in &spread.cycles {
        exits[c] = exits[c].max(level);
    }
}
