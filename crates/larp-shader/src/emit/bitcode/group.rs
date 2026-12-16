//! TITLE-COMPUTE (`Mangrove VIr 5765dd7`, GPL-3.0-or-later): what a thread group
//! waits for and does not need to. Two passes, each reached per-program via
//! `LARP_RECOMPILE=best` (`by_hash::RECOMPILE_BEST`), never changing keys of
//! unlisted programs:
//!
//! - [`Module::drop_meetings`]: leaves out a group barrier fencing group-shared
//!   memory alone (mode `1 | 8 = 9`) where every access reachable before it
//!   commutes with every access reachable after it across the full CFG (loops
//!   included): reads with reads; same-op integer atomics whose return value is
//!   unread; stores of the exact same constant.
//! - [`Module::loop_reads`]: hoists read-only view loads (and immutable host
//!   `SLOT_TABLES`/`SLOT_TABLES_PS`/`SLOT_SHIFTS`/`SLOT_STRIDES` loads) out of
//!   natural loops whose address is loop-invariant even behind branches or
//!   alongside groupshared LDS writes.

use std::collections::{HashMap, HashSet};

use super::latency::{ANNOTATE_HANDLE, BUFFER_LOAD, RAW_BUFFER_LOAD, TEXTURE_STORE};
use super::opt::{Effect, Tree, map_operands};
use super::{Const, Inst, Module, Op, Rmw, Term, V, for_each_operand};

/// A wait for the group with a group-shared fence, nothing else.
const MEETING: u32 = 1 | 8;
// dx.op codes (DXIL)
const CBUFFER_LOAD_LEGACY: i64 = 59;
const HANDLE_FROM_BINDING: i64 = 217;

/// The barrier bits that fence memory views.
const VIEWS: u32 = 2 | 4;

/// The kinds of access, as bits of a set. The rest are given out per program.
const LDS_READ: u32 = 0;
const LDS_OTHER: u32 = 1;
const VIEW_READ: u32 = 2;
const VIEW_WRITE: u32 = 3;
const FIRST_FREE: u32 = 4;

/// What a block holds, in order.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Step {
    /// A barrier that orders everything looked at here.
    Barrier,
    Access(u32),
}

/// Whether two accesses of these kinds may be made in either order.
fn commute(a: u32, b: u32) -> bool {
    let view = |x| matches!(x, VIEW_READ | VIEW_WRITE);
    view(a) != view(b) || a == b && !matches!(a, LDS_OTHER | VIEW_WRITE)
}

fn bits(set: u64) -> impl Iterator<Item = u32> {
    (0..64).filter(move |b| set >> b & 1 != 0)
}

impl Module {
    /// Whether `p` points into group-shared memory.
    fn group_shared(&self, mut p: V) -> bool {
        for _ in 0..16 {
            match p {
                V::Inst(g) => match &self.insts[g as usize].op {
                    Op::Gep(_, base, _) => p = *base,
                    _ => return false,
                },
                V::Global(g) => return self.globals[g as usize].space == 3,
                _ => return false,
            }
        }
        false
    }

    /// `meetings`: drops redundant mode-9 group-shared barriers where every
    /// access before and after commutes across the CFG. Returns barriers dropped.
    pub(crate) fn drop_meetings(&mut self, plant: bool) -> u32 {
        let n = self.blocks.len();
        let effects = self.effects();
        let mut read = HashSet::new();
        for b in &self.blocks {
            for &i in b.phis.iter().chain(&b.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    read.insert(v);
                });
            }
            if let Some(Term::CondBr(c, ..)) = b.term {
                read.insert(c);
            }
        }
        let mut kinds: HashMap<(Option<u32>, Option<V>), u32> = HashMap::new();
        let mut kind = |key: (Option<u32>, Option<V>)| -> u32 {
            let next = FIRST_FREE + kinds.len() as u32;
            match kinds.get(&key) {
                Some(&k) => k,
                None if next < 64 => {
                    kinds.insert(key, next);
                    next
                }
                None => LDS_OTHER,
            }
        };
        let mut steps: Vec<Vec<(usize, Step)>> = Vec::with_capacity(n);
        let mut sites = Vec::new();
        for (b, block) in self.blocks.iter().enumerate() {
            let mut out = Vec::new();
            for (at, &i) in block.body.iter().enumerate() {
                let step = match &self.insts[i as usize].op {
                    Op::Call(f, _) => match self.barrier_mode(i) {
                        Some(mode) if mode & MEETING == MEETING => {
                            if mode == MEETING {
                                sites.push((b, out.len()));
                            }
                            Step::Barrier
                        }
                        Some(_) => continue,
                        None => match effects[*f as usize] {
                            Effect::Pure | Effect::Lanes => continue,
                            Effect::Reads => Step::Access(VIEW_READ),
                            Effect::Writes => Step::Access(VIEW_WRITE),
                        },
                    },
                    Op::Load(p) if self.group_shared(*p) => Step::Access(LDS_READ),
                    Op::Load(_) if self.class(&effects, i) == Effect::Pure => continue,
                    Op::Store(p, v @ V::Const(_)) if self.group_shared(*p) => {
                        Step::Access(kind((None, Some(*v))))
                    }
                    Op::AtomicRmw(op, p, _)
                        if *op != Rmw::Xchg
                            && self.group_shared(*p)
                            && !read.contains(&V::Inst(i)) =>
                    {
                        Step::Access(kind((Some(*op as u32), None)))
                    }
                    Op::Load(_) | Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => {
                        Step::Access(LDS_OTHER)
                    }
                    _ => continue,
                };
                out.push((at, step));
            }
            steps.push(out);
        }
        if sites.is_empty() {
            return 0;
        }
        let next: Vec<Vec<usize>> = self
            .blocks
            .iter()
            .map(|b| super::successors(b.term).iter().copied().collect())
            .collect();
        let mut before = vec![Vec::new(); n];
        for (b, to) in next.iter().enumerate() {
            for &t in to {
                before[t].push(b);
            }
        }
        fn over<'a>(
            set: u64,
            steps: impl Iterator<Item = &'a (usize, Step)>,
            gone: &HashSet<(usize, usize)>,
            b: usize,
        ) -> u64 {
            steps.fold(set, |s, &(at, step)| match step {
                Step::Barrier if gone.contains(&(b, at)) => s,
                Step::Barrier => 0,
                Step::Access(k) => s | 1 << k,
            })
        }
        let flow = |gone: &HashSet<(usize, usize)>, back: bool| -> Vec<u64> {
            let from = if back { &next } else { &before };
            let through = |b: usize, set: u64| {
                if back {
                    over(set, steps[b].iter().rev(), gone, b)
                } else {
                    over(set, steps[b].iter(), gone, b)
                }
            };
            let mut at = vec![0u64; n];
            loop {
                let mut changed = false;
                for b in 0..n {
                    let set = from[b].iter().fold(0, |s, &p| s | through(p, at[p]));
                    changed |= set != at[b];
                    at[b] = set;
                }
                if !changed {
                    return at;
                }
            }
        };
        let mut gone: HashSet<(usize, usize)> = HashSet::new();
        for (b, s) in sites {
            let first = over(flow(&gone, false)[b], steps[b][..s].iter(), &gone, b);
            let after = over(flow(&gone, true)[b], steps[b][s + 1..].iter().rev(), &gone, b);
            if plant || bits(first).all(|x| bits(after).all(|y| commute(x, y))) {
                gone.insert((b, steps[b][s].0));
            }
        }
        for (b, block) in self.blocks.iter_mut().enumerate() {
            let mut at = 0;
            block.body.retain(|_| {
                at += 1;
                !gone.contains(&(b, at - 1))
            });
        }
        if plant {
            for i in 0..self.insts.len() {
                if !read.contains(&V::Inst(i as u32))
                    && let Op::AtomicRmw(op @ Rmw::Add, ..) = &mut self.insts[i].op
                {
                    *op = Rmw::Sub;
                }
            }
        }
        gone.len() as u32
    }

    /// Whether `i` reads the host's lists of slots at a place that holds one on every path.
    fn slot_list_read(&self, i: u32) -> bool {
        use crate::emit::shader::{
            ROOT_CBV_SPACE, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES, SLOT_TABLES_PS,
        };
        if self.lat_dx(i) != Some(RAW_BUFFER_LOAD) {
            return false;
        }
        let args = |v: V, code: i64| -> Option<&[V]> {
            let V::Inst(i) = v else { return None };
            match &self.insts[i as usize].op {
                Op::Call(_, args) if self.lat_dx(i) == Some(code) => Some(args),
                _ => None,
            }
        };
        let list = || -> Option<i64> {
            let Op::Call(_, read) = &self.insts[i as usize].op else {
                return None;
            };
            let bound = args(
                *args(*read.get(1)?, ANNOTATE_HANDLE)?.get(1)?,
                HANDLE_FROM_BINDING,
            )?;
            let V::Const(bind) = *bound.get(1)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                return None;
            };
            let field = |n: usize| self.int_value(V::Const(*fields.get(n)?));
            (field(2)? == i64::from(ROOT_CBV_SPACE) && field(3).unwrap_or(0) == 0)
                .then_some(field(0)?)
        };
        let Some(list) = list() else {
            return false;
        };
        if [SLOT_SHIFTS, SLOT_STRIDES].map(i64::from).contains(&list) {
            return true;
        }
        let Op::Call(_, read) = &self.insts[i as usize].op else {
            return false;
        };
        [SLOT_TABLES, SLOT_TABLES_PS]
            .map(i64::from)
            .contains(&list)
            && read.get(2).is_some_and(|&v| self.of_user_data(v, 0))
    }

    /// Whether `v` is made of constants and constant buffer rows at constant places alone.
    fn of_user_data(&self, v: V, depth: u32) -> bool {
        let V::Inst(i) = v else {
            return matches!(v, V::Const(_));
        };
        let mut operands = Vec::new();
        match &self.insts[i as usize].op {
            _ if depth > 12 => return false,
            Op::Call(_, args) if self.lat_dx(i) == Some(CBUFFER_LOAD_LEGACY) => {
                return matches!(args.get(2), Some(V::Const(_)));
            }
            Op::Call(f, _) if !self.funcs[*f as usize].name.starts_with("dx.op.binary.i32") => {
                return false;
            }
            op @ (Op::Bin(..) | Op::Extract(..) | Op::Call(..)) => {
                for_each_operand(op, |x| operands.push(x))
            }
            _ => return false,
        }
        operands.into_iter().all(|x| self.of_user_data(x, depth + 1))
    }

    fn group_natural_loops(&self, tree: &Tree) -> Vec<(usize, Vec<bool>)> {
        let n = self.blocks.len();
        let dominates = |a: usize, mut b: usize| loop {
            if a == b {
                return true;
            }
            if b == 0 || b >= n || tree.idom[b] == usize::MAX || tree.idom[b] == b {
                return false;
            }
            b = tree.idom[b];
        };
        let mut loops = Vec::new();
        for &h in &tree.order {
            let latches: Vec<usize> = tree.preds[h]
                .iter()
                .copied()
                .filter(|&p| dominates(h, p))
                .collect();
            if latches.is_empty() {
                continue;
            }
            let mut in_loop = vec![false; n];
            in_loop[h] = true;
            let mut work = Vec::new();
            for l in latches {
                if !in_loop[l] {
                    in_loop[l] = true;
                    work.push(l);
                }
            }
            while let Some(b) = work.pop() {
                for &p in &tree.preds[b] {
                    if !in_loop[p] {
                        in_loop[p] = true;
                        work.push(p);
                    }
                }
            }
            loops.push((h, in_loop));
        }
        loops
    }

    /// `loopread`: hoists loop-invariant read-only view reads (and host slot
    /// list reads) before natural loops with a single outside predecessor.
    pub(crate) fn loop_reads(&mut self, plant: bool, past_writes: bool) -> u32 {
        if self.blocks.is_empty() {
            return 0;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let dominates = |a: usize, mut b: usize| loop {
            if a == b {
                return true;
            }
            if b == 0 || tree.idom[b] == usize::MAX {
                return false;
            }
            b = tree.idom[b];
        };
        let loops = self.group_natural_loops(&tree);
        let mut moved = 0;
        let mut sites: Vec<(usize, u32, bool)> = Vec::new();
        for (header, inside) in &loops {
            let mut outside = tree.preds[*header].iter().copied().filter(|&p| !inside[p]);
            let (Some(pre), None) = (outside.next(), outside.next()) else {
                continue;
            };
            let blocks: Vec<usize> = tree.order.iter().copied().filter(|&b| inside[b]).collect();
            let (mut textures, mut others) = (false, false);
            for &i in blocks.iter().flat_map(|&b| &self.blocks[b].body) {
                match &self.insts[i as usize].op {
                    Op::Store(p, _) | Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, ..) => {
                        others |= !self.group_shared(*p)
                    }
                    Op::Call(_, _) if self.lat_dx(i) == Some(TEXTURE_STORE) => textures = true,
                    Op::Call(f, _) if effects[*f as usize] == Effect::Writes => {
                        others |= self.barrier_mode(i).is_none_or(|m| m & VIEWS != 0);
                    }
                    _ => {}
                }
            }
            if (textures || others) && !past_writes {
                continue;
            }
            for &b in &blocks {
                for i in self.blocks[b].body.clone() {
                    let Some((view, sampler)) = self.lat_read(i) else {
                        continue;
                    };
                    let list = self.slot_list_read(i);
                    if !list
                        && (others
                            || textures
                                && !matches!(self.lat_dx(i), Some(RAW_BUFFER_LOAD | BUFFER_LOAD)))
                    {
                        continue;
                    }
                    if !list && !self.lat_heap_view(view, false)
                        || sampler.is_some_and(|s| !self.lat_heap_view(s, true))
                    {
                        continue;
                    }
                    let views = self.lat_views_read();
                    let enters = matches!(self.blocks[pre].term, Some(Term::Br(_)));
                    let proven = |v: V| {
                        (0..views.len()).any(|x| {
                            views[x].contains(&v) && (dominates(x, pre) || enters && x == *header)
                        })
                    };
                    if !list && !proven(view) || sampler.is_some_and(|s| !proven(s)) {
                        continue;
                    }
                    let home = self.lat_homes();
                    let base = self.insts.len() as u32;
                    let (mut made, mut list_insts): (HashMap<u32, V>, Vec<Inst>) =
                        Default::default();
                    let copy = self.lat_copy(
                        &effects,
                        V::Inst(i),
                        &|x| dominates(x, pre),
                        &home,
                        &HashMap::new(),
                        &mut made,
                        &mut list_insts,
                        base,
                        true,
                        false,
                        false,
                    );
                    let Some(V::Inst(new)) = copy else {
                        continue;
                    };
                    self.insts.extend(list_insts);
                    self.blocks[pre].body.extend(base..self.insts.len() as u32);
                    for u in 0..base {
                        if let Op::Extract(V::Inst(x), k) = self.insts[u as usize].op
                            && x == i
                        {
                            if plant && k < 4 {
                                sites.push((u as usize, k, self.lat_float_data(u, 0)));
                            }
                            self.insts[u as usize].op = Op::Extract(V::Inst(new), k);
                        } else {
                            map_operands(&mut self.insts[u as usize].op, |v| {
                                if v == V::Inst(i) { V::Inst(new) } else { v }
                            });
                        }
                    }
                    self.blocks[b].body.retain(|&x| x != i);
                    moved += 1;
                }
            }
        }
        let any_float = sites.iter().any(|s| s.2);
        for (u, k, float) in sites {
            if (float || !any_float)
                && let Op::Extract(x, _) = self.insts[u].op
            {
                self.insts[u].op = Op::Extract(x, k ^ 1);
            }
        }
        moved
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Attr, Bin, pred};
    use super::*;

    #[derive(Clone, Copy)]
    enum S {
        Meet(u32),
        Load,
        Set(u32),
        Put,
        Add,
        Take,
        View,
        Out,
    }
    use S::*;

    fn left(head: &[S], step: &[S], tail: &[S], plant: bool) -> [usize; 3] {
        let mut m = Module::default();
        let (i32t, void) = (m.int(32), m.void());
        let two = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(two);
        let view = m.function("dx.op.bufferLoad.i32", two, Some(Attr::ReadOnly), false);
        let store = m.function("dx.op.bufferStore.i32", two, Some(Attr::NoUnwind), false);
        let bty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(bty);
        let barrier = m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
        let main = m.func_ty(void, vec![]);
        m.ptr(main);
        m.function("main", main, None, true);
        let (entry, body, exit) = (m.new_block(), m.new_block(), m.new_block());
        let arr = m.array(4, i32t);
        let lds = m.global("lds", arr, 3);
        let (zero, k80) = (m.i32(0), m.i32(80));
        let x = m.call(entry, view, vec![zero, zero]);
        for (b, prog) in [(entry, head), (body, step), (exit, tail)] {
            let slot = m.element(b, lds, zero);
            for s in prog {
                match *s {
                    Meet(mode) => {
                        let k = m.i32(mode);
                        m.call(b, barrier, vec![k80, k]);
                    }
                    Load => {
                        m.load(b, slot);
                    }
                    Set(k) => {
                        let k = m.i32(k);
                        m.store(b, slot, k);
                    }
                    Put => m.store(b, slot, x),
                    Add => {
                        m.atomic(b, Rmw::Add, slot, x);
                    }
                    Take => {
                        let old = m.atomic(b, Rmw::Add, slot, x);
                        m.bin(b, Bin::Add, old, x);
                    }
                    View => {
                        m.call(b, view, vec![zero, x]);
                    }
                    Out => {
                        m.call(b, store, vec![zero, x]);
                    }
                }
            }
        }
        m.terminate(entry, Term::Br(body));
        let go = m.cmp(body, pred::SLT, x, zero);
        m.terminate(body, Term::CondBr(go, body, exit));
        m.terminate(exit, Term::Ret);
        m.drop_meetings(plant);
        [entry, body, exit].map(|b| {
            m.blocks[b]
                .body
                .iter()
                .filter(|&&i| {
                    matches!(&m.insts[i as usize].op, Op::Call(f, _) if *f == barrier_of(&m))
                })
                .count()
        })
    }

    fn barrier_of(m: &Module) -> u32 {
        m.funcs
            .iter()
            .position(|f| f.name == "dx.op.barrier")
            .expect("declared") as u32
    }

    #[test]
    fn a_meeting_goes_only_where_both_sides_commute() {
        assert_eq!(
            left(
                &[Meet(9), Set(0), Meet(9), Set(0)],
                &[Meet(9), Add, Meet(9)],
                &[Meet(9), Load],
                false
            ),
            [0, 1, 1]
        );
        assert_eq!(left(&[], &[Meet(9), Take], &[], false), [0, 1, 0]);
        assert_eq!(left(&[Set(0), Meet(9), Set(1)], &[], &[], false), [1, 0, 0]);
        assert_eq!(left(&[Put, Meet(9), Put], &[], &[], false), [1, 0, 0]);
        assert_eq!(left(&[], &[Meet(9), Add, Meet(9), Load], &[], false), [0, 2, 0]);
        assert_eq!(left(&[], &[Load, Meet(9), Put], &[], false), [0, 1, 0]);
        assert_eq!(
            left(&[Load, Meet(9), Load, Meet(11), Load], &[], &[], false),
            [1, 0, 0]
        );
        assert_eq!(left(&[Out, Meet(9), View], &[], &[], false), [1, 0, 0]);
        assert_eq!(left(&[Out, Meet(9), Load], &[], &[], false), [0, 0, 0]);
        assert_eq!(left(&[Put, Meet(9), Load], &[], &[], true), [0, 0, 0]);
    }
}
