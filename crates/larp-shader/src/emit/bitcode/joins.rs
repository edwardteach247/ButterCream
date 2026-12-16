//! Joins inside a branch's region that code outside the region also jumps to, split
//! (`LARP_STRUCTURED_EXITS`, `emit::structured_exits`; ported from `44-lumegx-rdna1` `6548792`
//! by `SonicRaT`, GPL-3.0-or-later).
//!
//! The lowering keeps the console program's block graph. Where the console compiler let
//! two paths share a tail (a branch arm that ends in the middle of another branch's arm,
//! an early exit that runs into the code after a merge), a branch's region has a second
//! entry. The driver's compiler makes such a graph structured with flags it carries to the
//! merges, and keeps the values of both paths live across the whole region.
//!
//! The pass gives each such join a copy for the edges from outside the region (node
//! splitting), as an HLSL program with `if`/`else`, `break` and `return` has it. Every
//! path runs the same instructions in the same order as before; only the blocks they are
//! in differ. Values defined in a split block get joins (phis) where both copies meet.
//!
//! A block with an operation of several lanes (wave and quad operations, derivatives and
//! the samples that take them, barriers) is not split: lanes that met there would run
//! it apart. Nor is one whose handle or pointer another block reads (no join may take
//! those). Loop headers, and blocks that go round or out of their loop (latches, exit
//! tests), are not split. The growth is bounded.

use std::collections::{HashMap, HashSet};

use super::opt::map_operands;
use super::{Module, Op, Term, TypeDef, V, for_each_operand, successors};

/// The largest block copied, in instructions.
const MAX_COPY: usize = 80;

/// Immediate dominators over a graph of `n` nodes from `entry` (Cooper, Harvey and
/// Kennedy); `usize::MAX` for nodes not reached.
fn dominators(n: usize, entry: usize, succ: &[Vec<usize>]) -> Vec<usize> {
    let mut seen = vec![false; n];
    let mut post = Vec::with_capacity(n);
    let mut stack = vec![(entry, 0usize)];
    seen[entry] = true;
    while let Some(top) = stack.last_mut() {
        let (b, k) = *top;
        top.1 += 1;
        match succ[b].get(k) {
            Some(&s) if !seen[s] => {
                seen[s] = true;
                stack.push((s, 0));
            }
            Some(_) => {}
            None => {
                post.push(b);
                stack.pop();
            }
        }
    }
    let mut order = vec![usize::MAX; n];
    for (i, &b) in post.iter().enumerate() {
        order[b] = i;
    }
    let mut pred = vec![Vec::new(); n];
    for &b in &post {
        for &s in &succ[b] {
            pred[s].push(b);
        }
    }
    let mut idom = vec![usize::MAX; n];
    idom[entry] = entry;
    let mut changed = true;
    while changed {
        changed = false;
        for &b in post.iter().rev() {
            if b == entry {
                continue;
            }
            let mut new = usize::MAX;
            for &p in &pred[b] {
                if idom[p] == usize::MAX {
                    continue;
                }
                new = if new == usize::MAX {
                    p
                } else {
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while order[x] < order[y] {
                            x = idom[x];
                        }
                        while order[y] < order[x] {
                            y = idom[y];
                        }
                    }
                    x
                };
            }
            if new != idom[b] {
                idom[b] = new;
                changed = true;
            }
        }
    }
    idom
}

impl Module {
    /// Whether a value of `x` that no join may take (a resource handle, a pointer) is read
    /// in another block: a copy of `x` would need one there.
    fn handles_leave(&self, x: usize) -> bool {
        let joinless = |i: u32| match &self.types[self.insts[i as usize].ty.0 as usize] {
            TypeDef::Ptr(..) => true,
            TypeDef::Struct(Some(name), _) => name.starts_with("dx.types.Handle"),
            _ => false,
        };
        let mine: HashSet<u32> = self.blocks[x]
            .phis
            .iter()
            .chain(&self.blocks[x].body)
            .copied()
            .filter(|&i| joinless(i))
            .collect();
        if mine.is_empty() {
            return false;
        }
        let read = |v: V| matches!(v, V::Inst(i) if mine.contains(&i));
        let mut found = false;
        for (b, block) in self.blocks.iter().enumerate().filter(|&(b, _)| b != x) {
            for &i in block.phis.iter().chain(&block.body) {
                for_each_operand(&self.insts[i as usize].op, |v| found |= read(v));
            }
            if let Some(Term::CondBr(c, ..)) = block.term {
                found |= read(c);
            }
            let _ = b;
            if found {
                return true;
            }
        }
        false
    }

    /// Whether a block runs an operation that reads or waits for other lanes.
    fn crosses_lanes(&self, b: usize) -> bool {
        self.blocks[b].body.iter().any(|&i| {
            let Op::Call(f, _) = &self.insts[i as usize].op else { return false };
            let full = self.funcs[*f as usize].name.as_str();
            let Some(name) = full.strip_prefix("dx.op.") else { return false };
            name.starts_with("wave")
                || name.starts_with("quad")
                || name.starts_with("barrier")
                || name.starts_with("deriv")
                || name.starts_with("calculateLOD")
                || name.starts_with("sample.")
                || name.starts_with("sampleBias")
                || name.starts_with("sampleCmp.")
                || name.starts_with("sampleCmpBias")
        })
    }

    /// Splits joins that make a branch's region have a second entry (the module doc).
    /// Returns how many blocks were copied.
    pub(crate) fn split_joins(&mut self) -> usize {
        if self.blocks.is_empty() {
            return 0;
        }
        let start = self.insts.len();
        // Copies stop once they would add half the instructions again.
        let budget = start / 2 + 64;
        let mut splits = 0;
        while splits < 512 && self.insts.len() - start < budget {
            let Some((x, outside)) = self.find_split() else { break };
            let size = self.blocks[x].phis.len() + self.blocks[x].body.len();
            if self.insts.len() - start + size > budget {
                break;
            }
            self.split(x, &outside);
            splits += 1;
        }
        splits
    }

    /// The first join to split, with the predecessors its copy takes.
    fn find_split(&self) -> Option<(usize, Vec<usize>)> {
        let (rpo, preds, idom) = self.analyze();
        let n = self.blocks.len();
        let dominates = |a: usize, mut b: usize| loop {
            if a == b {
                return true;
            }
            if b == 0 || idom[b] == usize::MAX {
                return false;
            }
            b = idom[b];
        };
        // Natural loops: body by header, and each block's innermost header.
        let mut body: HashMap<usize, Vec<bool>> = HashMap::new();
        for &b in &rpo {
            for &h in successors(self.blocks[b].term).iter() {
                if dominates(h, b) {
                    let set = body.entry(h).or_insert_with(|| vec![false; n]);
                    set[h] = true;
                    let mut work = vec![b];
                    while let Some(y) = work.pop() {
                        if !set[y] {
                            set[y] = true;
                            work.extend(preds[y].iter().copied());
                        }
                    }
                }
            }
        }
        let sizes: HashMap<usize, usize> = body
            .iter()
            .map(|(&h, s)| (h, s.iter().filter(|&&x| x).count()))
            .collect();
        let inner = |b: usize| -> Option<usize> {
            body.iter()
                .filter(|(_, s)| s[b])
                .min_by_key(|(h, _)| (sizes[*h], **h))
                .map(|(&h, _)| h)
        };
        let innermost: Vec<Option<usize>> = (0..n).map(inner).collect();
        let parent = |h: usize| -> Option<usize> {
            body.iter()
                .filter(|&(&g, s)| g != h && s[h])
                .min_by_key(|(g, _)| (sizes[*g], **g))
                .map(|(&g, _)| g)
        };
        let mut contexts: Vec<Option<usize>> = vec![None];
        let mut headers: Vec<usize> = body.keys().copied().collect();
        headers.sort_by_key(|&h| rpo.iter().position(|&b| b == h));
        contexts.extend(headers.iter().map(|&h| Some(h)));
        let mut in_rpo = vec![usize::MAX; n];
        for (i, &b) in rpo.iter().enumerate() {
            in_rpo[b] = i;
        }
        for c in contexts {
            let inside = |b: usize| in_rpo[b] != usize::MAX && c.is_none_or(|h| body[&h][b]);
            let rep = |b: usize| -> usize {
                let mut r = b;
                let mut h = innermost[b];
                while let Some(g) = h {
                    if Some(g) == c {
                        break;
                    }
                    r = g;
                    h = parent(g);
                }
                r
            };
            let (cont, brk, exit) = (n, n + 1, n + 2);
            let mut succ = vec![Vec::new(); n + 3];
            for &b in rpo.iter().filter(|&&b| inside(b)) {
                let rb = rep(b);
                let ss = successors(self.blocks[b].term);
                if ss.is_empty() {
                    succ[rb].push(exit);
                }
                for &s in ss.iter() {
                    let to = if Some(s) == c && dominates(s, b) {
                        cont
                    } else if !inside(s) {
                        brk
                    } else {
                        let rs = rep(s);
                        if rs == rb || dominates(s, b) {
                            continue;
                        }
                        rs
                    };
                    if !succ[rb].contains(&to) {
                        succ[rb].push(to);
                    }
                }
            }
            succ[cont].push(exit);
            succ[brk].push(exit);
            let mut rev = vec![Vec::new(); n + 3];
            for (b, ss) in succ.iter().enumerate() {
                for &s in ss {
                    rev[s].push(b);
                }
            }
            let ipdom = dominators(n + 3, exit, &rev);
            for &d in rpo
                .iter()
                .filter(|&&b| inside(b) && innermost[b] == c && rep(b) == b)
            {
                if succ[d].len() < 2 || ipdom[d] == usize::MAX {
                    continue;
                }
                let m = ipdom[d];
                let mut region = vec![false; n + 3];
                let mut work: Vec<usize> = succ[d].clone();
                while let Some(y) = work.pop() {
                    if y == m || y >= n || region[y] {
                        continue;
                    }
                    region[y] = true;
                    work.extend(succ[y].iter().copied());
                }
                let mut members: Vec<usize> = (0..n).filter(|&y| region[y]).collect();
                members.sort_by_key(|&y| in_rpo[y]);
                for x in members {
                    if innermost[x] != c || body.contains_key(&x) {
                        continue;
                    }
                    if self.blocks[x].body.len() > MAX_COPY {
                        continue;
                    }
                    if succ[x].iter().any(|&s| s == cont || s == brk) {
                        continue;
                    }
                    let outside: Vec<usize> = preds[x]
                        .iter()
                        .copied()
                        .filter(|&p| {
                            let rp = rep(p);
                            rp != d && !region[rp] && !dominates(x, p)
                        })
                        .collect();
                    if !outside.is_empty() && outside.len() < preds[x].len() {
                        if self.crosses_lanes(x) || self.handles_leave(x) {
                            continue;
                        }
                        let mut outside = outside;
                        outside.sort_unstable();
                        outside.dedup();
                        return Some((x, outside));
                    }
                }
            }
        }
        None
    }

    /// Copies block `x` for the edges from `outside`, and joins the values it defines
    /// where the two copies meet.
    fn split(&mut self, x: usize, outside: &[usize]) {
        let y = self.new_block();
        let mut map: HashMap<u32, V> = HashMap::new();
        for p in self.blocks[x].phis.clone() {
            let ty = self.insts[p as usize].ty;
            let Op::Phi(inc) = self.insts[p as usize].op.clone() else { continue };
            let (moved, kept): (Vec<_>, Vec<_>) =
                inc.into_iter().partition(|e| outside.contains(&e.1));
            self.insts[p as usize].op = Op::Phi(kept);
            let q = self.phi(y, ty);
            self.set_phi(q, moved);
            map.insert(p, q);
        }
        let mapped = |map: &HashMap<u32, V>, v: V| match v {
            V::Inst(i) => map.get(&i).copied().unwrap_or(v),
            _ => v,
        };
        for i in self.blocks[x].body.clone() {
            let mut inst = self.insts[i as usize].clone();
            map_operands(&mut inst.op, |v| mapped(&map, v));
            let j = self.insts.len() as u32;
            self.insts.push(inst);
            self.blocks[y].body.push(j);
            map.insert(i, V::Inst(j));
        }
        let term = match self.blocks[x].term {
            Some(Term::CondBr(c, t, f)) => Some(Term::CondBr(mapped(&map, c), t, f)),
            t => t,
        };
        self.blocks[y].term = term;
        let to_y = |t: usize| if t == x { y } else { t };
        for &p in outside {
            self.blocks[p].term = match self.blocks[p].term {
                Some(Term::Br(t)) => Some(Term::Br(to_y(t))),
                Some(Term::CondBr(c, t, f)) => Some(Term::CondBr(c, to_y(t), to_y(f))),
                t => t,
            };
        }
        // The successors' joins take the copy's values from y.
        let mut succs: Vec<usize> = successors(self.blocks[x].term).to_vec();
        succs.dedup();
        for s in succs {
            for p in self.blocks[s].phis.clone() {
                let Op::Phi(inc) = &self.insts[p as usize].op else { continue };
                let add: Vec<(V, usize)> = inc
                    .iter()
                    .filter(|e| e.1 == x)
                    .map(|e| (mapped(&map, e.0), y))
                    .collect();
                if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                    inc.extend(add);
                }
            }
        }
        self.repair(x, y, &map);
    }

    /// Uses of values defined in `x` outside `x` and `y` (its copy, `map`) read the one
    /// that reaches them, through new joins where both do.
    fn repair(&mut self, x: usize, y: usize, map: &HashMap<u32, V>) {
        let reached = self.reached();
        let n = self.blocks.len();
        let mut preds = vec![Vec::new(); n];
        for b in (0..n).filter(|&b| reached[b]) {
            for &s in successors(self.blocks[b].term).iter() {
                if !preds[s].contains(&b) {
                    preds[s].push(b);
                }
            }
        }
        #[derive(Clone, Copy)]
        enum At {
            End(usize),
            Start(usize),
        }
        let defined = |v: V| matches!(v, V::Inst(i) if map.contains_key(&i));
        let mut uses: Vec<(Option<u32>, V, At)> = Vec::new();
        for b in (0..n).filter(|&b| reached[b] && b != x && b != y) {
            for &i in self.blocks[b].phis.iter() {
                if let Op::Phi(inc) = &self.insts[i as usize].op {
                    for &(v, from) in inc {
                        if defined(v) && from != x && from != y {
                            uses.push((Some(i), v, At::End(from)));
                        }
                    }
                }
            }
            for &i in self.blocks[b].body.iter() {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if defined(v) {
                        uses.push((Some(i), v, At::Start(b)));
                    }
                });
            }
            if let Some(Term::CondBr(c, ..)) = self.blocks[b].term
                && defined(c)
            {
                uses.push((None, c, At::Start(b)));
            }
        }
        let mut by_value: HashMap<u32, Vec<usize>> = HashMap::new();
        for (k, &(_, v, _)) in uses.iter().enumerate() {
            let V::Inst(i) = v else { continue };
            by_value.entry(i).or_default().push(k);
        }
        let mut values: Vec<u32> = by_value.keys().copied().collect();
        values.sort_unstable();
        for orig in values {
            let copy = map[&orig];
            let ty = self.insts[orig as usize].ty;
            let mut at_start: HashMap<usize, V> = HashMap::new();
            let mut pending: Vec<(V, usize)> = Vec::new();
            let end = |m: &mut Module,
                       b: usize,
                       at_start: &mut HashMap<usize, V>,
                       pending: &mut Vec<(V, usize)>|
             -> V {
                let mut b = b;
                loop {
                    if b == x {
                        return V::Inst(orig);
                    }
                    if b == y {
                        return copy;
                    }
                    if let Some(&v) = at_start.get(&b) {
                        return v;
                    }
                    match preds[b].as_slice() {
                        [p] => b = *p,
                        [] => return m.undef(ty),
                        _ => {
                            let q = m.phi(b, ty);
                            at_start.insert(b, q);
                            pending.push((q, b));
                            return q;
                        }
                    }
                }
            };
            let mut resolved: Vec<(usize, V)> = Vec::new();
            for &k in &by_value[&orig] {
                let (_, _, at) = uses[k];
                let v = match at {
                    At::End(b) => end(self, b, &mut at_start, &mut pending),
                    At::Start(b) => match preds[b].as_slice() {
                        [p] => end(self, *p, &mut at_start, &mut pending),
                        [] => self.undef(ty),
                        _ => {
                            if let Some(&v) = at_start.get(&b) {
                                v
                            } else {
                                let q = self.phi(b, ty);
                                at_start.insert(b, q);
                                pending.push((q, b));
                                q
                            }
                        }
                    },
                };
                resolved.push((k, v));
            }
            while let Some((q, b)) = pending.pop() {
                let mut inc = Vec::with_capacity(preds[b].len());
                for p in preds[b].clone() {
                    let v = end(self, p, &mut at_start, &mut pending);
                    inc.push((v, p));
                }
                self.set_phi(q, inc);
            }
            for (k, v) in resolved {
                let (inst, old, at) = uses[k];
                match (inst, at) {
                    (Some(i), At::End(from)) => {
                        if let Op::Phi(inc) = &mut self.insts[i as usize].op {
                            for e in inc.iter_mut().filter(|e| e.1 == from && e.0 == old) {
                                e.0 = v;
                            }
                        }
                    }
                    (Some(i), At::Start(_)) => {
                        map_operands(&mut self.insts[i as usize].op, |o| {
                            if o == old { v } else { o }
                        });
                    }
                    (None, At::Start(b)) => {
                        if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term
                            && c == old
                        {
                            self.blocks[b].term = Some(Term::CondBr(v, t, f));
                        }
                    }
                    (None, At::End(_)) => {}
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Attr, Bin, Module, Op, Term, V, pred};

    /// entry -> A | B; A -> J | A2; B -> J (into A's region); J -> K -> M; A2 -> M.
    fn shared_tail() -> (Module, [usize; 7], V) {
        let mut m = Module::default();
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        let _ = m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let i32t = m.int(32);
        let use_ty = m.func_ty(void, vec![i32t]);
        let _ = m.ptr(use_ty);
        let sink = m.function("dx.op.bufferStore.i32", use_ty, Some(Attr::NoUnwind), false);
        let b: [usize; 7] = std::array::from_fn(|_| m.new_block());
        let [entry, a, a2, bb, j, k, mm] = b;
        let (zero, one) = (m.i32(0), m.i32(1));
        let c1 = m.cmp(entry, pred::EQ, zero, one);
        m.terminate(entry, Term::CondBr(c1, a, bb));
        let va = m.bin(a, Bin::Add, one, one);
        let c2 = m.cmp(a, pred::NE, va, zero);
        m.terminate(a, Term::CondBr(c2, j, a2));
        let x2 = m.bin(a2, Bin::Add, va, one);
        m.terminate(a2, Term::Br(mm));
        let vb = m.bin(bb, Bin::Add, one, zero);
        m.terminate(bb, Term::Br(j));
        let p = m.phi(j, i32t);
        m.set_phi(p, vec![(va, a), (vb, bb)]);
        let q = m.bin(j, Bin::Add, p, one);
        m.terminate(j, Term::Br(k));
        let s = m.bin(k, Bin::Mul, q, q);
        m.terminate(k, Term::Br(mm));
        let r = m.phi(mm, i32t);
        m.set_phi(r, vec![(s, k), (x2, a2)]);
        m.call(mm, sink, vec![r]);
        m.terminate(mm, Term::Ret);
        (m, b, r)
    }

    #[test]
    fn a_tail_shared_with_a_region_gets_its_own_copy() {
        let (mut m, [_, a, _, bb, j, k, mm], r) = shared_tail();
        assert!(m.find_split().is_some());
        let n = m.split_joins();
        assert_eq!(n, 2, "J and then K");
        assert!(m.find_split().is_none());
        m.verify().expect("valid SSA after split_joins");
        let (_, preds, _) = m.analyze();
        assert_eq!(preds[j], vec![a]);
        assert!(!preds[k].contains(&bb));
        let V::Inst(r) = r else { panic!() };
        let Op::Phi(inc) = &m.insts[r as usize].op else { panic!() };
        assert_eq!(inc.len(), 3);
        assert_eq!(preds[mm].len(), 3);
        let _ = m.write();
    }

    #[test]
    fn a_block_with_a_wave_operation_is_kept() {
        let (mut m, [.., j, _, _], _) = shared_tail();
        let i32t = m.int(32);
        let wave_ty = m.func_ty(i32t, vec![i32t]);
        let _ = m.ptr(wave_ty);
        let wave = m.function("dx.op.waveReadLaneFirst.i32", wave_ty, Some(Attr::NoUnwind), false);
        let one = m.i32(1);
        m.call(j, wave, vec![one]);
        assert_eq!(m.split_joins(), 0);
        let (_, preds, _) = m.analyze();
        assert_eq!(preds[j].len(), 2);
    }

    #[test]
    fn the_switch_reads_off_every_program_or_a_list() {
        use crate::emit::parse_structured_exits as p;
        assert!(p("0").is_empty());
        assert_eq!(p("").len(), 5);
        assert!(p("").contains(&0x8bbc_bda6_008e_aa37));
        assert_eq!(p("1"), vec![0]);
        assert_eq!(
            p("0a5ecfee6b79e13b, 5cf00dc39042edaf,0a5ecfee6b79e13b"),
            vec![0x0a5e_cfee_6b79_e13b, 0x5cf0_0dc3_9042_edaf]
        );
    }
}
