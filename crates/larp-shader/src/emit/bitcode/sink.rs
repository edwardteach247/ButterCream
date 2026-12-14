//! GPU-RECOMPILE-2, `LARP_SINK` ([`Module::sink`]): register pressure by live-range
//! shortening (route 2 of the brief, beside `LARP_REMAT`'s rematerialisation).
//!
//! Why: the translation makes a value where the console program made it, often a long way
//! above where it is read (the console's own schedule, made for its register file). Each
//! such value is live from where it is made to its last read: at the register peak of the
//! hot programs those long ranges are what the driver must hold (GPU-RECOMPILE-2 sec. 3,
//! `peak.py`). The driver's compiler schedules within a block, but a DXIL instruction is
//! not moved across blocks by it when that would need proof it does not make (a read is
//! never marked speculatable; GUESS for pure ALU: measured by the A/B, not assumed).
//!
//! What it does:
//! - [`SINK_PURE`] (`LARP_SINK=1`): an instruction without effect (arithmetic, compares,
//!   casts, selects, extracts, pure `dx.op` calls; never a wave/quad operation, a phi or a
//!   derivative) is moved down to the block that dominates every read of it and is in no
//!   loop the original block is not in (the reads' nearest common dominator, walked up out
//!   of deeper loops), before its first read there; where that block is its own, it moves
//!   down to just before its first read.
//! - [`SINK_READS`] (`LARP_SINK=2`, includes 1): also reads of READ-ONLY views of the
//!   descriptor heap (the reads `LARP_LOAD_SPEC` moves, the other way), when no write of the
//!   program lies between the old and the new place (`opt.rs` memory regions) = load
//!   reordering: a read issued where its value is used, not where the console issued it.
//!
//! A move is made only when it does not lengthen more registers than it frees: the operands
//! not live at the new place anyway (live-in there, or read at or after it) cost their
//! width, the moved value frees its own (a read: the components read); moved when cost <=
//! freed (equal: a chain whose operand can follow in the next round). Up to three rounds.
//!
//! Exact by construction: the same instruction on the same values, executed on every path
//! that reaches one of its reads (the new block dominates them) and on no more lanes than
//! need it (no deeper loop; no lane-dependent operation moved); a read moved over no write
//! of the program returns the same bytes (another thread's unsynchronised store may fall
//! between any two points: `opt.rs` LOADS / DOM_LOADS reasoning). A read moved into a block
//! some lanes skip runs on fewer lanes: a read-only view, no implicit derivative (the moved
//! reads take an explicit level or none), so the lanes that run it get the same bits.
//!
//! Tests only (`xcost::SPEC_PLANT`): each moved compare whose reads are all selects of
//! float data takes the opposite predicate, and each moved read's float-data components are
//! swapped (0 <-> 1, 2 <-> 3): the must-fail control of the device differential.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::opt::Effect;
use super::{Module, Op, Term, TypeDef, V, for_each_operand};

/// Instructions without effect.
pub const SINK_PURE: u32 = 1;
/// Also reads of read-only heap views (load reordering).
pub const SINK_READS: u32 = 2;

static SEEN: AtomicU64 = AtomicU64::new(0);
static SUNK: AtomicU64 = AtomicU64::new(0);
static MOVED: AtomicU64 = AtomicU64::new(0);
static REFUSED: Mutex<Option<HashMap<&'static str, u64>>> = Mutex::new(None);

/// (candidates seen, moved to another block, moved down in their block) since the start.
/// 0 seen = the pass did not run or met no candidate (never "nothing was long-lived").
#[allow(dead_code)]
pub fn counts() -> (u64, u64, u64) {
    (SEEN.load(Relaxed), SUNK.load(Relaxed), MOVED.load(Relaxed))
}

/// The refusals since the start, by reason, sorted (seen = sunk + moved + refusals).
#[allow(dead_code)]
pub fn refusals() -> Vec<(&'static str, u64)> {
    let mut v: Vec<(&'static str, u64)> = REFUSED.lock().map(|m| m.as_ref().map(|m| m.iter().map(|(k, v)| (*k, *v)).collect()).unwrap_or_default()).unwrap_or_default();
    v.sort_unstable();
    v
}

/// What one call did; `seen == sunk + moved + sum(refused)` (the admission breakdown).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Sunk {
    pub seen: u32,
    pub sunk: u32,
    pub moved: u32,
    pub planted: u32,
    pub refused: HashMap<&'static str, u32>,
}

/// One candidate's outcome over the rounds (a move outranks a later 'already there').
#[derive(Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Refused(&'static str),
    Moved,
    Sunk,
}

fn note(outcomes: &mut HashMap<u32, Outcome>, i: u32, o: Outcome) {
    let rank = |o: &Outcome| match o {
        Outcome::Refused(_) => 0,
        Outcome::Moved => 1,
        Outcome::Sunk => 2,
    };
    match outcomes.get(&i) {
        Some(old) if rank(old) > rank(&o) => {}
        _ => {
            outcomes.insert(i, o);
        }
    }
}

// dx.op codes: derivatives (their result depends on the quad's other lanes running them)
const DERIV_FIRST: i64 = 83;
const DERIV_LAST: i64 = 86;

/// A bit set over instruction ids.
#[derive(Clone)]
struct Bits(Vec<u64>);

impl Bits {
    fn new(n: usize) -> Self {
        Self(vec![0; n.div_ceil(64)])
    }
    fn has(&self, i: u32) -> bool {
        self.0[i as usize / 64] >> (i % 64) & 1 != 0
    }
    fn set(&mut self, i: u32) {
        self.0[i as usize / 64] |= 1 << (i % 64);
    }
    fn clear(&mut self, i: u32) {
        self.0[i as usize / 64] &= !(1 << (i % 64));
    }
    /// self |= other; whether anything changed.
    fn or(&mut self, other: &Bits) -> bool {
        let mut changed = false;
        for (a, b) in self.0.iter_mut().zip(&other.0) {
            let new = *a | *b;
            changed |= new != *a;
            *a = new;
        }
        changed
    }
}

/// Where a value is read: (block, position in its body; `body.len()` = the terminator or the
/// end of a block a phi reads from).
type At = (usize, usize);

impl Module {
    /// Whether instruction `i` is a candidate of `forms`: Some(true) a read, Some(false) pure.
    fn sink_kind(&self, effects: &[Effect], i: u32, forms: u32) -> Option<bool> {
        match self.class(effects, i) {
            Effect::Pure => {
                if matches!(self.insts[i as usize].op, Op::Phi(_)) {
                    return None;
                }
                if matches!(self.lat_dx(i), Some(DERIV_FIRST..=DERIV_LAST)) {
                    return None;
                }
                (forms & (SINK_PURE | SINK_READS) != 0).then_some(false)
            }
            Effect::Reads if forms & SINK_READS != 0 && self.lat_read(i).is_some() => Some(true),
            _ => None,
        }
    }

    /// Registers value `x` holds (a 32-bit register a word; a read: the components read).
    fn sink_width(&self, x: u32, users: &[Vec<u32>]) -> u32 {
        // a view from the heap with a constant place: the driver keeps it uniform (GUESS)
        if matches!(self.lat_dx(x), Some(super::latency::ANNOTATE_HANDLE | super::latency::HANDLE_FROM_HEAP)) {
            return 0;
        }
        match &self.types[self.insts[x as usize].ty.0 as usize] {
            TypeDef::Int(b) => b.div_ceil(32).max(1),
            TypeDef::Double => 2,
            TypeDef::Struct(..) => {
                let mut ks: Vec<u32> = users[x as usize].iter().filter_map(|&u| match self.insts[u as usize].op {
                    Op::Extract(V::Inst(a), k) if a == x => Some(k),
                    _ => None,
                }).collect();
                ks.sort_unstable();
                ks.dedup();
                (ks.len() as u32).max(1)
            }
            _ => 1,
        }
    }

    /// `LARP_SINK`: see the module notes. `plant` (tests only) makes the moved values wrong.
    pub(crate) fn sink(&mut self, forms: u32, plant: bool) -> Sunk {
        let mut done = Sunk::default();
        if forms == 0 || self.blocks.is_empty() {
            return done;
        }
        let mut planted_cmp: Vec<u32> = Vec::new();
        let mut planted_read: Vec<u32> = Vec::new();
        // each candidate counted once, by its outcome over the rounds
        let mut outcomes: HashMap<u32, Outcome> = HashMap::new();
        let mut placed: std::collections::HashSet<u32> = std::collections::HashSet::new();
        for _round in 0..3 {
            if self.sink_round(forms, &mut outcomes, &mut placed, &mut planted_cmp, &mut planted_read) == 0 {
                break;
            }
        }
        for o in outcomes.values() {
            done.seen += 1;
            match *o {
                Outcome::Sunk => done.sunk += 1,
                Outcome::Moved => done.moved += 1,
                Outcome::Refused(why) => {
                    *done.refused.entry(why).or_default() += 1;
                    if let Ok(mut all) = REFUSED.lock() {
                        *all.get_or_insert_with(HashMap::new).entry(why).or_default() += 1;
                    }
                }
            }
        }
        if plant {
            done.planted = self.sink_plant(&planted_cmp, &planted_read);
        }
        SEEN.fetch_add(u64::from(done.seen), Relaxed);
        SUNK.fetch_add(u64::from(done.sunk), Relaxed);
        MOVED.fetch_add(u64::from(done.moved), Relaxed);
        done
    }

    /// One round; returns how many it moved.
    fn sink_round(
        &mut self,
        forms: u32,
        outcomes: &mut HashMap<u32, Outcome>,
        placed: &mut std::collections::HashSet<u32>,
        planted_cmp: &mut Vec<u32>,
        planted_read: &mut Vec<u32>,
    ) -> u32 {
        let mut moved_now = 0u32;
        let effects = self.effects();
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let ni = self.insts.len();
        let mut idom = vec![usize::MAX; n];
        for (b, kids) in tree.children.iter().enumerate() {
            for &k in kids {
                idom[k] = b;
            }
        }
        let mut depth = vec![0usize; n];
        for &b in &tree.order {
            if b != 0 && idom[b] != usize::MAX {
                depth[b] = depth[idom[b]] + 1;
            }
        }
        let reached: Vec<bool> = (0..n).map(|b| b == 0 || idom[b] != usize::MAX).collect();
        // Natural loops: per block, the headers of the loops it is in.
        let mut number = vec![usize::MAX; n];
        for (k, &b) in tree.order.iter().enumerate() {
            number[b] = k;
        }
        let mut loops: Vec<Vec<usize>> = vec![Vec::new(); n];
        for &p in &tree.order {
            for &h in super::successors(self.blocks[p].term).iter() {
                if number[h] > number[p] {
                    continue;
                }
                // back edge p -> h: the blocks reaching p without passing h
                let mut body = vec![false; n];
                body[h] = true;
                let mut stack = vec![p];
                while let Some(b) = stack.pop() {
                    if body[b] {
                        continue;
                    }
                    body[b] = true;
                    stack.extend(tree.preds[b].iter().copied());
                }
                for (b, inside) in body.iter().enumerate() {
                    if *inside && !loops[b].contains(&h) {
                        loops[b].push(h);
                    }
                }
            }
        }
        let regions = self.memory_regions(&tree, &effects);
        let region_at = |m: &Module, b: usize, pos: usize| {
            m.blocks[b].body[..pos].iter().rev().find(|&&i| m.class(&effects, i) == Effect::Writes).map_or(regions[b], |&i| n + i as usize)
        };
        // Homes and readers.
        let mut home = vec![usize::MAX; ni];
        for (b, blk) in self.blocks.iter().enumerate() {
            if reached[b] {
                for &i in blk.phis.iter().chain(&blk.body) {
                    home[i as usize] = b;
                }
            }
        }
        let mut users: Vec<Vec<u32>> = vec![Vec::new(); ni];
        let mut term_users: HashMap<u32, Vec<usize>> = HashMap::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(x) = v
                        && users[x as usize].last() != Some(&i)
                    {
                        users[x as usize].push(i);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(x), ..)) = blk.term {
                term_users.entry(x).or_default().push(b);
            }
        }
        // Liveness (instruction values): live_in / live_out per block.
        let mut live_in = vec![Bits::new(ni); n];
        let mut live_out = vec![Bits::new(ni); n];
        {
            let mut used = vec![Bits::new(ni); n];
            let mut phi_out = vec![Bits::new(ni); n];
            for (b, blk) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &i in &blk.body {
                    for_each_operand(&self.insts[i as usize].op, |v| {
                        if let V::Inst(x) = v
                            && home[x as usize] != b
                        {
                            used[b].set(x);
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(x), ..)) = blk.term
                    && home[x as usize] != b
                {
                    used[b].set(x);
                }
                for &p in &blk.phis {
                    if let Op::Phi(inc) = &self.insts[p as usize].op {
                        for &(v, from) in inc {
                            if let V::Inst(x) = v
                                && from < n
                            {
                                phi_out[from].set(x);
                            }
                        }
                    }
                }
            }
            let mut changed = true;
            while changed {
                changed = false;
                for &b in tree.order.iter().rev() {
                    let mut out = phi_out[b].clone();
                    for &s in super::successors(self.blocks[b].term).iter() {
                        let mut through = live_in[s].clone();
                        for &p in &self.blocks[s].phis {
                            through.clear(p);
                        }
                        out.or(&through);
                    }
                    let mut inn = out.clone();
                    for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                        inn.clear(i);
                    }
                    inn.or(&used[b]);
                    changed |= live_out[b].or(&out);
                    changed |= live_in[b].or(&inn);
                }
            }
        }
        // Bottom-up: readers are placed before what they read is considered.
        let order: Vec<u32> = tree.order.iter().flat_map(|&b| self.blocks[b].body.clone()).collect();
        for &i in order.iter().rev() {
            let h = home[i as usize];
            let Some(is_read) = self.sink_kind(&effects, i, forms) else { continue };
            // where it is read now
            let mut at: Vec<At> = Vec::new();
            for &u in &users[i as usize] {
                let ub = home[u as usize];
                if ub == usize::MAX {
                    continue;
                }
                if let Op::Phi(inc) = &self.insts[u as usize].op {
                    for &(v, from) in inc {
                        if v == V::Inst(i) && from < n && reached[from] {
                            at.push((from, self.blocks[from].body.len()));
                        }
                    }
                } else {
                    let pos = self.blocks[ub].body.iter().position(|&x| x == u).unwrap_or(self.blocks[ub].body.len());
                    at.push((ub, pos));
                }
            }
            for &b in term_users.get(&i).into_iter().flatten() {
                at.push((b, self.blocks[b].body.len()));
            }
            if at.is_empty() {
                continue; // unread: the dead pass's, not a candidate
            }
            if is_read {
                let (view, sampler) = self.lat_read(i).expect("a read");
                if !self.lat_heap_view(view, false) || sampler.is_some_and(|s| !self.lat_heap_view(s, true)) {
                    note(outcomes, i, Outcome::Refused("a read not through a read-only heap view"));
                    continue;
                }
            }
            // the reads' nearest common dominator
            let mut t = at[0].0;
            for &(b, _) in &at[1..] {
                let mut b = b;
                while t != b {
                    if depth[t] >= depth[b] {
                        t = idom[t];
                    } else {
                        b = idom[b];
                    }
                }
            }
            // out of loops the home is not in
            let mut walked = false;
            while t != h && !loops[t].iter().all(|l| loops[h].contains(l)) {
                t = idom[t];
                walked = true;
            }
            let pos_i = self.blocks[h].body.iter().position(|&x| x == i).expect("in its block");
            let pos_t = if walked { self.blocks[t].body.len() } else { at.iter().filter(|a| a.0 == t).map(|a| a.1).min().unwrap_or(self.blocks[t].body.len()) };
            // nothing between it and its first read but values this pass already placed there
            // (siblings read by the same instruction: moving it again only swaps them)
            if t == h && self.blocks[h].body[pos_i + 1..pos_t.max(pos_i + 1)].iter().all(|x| placed.contains(x)) {
                note(outcomes, i, Outcome::Refused(if walked { "only a deeper loop reads it" } else { "already next to its first read" }));
                continue;
            }
            if is_read && region_at(self, h, pos_i) != region_at(self, t, pos_t) {
                note(outcomes, i, Outcome::Refused("a write between"));
                continue;
            }
            // registers: what grows against what is freed
            let freed = self.sink_width(i, &users);
            let mut cost = 0u32;
            let mut operands = Vec::new();
            for_each_operand(&self.insts[i as usize].op, |v| operands.push(v));
            for v in operands {
                let V::Inst(o) = v else { continue };
                if home[o as usize] == usize::MAX {
                    continue;
                }
                let live_there = if t == h {
                    live_out[h].has(o)
                        || users[o as usize].iter().any(|&u| u != i && home[u as usize] == h && self.blocks[h].body.iter().position(|&x| x == u).is_some_and(|p| p >= pos_t))
                        || term_users.get(&o).is_some_and(|bs| bs.contains(&h))
                } else {
                    live_in[t].has(o)
                };
                if !live_there {
                    cost += self.sink_width(o, &users);
                }
            }
            if cost > freed {
                note(outcomes, i, Outcome::Refused("its operands would hold more registers than it frees"));
                continue;
            }
            // move it
            self.blocks[h].body.remove(pos_i);
            let pos = if t == h && pos_t > pos_i { pos_t - 1 } else { pos_t };
            self.blocks[t].body.insert(pos, i);
            home[i as usize] = t;
            placed.insert(i);
            moved_now += 1;
            if t == h {
                note(outcomes, i, Outcome::Moved);
            } else {
                note(outcomes, i, Outcome::Sunk);
                // its operands are read in `t` now (live there for later decisions)
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(o) = v
                        && home[o as usize] != t
                    {
                        live_in[t].set(o);
                    }
                });
            }
            if is_read {
                if !planted_read.contains(&i) {
                    planted_read.push(i);
                }
            } else if matches!(self.insts[i as usize].op, Op::Cmp(..)) && !planted_cmp.contains(&i) {
                planted_cmp.push(i);
            }
        }
        moved_now
    }

    /// The plant (tests only): moved compares read only as the condition of selects of float
    /// data take the opposite predicate; moved reads' float-data components are swapped.
    fn sink_plant(&mut self, cmps: &[u32], reads: &[u32]) -> u32 {
        let mut planted = 0;
        let n = self.insts.len();
        let branched: Vec<V> = self.blocks.iter().filter_map(|b| match b.term {
            Some(Term::CondBr(c, ..)) => Some(c),
            _ => None,
        }).collect();
        for &c in cmps {
            let me = V::Inst(c);
            if branched.contains(&me) {
                continue;
            }
            let mut ok = false;
            let mut all_data = true;
            for w in 0..n {
                let mut uses = false;
                for_each_operand(&self.insts[w].op, |x| uses |= x == me);
                if !uses {
                    continue;
                }
                ok = true;
                match self.insts[w].op {
                    Op::Select(cond, a, b) if cond == me && a != me && b != me => all_data &= self.lat_float_data(w as u32, 0),
                    _ => all_data = false,
                }
            }
            if ok && all_data
                && let Op::Cmp(p, a, b) = self.insts[c as usize].op
            {
                self.insts[c as usize].op = Op::Cmp(super::opt::opposite(p), a, b);
                planted += 1;
            }
        }
        for &r in reads {
            for u in 0..n {
                if let Op::Extract(V::Inst(x), k) = self.insts[u].op
                    && x == r
                    && k < 4
                    && self.lat_float_data(u as u32, 0)
                {
                    self.insts[u].op = Op::Extract(V::Inst(x), k ^ 1);
                    planted += 1;
                }
            }
        }
        planted
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Attr, Bin, Cast, Module, Term, pred};
    use super::*;

    fn total(s: &Sunk) -> u32 {
        s.sunk + s.moved + s.refused.values().sum::<u32>()
    }

    /// entry: a = x + 1; c = (af == 0); br cond far / other. far: select(c, ..) reads both.
    /// `a`, `af`, `c` are read only in `far`: they move there.
    fn diamond() -> (Module, usize, usize) {
        let mut m = Module::default();
        let f = m.float();
        let e = m.new_block();
        let far = m.new_block();
        let other = m.new_block();
        let join = m.new_block();
        let k5 = m.i32(5);
        let x = m.bin(e, Bin::Add, k5, k5); // an instruction made in the entry
        let go = m.cmp(e, pred::SLT, x, k5);
        let a = m.bin(e, Bin::Add, x, k5);
        let af = m.cast(e, Cast::Bitcast, a, f);
        let z = m.f32(0);
        let c = m.cmp(e, pred::OEQ, af, z);
        m.terminate(e, Term::CondBr(go, far, other));
        let one = m.f32(0x3f80_0000);
        let s = m.select(far, c, one, af);
        let _t = m.bin(far, Bin::Add, s, one);
        m.terminate(far, Term::Br(join));
        m.terminate(other, Term::Br(join));
        m.terminate(join, Term::Ret);
        (m, e, far)
    }

    #[test]
    fn off_changes_nothing() {
        let (mut m, ..) = diamond();
        let before = m.write();
        assert_eq!(m.sink(0, false), Sunk::default());
        assert_eq!(m.write(), before);
    }

    #[test]
    fn values_read_only_behind_a_branch_move_there() {
        let (mut m, e, far) = diamond();
        let r = m.sink(SINK_PURE, false);
        assert_eq!(r.seen, total(&r), "admission breakdown: {r:?}");
        assert!(r.sunk >= 3, "a, af and c move into far: {r:?}");
        // the entry keeps only x and the branch compare
        assert_eq!(m.blocks[e].body.len(), 2, "{:?}", m.blocks[e].body);
        // every value in far is made before it is read
        let body = m.blocks[far].body.clone();
        for (k, &u) in body.iter().enumerate() {
            for_each_operand(&m.insts[u as usize].op, |v| {
                if let V::Inst(x) = v
                    && let Some(p) = body.iter().position(|&y| y == x)
                {
                    assert!(p < k, "{x} read before it is made");
                }
            });
        }
    }

    /// Must refuse: a value read in a loop the original block is not in stays outside it.
    #[test]
    fn a_value_read_only_in_a_loop_stays_out_of_it() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let e = m.new_block();
        let lp = m.new_block();
        let exit = m.new_block();
        let k5 = m.i32(5);
        let one = m.i32(1);
        let x = m.bin(e, Bin::Add, k5, k5);
        let a = m.bin(e, Bin::Mul, x, x);
        m.terminate(e, Term::Br(lp));
        let i = m.phi(lp, i32t);
        let i2 = m.bin(lp, Bin::Add, i, a);
        let go = m.cmp(lp, pred::SLT, i2, k5);
        m.set_phi(i, vec![(one, e), (i2, lp)]);
        m.terminate(lp, Term::CondBr(go, lp, exit));
        m.terminate(exit, Term::Ret);
        let r = m.sink(SINK_PURE, false);
        assert_eq!(r.seen, total(&r), "{r:?}");
        assert!(m.blocks[e].body.contains(&match a { V::Inst(a) => a, _ => panic!() }), "a moved into the loop");
        assert!(r.refused.contains_key("only a deeper loop reads it") || r.refused.contains_key("already next to its first read"), "{r:?}");
    }

    /// Must refuse: moving would make two operands live across the branch to free one value.
    #[test]
    fn a_move_that_holds_more_registers_is_refused() {
        let mut m = Module::default();
        let e = m.new_block();
        let far = m.new_block();
        let other = m.new_block();
        let k5 = m.i32(5);
        let p = m.bin(e, Bin::Add, k5, k5);
        let q = m.bin(e, Bin::Mul, k5, k5);
        let go = m.cmp(e, pred::SLT, p, q);
        let s = m.bin(e, Bin::Add, p, q); // read only in far, its two operands nowhere else after
        m.terminate(e, Term::CondBr(go, far, other));
        let _u = m.bin(far, Bin::Add, s, k5);
        m.terminate(far, Term::Ret);
        m.terminate(other, Term::Ret);
        let r = m.sink(SINK_PURE, false);
        assert_eq!(r.seen, total(&r), "{r:?}");
        // `s` (and the branch compare, which would drag p and q below s) stay
        assert!(r.refused.get("its operands would hold more registers than it frees").is_some_and(|&k| k >= 1), "{r:?}");
        let V::Inst(s) = s else { panic!() };
        assert!(m.blocks[e].body.contains(&s));
    }

    /// A read of a read-only heap view moves to its reader past no write; a write between
    /// refuses it (must fail).
    fn read_module(store_between: bool) -> (Module, u32, usize) {
        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f = m.float();
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f, f, f, f, i32t]);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let _main = m.function("main", main_ty, None, true);
        let f_heap_ty = m.func_ty(handle_ty, vec![i32t, i32t, i1t, i1t]);
        m.ptr(f_heap_ty);
        let f_heap = m.function("dx.op.createHandleFromHeap", f_heap_ty, Some(Attr::ReadNone), false);
        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);
        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.f32", f_load_ty, Some(Attr::ReadOnly), false);
        let f_store_ty = m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, f, f, f, f, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store = m.function("dx.op.rawBufferStore.f32", f_store_ty, Some(Attr::NoUnwind), false);
        let e = m.new_block();
        let far = m.new_block();
        let other = m.new_block();
        let srv_props = {
            let k = m.i32(11);
            let z = m.i32(0);
            m.aggregate(props_ty, &[k, z])
        };
        let uav_props = {
            let k = m.i32(11 | super::super::latency::PROPS_UAV as u32);
            let z = m.i32(0);
            m.aggregate(props_ty, &[k, z])
        };
        let no = m.bool(false);
        let op_heap = m.i32(super::super::latency::HANDLE_FROM_HEAP as u32);
        let op_ann = m.i32(super::super::latency::ANNOTATE_HANDLE as u32);
        let s1 = m.i32(1);
        let raw = m.call(e, f_heap, vec![op_heap, s1, no, no]);
        let srv = m.call(e, f_ann, vec![op_ann, raw, srv_props]);
        let s3 = m.i32(3);
        let raw_u = m.call(e, f_heap, vec![op_heap, s3, no, no]);
        let uav = m.call(e, f_ann, vec![op_ann, raw_u, uav_props]);
        let op_load = m.i32(139);
        let undef = m.undef(i32t);
        let mask = m.i8(15);
        let align = m.i32(4);
        let zero = m.i32(0);
        let k5 = m.i32(5);
        let x = m.bin(e, Bin::Add, k5, k5);
        let r = m.call(e, f_load, vec![op_load, srv, x, undef, mask, align]);
        let one = m.f32(0x3f80_0000);
        if store_between {
            let op_store = m.i32(140);
            m.call(e, f_store, vec![op_store, uav, zero, undef, one, one, one, one, mask, align]);
        }
        let go = m.cmp(e, pred::SLT, x, k5);
        m.terminate(e, Term::CondBr(go, far, other));
        let c0 = m.extract(far, r, 0);
        let c1 = m.extract(far, r, 1);
        let sum = m.bin(far, Bin::Add, c0, c1);
        let op_store = m.i32(140);
        m.call(far, f_store, vec![op_store, uav, zero, undef, sum, sum, sum, sum, mask, align]);
        m.terminate(far, Term::Ret);
        m.terminate(other, Term::Ret);
        let V::Inst(r) = r else { panic!() };
        (m, r, far)
    }

    #[test]
    fn a_read_moves_to_where_it_is_used() {
        let (mut m, r, far) = read_module(false);
        let s = m.sink(SINK_READS, false);
        assert_eq!(s.seen, total(&s), "{s:?}");
        assert!(m.blocks[far].body.contains(&r), "the read did not move: {s:?}");
        // pure only: the read stays
        let (mut m, r, far) = read_module(false);
        m.sink(SINK_PURE, false);
        assert!(!m.blocks[far].body.contains(&r));
    }

    #[test]
    fn a_read_is_not_moved_over_a_write() {
        let (mut m, r, far) = read_module(true);
        let s = m.sink(SINK_READS, false);
        assert!(!m.blocks[far].body.contains(&r), "moved over a store: {s:?}");
        assert_eq!(s.refused.get("a write between"), Some(&1), "{s:?}");
    }

    #[test]
    fn the_plant_swaps_a_moved_reads_components() {
        let (mut m, r, far) = read_module(false);
        let s = m.sink(SINK_READS, true);
        assert!(s.planted >= 2, "{s:?}");
        let ks: Vec<u32> = m.blocks[far].body.iter().filter_map(|&u| match m.insts[u as usize].op {
            Op::Extract(V::Inst(x), k) if x == r => Some(k),
            _ => None,
        }).collect();
        assert_eq!(ks, vec![1, 0]);
    }
}
