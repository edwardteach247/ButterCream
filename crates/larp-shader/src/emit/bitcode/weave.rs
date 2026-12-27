//! Several lanes in one thread: a mesh program whose threads each make one vertex and one
//! primitive, rewritten for a group of fewer threads that each make several, their work
//! interleaved.
//!
//! An NVIDIA card runs a mesh group 32 lanes at a time: a group of 128 threads is up to four
//! rounds of the whole program, one after the other, and each round waits for its own memory
//! reads while the room its outputs take stays reserved. With four of those lanes in one thread
//! the four rounds' reads go out together, and what every lane computes alike is computed once.
//!
//! Copy `k` of thread `t` is the lane `t + k * threads` of the program as it came, so the copies
//! `k` of a host wave are one host wave of the program as it came, and a read of the first lane
//! is made for each copy among the lanes it was made among.
//!
//! How the program is remade:
//! - A value every lane computes alike is computed once; any other once for each copy, one after
//!   the other, which is what interleaves them.
//! - A branch on a value every lane holds alike stays. Behind a branch the lanes take apart, up to
//!   where they all meet again, both ways are run in turn, each when some copy takes it; what is
//!   joined behind them is picked for each copy by the way it took. A loop the copies leave at
//!   different rounds goes on until the last has left, and keeps what each left with.
//! - An output is written under its copy's condition. So is a read of a first lane.
//! - A copy that is not there computes numbers nobody reads. Where such a number would name a view
//!   of the heap, or a place in memory no view bounds, it takes one of a copy that is there.
//!
//! Only for programs that do nothing but compute, read and write their outputs; anything else is
//! refused with its reason, and the module left as it came.

use std::collections::HashMap;

use super::opt::{Effect, effect};
use super::{
    Bin, Block, Const, Inst, Module, Op, Term, Ty, V, for_each_operand, map_operands, successors,
};

fn operands(op: &Op) -> Vec<V> {
    let mut out = Vec::new();
    for_each_operand(op, |v| out.push(v));
    out
}

/// Immediate dominators of the graph `succ` from `root` (Cooper, Harvey and Kennedy;
/// `usize::MAX` for nodes not reached). Local copy keeps `pairs.rs` untouched.
fn idoms(succ: &[Vec<usize>], root: usize) -> Vec<usize> {
    let n = succ.len();
    let mut seen = vec![false; n];
    let mut post = Vec::new();
    let mut stack = vec![(root, 0usize)];
    seen[root] = true;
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
    post.reverse();
    let rpo = post;
    let mut order = vec![usize::MAX; n];
    for (i, &b) in rpo.iter().enumerate() {
        order[b] = i;
    }
    let mut preds = vec![Vec::new(); n];
    for &b in &rpo {
        for &s in &succ[b] {
            preds[s].push(b);
        }
    }
    let mut idom = vec![usize::MAX; n];
    idom[root] = root;
    let intersect = |idom: &[usize], mut a: usize, mut b: usize| {
        while a != b {
            while order[a] > order[b] {
                a = idom[a];
            }
            while order[b] > order[a] {
                b = idom[b];
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &rpo[1..] {
            let mut new = None;
            for &p in &preds[b] {
                if idom[p] != usize::MAX {
                    new = Some(match new {
                        None => p,
                        Some(d) => intersect(&idom, d, p),
                    });
                }
            }
            if let Some(d) = new
                && d != idom[b]
            {
                idom[b] = d;
                changed = true;
            }
        }
    }
    idom
}

type Why = &'static str;

/// The most lanes one thread takes.
const MOST: usize = 4;

/// A value in each copy (the places past the copies there are repeat the first).
type Vals = [V; MOST];

// `dx.op` codes.
const LANE: i64 = 111;
const ANY_LANE: i64 = 113;
const EVERY_LANE: i64 = 114;
const LANE_AT: i64 = 117;
const HANDLE: i64 = 57;
const CONSTANTS: i64 = 59;
const TYPED_LOAD: i64 = 68;
const GROUP_THREAD: i64 = 96;
const FIRST_LANE: i64 = 118;
const RAW_LOAD: i64 = 139;
const COUNTS: i64 = 168;
const INDICES: i64 = 169;
const VERTEX_OUTPUT: i64 = 171;
const PRIMITIVE_OUTPUT: i64 = 172;
const ANNOTATE: i64 = 216;
const FROM_BINDING: i64 = 217;
const FROM_HEAP: i64 = 218;

const IRREDUCIBLE: Why = "weave: a loop entered in its middle";
const LATCHES: Why = "weave: a loop of several latches";
const NOT_KNOWN: Why = "weave: an operation the rewrite does not know";
const MEMORY: Why = "weave: a write to memory";
const COUNT_CALL: Why = "weave: output counts not set where every lane is";
const PARTED: Why = "weave: a value taken for every lane's that is not";
const UNMADE: Why = "weave: a value read before it is made";
const MALFORMED: Why = "weave: a join without one of its ways";
const OVERLAP: Why = "weave: regions that overlap";
const THREADS: Why = "weave: a group that does not divide";

/// Behind a branch: at most this many instructions without memory reads are run for every copy
/// rather than branched around.
const FLAT: usize = 10;

struct Loop {
    header: usize,
    latch: usize,
    blocks: Vec<bool>,
    parent: Option<usize>,
    /// Where its blocks go outside it (the number past the last block: the end).
    leaves: Vec<usize>,
}

/// The module as it came. Block numbers go to `n`; `n` is the end behind every return.
struct Shape {
    n: usize,
    rpo: Vec<usize>,
    preds: Vec<Vec<usize>>,
    idom: Vec<usize>,
    /// The dominator tree, each block's children in `order`.
    children: Vec<Vec<usize>>,
    /// Each block's ways on, with a way back to a loop's header leading to where that loop is
    /// left instead.
    next: Vec<Vec<usize>>,
    /// Each block's place in an order of that graph: after every block that leads to it.
    order: Vec<usize>,
    /// Immediate post-dominators of that graph.
    met: Vec<usize>,
    loops: Vec<Loop>,
    /// Each block's innermost loop.
    inner: Vec<Option<usize>>,
}

impl Shape {
    fn dominates(&self, a: usize, mut b: usize) -> bool {
        loop {
            if a == b {
                return true;
            }
            if b == 0 || b >= self.n || self.idom[b] == usize::MAX {
                return false;
            }
            b = self.idom[b];
        }
    }

    /// Whether every lane that runs `above` comes to `b`.
    fn always(&self, above: usize, b: usize) -> bool {
        let mut x = above;
        while x != self.n {
            if x == b {
                return true;
            }
            x = self.met[x];
        }
        false
    }

    /// The blocks lanes that part at the end of `b` run before they all meet, and the block
    /// they meet in.
    fn until_met(&self, b: usize) -> Vec<bool> {
        let mut seen = vec![false; self.n + 1];
        let mut todo = self.next[b].clone();
        while let Some(x) = todo.pop() {
            if !std::mem::replace(&mut seen[x], true) && x != self.met[b] && x != self.n {
                todo.extend(&self.next[x]);
            }
        }
        seen
    }

    fn common(&self, a: usize, b: usize) -> usize {
        let mut x = a;
        while !self.dominates(x, b) {
            x = self.idom[x];
        }
        x
    }

    fn header(&self, b: usize) -> Option<usize> {
        self.loops.iter().position(|l| l.header == b)
    }

    /// Whether loop `a` is loop `b` or inside it.
    fn within(&self, a: usize, b: usize) -> bool {
        self.loops[b].blocks[self.loops[a].header]
    }
}

/// What differs between the lanes.
struct Vary {
    /// Per instruction: its value, among the lanes that run it in one round.
    value: Vec<bool>,
    /// Per block: the way its branch takes.
    branch: Vec<bool>,
    /// Per loop: the round it is left in.
    apart: Vec<bool>,
}

/// Blocks run with their branches made straight: `head`, everything between it and `join`.
struct Unit {
    head: usize,
    join: usize,
    inside: Vec<bool>,
}

/// Which copies are at a place, and whether any is.
#[derive(Clone, Copy)]
struct Mask {
    v: Vals,
    any: V,
}

/// Something written in one place and read in a later one, wherever the branches between them go.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Slot {
    /// A join's value in a copy (the join's instruction).
    Join(u32, u8),
    /// Whether a copy comes to a block, and whether any does.
    Comes(usize, u8),
    Any(usize),
    /// The same three for the ways back to a loop's header.
    Next(u32, u8),
    Stays(usize, u8),
    Again(usize),
    /// A value made in a loop and read after it.
    Out(u32, u8),
}

/// How a new block is reached.
#[derive(Debug, Clone, Copy)]
enum From {
    /// The start of a unit: nothing was written before it.
    Start,
    One(usize),
    /// From `yes` where `cond` holds, else from `no`; values below `mark` were made before the
    /// two ways parted.
    Two { cond: V, yes: usize, no: usize, mark: u32 },
    /// The header of loop `l`.
    Round { l: usize, pre: usize, latch: Option<usize> },
}

/// A value read after a loop it is made in.
struct Away {
    /// The innermost loop that holds it and every place that reads it so.
    owner: Option<usize>,
    /// Whether the copies leave one of those loops at different rounds.
    apart: bool,
    /// Whether it can differ between the copies there.
    wide: bool,
    /// Whether it is read outside the unit it is made in.
    outside: bool,
}

struct Round {
    l: usize,
    /// Blocks to go on with once the loop is left.
    later: Vec<usize>,
}

struct Weave<'m> {
    m: &'m mut Module,
    n: usize,
    /// Lanes between a copy and the next.
    step: u32,
    s: Shape,
    v: Vary,
    /// Per instruction: its block (what is taken out of a call's result: the call's).
    home: Vec<usize>,
    old: Vec<Block>,
    units: Vec<Unit>,
    unit: usize,
    /// Per loop: whether it lies in a unit.
    woven: Vec<bool>,
    extracts: HashMap<u32, Vec<u32>>,
    outs: HashMap<u32, Away>,
    map: HashMap<u32, Vals>,
    now: HashMap<(Slot, usize), V>,
    from: HashMap<usize, From>,
    open: HashMap<usize, Vec<(Slot, V)>>,
    handles: HashMap<(usize, u32), Vals>,
    rounds: Vec<Round>,
    /// Joins outside the units, whose ways are named once every block is made:
    /// (new, as it came, copy, block).
    later: Vec<(V, u32, usize, usize)>,
    /// Per unit: its last block, and the values of the joins it ends in.
    ends: Vec<(usize, HashMap<u32, Vals>)>,
    cur: usize,
}

impl Module {
    /// Rewrites the mesh module for `threads / n` threads of `n` lanes each.
    pub(crate) fn weave(&mut self, n: usize, threads: u32) -> Result<(), Why> {
        // NVIDIA-only target gate (`42-yotikz` `1f1711e`, GPL-3.0-or-later).
        if !crate::emit::lower::host_nvidia() {
            return Err("weave: NVIDIA-only");
        }
        if !(2..=MOST).contains(&n) || threads % n as u32 != 0 {
            return Err(THREADS);
        }
        self.single_latches(true);
        let (blocks, insts) = (self.blocks.clone(), self.insts.len());
        let done = self.weave_in(n, threads / n as u32);
        if done.is_err() {
            self.blocks = blocks;
            self.insts.truncate(insts);
        }
        done
    }

    fn weave_in(&mut self, n: usize, step: u32) -> Result<(), Why> {
        let s = self.shape()?;
        let mut home = vec![usize::MAX; self.insts.len()];
        let mut extracts: HashMap<u32, Vec<u32>> = HashMap::new();
        for &b in &s.rpo {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                home[i as usize] = b;
                if let Op::Extract(V::Inst(a), _) = self.insts[i as usize].op {
                    home[i as usize] = home[a as usize];
                    extracts.entry(a).or_default().push(i);
                }
            }
        }
        let v = self.vary(&s, &home, false);
        let units = self.units(&s, &v)?;
        let woven = (0..s.loops.len())
            .map(|l| units.iter().any(|u| u.inside[s.loops[l].header] && u.inside[s.loops[l].latch]))
            .collect();
        let old = self.blocks.clone();
        for &b in &s.rpo {
            self.blocks[b] = Block::default();
        }
        let mut w = Weave {
            m: self,
            n,
            step,
            s,
            v,
            home,
            old,
            units,
            unit: 0,
            woven,
            extracts,
            outs: HashMap::new(),
            map: HashMap::new(),
            now: HashMap::new(),
            from: HashMap::new(),
            open: HashMap::new(),
            handles: HashMap::new(),
            rounds: Vec::new(),
            later: Vec::new(),
            ends: Vec::new(),
            cur: 0,
        };
        w.away();
        w.program()?;
        self.well_formed()?;
        self.woven = true;
        self.tell_views_apart()
    }

    /// Whether `v` is an undefined value.
    fn unknown(&self, v: V) -> bool {
        matches!(v, V::Const(c) if matches!(self.consts[c as usize].1, Const::Undef))
    }

    /// Has every view of the heap whose number the lanes of a host wave may hold apart say so: a
    /// program as it came takes one view for the whole wave behind a read of the first lane, but
    /// with several lanes in a thread a thread where a copy is not there names the view of another
    /// ([`Weave::safe`]), and a card told that all threads name one view may then read through any
    /// of them.
    fn tell_views_apart(&mut self) -> Result<(), Why> {
        let views = self.untold_views()?;
        let yes = self.bool(true);
        for &i in &views {
            if let Op::Call(_, args) = &mut self.insts[i as usize].op {
                args[3] = yes;
            }
        }
        Ok(())
    }

    /// The views of the heap said to be one for the whole host wave whose number its lanes may
    /// hold apart.
    fn untold_views(&self) -> Result<Vec<u32>, Why> {
        let s = self.shape()?;
        let mut home = vec![usize::MAX; self.insts.len()];
        for &b in &s.rpo {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                home[i as usize] = b;
            }
        }
        let v = self.vary(&s, &home, true);
        let mut views = Vec::new();
        for &b in &s.rpo {
            for &i in &self.blocks[b].body {
                if self.dx_code(i) == Some(FROM_HEAP)
                    && let Op::Call(_, args) = &self.insts[i as usize].op
                    && self.int_value(args[3]) == Some(0)
                    && differs(&s, &v, &home, args[1], b)
                {
                    views.push(i);
                }
            }
        }
        Ok(views)
    }

    fn shape(&self) -> Result<Shape, Why> {
        let n = self.blocks.len();
        let (rpo, preds, idom) = self.analyze();
        let mut s = Shape {
            n,
            rpo,
            preds: preds
                .into_iter()
                .map(|mut p| {
                    p.sort_unstable();
                    p.dedup();
                    p
                })
                .collect(),
            idom,
            children: vec![Vec::new(); n],
            next: vec![Vec::new(); n + 1],
            order: vec![usize::MAX; n + 1],
            met: vec![usize::MAX; n + 1],
            loops: Vec::new(),
            inner: vec![None; n],
        };
        let mut at = vec![usize::MAX; n];
        for (k, &b) in s.rpo.iter().enumerate() {
            at[b] = k;
        }
        for &h in &s.rpo {
            let back: Vec<usize> = s.preds[h].iter().copied().filter(|&u| s.dominates(h, u)).collect();
            if s.preds[h].iter().any(|&u| at[u] >= at[h] && !s.dominates(h, u)) {
                return Err(IRREDUCIBLE);
            }
            let latch = match back[..] {
                [] => continue,
                [u] => u,
                _ => return Err(LATCHES),
            };
            let mut blocks = vec![false; n];
            blocks[h] = true;
            let mut todo = vec![latch];
            while let Some(x) = todo.pop() {
                if !std::mem::replace(&mut blocks[x], true) {
                    todo.extend(&s.preds[x]);
                }
            }
            let mut leaves = Vec::new();
            for &b in s.rpo.iter().filter(|&&b| blocks[b]) {
                let to = successors(self.blocks[b].term);
                if to.is_empty() && !leaves.contains(&n) {
                    leaves.push(n);
                }
                for &t in to.iter() {
                    if !blocks[t] && !leaves.contains(&t) {
                        leaves.push(t);
                    }
                }
            }
            let parent = (0..s.loops.len()).rev().find(|&l| s.loops[l].blocks[h]);
            s.loops.push(Loop { header: h, latch, blocks, parent, leaves });
        }
        for (l, lp) in s.loops.iter().enumerate() {
            for b in (0..n).filter(|&b| lp.blocks[b]) {
                s.inner[b] = Some(l);
            }
        }
        for &b in &s.rpo {
            let mut out: Vec<usize> = Vec::new();
            let mut todo: Vec<usize> = successors(self.blocks[b].term).to_vec();
            if todo.is_empty() {
                todo.push(n);
            }
            let mut left: Vec<usize> = Vec::new();
            while let Some(x) = todo.pop() {
                if x == n || !s.dominates(x, b) {
                    if !out.contains(&x) {
                        out.push(x);
                    }
                    continue;
                }
                if left.contains(&x) {
                    continue;
                }
                left.push(x);
                let l = s.header(x).ok_or(IRREDUCIBLE)?;
                if s.loops[l].leaves.is_empty() {
                    todo.push(n);
                }
                todo.extend(&s.loops[l].leaves);
            }
            s.next[b] = out;
        }
        // the order, and where ways meet, of the graph without ways back
        let (mut post, mut seen, mut stack) = (Vec::new(), vec![false; n + 1], vec![(0usize, 0usize)]);
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match s.next[b].get(k) {
                Some(&t) if !seen[t] => {
                    seen[t] = true;
                    stack.push((t, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        for (k, &b) in post.iter().rev().enumerate() {
            s.order[b] = k;
        }
        let mut back = vec![Vec::new(); n + 1];
        for b in 0..n {
            for &t in &s.next[b] {
                if s.order[t] <= s.order[b] {
                    return Err(IRREDUCIBLE);
                }
                back[t].push(b);
            }
        }
        s.met = idoms(&back, n);
        let mut by_order: Vec<usize> = s.rpo.clone();
        by_order.sort_by_key(|&b| s.order[b]);
        for b in by_order {
            if b != 0 {
                s.children[s.idom[b]].push(b);
            }
        }
        Ok(s)
    }

    /// Which values and branches the lanes of a group hold apart; `wave`: those the lanes of one
    /// host wave do, which all get the same from a read of a lane.
    fn vary(&self, s: &Shape, home: &[usize], wave: bool) -> Vary {
        let mut v = Vary {
            value: vec![false; self.insts.len()],
            branch: vec![false; s.n],
            apart: vec![false; s.loops.len()],
        };
        loop {
            let mut changed = false;
            let parted: Vec<(usize, Vec<bool>)> =
                (0..s.n).filter(|&b| v.branch[b]).map(|b| (b, s.until_met(b))).collect();
            // whether lanes meet in `j` that came different ways
            let splits = |j: usize| {
                s.preds[j].iter().filter(|&&p| !s.dominates(j, p)).count() > 1
                    && parted.iter().any(|(h, seen)| seen[j] && s.dominates(s.idom[j], *h))
            };
            for &b in &s.rpo {
                let block = &self.blocks[b];
                for (k, &i) in block.phis.iter().chain(&block.body).enumerate() {
                    if v.value[i as usize] {
                        continue;
                    }
                    let differs = |x: V| differs(s, &v, home, x, b);
                    let op = &self.insts[i as usize].op;
                    let one = match op {
                        Op::Phi(inc) if k < block.phis.len() => {
                            // (within a wave, what comes undefined from one side is read by no
                            // lane that came from there)
                            let mut known = inc.iter().map(|x| x.0).filter(|x| !wave || !self.unknown(*x));
                            let first = known.next();
                            let same = known.all(|x| Some(x) == first);
                            inc.iter().any(|x| differs(x.0)) || !same && splits(b)
                        }
                        _ if self.dx_code(i) == Some(GROUP_THREAD) => true,
                        _ if wave && self.dx_code(i) == Some(LANE) => true,
                        _ if wave
                            && matches!(self.dx_code(i), Some(ANY_LANE | EVERY_LANE | LANE_AT | FIRST_LANE)) =>
                        {
                            false
                        }
                        _ => operands(op).into_iter().any(differs),
                    };
                    if one {
                        v.value[i as usize] = true;
                        changed = true;
                    }
                }
                if let Some(Term::CondBr(c, t, f)) = block.term
                    && t != f
                    && !v.branch[b]
                    && differs(s, &v, home, c, b)
                {
                    v.branch[b] = true;
                    changed = true;
                }
            }
            for (l, lp) in s.loops.iter().enumerate() {
                let out = |h: usize| v.branch[h] && lp.blocks[h] && (s.met[h] >= s.n || !lp.blocks[s.met[h]]);
                if !v.apart[l] && (0..s.n).any(out) {
                    v.apart[l] = true;
                    changed = true;
                }
            }
            if !changed {
                return v;
            }
        }
    }

    fn units(&self, s: &Shape, v: &Vary) -> Result<Vec<Unit>, Why> {
        let mut units: Vec<Unit> = Vec::new();
        for &b in &s.rpo {
            if !v.branch[b] || units.iter().any(|u| u.inside[b]) {
                continue;
            }
            let mut head = b;
            let unit = loop {
                // a loop the lanes leave at different rounds is inside as a whole
                let whole = (0..s.loops.len()).find(|&l| v.apart[l] && s.loops[l].blocks[head]);
                let mut join = s.met[head];
                if let Some(l) = whole {
                    head = s.loops[l].header;
                    join = s.met[head];
                    while join != s.n && s.loops[l].blocks[join] {
                        join = s.met[join];
                    }
                }
                let mut inside = vec![false; s.n];
                let mut todo = vec![head];
                while let Some(x) = todo.pop() {
                    if x != join && !std::mem::replace(&mut inside[x], true) {
                        todo.extend(successors(self.blocks[x].term).iter());
                    }
                }
                let mut up = head;
                for x in (0..s.n).filter(|&x| inside[x] && x != head) {
                    for &p in s.preds[x].iter().filter(|&&p| !inside[p]) {
                        up = s.common(up, p);
                    }
                }
                if up == head {
                    break Unit { head, join, inside };
                }
                head = up;
            };
            units.retain(|u| !unit.inside[u.head]);
            if units.iter().any(|u| (0..s.n).any(|x| u.inside[x] && unit.inside[x])) {
                return Err(OVERLAP);
            }
            units.push(unit);
        }
        Ok(units)
    }
}

/// Whether `x`, read in block `b`, differs between the lanes: what a loop they leave at different
/// rounds made does, after it.
fn differs(s: &Shape, v: &Vary, home: &[usize], x: V, b: usize) -> bool {
    let V::Inst(i) = x else { return false };
    v.value[i as usize]
        || (0..s.loops.len()).any(|l| v.apart[l] && s.loops[l].blocks[home[i as usize]] && !s.loops[l].blocks[b])
}

impl Weave<'_> {
    // --- making instructions, with what is known about them ---

    fn push(&mut self, ty: Ty, op: Op) -> V {
        self.m.push(self.cur, ty, op)
    }

    fn truth(&self, v: V) -> Option<bool> {
        self.m.int_value(v).map(|x| x != 0)
    }

    fn undefined(&self, v: V) -> bool {
        matches!(v, V::Const(i) if self.m.consts[i as usize].1 == Const::Undef)
    }

    fn and(&mut self, a: V, b: V) -> V {
        match (self.truth(a), self.truth(b)) {
            (Some(true), _) | (_, Some(false)) => b,
            (_, Some(true)) | (Some(false), _) => a,
            _ if a == b => a,
            _ => {
                let t = self.m.int(1);
                self.push(t, Op::Bin(Bin::And, a, b))
            }
        }
    }

    fn or(&mut self, a: V, b: V) -> V {
        match (self.truth(a), self.truth(b)) {
            (Some(false), _) | (_, Some(true)) => b,
            (_, Some(false)) | (Some(true), _) => a,
            _ if a == b => a,
            _ => {
                let t = self.m.int(1);
                self.push(t, Op::Bin(Bin::Or, a, b))
            }
        }
    }

    fn not(&mut self, a: V) -> V {
        if let Some(k) = self.truth(a) {
            return self.m.bool(!k);
        }
        let (t, yes) = (self.m.int(1), self.m.bool(true));
        self.push(t, Op::Bin(Bin::Xor, a, yes))
    }

    fn pick(&mut self, c: V, t: V, f: V) -> V {
        match self.truth(c) {
            Some(true) => t,
            Some(false) => f,
            // (what is not known on one side is never looked at there)
            None if t == f || self.undefined(f) => t,
            None if self.undefined(t) => f,
            None => {
                let ty = self.m.type_of(t);
                self.push(ty, Op::Select(c, t, f))
            }
        }
    }

    /// `f` of each copy, made once for copies whose operands (`key`) are the same.
    fn each<K: PartialEq>(&mut self, key: impl Fn(usize) -> K, mut f: impl FnMut(&mut Self, usize) -> V) -> Vals {
        let mut out = [self.m.bool(false); MOST];
        for k in 0..self.n {
            let of = key(k);
            out[k] = match (0..k).find(|&j| key(j) == of) {
                Some(j) => out[j],
                None => f(self, k),
            };
        }
        for k in self.n..MOST {
            out[k] = out[0];
        }
        out
    }

    fn any(&mut self, v: Vals) -> V {
        let mut any = v[0];
        for k in 1..self.n {
            if !v[..k].contains(&v[k]) {
                any = self.or(any, v[k]);
            }
        }
        any
    }

    fn everywhere(&mut self) -> Mask {
        let yes = self.m.bool(true);
        Mask { v: [yes; MOST], any: yes }
    }

    // --- slots: written in one block, read in a later one ---

    fn owner(&self, slot: Slot) -> Option<usize> {
        // (what comes to a header comes from outside its loop)
        let outside = |b: usize| match self.s.header(b) {
            Some(l) => self.s.loops[l].parent,
            None => self.s.inner.get(b).copied().flatten(),
        };
        match slot {
            Slot::Join(p, _) => outside(self.home[p as usize]),
            Slot::Comes(b, _) | Slot::Any(b) => outside(b),
            Slot::Next(p, _) => self.s.header(self.home[p as usize]),
            Slot::Stays(b, _) | Slot::Again(b) => self.s.header(b),
            Slot::Out(i, _) => self.outs[&i].owner,
        }
    }

    fn nothing(&mut self, slot: Slot) -> V {
        match slot {
            Slot::Join(i, _) | Slot::Next(i, _) | Slot::Out(i, _) => {
                let ty = self.m.insts[i as usize].ty;
                self.m.undef(ty)
            }
            _ => self.m.bool(false),
        }
    }

    fn write(&mut self, slot: Slot, v: V) {
        self.now.insert((slot, self.cur), v);
    }

    fn read(&mut self, slot: Slot) -> V {
        self.read_at(slot, self.cur)
    }

    fn read_at(&mut self, slot: Slot, b: usize) -> V {
        if let Some(&v) = self.now.get(&(slot, b)) {
            return v;
        }
        let v = match self.from[&b] {
            From::Start => self.nothing(slot),
            From::One(p) => self.read_at(slot, p),
            From::Two { cond, yes, no, mark } => {
                let (a, c) = (self.read_at(slot, yes), self.read_at(slot, no));
                let before = |v: V| matches!(v, V::Inst(i) if i < mark);
                let was = std::mem::replace(&mut self.cur, b);
                let bits = matches!(slot, Slot::Comes(..) | Slot::Any(_) | Slot::Stays(..) | Slot::Again(_));
                let v = match (self.truth(a), self.truth(c)) {
                    _ if a == c => a,
                    (Some(true), Some(false)) if bits => cond,
                    (Some(false), Some(true)) if bits => self.not(cond),
                    (_, Some(false)) if bits && before(a) => self.and(a, cond),
                    (Some(false), _) if bits && before(c) => {
                        let other = self.not(cond);
                        self.and(c, other)
                    }
                    _ => {
                        let ty = self.m.type_of(a);
                        let p = self.m.phi(b, ty);
                        self.m.set_phi(p, vec![(a, yes), (c, no)]);
                        p
                    }
                };
                self.cur = was;
                v
            }
            From::Round { l, pre, latch } => {
                if self.owner(slot).is_some_and(|o| self.s.within(o, l)) {
                    // of one round: nothing is there yet at its start
                    self.nothing(slot)
                } else if !self.v.apart[l] {
                    // only the last round leaves, and every copy with it
                    self.read_at(slot, pre)
                } else {
                    let first = self.read_at(slot, pre);
                    let ty = self.m.type_of(first);
                    let p = self.m.phi(b, ty);
                    self.now.insert((slot, b), p);
                    match latch {
                        Some(latch) => {
                            let last = self.read_at(slot, latch);
                            self.m.set_phi(p, vec![(first, pre), (last, latch)]);
                        }
                        None => self.open.entry(b).or_default().push((slot, p)),
                    }
                    p
                }
            }
        };
        self.now.insert((slot, b), v);
        v
    }

    fn read_vals(&mut self, wide: bool, slot: impl Fn(u8) -> Slot) -> Vals {
        let mut out = [self.read(slot(0)); MOST];
        if wide {
            for k in 1..self.n {
                out[k] = self.read(slot(k as u8));
            }
        }
        out
    }

    // --- values of the program as it came ---

    fn code(&self, v: V) -> Option<i64> {
        match v {
            V::Inst(i) => self.m.dx_code(i),
            _ => None,
        }
    }

    /// Made again wherever it is used, so that no handle or address goes from block to block.
    fn remade(&self, v: V) -> bool {
        matches!(self.code(v), Some(HANDLE | ANNOTATE | FROM_BINDING | FROM_HEAP))
            || matches!(v, V::Inst(i) if matches!(self.m.insts[i as usize].op, Op::Gep(..)))
    }

    fn crosses(&self, i: u32, at: usize) -> bool {
        let d = self.home[i as usize];
        (0..self.s.loops.len()).any(|l| self.woven[l] && self.s.loops[l].blocks[d] && !self.s.loops[l].blocks[at])
    }

    /// Finds the values read after a loop of a unit they are made in.
    fn away(&mut self) {
        let mut uses: Vec<(u32, usize)> = Vec::new();
        for &b in &self.s.rpo {
            let mut read: Vec<(V, usize)> = Vec::new();
            for &p in &self.old[b].phis {
                if let Op::Phi(inc) = &self.m.insts[p as usize].op {
                    read.extend(inc.iter().copied());
                }
            }
            for &i in &self.old[b].body {
                if !self.remade(V::Inst(i)) && !matches!(self.m.insts[i as usize].op, Op::Extract(..)) {
                    read.extend(operands(&self.m.insts[i as usize].op).into_iter().map(|v| (v, b)));
                }
            }
            if let Some(Term::CondBr(c, ..)) = self.old[b].term {
                read.push((c, b));
            }
            while let Some((v, at)) = read.pop() {
                let V::Inst(i) = v else { continue };
                if self.remade(v) {
                    read.extend(operands(&self.m.insts[i as usize].op).into_iter().map(|v| (v, at)));
                } else if self.crosses(i, at) {
                    uses.push((i, at));
                }
            }
        }
        for (i, at) in uses {
            let d = self.home[i as usize];
            let left = (0..self.s.loops.len())
                .filter(|&l| self.woven[l] && self.s.loops[l].blocks[d] && !self.s.loops[l].blocks[at]);
            let apart = left.clone().any(|l| self.v.apart[l]);
            let mut owner = self.s.inner[d];
            while let Some(l) = owner
                && !self.s.loops[l].blocks[at]
            {
                owner = self.s.loops[l].parent;
            }
            let outside = !self.units.iter().any(|u| u.inside[d] && u.inside[at]);
            let wide = self.v.value[i as usize] || apart;
            let s = &self.s;
            self.outs
                .entry(i)
                .and_modify(|a| {
                    a.apart |= apart;
                    a.wide |= wide;
                    a.outside |= outside;
                    a.owner = match (a.owner, owner) {
                        (Some(x), Some(y)) => Some(if s.within(x, y) { y } else { x }),
                        _ => None,
                    };
                })
                .or_insert(Away { owner, apart, wide, outside });
        }
    }

    /// `v` in each copy, read in block `at` of the program as it came.
    fn vals(&mut self, v: V, at: usize) -> Result<Vals, Why> {
        let V::Inst(i) = v else { return Ok([v; MOST]) };
        if self.outs.contains_key(&i) && self.crosses(i, at) && self.units.get(self.unit).is_some_and(|u| u.inside[at]) {
            let wide = self.outs[&i].wide;
            return Ok(self.read_vals(wide, |k| Slot::Out(i, k)));
        }
        self.map.get(&i).copied().ok_or(UNMADE)
    }

    fn alike(&self, x: &Vals) -> bool {
        x.iter().all(|v| *v == x[0])
    }

    /// `x`, with the value of a copy that is there for every copy that is not.
    fn safe(&mut self, x: Vals, mask: &Mask) -> Vals {
        if self.alike(&x) || self.alike(&mask.v) {
            return x;
        }
        let mut there = x[self.n - 1];
        for k in (0..self.n - 1).rev() {
            there = self.pick(mask.v[k], x[k], there);
        }
        self.each(|k| (mask.v[k], x[k]), |s, k| s.pick(mask.v[k], x[k], there))
    }

    /// Instruction `i` with `args` in place of its operands, once for each copy that differs.
    fn copies(&mut self, i: u32, args: &[Vals]) -> Vals {
        let Inst { ty, op } = self.m.insts[i as usize].clone();
        self.each(
            |k| args.iter().map(|a| a[k]).collect::<Vec<V>>(),
            |s, k| {
                let mut op = op.clone();
                let mut a = args.iter();
                map_operands(&mut op, |v| *v = a.next().expect("an operand")[k]);
                s.push(ty, op)
            },
        )
    }

    /// The operands of `i` in each copy, read in block `at`.
    fn args(&mut self, i: u32, at: usize, mask: &Mask) -> Result<Vec<Vals>, Why> {
        let list = operands(&self.m.insts[i as usize].op);
        // The operand that names a place no view bounds, or a view.
        let named = match self.m.dx_code(i) {
            Some(FROM_HEAP) => Some(1),
            Some(RAW_LOAD | TYPED_LOAD | CONSTANTS) if self.unbounded(list[1]) => Some(2),
            _ if matches!(self.m.insts[i as usize].op, Op::Gep(..)) => Some(2),
            _ => None,
        };
        let mut out = Vec::with_capacity(list.len());
        for (a, v) in list.into_iter().enumerate() {
            let mut x = if self.remade(v) { self.again(v, at, mask)? } else { self.vals(v, at)? };
            if named == Some(a) {
                x = self.safe(x, mask);
            }
            out.push(x);
        }
        Ok(out)
    }

    /// Whether a handle is of a root view, which has no size.
    fn unbounded(&self, h: V) -> bool {
        let V::Inst(i) = h else { return true };
        match self.m.dx_code(i) {
            Some(ANNOTATE) => match &self.m.insts[i as usize].op {
                Op::Call(_, args) => self.unbounded(args[1]),
                _ => true,
            },
            Some(FROM_HEAP) => false,
            _ => true,
        }
    }

    /// A handle or an address, made in the block it is used in.
    fn again(&mut self, v: V, at: usize, mask: &Mask) -> Result<Vals, Why> {
        let V::Inst(i) = v else { return Ok([v; MOST]) };
        if self.m.dx_code(i) == Some(HANDLE) {
            return Err(NOT_KNOWN);
        }
        if let Some(&x) = self.handles.get(&(self.cur, i)) {
            return Ok(x);
        }
        let args = self.args(i, at, mask)?;
        let x = self.copies(i, &args);
        self.handles.insert((self.cur, i), x);
        Ok(x)
    }

    /// `i` is `x` from here on.
    fn made(&mut self, i: u32, x: Vals, mask: &Mask) {
        self.map.insert(i, x);
        let Some(out) = self.outs.get(&i) else { return };
        let (wide, apart) = (out.wide, out.apart);
        for k in 0..if wide { self.n } else { 1 } {
            let slot = Slot::Out(i, k as u8);
            let new = if apart {
                let old = self.read(slot);
                if self.undefined(old) { x[k] } else { self.pick(mask.v[k], x[k], old) }
            } else {
                x[k]
            };
            self.write(slot, new);
        }
    }

    // --- blocks ---

    /// `f` where `cond` holds.
    fn guarded(&mut self, cond: V, f: impl FnOnce(&mut Self) -> Result<(), Why>) -> Result<(), Why> {
        let (from, mark) = (self.cur, self.m.inst_count() as u32);
        let inside = self.m.new_block();
        self.from.insert(inside, From::One(from));
        self.cur = inside;
        f(self)?;
        let (end, out) = (self.cur, self.m.new_block());
        self.m.terminate(from, Term::CondBr(cond, inside, out));
        self.m.terminate(end, Term::Br(out));
        self.from.insert(out, From::Two { cond, yes: end, no: from, mark });
        self.cur = out;
        Ok(())
    }

    /// `f` where `cond` holds, `g` where it does not.
    fn either(
        &mut self,
        cond: V,
        f: impl FnOnce(&mut Self) -> Result<(), Why>,
        g: impl FnOnce(&mut Self) -> Result<(), Why>,
    ) -> Result<(), Why> {
        let (from, mark) = (self.cur, self.m.inst_count() as u32);
        let (yes, no) = (self.m.new_block(), self.m.new_block());
        self.from.insert(yes, From::One(from));
        self.from.insert(no, From::One(from));
        self.m.terminate(from, Term::CondBr(cond, yes, no));
        self.cur = yes;
        f(self)?;
        let yes = self.cur;
        self.cur = no;
        g(self)?;
        let no = self.cur;
        let out = self.m.new_block();
        self.m.terminate(yes, Term::Br(out));
        self.m.terminate(no, Term::Br(out));
        self.from.insert(out, From::Two { cond, yes, no, mark });
        self.cur = out;
        Ok(())
    }

    /// The instructions of block `b`, its joins aside.
    fn body(&mut self, b: usize, mask: &Mask) -> Result<(), Why> {
        let list = self.old[b].body.clone();
        let (mut writes, mut k) = (Vec::new(), 0);
        while k < list.len() {
            if self.m.dx_code(list[k]) == Some(FIRST_LANE) {
                let mut run = vec![list[k]];
                while let Some(&i) = list.get(k + 1)
                    && self.m.dx_code(i) == Some(FIRST_LANE)
                    && !operands(&self.m.insts[i as usize].op).iter().any(|v| run.iter().any(|&r| *v == V::Inst(r)))
                {
                    run.push(i);
                    k += 1;
                }
                self.first_lanes(&run, b, mask)?;
            } else {
                self.inst(list[k], b, mask, &mut writes)?;
            }
            k += 1;
        }
        if writes.is_empty() {
            return Ok(());
        }
        // The outputs, one copy after the other: nothing reads them.
        for k in 0..self.n {
            let write = |s: &mut Self| -> Result<(), Why> {
                for &i in &writes {
                    let args = s.args(i, b, mask)?;
                    let Inst { ty, mut op } = s.m.insts[i as usize].clone();
                    let mut a = args.iter();
                    map_operands(&mut op, |v| *v = a.next().expect("an operand")[k]);
                    s.push(ty, op);
                }
                Ok(())
            };
            match self.truth(mask.v[k]) {
                Some(true) => write(self)?,
                Some(false) => {}
                None => self.guarded(mask.v[k], write)?,
            }
        }
        Ok(())
    }

    fn inst(&mut self, i: u32, b: usize, mask: &Mask, writes: &mut Vec<u32>) -> Result<(), Why> {
        let code = self.m.dx_code(i);
        match &self.m.insts[i as usize].op {
            Op::Extract(V::Inst(a), _) if self.home[*a as usize] != usize::MAX => return Ok(()), // with its call
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => return Err(MEMORY),
            Op::Phi(_) => return Err(MALFORMED),
            Op::Call(f, _) => match (code, effect(&self.m.funcs[*f as usize])) {
                (Some(INDICES | VERTEX_OUTPUT | PRIMITIVE_OUTPUT), _) => {
                    writes.push(i);
                    return Ok(());
                }
                (Some(COUNTS), _) => {
                    // (the group's counts are its first lane's: the first copy of the first thread)
                    let args = self.args(i, b, mask)?;
                    if self.truth(mask.v[0]) != Some(true) || !self.alike(&mask.v) {
                        return Err(COUNT_CALL);
                    }
                    let Inst { ty, mut op } = self.m.insts[i as usize].clone();
                    let mut a = args.iter();
                    map_operands(&mut op, |v| *v = a.next().expect("an operand")[0]);
                    self.push(ty, op);
                    return Ok(());
                }
                (Some(_), Effect::Pure | Effect::Reads) => {}
                (_, Effect::Writes) => return Err(MEMORY),
                _ => return Err(NOT_KNOWN),
            },
            _ => {}
        }
        if self.remade(V::Inst(i)) {
            return Ok(());
        }
        let x = if code == Some(GROUP_THREAD) {
            let args = self.args(i, b, mask)?;
            let first = self.copies(i, &args)[0];
            let (step, i32t) = (self.step, self.m.int(32));
            let mut lanes = [first; MOST];
            for k in 1..self.n {
                let past = self.m.i32(k as u32 * step);
                lanes[k] = self.push(i32t, Op::Bin(Bin::Add, first, past));
            }
            lanes
        } else {
            let args = self.args(i, b, mask)?;
            self.copies(i, &args)
        };
        self.made(i, x, mask);
        for e in self.extracts.get(&i).cloned().unwrap_or_default() {
            let y = self.copies(e, &[x]);
            self.made(e, y, mask);
        }
        Ok(())
    }

    /// Reads of the first lane, each copy's among the lanes where that copy is.
    fn first_lanes(&mut self, run: &[u32], b: usize, mask: &Mask) -> Result<(), Why> {
        let mut apart: Vec<(u32, Vec<Vals>, Vals)> = Vec::new();
        for &i in run {
            let args = self.args(i, b, mask)?;
            if args.iter().all(|a| self.alike(a)) || self.truth(mask.v[0]) == Some(true) && self.alike(&mask.v) {
                let x = self.copies(i, &args);
                self.made(i, x, mask);
            } else {
                let ty = self.m.insts[i as usize].ty;
                let none = self.m.undef(ty);
                apart.push((i, args, [none; MOST]));
            }
        }
        if apart.is_empty() {
            return Ok(());
        }
        for k in 0..self.n {
            if self.truth(mask.v[k]) == Some(false) {
                continue;
            }
            let from = self.cur;
            let mut made: Vec<V> = Vec::new();
            let mut end = from;
            self.guarded(mask.v[k], |s| {
                for (i, args, _) in &apart {
                    let Inst { ty, mut op } = s.m.insts[*i as usize].clone();
                    let mut a = args.iter();
                    map_operands(&mut op, |v| *v = a.next().expect("an operand")[k]);
                    made.push(s.push(ty, op));
                }
                end = s.cur;
                Ok(())
            })?;
            for ((i, _, x), v) in apart.iter_mut().zip(made) {
                let ty = self.m.insts[*i as usize].ty;
                let none = self.m.undef(ty);
                let p = self.m.phi(self.cur, ty);
                self.m.set_phi(p, vec![(v, end), (none, from)]);
                x[k] = p;
            }
        }
        for (i, _, mut x) in apart {
            for k in self.n..MOST {
                x[k] = x[0];
            }
            self.made(i, x, mask);
        }
        Ok(())
    }

    /// The way from block `p` to block `q`, taken by the copies of `e`.
    fn edge(&mut self, p: usize, q: usize, e: &Mask) -> Result<(), Why> {
        let back = self.s.dominates(q, p);
        for phi in self.old[q].phis.clone() {
            let Op::Phi(inc) = &self.m.insts[phi as usize].op else { return Err(MALFORMED) };
            let v = inc.iter().find(|x| x.1 == p).ok_or(MALFORMED)?.0;
            let x = self.vals(v, p)?;
            let slot = |k: usize| if back { Slot::Next(phi, k as u8) } else { Slot::Join(phi, k as u8) };
            if !self.v.value[phi as usize] {
                if !self.alike(&x) {
                    return Err(PARTED);
                }
                let old = self.read(slot(0));
                let new = if back || self.undefined(old) { x[0] } else { self.pick(e.any, x[0], old) };
                self.write(slot(0), new);
                continue;
            }
            let mut old = x;
            for k in 0..self.n {
                old[k] = self.read(slot(k));
            }
            let new = self.each(
                |k| (e.v[k], x[k], old[k]),
                |s, k| if back || s.undefined(old[k]) { x[k] } else { s.pick(e.v[k], x[k], old[k]) },
            );
            for k in 0..self.n {
                self.write(slot(k), new[k]);
            }
        }
        for k in 0..self.n {
            let slot = if back { Slot::Stays(q, k as u8) } else { Slot::Comes(q, k as u8) };
            let old = self.read(slot);
            let new = self.or(old, e.v[k]);
            self.write(slot, new);
        }
        let slot = if back { Slot::Again(q) } else { Slot::Any(q) };
        let old = self.read(slot);
        let new = self.or(old, e.any);
        self.write(slot, new);
        Ok(())
    }

    /// Whether `q` is run by the lanes the branch closing `b` sends there and by no others.
    fn own(&self, b: usize, q: usize) -> bool {
        let u = &self.units[self.unit];
        q != u.join
            && u.inside[q]
            && q != u.head
            && self.s.idom[q] == b
            && self.s.preds[q].iter().all(|&p| p == b || self.s.dominates(q, p))
            && self.rounds.last().is_none_or(|r| self.s.loops[r.l].blocks[q])
    }

    fn arm(&mut self, b: usize, q: usize, mask: &Mask) -> Result<(), Why> {
        let e = Mask { v: mask.v, any: self.m.bool(true) };
        self.edge(b, q, &e)?;
        if self.own(b, q) { self.tree(q, &e) } else { Ok(()) }
    }

    /// How block `b` ends, and every block it dominates.
    fn leave(&mut self, b: usize, mask: &Mask) -> Result<(), Why> {
        let mut done: Vec<usize> = Vec::new();
        match self.old[b].term {
            None | Some(Term::Ret) => {}
            Some(Term::Br(q)) => self.edge(b, q, mask)?,
            Some(Term::CondBr(_, q, r)) if q == r => self.edge(b, q, mask)?,
            Some(Term::CondBr(c, t, f)) => {
                let c = self.vals(c, b)?;
                let one = self.alike(&c);
                if one && (self.own(b, t) || self.own(b, f)) {
                    for q in [t, f] {
                        if self.own(b, q) {
                            done.push(q);
                        }
                    }
                    self.either(c[0], |s| s.arm(b, t, mask), |s| s.arm(b, f, mask))?;
                } else {
                    let yes = self.each(|k| (mask.v[k], c[k]), |s, k| s.and(mask.v[k], c[k]));
                    let other = self.each(|k| c[k], |s, k| s.not(c[k]));
                    let no = self.each(|k| (mask.v[k], other[k]), |s, k| s.and(mask.v[k], other[k]));
                    let (yes, no) = if one {
                        // (where some copy is, all of them there go one way)
                        let (a, z) = (self.and(mask.any, c[0]), self.and(mask.any, other[0]));
                        (Mask { v: yes, any: a }, Mask { v: no, any: z })
                    } else {
                        let (a, z) = (self.any(yes), self.any(no));
                        (Mask { v: yes, any: a }, Mask { v: no, any: z })
                    };
                    self.edge(b, t, &yes)?;
                    self.edge(b, f, &no)?;
                }
            }
        }
        for q in self.s.children[b].clone() {
            let u = &self.units[self.unit];
            if !done.contains(&q) && q != u.join && u.inside[q] {
                self.child(b, q, mask)?;
            }
        }
        Ok(())
    }

    /// Block `q`, dominated by `above`, where the copies of `mask` are.
    fn child(&mut self, above: usize, q: usize, mask: &Mask) -> Result<(), Why> {
        if let Some(r) = self.rounds.last_mut()
            && !self.s.loops[r.l].blocks[q]
        {
            r.later.push(q);
            return Ok(());
        }
        if self.s.always(above, q) {
            return self.tree(q, mask);
        }
        let v = self.read_vals(true, |k| Slot::Comes(q, k));
        let any = self.read(Slot::Any(q));
        match self.truth(any) {
            Some(false) => return Ok(()),
            Some(true) => return self.tree(q, &Mask { v, any }),
            None => {}
        }
        if self.cheap(q) {
            return self.tree(q, &Mask { v, any });
        }
        let inside = Mask { v, any: self.m.bool(true) };
        self.guarded(any, |s| s.tree(q, &inside))
    }

    /// Whether `q` is a few instructions that read no memory, and dominates no other block.
    fn cheap(&self, q: usize) -> bool {
        self.s.children[q].iter().all(|&c| !self.units[self.unit].inside[c])
            && self.s.header(q).is_none()
            && self.old[q].body.len() <= FLAT
            && self.old[q].body.iter().all(|&i| match &self.m.insts[i as usize].op {
                Op::Call(f, _) => {
                    effect(&self.m.funcs[*f as usize]) == Effect::Pure
                        && !matches!(self.m.dx_code(i), Some(CONSTANTS | HANDLE | ANNOTATE | FROM_BINDING | FROM_HEAP))
                }
                Op::Load(_) | Op::Gep(..) => false,
                _ => true,
            })
    }

    /// Block `q` and every block it dominates.
    fn tree(&mut self, q: usize, mask: &Mask) -> Result<(), Why> {
        let joins = self.old[q].phis.clone();
        let mut x = Vec::with_capacity(joins.len());
        for &p in &joins {
            x.push(self.read_vals(self.v.value[p as usize], |k| Slot::Join(p, k)));
        }
        if let Some(l) = self.s.header(q) {
            return self.round(l, x, mask);
        }
        for (&p, x) in joins.iter().zip(x) {
            self.made(p, x, mask);
        }
        self.body(q, mask)?;
        self.leave(q, mask)
    }

    /// Loop `l`, entered with `init` for its header's joins.
    fn round(&mut self, l: usize, init: Vec<Vals>, mask: &Mask) -> Result<(), Why> {
        let h = self.s.loops[l].header;
        let joins = self.old[h].phis.clone();
        let (pre, head) = (self.cur, self.m.new_block());
        self.m.terminate(pre, Term::Br(head));
        self.from.insert(head, From::Round { l, pre, latch: None });
        self.cur = head;
        let mut made: Vec<Vals> = Vec::with_capacity(joins.len());
        for (&p, init) in joins.iter().zip(&init) {
            let ty = self.m.insts[p as usize].ty;
            let wide = self.v.value[p as usize];
            if !wide && !self.alike(init) {
                return Err(PARTED);
            }
            let mut x = [self.m.phi(head, ty); MOST];
            if wide {
                for k in 1..self.n {
                    x[k] = self.m.phi(head, ty);
                }
            }
            made.push(x);
        }
        let apart = self.v.apart[l];
        let mut inner = Mask { v: mask.v, any: self.m.bool(true) };
        if apart {
            let bit = self.m.int(1);
            for k in 0..self.n {
                inner.v[k] = self.m.phi(head, bit);
            }
            for k in self.n..MOST {
                inner.v[k] = inner.v[0];
            }
        }
        self.rounds.push(Round { l, later: Vec::new() });
        for (&p, &x) in joins.iter().zip(&made) {
            self.made(p, x, &inner);
        }
        self.body(h, &inner)?;
        self.leave(h, &inner)?;
        let mut later = self.rounds.pop().expect("the round").later;
        // round again, or on
        let again = self.read(Slot::Again(h));
        let mut next: Vec<Vals> = Vec::with_capacity(joins.len());
        for &p in &joins {
            next.push(self.read_vals(self.v.value[p as usize], |k| Slot::Next(p, k)));
        }
        let stays = if apart { self.read_vals(true, |k| Slot::Stays(h, k)) } else { inner.v };
        let latch = self.cur;
        self.from.insert(head, From::Round { l, pre, latch: Some(latch) });
        for (j, &p) in joins.iter().enumerate() {
            for k in 0..if self.v.value[p as usize] { self.n } else { 1 } {
                self.m.set_phi(made[j][k], vec![(init[j][k], pre), (next[j][k], latch)]);
            }
        }
        if apart {
            for k in 0..self.n {
                self.m.set_phi(inner.v[k], vec![(mask.v[k], pre), (stays[k], latch)]);
            }
        }
        for (slot, p) in self.open.remove(&head).unwrap_or_default() {
            let (first, last) = (self.read_at(slot, pre), self.read_at(slot, latch));
            self.m.set_phi(p, vec![(first, pre), (last, latch)]);
        }
        let after = self.m.new_block();
        self.m.terminate(latch, Term::CondBr(again, head, after));
        self.from.insert(after, From::One(latch));
        self.cur = after;
        later.sort_by_key(|&q| self.s.order[q]);
        later.dedup();
        for q in later {
            self.child(h, q, mask)?;
        }
        Ok(())
    }

    // --- the program ---

    fn program(&mut self) -> Result<(), Why> {
        for u in 0..self.units.len() {
            self.ends.push((self.units[u].head, HashMap::new()));
        }
        let none = self.units.len();
        for b in self.s.rpo.clone() {
            match self.units.iter().position(|u| u.inside[b]) {
                Some(u) if self.units[u].head == b => {
                    self.unit = u;
                    self.run_unit(u)?;
                    self.unit = none;
                }
                Some(_) => {}
                None => {
                    self.unit = none;
                    self.plain(b)?;
                }
            }
        }
        for (new, phi, k, b) in std::mem::take(&mut self.later) {
            let Op::Phi(inc) = self.m.insts[phi as usize].op.clone() else { return Err(MALFORMED) };
            let mut ways: Vec<(V, usize)> = Vec::new();
            let own = self.units.iter().position(|u| u.head == b);
            for (v, p) in inc {
                let in_unit = self.units.iter().position(|u| u.inside[p]);
                if in_unit.is_none() {
                    ways.push((self.vals(v, p)?[k], p));
                } else if in_unit == own {
                    continue; // the unit's own way back to its loop's header
                }
            }
            for (u, unit) in self.units.iter().enumerate().filter(|(_, u)| u.join == b) {
                let _ = unit;
                let x = self.ends[u].1.get(&phi).ok_or(MALFORMED)?;
                ways.push((x[k], self.ends[u].0));
            }
            self.m.set_phi(new, ways);
        }
        Ok(())
    }

    /// The joins of a block outside the units, or of a unit's head.
    fn outer_joins(&mut self, b: usize) -> Vec<Vals> {
        let mut out = Vec::new();
        for p in self.old[b].phis.clone() {
            let ty = self.m.insts[p as usize].ty;
            let mut x = [self.m.phi(b, ty); MOST];
            self.later.push((x[0], p, 0, b));
            if self.v.value[p as usize] {
                for k in 1..self.n {
                    x[k] = self.m.phi(b, ty);
                    self.later.push((x[k], p, k, b));
                }
            }
            out.push(x);
        }
        out
    }

    /// A block every lane of the group runs, whose branch they all take alike.
    fn plain(&mut self, b: usize) -> Result<(), Why> {
        self.cur = b;
        let x = self.outer_joins(b);
        for (p, x) in self.old[b].phis.clone().into_iter().zip(x) {
            self.map.insert(p, x);
        }
        let all = self.everywhere();
        self.body(b, &all)?;
        let term = match self.old[b].term {
            Some(Term::CondBr(c, t, f)) if t != f => {
                let c = self.vals(c, b)?;
                if !self.alike(&c) {
                    return Err(PARTED);
                }
                Term::CondBr(c[0], t, f)
            }
            Some(t) => t,
            None => return Err(MALFORMED),
        };
        self.m.terminate(self.cur, term);
        Ok(())
    }

    fn run_unit(&mut self, u: usize) -> Result<(), Why> {
        let (head, join) = (self.units[u].head, self.units[u].join);
        self.now.clear();
        self.from.clear();
        self.open.clear();
        self.from.insert(head, From::Start);
        self.cur = head;
        let all = self.everywhere();
        let x = self.outer_joins(head);
        match self.s.header(head).filter(|&l| self.woven[l]) {
            Some(l) => self.round(l, x, &all)?,
            None => {
                for (p, x) in self.old[head].phis.clone().into_iter().zip(x) {
                    self.made(p, x, &all);
                }
                self.body(head, &all)?;
                self.leave(head, &all)?;
            }
        }
        // what is read behind it of the loops inside it
        let left: Vec<u32> = self
            .outs
            .iter()
            .filter(|(i, a)| a.outside && self.units[u].inside[self.home[**i as usize]])
            .map(|(&i, _)| i)
            .collect();
        for i in left {
            let wide = self.outs[&i].wide;
            let x = self.read_vals(wide, |k| Slot::Out(i, k));
            self.map.insert(i, x);
        }
        if join == self.s.n {
            self.ends[u].0 = self.cur;
            self.m.terminate(self.cur, Term::Ret);
            return Ok(());
        }
        let mut x = HashMap::new();
        for p in self.old[join].phis.clone() {
            let v = self.read_vals(self.v.value[p as usize], |k| Slot::Join(p, k));
            x.insert(p, v);
        }
        self.ends[u] = (self.cur, x);
        self.m.terminate(self.cur, Term::Br(join));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::Attr;
    use crate::emit::shader::Shader;

    fn make_simple_mesh_shader() -> Shader {
        let mut s = Shader::new(false);
        s.threads = Some([32, 1, 1]);
        let e = s.entry;
        let k0 = s.m.i32(0);
        let k32 = s.m.i32(32);
        let tid = s.op(e, "flattenedThreadIdInGroup.i32", Attr::ReadNone, s.t.i32, 96, &[]);
        let val = s.m.cast(e, crate::emit::bitcode::Cast::UiToFp, tid, s.t.f32);
        let _ = s.op(e, "setMeshOutputCounts", Attr::NoUnwind, s.t.void, 168, &[k32, k32]);
        let k0_i8 = s.m.i8(0);
        let _ = s.op(
            e,
            "storeVertexOutput.f32",
            Attr::NoUnwind,
            s.t.void,
            171,
            &[k0, k0, k0_i8, val, tid],
        );
        s.m.terminate(e, Term::Ret);
        s
    }

    #[test]
    fn weave_rejects_bad_lanes_and_non_multiple_threads() {
        let mut s = make_simple_mesh_shader();
        let before = s.m.blocks.clone();
        if crate::emit::lower::host_nvidia() {
            assert_eq!(s.m.weave(1, 32), Err(THREADS));
            assert_eq!(s.m.weave(5, 32), Err(THREADS));
            assert_eq!(s.m.weave(4, 30), Err(THREADS));
        } else {
            assert_eq!(s.m.weave(2, 32), Err("weave: NVIDIA-only"));
        }
        assert!(!s.m.woven);
        assert_eq!(s.m.blocks.len(), before.len());
    }

    #[test]
    fn weave_in_interleaves_simple_mesh_shader_and_sets_woven() {
        let mut s = make_simple_mesh_shader();
        s.m.single_latches(true);
        s.m.weave_in(2, 16).expect("simple mesh shader should weave");
        assert!(s.m.woven);
        let mut counts = 0;
        let mut vtx_stores = 0;
        for blk in &s.m.blocks {
            for &id in &blk.body {
                match s.m.dx_code(id) {
                    Some(COUNTS) => counts += 1,
                    Some(VERTEX_OUTPUT) => vtx_stores += 1,
                    _ => {}
                }
            }
        }
        assert_eq!(counts, 1, "setMeshOutputCounts must run once");
        assert_eq!(vtx_stores, 2, "2-lane weave must emit 2 interleaved vertex stores");
        s.m.well_formed().expect("woven module must remain well-formed");
    }
}
