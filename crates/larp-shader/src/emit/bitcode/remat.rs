//! GPU-RECOMPILE-2, `LARP_REMAT` ([`Module::remat`]): register pressure. Cheap values the
//! translation makes once and reads far away are made again where they are read.
//!
//! Why: the translator's clean-up gives one instruction for one value (`opt.rs` REUSE /
//! FIXED). That removes work, but a cheap value made at the top of a program and read in
//! blocks thousands of instructions later stays live the whole way. MEASURED on the hot
//! programs' translations (GPU-RECOMPILE-2 sec. 3, `peak.py` / `i1peak.py` over
//! `dxc -dumpbin`): at the register peak 56a84ca7 holds up to 117 `i1` values, 5a51983c 89,
//! 915ed81e 68; the longest-lived are the legacy-multiply guards `fcmp oeq x, 0.0`, made
//! once and read in 9-10 blocks over 3,800-4,200 lines. An NVIDIA SM has 7 predicate
//! registers a thread; every other live `i1` costs a general register or a pack/unpack.
//!
//! What it does (exact by construction: an instruction without effect, made again from the
//! same operands, gives the same bits): for an instruction of a form below whose result is
//! read in a block other than its own, a copy is made in that block, before the first read
//! there, and the block's reads take the copy, provided every operand of the copy is
//! already live there (a constant, a value the block reads anyway, or itself a value of the
//! form copied into the block). So no operand's live range grows; the original's ends at
//! its last read in its own block (or goes when nothing else reads it). The copies go in at
//! the start of the reading block (the driver schedules within a block).
//! - [`REMAT_I1`] (`LARP_REMAT=1`): compares, and `and` / `or` / `xor` / `select` of `i1`.
//! - [`REMAT_CHEAP`] (`LARP_REMAT=2`, includes 1): also bit casts, integer casts, and
//!   integer `and` / `or` / `xor` / shifts / `add` / `sub` with a constant operand.
//!
//! The copies run in the reading blocks, so a read in a loop makes the value again each
//! time round (a few ALU instructions for a register held across the loop): the trade the
//! offline Nsight figures and timing decide, per program.
//!
//! Tests only (`xcost::SPEC_PLANT`): each copied compare takes the opposite predicate and
//! each copied `and` / `or` the other one (the must-fail control of the device
//! differential).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{Bin, Cast, Inst, Module, Op, Term, TypeDef, V, for_each_operand};

/// Compares and `i1` logic.
pub const REMAT_I1: u32 = 1;
/// Also casts and integer ALU with a constant operand.
pub const REMAT_CHEAP: u32 = 2;

static SEEN: AtomicU64 = AtomicU64::new(0);
static MADE: AtomicU64 = AtomicU64::new(0);
static KEPT: AtomicU64 = AtomicU64::new(0);

/// (values of the forms read in another block, copies made, reading blocks left alone because
/// an operand was not live there) since the start. A positive control: seen 0 = the pass did
/// not run or met no such value, never "nothing was long-lived".
#[allow(dead_code)]
pub fn counts() -> (u64, u64, u64) {
    (SEEN.load(Relaxed), MADE.load(Relaxed), KEPT.load(Relaxed))
}

/// What one run did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Remade {
    pub seen: u32,
    pub made: u32,
    pub kept: u32,
}

/// Where a value is read: a block, and the position in its body (`body.len()` = its
/// terminator, or the end of a block a phi reads from).
#[derive(Clone, Copy, PartialEq, Eq)]
struct At {
    block: usize,
    pos: usize,
}

const DEPTH: u32 = 4;

impl Module {
    fn remat_is_i1(&self, i: u32) -> bool {
        matches!(self.types[self.insts[i as usize].ty.0 as usize], TypeDef::Int(1))
    }

    /// Whether instruction `i` is of a form `forms` copies.
    fn remat_form(&self, i: u32, forms: u32) -> bool {
        let inst = &self.insts[i as usize];
        let i1 = self.remat_is_i1(i);
        let k = |v: V| matches!(v, V::Const(_));
        match &inst.op {
            Op::Cmp(..) => forms & (REMAT_I1 | REMAT_CHEAP) != 0,
            Op::Bin(Bin::And | Bin::Or | Bin::Xor, ..) | Op::Select(..) if i1 => forms & (REMAT_I1 | REMAT_CHEAP) != 0,
            _ if forms & REMAT_CHEAP == 0 => false,
            Op::Cast(Cast::Bitcast | Cast::ZExt | Cast::SExt | Cast::Trunc, _) => true,
            Op::Bin(Bin::And | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr | Bin::Add | Bin::Sub, a, b) => {
                matches!(self.types[inst.ty.0 as usize], TypeDef::Int(_)) && (k(*a) || k(*b))
            }
            _ => false,
        }
    }

    /// `LARP_REMAT`: see the module notes. `plant` (tests only) makes each copy wrong.
    pub(crate) fn remat(&mut self, forms: u32, plant: bool) -> Remade {
        let mut done = Remade::default();
        if forms == 0 || self.blocks.is_empty() {
            return done;
        }
        let n = self.insts.len();
        let reached = self.reached();
        // Where each instruction is made, and where it is read.
        let mut home = vec![usize::MAX; n];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                home[i as usize] = b;
            }
        }
        let mut reads: Vec<Vec<At>> = vec![Vec::new(); n];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.phis {
                if let Op::Phi(inc) = &self.insts[i as usize].op {
                    for &(v, p) in inc {
                        if let V::Inst(x) = v {
                            reads[x as usize].push(At { block: p, pos: self.blocks[p].body.len() });
                        }
                    }
                }
            }
            for (pos, &i) in blk.body.iter().enumerate() {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(x) = v {
                        reads[x as usize].push(At { block: b, pos });
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(x), ..)) = blk.term {
                reads[x as usize].push(At { block: b, pos: blk.body.len() });
            }
        }
        // Blocks each value is read in (live there anyway).
        let read_in = |x: u32, b: usize| reads[x as usize].iter().any(|a| a.block == b);
        // Copies to make: (block, position, new instruction), and the copy of each
        // (block, original).
        let mut copies: HashMap<(usize, u32), u32> = HashMap::new();
        let mut inserts: Vec<(usize, usize, u32)> = Vec::new();
        let mut new_insts: Vec<Inst> = Vec::new();
        let candidates: Vec<u32> = (0..n as u32)
            .filter(|&i| home[i as usize] != usize::MAX && self.remat_form(i, forms))
            .filter(|&i| reads[i as usize].iter().any(|a| a.block != home[i as usize]))
            .collect();
        // The value of `x` for a copy made in block `b` at `pos`, copying `x` too when it is
        // of a form; None when it is not live there and cannot be copied.
        #[allow(clippy::too_many_arguments)]
        fn value_in(
            m: &Module,
            forms: u32,
            x: V,
            b: usize,
            pos: usize,
            depth: u32,
            home: &[usize],
            read_in: &dyn Fn(u32, usize) -> bool,
            copies: &mut HashMap<(usize, u32), u32>,
            inserts: &mut Vec<(usize, usize, u32)>,
            new_insts: &mut Vec<Inst>,
            plant: bool,
        ) -> Option<V> {
            let V::Inst(i) = x else {
                return Some(x);
            };
            if home[i as usize] == b || read_in(i, b) {
                return Some(x);
            }
            if let Some(&c) = copies.get(&(b, i)) {
                return Some(V::Inst(c));
            }
            if depth == 0 || !m.remat_form(i, forms) {
                return None;
            }
            let mut op = m.insts[i as usize].op.clone();
            let mut ok = true;
            let mut operands = Vec::new();
            for_each_operand(&op, |v| operands.push(v));
            let mut mapped = Vec::with_capacity(operands.len());
            for v in operands {
                match value_in(m, forms, v, b, pos, depth - 1, home, read_in, copies, inserts, new_insts, plant) {
                    Some(w) => mapped.push(w),
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                return None;
            }
            let mut it = mapped.into_iter();
            super::opt::map_operands(&mut op, |_| it.next().expect("one value an operand"));
            // (the plant flips top-level copies only: see below)
            let _ = plant;
            let id = (m.insts.len() + new_insts.len()) as u32;
            new_insts.push(Inst { ty: m.insts[i as usize].ty, op });
            inserts.push((b, 0, id));
            copies.insert((b, i), id);
            Some(V::Inst(id))
        }
        // Per value and reading block: the copy, made before the block's first read.
        let mut retarget: Vec<(u32, usize, u32)> = Vec::new();
        for &i in &candidates {
            done.seen += 1;
            let mut blocks: Vec<(usize, usize)> = Vec::new();
            for a in &reads[i as usize] {
                if a.block == home[i as usize] {
                    continue;
                }
                match blocks.iter_mut().find(|(b, _)| *b == a.block) {
                    Some(e) => e.1 = e.1.min(a.pos),
                    None => blocks.push((a.block, a.pos)),
                }
            }
            for (b, pos) in blocks {
                if let Some(&c) = copies.get(&(b, i)) {
                    retarget.push((i, b, c));
                    continue;
                }
                // The operands: live in `b`, or copied there.
                let mut operands = Vec::new();
                for_each_operand(&self.insts[i as usize].op, |v| operands.push(v));
                let mark = (inserts.len(), new_insts.len());
                let mut mapped = Vec::new();
                for v in operands {
                    match value_in(self, forms, v, b, pos, DEPTH, &home, &read_in, &mut copies, &mut inserts, &mut new_insts, plant) {
                        Some(w) => mapped.push(w),
                        None => break,
                    }
                }
                let complete = {
                    let mut count = 0;
                    for_each_operand(&self.insts[i as usize].op, |_| count += 1);
                    mapped.len() == count
                };
                if !complete {
                    // Undo the operand copies this attempt made (they would be unread).
                    for (_, _, id) in inserts.drain(mark.0..) {
                        copies.retain(|_, c| *c != id);
                    }
                    new_insts.truncate(mark.1);
                    done.kept += 1;
                    continue;
                }
                let mut op = self.insts[i as usize].op.clone();
                let mut it = mapped.into_iter();
                super::opt::map_operands(&mut op, |_| it.next().expect("one value an operand"));
                // The plant (tests only) makes a copy wrong only where the block reads it as data:
                // a flipped compare the block branches on can turn a loop's exit into no exit and
                // hang the card instead of showing a difference.
                let branched_on = matches!(self.blocks[b].term, Some(Term::CondBr(V::Inst(x), ..)) if x == i);
                if plant && !branched_on {
                    op = match op {
                        Op::Cmp(p, a, c) => Op::Cmp(flip(p), a, c),
                        Op::Bin(Bin::And, a, c) => Op::Bin(Bin::Or, a, c),
                        Op::Bin(Bin::Or, a, c) => Op::Bin(Bin::And, a, c),
                        other => other,
                    };
                }
                let id = (self.insts.len() + new_insts.len()) as u32;
                new_insts.push(Inst { ty: self.insts[i as usize].ty, op });
                inserts.push((b, 0, id));
                copies.insert((b, i), id);
                retarget.push((i, b, id));
                done.made += 1;
            }
        }
        if new_insts.is_empty() {
            SEEN.fetch_add(u64::from(done.seen), Relaxed);
            KEPT.fetch_add(u64::from(done.kept), Relaxed);
            return done;
        }
        self.insts.extend(new_insts);
        // Reads in each block take the block's copy (body, terminator, and phis of the
        // successors reading from it).
        let mut by_block: HashMap<usize, HashMap<u32, u32>> = HashMap::new();
        for (i, b, c) in retarget {
            by_block.entry(b).or_default().insert(i, c);
        }
        for (&b, map) in &by_block {
            let body = self.blocks[b].body.clone();
            for &u in &body {
                if map.values().any(|&c| c == u) {
                    continue;
                }
                super::opt::map_operands(&mut self.insts[u as usize].op, |v| match v {
                    V::Inst(x) => map.get(&x).map_or(v, |&c| V::Inst(c)),
                    other => other,
                });
            }
            if let Some(Term::CondBr(V::Inst(x), t, f)) = self.blocks[b].term
                && let Some(&c) = map.get(&x)
            {
                self.blocks[b].term = Some(Term::CondBr(V::Inst(c), t, f));
            }
            let succs: Vec<usize> = super::successors(self.blocks[b].term).iter().copied().collect();
            for s in succs {
                let phis = self.blocks[s].phis.clone();
                for p in phis {
                    if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                        for (v, from) in inc.iter_mut() {
                            if *from == b
                                && let V::Inst(x) = *v
                                && let Some(&c) = map.get(&x)
                            {
                                *v = V::Inst(c);
                            }
                        }
                    }
                }
            }
        }
        // The copies go in at the start of the reading block, in the order they were made
        // (an operand's copy before its reader's). Every operand of a copy is made in a
        // block that dominates the reading one (it dominates the original, which dominates
        // the read) or is an earlier copy, so each is defined before it is read.
        let mut per_block: HashMap<usize, Vec<(usize, u32)>> = HashMap::new();
        for (b, pos, id) in inserts {
            per_block.entry(b).or_default().push((pos, id));
        }
        for (b, mut list) in per_block {
            list.sort_by_key(|&(pos, _)| pos); // stable: creation order within a position
            let old = std::mem::take(&mut self.blocks[b].body);
            let mut body = Vec::with_capacity(old.len() + list.len());
            let mut it = list.into_iter().peekable();
            for (pos, &i) in old.iter().enumerate() {
                while let Some(&(p, id)) = it.peek() {
                    if p > pos {
                        break;
                    }
                    body.push(id);
                    it.next();
                }
                body.push(i);
            }
            body.extend(it.map(|(_, id)| id));
            self.blocks[b].body = body;
        }
        SEEN.fetch_add(u64::from(done.seen), Relaxed);
        MADE.fetch_add(u64::from(done.made), Relaxed);
        KEPT.fetch_add(u64::from(done.kept), Relaxed);
        done
    }
}

/// The predicate that holds exactly when `p` does not (the plant).
fn flip(p: u8) -> u8 {
    use super::pred::*;
    match p {
        0..=15 => 15 - p,
        EQ => NE,
        NE => EQ,
        IUGT => IULE,
        IULE => IUGT,
        IUGE => IULT,
        IULT => IUGE,
        SGT => SLE,
        SLE => SGT,
        SGE => SLT,
        _ => SGE,
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Bin, Module, Term, pred};
    use super::*;

    /// entry: c = (x == 0); br far; far: ... uses c in a select. The copy lands in `far`.
    fn module() -> (Module, V) {
        let mut m = Module::default();
        let i32t = m.int(32);
        let f = m.float();
        let x = m.f32(0x3f80_0000);
        let e = m.new_block();
        let far = m.new_block();
        // x as a value made in the entry (a bitcast of a constant keeps it an instruction)
        let i = m.i32(5);
        let y = m.bin(e, Bin::Add, i, i);
        let yf = m.cast(e, Cast::Bitcast, y, f);
        let z = m.f32(0);
        let c = m.cmp(e, pred::OEQ, yf, z);
        let _ = x;
        m.terminate(e, Term::Br(far));
        // `far` reads yf (so it is live there) and c.
        let one = m.f32(0x3f80_0000);
        let s = m.select(far, c, z, yf);
        let _keep = m.select(far, c, one, s);
        m.terminate(far, Term::Ret);
        let _ = i32t;
        (m, c)
    }

    #[test]
    fn a_compare_read_in_another_block_is_made_there() {
        let (mut m, c) = module();
        let before = m.insts.len();
        let r = m.remat(REMAT_I1, false);
        assert_eq!(r.seen, 1);
        assert_eq!(r.made, 1, "{r:?}");
        assert_eq!(m.insts.len(), before + 1);
        // `far` now starts with the copy, and nothing in `far` reads the original.
        let far = &m.blocks[1];
        let first = far.body[0];
        assert!(matches!(m.insts[first as usize].op, Op::Cmp(pred::OEQ, ..)));
        for &u in &far.body[1..] {
            for_each_operand(&m.insts[u as usize].op, |v| assert_ne!(v, c, "a read of the original left in far"));
        }
    }

    #[test]
    fn off_changes_nothing() {
        let (mut m, _) = module();
        let before = m.write();
        assert_eq!(m.remat(0, false), Remade::default());
        assert_eq!(m.write(), before);
    }

    #[test]
    fn an_operand_not_live_in_the_block_keeps_the_original() {
        // `far` reads c but not yf: copying c would make yf live there.
        let mut m = Module::default();
        let f = m.float();
        let e = m.new_block();
        let far = m.new_block();
        let i = m.i32(5);
        let y = m.bin(e, Bin::Add, i, i);
        let yf = m.cast(e, Cast::Bitcast, y, f);
        let z = m.f32(0);
        let c = m.cmp(e, pred::OEQ, yf, z);
        m.terminate(e, Term::Br(far));
        let one = m.f32(0x3f80_0000);
        let _s = m.select(far, c, z, one);
        m.terminate(far, Term::Ret);
        let r = m.remat(REMAT_I1, false);
        assert_eq!((r.seen, r.made, r.kept), (1, 0, 1));
    }

    /// A copy its block branches on is made, but the plant leaves it right (a flipped loop
    /// exit could hang the card instead of showing a difference).
    #[test]
    fn the_plant_spares_a_compare_the_block_branches_on() {
        let mut m = Module::default();
        let f = m.float();
        let e = m.new_block();
        let far = m.new_block();
        let a = m.new_block();
        let b2 = m.new_block();
        let i = m.i32(5);
        let y = m.bin(e, Bin::Add, i, i);
        let yf = m.cast(e, Cast::Bitcast, y, f);
        let z = m.f32(0);
        let c = m.cmp(e, pred::OEQ, yf, z);
        m.terminate(e, Term::Br(far));
        let _use = m.select(far, c, z, yf);
        m.terminate(far, Term::CondBr(c, a, b2));
        m.terminate(a, Term::Ret);
        m.terminate(b2, Term::Ret);
        let r = m.remat(REMAT_I1, true);
        assert_eq!(r.made, 1, "{r:?}");
        let first = m.blocks[far].body[0];
        assert!(matches!(m.insts[first as usize].op, Op::Cmp(p, ..) if p == pred::OEQ), "the branched-on copy was planted");
    }

    #[test]
    fn the_plant_inverts_the_copy() {
        let (mut m, _) = module();
        m.remat(REMAT_I1, true);
        let first = m.blocks[1].body[0];
        assert!(matches!(m.insts[first as usize].op, Op::Cmp(p, ..) if p == flip(pred::OEQ)));
    }
}
