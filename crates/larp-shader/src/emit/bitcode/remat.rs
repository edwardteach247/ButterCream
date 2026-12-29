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

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::opt::{Effect, FxHashSet};
use super::opt::pressure::{
    HALF_REG, ScalarPressure, can_revisit_without, is_immutable_host_cbv_handle,
};
use super::{
    Attr, Bin, Cast, Const, FxHashMap, Inst, Module, Op, Term, TypeDef, V,
    for_each_operand,
};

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
        let mut read_counts = vec![0u32; n];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.phis {
                if let Op::Phi(inc) = &self.insts[i as usize].op {
                    for &(v, _) in inc {
                        if let V::Inst(x) = v {
                            read_counts[x as usize] += 1;
                        }
                    }
                }
            }
            for &i in &blk.body {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(x) = v {
                        read_counts[x as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(x), ..)) = blk.term {
                read_counts[x as usize] += 1;
            }
        }
        let mut read_off = vec![0u32; n + 1];
        for i in 0..n {
            read_off[i + 1] = read_off[i] + read_counts[i];
        }
        let total_reads = read_off[n] as usize;
        let mut reads = vec![At { block: 0, pos: 0 }; total_reads];
        let mut cursor = read_off[..n].to_vec();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.phis {
                if let Op::Phi(inc) = &self.insts[i as usize].op {
                    for &(v, p) in inc {
                        if let V::Inst(x) = v {
                            let idx = cursor[x as usize] as usize;
                            reads[idx] = At { block: p, pos: self.blocks[p].body.len() };
                            cursor[x as usize] += 1;
                        }
                    }
                }
            }
            for (pos, &i) in blk.body.iter().enumerate() {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(x) = v {
                        let idx = cursor[x as usize] as usize;
                        reads[idx] = At { block: b, pos };
                        cursor[x as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(x), ..)) = blk.term {
                let idx = cursor[x as usize] as usize;
                reads[idx] = At { block: b, pos: blk.body.len() };
                cursor[x as usize] += 1;
            }
        }
        let reads_of = |x: u32| -> &[At] {
            let s = read_off[x as usize] as usize;
            let e = read_off[x as usize + 1] as usize;
            &reads[s..e]
        };
        // Blocks each value is read in (live there anyway).
        let read_in = |x: u32, b: usize| reads_of(x).iter().any(|a| a.block == b);
        // Copies to make: (block, position, new instruction), and the copy of each
        // (block, original).
        let mut copies: FxHashMap<(usize, u32), u32> = FxHashMap::default();
        let mut inserts: Vec<(usize, usize, u32)> = Vec::new();
        let mut new_insts: Vec<Inst> = Vec::new();
        let candidates: Vec<u32> = (0..n as u32)
            .filter(|&i| home[i as usize] != usize::MAX && self.remat_form(i, forms))
            .filter(|&i| reads_of(i).iter().any(|a| a.block != home[i as usize]))
            .collect();
        // Zero-alloc inline operand buffer for rematerialized ops (`remat_form` has <= 3 operands).
        #[inline]
        fn collect_ops(op: &Op, buf: &mut [V; 4]) -> (usize, Option<Vec<V>>) {
            let mut count = 0usize;
            let mut overflow: Option<Vec<V>> = None;
            for_each_operand(op, |v| {
                if let Some(vec) = &mut overflow {
                    vec.push(v);
                } else if count < 4 {
                    buf[count] = v;
                } else {
                    let mut vec = Vec::with_capacity(8);
                    vec.extend_from_slice(&buf[..4]);
                    vec.push(v);
                    overflow = Some(vec);
                }
                count += 1;
            });
            (count, overflow)
        }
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
            copies: &mut FxHashMap<(usize, u32), u32>,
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
            let mut raw = [V::Const(0); 4];
            let (count, overflow) = collect_ops(&op, &mut raw);
            let mut mapped_inline = [V::Const(0); 4];
            let mut mapped_heap = overflow.as_ref().map(|v| Vec::with_capacity(v.len()));
            let src_slice: &[V] = overflow.as_deref().unwrap_or(&raw[..count]);
            for (idx, &v) in src_slice.iter().enumerate() {
                let w = value_in(m, forms, v, b, pos, depth - 1, home, read_in, copies, inserts, new_insts, plant)?;
                if let Some(vec) = &mut mapped_heap {
                    vec.push(w);
                } else {
                    mapped_inline[idx] = w;
                }
            }
            let mapped_slice: &[V] = mapped_heap.as_deref().unwrap_or(&mapped_inline[..count]);
            let mut idx = 0usize;
            super::opt::map_operands(&mut op, |_| {
                let w = mapped_slice[idx];
                idx += 1;
                w
            });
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
            for a in reads_of(i) {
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
                let mut raw = [V::Const(0); 4];
                let (count, overflow) = collect_ops(&self.insts[i as usize].op, &mut raw);
                let src_slice: &[V] = overflow.as_deref().unwrap_or(&raw[..count]);
                let mark = (inserts.len(), new_insts.len());
                let mut mapped_inline = [V::Const(0); 4];
                let mut mapped_heap = overflow.as_ref().map(|v| Vec::with_capacity(v.len()));
                let mut mapped_len = 0usize;
                for (idx, &v) in src_slice.iter().enumerate() {
                    match value_in(self, forms, v, b, pos, DEPTH, &home, &read_in, &mut copies, &mut inserts, &mut new_insts, plant) {
                        Some(w) => {
                            if let Some(vec) = &mut mapped_heap {
                                vec.push(w);
                            } else {
                                mapped_inline[idx] = w;
                            }
                            mapped_len += 1;
                        }
                        None => break,
                    }
                }
                if mapped_len != count {
                    // Undo the operand copies this attempt made (they would be unread).
                    for (_, _, id) in inserts.drain(mark.0..) {
                        copies.retain(|_, c| *c != id);
                    }
                    new_insts.truncate(mark.1);
                    done.kept += 1;
                    continue;
                }
                let mut op = self.insts[i as usize].op.clone();
                let mapped_slice: &[V] = mapped_heap.as_deref().unwrap_or(&mapped_inline[..count]);
                let mut idx = 0usize;
                super::opt::map_operands(&mut op, |_| {
                    let w = mapped_slice[idx];
                    idx += 1;
                    w
                });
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
        let mut by_block: FxHashMap<usize, FxHashMap<u32, u32>> = FxHashMap::default();
        for (i, b, c) in retarget {
            by_block.entry(b).or_default().insert(i, c);
        }
        // Keep deterministic block iteration order for byte-identical DXIL.
        let mut sorted_blocks: Vec<usize> = by_block.keys().copied().collect();
        sorted_blocks.sort_unstable();
        for b in sorted_blocks {
            let map = &by_block[&b];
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
        let mut per_block: FxHashMap<usize, Vec<(usize, u32)>> = FxHashMap::default();
        for (b, pos, id) in inserts {
            per_block.entry(b).or_default().push((pos, id));
        }
        let mut sorted_insert_blocks: Vec<usize> = per_block.keys().copied().collect();
        sorted_insert_blocks.sort_unstable();
        for b in sorted_insert_blocks {
            let mut list = per_block.remove(&b).expect("block present");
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

    /// True iff `id` is an invocation-immutable host constant-bank `cbufferLoadLegacy.*`
    /// (`space == 0` root constants or `space == 3` host table, never writable `space 2`).
    fn is_pressure_remat_cbv_load(&self, id: u32) -> bool {
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return false;
        };
        self.funcs[*f as usize]
            .name
            .starts_with("dx.op.cbufferLoadLegacy.")
            && args.len() >= 3
            && is_immutable_host_cbv_handle(self, args[1])
    }

    /// Classifies instructions eligible for `V5-C1` pressure-guided rematerialization.
    /// Returns `Some(max_clones)` for eligible pure ops and host immutable CBV loads/extracts.
    fn pressure_remat_budget(
        &self,
        effects: &[Effect],
        id: u32,
        allow_pred: bool,
    ) -> Option<usize> {
        let inst = &self.insts[id as usize];
        // Invocation-immutable host CBV load (used as operand of rematerialized Extract).
        if self.is_pressure_remat_cbv_load(id) {
            return Some(8);
        }
        // Extract from an invocation-immutable host CBV load.
        if let Op::Extract(V::Inst(src), _) = inst.op {
            return self.is_pressure_remat_cbv_load(src).then_some(8);
        }
        if self.class(effects, id) != Effect::Pure {
            return None;
        }
        match &inst.op {
            Op::Gep(..) => Some(16),
            Op::Cast(Cast::Bitcast | Cast::Trunc | Cast::ZExt | Cast::SExt, _) => Some(16),
            Op::Cast(Cast::FpTrunc | Cast::FpExt, _) => Some(8),
            // Signed-zero / NaN-exact float/half negation (`sub ±0.0, x`).
            Op::Bin(Bin::Sub, a, _)
                if (matches!(self.types[inst.ty.0 as usize], TypeDef::Float)
                    && matches!(
                        a,
                        V::Const(c) if matches!(self.consts[*c as usize].1, Const::Float(bits) if bits & 0x7FFF_FFFF == 0)
                    ))
                    || (matches!(self.types[inst.ty.0 as usize], TypeDef::Half)
                        && matches!(
                            a,
                            V::Const(c) if matches!(self.consts[*c as usize].1, Const::Half(bits) if bits & 0x7FFF == 0)
                        )) =>
            {
                Some(16)
            }
            // Bit-extract / constant-offset integer ALU (`and`/`lshr`/`shl`/`add`/`sub`/etc.).
            Op::Bin(
                Bin::And
                | Bin::Or
                | Bin::Xor
                | Bin::Shl
                | Bin::LShr
                | Bin::AShr
                | Bin::Add
                | Bin::Sub,
                a,
                b,
            ) if matches!(self.types[inst.ty.0 as usize], TypeDef::Int(bits) if bits > 1)
                && (matches!(a, V::Const(_)) || matches!(b, V::Const(_))) =>
            {
                Some(16)
            }
            // Predicates (`i1`) only when exceeding the 7-predicate hardware cliff.
            Op::Cmp(..) if allow_pred => Some(12),
            Op::Bin(Bin::And | Bin::Or | Bin::Xor, ..) | Op::Select(..)
                if allow_pred && self.remat_is_i1(id) =>
            {
                Some(12)
            }
            // Pure bit-extracts (`Ubfe`/`Ibfe`) and packed-half pack/unpack (`legacyF16ToF32`/`legacyF32ToF16`).
            Op::Call(f, args) => {
                let func = &self.funcs[*f as usize];
                if func.attr != Some(Attr::ReadNone) {
                    return None;
                }
                match func.name.as_str() {
                    "dx.op.legacyF16ToF32"
                        if args.len() == 2 && self.int_k(args[0]) == Some((32, 131)) =>
                    {
                        Some(12)
                    }
                    "dx.op.legacyF32ToF16"
                        if args.len() == 2 && self.int_k(args[0]) == Some((32, 130)) =>
                    {
                        Some(8)
                    }
                    "dx.op.tertiary.i32"
                        if args.len() == 4
                            && matches!(self.int_k(args[0]), Some((32, 51 | 52))) =>
                    {
                        Some(16)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// `V5-C1` pressure-guided rematerialization: triggers strictly when
    /// `peak_scalars >= threshold_scalars` (zero extra work on low-pressure shaders!)
    /// and rematerializes immutable host CBV loads, bit-extracts, `FpTrunc`/`FpExt`,
    /// and `packed_half`/`unpack_halves` chains across long live ranges spanning
    /// high-pressure peaks (both cross-block and intra-block) while strictly preserving
    /// loop depth, `strict_insts`, NaN/signed-zero semantics, and non-growing operand ranges.
    pub(crate) fn pressure_remat(&mut self, threshold_scalars: usize) -> PressureRematStats {
        let Some(mut p) = ScalarPressure::analyze(self) else {
            return PressureRematStats::default();
        };
        let mut stats = PressureRematStats {
            initial_peak_scalars: p.peak_scalars,
            final_peak_scalars: p.peak_scalars,
            remat_cross_block: 0,
            remat_intra_block: 0,
        };
        if p.peak_scalars < threshold_scalars {
            return stats;
        }
        let mut changed_any = false;
        for round in 0..2 {
            if round > 0 {
                let Some(next_p) = ScalarPressure::analyze(self) else {
                    break;
                };
                p = next_p;
                if p.peak_scalars < threshold_scalars {
                    break;
                }
            }
            let made = self.pressure_remat_cross_round(&p, threshold_scalars);
            stats.remat_cross_block += made;
            if made == 0 {
                break;
            }
            changed_any = true;
        }
        for _ in 0..2 {
            let Some(cur_p) = ScalarPressure::analyze(self) else {
                break;
            };
            p = cur_p;
            if p.peak_scalars < threshold_scalars {
                break;
            }
            let made = self.pressure_remat_intra_round(&p, threshold_scalars);
            stats.remat_intra_block += made;
            if made == 0 {
                break;
            }
            changed_any = true;
        }
        if changed_any && let Some(final_p) = ScalarPressure::analyze(self) {
            stats.final_peak_scalars = final_p.peak_scalars;
        }
        stats
    }

    fn pressure_remat_cross_round(&mut self, p: &ScalarPressure, threshold_scalars: usize) -> u32 {
        const MAX_CHAIN_DEPTH: u32 = 3;
        let nb = self.blocks.len();
        let ni = self.insts.len();
        let effects = self.effects();
        let hot = p.hot_blocks(threshold_scalars);
        let allow_pred = p.peak_predicates > 7;

        let mut used_in_phi = vec![false; ni];
        let mut use_positions: FxHashMap<(u32, usize), (usize, usize)> = FxHashMap::default();
        let mut use_blocks: Vec<Vec<usize>> = vec![Vec::new(); ni];
        let mut non_id_uses_in_blk: FxHashMap<(u32, usize), Vec<(u32, usize)>> = FxHashMap::default();

        for &b in &p.tree.order {
            let blk = &self.blocks[b];
            for &phi_id in &blk.phis {
                if let Op::Phi(inc) = &self.insts[phi_id as usize].op {
                    for &(v, _) in inc {
                        if let V::Inst(u) = v
                            && (u as usize) < ni
                        {
                            used_in_phi[u as usize] = true;
                        }
                    }
                }
            }
            for (pos, &id) in blk.body.iter().enumerate() {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v
                        && (u as usize) < ni
                    {
                        let ubs = &mut use_blocks[u as usize];
                        if ubs.last() != Some(&b) {
                            ubs.push(b);
                        }
                        use_positions
                            .entry((u, b))
                            .and_modify(|e| {
                                e.0 = e.0.min(pos);
                                e.1 = e.1.max(pos);
                            })
                            .or_insert((pos, pos));
                        non_id_uses_in_blk.entry((u, b)).or_default().push((id, pos));
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), ..)) = blk.term
                && (u as usize) < ni
            {
                let term_pos = blk.body.len();
                let ubs = &mut use_blocks[u as usize];
                if ubs.last() != Some(&b) {
                    ubs.push(b);
                }
                use_positions
                    .entry((u, b))
                    .and_modify(|e| {
                        e.0 = e.0.min(term_pos);
                        e.1 = e.1.max(term_pos);
                    })
                    .or_insert((term_pos, term_pos));
                non_id_uses_in_blk
                    .entry((u, b))
                    .or_default()
                    .push((u32::MAX, term_pos));
            }
        }

        let threshold_half = threshold_scalars.saturating_mul(HALF_REG);
        // Check if value `v` is already free/live at `(ub, pos)` without extending any
        // live range across a high-pressure point (`>= threshold_half`).
        let is_leaf_live = |m: &Module, v: V, ub: usize, pos: usize, root: u32| -> bool {
            let V::Inst(o) = v else {
                return true;
            };
            if (o as usize) >= ni || p.def_block[o as usize] == usize::MAX {
                return false;
            }
            if m.is_bound_handle(o) {
                return true;
            }
            if p.def_block[o as usize] == ub {
                return m.blocks[ub].phis.contains(&o)
                    || m.blocks[ub]
                        .body
                        .iter()
                        .position(|&x| x == o)
                        .is_some_and(|dp| dp < pos);
            }
            if !p.is_live_in(ub, o) {
                return false;
            }
            if !hot[ub] || p.is_live_out(ub, o) {
                return true;
            }
            let last_use = non_id_uses_in_blk.get(&(o, ub)).and_then(|list| {
                list.iter()
                    .filter(|&&(user, _)| user != root)
                    .map(|&(_, upos)| upos)
                    .max()
            });
            let Some(last_u) = last_use else {
                return false;
            };
            if last_u >= pos {
                return true;
            }
            // Allow extending `o` across a cool tail `(last_u..=pos]` inside a merged hot
            // block iff no point along the extension reaches `threshold_half`.
            let pts = &p.block_points_half[ub];
            let ow = usize::from(p.half_weights[o as usize]);
            pos < pts.len()
                && pts[last_u + 1..=pos]
                    .iter()
                    .all(|&pt| pt.saturating_add(ow) < threshold_half)
        };

        // Plan cloning tree for operand `v` in `ub` at `pos` (depth-bounded, no side effects).
        #[allow(clippy::too_many_arguments)]
        fn can_materialize_in(
            m: &Module,
            effects: &[Effect],
            allow_pred: bool,
            v: V,
            ub: usize,
            pos: usize,
            root: u32,
            depth: u32,
            is_leaf_live: &dyn Fn(&Module, V, usize, usize, u32) -> bool,
            claimed: &FxHashSet<u32>,
        ) -> bool {
            if is_leaf_live(m, v, ub, pos, root) {
                return true;
            }
            let V::Inst(o) = v else {
                return true;
            };
            if depth == 0
                || claimed.contains(&o)
                || m.pressure_remat_budget(effects, o, allow_pred).is_none()
            {
                return false;
            }
            // For deduplicatable CBV loads, require row index to be const or live-in to `ub`
            // so the cloned CBV load can safely hoist to the earliest extract position in `ub`.
            if m.is_pressure_remat_cbv_load(o)
                && let Op::Call(_, args) = &m.insts[o as usize].op
                && let V::Inst(row_id) = args[2]
                && !m.is_bound_handle(row_id)
                && !is_leaf_live(m, args[2], ub, 0, root)
            {
                return false;
            }
            let mut ok = true;
            for_each_operand(&m.insts[o as usize].op, |op| {
                if ok {
                    ok &= can_materialize_in(
                        m,
                        effects,
                        allow_pred,
                        op,
                        ub,
                        pos,
                        root,
                        depth - 1,
                        is_leaf_live,
                        claimed,
                    );
                }
            });
            ok
        }

        let mut revisit_cache: FxHashMap<(usize, usize), bool> = FxHashMap::default();
        let mut claimed: FxHashSet<u32> = FxHashSet::default();
        let mut new_insts: Vec<Inst> = Vec::new();
        let mut new_strict: Vec<u32> = Vec::new();
        // Per block: (insert_pos, clone_id)
        let mut inserts: Vec<Vec<(usize, u32)>> = vec![Vec::new(); nb];
        // Deduplicated host CBV clones per `(ub, orig_cbv_id) -> (clone_id, insert_idx_in_inserts_ub)`
        let mut cbv_clones: FxHashMap<(usize, u32), (u32, usize)> = FxHashMap::default();
        let mut per_blk_repl: FxHashMap<(usize, u32), V> = FxHashMap::default();
        let mut made = 0u32;

        #[allow(clippy::too_many_arguments)]
        fn emit_materialized(
            m: &Module,
            v: V,
            ub: usize,
            pos: usize,
            root: u32,
            is_leaf_live: &dyn Fn(&Module, V, usize, usize, u32) -> bool,
            new_insts: &mut Vec<Inst>,
            new_strict: &mut Vec<u32>,
            inserts_ub: &mut Vec<(usize, u32)>,
            cbv_clones: &mut FxHashMap<(usize, u32), (u32, usize)>,
            local_map: &mut FxHashMap<u32, u32>,
        ) -> V {
            if is_leaf_live(m, v, ub, pos, root) {
                return v;
            }
            let V::Inst(o) = v else {
                return v;
            };
            if let Some(&cid) = local_map.get(&o) {
                return V::Inst(cid);
            }
            if m.is_pressure_remat_cbv_load(o)
                && let Some(&(cid, ins_idx)) = cbv_clones.get(&(ub, o))
            {
                if pos < inserts_ub[ins_idx].0 {
                    inserts_ub[ins_idx].0 = pos;
                }
                local_map.insert(o, cid);
                return V::Inst(cid);
            }
            let mut op = m.insts[o as usize].op.clone();
            let mut orig_ops = Vec::new();
            for_each_operand(&op, |arg| orig_ops.push(arg));
            let mapped: Vec<V> = orig_ops
                .into_iter()
                .map(|arg| {
                    emit_materialized(
                        m,
                        arg,
                        ub,
                        pos,
                        root,
                        is_leaf_live,
                        new_insts,
                        new_strict,
                        inserts_ub,
                        cbv_clones,
                        local_map,
                    )
                })
                .collect();
            let mut it = mapped.into_iter();
            super::opt::map_operands(&mut op, |_| it.next().expect("operand"));
            let cid = (m.insts.len() + new_insts.len()) as u32;
            new_insts.push(Inst {
                ty: m.insts[o as usize].ty,
                op,
            });
            if m.strict_insts.contains(&o) {
                new_strict.push(cid);
            }
            let ins_idx = inserts_ub.len();
            inserts_ub.push((pos, cid));
            if m.is_pressure_remat_cbv_load(o) {
                cbv_clones.insert((ub, o), (cid, ins_idx));
            }
            local_map.insert(o, cid);
            V::Inst(cid)
        }

        for &def_b in &p.tree.order {
            for &id in &self.blocks[def_b].body {
                if used_in_phi[id as usize] || self.is_pressure_remat_cbv_load(id) {
                    continue;
                }
                let Some(max_clones) = self.pressure_remat_budget(&effects, id, allow_pred) else {
                    continue;
                };
                if claimed.contains(&id) {
                    continue;
                }
                let spans_hot = p.spans_hot_region(id, &hot)
                    || (p.is_pred[id as usize]
                        && allow_pred
                        && p.tree.order.iter().any(|&x| {
                            p.block_peak_preds[x] > 7
                                && (p.is_live_in(x, id) || p.is_live_out(x, id))
                        }));
                if !spans_hot {
                    continue;
                }
                let other_ubs: Vec<usize> = use_blocks[id as usize]
                    .iter()
                    .copied()
                    .filter(|&ub| ub != def_b)
                    .collect();
                if other_ubs.is_empty() || other_ubs.len() > max_clones {
                    continue;
                }
                // Never remat an instruction whose operand was already claimed in this round.
                let mut op_claimed = false;
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(o) = v
                        && claimed.contains(&o)
                    {
                        op_claimed = true;
                    }
                });
                if op_claimed {
                    continue;
                }

                let all_ok = other_ubs.iter().all(|&ub| {
                    if !p.same_or_outer_loop(def_b, ub)
                        || *revisit_cache
                            .entry((ub, def_b))
                            .or_insert_with(|| can_revisit_without(self, ub, def_b))
                    {
                        return false;
                    }
                    let Some(&(first_pos, _)) = use_positions.get(&(id, ub)) else {
                        return false;
                    };
                    let mut ops_ok = true;
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if ops_ok {
                            ops_ok &= can_materialize_in(
                                self,
                                &effects,
                                allow_pred,
                                v,
                                ub,
                                first_pos,
                                id,
                                MAX_CHAIN_DEPTH,
                                &is_leaf_live,
                                &claimed,
                            );
                        }
                    });
                    ops_ok
                });
                if !all_ok {
                    continue;
                }

                claimed.insert(id);
                for &ub in &other_ubs {
                    let first_pos = use_positions[&(id, ub)].0;
                    let mut local_map: FxHashMap<u32, u32> = FxHashMap::default();
                    let mut op = self.insts[id as usize].op.clone();
                    let mut orig_ops = Vec::new();
                    for_each_operand(&op, |arg| orig_ops.push(arg));
                    let mapped: Vec<V> = orig_ops
                        .into_iter()
                        .map(|arg| {
                            emit_materialized(
                                self,
                                arg,
                                ub,
                                first_pos,
                                id,
                                &is_leaf_live,
                                &mut new_insts,
                                &mut new_strict,
                                &mut inserts[ub],
                                &mut cbv_clones,
                                &mut local_map,
                            )
                        })
                        .collect();
                    let mut it = mapped.into_iter();
                    super::opt::map_operands(&mut op, |_| it.next().expect("operand"));
                    let cid = (self.insts.len() + new_insts.len()) as u32;
                    new_insts.push(Inst {
                        ty: self.insts[id as usize].ty,
                        op,
                    });
                    if self.strict_insts.contains(&id) {
                        new_strict.push(cid);
                    }
                    inserts[ub].push((first_pos, cid));
                    per_blk_repl.insert((ub, id), V::Inst(cid));
                }
                made += 1;
            }
        }

        if new_insts.is_empty() {
            return 0;
        }
        self.insts.extend(new_insts);
        self.strict_insts.extend(new_strict);

        for &b in &p.tree.order {
            if inserts[b].is_empty() {
                continue;
            }
            for &u in &self.blocks[b].body {
                super::opt::map_operands(&mut self.insts[u as usize].op, |v| {
                    if let V::Inst(x) = v
                        && let Some(&r) = per_blk_repl.get(&(b, x))
                    {
                        r
                    } else {
                        v
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(x), t, f)) = self.blocks[b].term
                && let Some(&r) = per_blk_repl.get(&(b, x))
            {
                self.blocks[b].term = Some(Term::CondBr(r, t, f));
            }
            let mut list = std::mem::take(&mut inserts[b]);
            // Stable sort by insertion position preserves creation order (operands before users).
            list.sort_by_key(|&(pos, _)| pos);
            let old = std::mem::take(&mut self.blocks[b].body);
            let mut body = Vec::with_capacity(old.len() + list.len());
            let mut it = list.into_iter().peekable();
            for (pos, &inst_id) in old.iter().enumerate() {
                while let Some(&(ins_pos, cid)) = it.peek() {
                    if ins_pos > pos {
                        break;
                    }
                    body.push(cid);
                    it.next();
                }
                body.push(inst_id);
            }
            body.extend(it.map(|(_, cid)| cid));
            self.blocks[b].body = body;
        }
        made
    }

    fn pressure_remat_intra_round(&mut self, p: &ScalarPressure, threshold_scalars: usize) -> u32 {
        const MIN_GAP: usize = 8;
        const MAX_CHAIN_DEPTH: u32 = 3;
        let ni = self.insts.len();
        let effects = self.effects();
        let hot = p.hot_blocks(threshold_scalars);
        let threshold_half = threshold_scalars.saturating_mul(HALF_REG);
        let allow_pred = p.peak_predicates > 7;
        let mut made = 0u32;

        for &b in &p.tree.order {
            if !hot[b] || self.blocks[b].body.len() < MIN_GAP + 2 {
                continue;
            }
            let body_len = self.blocks[b].body.len();
            let pts = &p.block_points_half[b];
            if pts.len() <= body_len {
                continue;
            }

            // Collect use positions of every instruction inside `b`.
            let mut uses_in_b: FxHashMap<u32, Vec<usize>> = FxHashMap::default();
            for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v
                        && (u as usize) < ni
                    {
                        let list = uses_in_b.entry(u).or_default();
                        if list.last() != Some(&pos) {
                            list.push(pos);
                        }
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), ..)) = self.blocks[b].term
                && (u as usize) < ni
            {
                let list = uses_in_b.entry(u).or_default();
                if list.last() != Some(&body_len) {
                    list.push(body_len);
                }
            }

            let is_leaf_live_at = |m: &Module, v: V, at_pos: usize| -> bool {
                let V::Inst(o) = v else {
                    return true;
                };
                if (o as usize) >= ni || p.def_block[o as usize] == usize::MAX {
                    return false;
                }
                if m.is_bound_handle(o) {
                    return true;
                }
                // Must already be live at or after `at_pos` in `b`.
                p.is_live_out(b, o)
                    || uses_in_b
                        .get(&o)
                        .is_some_and(|list| list.iter().any(|&up| up >= at_pos))
            };

            fn can_remat_intra(
                m: &Module,
                effects: &[Effect],
                allow_pred: bool,
                v: V,
                at_pos: usize,
                depth: u32,
                is_leaf_live_at: &dyn Fn(&Module, V, usize) -> bool,
                claimed: &FxHashSet<u32>,
            ) -> bool {
                if is_leaf_live_at(m, v, at_pos) {
                    return true;
                }
                let V::Inst(o) = v else {
                    return true;
                };
                if depth == 0
                    || claimed.contains(&o)
                    || m.pressure_remat_budget(effects, o, allow_pred).is_none()
                {
                    return false;
                }
                let mut ok = true;
                for_each_operand(&m.insts[o as usize].op, |arg| {
                    if ok {
                        ok &= can_remat_intra(
                            m,
                            effects,
                            allow_pred,
                            arg,
                            at_pos,
                            depth - 1,
                            is_leaf_live_at,
                            claimed,
                        );
                    }
                });
                ok
            }

            #[allow(clippy::too_many_arguments)]
            fn emit_intra(
                m: &Module,
                v: V,
                at_pos: usize,
                is_leaf_live_at: &dyn Fn(&Module, V, usize) -> bool,
                new_insts: &mut Vec<Inst>,
                new_strict: &mut Vec<u32>,
                inserts: &mut Vec<(usize, u32)>,
                cbv_at: &mut FxHashMap<(usize, u32), u32>,
                local_map: &mut FxHashMap<u32, u32>,
            ) -> V {
                if is_leaf_live_at(m, v, at_pos) {
                    return v;
                }
                let V::Inst(o) = v else {
                    return v;
                };
                if let Some(&cid) = local_map.get(&o) {
                    return V::Inst(cid);
                }
                if m.is_pressure_remat_cbv_load(o)
                    && let Some(&cid) = cbv_at.get(&(at_pos, o))
                {
                    local_map.insert(o, cid);
                    return V::Inst(cid);
                }
                let mut op = m.insts[o as usize].op.clone();
                let mut orig_ops = Vec::new();
                for_each_operand(&op, |arg| orig_ops.push(arg));
                let mapped: Vec<V> = orig_ops
                    .into_iter()
                    .map(|arg| {
                        emit_intra(
                            m,
                            arg,
                            at_pos,
                            is_leaf_live_at,
                            new_insts,
                            new_strict,
                            inserts,
                            cbv_at,
                            local_map,
                        )
                    })
                    .collect();
                let mut it = mapped.into_iter();
                super::opt::map_operands(&mut op, |_| it.next().expect("operand"));
                let cid = (m.insts.len() + new_insts.len()) as u32;
                new_insts.push(Inst {
                    ty: m.insts[o as usize].ty,
                    op,
                });
                if m.strict_insts.contains(&o) {
                    new_strict.push(cid);
                }
                inserts.push((at_pos, cid));
                if m.is_pressure_remat_cbv_load(o) {
                    cbv_at.insert((at_pos, o), cid);
                }
                local_map.insert(o, cid);
                V::Inst(cid)
            }

            let mut claimed: FxHashSet<u32> = FxHashSet::default();
            let mut new_insts: Vec<Inst> = Vec::new();
            let mut new_strict: Vec<u32> = Vec::new();
            let mut inserts: Vec<(usize, u32)> = Vec::new();
            let mut cbv_at: FxHashMap<(usize, u32), u32> = FxHashMap::default();
            let mut rewrites: Vec<(usize, u32, u32)> = Vec::new(); // (from_pos, orig, clone)

            for &id in &self.blocks[b].body {
                if p.is_live_out(b, id) || self.is_pressure_remat_cbv_load(id) {
                    continue;
                }
                if self.pressure_remat_budget(&effects, id, allow_pred).is_none() {
                    continue;
                }
                let Some(us) = uses_in_b.get(&id) else {
                    continue;
                };
                if us.len() < 2 {
                    continue;
                }
                let mut op_claimed = false;
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(o) = v
                        && claimed.contains(&o)
                    {
                        op_claimed = true;
                    }
                });
                if op_claimed {
                    continue;
                }
                // Find an intra-block live-range gap spanning a high-pressure peak.
                let mut split_pos = None;
                for pair in us.windows(2) {
                    let (prev_u, next_u) = (pair[0], pair[1]);
                    if next_u >= prev_u + MIN_GAP
                        && pts[prev_u + 1..=next_u]
                            .iter()
                            .any(|&v| v >= threshold_half)
                    {
                        split_pos = Some(next_u);
                        break;
                    }
                }
                let Some(at_pos) = split_pos else {
                    continue;
                };
                let mut ops_ok = true;
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if ops_ok {
                        ops_ok &= can_remat_intra(
                            self,
                            &effects,
                            allow_pred,
                            v,
                            at_pos,
                            MAX_CHAIN_DEPTH,
                            &is_leaf_live_at,
                            &claimed,
                        );
                    }
                });
                if !ops_ok {
                    continue;
                }
                claimed.insert(id);
                let mut local_map: FxHashMap<u32, u32> = FxHashMap::default();
                let mut op = self.insts[id as usize].op.clone();
                let mut orig_ops = Vec::new();
                for_each_operand(&op, |arg| orig_ops.push(arg));
                let mapped: Vec<V> = orig_ops
                    .into_iter()
                    .map(|arg| {
                        emit_intra(
                            self,
                            arg,
                            at_pos,
                            &is_leaf_live_at,
                            &mut new_insts,
                            &mut new_strict,
                            &mut inserts,
                            &mut cbv_at,
                            &mut local_map,
                        )
                    })
                    .collect();
                let mut it = mapped.into_iter();
                super::opt::map_operands(&mut op, |_| it.next().expect("operand"));
                let cid = (self.insts.len() + new_insts.len()) as u32;
                new_insts.push(Inst {
                    ty: self.insts[id as usize].ty,
                    op,
                });
                if self.strict_insts.contains(&id) {
                    new_strict.push(cid);
                }
                inserts.push((at_pos, cid));
                rewrites.push((at_pos, id, cid));
                made += 1;
            }

            if new_insts.is_empty() {
                continue;
            }
            self.insts.extend(new_insts);
            self.strict_insts.extend(new_strict);

            for &(from_pos, orig, cid) in &rewrites {
                for &u in &self.blocks[b].body[from_pos..] {
                    super::opt::map_operands(&mut self.insts[u as usize].op, |v| {
                        if v == V::Inst(orig) { V::Inst(cid) } else { v }
                    });
                }
                if let Some(Term::CondBr(V::Inst(x), t, f)) = self.blocks[b].term
                    && x == orig
                {
                    self.blocks[b].term = Some(Term::CondBr(V::Inst(cid), t, f));
                }
            }
            inserts.sort_by_key(|&(pos, _)| pos);
            let old = std::mem::take(&mut self.blocks[b].body);
            let mut body = Vec::with_capacity(old.len() + inserts.len());
            let mut it = inserts.into_iter().peekable();
            for (pos, &inst_id) in old.iter().enumerate() {
                while let Some(&(ins_pos, cid)) = it.peek() {
                    if ins_pos > pos {
                        break;
                    }
                    body.push(cid);
                    it.next();
                }
                body.push(inst_id);
            }
            body.extend(it.map(|(_, cid)| cid));
            self.blocks[b].body = body;
        }
        made
    }
}

/// Summary of one [`Module::pressure_remat`] run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PressureRematStats {
    pub initial_peak_scalars: usize,
    pub final_peak_scalars: usize,
    pub remat_cross_block: u32,
    pub remat_intra_block: u32,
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

    #[test]
    fn pressure_remat_reduces_peak_scalars_for_cbv_ubfe_fptrunc_and_half_unpack() {
        // Low-pressure fast-exit (< 56 scalars): untouched.
        let (mut low, _) = module();
        let before = low.write();
        let st_low = low.pressure_remat(56);
        assert_eq!(st_low.remat_cross_block + st_low.remat_intra_block, 0);
        assert_eq!(low.write(), before);

        // High-pressure synthetic shader:
        // `entry` produces:
        //   - 8 host CBV lanes (cb0 rows 0..2, 4 lanes each = 8 scalars)
        //   - 4 Ubfe bit-extracts from `packed_base`
        //   - 4 FpTrunc (with one marked `strict_insts`) + 2 FpExt
        //   - 4 `legacyF16ToF32` half unpacks from `packed_base`
        // All 22 values are read BOTH in `entry` (so sinking cannot move them!) AND in `use_blk`,
        // separated by a 45-scalar `hot` middle block!
        // Peak starts at >= 69 scalars; pressure_remat clones all 22 into `use_blk`, dropping peak by 20+!
        let mut s = crate::emit::shader::Shader::new(false);
        let entry = s.entry;
        let hot = s.m.new_block();
        let use_blk = s.m.new_block();
        let f16t = s.m.half();
        let cbv_h = s.root_cbv_handle(0);
        let cbuf_ret_f32 = s.m.named_struct("dx.types.CBufRet.f32", vec![s.t.f32; 4]);
        let ptr_i = s.m.global("gi", s.t.i32, 3);
        let ptr_f = s.m.global("gf", s.t.f32, 3);
        let ptr_h = s.m.global("gh", f16t, 3);

        let packed_base = s.m.load(entry, ptr_i);
        let f_base = s.m.load(entry, ptr_f);
        let h_base = s.m.load(entry, ptr_h);

        let mut cbv_lanes = Vec::new();
        for row in 0..2u32 {
            let r = s.m.i32(row);
            let cb = s.op(
                entry,
                "cbufferLoadLegacy.f32",
                Attr::ReadOnly,
                cbuf_ret_f32,
                59,
                &[cbv_h, r],
            );
            for lane in 0..4u32 {
                let x = s.m.extract(entry, cb, lane);
                s.m.store(entry, ptr_f, x);
                cbv_lanes.push(x);
            }
        }
        let mut bit_extracts = Vec::new();
        for k in 0..4u32 {
            let w = s.m.i32(8);
            let off = s.m.i32(k * 8);
            let u = s.op(
                entry,
                "tertiary.i32",
                Attr::ReadNone,
                s.t.i32,
                52,
                &[w, off, packed_base],
            );
            s.m.store(entry, ptr_i, u);
            bit_extracts.push(u);
        }
        let mut fp_convs = Vec::new();
        for k in 0..4u32 {
            let ht = s.m.cast(entry, Cast::FpTrunc, f_base, f16t);
            if k == 0
                && let V::Inst(hid) = ht
            {
                s.m.strict_insts.push(hid);
            }
            s.m.store(entry, ptr_h, ht);
            fp_convs.push(ht);
        }
        let fe = s.m.cast(entry, Cast::FpExt, h_base, s.t.f32);
        s.m.store(entry, ptr_f, fe);

        let mut half_unpacks = Vec::new();
        for k in 0..4u32 {
            let sh = s.m.i32((k % 2) * 16);
            let src = if k % 2 == 0 {
                packed_base
            } else {
                s.m.bin(entry, Bin::LShr, packed_base, sh)
            };
            let u = s.op(entry, "legacyF16ToF32", Attr::ReadNone, s.t.f32, 131, &[src]);
            s.m.store(entry, ptr_f, u);
            half_unpacks.push(u);
        }
        s.m.terminate(entry, Term::Br(hot));

        // 45 live temporaries in `hot` push peak well past 56 scalars.
        let pads: Vec<V> = (0..45).map(|_| s.m.load(hot, ptr_i)).collect();
        for &p in &pads {
            s.m.store(hot, ptr_i, p);
        }
        s.m.terminate(hot, Term::Br(use_blk));

        // `use_blk` keeps bases live and reads all 21 rematerializable values.
        s.m.store(use_blk, ptr_i, packed_base);
        s.m.store(use_blk, ptr_f, f_base);
        s.m.store(use_blk, ptr_h, h_base);
        for &v in &cbv_lanes {
            s.m.store(use_blk, ptr_f, v);
        }
        for &v in &bit_extracts {
            s.m.store(use_blk, ptr_i, v);
        }
        for &v in &fp_convs {
            s.m.store(use_blk, ptr_h, v);
        }
        s.m.store(use_blk, ptr_f, fe);
        for &v in &half_unpacks {
            s.m.store(use_blk, ptr_f, v);
        }
        s.m.terminate(use_blk, Term::Ret);

        let st = s.m.pressure_remat(56);
        s.m.verify().expect("valid SSA after pressure_remat");
        assert!(
            st.initial_peak_scalars >= 64,
            "expected >= 64 initial peak scalars, got {st:?}"
        );
        assert!(
            st.final_peak_scalars <= st.initial_peak_scalars - 16,
            "expected >= 16-scalar peak reduction, got {st:?}"
        );
        assert!(
            st.remat_cross_block >= 17,
            "expected CBV lanes, Ubfe, FpTrunc, FpExt, and legacyF16ToF32 rematted: {st:?}"
        );
        // Verify cloned `FpTrunc` preserved `strict_insts` membership!
        let cloned_strict_trunc = s.m.blocks[use_blk]
            .body
            .iter()
            .copied()
            .any(|id| matches!(s.m.insts[id as usize].op, Op::Cast(Cast::FpTrunc, _)) && s.m.strict_insts.contains(&id));
        assert!(
            cloned_strict_trunc,
            "cloned strict FpTrunc must preserve strict_insts membership"
        );
        // Verify the 4 extracts of each CBV row shared 1 deduplicated CBV load per row (2 total, not 8)!
        let cbv_in_use = s.m.blocks[use_blk]
            .body
            .iter()
            .filter(|&&id| {
                matches!(&s.m.insts[id as usize].op, Op::Call(f, _) if s.m.funcs[*f as usize].name == "dx.op.cbufferLoadLegacy.f32")
            })
            .count();
        assert_eq!(cbv_in_use, 2, "4 lanes per row must share 1 deduplicated CBV load");
    }

    #[test]
    fn pressure_remat_never_clones_into_deeper_loop_or_writable_space2_cbv() {
        let mut s = crate::emit::shader::Shader::new(false);
        let entry = s.entry;
        let lp = s.m.new_block();
        let exit = s.m.new_block();
        let ptr_i = s.m.global("gi", s.t.i32, 3);
        let ptr_f = s.m.global("gf", s.t.f32, 3);
        let cbv_h = s.root_cbv_handle(0);
        let cbuf_ret_f32 = s.m.named_struct("dx.types.CBufRet.f32", vec![s.t.f32; 4]);
        let r0 = s.m.i32(0);
        let cb = s.op(
            entry,
            "cbufferLoadLegacy.f32",
            Attr::ReadOnly,
            cbuf_ret_f32,
            59,
            &[cbv_h, r0],
        );
        let c0 = s.m.extract(entry, cb, 0);
        // Also build a guest `space == 2` CBV handle (must NOT be rematerialized!).
        let i8t = s.m.int(8);
        let bind_ty = s.m.named_struct("dx.types.ResBind", vec![s.t.i32, s.t.i32, s.t.i32, i8t]);
        let k0 = s.m.i32(0);
        let k2 = s.m.i32(2);
        let cls2 = s.m.i8(2);
        let bind_sp2 = s.m.aggregate(bind_ty, &[k0, k0, k2, cls2]);
        let no = s.m.bool(false);
        let h_sp2 = s.op(
            entry,
            "createHandleFromBinding",
            Attr::ReadNone,
            s.t.handle,
            217,
            &[bind_sp2, k0, no],
        );
        let cb_sp2 = s.op(
            entry,
            "cbufferLoadLegacy.f32",
            Attr::ReadOnly,
            cbuf_ret_f32,
            59,
            &[h_sp2, r0],
        );
        let c_sp2 = s.m.extract(entry, cb_sp2, 0);
        let pads: Vec<V> = (0..60).map(|_| s.m.load(entry, ptr_i)).collect();
        s.m.terminate(entry, Term::Br(lp));

        // Loop body reads `c0` (must NOT clone into loop!).
        let k1 = s.m.i32(1);
        let k8 = s.m.i32(8);
        let iv = s.m.phi(lp, s.t.i32);
        s.m.store(lp, ptr_f, c0);
        let next = s.m.bin(lp, Bin::Add, iv, k1);
        let cont = s.m.cmp(lp, pred::IULT, next, k8);
        s.m.set_phi(iv, vec![(k0, entry), (next, lp)]);
        s.m.terminate(lp, Term::CondBr(cont, lp, exit));

        // Exit reads `c_sp2` (same loop depth 0, but space == 2 CBV must NOT remat!) and pads.
        s.m.store(exit, ptr_f, c_sp2);
        for &p in &pads {
            s.m.store(exit, ptr_i, p);
        }
        s.m.terminate(exit, Term::Ret);

        let st = s.m.pressure_remat(56);
        s.m.verify().expect("valid SSA after guarded pressure_remat");
        assert_eq!(st.remat_cross_block, 0, "must refuse deeper loop and space-2 CBV: {st:?}");
    }

    #[test]
    fn pressure_remat_breaks_intra_block_long_live_range() {
        let mut s = crate::emit::shader::Shader::new(false);
        let b = s.entry;
        let ptr_i = s.m.global("gi", s.t.i32, 3);
        let ptr_f = s.m.global("gf", s.t.f32, 3);
        let cbv_h = s.root_cbv_handle(0);
        let cbuf_ret_f32 = s.m.named_struct("dx.types.CBufRet.f32", vec![s.t.f32; 4]);
        let r0 = s.m.i32(0);
        let cb = s.op(
            b,
            "cbufferLoadLegacy.f32",
            Attr::ReadOnly,
            cbuf_ret_f32,
            59,
            &[cbv_h, r0],
        );
        let lanes: Vec<V> = (0..4u32).map(|k| s.m.extract(b, cb, k)).collect();
        // Early uses at top of block.
        for &v in &lanes {
            s.m.store(b, ptr_f, v);
        }
        // High-pressure middle region inside the same single block (56 simultaneous live scalars!).
        let pads: Vec<V> = (0..56).map(|_| s.m.load(b, ptr_i)).collect();
        for &p in &pads {
            s.m.store(b, ptr_i, p);
        }
        // Late uses after the peak.
        for &v in &lanes {
            s.m.store(b, ptr_f, v);
        }
        s.m.terminate(b, Term::Ret);

        let st = s.m.pressure_remat(56);
        s.m.verify().expect("valid SSA after intra-block pressure_remat");
        assert!(
            st.remat_intra_block >= 4,
            "all 4 CBV lanes should rematerialize across the intra-block peak: {st:?}"
        );
        assert!(
            st.final_peak_scalars < st.initial_peak_scalars,
            "intra-block remat must lower peak live scalars: {st:?}"
        );
    }
}
