//! Wave-uniform select-cone branch gating (`RAVANA_SKIP_GATES` / `LARP_SKIP_GATES`,
//! `46-ravana` `ce508937`, `Sandakelum Senevirathna`, GPL-3.0-or-later).
//!
//! A run of selects on one condition whose chosen side is the only use of a pure
//! cone of work before them (texture/buffer/cbuffer loads + pure arithmetic) is
//! moved into a new block guarded by `WaveActiveAnyTrue(cond)` (or `!cond` for
//! the false side). The selects stay inside so each lane of a mixed wave still
//! picks its own side, and phis join the results after.
//!
//! Strictly excluded from pixel shaders because `WaveActiveAnyTrue` omits helper
//! lanes that quad derivatives read.

use std::collections::{HashMap, HashSet};

use super::opt::Effect;
use super::{
    Attr, Bin, Block, Const, Inst, Module, Op, Term, Ty, TypeDef, V, for_each_operand, successors,
};

/// The most selects on one condition a gate takes.
const MOST_SELECTS: usize = 16;

/// How many instructions before its selects a gate looks back through for work.
const MOST_LOOKED: usize = 192;

/// The most gates a program takes.
const MOST_GATES: usize = 16;

/// The most blocks a program may have for gates to be looked for in it.
const MOST_BLOCKS: usize = 2048;

/// The least weight of work a gate steps over.
const LEAST_WEIGHT: u32 = 24;

/// The least instructions of work that samples no texture a gate steps over,
/// unless it reads memory [`LEAST_READS`] times.
const LEAST_PLAIN: usize = 18;

/// The least reads of memory of work that samples no texture and is shorter
/// than [`LEAST_PLAIN`] a gate steps over.
const LEAST_READS: u32 = 3;

/// DXIL opcodes a gate may move, each with its weight and what it reads.
const MOVABLE: [(u64, u32, Reads); 37] = [
    (62, 10, Reads::Texture), // SampleLevel
    (63, 10, Reads::Texture), // SampleGrad
    (65, 10, Reads::Texture), // SampleCmpLevelZero
    (66, 10, Reads::Texture), // TextureLoad
    (73, 10, Reads::Texture), // TextureGather
    (74, 10, Reads::Texture), // TextureGatherCmp
    (68, 4, Reads::Memory),   // BufferLoad
    (139, 4, Reads::Memory),  // RawBufferLoad
    (59, 2, Reads::Memory),   // CBufferLoadLegacy
    (46, 2, Reads::Nothing),  // FMad
    (47, 2, Reads::Nothing),  // Fma
    (12, 2, Reads::Nothing),  // Cos
    (13, 2, Reads::Nothing),  // Sin
    (21, 2, Reads::Nothing),  // Exp
    (23, 2, Reads::Nothing),  // Log
    (24, 2, Reads::Nothing),  // Sqrt
    (25, 2, Reads::Nothing),  // Rsqrt
    (6, 1, Reads::Nothing),   // FAbs
    (7, 1, Reads::Nothing),   // Saturate
    (8, 1, Reads::Nothing),   // IsNaN
    (9, 1, Reads::Nothing),   // IsInf
    (22, 1, Reads::Nothing),  // Frc
    (26, 1, Reads::Nothing),  // RoundNe
    (27, 1, Reads::Nothing),  // RoundNi
    (28, 1, Reads::Nothing),  // RoundPi
    (29, 1, Reads::Nothing),  // RoundZ
    (30, 1, Reads::Nothing),  // Bfrev
    (31, 1, Reads::Nothing),  // Countbits
    (32, 1, Reads::Nothing),  // FirstbitLo
    (33, 1, Reads::Nothing),  // FirstbitHi
    (34, 1, Reads::Nothing),  // FirstbitSHi
    (35, 1, Reads::Nothing),  // FMax
    (36, 1, Reads::Nothing),  // FMin
    (37, 1, Reads::Nothing),  // IMax
    (38, 1, Reads::Nothing),  // IMin
    (39, 1, Reads::Nothing),  // UMax
    (40, 1, Reads::Nothing),  // UMin
];

/// Low-cost DXIL opcodes a gate may move with weight 1.
const LIGHT: [u64; 8] = [
    101, // MakeDouble
    102, // SplitDouble
    130, // LegacyF32ToF16
    131, // LegacyF16ToF32
    72,  // GetDimensions
    216, // AnnotateHandle
    217, // CreateHandleFromBinding
    218, // CreateHandleFromHeap
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reads {
    Nothing,
    Texture,
    Memory,
}

#[derive(Debug)]
struct Gate {
    block: usize,
    start: usize,
    end: usize,
    condition: V,
    taken: bool,
    work: Vec<u32>,
    weight: u32,
}

impl Module {
    /// Hoists pure select-guarded work cones behind `dx.op.waveAnyTrue` in
    /// non-pixel shaders (`MOST_GATES` max, modules `<= MOST_BLOCKS` blocks).
    /// Returns how many gates were inserted.
    pub(crate) fn skip_gates(&mut self) -> usize {
        self.skip_gates_inner(false)
    }

    /// Pixel-stage variant (`LARP_PS_UNIFORM_SKIP=1`, default OFF): gates only on predicates
    /// provably uniform across all lanes including helper lanes, branching directly without
    /// `dx.op.waveAnyTrue` (`20-tequila` `960efe5`, W11D-9a).
    pub(crate) fn skip_gates_pixel_uniform(&mut self) -> usize {
        self.skip_gates_inner(true)
    }

    fn skip_gates_inner(&mut self, pixel_uniform_only: bool) -> usize {
        if self.blocks.is_empty() || self.blocks.len() > MOST_BLOCKS {
            return 0;
        }
        let effects = self.effects();
        let reads = self.gate_use_counts();
        let mut made = 0usize;
        let orig_blocks = self.blocks.len();
        for block in 0..orig_blocks {
            if made == MOST_GATES {
                break;
            }
            if self.blocks[block].term.is_none() {
                continue;
            }
            if let Some(gate) =
                self.heaviest_gate(block, &reads, &effects, pixel_uniform_only)
            {
                self.split_gate(gate, !pixel_uniform_only);
                made += 1;
            }
        }
        made
    }

    /// True if `v` is provably uniform across a pixel quad/wave including helper lanes:
    /// non-undef constants, cbuffer loads, resource sizes, handles with uniform indices, and
    /// pure lane-local math (`unary.f32` op `6..=29` only — never `wave*`, `quad*`, `undef`,
    /// derivatives, or interpolated inputs).
    fn helper_inclusive_uniform(&self, v: V, depth: u8) -> bool {
        if depth == 0 {
            return false;
        }
        let next = depth - 1;
        match v {
            V::Const(c) => !matches!(self.consts.get(c as usize), Some((_, Const::Undef))),
            V::Global(_) | V::Func(_) => true,
            V::Inst(i) => match &self.insts[i as usize].op {
                Op::Bin(_, a, b) | Op::Cmp(_, a, b) => {
                    self.helper_inclusive_uniform(*a, next)
                        && self.helper_inclusive_uniform(*b, next)
                }
                Op::Cast(_, a) => self.helper_inclusive_uniform(*a, next),
                Op::Select(c, a, b) => [*c, *a, *b]
                    .iter()
                    .all(|&x| self.helper_inclusive_uniform(x, next)),
                Op::Extract(agg, _) => self.helper_inclusive_uniform(*agg, next),
                Op::Call(f, args) => {
                    let func = &self.funcs[*f as usize];
                    let short = func.name.strip_prefix("dx.op.").unwrap_or(&func.name);
                    if short.starts_with("wave") || short.starts_with("quad") {
                        return false;
                    }
                    if short == "unary.f32" {
                        let op = args.first().and_then(|&v| self.int_value(v));
                        return matches!(op, Some(6..=29))
                            && args
                                .get(1)
                                .is_some_and(|&a| self.helper_inclusive_uniform(a, next));
                    }
                    if short.starts_with("cbufferLoadLegacy.") {
                        return args.get(1).is_some_and(|&h| self.helper_inclusive_uniform(h, next))
                            && args
                                .get(2)
                                .is_some_and(|&r| self.helper_inclusive_uniform(r, next));
                    }
                    if short == "createHandleFromBinding" {
                        return args
                            .get(2)
                            .is_some_and(|&idx| self.helper_inclusive_uniform(idx, next));
                    }
                    if short == "createHandleFromHeap" {
                        return args
                            .get(1)
                            .is_some_and(|&idx| self.helper_inclusive_uniform(idx, next));
                    }
                    if short == "annotateHandle" {
                        return args
                            .get(1)
                            .is_some_and(|&h| self.helper_inclusive_uniform(h, next));
                    }
                    if short == "getDimensions" {
                        return args
                            .iter()
                            .skip(1)
                            .all(|&a| self.helper_inclusive_uniform(a, next));
                    }
                    if matches!(short, "binary.i32" | "binary.f32" | "tertiary.i32" | "tertiary.f32")
                    {
                        return args
                            .iter()
                            .skip(1)
                            .all(|&a| self.helper_inclusive_uniform(a, next));
                    }
                    false
                }
                _ => false,
            },
        }
    }

    fn gate_use_counts(&self) -> Vec<u32> {
        let mut reads = vec![0u32; self.insts.len()];
        let mut count = |value: V| {
            if let V::Inst(at) = value
                && let Some(slot) = reads.get_mut(at as usize)
            {
                *slot = slot.saturating_add(1);
            }
        };
        for blk in &self.blocks {
            for &at in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[at as usize].op, &mut count);
            }
            if let Some(Term::CondBr(cond, ..)) = blk.term {
                count(cond);
            }
        }
        reads
    }

    fn gate_joinable(&self, at: u32) -> bool {
        matches!(
            self.types.get(self.insts[at as usize].ty.0 as usize),
            Some(TypeDef::Int(_) | TypeDef::Half | TypeDef::Float | TypeDef::Double)
        )
    }

    fn heaviest_gate(
        &self,
        block: usize,
        reads: &[u32],
        effects: &[Effect],
        pixel_uniform_only: bool,
    ) -> Option<Gate> {
        let body = &self.blocks[block].body;
        let mut best: Option<Gate> = None;
        let mut start = 0usize;
        while start < body.len() {
            let Op::Select(condition @ V::Inst(_), ..) = self.insts[body[start] as usize].op
            else {
                start += 1;
                continue;
            };
            let mut end = start + 1;
            while end < body.len()
                && end - start < MOST_SELECTS
                && matches!(
                    self.insts[body[end] as usize].op,
                    Op::Select(other, ..) if other == condition
                )
            {
                end += 1;
            }
            if (!pixel_uniform_only || self.helper_inclusive_uniform(condition, 24))
                && body[start..end].iter().all(|&at| self.gate_joinable(at))
            {
                for taken in [true, false] {
                    let Some((work, weight)) =
                        self.gate_work(block, (start, end), taken, reads, effects)
                    else {
                        continue;
                    };
                    if best.as_ref().is_none_or(|g| weight > g.weight) {
                        best = Some(Gate {
                            block,
                            start,
                            end,
                            condition,
                            taken,
                            work,
                            weight,
                        });
                    }
                }
            }
            start = end;
        }
        best
    }

    fn gate_movable(&self, at: u32, effects: &[Effect]) -> Option<(u32, Reads)> {
        let inst = &self.insts[at as usize];
        match &inst.op {
            Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, ..) => Some((2, Reads::Nothing)),
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Extract(..) | Op::Select(..) => {
                Some((1, Reads::Nothing))
            }
            Op::Call(f, args) => {
                let eff = effects.get(*f as usize).copied().unwrap_or(Effect::Writes);
                if eff == Effect::Writes {
                    return None;
                }
                let fname = self.funcs.get(*f as usize).map_or("", |fn_| fn_.name.as_str());
                let short = fname.strip_prefix("dx.op.").unwrap_or(fname);
                if short.starts_with("wave") || short.starts_with("quad") {
                    return None;
                }
                let (_, code) = self.int_k(*args.first()?)?;
                // Never move UAV loads across a wave gate (conservative: only read-only SRVs/CBVs/textures).
                if matches!(code, 66 | 68 | 139)
                    && args.get(1).is_some_and(|&h| self.is_uav_handle(h))
                {
                    return None;
                }
                if LIGHT.contains(&code) {
                    return Some((1, Reads::Nothing));
                }
                MOVABLE
                    .iter()
                    .find(|&&(op, ..)| op == code)
                    .map(|&(_, weight, reads)| (weight, reads))
            }
            _ => None,
        }
    }

    fn gate_work(
        &self,
        block: usize,
        (start, end): (usize, usize),
        taken: bool,
        reads: &[u32],
        effects: &[Effect],
    ) -> Option<(Vec<u32>, u32)> {
        let body = &self.blocks[block].body;
        let run = &body[start..end];
        let mut wanted: HashMap<u32, u32> = HashMap::new();
        for &at in run {
            let Op::Select(_, if_true, if_false) = self.insts[at as usize].op else {
                return None;
            };
            let within = |v: V| matches!(v, V::Inst(r) if run.contains(&r));
            if within(if_true) || within(if_false) {
                return None;
            }
            if let V::Inst(chosen) = if taken { if_true } else { if_false } {
                *wanted.entry(chosen).or_default() += 1;
            }
        }
        let mut work = Vec::new();
        let (mut weight, mut textures, mut memory) = (0u32, 0u32, 0u32);
        for &at in body[..start].iter().rev().take(MOST_LOOKED) {
            let Some((cost, read)) = self.gate_movable(at, effects) else {
                break;
            };
            if wanted.get(&at).copied() != reads.get(at as usize).copied() {
                continue;
            }
            work.push(at);
            weight = weight.saturating_add(cost);
            textures += u32::from(read == Reads::Texture);
            memory += u32::from(read != Reads::Nothing);
            for_each_operand(&self.insts[at as usize].op, |v| {
                if let V::Inst(r) = v {
                    *wanted.entry(r).or_default() += 1;
                }
            });
        }
        let worth = weight >= LEAST_WEIGHT
            && (textures > 0 || memory >= LEAST_READS || work.len() >= LEAST_PLAIN);
        worth.then(|| {
            work.reverse();
            (work, weight)
        })
    }

    fn append_gate_inst(&mut self, block: usize, ty: Ty, op: Op) -> V {
        let at = self.insts.len() as u32;
        self.insts.push(Inst { ty, op });
        self.blocks[block].body.push(at);
        V::Inst(at)
    }

    fn split_gate(&mut self, gate: Gate, use_wave_vote: bool) {
        let here = gate.block;
        let inside = self.blocks.len();
        self.blocks.push(Block::default());
        let after = self.blocks.len();
        self.blocks.push(Block::default());

        let mut body = std::mem::take(&mut self.blocks[here].body);
        let later = body.split_off(gate.end);
        let selects = body.split_off(gate.start);
        let moved: HashSet<u32> = gate.work.iter().copied().collect();
        body.retain(|at| !moved.contains(at));
        self.blocks[here].body = body;
        self.blocks[inside].body = gate.work;

        let term = self.blocks[here].term.take();
        let mut succs: Vec<usize> = successors(term).to_vec();
        succs.sort_unstable();
        succs.dedup();
        for succ in succs {
            for &phi_id in &self.blocks[succ].phis {
                if let Op::Phi(incoming) = &mut self.insts[phi_id as usize].op {
                    for (_, from) in incoming.iter_mut().filter(|(_, from)| *from == here) {
                        *from = after;
                    }
                }
            }
        }
        self.blocks[after].term = term;

        let side = if gate.taken {
            gate.condition
        } else {
            let truth = self.bool(true);
            self.bin(here, Bin::Xor, gate.condition, truth)
        };
        let branch_cond = if use_wave_vote {
            let i1t = self.int(1);
            let i32t = self.int(32);
            let fty = self.func_ty(i1t, vec![i32t, i1t]);
            self.ptr(fty);
            let vote = self.function("dx.op.waveAnyTrue", fty, Some(Attr::NoUnwind), false);
            let op113 = self.i32(113);
            self.call(here, vote, vec![op113, side])
        } else {
            side
        };
        self.terminate(here, Term::CondBr(branch_cond, inside, after));

        for &at in &selects {
            let Inst { ty, op } = self.insts[at as usize].clone();
            let Op::Select(condition, if_true, if_false) = op else {
                continue;
            };
            let chosen = self.append_gate_inst(inside, ty, Op::Select(condition, if_true, if_false));
            let skipped = if gate.taken { if_false } else { if_true };
            self.insts[at as usize].op = Op::Phi(vec![(chosen, inside), (skipped, here)]);
        }
        self.terminate(inside, Term::Br(after));
        self.blocks[after].phis = selects;
        self.blocks[after].body = later;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::pred;

    fn base() -> (Module, usize) {
        let mut m = Module::default();
        let void = m.void();
        let ty = m.func_ty(void, vec![]);
        m.ptr(ty);
        m.function("main", ty, None, true);
        let b = m.new_block();
        (m, b)
    }

    #[test]
    fn heavy_select_cone_moves_behind_wave_any_true() {
        let (mut m, b) = base();
        let i32t = m.int(32);
        let f32t = m.float();
        let i8t = m.int(8);
        let i8p = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(ann_ty);
        let ann_fn = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(load_ty);
        let load_fn = m.function("dx.op.rawBufferLoad.f32", load_ty, Some(Attr::ReadOnly), false);
        let tid_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(tid_ty);
        let tid_fn = m.function("dx.op.flattenedThreadIdInGroup.i32", tid_ty, Some(Attr::ReadNone), false);

        let (op96, op139, op216, zero, one, four, k11) = (
            m.i32(96),
            m.i32(139),
            m.i32(216),
            m.i32(0),
            m.i32(1),
            m.i32(4),
            m.i32(11),
        );
        let (mask1, undef_h, undef_i, fzero) = (m.i8(1), m.undef(handle_ty), m.undef(i32t), m.f32(0));
        let props = m.aggregate(props_ty, &[k11, zero]);
        let h = m.call(b, ann_fn, vec![op216, undef_h, props]);
        let tid = m.call(b, tid_fn, vec![op96]);
        let cond = m.cmp(b, pred::IUGT, tid, one);

        // Build a heavy cone (6 SRV loads = weight 24 + extracts + adds) feeding only the true arm.
        let mut acc = fzero;
        for k in 0..6u32 {
            let off = m.i32(k * 4);
            let r = m.call(b, load_fn, vec![op139, h, off, undef_i, mask1, four]);
            let x = m.extract(b, r, 0);
            acc = m.bin(b, Bin::Add, acc, x);
        }
        let sel = m.select(b, cond, acc, fzero);
        let arr = m.array(64, f32t);
        let lds = m.global("lds", arr, 3);
        let p = m.element(b, lds, tid);
        m.store(b, p, sel);
        m.terminate(b, Term::Ret);

        let made = m.skip_gates();
        assert_eq!(made, 1);
        assert_eq!(m.blocks.len(), 3);
        assert!(
            m.blocks[b]
                .body
                .iter()
                .any(|&i| matches!(m.insts[i as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.waveAnyTrue"))
        );
        let inside_loads = m.blocks[1]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.rawBufferLoad.f32"))
            .count();
        assert_eq!(inside_loads, 6);
        m.write();
    }

    #[test]
    fn side_effect_stops_gate_cone_and_outside_use_stays() {
        let (mut m, b) = base();
        let i32t = m.int(32);
        let f32t = m.float();
        let void = m.void();
        let arr = m.array(64, f32t);
        let lds = m.global("lds", arr, 3);
        let bty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(bty);
        let bar = m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
        let tid_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(tid_ty);
        let tid_fn = m.function("dx.op.flattenedThreadIdInGroup.i32", tid_ty, Some(Attr::ReadNone), false);

        let (op80, op96, m9, one, fone, fzero) = (
            m.i32(80),
            m.i32(96),
            m.i32(9),
            m.i32(1),
            m.f32(1.0f32.to_bits()),
            m.f32(0),
        );
        let tid = m.call(b, tid_fn, vec![op96]);
        let cond = m.cmp(b, pred::IUGT, tid, one);
        let mut acc = fone;
        for _ in 0..30 {
            acc = m.bin(b, Bin::Add, acc, fone);
        }
        // Barrier sits between the cone and the select -> must stop the cone.
        m.call(b, bar, vec![op80, m9]);
        let sel = m.select(b, cond, acc, fzero);
        let p = m.element(b, lds, tid);
        m.store(b, p, sel);
        m.terminate(b, Term::Ret);

        assert_eq!(m.skip_gates(), 0);
        m.write();
    }
}
