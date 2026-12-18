//! Loops that count to a literal: a loop whose one back edge is taken on a
//! compare of a counter with a constant, where the counter starts at a
//! constant and is stepped by a constant once a pass, ends after a number
//! of passes the code states. The lowering leaves the iteration limit
//! (`lower::LOOP_LIMIT`) off such a loop: the limit is for a loop whose end
//! depends on data, and it cut these short where the title counts past it
//! (three pixel programs that take 1,024 samples a pixel were left after
//! 128: a run's loop report).
//!
//! The shape, on the IR's values: the header has one back edge, from a
//! block that ends in `s_cbranch_scc0` or `s_cbranch_scc1`; SCC there is
//! made by `s_cmp_*` or `s_cmpk_*` (32 bits) of a value with a constant;
//! that value is one of the header's joins plus a constant (through
//! `s_add_*`, `s_sub_*`, `s_addk_i32` of constants and plain copies: a
//! loop the title's compiler unrolled steps its counter several times a
//! pass), and the join takes a constant from every entry and itself plus a
//! constant from the back edge. The values are SSA, so each is that
//! function of the join wherever its instruction stands in the loop; a
//! scalar instruction runs in every thread that reaches it
//! (`structure::Structured::guards`), so every thread makes the same
//! passes.

use super::bitcode::FxHashMap;

use crate::gfx10::{Fields, Operand};
use crate::ir::{Exit, Inst, Program, Reg, Value};

/// The most passes a count is followed for. A loop that counts further is
/// not told from one that does not end, and keeps the limit.
const FOLLOWED: u32 = 1 << 20;

#[derive(Clone, Copy)]
enum Rel {
    Eq,
    Ne,
    Gt,
    Ge,
    Lt,
    Le,
}

fn holds(rel: Rel, signed: bool, a: u32, b: u32) -> bool {
    let order = if signed { (a as i32).cmp(&(b as i32)) } else { a.cmp(&b) };
    match rel {
        Rel::Eq => order.is_eq(),
        Rel::Ne => order.is_ne(),
        Rel::Gt => order.is_gt(),
        Rel::Ge => order.is_ge(),
        Rel::Lt => order.is_lt(),
        Rel::Le => order.is_le(),
    }
}

fn immediate(op: Operand) -> Option<u32> {
    match op {
        // (the integers 0 to 64 and -1 to -16; not the floats and the flags)
        Operand::Const(c @ 128..=208) => crate::resource::inline(c),
        Operand::Literal(n) => Some(n),
        _ => None,
    }
}

fn immediate_half(op: Operand, half: u8) -> Option<u32> {
    match op {
        // 64-bit inline integer constants sign-extend into the high 32-bit half;
        // 32-bit inline literals zero-extend into the high 32-bit half (`02-larpcity` `4a7c61ec`).
        Operand::Const(c @ 128..=208) => {
            let v = crate::resource::inline(c)?;
            Some(if half == 0 { v } else { (v as i32 >> 31) as u32 })
        }
        Operand::Literal(n) => Some(if half == 0 { n } else { 0 }),
        _ => None,
    }
}

/// A 32-bit scalar compare of a register with a constant: the relation,
/// whether it is signed, the constant, and the register's value.
fn compare(inst: &Inst) -> Option<(Rel, bool, u32, Value)> {
    let name = inst.name();
    let (immediate_form, rest) = match name.strip_prefix("s_cmpk_") {
        Some(rest) => (true, rest),
        None => (false, name.strip_prefix("s_cmp_")?),
    };
    let (rel, ty) = rest.split_once('_')?;
    let signed = match ty {
        "i32" => true,
        "u32" => false,
        _ => return None,
    };
    let rel = match rel {
        "eq" => Rel::Eq,
        "lg" => Rel::Ne,
        "gt" => Rel::Gt,
        "ge" => Rel::Ge,
        "lt" => Rel::Lt,
        "le" => Rel::Le,
        _ => return None,
    };
    let Fields::Sop { src, imm, .. } = &inst.fields else { return None };
    let k = match (immediate_form, src.as_slice(), imm) {
        (true, [Operand::Scalar { dwords: 1, .. }], Some(k)) => {
            if signed {
                *k as i16 as i32 as u32
            } else {
                u32::from(*k)
            }
        }
        (false, [Operand::Scalar { dwords: 1, .. }, k], _) => immediate(*k)?,
        _ => return None,
    };
    let [(Reg::S(_), v)] = inst.reads.as_slice() else { return None };
    Some((rel, signed, k, *v))
}

/// A register stepped by a constant: the value stepped and the step.
fn stepped(inst: &Inst) -> Option<(Value, u32)> {
    let Fields::Sop { src, imm, .. } = &inst.fields else { return None };
    let [(Reg::S(_), from)] = inst.reads.as_slice() else { return None };
    let step = match (inst.name(), src.as_slice(), imm) {
        ("s_add_i32" | "s_add_u32", [Operand::Scalar { dwords: 1, .. }, k], _)
        | ("s_add_i32" | "s_add_u32", [k, Operand::Scalar { dwords: 1, .. }], _) => immediate(*k)?,
        ("s_sub_i32" | "s_sub_u32", [Operand::Scalar { dwords: 1, .. }, k], _) => immediate(*k)?.wrapping_neg(),
        ("s_addk_i32", [], Some(k)) => *k as i16 as i32 as u32,
        _ => return None,
    };
    (step != 0).then_some((*from, step))
}

/// A program's values by the instruction that makes each.
pub(super) struct Counted<'a> {
    p: &'a Program,
    made: FxHashMap<Value, (usize, usize)>,
}

impl<'a> Counted<'a> {
    pub(super) fn new(p: &'a Program) -> Self {
        let mut made = FxHashMap::default();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    made.insert(v, (b, i));
                }
            }
        }
        Self { p, made }
    }

    fn inst(&self, v: Value) -> Option<&'a Inst> {
        let &(b, i) = self.made.get(&v)?;
        Some(&self.p.blocks[b].insts[i])
    }

    /// `v`, or the value it is a plain copy of (`s_mov_b32` of a register).
    fn source(&self, mut v: Value) -> Value {
        for _ in 0..8 {
            let Some(inst) = self.inst(v) else { break };
            let Fields::Sop { src, .. } = &inst.fields else { break };
            let ("s_mov_b32", [Operand::Scalar { dwords: 1, .. }], [(Reg::S(_), from)]) =
                (inst.name(), src.as_slice(), inst.reads.as_slice())
            else {
                break;
            };
            v = *from;
        }
        v
    }

    /// `v` as a value plus a constant: the value under its constant steps
    /// and plain copies.
    fn plus(&self, v: Value) -> (Value, u32) {
        let (mut v, mut by) = (self.source(v), 0u32);
        for _ in 0..64 {
            let Some((from, step)) = self.inst(v).and_then(stepped) else { break };
            by = by.wrapping_add(step);
            v = self.source(from);
        }
        (v, by)
    }

    /// The constant `v` is, where one instruction says so.
    fn constant(&self, v: Value) -> Option<u32> {
        let inst = self.inst(self.source(v))?;
        let Fields::Sop { src, imm, .. } = &inst.fields else { return None };
        match (inst.name(), src.as_slice(), imm) {
            ("s_mov_b32", [k], _) => immediate(*k),
            ("s_movk_i32", [], Some(k)) => Some(*k as i16 as i32 as u32),
            _ => None,
        }
    }

    fn counter_bounds(&self, header: usize, at: usize, tested: Value) -> Option<(u32, u32, u32)> {
        let h = &self.p.blocks[header];
        // The join the test reads, and what the back edge gives it.
        let (join, ahead) = self.plus(tested);
        let join = h.phis.iter().find(|f| f.value == join)?;
        if join.args.len() != h.preds.len() {
            return None;
        }
        let (mut start, mut step) = (None, 0);
        for (i, &arg) in join.args.iter().enumerate() {
            if i == at {
                let (from, by) = self.plus(arg);
                if from != join.value || by == 0 {
                    return None;
                }
                step = by;
            } else {
                let c = self.constant(arg)?;
                if start.is_some_and(|s| s != c) {
                    return None;
                }
                start = Some(c);
            }
        }
        Some((start?, step, ahead))
    }

    /// The passes the loop at `header` makes each time it is entered, if it
    /// counts to a literal (the module's comment). `back` tells the
    /// header's predecessors that are back edges.
    pub(super) fn passes(&self, header: usize, back: impl Fn(usize) -> bool) -> Option<u32> {
        let h = &self.p.blocks[header];
        let mut latches = h.preds.iter().enumerate().filter(|&(_, &q)| back(q));
        let (at, &latch) = latches.next()?;
        if latches.next().is_some() {
            return None;
        }
        let l = &self.p.blocks[latch];
        let Exit::Branch { taken, not_taken } = l.exit else { return None };
        if (taken == header) == (not_taken == header) {
            return None;
        }
        let branch = l.insts.last()?;
        if let Some(on) = match branch.name() {
            "s_cbranch_scc1" => Some(true),
            "s_cbranch_scc0" => Some(false),
            _ => None,
        } && let Some(scc) = branch.reads.iter().find(|r| r.0 == Reg::Scc).map(|r| r.1)
            && let Some((rel, signed, k, tested)) = self.inst(scc).and_then(compare)
            && let Some((start, step, ahead)) = self.counter_bounds(header, at, tested)
        {
            // The back edge is taken while the compare gives this.
            let stays = on == (taken == header);
            let mut c = start;
            for n in 1..=FOLLOWED {
                if holds(rel, signed, c.wrapping_add(ahead), k) != stays {
                    return Some(n);
                }
                c = c.wrapping_add(step);
            }
            return None;
        }
        self.mask_terminated_passes(header, at, branch, taken == header)
    }

    /// Recognizes loops terminated by clearing `EXEC` (or a mask fed into `s_cbranch_scc*`)
    /// once a counted compare reaches its stop value (`02-larpcity` `4a7c61ec`, W11D-7d).
    fn mask_terminated_passes(
        &self,
        header: usize,
        at: usize,
        branch: &Inst,
        taken_is_header: bool,
    ) -> Option<u32> {
        if !matches!(
            branch.name(),
            "s_cbranch_execnz" | "s_cbranch_execz" | "s_cbranch_scc0" | "s_cbranch_scc1"
        ) {
            return None;
        }
        let mut seen = Vec::new();
        let mut work: Vec<(Value, u8)> = branch.reads.iter().map(|&(_, v)| (v, 0)).collect();
        let mut cmps = Vec::new();
        while let Some((v, depth)) = work.pop() {
            if depth >= 32 || seen.contains(&v) {
                continue;
            }
            seen.push(v);
            let Some(inst) = self.inst(v) else { continue };
            if compare(inst).is_some()
                && let Some((_, scc_val)) = inst.writes.iter().find(|w| w.0 == Reg::Scc)
            {
                cmps.push((*scc_val, inst));
            }
            for &(_, r) in &inst.reads {
                work.push((r, depth + 1));
            }
        }
        for (cmp_scc, cmp_inst) in cmps {
            let Some((rel, signed, k, tested)) = compare(cmp_inst) else { continue };
            let Some((start, step, ahead)) = self.counter_bounds(header, at, tested) else {
                continue;
            };
            for stop_val in [true, false] {
                let eval = MaskEval {
                    counted: self,
                    cmp_scc,
                    stop_val,
                };
                if !eval.forces_exit(branch, taken_is_header) {
                    continue;
                }
                let mut c = start;
                for n in 1..=FOLLOWED {
                    if holds(rel, signed, c.wrapping_add(ahead), k) == stop_val {
                        return Some(n);
                    }
                    c = c.wrapping_add(step);
                }
                return None;
            }
        }
        None
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MaskWord {
    Zero,
    AllOnes,
    Exact(Value),
    Unknown,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SccVal {
    Bool(bool),
    Unknown,
}

struct MaskEval<'a> {
    counted: &'a Counted<'a>,
    cmp_scc: Value,
    stop_val: bool,
}

impl MaskEval<'_> {
    fn forces_exit(&self, branch: &Inst, taken_is_header: bool) -> bool {
        match branch.name() {
            "s_cbranch_execnz" if taken_is_header => self.all_exec_zero(branch),
            "s_cbranch_execz" if !taken_is_header => self.all_exec_zero(branch),
            "s_cbranch_scc0" | "s_cbranch_scc1" => {
                let stays = (branch.name() == "s_cbranch_scc1") == taken_is_header;
                branch
                    .reads
                    .iter()
                    .find(|r| r.0 == Reg::Scc)
                    .is_some_and(|&(_, scc)| self.eval_scc(scc, 0) == SccVal::Bool(!stays))
            }
            _ => false,
        }
    }

    fn all_exec_zero(&self, branch: &Inst) -> bool {
        let mut saw_lo = false;
        let mut saw_hi = false;
        for &(reg, val) in &branch.reads {
            if reg == Reg::S(crate::ir::EXEC) {
                saw_lo = true;
                if self.eval_value(val, 0) != MaskWord::Zero {
                    return false;
                }
            } else if reg == Reg::S(crate::ir::EXEC + 1) {
                saw_hi = true;
                if self.eval_value(val, 0) != MaskWord::Zero {
                    return false;
                }
            }
        }
        saw_lo && (!self.counted.p.wave64 || saw_hi)
    }

    fn eval_scc(&self, v: Value, depth: u8) -> SccVal {
        if v == self.cmp_scc {
            return SccVal::Bool(self.stop_val);
        }
        if depth >= 32 {
            return SccVal::Unknown;
        }
        let Some(inst) = self.counted.inst(v) else {
            return SccVal::Unknown;
        };
        let Fields::Sop { src, .. } = &inst.fields else {
            return SccVal::Unknown;
        };
        match inst.name() {
            "s_andn2_b64" if src.len() == 2 => {
                let z0 = self.eval_andn2(inst, &src[0], &src[1], 0, depth + 1) == MaskWord::Zero;
                let z1 = self.eval_andn2(inst, &src[0], &src[1], 1, depth + 1) == MaskWord::Zero;
                if z0 && z1 { SccVal::Bool(false) } else { SccVal::Unknown }
            }
            "s_andn2_b32" if src.len() == 2 => {
                if self.eval_andn2(inst, &src[0], &src[1], 0, depth + 1) == MaskWord::Zero {
                    SccVal::Bool(false)
                } else {
                    SccVal::Unknown
                }
            }
            "s_and_b64" if src.len() == 2 => {
                let z0 = self.eval_and(inst, &src[0], &src[1], 0, depth + 1) == MaskWord::Zero;
                let z1 = self.eval_and(inst, &src[0], &src[1], 1, depth + 1) == MaskWord::Zero;
                if z0 && z1 { SccVal::Bool(false) } else { SccVal::Unknown }
            }
            "s_and_b32" if src.len() == 2 => {
                if self.eval_and(inst, &src[0], &src[1], 0, depth + 1) == MaskWord::Zero {
                    SccVal::Bool(false)
                } else {
                    SccVal::Unknown
                }
            }
            _ => SccVal::Unknown,
        }
    }

    fn op_value(inst: &Inst, op: &Operand, half: u8) -> Option<Value> {
        match *op {
            Operand::Scalar { code, dwords } if half == 0 || dwords == 2 => {
                inst.read(Reg::S(code + half))
            }
            _ => None,
        }
    }

    fn eval_op(&self, inst: &Inst, op: &Operand, half: u8, depth: u8) -> MaskWord {
        if let Some(c) = immediate_half(*op, half) {
            return match c {
                0 => MaskWord::Zero,
                u32::MAX => MaskWord::AllOnes,
                _ => MaskWord::Unknown,
            };
        }
        let Some(v) = Self::op_value(inst, op, half) else {
            return MaskWord::Unknown;
        };
        self.eval_value(v, depth)
    }

    fn eval_value(&self, v: Value, depth: u8) -> MaskWord {
        if depth >= 32 {
            return MaskWord::Exact(v);
        }
        let Some(inst) = self.counted.inst(v) else {
            return MaskWord::Exact(v);
        };
        let Some(half) = inst
            .writes
            .iter()
            .position(|w| w.1 == v && matches!(w.0, Reg::S(_)))
            .map(|pos| pos as u8)
        else {
            return MaskWord::Exact(v);
        };
        let Fields::Sop { src, .. } = &inst.fields else {
            return MaskWord::Exact(v);
        };
        let half = match inst.name() {
            "s_mov_b32" | "s_cselect_b32" | "s_or_b32" | "s_and_b32" | "s_andn2_b32" => 0,
            _ => half.min(1),
        };
        match inst.name() {
            "s_mov_b32" | "s_mov_b64" if src.len() == 1 => {
                self.eval_op(inst, &src[0], half, depth + 1)
            }
            "s_cselect_b32" | "s_cselect_b64" if src.len() == 2 => {
                let Some(scc) = inst.reads.iter().find(|r| r.0 == Reg::Scc).map(|r| r.1) else {
                    return MaskWord::Exact(v);
                };
                match self.eval_scc(scc, depth + 1) {
                    SccVal::Bool(true) => self.eval_op(inst, &src[0], half, depth + 1),
                    SccVal::Bool(false) => self.eval_op(inst, &src[1], half, depth + 1),
                    SccVal::Unknown => MaskWord::Exact(v),
                }
            }
            "s_or_b32" | "s_or_b64" if src.len() == 2 => {
                let a = self.eval_op(inst, &src[0], half, depth + 1);
                let b = self.eval_op(inst, &src[1], half, depth + 1);
                match (a, b) {
                    (MaskWord::AllOnes, _) | (_, MaskWord::AllOnes) => MaskWord::AllOnes,
                    (MaskWord::Zero, x) | (x, MaskWord::Zero) => x,
                    _ => MaskWord::Exact(v),
                }
            }
            "s_and_b32" | "s_and_b64" if src.len() == 2 => {
                let res = self.eval_and(inst, &src[0], &src[1], half, depth + 1);
                if res == MaskWord::Unknown { MaskWord::Exact(v) } else { res }
            }
            "s_andn2_b32" | "s_andn2_b64" if src.len() == 2 => {
                let res = self.eval_andn2(inst, &src[0], &src[1], half, depth + 1);
                if res == MaskWord::Unknown { MaskWord::Exact(v) } else { res }
            }
            _ => MaskWord::Exact(v),
        }
    }

    fn eval_and(&self, inst: &Inst, a: &Operand, b: &Operand, half: u8, depth: u8) -> MaskWord {
        let va = self.eval_op(inst, a, half, depth);
        let vb = self.eval_op(inst, b, half, depth);
        match (va, vb) {
            (MaskWord::Zero, _) | (_, MaskWord::Zero) => MaskWord::Zero,
            (MaskWord::AllOnes, x) | (x, MaskWord::AllOnes) => x,
            _ => MaskWord::Unknown,
        }
    }

    fn eval_andn2(
        &self,
        inst: &Inst,
        src0: &Operand,
        src1: &Operand,
        half: u8,
        depth: u8,
    ) -> MaskWord {
        if self.eval_op(inst, src0, half, depth) == MaskWord::Zero
            || self.eval_op(inst, src1, half, depth) == MaskWord::AllOnes
        {
            return MaskWord::Zero;
        }
        if let Some(target) = Self::op_value(inst, src0, half)
            && self.covers_op(inst, src1, half, target, depth)
        {
            return MaskWord::Zero;
        }
        MaskWord::Unknown
    }

    fn covers_op(
        &self,
        inst: &Inst,
        op: &Operand,
        half: u8,
        target: Value,
        depth: u8,
    ) -> bool {
        if immediate_half(*op, half) == Some(u32::MAX) {
            return true;
        }
        let Some(v) = Self::op_value(inst, op, half) else {
            return false;
        };
        self.covers_val(v, target, depth)
    }

    fn covers_val(&self, expr: Value, target: Value, depth: u8) -> bool {
        if expr == target || self.eval_value(expr, depth) == MaskWord::AllOnes {
            return true;
        }
        if depth >= 32 {
            return false;
        }
        let Some(inst) = self.counted.inst(expr) else {
            return false;
        };
        let Some(half) = inst
            .writes
            .iter()
            .position(|w| w.1 == expr && matches!(w.0, Reg::S(_)))
            .map(|pos| pos as u8)
        else {
            return false;
        };
        let Fields::Sop { src, .. } = &inst.fields else {
            return false;
        };
        let half = match inst.name() {
            "s_mov_b32" | "s_cselect_b32" | "s_or_b32" | "s_and_b32" => 0,
            _ => half.min(1),
        };
        match inst.name() {
            "s_mov_b32" | "s_mov_b64" if src.len() == 1 => {
                self.covers_op(inst, &src[0], half, target, depth + 1)
            }
            "s_cselect_b32" | "s_cselect_b64" if src.len() == 2 => {
                let Some(scc) = inst.reads.iter().find(|r| r.0 == Reg::Scc).map(|r| r.1) else {
                    return false;
                };
                match self.eval_scc(scc, depth + 1) {
                    SccVal::Bool(true) => self.covers_op(inst, &src[0], half, target, depth + 1),
                    SccVal::Bool(false) => self.covers_op(inst, &src[1], half, target, depth + 1),
                    SccVal::Unknown => false,
                }
            }
            "s_or_b32" | "s_or_b64" if src.len() == 2 => {
                self.covers_op(inst, &src[0], half, target, depth + 1)
                    || self.covers_op(inst, &src[1], half, target, depth + 1)
            }
            "s_and_b32" | "s_and_b64" if src.len() == 2 => {
                self.covers_op(inst, &src[0], half, target, depth + 1)
                    && self.covers_op(inst, &src[1], half, target, depth + 1)
            }
            _ => false,
        }
    }
}
