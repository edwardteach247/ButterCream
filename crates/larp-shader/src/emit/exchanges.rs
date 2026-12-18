//! Console-wave uniformity proof for Wave64-on-Wave32 LDS meeting elision
//! (`57-larp-more-better`, W9D+-5).
//!
//! Only marks an SSA value uniform when every lane (`0..63`) of the console wave is
//! guaranteed to hold the exact same bit pattern wherever it is defined:
//! - Program SGPR inputs (excluding EXEC).
//! - Plain SGPR ops, scalar memory loads, plain unguarded VALU ops (all read operands
//!   uniform; no DPP/SDWA/lane/swap/movrel/cmpx/mbcnt), and unguarded uniform
//!   non-atomic buffer or explicit-LOD image loads in `all` blocks.
//! - Phis in `all` blocks whose predecessors are all in `all` and whose incoming args
//!   are uniform (or the phi itself for a loop-invariant uniform value).
//! - Outputs of unguarded exchanged cross-wave ops (`v_readfirstlane_b32` outside
//!   `waterfall`, `v_readlane_b32`, and whole-wave `Active`/`ActiveF64` reductions)
//!   in `all` blocks.

use std::collections::{HashMap, HashSet};

use super::bitcode::{Bin, V, pred};
use super::lower::{Lower, reads_mask_as_data};
use super::wave::{Op, Shape};
use crate::gfx10::{Fields, Operand};
use crate::ir::{EXEC, Inst, Program, Reg, Value};
use crate::structure::{Atom, Bool, Structured};

/// Conservative least-fixed-point console-wave uniformity proof scoped strictly to
/// Wave64-on-Wave32 LDS meeting elision.
pub(super) fn console_wave_uniform(
    p: &Program,
    st: &Structured,
    all: &[bool],
    waterfall: &[Value],
) -> HashSet<Value> {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let is_exec = |r: Reg| matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1);
    let mut same: HashSet<Value> = HashSet::new();
    for &(reg, v) in &p.inputs {
        if matches!(reg, Reg::S(c) if c != EXEC && c != EXEC + 1) && !is_mask(v) {
            same.insert(v);
        }
    }
    let order = crate::ir::reverse_postorder(&p.blocks);
    let sections: Vec<HashMap<usize, crate::emit::wave::Section>> =
        (0..p.blocks.len()).map(|b| crate::emit::wave::sections(p, b)).collect();
    let in_section: Vec<HashSet<usize>> = sections
        .iter()
        .map(|secs| secs.iter().flat_map(|(&start, sec)| start + 1..sec.end).collect())
        .collect();
    let reads_uniform = |inst: &Inst, same: &HashSet<Value>| -> bool {
        let regs = crate::ir::operand_reads(p, inst);
        inst.reads.iter().all(|&(r, v)| {
            if is_exec(r) || !regs.contains(&r) {
                return true;
            }
            if is_mask(v) {
                return same.contains(&v);
            }
            same.contains(&v)
        })
    };
    loop {
        let before = same.len();
        for &b in &order {
            if !all.get(b).copied().unwrap_or(false) {
                continue;
            }
            let block = &p.blocks[b];
            let whole = !block.preds.is_empty()
                && block.preds.iter().all(|&q| all.get(q).copied().unwrap_or(false));
            if whole {
                for phi in &block.phis {
                    if !is_exec(phi.reg)
                        && !is_mask(phi.value)
                        && phi.args.iter().all(|&a| a == phi.value || same.contains(&a))
                        && phi.args.iter().any(|&a| a != phi.value)
                    {
                        same.insert(phi.value);
                    }
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                let unguarded = st
                    .guards
                    .get(b)
                    .and_then(|g| g.get(i))
                    .copied()
                    .flatten()
                    .is_none();
                if in_section[b].contains(&i) {
                    if unguarded {
                        for sec in sections[b].values() {
                            for &(_, w) in &inst.writes {
                                if matches!(
                                    sec.shapes.get(&w),
                                    Some(Shape::K(_) | Shape::Active(..) | Shape::ActiveF64(..))
                                ) || matches!(
                                    sec.shapes.get(&w),
                                    Some(Shape::Value(src)) if same.contains(src)
                                ) {
                                    same.insert(w);
                                }
                            }
                        }
                    }
                    continue;
                }
                if !unguarded {
                    continue;
                }
                let name = inst.name();
                match &inst.fields {
                    Fields::Sop { .. } => {
                        let touches_mask = inst
                            .writes
                            .iter()
                            .any(|&(r, w)| is_exec(r) || is_mask(w))
                            || inst
                                .reads
                                .iter()
                                .any(|&(r, v)| is_exec(r) || is_mask(v))
                            || reads_mask_as_data(st, inst);
                        if !touches_mask && reads_uniform(inst, &same) {
                            same.extend(inst.writes.iter().map(|w| w.1));
                        }
                    }
                    Fields::Smem { .. } => {
                        if !name.contains("atomic")
                            && !name.contains("store")
                            && !name.contains("time")
                            && reads_uniform(inst, &same)
                        {
                            same.extend(inst.writes.iter().map(|w| w.1));
                        }
                    }
                    Fields::Valu(v) => {
                        let plain = v.dpp.is_none() && v.sdwa.is_none();
                        if plain && name == "v_readfirstlane_b32" {
                            for &(r, w) in &inst.writes {
                                if matches!(r, Reg::S(_))
                                    && !is_exec(r)
                                    && !is_mask(w)
                                    && !waterfall.contains(&w)
                                {
                                    same.insert(w);
                                }
                            }
                            continue;
                        }
                        if plain && name == "v_readlane_b32" {
                            for &(r, w) in &inst.writes {
                                if matches!(r, Reg::S(_))
                                    && !is_exec(r)
                                    && !is_mask(w)
                                    && !waterfall.contains(&w)
                                {
                                    same.insert(w);
                                }
                            }
                            continue;
                        }
                        if !plain
                            || name.starts_with("v_mbcnt")
                            || name.starts_with("v_cmpx")
                            || name.starts_with("v_div_fmas")
                            || name.contains("lane")
                            || name.starts_with("v_swap")
                            || name.starts_with("v_movrel")
                            || name.starts_with("v_permlane")
                        {
                            continue;
                        }
                        // Reject any instruction reading lane-state constants, attributes, or divergent masks.
                        let bad_const = v.src.iter().any(|op| {
                            matches!(
                                *op,
                                Operand::Scalar { code, .. }
                                    if matches!(code, 106 | 107 | 124 | 125 | 126 | 127)
                            ) || matches!(*op, Operand::Const(251..=254) | Operand::Attr { .. })
                        });
                        if !bad_const && reads_uniform(inst, &same) {
                            same.extend(
                                inst.writes
                                    .iter()
                                    .filter(|w| {
                                        !is_exec(w.0) && !is_mask(w.1) && w.0 != Reg::Scc
                                    })
                                    .map(|w| w.1),
                            );
                        }
                    }
                    Fields::Buffer { .. } => {
                        if name.starts_with("buffer_load")
                            && !name.contains("lds")
                            && !name.contains("atomic")
                            && reads_uniform(inst, &same)
                        {
                            same.extend(inst.writes.iter().map(|w| w.1));
                        }
                    }
                    Fields::Image { .. } => {
                        if matches!(
                            name,
                            "image_load"
                                | "image_load_mip"
                                | "image_sample_lz"
                                | "image_sample_l"
                                | "image_sample_lz_o"
                                | "image_get_resinfo"
                        ) && reads_uniform(inst, &same)
                        {
                            same.extend(inst.writes.iter().map(|w| w.1));
                        }
                    }
                    _ => {}
                }
            }
        }
        if same.len() == before {
            break;
        }
    }
    same
}

impl Lower<'_> {
    /// Whether IR value `v` is proven uniform across all 64 lanes of the console wave at
    /// `self.cur_ir`, allowing split-wave LDS exchange elision.
    pub(super) fn exchange_ir_uniform(&self, v: Value) -> bool {
        self.console_uniform.contains(&v)
            || self.uniform.contains(&v)
            || self.alike.as_ref().is_some_and(|al| al.holds(v, self.cur_ir))
    }

    /// Whether a boolean expression `m` is proven identical across all 64 console lanes.
    pub(super) fn exchange_bool_uniform(&self, m: Bool) -> bool {
        self.x.st.bools.support(m).into_iter().all(|atom| match atom {
            Atom::Uniform(u) => self.exchange_ir_uniform(u),
            _ => false,
        })
    }

    /// Whether IR block `b` routes whole-wave reductions/scans through LDS
    /// (`57-larp-more-better` `5c6340c`, post-divergent-loop scans).
    pub(super) fn scans(&self, b: usize) -> bool {
        !self.local
            && self
                .scan
                .as_ref()
                .is_some_and(|(_, _, blocks)| blocks.get(b).copied().unwrap_or(false))
    }

    /// Lowers a whole-wave reduction or prefix scan through LDS after a divergent
    /// own-exit loop, avoiding Volta+ ITS cross-lane reconvergence hazards.
    pub(super) fn lds_reduction(&mut self, op: Op, x: V, prefix: Option<bool>, ident: u32) -> V {
        let (slot, width) = self
            .scan
            .as_ref()
            .map(|&(slot, width, _)| (slot, width))
            .expect("scans");
        self.close_span();
        let thread = self.console_thread();
        let c = self.cur;
        let lds = self.s.lds();
        let base = self.s.m.i32(slot);
        let own = self.s.m.bin(c, Bin::Add, base, thread);
        let ptr = self.s.m.element(c, lds, own);
        self.s.m.store(c, ptr, x);
        self.group_sync(c);
        let (high, low) = (self.s.m.i32(!(width - 1)), self.s.m.i32(width - 1));
        let first = self.s.m.bin(c, Bin::And, thread, high);
        let lane = self.s.m.bin(c, Bin::And, thread, low);
        let start = self.s.m.bin(c, Bin::Add, base, first);
        let group = self.s.threads.map_or(width, |t| t.iter().product());
        let id = self.s.m.i32(ident);
        let mut parts: Vec<V> = (0..width)
            .map(|k| {
                let kk = self.s.m.i32(k);
                let index = self.s.m.bin(c, Bin::Add, start, kk);
                let ptr = self.s.m.element(c, lds, index);
                let v = self.s.m.load(c, ptr);
                let v = match prefix {
                    Some(inclusive) => {
                        let keep = self.s.m.cmp(
                            c,
                            if inclusive { pred::IUGE } else { pred::IUGT },
                            lane,
                            kk,
                        );
                        self.s.m.select(c, keep, v, id)
                    }
                    None => v,
                };
                if group % width == 0 {
                    return v;
                }
                let at = self.s.m.bin(c, Bin::Add, first, kk);
                let k_group = self.s.m.i32(group);
                let there = self.s.m.cmp(c, pred::IULT, at, k_group);
                self.s.m.select(c, there, v, id)
            })
            .collect();
        while parts.len() > 1 {
            parts = parts
                .chunks(2)
                .map(|two| match *two {
                    [lo, hi] => self.combine_reduction_bits(c, op, lo, hi),
                    [one] => one,
                    _ => unreachable!(),
                })
                .collect();
        }
        self.group_sync(c);
        parts[0]
    }

    /// Class-M idempotent reduction elision: if `op` is idempotent (`Min`/`Max`/`Or`/`And`),
    /// `src` is proven console-wave-uniform, and `mask` is proven console-wave-uniform, both
    /// Wave32 halves compute the exact same result without an LDS meeting.
    pub(super) fn can_elide_reduction(&self, op: Op, src: Value, mask: Value) -> bool {
        matches!(
            op,
            Op::MinU | Op::MaxU | Op::MinI | Op::MaxI | Op::MinF | Op::MaxF | Op::Or | Op::And
        ) && self.exchange_ir_uniform(src)
            && self
                .x
                .st
                .masks
                .get(&mask)
                .is_some_and(|&m| self.exchange_bool_uniform(m))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ir, structure};

    #[test]
    fn console_wave_uniform_marks_sgpr_derived_vgpr_and_rejects_lane_id() {
        // s_mov_b32 s2, 7; v_mov_b32 v4, s2; v_add_nc_u32 v5, v0, v4; s_endpgm
        let words: [u32; 4] = [
            0xBE80_0000 | (2 << 16) | (0x03 << 8) | (128 + 7), // s_mov_b32 s2, 7
            0x7E00_0000 | (4 << 17) | (0x01 << 9) | 2,          // v_mov_b32 v4, s2
            (0x25 << 25) | (5 << 17) | (4 << 9) | 256,          // v_add_nc_u32 v5, v0, v4
            0xBF81_0000,                                        // s_endpgm
        ];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = ir::build(&code, true, 8).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let all = vec![true; p.blocks.len()];
        let uni = console_wave_uniform(&p, &st, &all, &[]);
        let v4 = p.blocks[0].insts[1].write(Reg::V(4)).expect("v4 write");
        let v5 = p.blocks[0].insts[2].write(Reg::V(5)).expect("v5 write");
        assert!(uni.contains(&v4), "SGPR-derived v4 must be console-wave uniform");
        assert!(!uni.contains(&v5), "lane-ID-derived v5 must NOT be uniform");
    }
}
