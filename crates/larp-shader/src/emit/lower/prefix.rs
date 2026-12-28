// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Legend[FAC] (FiXaFAiL)
// Provenance: LEGEND-FAC-ORIG-2026
// Repository: https://github.com/fixafail/Legend
// Community:  https://fluxer.fixafail.dev/
// Original Legend[FAC] source file. Reuse under GPL-3.0-or-later;
// preserve attribution to Legend[FAC] (FiXaFAiL) in derived works.

//! A scalar recurrence private to one logical thread of a compute group.
//! This is an IR proof: no title hash, PC, iteration count, or address table.
//! The caller keeps all guest barriers and the meeting at the publication
//! store (and must predicate the actual load, not just its result).

use super::{EXEC, Exit, Fields, Input, Inst, Operand, Program, Reg, Structured, Value};
use crate::ir::{Block, VCC};

fn ops(block: &Block, names: &[&str]) -> bool {
    block.insts.iter().map(Inst::name).eq(names.iter().copied())
}

// EXEC &= (group_thread_x == 0) in a one-dimensional group selects at most
// one thread, even if some threads have already exited. Both halves must
// come from the same unmodified compare of the original input value.
fn first_only(p: &Program, inputs: &[(Value, Input)], enter: &Inst) -> bool {
    let (Some(lo), Some(hi)) = (enter.read(Reg::S(VCC)), enter.read(Reg::S(VCC + 1))) else {
        return false;
    };
    p.blocks.iter().flat_map(|b| &b.insts).any(|cmp| {
        if cmp.name() != "v_cmp_eq_u32"
            || cmp.write(Reg::S(VCC)) != Some(lo)
            || cmp.write(Reg::S(VCC + 1)) != Some(hi)
        {
            return false;
        }
        let Fields::Valu(v) = &cmp.fields else {
            return false;
        };
        let [Operand::Const(128), Operand::Vector { reg, dwords: 1 }] = v.src.as_slice() else {
            return false;
        };
        v.neg == 0
            && v.abs == 0
            && v.opsel == 0
            && !v.clamp
            && v.omod == 0
            && v.sdwa.is_none()
            && v.dpp.is_none()
            && inputs.iter().any(|&(value, input)| {
                matches!(input, Input::ThreadIdInGroup(0))
                    && cmp.read(Reg::V(*reg)) == Some(value)
                    && p.inputs.contains(&(Reg::V(*reg), value))
            })
    })
}

fn edges(p: &Program, k: usize) -> bool {
    let Some(start) = k.checked_sub(4) else {
        return false;
    };
    let Some([a, b, c, d, e, f]) = p.blocks.get(start..=k + 1) else {
        return false;
    };
    a.exit == Exit::Jump(start + 1)
        && b.preds == [start]
        && b.exit == Exit::Jump(k - 2)
        && c.preds == [start + 1, k + 1]
        && c.exit == Exit::Jump(k)
        && d.preds == [k]
        && d.exit == Exit::Jump(k)
        && e.preds == [k - 2, k - 1]
        && e.exit
            == (Exit::Branch {
                taken: k - 1,
                not_taken: k + 1,
            })
        && f.preds == [k]
        && f.exit
            == (Exit::Branch {
                taken: k - 2,
                not_taken: k + 2,
            })
        && (ops(a, &["s_barrier", "v_mov_b32", "s_and_saveexec_b64"])
            || ops(
                a,
                &[
                    "s_barrier",
                    "v_mov_b32",
                    "s_and_saveexec_b64",
                    "s_cbranch_execz",
                ],
            ))
        && ops(b, &["s_mov_b32"])
        && ops(c, &["s_lshl_b32", "s_mov_b32", "s_mov_b32", "s_branch"])
        && ops(d, &["v_readfirstlane_b32"])
        && ops(
            e,
            &[
                "s_add_i32",
                "v_mov_b32",
                "s_lshl_b32",
                "s_add_i32",
                "v_mov_b32",
                "s_cmp_gt_u32",
                "ds_read_b32",
                "ds_write_b32",
                "v_add_nc_u32",
                "s_cbranch_scc0",
            ],
        )
        && ops(
            f,
            &[
                "s_lshl_b32",
                "s_add_i32",
                "v_mov_b32",
                "s_cmp_eq_u32",
                "ds_write_b32",
                "s_cbranch_scc0",
            ],
        )
}

// The readfirstlane result can differ in inactive lanes. It must feed just
// the loop PHI, which in turn feeds only the two predicated vector operations.
// Neither the induction test nor any instruction after the loop may see it.
fn private_sum(p: &Program, k: usize) -> bool {
    let [(_, sum)] = p.blocks[k - 1].insts[0].writes.as_slice() else {
        return false;
    };
    let mut incoming = p
        .blocks
        .iter()
        .flat_map(|bb| &bb.phis)
        .filter(|phi| phi.args.contains(sum));
    let Some(phi) = incoming.next() else {
        return false;
    };
    if incoming.next().is_some()
        || !p.blocks[k].phis.contains(phi)
        || !matches!(phi.args.as_slice(), [seed, step] if seed != sum && step == sum)
    {
        return false;
    }
    let mut consumers = 0;
    for (b, block) in p.blocks.iter().enumerate() {
        if block
            .phis
            .iter()
            .any(|other| other.args.contains(&phi.value))
        {
            return false;
        }
        for (i, inst) in block.insts.iter().enumerate() {
            for &(_, arg) in &inst.reads {
                if arg == *sum {
                    return false;
                }
                if arg == phi.value {
                    if b != k || !matches!(i, 1 | 8) {
                        return false;
                    }
                    consumers += 1;
                }
            }
        }
    }
    consumers == 2
}

fn possible(
    p: &Program,
    k: usize,
    st: &Structured,
    inputs: &[(Value, Input)],
    all: &[bool],
) -> Option<()> {
    if !edges(p, k)
        || !(k - 4..=k + 1)
            .all(|b| all.get(b) == Some(&true) && super::super::wave::sections(p, b).is_empty())
    {
        return None;
    }
    let enter = &p.blocks[k - 4].insts[2];
    if !first_only(p, inputs, enter) || !private_sum(p, k) {
        return None;
    }
    let lo = enter.write(Reg::S(EXEC))?;
    let hi = enter.write(Reg::S(EXEC + 1))?;
    let mask = st.guards.get(k)?.get(6).copied().flatten()?;
    for (b, i) in [
        (k - 1, 0),
        (k, 1),
        (k, 4),
        (k, 6),
        (k, 7),
        (k, 8),
        (k + 1, 2),
        (k + 1, 4),
    ] {
        let inst = &p.blocks[b].insts[i];
        if inst.read(Reg::S(EXEC)) != Some(lo)
            || inst.read(Reg::S(EXEC + 1)) != Some(hi)
            || *st.guards.get(b)?.get(i)? != Some(mask)
        {
            return None;
        }
        match &inst.fields {
            Fields::Valu(v) if v.sdwa.is_none() && v.dpp.is_none() => (),
            Fields::Ds { gds: false, .. } => (),
            _ => return None,
        }
    }
    Some(())
}

pub(super) fn find(
    p: &Program,
    st: &Structured,
    inputs: &[(Value, Input)],
    all: &[bool],
) -> Option<usize> {
    (4..p.blocks.len()).find(|&k| {
        p.blocks[k].insts.len() == 10
            && p.blocks[k - 1].insts.len() == 1
            && possible(p, k, st, inputs, all).is_some()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Phi, build};

    #[test]
    fn only_a_direct_group_x_test_qualifies() {
        // Compare zero with v0, save EXEC and intersect it with VCC.
        let sample = |literal: u32| {
            let code = [0x7d84_0000 | literal, 0xbe80_246a, 0xbf81_0000]
                .map(u32::to_le_bytes)
                .concat();
            build(&code, true, 8).unwrap()
        };
        let matches = |p: &Program, channel| {
            let &(_, x) = p.inputs.iter().find(|r| r.0 == Reg::V(0)).unwrap();
            let and = &p.blocks[0].insts[1];
            assert_eq!(and.name(), "s_and_saveexec_b64");
            first_only(p, &[(x, Input::ThreadIdInGroup(channel))], and)
        };
        let mut p = sample(128);
        assert!(matches(&p, 0));
        assert!(!matches(&p, 1));
        assert!(!matches(&sample(129), 0));
        p.blocks[0].insts[1]
            .reads
            .retain(|(r, _)| *r != Reg::S(VCC + 1));
        assert!(!matches(&p, 0));
    }

    #[test]
    fn a_scalar_observer_or_an_extra_phi_prevents_privatisation() {
        // Model the two uses in the loop. The check is on SSA edges, not register numbers.
        let code = [0x7e0e_0500u32, 0xbf81_0000]
            .map(u32::to_le_bytes)
            .concat();
        let mut p = build(&code, true, 8).unwrap();
        let mut body = p.blocks[0].clone();
        let carry = Reg::S(7);
        let step = body.insts[0].write(carry).unwrap();
        let value = Value(1000);
        let seed = Value(1001);
        body.phis.push(Phi {
            reg: carry,
            value,
            args: vec![seed, step],
        });
        let unused = body.insts[1].clone();
        body.insts = vec![unused; 10];
        for i in [1, 8] {
            body.insts[i].reads.push((carry, value));
        }
        p.blocks.push(body);
        assert!(private_sum(&p, 1));
        p.blocks[1].insts[9].reads.push((carry, value));
        assert!(!private_sum(&p, 1));
        p.blocks[1].insts[9].reads.clear();
        p.blocks[0].phis.push(Phi {
            reg: carry,
            value: Value(1002),
            args: vec![value],
        });
        assert!(!private_sum(&p, 1));
        p.blocks[0].phis[0].args[0] = step;
        assert!(!private_sum(&p, 1));
    }
}
