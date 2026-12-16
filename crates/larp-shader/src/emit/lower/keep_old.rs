//! Elides guard `select` instructions on VGPR writes when no lane outside the guard can read
//! the previous register value (`keep_old::free_writes`, `51-larp-battlemage b330528`, WD-6).
//!
//! Gated strictly on Windows Intel (`host_intel_windows()`): when off, `Lower::new` supplies
//! an empty set so NVIDIA, AMD, and Wine produce byte-identical DXIL.

use std::collections::{HashMap, HashSet};

use crate::gfx10::{Fields, Operand};
use crate::ir::{Program, Reg, Value};
use crate::structure::{Bool, Meets, Structured};

#[derive(Debug, Clone, Copy)]
enum Use {
    Inst(usize, usize, Reg),
    Phi(usize, usize, usize),
}

const BUDGET: usize = 256;
const MAX_GUARDS: usize = 8;

fn cross_lane(inst: &crate::ir::Inst) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Valu(v) => {
            v.dpp.is_some()
                || name.contains("lane")
                || name.starts_with("v_movrel")
                || name.contains("permute")
                || name.starts_with("v_interp")
        }
        Fields::Ds { .. } => {
            name.contains("swizzle") || name.contains("permute") || name.contains("gws")
        }
        Fields::Image { .. } => {
            if name.starts_with("image_get_lod") {
                return true;
            }
            let sampled = name.starts_with("image_sample") || name.starts_with("image_gather");
            let explicit = name.contains("_lz")
                || name.contains("_l_")
                || name.ends_with("_l")
                || name.contains("_d");
            sampled && !explicit
        }
        Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. } => false,
        Fields::Buffer { .. } | Fields::Flat { .. } => false,
        _ => true,
    }
}

fn writes_whole(inst: &crate::ir::Inst, reg: u8) -> bool {
    let Fields::Valu(v) = &inst.fields else {
        return false;
    };
    let name = inst.name();
    if v.dpp.is_some()
        || v.sdwa.is_some()
        || v.opsel != 0
        || name.contains("16")
        || name.contains("lane")
        || name.contains("mac")
        || name.contains("dot")
        || name.starts_with("v_movrel")
        || name.starts_with("v_swap")
        || name.starts_with("v_interp")
    {
        return false;
    }
    let Some(Operand::Vector { reg: d, dwords }) = v.dst else {
        return false;
    };
    if !(d..d.saturating_add(dwords.max(1))).contains(&reg) {
        return false;
    }
    !v.src.iter().any(|op| match *op {
        Operand::Vector { reg: s, dwords } => (s..s.saturating_add(dwords.max(1))).contains(&reg),
        _ => false,
    })
}

/// Returns the set of guarded VGPR write [`Value`]s whose previous value no lane can observe.
pub(super) fn free_writes(p: &Program, st: &Structured) -> HashSet<Value> {
    let n = p.blocks.len();
    let mut rpo = vec![usize::MAX; n];
    for (k, b) in crate::ir::reverse_postorder(&p.blocks).into_iter().enumerate() {
        rpo[b] = k;
    }
    let mut uses: HashMap<Value, Vec<Use>> = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (k, phi) in block.phis.iter().enumerate() {
            for (at, &a) in phi.args.iter().enumerate() {
                uses.entry(a).or_default().push(Use::Phi(b, k, at));
            }
        }
        for (i, inst) in block.insts.iter().enumerate() {
            for &(reg, v) in &inst.reads {
                uses.entry(v).or_default().push(Use::Inst(b, i, reg));
            }
        }
    }
    let mut meets = Meets::default();
    let mut free = HashSet::new();
    for (b, block) in p.blocks.iter().enumerate() {
        if rpo[b] == usize::MAX {
            continue;
        }
        for (i, inst) in block.insts.iter().enumerate() {
            let Some(g) = st.guards.get(b).and_then(|g| g.get(i)).copied().flatten() else {
                continue;
            };
            let Fields::Valu(v) = &inst.fields else {
                continue;
            };
            let name = inst.name();
            if v.dpp.is_some()
                || name.contains("lane")
                || name.starts_with("v_movrel")
                || name.starts_with("v_swap")
            {
                continue;
            }
            for &(reg, w) in &inst.writes {
                if !matches!(reg, Reg::V(_)) {
                    continue;
                }
                let mut budget = BUDGET;
                let mut memo = HashSet::new();
                if unread(p, st, &uses, &rpo, w, &[(g, false)], &mut budget, &mut meets, &mut memo) {
                    free.insert(w);
                }
            }
        }
    }
    free
}

#[allow(clippy::too_many_arguments)]
fn unread(
    p: &Program,
    st: &Structured,
    uses: &HashMap<Value, Vec<Use>>,
    rpo: &[usize],
    v: Value,
    bad: &[(Bool, bool)],
    budget: &mut usize,
    meets: &mut Meets,
    seen: &mut HashSet<(Value, Vec<(Bool, bool)>)>,
) -> bool {
    if bad.len() > MAX_GUARDS || *budget == 0 {
        return false;
    }
    let key = (v, bad.to_vec());
    if seen.contains(&key) {
        return true;
    }
    *budget -= 1;
    let Some(list) = uses.get(&v) else {
        seen.insert(key);
        return true;
    };
    for &u in list {
        match u {
            Use::Phi(b, k, at) => {
                let block = &p.blocks[b];
                let Some(&pred) = block.preds.get(at) else {
                    return false;
                };
                if rpo[b] == usize::MAX || rpo[pred] == usize::MAX || rpo[b] <= rpo[pred] {
                    return false;
                }
                if !unread(p, st, uses, rpo, block.phis[k].value, bad, budget, meets, seen) {
                    return false;
                }
            }
            Use::Inst(b, i, reg) => {
                let inst = &p.blocks[b].insts[i];
                if cross_lane(inst) {
                    return false;
                }
                let guard = st.guards.get(b).and_then(|g| g.get(i)).copied().flatten();
                let Reg::V(r) = reg else {
                    return false;
                };
                let result = inst.write(reg);
                if let Some(next) = result
                    && writes_whole(inst, r)
                {
                    let Some(g) = guard else { continue };
                    let mut more = bad.to_vec();
                    more.push((g, false));
                    if !unread(p, st, uses, rpo, next, &more, budget, meets, seen) {
                        return false;
                    }
                    continue;
                }
                let mut runs = bad.to_vec();
                runs.push((st.reach[b], true));
                if let Some(g) = guard {
                    runs.push((g, true));
                }
                if st.bools.meet_seen(&runs, meets) {
                    return false;
                }
                if let Some(next) = result
                    && guard.is_some()
                    && !unread(p, st, uses, rpo, next, bad, budget, meets, seen)
                {
                    return false;
                }
            }
        }
    }
    seen.insert(key);
    true
}
