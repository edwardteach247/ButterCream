//! `LARP_MESH_DECL_BOUNDS` (`Mangrove` DC-ARCH-1): lowers declared mesh maxima
//! (`PSV0` `max_vertices`, `max_primitives`) to a statically proven per-program
//! upper bound on the counts the console's `GS_ALLOC_REQ` (`s_sendmsg 9`) sends
//! in `M0` (vertex count in bits 0..11, primitive count in bits 12..23).
//!
//! Every rule is a sound over-approximation (`UNKNOWN` on anything unmodeled),
//! and a program whose counts are not proven below its declaration keeps its
//! original maxima untouched.

use std::collections::{HashMap, HashSet};

use crate::gfx10::{Fields, Operand};
use crate::ir::{self, Exit, Inst, M0, Program, Reg, Value};

/// SOPP `s_sendmsg` message id: the console's allocation request (`GS_ALLOC_REQ`).
pub(crate) const GS_ALLOC_REQ: u16 = 9;

/// The vertex/primitive count fields of the request's `M0`.
pub(crate) const COUNT_MASK: u32 = 0xFFF;
pub(crate) const PRIM_SHIFT: u32 = 12;

#[derive(Clone, Copy)]
struct Range {
    b: u32,
    p: u32,
    l: u32,
    h: u32,
    k: Option<u32>,
}

const UNKNOWN: Range = Range {
    b: u32::MAX,
    p: u32::MAX,
    l: COUNT_MASK,
    h: COUNT_MASK,
    k: None,
};

impl Range {
    const fn exact(k: u32) -> Self {
        Range {
            b: k,
            p: k,
            l: k & COUNT_MASK,
            h: (k >> PRIM_SHIFT) & COUNT_MASK,
            k: Some(k),
        }
    }
    const fn zero() -> Self {
        Self::exact(0)
    }
}

/// The proven declaration: maxima a mesh program's counts cannot exceed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Bound {
    pub vertices: u32,
    pub primitives: u32,
}

enum Def {
    Inst(usize, usize),
    Phi(usize, usize),
    Input,
}

/// Statically bounds the `M0` vertex/primitive counts of `p`'s allocation request
/// below `(max_v, max_p)`. Returns `Err` whenever the declaration must stay.
pub(crate) fn prove(p: &Program, max_v: u32, max_p: u32) -> Result<Bound, &'static str> {
    let sites: Vec<(usize, usize)> = (0..p.blocks.len())
        .flat_map(|b| (0..p.blocks[b].insts.len()).map(move |i| (b, i)))
        .filter(|&(b, i)| {
            let inst = &p.blocks[b].insts[i];
            inst.name() == "s_sendmsg"
                && matches!(inst.fields, Fields::Sopp { imm } if imm & 0xF == GS_ALLOC_REQ)
        })
        .collect();
    let &[(sb, si)] = &sites[..] else {
        return Err(if sites.is_empty() {
            "no allocation request"
        } else {
            "several allocation requests"
        });
    };
    let order = ir::reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; p.blocks.len()];
    for (n, &b) in order.iter().enumerate() {
        index[b] = n;
    }
    let idom = ir::idoms(&p.blocks, &order, &index);
    let dominates = |a: usize, mut b: usize| loop {
        if a == b {
            return true;
        }
        if idom[b] == b || idom[b] == usize::MAX {
            return false;
        }
        b = idom[b];
    };
    let ways_in: Vec<usize> = p.blocks[sb]
        .preds
        .iter()
        .copied()
        .filter(|&q| index[q] != usize::MAX)
        .collect();
    let &[at] = &ways_in[..] else {
        return Err("a request's block with several ways in, or none");
    };
    if at == sb {
        return Err("a request's block that loops to itself");
    }
    for &b in &order {
        match p.blocks[b].exit {
            Exit::End if !dominates(at, b) => {
                return Err("a way to an end that does not pass the counts block");
            }
            Exit::Indirect => return Err("an indirect jump"),
            _ => {}
        }
    }
    let mut stack: Vec<usize> = p.blocks[at].exit.successors().into_iter().collect();
    let mut been = vec![false; p.blocks.len()];
    while let Some(b) = stack.pop() {
        if b == at {
            return Err("the counts block in a loop");
        }
        if std::mem::replace(&mut been[b], true) {
            continue;
        }
        stack.extend(p.blocks[b].exit.successors());
    }
    for &b in &order {
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if !matches!(inst.fields, Fields::Exp { .. }) {
                continue;
            }
            if b == at {
                return Err("an export in the counts block");
            }
            if !dominates(at, b) {
                return Err("an export the counts block does not dominate");
            }
            if b == sb && i < si {
                return Err("an export before the request");
            }
        }
    }
    let m0 = p.blocks[sb].insts[si]
        .read(Reg::S(M0))
        .ok_or("a request that reads no M0")?;

    let mut defs: HashMap<Value, Def> = HashMap::new();
    for &(_, v) in &p.inputs {
        defs.insert(v, Def::Input);
    }
    for (b, blk) in p.blocks.iter().enumerate() {
        for (k, ph) in blk.phis.iter().enumerate() {
            defs.insert(ph.value, Def::Phi(b, k));
        }
        for (i, inst) in blk.insts.iter().enumerate() {
            for &(_, v) in &inst.writes {
                defs.insert(v, Def::Inst(b, i));
            }
        }
    }

    let mut memo: HashMap<Value, Range> = HashMap::new();
    let mut visiting: HashSet<Value> = HashSet::new();
    let r = bound_value(m0, p, &defs, &mut memo, &mut visiting);
    let v = r.l.min(r.b).min(r.p & COUNT_MASK).max(1);
    let pr = r
        .h
        .min(r.b >> PRIM_SHIFT)
        .min((r.p >> PRIM_SHIFT) & COUNT_MASK)
        .max(1);
    let nv = max_v.min(v);
    let np = max_p.min(pr);
    if nv == max_v && np == max_p {
        return Err("no proven bound below the declaration");
    }
    Ok(Bound {
        vertices: nv.max(1),
        primitives: np.max(1),
    })
}

fn bound_value(
    v: Value,
    p: &Program,
    defs: &HashMap<Value, Def>,
    memo: &mut HashMap<Value, Range>,
    visiting: &mut HashSet<Value>,
) -> Range {
    if let Some(&r) = memo.get(&v) {
        return r;
    }
    if visiting.len() > 2048 || !visiting.insert(v) {
        return UNKNOWN;
    }
    let r = match defs.get(&v) {
        None | Some(Def::Input) => UNKNOWN,
        Some(&Def::Phi(b, k)) => {
            let ph = &p.blocks[b].phis[k];
            let mut r = Range::zero();
            let mut first = true;
            let mut k0 = None;
            let mut same = true;
            for &a in &ph.args {
                let x = bound_value(a, p, defs, memo, visiting);
                if first {
                    k0 = x.k;
                    first = false;
                } else {
                    same &= x.k == k0;
                }
                r = Range {
                    b: r.b.max(x.b),
                    p: r.p | x.p,
                    l: r.l.max(x.l),
                    h: r.h.max(x.h),
                    k: r.k,
                };
            }
            Range {
                k: if same { k0 } else { None },
                ..r
            }
        }
        Some(&Def::Inst(b, i)) => bound_inst(&p.blocks[b].insts[i], p, defs, memo, visiting),
    };
    visiting.remove(&v);
    memo.insert(v, r);
    r
}

fn op_bound(
    inst: &Inst,
    op: &Operand,
    p: &Program,
    defs: &HashMap<Value, Def>,
    memo: &mut HashMap<Value, Range>,
    visiting: &mut HashSet<Value>,
) -> Range {
    let val = |v: Value| bound_value(v, p, defs, memo, visiting);
    match op {
        Operand::Const(c) => match crate::resource::inline(*c) {
            Some(k) => Range::exact(k),
            None => UNKNOWN,
        },
        Operand::Scalar { code, .. } => {
            if *code == crate::gfx10::NULL {
                Range::zero()
            } else {
                inst.read(Reg::S(*code)).map(val).unwrap_or(UNKNOWN)
            }
        }
        Operand::Vector { reg, .. } => inst.read(Reg::V(*reg)).map(val).unwrap_or(UNKNOWN),
        Operand::Literal(k) => Range::exact(*k),
        _ => UNKNOWN,
    }
}

fn sat_add(a: u32, b: u32) -> u32 {
    a.saturating_add(b)
}

fn smears(mask: u32) -> u32 {
    if mask == 0 {
        0
    } else {
        u32::MAX >> mask.leading_zeros()
    }
}

fn bound_inst(
    inst: &Inst,
    p: &Program,
    defs: &HashMap<Value, Def>,
    memo: &mut HashMap<Value, Range>,
    visiting: &mut HashSet<Value>,
) -> Range {
    let name = inst.name();
    let (src, imm): (&[Operand], Option<u16>) = match &inst.fields {
        Fields::Sop { src, imm, .. } => (src, *imm),
        Fields::Valu(v) => {
            if v.sdwa.is_some()
                || v.neg != 0
                || v.abs != 0
                || v.neg_hi != 0
                || v.clamp
                || v.omod != 0
                || v.opsel != 0
                || v.opsel_hi != 0
            {
                return UNKNOWN;
            }
            (&v.src, None)
        }
        _ => return UNKNOWN,
    };
    let mut ob = |k: usize| {
        src.get(k)
            .map(|op| op_bound(inst, op, p, defs, memo, visiting))
            .unwrap_or(UNKNOWN)
    };
    let x = ob(0);
    let y = ob(1);
    let sext = || i32::from(imm.unwrap_or(0) as i16) as u32;
    let cap = |v: u32| v.min(COUNT_MASK);
    let both = |f: fn(u32, u32) -> u32| match (x.k, y.k) {
        (Some(a), Some(b)) => Some(f(a, b)),
        _ => None,
    };
    match name {
        "s_mov_b32" | "v_mov_b32" | "v_readfirstlane_b32" | "v_mov_b32_e32" => x,
        "s_movk_i32" => Range::exact(sext()),
        "s_getpc_b64" => Range::exact(inst.machine.offset as u32 + 4),
        "s_and_b32" | "v_and_b32" => Range {
            b: x.b.min(y.b),
            p: x.p & y.p,
            l: x.l.min(y.l),
            h: x.h.min(y.h),
            k: both(|a, b| a & b),
        },
        "s_andn2_b32" | "v_andn2_b32" => Range {
            k: both(|a, b| a & !b),
            ..x
        },
        "s_or_b32" | "v_or_b32" => Range {
            b: sat_add(x.b, y.b),
            p: x.p | y.p,
            l: cap(sat_add(x.l, y.l)),
            h: cap(sat_add(x.h, y.h)),
            k: both(|a, b| a | b),
        },
        "s_xor_b32" | "v_xor_b32" => Range {
            b: sat_add(x.b, y.b),
            p: x.p | y.p,
            l: cap(sat_add(x.l, y.l)),
            h: cap(sat_add(x.h, y.h)),
            k: both(|a, b| a ^ b),
        },
        "s_lshr_b32" | "s_ashr_i32" | "v_lshr_b32" | "v_ashr_i32" => {
            if (name == "s_ashr_i32" || name == "v_ashr_i32") && x.b >= 0x8000_0000 {
                return UNKNOWN;
            }
            match y.k {
                Some(0) => x,
                Some(k) if k < 32 => {
                    let l = cap(sat_add(
                        x.l >> k,
                        if k < 12 { x.h << (12 - k) } else { 0 },
                    ));
                    let h = if x.p >> 24 != 0 {
                        COUNT_MASK
                    } else {
                        cap(x.h >> k)
                    };
                    Range {
                        b: x.b >> k,
                        p: x.p >> k,
                        l,
                        h,
                        k: x.k.map(|a| a >> k),
                    }
                }
                Some(_) => Range::zero(),
                None => Range {
                    b: x.b,
                    p: smears(x.p),
                    l: COUNT_MASK,
                    h: COUNT_MASK,
                    k: None,
                },
            }
        }
        "s_lshl_b32" | "v_lshl_b32" => match y.k {
            Some(0) => x,
            Some(k) if k < 32 => {
                let l = if k >= 12 { 0 } else { cap(x.l << k) };
                let h = cap(if k < 12 {
                    sat_add(x.l >> (12 - k), x.h << k)
                } else {
                    x.l << (k - 12)
                });
                Range {
                    b: x.b.saturating_mul(1u32 << k),
                    p: x.p << k,
                    l,
                    h,
                    k: x.k.map(|a| a.wrapping_shl(k)),
                }
            }
            Some(_) => Range::zero(),
            None => UNKNOWN,
        },
        "s_min_u32" | "v_min_u32" => Range {
            b: x.b.min(y.b),
            p: x.p | y.p,
            l: x.l.min(y.l),
            h: x.h.min(y.h),
            k: both(|a, b| a.min(b)),
        },
        "s_max_u32" | "v_max_u32" => Range {
            b: x.b.max(y.b),
            p: x.p | y.p,
            l: x.l.max(y.l),
            h: x.h.max(y.h),
            k: both(|a, b| a.max(b)),
        },
        "s_min_i32" | "s_max_i32" | "v_min_i32" | "v_max_i32" => {
            if x.b >= 0x8000_0000 || y.b >= 0x8000_0000 {
                UNKNOWN
            } else if name == "s_min_i32" || name == "v_min_i32" {
                Range {
                    b: x.b.min(y.b),
                    p: x.p | y.p,
                    l: x.l.min(y.l),
                    h: x.h.min(y.h),
                    k: both(|a, b| a.min(b)),
                }
            } else {
                Range {
                    b: x.b.max(y.b),
                    p: x.p | y.p,
                    l: x.l.max(y.l),
                    h: x.h.max(y.h),
                    k: both(|a, b| a.max(b)),
                }
            }
        }
        "s_cselect_b32" | "v_cndmask_b32" => Range {
            b: x.b.max(y.b),
            p: x.p | y.p,
            l: x.l.max(y.l),
            h: x.h.max(y.h),
            k: match (x.k, y.k) {
                (Some(a), Some(b)) if a == b => Some(a),
                _ => None,
            },
        },
        "s_add_u32" | "s_add_i32" | "v_add_u32" | "v_add_i32" => {
            if y.p == 0 {
                x
            } else if x.p == 0 {
                y
            } else {
                Range {
                    b: sat_add(x.b, y.b),
                    p: u32::MAX,
                    l: cap(sat_add(x.l, y.l)),
                    h: cap(sat_add(x.h, y.h) + 1),
                    k: both(|a, b| a.wrapping_add(b)),
                }
            }
        }
        "s_addk_i32" => {
            let k = sext();
            if k as i32 >= 0 {
                Range {
                    b: sat_add(x.b, k),
                    p: u32::MAX,
                    l: cap(sat_add(x.l, k & COUNT_MASK)),
                    h: cap(sat_add(x.h, k >> PRIM_SHIFT) + 1),
                    k: x.k.map(|a| a.wrapping_add(k)),
                }
            } else {
                UNKNOWN
            }
        }
        "s_sub_u32" | "s_sub_i32" | "v_sub_u32" | "v_sub_i32" => {
            if y.p == 0 {
                x
            } else {
                Range {
                    k: both(|a, b| a.wrapping_sub(b)),
                    ..UNKNOWN
                }
            }
        }
        "s_mul_u32" | "s_mul_i32" | "v_mul_u32" | "v_mul_i32" => {
            if x.p == 0 || y.p == 0 {
                Range::zero()
            } else if y.k == Some(1) {
                x
            } else if x.k == Some(1) {
                y
            } else {
                Range {
                    b: x.b.saturating_mul(y.b),
                    p: u32::MAX,
                    l: COUNT_MASK,
                    h: COUNT_MASK,
                    k: both(|a, b| a.wrapping_mul(b)),
                }
            }
        }
        "s_mulk_i32" => {
            let k = sext();
            if k == 1 {
                x
            } else if k as i32 >= 0 {
                Range {
                    b: x.b.saturating_mul(k),
                    p: u32::MAX,
                    l: COUNT_MASK,
                    h: COUNT_MASK,
                    k: x.k.map(|a| a.wrapping_mul(k)),
                }
            } else {
                UNKNOWN
            }
        }
        "s_bfe_u32" | "v_bfe_u32" => match y.k {
            Some(k) => {
                let width = (k >> 16) & 0x7F;
                let offset = k & 0x1F;
                let mask = if width >= 32 {
                    u32::MAX
                } else {
                    (1u32 << width) - 1
                };
                let b = (x.b >> offset).min(mask);
                Range {
                    b,
                    p: mask,
                    l: cap(b),
                    h: if width <= 12 {
                        0
                    } else {
                        cap(b >> PRIM_SHIFT)
                    },
                    k: x.k.map(|a| (a >> offset) & mask),
                }
            }
            None => UNKNOWN,
        },
        _ => UNKNOWN,
    }
}
