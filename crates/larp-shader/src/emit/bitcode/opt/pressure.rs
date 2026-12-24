#![allow(dead_code)]
use std::collections::BTreeSet;
use std::ops::Range;

use super::*;

/// Reserve one live-in dword for each register that must be recovered.
/// Only the measured near-cliff windows are eligible. The cap is a
/// scheduling heuristic, never a prediction of the driver allocation.
pub(super) fn cliff_cap(regs: u8, ctx: &OptContext) -> Option<usize> {
    let target = match regs {
        81..=88 => 80,
        97..=112 => 96,
        129..=152 => 128,
        169..=192 => 168,
        _ => return None,
    };
    // One block must actually fit in the extra warps. Refuse unknown
    // shared-memory partitions instead of assuming the largest carveout.
    if ctx.total_lds_dwords != 0 || ctx.host_wave != 32 {
        return None;
    }
    let warps = match ctx.threads {
        Some([x, y, z]) => x.checked_mul(y)?.checked_mul(z)?.div_ceil(32),
        None if !ctx.is_compute && !ctx.is_mesh => 1,
        _ => return None,
    };
    if warps == 0 || warps > 32 {
        return None;
    }
    let resident = |n: u8| (4 * (512 / u32::from(n).next_multiple_of(8))) / warps;
    if resident(target) <= resident(regs) {
        return None;
    }
    Some(32 - usize::from(regs - target))
}

impl Module {
    pub(in crate::emit::bitcode) fn cliff_width(&self, id: u32) -> usize {
        weight(self, self.insts[id as usize].ty).div_ceil(HALF_REG).max(1)
    }
}

pub(in crate::emit::bitcode) const HALF_REG: usize = 2;
pub(super) const HOT_WINDOW: usize = 24 * HALF_REG;

#[derive(Clone, Copy)]
pub(super) struct Use {
    pub block: usize,
    pub instruction: Option<u32>,
}

pub(super) struct Pressure {
    pub tree: Tree,
    pub defs: Vec<usize>,
    pub uses: Vec<Vec<Use>>,
    pub weights: Vec<usize>,
    pub live_in: Vec<BTreeSet<u32>>,
    pub spans: Vec<Vec<(usize, Range<usize>)>>,
    pub points: Vec<Vec<usize>>,
    pub peaks: Vec<usize>,
    pub peak: usize,
}

impl Pressure {
    pub fn new(m: &Module) -> Option<Self> {
        if m.blocks.is_empty() {
            return None;
        }
        let tree = m.dominator_tree();
        let n = m.blocks.len();
        let mut defs = vec![usize::MAX; m.insts.len()];
        let mut uses = vec![Vec::new(); m.insts.len()];
        for &b in &tree.order {
            for &i in m.blocks[b].phis.iter().chain(&m.blocks[b].body) {
                defs[i as usize] = b;
            }
        }

        let mut edge = vec![BTreeSet::new(); n];
        let mut local = vec![BTreeSet::new(); n];
        for &b in &tree.order {
            let block = &m.blocks[b];
            let mut note = |v, at: usize, instruction| {
                if let V::Inst(i) = v {
                    uses[i as usize].push(Use {
                        block: at,
                        instruction,
                    });
                    if defs[i as usize] != at {
                        local[at].insert(i);
                    }
                }
            };
            for &i in &block.body {
                for_each_operand(&m.insts[i as usize].op, |v| note(v, b, Some(i)));
            }
            if let Some(Term::CondBr(v, _, _)) = block.term {
                note(v, b, None);
            }
            for &i in &block.phis {
                if let Op::Phi(incoming) = &m.insts[i as usize].op {
                    for &(v, pred) in incoming {
                        if tree.idom[pred] != usize::MAX {
                            note(v, pred, None);
                            if let V::Inst(source) = v {
                                edge[pred].insert(source);
                            }
                        }
                    }
                }
            }
        }
        let mut live_in = local.clone();
        let mut live_out = edge.clone();
        loop {
            let mut changed = false;
            for &b in tree.order.iter().rev() {
                for &s in successors(m.blocks[b].term).iter() {
                    live_out[b].extend(&live_in[s]);
                }
                for &i in &live_out[b] {
                    if defs[i as usize] != b {
                        changed |= live_in[b].insert(i);
                    }
                }
            }
            if !changed {
                break;
            }
        }

        let weights: Vec<_> = m.insts.iter().map(|i| weight(m, i.ty)).collect();
        let mut spans = vec![Vec::new(); m.insts.len()];
        let mut peaks = vec![0; n];
        let mut points = vec![Vec::new(); n];
        let mut ends = vec![0; m.insts.len()];
        let mut touched = Vec::new();
        for &b in &tree.order {
            let block = &m.blocks[b];
            let last = block.body.len() + 1;
            let mut delta = vec![0isize; last + 1];
            let mut note = |v, end: usize| {
                if let V::Inst(i) = v {
                    let i = i as usize;
                    if ends[i] == 0 {
                        touched.push(i);
                    }
                    ends[i] = end.max(ends[i]);
                }
            };
            for &i in &live_out[b] {
                note(V::Inst(i), last);
            }
            if let Some(Term::CondBr(v, _, _)) = block.term {
                note(v, last);
            }
            for (at, &i) in block.body.iter().enumerate() {
                for_each_operand(&m.insts[i as usize].op, |v| note(v, at + 1));
            }
            let mut span = |i: usize, start: usize| {
                let end = std::mem::take(&mut ends[i]);
                if start < end {
                    let w = weights[i] as isize;
                    delta[start] += w;
                    delta[end] -= w;
                    spans[i].push((b, start..end));
                }
            };
            for (at, &i) in block.body.iter().enumerate() {
                span(i as usize, at + 1);
            }
            for i in touched.drain(..) {
                span(i, 0);
            }
            let mut sum = 0;
            points[b] = delta[..last]
                .iter()
                .map(|d| {
                    sum += d;
                    sum as usize
                })
                .collect();
            peaks[b] = *points[b].iter().max().unwrap();
        }
        let peak = *peaks.iter().max().unwrap();
        Some(Self {
            tree,
            defs,
            uses,
            weights,
            live_in,
            spans,
            points,
            peaks,
            peak,
        })
    }
}

pub(super) fn weight(m: &Module, ty: Ty) -> usize {
    match &m.types[ty.0 as usize] {
        TypeDef::Void | TypeDef::Int(1) | TypeDef::Func(..) => 0,
        TypeDef::Half | TypeDef::Int(2..=16) => 1,
        TypeDef::Double | TypeDef::Int(33..) | TypeDef::Ptr(..) => 4,
        TypeDef::Float | TypeDef::Int(..) => HALF_REG,
        TypeDef::Struct(Some(name), _) if name == "dx.types.Handle" => HALF_REG,
        TypeDef::Struct(_, fields) => fields.iter().map(|&t| weight(m, t)).sum(),
        TypeDef::Array(n, element) => *n as usize * weight(m, *element),
    }
}

pub(super) fn dominates(idom: &[usize], a: usize, mut b: usize) -> bool {
    while b != usize::MAX {
        if a == b {
            return true;
        }
        if idom[b] == b {
            break;
        }
        b = idom[b];
    }
    false
}

pub(super) fn natural_loops(tree: &Tree) -> Vec<Vec<bool>> {
    let mut loops = Vec::new();
    for &header in &tree.order {
        let mut work: Vec<_> = tree.preds[header]
            .iter()
            .copied()
            .filter(|&b| dominates(&tree.idom, header, b))
            .collect();
        if work.is_empty() {
            continue;
        }
        let mut body = vec![false; tree.preds.len()];
        body[header] = true;
        while let Some(b) = work.pop() {
            if !std::mem::replace(&mut body[b], true) {
                work.extend(&tree.preds[b]);
            }
        }
        loops.push(body);
    }
    loops
}

pub(super) fn post_dominators(m: &Module, tree: &Tree) -> Vec<usize> {
    let exit = m.blocks.len();
    let mut reverse = tree.preds.clone();
    reverse.push(Vec::new());
    for &b in &tree.order {
        if successors(m.blocks[b].term).is_empty() {
            reverse[exit].push(b);
        }
    }
    let mut seen = vec![false; exit + 1];
    let mut order = reverse_postorder(&reverse, exit, &mut seen);
    reverse[exit].extend(tree.order.iter().copied().filter(|&b| !seen[b]));
    if order.len() <= tree.order.len() {
        seen.fill(false);
        order = reverse_postorder(&reverse, exit, &mut seen);
    }
    let mut preds: Vec<Vec<_>> = m
        .blocks
        .iter()
        .map(|b| successors(b.term).iter().copied().collect())
        .collect();
    preds.push(Vec::new());
    for &b in &reverse[exit] {
        preds[b].push(exit);
    }
    immediate_dominators(&order, &preds)
}

pub(super) fn reverse_postorder(succ: &[Vec<usize>], root: usize, seen: &mut [bool]) -> Vec<usize> {
    let mut stack = vec![(root, 0)];
    let mut order = Vec::new();
    seen[root] = true;
    while let Some((b, next)) = stack.last_mut() {
        if let Some(&s) = succ[*b].get(*next) {
            *next += 1;
            if !std::mem::replace(&mut seen[s], true) {
                stack.push((s, 0));
            }
        } else {
            order.push(*b);
            stack.pop();
        }
    }
    order.reverse();
    order
}

pub(super) fn immediate_dominators(order: &[usize], preds: &[Vec<usize>]) -> Vec<usize> {
    let mut number = vec![usize::MAX; preds.len()];
    for (rank, &b) in order.iter().enumerate() {
        number[b] = rank;
    }
    let mut idom = vec![usize::MAX; preds.len()];
    idom[order[0]] = order[0];
    loop {
        let mut changed = false;
        for &b in &order[1..] {
            let mut predecessors = preds[b].iter().copied().filter(|&p| idom[p] != usize::MAX);
            let mut common = predecessors.next().unwrap();
            for mut other in predecessors {
                while common != other {
                    if number[common] > number[other] {
                        common = idom[common];
                    } else {
                        other = idom[other];
                    }
                }
            }
            changed |= std::mem::replace(&mut idom[b], common) != common;
        }
        if !changed {
            return idom;
        }
    }
}

pub(super) fn binding_space(m: &Module, mut handle: V) -> Option<u32> {
    while let V::Inst(i) = handle {
        let Op::Call(f, args) = &m.insts[i as usize].op else {
            return None;
        };
        match m.funcs[*f as usize].name.as_str() {
            "dx.op.annotateHandle" => handle = *args.get(1)?,
            "dx.op.createHandleFromBinding" => {
                let V::Const(c) = *args.get(1)? else {
                    return None;
                };
                let Const::Aggregate(fields) = &m.consts[c as usize].1 else {
                    return None;
                };
                let (_, class) = m.int_k(V::Const(*fields.get(3)?))?;
                if class != 2 {
                    return None;
                }
                return m
                    .int_k(V::Const(*fields.get(2)?))
                    .map(|(_, space)| space as u32);
            }
            _ => return None,
        }
    }
    None
}

pub(super) fn pure_alu(m: &Module, op: &Op) -> bool {
    match op {
        Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) => true,
        Op::Call(f, _) => {
            let f = &m.funcs[*f as usize];
            f.attr == Some(Attr::ReadNone)
                && [
                    "unary.",
                    "unaryBits.",
                    "binary.",
                    "tertiary.",
                    "isSpecialFloat.",
                    "dot",
                ]
                .iter()
                .any(|prefix| {
                    f.name
                        .strip_prefix("dx.op.")
                        .is_some_and(|n| n.starts_with(prefix))
                })
        }
        _ => false,
    }
}

/// Half-register scalar weight of a DXIL type (`HALF_REG = 2` = one 32-bit scalar).
///
/// - `Void`, `Int(1)` (tracked separately as predicate), `Func`: `0`
/// - `Half`, `Int(2..=16)`: `1` (0.5 32-bit scalar equivalent)
/// - `Float`, `Int(17..=32)`, `dx.types.Handle`: `2` (1 32-bit scalar)
/// - `Double`, `Int(33..=64)`, `Ptr`: `4` (2 32-bit scalars)
/// - `Struct`, `Array`: sum of element weights
pub(in crate::emit::bitcode) fn type_half_weight(m: &Module, ty: Ty) -> usize {
    match &m.types[ty.0 as usize] {
        TypeDef::Void | TypeDef::Int(1) | TypeDef::Func(..) => 0,
        TypeDef::Half | TypeDef::Int(2..=16) => 1,
        TypeDef::Float | TypeDef::Int(17..=32) => HALF_REG,
        TypeDef::Double | TypeDef::Int(33..=64) | TypeDef::Ptr(..) => 2 * HALF_REG,
        TypeDef::Int(bits) => (bits.div_ceil(32) as usize).saturating_mul(HALF_REG),
        TypeDef::Struct(Some(name), _) if name == "dx.types.Handle" => HALF_REG,
        TypeDef::Struct(_, fields) => fields
            .iter()
            .fold(0usize, |acc, &t| acc.saturating_add(type_half_weight(m, t))),
        TypeDef::Array(n, elem) => (*n as usize).saturating_mul(type_half_weight(m, *elem)),
    }
}

/// Half-register scalar weight of instruction `id`, giving `0` to invocation-constant
/// bound handles (`createHandleFromBinding` / `annotateHandle`) and to aggregate DXIL
/// return structs (`ResRet`/`CBufRet`, whose live lanes are already counted via their
/// extracted scalar uses so we never double-count loads against `opt_config_for`'s
/// calibrated `64`/`80`/`84` VGPR thresholds).
pub(in crate::emit::bitcode) fn scalar_half_weight(m: &Module, id: u32) -> usize {
    let ty = m.insts[id as usize].ty;
    match &m.types[ty.0 as usize] {
        TypeDef::Struct(Some(name), _) if name == "dx.types.Handle" => {
            if m.is_bound_handle(id) { 0 } else { HALF_REG }
        }
        TypeDef::Struct(..) => 0,
        _ => type_half_weight(m, ty),
    }
}

/// True iff `handle` traces through `dx.op.annotateHandle` to an invocation-immutable
/// host constant-bank `dx.op.createHandleFromBinding` (`class == 2` CBV in `space == 0`
/// root constants or `space == 3` host flat descriptor table — never writable guest `space 2`).
pub(in crate::emit::bitcode) fn is_immutable_host_cbv_handle(m: &Module, mut handle: V) -> bool {
    let mut hops = 0usize;
    while let V::Inst(id) = handle {
        if hops >= 4 {
            return false;
        }
        hops += 1;
        let Op::Call(f, args) = &m.insts[id as usize].op else {
            return false;
        };
        match m.funcs[*f as usize].name.as_str() {
            "dx.op.annotateHandle" => {
                let Some(&inner) = args.get(1) else {
                    return false;
                };
                handle = inner;
            }
            "dx.op.createHandleFromBinding" => {
                let Some(&V::Const(c)) = args.get(1) else {
                    return false;
                };
                let Const::Aggregate(fields) = &m.consts[c as usize].1 else {
                    return false;
                };
                let is_cbv = fields
                    .get(3)
                    .and_then(|&fc| m.int_k(V::Const(fc)))
                    .is_some_and(|(_, cls)| cls == 2);
                let is_host_space = fields
                    .get(2)
                    .and_then(|&fc| m.int_k(V::Const(fc)))
                    .is_some_and(|(_, sp)| sp == 0 || sp == 1 || sp == 3);
                return is_cbv && is_host_space;
            }
            _ => return false,
        }
    }
    false
}

/// Returns `true` if `target` can reach itself along CFG edges without revisiting `guard`
/// (catches both deeper natural loops and irreducible multi-entry cycles).
pub(in crate::emit::bitcode) fn can_revisit_without(
    m: &Module,
    target: usize,
    guard: usize,
) -> bool {
    let n = m.blocks.len();
    let mut seen = vec![false; n];
    let mut stack = Vec::new();
    for &s in successors(m.blocks[target].term).iter() {
        if s == target {
            return true;
        }
        if s != guard && !seen[s] {
            seen[s] = true;
            stack.push(s);
        }
    }
    while let Some(cur) = stack.pop() {
        for &s in successors(m.blocks[cur].term).iter() {
            if s == target {
                return true;
            }
            if s != guard && !seen[s] {
                seen[s] = true;
                stack.push(s);
            }
        }
    }
    false
}

/// Fast bitset-backed DXIL live-range & peak-live-scalar register-pressure estimator
/// (`V5-C1`: correlates with NVIDIA regs/thread at `r = 0.98`).
///
/// Tracks 32-bit scalar equivalents (via half-register units: 16-bit = 1, 32-bit = 2,
/// 64-bit = 4, struct/array = sum of elements), separates `i1` predicates, computes
/// exact SSA block `live_in`/`live_out` plus backward in-block def/use sweeps, and
/// identifies natural loops and high-pressure regions.
pub(in crate::emit::bitcode) struct ScalarPressure {
    pub tree: Tree,
    pub def_block: Vec<usize>,
    pub half_weights: Vec<u16>,
    pub is_pred: Vec<bool>,
    pub cross_idx: Vec<u32>,
    pub words: usize,
    /// Values live BEFORE a block's phis/body (excludes the block's own phis).
    pub live_in: Vec<u64>,
    /// Values live at block exit (including outgoing phi edge operands).
    pub live_out: Vec<u64>,
    /// Peak live half-units per block.
    pub block_peak_half: Vec<usize>,
    /// Peak live 32-bit scalar equivalents per block (`block_peak_half.div_ceil(HALF_REG)`).
    pub block_peak_scalars: Vec<usize>,
    /// Peak live `i1` predicates per block.
    pub block_peak_preds: Vec<usize>,
    /// Per-block point pressure in half-units (`pts[pos]` = live half-units immediately
    /// before `body[pos]`, `pts[body.len()]` = live half-units at terminator).
    pub block_points_half: Vec<Vec<usize>>,
    /// Global peak live half-units across all reachable blocks.
    pub peak_half: usize,
    /// Global peak live 32-bit scalar equivalents (`peak_half.div_ceil(HALF_REG)`).
    pub peak_scalars: usize,
    /// Global peak live `i1` predicates.
    pub peak_predicates: usize,
    /// Peak 32-bit scalar equivalents live across any natural loop header entry.
    pub max_loop_backedge_scalars: usize,
    /// Natural loop nesting depth per block.
    pub loop_depth: Vec<u32>,
    /// Sorted natural-loop header IDs containing each block.
    pub block_loops: Vec<Vec<usize>>,
}

impl ScalarPressure {
    pub fn analyze(m: &Module) -> Option<Self> {
        if m.blocks.is_empty() {
            return None;
        }
        Some(Self::analyze_with_tree(m, m.dominator_tree()))
    }

    pub fn analyze_with_tree(m: &Module, tree: Tree) -> Self {
        let nb = m.blocks.len();
        let ni = m.insts.len();

        // 1. Natural loops per block.
        let mut block_loops: Vec<Vec<usize>> = vec![Vec::new(); nb];
        let mut is_loop_header = vec![false; nb];
        let mut in_loop = vec![false; nb];
        let mut work = Vec::new();
        for &h in &tree.order {
            let mut has_back = false;
            in_loop.fill(false);
            work.clear();
            for &p in &tree.preds[h] {
                if dominates(&tree.idom, h, p) {
                    has_back = true;
                    if !in_loop[p] {
                        in_loop[p] = true;
                        work.push(p);
                    }
                }
            }
            if !has_back {
                continue;
            }
            is_loop_header[h] = true;
            in_loop[h] = true;
            while let Some(b) = work.pop() {
                if b == h {
                    continue;
                }
                for &p in &tree.preds[b] {
                    if p < nb && !in_loop[p] {
                        in_loop[p] = true;
                        work.push(p);
                    }
                }
            }
            for (b, &inside) in in_loop.iter().enumerate() {
                if inside {
                    block_loops[b].push(h);
                }
            }
        }
        let mut loop_depth = vec![0u32; nb];
        for b in 0..nb {
            block_loops[b].sort_unstable();
            block_loops[b].dedup();
            loop_depth[b] = block_loops[b].len() as u32;
        }

        // 2. Def blocks, scalar half-weights, and predicate tags.
        let mut def_block = vec![usize::MAX; ni];
        let mut half_weights = vec![0u16; ni];
        let mut is_pred = vec![false; ni];
        for &b in &tree.order {
            for &id in m.blocks[b].phis.iter().chain(&m.blocks[b].body) {
                let idx = id as usize;
                def_block[idx] = b;
                if matches!(m.types[m.insts[idx].ty.0 as usize], TypeDef::Int(1)) {
                    is_pred[idx] = true;
                } else {
                    let w = scalar_half_weight(m, id);
                    half_weights[idx] = w.min(usize::from(u16::MAX)) as u16;
                }
            }
        }

        // 3. Compact cross-block value numbering.
        let mut cross_idx = vec![u32::MAX; ni];
        let mut cross_to_inst: Vec<u32> = Vec::new();
        let mut mark_cross = |id: u32| {
            let idx = id as usize;
            if idx < ni
                && def_block[idx] != usize::MAX
                && (half_weights[idx] != 0 || is_pred[idx])
                && cross_idx[idx] == u32::MAX
            {
                cross_idx[idx] = cross_to_inst.len() as u32;
                cross_to_inst.push(id);
            }
        };
        for &b in &tree.order {
            for &p in &m.blocks[b].phis {
                mark_cross(p);
                if let Op::Phi(incoming) = &m.insts[p as usize].op {
                    for &(v, _) in incoming {
                        if let V::Inst(u) = v {
                            mark_cross(u);
                        }
                    }
                }
            }
            for &id in &m.blocks[b].body {
                for_each_operand(&m.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v
                        && (u as usize) < ni
                        && def_block[u as usize] != b
                    {
                        mark_cross(u);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), _, _)) = m.blocks[b].term
                && (u as usize) < ni
                && def_block[u as usize] != b
            {
                mark_cross(u);
            }
        }

        // 4. Per-block use/def/phi_def sets + phi edge operands.
        let words = cross_to_inst.len().div_ceil(64);
        let mut blk_use = vec![0u64; nb * words];
        let mut blk_def = vec![0u64; nb * words];
        let mut blk_phi_def = vec![0u64; nb * words];
        let mut phi_edges: FxHashMap<(usize, usize), Vec<u32>> = FxHashMap::default();
        if words > 0 {
            for &b in &tree.order {
                let base = b * words;
                for &p in &m.blocks[b].phis {
                    let ci = cross_idx[p as usize];
                    if ci != u32::MAX {
                        blk_phi_def[base + (ci as usize) / 64] |= 1u64 << (ci & 63);
                    }
                    if let Op::Phi(incoming) = &m.insts[p as usize].op {
                        for &(v, from) in incoming {
                            if from < nb
                                && (from == 0 || tree.idom[from] != usize::MAX)
                                && let V::Inst(u) = v
                                && (u as usize) < ni
                            {
                                let uci = cross_idx[u as usize];
                                if uci != u32::MAX {
                                    phi_edges.entry((from, b)).or_default().push(uci);
                                }
                            }
                        }
                    }
                }
                for &id in &m.blocks[b].body {
                    for_each_operand(&m.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v
                            && (u as usize) < ni
                        {
                            let uci = cross_idx[u as usize];
                            if uci != u32::MAX {
                                let w = (uci as usize) / 64;
                                let bit = 1u64 << (uci & 63);
                                if (blk_def[base + w] | blk_phi_def[base + w]) & bit == 0 {
                                    blk_use[base + w] |= bit;
                                }
                            }
                        }
                    });
                    let ci = cross_idx[id as usize];
                    if ci != u32::MAX {
                        blk_def[base + (ci as usize) / 64] |= 1u64 << (ci & 63);
                    }
                }
                if let Some(Term::CondBr(V::Inst(u), _, _)) = m.blocks[b].term
                    && (u as usize) < ni
                {
                    let uci = cross_idx[u as usize];
                    if uci != u32::MAX {
                        let w = (uci as usize) / 64;
                        let bit = 1u64 << (uci & 63);
                        if (blk_def[base + w] | blk_phi_def[base + w]) & bit == 0 {
                            blk_use[base + w] |= bit;
                        }
                    }
                }
            }
        }

        // 5. Exact backward SSA liveness fixed-point.
        let mut live_in = vec![0u64; nb * words];
        let mut live_out = vec![0u64; nb * words];
        if words > 0 {
            let mut new_out = vec![0u64; words];
            loop {
                let mut changed = false;
                for &b in tree.order.iter().rev() {
                    new_out.fill(0);
                    for &s in successors(m.blocks[b].term).iter() {
                        let sb = s * words;
                        for w in 0..words {
                            new_out[w] |= live_in[sb + w] & !blk_phi_def[sb + w];
                        }
                        if let Some(edge_vals) = phi_edges.get(&(b, s)) {
                            for &uci in edge_vals {
                                new_out[(uci as usize) / 64] |= 1u64 << (uci & 63);
                            }
                        }
                    }
                    let bb = b * words;
                    for w in 0..words {
                        let o = new_out[w];
                        let i_val =
                            blk_use[bb + w] | (o & !(blk_def[bb + w] | blk_phi_def[bb + w]));
                        if o != live_out[bb + w] || i_val != live_in[bb + w] {
                            live_out[bb + w] = o;
                            live_in[bb + w] = i_val;
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
        }

        // 6. Per-block backward def/use sweep.
        let effects = m.effects();
        let mut block_peak_half = vec![0usize; nb];
        let mut block_peak_scalars = vec![0usize; nb];
        let mut block_peak_preds = vec![0usize; nb];
        let mut block_points_half = vec![Vec::new(); nb];
        let mut peak_half = 0usize;
        let mut peak_predicates = 0usize;
        let mut max_loop_backedge_half = 0usize;

        let mut live_cross = vec![0u64; words];
        let mut live_local: FxHashSet<u32> = FxHashSet::default();

        for &b in &tree.order {
            let mut cur_half = 0usize;
            let mut cur_pred = 0usize;
            if words > 0 {
                let bb = b * words;
                for w in 0..words {
                    let mut bits = live_out[bb + w];
                    live_cross[w] = bits;
                    while bits != 0 {
                        let tz = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let id = cross_to_inst[w * 64 + tz] as usize;
                        cur_half += usize::from(half_weights[id]);
                        cur_pred += usize::from(is_pred[id]);
                    }
                }
            }
            live_local.clear();

            let add_val = |u: u32,
                           live_cross: &mut [u64],
                           live_local: &mut FxHashSet<u32>,
                           cur_half: &mut usize,
                           cur_pred: &mut usize| {
                let ui = u as usize;
                if ui >= ni || def_block[ui] == usize::MAX {
                    return;
                }
                if half_weights[ui] == 0 && !is_pred[ui] {
                    return;
                }
                let ci = cross_idx[ui];
                let newly_live = if ci != u32::MAX {
                    let w = (ci as usize) / 64;
                    let bit = 1u64 << (ci & 63);
                    if live_cross[w] & bit == 0 {
                        live_cross[w] |= bit;
                        true
                    } else {
                        false
                    }
                } else {
                    live_local.insert(u)
                };
                if newly_live {
                    *cur_half += usize::from(half_weights[ui]);
                    *cur_pred += usize::from(is_pred[ui]);
                }
            };

            if let Some(Term::CondBr(V::Inst(u), _, _)) = m.blocks[b].term {
                add_val(u, &mut live_cross, &mut live_local, &mut cur_half, &mut cur_pred);
            }

            let body = &m.blocks[b].body;
            let mut pts = vec![0usize; body.len() + 1];
            pts[body.len()] = cur_half;
            let mut b_peak_half = cur_half;
            let mut b_peak_pred = cur_pred;

            for (pos, &id) in body.iter().enumerate().rev() {
                let ii = id as usize;
                let mut was_live = false;
                if ii < ni && (half_weights[ii] != 0 || is_pred[ii]) {
                    let ci = cross_idx[ii];
                    if ci != u32::MAX {
                        let w = (ci as usize) / 64;
                        let bit = 1u64 << (ci & 63);
                        if live_cross[w] & bit != 0 {
                            live_cross[w] &= !bit;
                            cur_half = cur_half.saturating_sub(usize::from(half_weights[ii]));
                            cur_pred = cur_pred.saturating_sub(usize::from(is_pred[ii]));
                            was_live = true;
                        }
                    } else if live_local.remove(&id) {
                        cur_half = cur_half.saturating_sub(usize::from(half_weights[ii]));
                        cur_pred = cur_pred.saturating_sub(usize::from(is_pred[ii]));
                        was_live = true;
                    }
                }
                if !was_live && !m.has_effect(&effects, id) {
                    pts[pos] = cur_half;
                    continue;
                }
                for_each_operand(&m.insts[ii].op, |v| {
                    if let V::Inst(u) = v {
                        add_val(u, &mut live_cross, &mut live_local, &mut cur_half, &mut cur_pred);
                    }
                });
                pts[pos] = cur_half;
                b_peak_half = b_peak_half.max(cur_half);
                b_peak_pred = b_peak_pred.max(cur_pred);
            }

            if is_loop_header[b] && words > 0 {
                let mut hdr_half = 0usize;
                let bb = b * words;
                for w in 0..words {
                    let mut bits = live_in[bb + w];
                    while bits != 0 {
                        let tz = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let id = cross_to_inst[w * 64 + tz] as usize;
                        hdr_half += usize::from(half_weights[id]);
                    }
                }
                max_loop_backedge_half = max_loop_backedge_half.max(hdr_half);
            }
            block_peak_half[b] = b_peak_half;
            block_peak_scalars[b] = b_peak_half.div_ceil(HALF_REG);
            block_peak_preds[b] = b_peak_pred;
            block_points_half[b] = pts;
            peak_half = peak_half.max(b_peak_half);
            peak_predicates = peak_predicates.max(b_peak_pred);
        }

        Self {
            tree,
            def_block,
            half_weights,
            is_pred,
            cross_idx,
            words,
            live_in,
            live_out,
            block_peak_half,
            block_peak_scalars,
            block_peak_preds,
            block_points_half,
            peak_half,
            peak_scalars: peak_half.div_ceil(HALF_REG),
            peak_predicates,
            max_loop_backedge_scalars: max_loop_backedge_half.div_ceil(HALF_REG),
            loop_depth,
            block_loops,
        }
    }

    #[inline]
    pub fn is_live_in(&self, block: usize, inst: u32) -> bool {
        if self.words == 0 {
            return false;
        }
        let Some(&ci) = self.cross_idx.get(inst as usize) else {
            return false;
        };
        if ci == u32::MAX {
            return false;
        }
        (self.live_in[block * self.words + (ci as usize) / 64] & (1u64 << (ci & 63))) != 0
    }

    #[inline]
    pub fn is_live_out(&self, block: usize, inst: u32) -> bool {
        if self.words == 0 {
            return false;
        }
        let Some(&ci) = self.cross_idx.get(inst as usize) else {
            return false;
        };
        if ci == u32::MAX {
            return false;
        }
        (self.live_out[block * self.words + (ci as usize) / 64] & (1u64 << (ci & 63))) != 0
    }

    /// Mask of blocks whose peak live scalars meet or exceed `threshold_scalars`.
    pub fn hot_blocks(&self, threshold_scalars: usize) -> Vec<bool> {
        self.block_peak_scalars
            .iter()
            .map(|&s| s >= threshold_scalars)
            .collect()
    }

    /// Reachable blocks forming the high-pressure region (`peak_scalars >= threshold_scalars`).
    pub fn high_pressure_region_blocks(&self, threshold_scalars: usize) -> Vec<usize> {
        self.tree
            .order
            .iter()
            .copied()
            .filter(|&b| self.block_peak_scalars[b] >= threshold_scalars)
            .collect()
    }

    /// True iff `inst` is live across the entry or exit of at least one block in `hot`.
    pub fn spans_hot_region(&self, inst: u32, hot: &[bool]) -> bool {
        if self.words == 0 {
            return false;
        }
        let Some(&ci) = self.cross_idx.get(inst as usize) else {
            return false;
        };
        if ci == u32::MAX {
            return false;
        }
        let w = (ci as usize) / 64;
        let bit = 1u64 << (ci & 63);
        self.tree.order.iter().any(|&b| {
            hot[b]
                && ((self.live_in[b * self.words + w] | self.live_out[b * self.words + w]) & bit)
                    != 0
        })
    }

    /// True iff every natural loop containing `to` also contains `from` (moving/cloning
    /// from `from` to `to` never enters a deeper or distinct natural loop).
    #[inline]
    pub fn same_or_outer_loop(&self, from: usize, to: usize) -> bool {
        self.block_loops[to]
            .iter()
            .all(|h| self.block_loops[from].binary_search(h).is_ok())
    }
}

#[test]
fn blackwell_only_budgets_cliffs_that_fit_more_groups() {
    let mut ctx = OptContext { host_wave: 32, ..OptContext::default() };
    for r in [80, 89, 96, 113, 128, 153, 168, 193, 248, 255] {
        assert_eq!(cliff_cap(r, &ctx), None);
    }
    for r in [81, 88, 97, 112, 129, 152, 169, 192] {
        assert!(cliff_cap(r, &ctx).is_some());
    }
    ctx.is_compute = true;
    ctx.threads = Some([16, 16, 1]);
    assert_eq!(cliff_cap(169, &ctx), None);
    assert_eq!(cliff_cap(97, &ctx), None);
    assert_eq!(cliff_cap(129, &ctx), Some(31));
    ctx.total_lds_dwords = 1;
    assert_eq!(cliff_cap(129, &ctx), None);
    ctx.total_lds_dwords = 0;
    ctx.host_wave = 64;
    assert_eq!(cliff_cap(129, &ctx), None);
}

#[test]
fn scalar_pressure_counts_half_f32_i64_struct_predicates_and_hot_regions() {
    let mut m = Module::default();
    let f16t = m.half();
    let f32t = m.float();
    let i32t = m.int(32);
    let i64t = m.int(64);
    let i1t = m.int(1);
    let vec4 = m.named_struct("test.vec4", vec![f32t; 4]);
    let p_h = m.global("gh", f16t, 3);
    let p_f = m.global("gf", f32t, 3);
    let p_i64 = m.global("gi64", i64t, 3);
    let p_i1 = m.global("gi1", i1t, 3);
    let p_v4 = m.global("gv4", vec4, 3);

    let entry = m.new_block();
    let hot = m.new_block();
    let exit = m.new_block();

    // Entry defines: 4 halfs (2 scalars), 2 f32s (2 scalars), 2 i64s (4 scalars),
    // 1 aggregate struct{f32; 4} (0 scalars — aggregate return carriers like ResRet/CBufRet
    // are counted via their extracted lanes so loads are never double-counted), and
    // 3 i1 predicates (0 scalars, 3 preds) => 8 scalars live-out!
    let hs: Vec<V> = (0..4).map(|_| m.load(entry, p_h)).collect();
    let fs: Vec<V> = (0..2).map(|_| m.load(entry, p_f)).collect();
    let ds: Vec<V> = (0..2).map(|_| m.load(entry, p_i64)).collect();
    let ps: Vec<V> = (0..3).map(|_| m.load(entry, p_i1)).collect();
    let v4 = m.load(entry, p_v4);
    m.terminate(entry, Term::Br(hot));

    // Hot block adds 6 local f32 temporaries live simultaneously => 8 + 6 = 14 scalars!
    let temps: Vec<V> = (0..6).map(|_| m.load(hot, p_f)).collect();
    for &t in &temps {
        m.store(hot, p_f, t);
    }
    m.terminate(hot, Term::Br(exit));

    // Exit consumes everything defined in entry.
    for &h in &hs {
        m.store(exit, p_h, h);
    }
    for &f in &fs {
        m.store(exit, p_f, f);
    }
    for &d in &ds {
        m.store(exit, p_i64, d);
    }
    for &p in &ps {
        m.store(exit, p_i1, p);
    }
    m.store(exit, p_v4, v4);
    m.terminate(exit, Term::Ret);
    let _ = i32t;

    let sp = ScalarPressure::analyze(&m).expect("pressure");
    assert_eq!(sp.block_peak_scalars[entry], 8);
    assert_eq!(sp.block_peak_scalars[hot], 14);
    assert_eq!(sp.block_peak_scalars[exit], 8);
    assert_eq!(sp.peak_scalars, 14);
    assert_eq!(sp.peak_predicates, 3);
    assert_eq!(sp.high_pressure_region_blocks(12), vec![hot]);
    let hot_mask = sp.hot_blocks(12);
    let V::Inst(v4_id) = v4 else { panic!() };
    let V::Inst(f0_id) = fs[0] else { panic!() };
    let V::Inst(t0_id) = temps[0] else { panic!() };
    assert_eq!(sp.half_weights[v4_id as usize], 0);
    assert!(sp.spans_hot_region(f0_id, &hot_mask));
    assert!(!sp.spans_hot_region(t0_id, &hot_mask));
}
