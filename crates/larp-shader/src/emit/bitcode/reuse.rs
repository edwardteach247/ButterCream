//! Cross-block reuse of uniform heap descriptors and raw SRV loads (`57-larp-more-better`, W9D+-5).

use std::collections::{HashMap, VecDeque};

use super::opt::{Effect, map_operands};
use super::uniformity::{Control, uniform};
use super::{Bin, Const, FxHashMap, MdDef, Module, Op, V};

/// A descriptor index made of group-uniform values. Keep the leaves as SSA
/// values, so different reads or different dynamic definitions never match.
#[derive(Clone, PartialEq, Eq, Hash)]
enum Index {
    Value(V),
    Binary(Bin, Box<[Index; 2]>),
    Minimum(u32, V, Box<[Index; 2]>),
}

impl Index {
    fn parse(m: &Module, v: V, depth: u32) -> Self {
        if depth != 0
            && let V::Inst(i) = v
        {
            match &m.insts[i as usize].op {
                Op::Bin(op @ (Bin::Add | Bin::And | Bin::Or | Bin::Shl | Bin::LShr), a, b)
                    if m.int_bits(m.type_of(v)) == Some(32) =>
                {
                    return Self::Binary(
                        *op,
                        Box::new([*a, *b].map(|v| Self::parse(m, v, depth - 1))),
                    );
                }
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.binary.i32" => {
                    if let [code, a, b] = args[..]
                        && m.int_k(code) == Some((32, 40))
                    {
                        return Self::Minimum(
                            *f,
                            code,
                            Box::new([a, b].map(|v| Self::parse(m, v, depth - 1))),
                        );
                    }
                }
                _ => {}
            }
        }
        Self::Value(v)
    }

    fn available(&self, dominates: &impl Fn(V) -> bool) -> bool {
        match self {
            Self::Value(v) => dominates(*v),
            Self::Binary(_, args) | Self::Minimum(_, _, args) => {
                args.iter().all(|arg| arg.available(dominates))
            }
        }
    }

    fn emit(&self, m: &mut Module, b: usize) -> V {
        match self {
            Self::Value(v) => *v,
            Self::Binary(op, args) => {
                let [a, c] = args.each_ref().map(|arg| arg.emit(m, b));
                m.bin(b, *op, a, c)
            }
            Self::Minimum(f, code, args) => {
                let [a, c] = args.each_ref().map(|arg| arg.emit(m, b));
                m.call(b, V::Func(*f), vec![*code, a, c])
            }
        }
    }
}

fn substitute(m: &mut Module, replacements: &HashMap<V, V>) {
    if replacements.is_empty() {
        return;
    }
    for blk in &mut m.blocks {
        if let Some(super::Term::CondBr(c, t, f)) = blk.term
            && let Some(&v) = replacements.get(&c)
        {
            blk.term = Some(super::Term::CondBr(v, t, f));
        }
        for &i in blk.body.iter().chain(&blk.phis) {
            map_operands(&mut m.insts[i as usize].op, |v| {
                replacements.get(&v).copied().unwrap_or(v)
            });
        }
    }
}

#[derive(PartialEq, Eq, Hash)]
struct Descriptor {
    annotate: u32,
    create: u32,
    code: V,
    annotation_code: V,
    sampler: V,
    nonuniform: V,
    properties: V,
    index: Index,
}

/// Reuse structurally identical handle pairs on disjoint paths. At the new
/// point every path must encounter the same pair, so an untaken path never
/// starts accessing a descriptor it did not name. The index must also be
/// uniform before the split and all its leaves available there.
pub(super) fn descriptors(m: &mut Module) -> bool {
    if m.blocks.is_empty() {
        return false;
    }
    let control = Control::new(m);
    let tree = &control.tree;
    let mut groups = HashMap::<Descriptor, Vec<(usize, u32)>>::new();
    let mut invariant = control.uniform_phis(m);
    let mut blocked = vec![false; m.blocks.len()];
    for &b in &tree.order {
        for &i in &m.blocks[b].body {
            // Stores don't change bound descriptors. A discard can
            // change whether the indexing instruction ever executes.
            blocked[b] |= matches!(
                &m.insts[i as usize].op,
                Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.discard"
            );
            if blocked[b] {
                continue;
            }
            let Op::Call(annotate, args) = &m.insts[i as usize].op else {
                continue;
            };
            if m.funcs[*annotate as usize].name != "dx.op.annotateHandle" {
                continue;
            }
            let [annotation_code, V::Inst(h), properties] = args[..] else {
                continue;
            };
            if control.owner[h as usize] != b {
                continue;
            }
            let Op::Call(create, args) = &m.insts[h as usize].op else {
                continue;
            };
            let [code, index, sampler, nonuniform] = args[..] else {
                continue;
            };
            if m.funcs[*create as usize].name != "dx.op.createHandleFromHeap"
                || m.int_k(nonuniform) != Some((1, 0))
                || !uniform(m, index, &mut invariant, 48)
            {
                continue;
            }
            let key = Descriptor {
                annotate: *annotate,
                create: *create,
                code,
                annotation_code,
                sampler,
                nonuniform,
                properties,
                index: Index::parse(m, index, 8),
            };
            groups.entry(key).or_default().push((b, i));
        }
    }

    let mut groups: Vec<_> = groups.into_iter().collect();
    groups.sort_by_key(|(_, occurrences)| occurrences[0].1);
    if groups.is_empty() {
        return false;
    }
    let dominates = |a, b| control.dominates(a, b);
    let mut replacements = HashMap::new();
    let mut shared_index = false;
    let mut preheaders = vec![Vec::new(); m.blocks.len()];
    for lp in &control.loops {
        if !matches!(m.blocks[lp.entry].term, Some(super::Term::Br(b)) if b == lp.header) {
            continue;
        }
        let mut b = lp.header;
        while lp.body.contains(&b) {
            preheaders[b].push(lp.entry);
            if blocked[b] {
                break;
            }
            // A conditional body may run zero times. Stay in the prefix
            // every iteration enters before any branch or side effect.
            let Some(super::Term::Br(next)) = m.blocks[b].term else {
                break;
            };
            if next == b || next == lp.header || !control.dominates(b, next) {
                break;
            }
            b = next;
        }
    }
    for (key, group) in groups {
        let available = |b| {
            key.index.available(&|v| control.available(v, b))
                && [
                    key.code,
                    key.annotation_code,
                    key.sampler,
                    key.nonuniform,
                    key.properties,
                ]
                .into_iter()
                .all(|v| control.available(v, b))
        };
        let emit_pair = |m: &mut Module, b| {
            let index = key.index.emit(m, b);
            let handle = m.call(
                b,
                V::Func(key.create),
                vec![key.code, index, key.sampler, key.nonuniform],
            );
            m.call(
                b,
                V::Func(key.annotate),
                vec![key.annotation_code, handle, key.properties],
            )
        };
        let mut hoisted = HashMap::new();
        for &(block, instruction) in &group {
            if let Some(preheader) = preheaders[block].iter().copied().find(|&b| available(b)) {
                let value = *hoisted
                    .entry(preheader)
                    .or_insert_with(|| emit_pair(m, preheader));
                replacements.insert(V::Inst(instruction), value);
            }
        }
        if group.len() < 2 {
            continue;
        }
        let mut anticipated = vec![false; m.blocks.len()];
        let mut queue = VecDeque::new();
        let mut in_group = vec![false; m.blocks.len()];
        for &(b, _) in &group {
            anticipated[b] = true;
            in_group[b] = true;
            queue.push_back(b);
        }
        // Least fixed point. A loop with an exit or cycle avoiding the
        // descriptor does not become anticipated from that cycle alone.
        while let Some(b) = queue.pop_front() {
            for &p in &tree.preds[b] {
                if !anticipated[p]
                    && !blocked[p]
                    && super::successors(m.blocks[p].term)
                        .iter()
                        .all(|&s| anticipated[s])
                {
                    anticipated[p] = true;
                    queue.push_back(p);
                }
            }
        }
        for &b in &tree.order {
            if !anticipated[b] || in_group[b] || !available(b) {
                continue;
            }
            let covered: Vec<_> = group
                .iter()
                .filter(|&&(s, i)| dominates(b, s) && !replacements.contains_key(&V::Inst(i)))
                .collect();
            if covered.len() < 2 {
                continue;
            }
            let annotated = emit_pair(m, b);
            for &&(_, i) in &covered {
                replacements.insert(V::Inst(i), annotated);
            }
        }
        // These paths may skip the descriptor itself. Share only the
        // bounded index math of frequently repeated pairs. The actual
        // heap access stays in its original block.
        if matches!(key.index, Index::Value(_)) {
            continue;
        }
        let remaining: Vec<_> = group
            .iter()
            .copied()
            .filter(|&(_, i)| !replacements.contains_key(&V::Inst(i)))
            .collect();
        if remaining.len() < 3 {
            continue;
        }
        let Some(&common) = tree.order.iter().rev().find(|&&b| {
            !in_group[b] && available(b) && remaining.iter().all(|&(s, _)| dominates(b, s))
        }) else {
            continue;
        };
        let index = key.index.emit(m, common);
        for (_, i) in remaining {
            let Op::Call(_, args) = &m.insts[i as usize].op else {
                unreachable!()
            };
            let V::Inst(h) = args[1] else { unreachable!() };
            let Op::Call(_, args) = &mut m.insts[h as usize].op else {
                unreachable!()
            };
            args[1] = index;
        }
        shared_index = true;
    }
    substitute(m, &replacements);
    shared_index || !replacements.is_empty()
}

#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum RawBase {
    Const,
    Value(V),
}

struct RawLoadCand {
    inst: u32,
    pos: usize,
    delta: u64,
    width: u64,
    offset: V,
}

fn add_const_parts(m: &Module, v: V) -> Option<(V, u64)> {
    let V::Inst(i) = v else { return None };
    let Op::Bin(Bin::Add, a, b) = m.insts[i as usize].op else {
        return None;
    };
    if let Some((32, k)) = m.int_k(b) {
        Some((a, k))
    } else if let Some((32, k)) = m.int_k(a) {
        Some((b, k))
    } else {
        None
    }
}

fn is_biased_raw_base(m: &Module, v: V) -> bool {
    let V::Inst(i) = v else { return false };
    let Op::Bin(Bin::Add, a, b) = m.insts[i as usize].op else {
        return false;
    };
    let ok = |aligned: V, bias: V| {
        m.even_low_bits(aligned, 8) >= 4
            && m.u32_max_bound(bias, 8).is_some_and(|max_b| max_b <= 12)
    };
    ok(a, b) || ok(b, a)
}

fn decompose_raw_offset(m: &Module, mut offset: V) -> Option<(RawBase, u64)> {
    for _ in 0..8 {
        if let Some((inner, 0)) = add_const_parts(m, offset) {
            offset = inner;
        } else {
            break;
        }
    }
    if let Some((32, k)) = m.int_k(offset) {
        return Some((RawBase::Const, k));
    }
    if m.even_low_bits(offset, 8) >= 4 {
        return Some((RawBase::Value(offset), 0));
    }
    let mut cur = offset;
    let mut delta = 0u64;
    for _ in 0..8 {
        let Some((inner, k)) = add_const_parts(m, cur) else {
            break;
        };
        delta = delta.checked_add(k)?;
        if m.even_low_bits(inner, 8) >= 4 {
            return Some((RawBase::Value(inner), delta));
        }
        if is_biased_raw_base(m, inner) && add_const_parts(m, inner).is_none() {
            return Some((RawBase::Value(inner), delta));
        }
        cur = inner;
    }
    if is_biased_raw_base(m, offset) {
        return Some((RawBase::Value(offset), 0));
    }
    None
}

fn flush_raw_loads(
    m: &mut Module,
    body: &[u32],
    group_order: &mut Vec<(u32, V, RawBase)>,
    groups: &mut HashMap<(u32, V, RawBase), Vec<RawLoadCand>>,
    moved: &mut HashMap<u32, (u32, u32)>,
    inserts: &mut Vec<(usize, u32)>,
) {
    for key in group_order.drain(..) {
        let Some(mut cands) = groups.remove(&key) else {
            continue;
        };
        if cands.len() < 2 {
            continue;
        }
        let max_end = match key.2 {
            RawBase::Const => 1u64 << 32,
            RawBase::Value(_) => raw_base_bound(m, key.2).min(16),
        };
        cands.retain(|c| c.delta + c.width <= max_end);
        if cands.len() < 2 {
            continue;
        }
        cands.sort_by_key(|c| (c.delta, c.pos));
        let mut run_start_idx = 0usize;
        while run_start_idx < cands.len() {
            let run_start = cands[run_start_idx].delta;
            let mut run_end = run_start + cands[run_start_idx].width;
            let mut run_end_idx = run_start_idx + 1;
            while run_end_idx < cands.len() {
                let next = &cands[run_end_idx];
                let next_end = next.delta + next.width;
                let merged_end = run_end.max(next_end);
                if next.delta <= run_end && merged_end - run_start <= 16 && merged_end <= max_end {
                    run_end = merged_end;
                    run_end_idx += 1;
                } else {
                    break;
                }
            }
            let run = &cands[run_start_idx..run_end_idx];
            if run.len() >= 2 {
                let mut target = &run[0];
                for c in &run[1..] {
                    if c.pos < target.pos {
                        target = c;
                    }
                }
                let width_dwords = ((run_end - run_start) / 4) as u8;
                let new_offset = match key.2 {
                    RawBase::Const => m.i32(run_start as u32),
                    RawBase::Value(base_v) if run_start == 0 => base_v,
                    RawBase::Value(base_v) => {
                        let reusable = match run[0].offset {
                            V::Inst(oi) => !body[target.pos..].contains(&oi),
                            _ => true,
                        };
                        if reusable {
                            run[0].offset
                        } else {
                            let k = m.i32(run_start as u32);
                            let ty = m.type_of(base_v);
                            let new_id = m.insts.len() as u32;
                            m.insts.push(super::Inst {
                                ty,
                                op: Op::Bin(Bin::Add, base_v, k),
                            });
                            inserts.push((target.pos, new_id));
                            V::Inst(new_id)
                        }
                    }
                };
                let new_mask = m.i8((1u8 << width_dwords) - 1);
                let Op::Call(_, target_args) = &mut m.insts[target.inst as usize].op else {
                    unreachable!()
                };
                target_args[2] = new_offset;
                target_args[4] = new_mask;
                for c in run {
                    let shift = ((c.delta - run_start) / 4) as u32;
                    if c.inst != target.inst || shift != 0 {
                        moved.insert(c.inst, (target.inst, shift));
                    }
                }
            }
            run_start_idx = run_end_idx;
        }
    }
}

fn raw_base_bound(m: &Module, base: RawBase) -> u64 {
    match base {
        RawBase::Const => 1u64 << 32,
        RawBase::Value(v) => {
            let align = m.even_low_bits(v, 8);
            if align >= 4 {
                return 1u64 << align.min(31);
            }
            if let V::Inst(i) = v
                && let Op::Bin(Bin::Add, a, b) = m.insts[i as usize].op
            {
                let headroom = |aligned: V, bias: V| {
                    let al = m.even_low_bits(aligned, 8);
                    if al >= 4
                        && let Some(max_b) = m.u32_max_bound(bias, 8)
                        && max_b <= 12
                    {
                        (1u64 << al.min(31)).saturating_sub(u64::from(max_b))
                    } else {
                        0
                    }
                };
                return headroom(a, b).max(headroom(b, a));
            }
            0
        }
    }
}

fn raw_load_components(m: &Module) -> Vec<Option<u32>> {
    let mut components = vec![Some(0u32); m.insts.len()];
    for block in &m.blocks {
        for &i in block.phis.iter().chain(&block.body) {
            match &m.insts[i as usize].op {
                Op::Extract(V::Inst(load), component) if *component < 4 => {
                    if let Some(mask) = &mut components[*load as usize] {
                        *mask |= 1 << component;
                    }
                }
                op => super::for_each_operand(op, |v| {
                    if let V::Inst(i) = v {
                        components[i as usize] = None;
                    }
                }),
            }
        }
    }
    components
}

fn splice_inserts(body: Vec<u32>, mut inserts: Vec<(usize, u32)>) -> Vec<u32> {
    if inserts.is_empty() {
        return body;
    }
    inserts.sort_by_key(|&(pos, id)| (pos, id));
    let mut new_body = Vec::with_capacity(body.len() + inserts.len());
    let mut next_ins = 0;
    for (pos, &inst_id) in body.iter().enumerate() {
        while next_ins < inserts.len() && inserts[next_ins].0 == pos {
            new_body.push(inserts[next_ins].1);
            next_ins += 1;
        }
        new_body.push(inst_id);
    }
    new_body
}

/// Narrow `dx.op.rawBufferLoad.*` masks to cover only extracted lanes:
/// trailing dead lanes shrink unconditionally for all SRV/UAV raw and structured
/// views; leading dead lanes advance the byte/element offset and remap extracts
/// only when non-wrapping is proven.
fn narrow_raw_loads(m: &mut Module) {
    let components = raw_load_components(m);
    let mut shift_extract = HashMap::<u32, u32>::new();
    for b in 0..m.blocks.len() {
        let mut inserts = Vec::new();
        let body = std::mem::take(&mut m.blocks[b].body);
        for (pos, &i) in body.iter().enumerate() {
            let Op::Call(f, args) = &m.insts[i as usize].op else {
                continue;
            };
            if !matches!(
                m.funcs[*f as usize].name.as_str(),
                "dx.op.rawBufferLoad.f32" | "dx.op.rawBufferLoad.i32"
            ) {
                continue;
            }
            let [_, _, offset, element, mask, alignment] = args[..] else {
                continue;
            };
            let Some((8, old_mask)) = m.int_k(mask) else {
                continue;
            };
            if !matches!(old_mask, 1 | 3 | 7 | 15) {
                continue;
            }
            let Some(used) = components[i as usize] else {
                continue;
            };
            if used == 0 || (u64::from(used) & !old_mask) != 0 {
                continue;
            }
            let lo = used.trailing_zeros();
            let hi = 31 - used.leading_zeros();
            if lo > 0 {
                let shift_bytes = lo * 4;
                let new_count = hi - lo + 1;
                let new_mask = (1u8 << new_count) - 1;
                let is_raw = matches!(
                    element,
                    V::Const(c) if matches!(m.consts[c as usize].1, Const::Undef)
                );
                if is_raw {
                    if m.int_k(alignment) == Some((32, 4))
                        && let Some((base, delta)) = decompose_raw_offset(m, offset)
                    {
                        let new_width = u64::from(new_count) * 4;
                        let bound = raw_base_bound(m, base);
                        if delta.saturating_add(u64::from(shift_bytes) + new_width) <= bound {
                            let new_offset = match base {
                                RawBase::Const => m.i32((delta + u64::from(shift_bytes)) as u32),
                                RawBase::Value(_) => {
                                    let ty = m.type_of(offset);
                                    let op = if let Some((inner, k)) = add_const_parts(m, offset)
                                        && let Ok(k32) = u32::try_from(k)
                                        && let Some(sum) = k32.checked_add(shift_bytes)
                                    {
                                        let k_val = m.i32(sum);
                                        Op::Bin(Bin::Add, inner, k_val)
                                    } else {
                                        let k_val = m.i32(shift_bytes);
                                        Op::Bin(Bin::Add, offset, k_val)
                                    };
                                    let new_id = m.insts.len() as u32;
                                    m.insts.push(super::Inst { ty, op });
                                    inserts.push((pos, new_id));
                                    V::Inst(new_id)
                                }
                            };
                            let new_mask_v = m.i8(new_mask);
                            let Op::Call(_, args) = &mut m.insts[i as usize].op else {
                                unreachable!()
                            };
                            args[2] = new_offset;
                            args[4] = new_mask_v;
                            shift_extract.insert(i, lo);
                            continue;
                        }
                    }
                } else if let Some((32, e)) = m.int_k(element)
                    && let Ok(e32) = u32::try_from(e)
                    && let Some(new_e) = e32.checked_add(shift_bytes)
                {
                    let new_align = m.int_k(alignment).and_then(|(bits, al)| {
                        (bits == 32 && al > 4 && !u64::from(shift_bytes).is_multiple_of(al))
                            .then_some(4u32)
                    });
                    let new_elem_v = m.i32(new_e);
                    let new_mask_v = m.i8(new_mask);
                    let new_align_v = new_align.map(|a| m.i32(a));
                    let Op::Call(_, args) = &mut m.insts[i as usize].op else {
                        unreachable!()
                    };
                    args[3] = new_elem_v;
                    args[4] = new_mask_v;
                    if let Some(a) = new_align_v {
                        args[5] = a;
                    }
                    shift_extract.insert(i, lo);
                    continue;
                }
            }
            let trailing_mask = (1u8 << (hi + 1)) - 1;
            if u64::from(trailing_mask) < old_mask {
                let new_mask_v = m.i8(trailing_mask);
                let Op::Call(_, args) = &mut m.insts[i as usize].op else {
                    unreachable!()
                };
                args[4] = new_mask_v;
            }
        }
        m.blocks[b].body = splice_inserts(body, inserts);
    }
    if !shift_extract.is_empty() {
        for blk in &m.blocks {
            for &i in &blk.body {
                if let Op::Extract(V::Inst(load), component) = &mut m.insts[i as usize].op
                    && let Some(&shift) = shift_extract.get(load)
                {
                    *component -= shift;
                }
            }
        }
    }
}

/// Join adjacent constant-offset or aligned-base raw SRV reads of the same
/// view within one block and between writes/barriers, sorting contiguous runs
/// into `mask = 3/7/15` loads. A raw view bounds each dword individually.
/// Residency/status and structured reads have different rules.
#[allow(dead_code)]
pub(super) fn raw_loads(m: &mut Module) {
    narrow_raw_loads(m);
    let effects = m.effects();
    let components = raw_load_components(m);
    let mut moved = HashMap::new();
    for b in 0..m.blocks.len() {
        let mut group_order = Vec::new();
        let mut groups = HashMap::<(u32, V, RawBase), Vec<RawLoadCand>>::new();
        let mut inserts = Vec::new();
        let body = std::mem::take(&mut m.blocks[b].body);
        for (pos, &i) in body.iter().enumerate() {
            if m.class(&effects, i) == Effect::Writes {
                flush_raw_loads(
                    m,
                    &body,
                    &mut group_order,
                    &mut groups,
                    &mut moved,
                    &mut inserts,
                );
                continue;
            }
            let Op::Call(f, args) = &m.insts[i as usize].op else {
                continue;
            };
            if !matches!(
                m.funcs[*f as usize].name.as_str(),
                "dx.op.rawBufferLoad.f32" | "dx.op.rawBufferLoad.i32"
            ) {
                continue;
            }
            let [_, handle, offset, V::Const(element), mask, alignment] = args[..] else {
                continue;
            };
            let (Some((8, mask)), Some((32, 4))) = (m.int_k(mask), m.int_k(alignment)) else {
                continue;
            };
            if !is_srv(m, handle)
                || !matches!(m.consts[element as usize].1, Const::Undef)
                || !matches!(mask, 1 | 3 | 7 | 15)
                || !components[i as usize]
                    .is_some_and(|used| used != 0 && u64::from(used) & !mask == 0)
            {
                continue;
            }
            let Some((base, delta)) = decompose_raw_offset(m, offset) else {
                continue;
            };
            if !delta.is_multiple_of(4) {
                continue;
            }
            let width = u64::from(mask.count_ones()) * 4;
            let key = (*f, handle, base);
            let list = groups.entry(key).or_insert_with(|| {
                group_order.push(key);
                Vec::new()
            });
            list.push(RawLoadCand {
                inst: i,
                pos,
                delta,
                width,
                offset,
            });
        }
        flush_raw_loads(
            m,
            &body,
            &mut group_order,
            &mut groups,
            &mut moved,
            &mut inserts,
        );
        m.blocks[b].body = splice_inserts(body, inserts);
    }
    for blk in &m.blocks {
        for &i in &blk.body {
            if let Op::Extract(V::Inst(load), component) = &mut m.insts[i as usize].op
                && let Some(&(base, shift)) = moved.get(load)
            {
                *load = base;
                *component += shift;
            }
        }
    }
}

fn is_srv(m: &Module, handle: V) -> bool {
    let V::Inst(id) = handle else { return false };
    let Op::Call(f, args) = &m.insts[id as usize].op else {
        return false;
    };
    if m.funcs[*f as usize].name != "dx.op.annotateHandle" {
        return false;
    }
    let [_, _, V::Const(props)] = args[..] else {
        return false;
    };
    let Const::Aggregate(parts) = &m.consts[props as usize].1 else {
        return false;
    };
    parts
        .first()
        .is_some_and(|&kind| matches!(m.int_k(V::Const(kind)), Some((32, 10..=12))))
}

/// 16-instruction in-block reuse of identical `cbufferLoadLegacy`, `rawBufferLoad`,
/// and `bufferLoad` calls (`54-opex` `82d156a`, `subbonan`, GPL-3.0-or-later, W12D-9b).
///
/// Narrowing masks can make two reads identical after the last merge. Keys on the
/// entire call (overload, handle, offset, element offset, mask, alignment, and row
/// SSA value), clears on any `Effect::Writes` (stores, atomics, barriers, discards),
/// and requires all uses of the duplicate load to be local `Op::Extract`s within the
/// 16-instruction window of the earlier load so register live ranges never widen.
pub(super) fn local_buffer_loads(m: &mut Module) -> bool {
    if m.blocks.is_empty() {
        return false;
    }
    let effects = m.effects();
    let reached = m.reached();
    let mut seen: FxHashMap<(u32, &[V]), (usize, u32)> = FxHashMap::default();
    let mut repl: Vec<(u32, u32)> = Vec::new();
    let mut uses: Option<Vec<u32>> = None;
    for (b, blk) in m.blocks.iter().enumerate() {
        if !reached[b] {
            continue;
        }
        seen.clear();
        for (pos, &id) in blk.body.iter().enumerate() {
            if m.class(&effects, id) == Effect::Writes {
                seen.clear();
                continue;
            }
            let Op::Call(f, args) = &m.insts[id as usize].op else {
                continue;
            };
            let name = &m.funcs[*f as usize].name;
            if !name.starts_with("dx.op.cbufferLoadLegacy.")
                && !name.starts_with("dx.op.rawBufferLoad.")
                && !name.starts_with("dx.op.bufferLoad.")
            {
                continue;
            }
            let first = seen.entry((*f, args.as_slice())).or_insert((pos, id));
            if pos - first.0 > 16 {
                *first = (pos, id);
            } else if first.1 != id {
                let end = (first.0 + 17).min(blk.body.len());
                let extracts = blk.body[pos + 1..end]
                    .iter()
                    .filter(|&&i| {
                        matches!(m.insts[i as usize].op, Op::Extract(V::Inst(x), _) if x == id)
                    })
                    .count();
                let counts = uses.get_or_insert_with(|| {
                    let mut c = m.instruction_uses();
                    for md in &m.mds {
                        if let MdDef::Value(_, V::Inst(u)) = *md {
                            c[u as usize] = c[u as usize].saturating_add(1);
                        }
                    }
                    c
                });
                let total = counts[id as usize] as usize;
                if total > 0 && extracts == total {
                    repl.push((id, first.1));
                }
            }
        }
    }
    if repl.is_empty() {
        return false;
    }
    let mut values = vec![None; m.insts.len()];
    for (id, first) in repl {
        values[id as usize] = Some(V::Inst(first));
    }
    m.rewrite_values(&values);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::{Attr, Term};

    fn function(m: &mut Module, name: &str, args: Vec<super::super::Ty>, opaque: bool) -> V {
        let t = m.int(32);
        let signature = m.func_ty(t, args);
        m.ptr(signature);
        m.function(
            name,
            signature,
            if opaque { None } else { Some(Attr::ReadNone) },
            false,
        )
    }

    #[test]
    fn descriptor_pair_moves_only_to_a_point_that_must_use_it() {
        for skip in [false, true] {
            let mut m = Module::default();
            let i32t = m.int(32);
            let i1t = m.int(1);
            let group = function(&mut m, "dx.op.groupId.i32", vec![i32t; 2], false);
            let create = function(
                &mut m,
                "dx.op.createHandleFromHeap",
                vec![i32t, i32t, i1t, i1t],
                false,
            );
            let annotate = function(&mut m, "dx.op.annotateHandle", vec![i32t; 3], false);
            let sink = function(&mut m, "sink", vec![i32t], true);
            let entry = m.new_block();
            let left = m.new_block();
            let right = m.new_block();
            let right_use = m.new_block();
            let end = m.new_block();
            let k = m.i32(0);
            let offset = m.i32(32);
            let yes = m.bool(false);
            let condition = m.undef(i1t);
            let base = m.call(entry, group, vec![k, k]);
            m.terminate(entry, Term::CondBr(condition, left, right));
            for b in [left, right_use] {
                let index = m.bin(b, Bin::Add, base, offset);
                let h = m.call(b, create, vec![k, index, yes, yes]);
                let h = m.call(b, annotate, vec![k, h, k]);
                m.call(b, sink, vec![h]);
                m.terminate(b, Term::Br(end));
            }
            let next = if skip {
                Term::CondBr(condition, right_use, end)
            } else {
                Term::Br(right_use)
            };
            m.terminate(right, next);
            m.terminate(end, Term::Ret);
            assert_eq!(descriptors(&mut m), !skip);
            assert_eq!(m.blocks[entry].body.len(), if skip { 1 } else { 4 });
        }
    }

    #[test]
    fn loop_handle_moves_to_entry_only_if_the_first_iteration_uses_it() {
        for may_skip in [false, true] {
            let mut m = Module::default();
            let i32t = m.int(32);
            let i1t = m.int(1);
            let create = function(
                &mut m,
                "dx.op.createHandleFromHeap",
                vec![i32t, i32t, i1t, i1t],
                false,
            );
            let annotate = function(&mut m, "dx.op.annotateHandle", vec![i32t; 3], false);
            let sink = function(&mut m, "sink", vec![i32t], true);
            let entry = m.new_block();
            let head = m.new_block();
            let body = m.new_block();
            let exit = m.new_block();
            let code = m.i32(0);
            let slot = m.i32(15);
            let flag = m.bool(false);
            let condition = m.undef(i1t);
            m.terminate(entry, Term::Br(head));
            m.terminate(
                head,
                if may_skip {
                    Term::CondBr(condition, body, exit)
                } else {
                    Term::Br(body)
                },
            );
            let handle = m.call(body, create, vec![code, slot, flag, flag]);
            let annotated = m.call(body, annotate, vec![code, handle, code]);
            m.call(body, sink, vec![annotated]);
            m.terminate(body, Term::CondBr(condition, head, exit));
            m.terminate(exit, Term::Ret);
            assert_eq!(descriptors(&mut m), !may_skip);
            assert_eq!(m.blocks[entry].body.len(), if may_skip { 0 } else { 2 });
        }
    }

    #[test]
    fn raw_components_coalesce_up_to_but_not_across_a_write() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let ret = m.named_struct("test.load", vec![f32t; 4]);
        let sig = m.func_ty(ret, vec![i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(sig);
        let raw = m.function("dx.op.rawBufferLoad.f32", sig, Some(Attr::ReadOnly), false);
        let fence = function(&mut m, "fence", vec![], true);
        let sink = function(&mut m, "sink", vec![f32t; 3], true);
        let b = m.new_block();
        let k = m.i32(0);
        let u = m.undef(i32t);
        let mask = m.i8(1);
        let align = m.i32(4);
        let second = m.i32(4);
        let third = m.i32(8);
        let property_type = m.named_struct("test.properties", vec![i32t; 2]);
        let kind = m.i32(11);
        let props = m.aggregate(property_type, &[kind, k]);
        let annotate = function(
            &mut m,
            "dx.op.annotateHandle",
            vec![i32t, i32t, property_type],
            false,
        );
        let opcode = m.i32(216);
        let handle = m.call(b, annotate, vec![opcode, k, props]);
        let a = m.call(b, raw, vec![k, handle, k, u, mask, align]);
        let x = m.extract(b, a, 0);
        let c = m.call(b, raw, vec![k, handle, second, u, mask, align]);
        let y = m.extract(b, c, 0);
        m.call(b, fence, vec![]);
        let d = m.call(b, raw, vec![k, handle, third, u, mask, align]);
        let z = m.extract(b, d, 0);
        m.call(b, sink, vec![x, y, z]);
        m.terminate(b, Term::Ret);
        raw_loads(&mut m);
        let V::Inst(a_id) = a else { unreachable!() };
        let V::Inst(y_id) = y else { unreachable!() };
        let V::Inst(z_id) = z else { unreachable!() };
        let Op::Call(_, args) = &m.insts[a_id as usize].op else {
            unreachable!()
        };
        assert_eq!(m.int_k(args[4]), Some((8, 3)));
        assert_eq!(m.insts[y_id as usize].op, Op::Extract(a, 1));
        assert_eq!(m.insts[z_id as usize].op, Op::Extract(d, 0));
    }
}
