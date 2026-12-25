//! W32 M2 Lever 2 (`LARP_W32_CBV_REMAT`): Zero-ALU constant-bank `cbufferLoadLegacy`
//! and single-op constant-offset integer rematerialization across high-pressure (`>= 120r`)
//! Blackwell `sm_120` hotspots (`57-larp-more-better`, W9D+-5).
//!
//! Strictly bit-exact (`0` ULP) & cold-review hardened:
//! - Class 1 clones ONLY invocation-immutable host constant-bank `dx.op.cbufferLoadLegacy.*`
//!   (`ResBind` class == CBV `2` AND `space == 0` (`cb0` root constants) or `space == 3`
//!   (host flat descriptor table), never writable/volatile guest `space2` buffers) together
//!   with its `Op::Extract` lanes right before the first use in each distant target block.
//! - Class 2 clones single-op integer `Bin(Add|Sub|Or|And|Shl|LShr, base, const)` ONLY when
//!   `base` is ALREADY live through the use position in `use_b` (never extends `base`'s live
//!   range) and the original instruction has no PHI-edge uses (never overlaps a PHI-kept copy).
//! - Both classes reject any `use_b` reachable from itself without revisiting `def_b`
//!   (blocks BOTH deeper natural loops AND irreducible multi-entry cycles).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::pressure::{HALF_REG, Pressure, natural_loops, pure_alu};
use super::*;

const CLIFF_THRESHOLD: usize = 120 * HALF_REG;
/// Non-Blackwell occupancy-pressure threshold (64 32-bit registers) for `shifts_at_use`.
const NON_BW_PRESSURE_THRESHOLD: usize = 64 * HALF_REG;

#[cfg(test)]
thread_local! {
    static TEST_CBV_SHIFTS_AT_USE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// `LARP_CBV_SHIFTS_AT_USE` (default ON; `0`/`off`/`false`/`no` disables non-Blackwell
/// `(cbv >> n) & k` rematerialization across high-pressure loops).
pub(crate) fn cbv_shifts_at_use_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_CBV_SHIFTS_AT_USE.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_CBV_SHIFTS_AT_USE")
                .ok()
                .as_deref()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "off" | "false" | "no")
        )
    })
}

pub(super) fn is_immutable_host_cbv_handle(m: &Module, mut v: V) -> bool {
    let mut hops = 0usize;
    while let V::Inst(id) = v {
        if hops >= 4 {
            return false;
        }
        hops += 1;
        match &m.insts[id as usize].op {
            Op::Call(f, args) => match m.funcs[*f as usize].name.as_str() {
                "dx.op.annotateHandle" => {
                    let Some(&inner) = args.get(1) else {
                        return false;
                    };
                    v = inner;
                }
                "dx.op.createHandleFromBinding" => {
                    let Some(&V::Const(c)) = args.get(1) else {
                        return false;
                    };
                    let Const::Aggregate(fields) = &m.consts[c as usize].1 else {
                        return false;
                    };
                    // ResBind fields: [lower, upper, space, class].
                    // Class 2 == CBV; restrict strictly to invocation-immutable host spaces:
                    // space 0 (`cb0` root user data) and space 3 (host flat descriptor table).
                    let is_cbv = fields
                        .get(3)
                        .and_then(|&fc| m.int_k(V::Const(fc)))
                        .is_some_and(|(_, cls)| cls == 2);
                    let is_host_const_space = fields
                        .get(2)
                        .and_then(|&fc| m.int_k(V::Const(fc)))
                        .is_some_and(|(_, sp)| sp == 0 || sp == 3);
                    return is_cbv && is_host_const_space;
                }
                _ => return false,
            },
            _ => return false,
        }
    }
    false
}

fn is_remat_cbv_load(m: &Module, id: u32) -> Option<u32> {
    let Op::Call(f, args) = &m.insts[id as usize].op else {
        return None;
    };
    if !m.funcs[*f as usize]
        .name
        .starts_with("dx.op.cbufferLoadLegacy.")
    {
        return None;
    }
    if args.len() < 3 || m.int_k(args[2]).is_none() {
        return None;
    }
    let V::Inst(h_id) = args[1] else {
        return None;
    };
    if !is_immutable_host_cbv_handle(m, V::Inst(h_id)) {
        return None;
    }
    Some(h_id)
}

fn is_single_op_const_offset(m: &Module, id: u32) -> Option<u32> {
    let inst = &m.insts[id as usize];
    m.int_bits(inst.ty)?;
    let Op::Bin(op, a, b) = &inst.op else {
        return None;
    };
    match (op, a, b) {
        (
            Bin::Add | Bin::Sub | Bin::Or | Bin::And | Bin::Shl | Bin::LShr,
            V::Inst(base),
            V::Const(_),
        ) => Some(*base),
        (Bin::Add | Bin::Or | Bin::And, V::Const(_), V::Inst(base)) => Some(*base),
        _ => None,
    }
}

fn dominates(idom: &[usize], a: usize, mut b: usize) -> bool {
    let mut steps = 0usize;
    let n = idom.len();
    while b < n && steps <= n {
        if b == a {
            return true;
        }
        let next = idom[b];
        if next == b || next == usize::MAX {
            break;
        }
        b = next;
        steps += 1;
    }
    false
}

/// Returns `true` if `use_b` can reach itself again along CFG edges without
/// revisiting `def_b` (blocks both deeper natural loops and irreducible cycles).
fn can_revisit_without(m: &Module, use_b: usize, def_b: usize) -> bool {
    let n = m.blocks.len();
    let mut seen = vec![false; n];
    let mut stack = Vec::new();
    for &s in successors(m.blocks[use_b].term).iter() {
        if s == use_b {
            return true;
        }
        if s != def_b && !seen[s] {
            seen[s] = true;
            stack.push(s);
        }
    }
    while let Some(cur) = stack.pop() {
        for &s in successors(m.blocks[cur].term).iter() {
            if s == use_b {
                return true;
            }
            if s != def_b && !seen[s] {
                seen[s] = true;
                stack.push(s);
            }
        }
    }
    false
}

impl Module {
    /// Pure-Rust non-Blackwell `shifts_at_use` (`115-larp-even-better`, GPL-3.0-or-later;
    /// `LARP_CBV_SHIFTS_AT_USE`, default ON, `=0` kill-switch): rematerializes `(cbv >> n) & k`
    /// from an invocation-immutable host constant buffer (`space 0` / `space 3`, CBV class 2)
    /// into each reader block when the value crosses a loop and register pressure warrants it.
    pub(crate) fn shifts_at_use(&mut self) -> bool {
        if crate::emit::host_blackwell()
            || !cbv_shifts_at_use_enabled()
            || self.blocks.len() < 2
            || self.insts.is_empty()
        {
            return false;
        }
        let Some(p) = Pressure::new(self) else {
            return false;
        };
        if p.peak < NON_BW_PRESSURE_THRESHOLD {
            return false;
        }
        let loops = natural_loops(&p.tree);
        let headers: Vec<usize> = loops
            .iter()
            .filter_map(|l| p.tree.order.iter().copied().find(|&b| l[b]))
            .collect();
        if headers.is_empty() {
            return false;
        }
        let mut taken_by_phi = BTreeSet::new();
        for b in &self.blocks {
            for &q in &b.phis {
                if let Op::Phi(incoming) = &self.insts[q as usize].op {
                    taken_by_phi.extend(incoming.iter().filter_map(|e| {
                        if let V::Inst(i) = e.0 {
                            Some(i)
                        } else {
                            None
                        }
                    }));
                }
            }
        }
        let mut plans: Vec<(u32, Vec<u32>, u32, Vec<usize>)> = Vec::new();
        for i in 0..self.insts.len() as u32 {
            let home = p.defs[i as usize];
            if home == usize::MAX
                || !matches!(self.insts[i as usize].op, Op::Bin(Bin::And, ..))
                || taken_by_phi.contains(&i)
                || !headers.iter().any(|&h| p.live_in[h].contains(&i))
                || !p.tree.order.iter().any(|&b| {
                    p.peaks[b] >= NON_BW_PRESSURE_THRESHOLD && p.live_in[b].contains(&i)
                })
            {
                continue;
            }
            let Some((recipe, h_id)) = self.fixed_row_recipe(i) else {
                continue;
            };
            let h_def_b = p.defs[h_id as usize];
            if h_def_b == usize::MAX {
                continue;
            }
            let mut readers: Vec<usize> = p.uses[i as usize]
                .iter()
                .map(|u| u.block)
                .filter(|&b| {
                    b != home
                        && dominates(&p.tree.idom, h_def_b, b)
                        && (h_def_b == 0 || p.live_in[b].contains(&h_id))
                })
                .collect();
            readers.sort_unstable();
            readers.dedup();
            if !readers.is_empty() {
                plans.push((i, recipe, h_id, readers));
            }
        }
        let mut done = false;
        for (i, recipe, _h_id, readers) in plans {
            let old = V::Inst(i);
            for b in readers {
                let first = self.blocks[b].body.iter().position(|&id| {
                    let mut reads = false;
                    for_each_operand(&self.insts[id as usize].op, |v| reads |= v == old);
                    reads
                });
                let Some(first) = first else { continue };
                let mut names: HashMap<u32, u32> = HashMap::default();
                let mut fresh = Vec::with_capacity(recipe.len());
                for &r in &recipe {
                    let mut inst = self.insts[r as usize].clone();
                    map_operands(&mut inst.op, |v| match v {
                        V::Inst(x) => V::Inst(names.get(&x).copied().unwrap_or(x)),
                        v => v,
                    });
                    let id = self.insts.len() as u32;
                    self.insts.push(inst);
                    names.insert(r, id);
                    fresh.push(id);
                }
                let new = V::Inst(names[&i]);
                for k in first..self.blocks[b].body.len() {
                    let id = self.blocks[b].body[k];
                    map_operands(&mut self.insts[id as usize].op, |v| {
                        if v == old { new } else { v }
                    });
                }
                self.blocks[b].body.splice(first..first, fresh);
                done = true;
            }
        }
        if done {
            self.drop_dead_insts();
        }
        done
    }

    /// The load, extract, optional shift, and mask deriving `i` from a fixed row of an
    /// immutable host constant buffer (`space 0` / `space 3`, CBV class 2), in program order,
    /// paired with the CBV handle instruction id.
    fn fixed_row_recipe(&self, i: u32) -> Option<(Vec<u32>, u32)> {
        self.int_bits(self.insts[i as usize].ty)?;
        let mut out = vec![i];
        let mut at = i;
        while out.len() <= 4 {
            let mut inputs = Vec::new();
            for_each_operand(&self.insts[at as usize].op, |v| {
                if let V::Inst(x) = v {
                    inputs.push(x);
                }
            });
            let [input] = inputs[..] else { return None };
            match &self.insts[at as usize].op {
                Op::Call(f, args)
                    if self.funcs[*f as usize]
                        .name
                        .starts_with("dx.op.cbufferLoadLegacy.") =>
                {
                    let Some(&V::Inst(h_id)) = args.get(1) else {
                        return None;
                    };
                    let fixed = args.len() >= 3
                        && self.int_k(args[2]).is_some()
                        && is_immutable_host_cbv_handle(self, args[1]);
                    out.reverse();
                    return fixed.then_some((out, h_id));
                }
                Op::Extract(..) => {}
                op if pure_alu(self, op) => {}
                _ => return None,
            }
            out.push(input);
            at = input;
        }
        None
    }

    pub(crate) fn pass_w32_cbv_remat(&mut self) -> bool {
        if self.blocks.len() < 2 || self.insts.is_empty() {
            return false;
        }
        let shifted = if !crate::emit::host_blackwell() && cbv_shifts_at_use_enabled() {
            self.shifts_at_use()
        } else {
            false
        };
        let Some(p) = Pressure::new(self) else {
            return shifted;
        };
        if p.peak < CLIFF_THRESHOLD {
            return shifted;
        }

        let n_blocks = self.blocks.len();
        let n_insts = self.insts.len();
        let loops = natural_loops(&p.tree);
        let loops_of: Vec<Vec<usize>> = (0..n_blocks)
            .map(|b| (0..loops.len()).filter(|&l| loops[l][b]).collect())
            .collect();
        let mut revisit_cache: HashMap<(usize, usize), bool> = HashMap::new();
        let mut safe_freq = |def_b: usize, use_b: usize| -> bool {
            if !loops_of[use_b]
                .iter()
                .all(|l| loops_of[def_b].binary_search(l).is_ok())
            {
                return false;
            }
            !*revisit_cache
                .entry((use_b, def_b))
                .or_insert_with(|| can_revisit_without(self, use_b, def_b))
        };

        // Track which values cross at least one hot block (peak >= CLIFF_THRESHOLD).
        let mut crosses_hot = vec![false; n_insts];
        for &b in &p.tree.order {
            if p.peaks[b] >= CLIFF_THRESHOLD {
                for &v in &p.live_in[b] {
                    if (v as usize) < n_insts {
                        crosses_hot[v as usize] = true;
                    }
                }
            }
        }

        // Track values referenced by any Op::Phi (so Class 2 never overlaps a PHI-kept original).
        let mut has_phi_use = vec![false; n_insts];
        for &b in &p.tree.order {
            for &phi_id in &self.blocks[b].phis {
                if let Op::Phi(ref inc) = self.insts[phi_id as usize].op {
                    for &(v, _) in inc {
                        if let V::Inst(u) = v
                            && (u as usize) < n_insts
                        {
                            has_phi_use[u as usize] = true;
                        }
                    }
                }
            }
        }

        // Collect per-block non-PHI uses: map (val_id, use_b) -> (first_pos, last_pos).
        let mut non_phi_use_pos: HashMap<(u32, usize), (usize, usize)> = HashMap::new();
        for &b in &p.tree.order {
            let term_pos = self.blocks[b].body.len();
            for (pos, &inst_id) in self.blocks[b].body.iter().enumerate() {
                for_each_operand(&self.insts[inst_id as usize].op, |v| {
                    if let V::Inst(u) = v
                        && (u as usize) < n_insts
                    {
                        non_phi_use_pos
                            .entry((u, b))
                            .and_modify(|e| {
                                e.0 = e.0.min(pos);
                                e.1 = e.1.max(pos);
                            })
                            .or_insert((pos, pos));
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), _, _)) = self.blocks[b].term
                && (u as usize) < n_insts
            {
                non_phi_use_pos
                    .entry((u, b))
                    .and_modify(|e| e.1 = e.1.max(term_pos))
                    .or_insert((usize::MAX, term_pos));
            }
        }

        // Helper: is `val_id` already live through position `pos` in `use_b` (so cloning at `pos`
        // does not extend `val_id`'s live range inside `use_b`)?
        let live_at_pos = |val_id: u32, use_b: usize, pos: usize| -> bool {
            let pt = if pos == usize::MAX {
                self.blocks[use_b].body.len()
            } else {
                pos + 1
            };
            p.spans[val_id as usize]
                .iter()
                .any(|(sb, r)| *sb == use_b && r.start <= pt && pt <= r.end)
        };

        // Index Class 1: immutable host CBV loads (`space0`/`space3`) and their Op::Extract children.
        let mut cbv_handle: HashMap<u32, u32> = HashMap::new();
        for id in 0..n_insts as u32 {
            if p.defs[id as usize] != usize::MAX
                && let Some(h_id) = is_remat_cbv_load(self, id)
            {
                cbv_handle.insert(id, h_id);
            }
        }

        // Plan Class 1 clones: (use_b, cb_id) -> (earliest_pos, BTreeSet<(extract_id, lane)>)
        let mut cbv_plans: BTreeMap<(usize, u32), (usize, BTreeSet<(u32, u32)>)> = BTreeMap::new();
        for id in 0..n_insts as u32 {
            let def_b = p.defs[id as usize];
            if def_b == usize::MAX || !crosses_hot[id as usize] {
                continue;
            }
            let Op::Extract(V::Inst(cb_id), lane) = self.insts[id as usize].op else {
                continue;
            };
            let Some(&h_id) = cbv_handle.get(&cb_id) else {
                continue;
            };
            let cb_def_b = p.defs[cb_id as usize];
            let h_def_b = p.defs[h_id as usize];
            if cb_def_b == usize::MAX || h_def_b == usize::MAX {
                continue;
            }
            for u in &p.uses[id as usize] {
                let use_b = u.block;
                if use_b == def_b || use_b == cb_def_b {
                    continue;
                }
                if !safe_freq(cb_def_b, use_b) {
                    continue;
                }
                if !dominates(&p.tree.idom, h_def_b, use_b) {
                    continue;
                }
                // Handle must already be live at use_b (or defined in block 0, zero-cost constant handle).
                if h_def_b != 0 && !p.live_in[use_b].contains(&h_id) {
                    continue;
                }
                let Some(&(first_pos, _)) = non_phi_use_pos.get(&(id, use_b)) else {
                    continue;
                };
                let entry = cbv_plans
                    .entry((use_b, cb_id))
                    .or_insert_with(|| (first_pos, BTreeSet::new()));
                entry.0 = entry.0.min(first_pos);
                entry.1.insert((id, lane));
            }
        }

        // Plan Class 2 clones: (use_b, bin_id) -> earliest_pos
        let mut bin_plans: BTreeMap<(usize, u32), usize> = BTreeMap::new();
        for id in 0..n_insts as u32 {
            let def_b = p.defs[id as usize];
            if def_b == usize::MAX || !crosses_hot[id as usize] || has_phi_use[id as usize] {
                continue;
            }
            let Some(base_id) = is_single_op_const_offset(self, id) else {
                continue;
            };
            let base_def_b = p.defs[base_id as usize];
            if base_def_b == usize::MAX {
                continue;
            }
            for u in &p.uses[id as usize] {
                let use_b = u.block;
                if use_b == def_b || !safe_freq(def_b, use_b) {
                    continue;
                }
                if !dominates(&p.tree.idom, base_def_b, use_b) {
                    continue;
                }
                let Some(&(first_pos, _)) = non_phi_use_pos.get(&(id, use_b)) else {
                    continue;
                };
                // Strict register reduction: base must ALREADY be live through first_pos in use_b!
                if !p.live_in[use_b].contains(&base_id) || !live_at_pos(base_id, use_b, first_pos) {
                    continue;
                }
                bin_plans
                    .entry((use_b, id))
                    .and_modify(|e| *e = (*e).min(first_pos))
                    .or_insert(first_pos);
            }
        }

        // Avoid cloning chained single-op offsets in the same block (keeps every clone 1-hop off root base).
        let planned_bins: HashSet<(usize, u32)> = bin_plans.keys().copied().collect();
        bin_plans.retain(|&(use_b, bin_id), _| {
            is_single_op_const_offset(self, bin_id)
                .is_none_or(|base_id| !planned_bins.contains(&(use_b, base_id)))
        });

        if cbv_plans.is_empty() && bin_plans.is_empty() {
            return false;
        }

        // Materialize clones per block, inserting immediately before earliest use position.
        // Also track each cloned extract's insert position so any cloned bin_inst in the same
        // block using that extract rewrites its operand cleanly (and keeps CBV insert <= bin pos).
        let mut inserts_by_blk: BTreeMap<usize, Vec<(usize, Vec<u32>)>> = BTreeMap::new();
        let mut rewrite_map: HashMap<(usize, u32), u32> = HashMap::new();
        let mut cbv_ext_pos: HashMap<(usize, u32), usize> = HashMap::new();

        for ((use_b, cb_id), (pos, extracts)) in cbv_plans {
            let cb_inst = self.insts[cb_id as usize].clone();
            let new_cb_id = self.insts.len() as u32;
            self.insts.push(cb_inst);
            let mut batch = vec![new_cb_id];
            for (ext_id, lane) in extracts {
                let ext_ty = self.insts[ext_id as usize].ty;
                let new_ext_id = self.insts.len() as u32;
                self.insts.push(Inst {
                    ty: ext_ty,
                    op: Op::Extract(V::Inst(new_cb_id), lane),
                });
                batch.push(new_ext_id);
                rewrite_map.insert((use_b, ext_id), new_ext_id);
                cbv_ext_pos.insert((use_b, ext_id), pos);
            }
            inserts_by_blk.entry(use_b).or_default().push((pos, batch));
        }

        for ((use_b, bin_id), pos) in bin_plans {
            let mut bin_inst = self.insts[bin_id as usize].clone();
            // Rewrite operand if it references a cloned CBV extract already inserted at <= pos.
            map_operands(&mut bin_inst.op, |v| {
                if let V::Inst(u) = v
                    && let Some(&rep) = rewrite_map.get(&(use_b, u))
                    && cbv_ext_pos.get(&(use_b, u)).is_some_and(|&ep| ep <= pos)
                {
                    V::Inst(rep)
                } else {
                    v
                }
            });
            let new_bin_id = self.insts.len() as u32;
            self.insts.push(bin_inst);
            rewrite_map.insert((use_b, bin_id), new_bin_id);
            inserts_by_blk
                .entry(use_b)
                .or_default()
                .push((pos, vec![new_bin_id]));
        }

        // Rewrite non-PHI uses in each touched block and splice cloned instructions in place.
        let mut touched_blks: HashSet<usize> = HashSet::new();
        for &(use_b, _) in rewrite_map.keys() {
            touched_blks.insert(use_b);
        }
        for use_b in touched_blks {
            let old_body = std::mem::take(&mut self.blocks[use_b].body);
            for &inst_id in &old_body {
                map_operands(&mut self.insts[inst_id as usize].op, |v| {
                    if let V::Inst(u) = v
                        && let Some(&rep) = rewrite_map.get(&(use_b, u))
                    {
                        V::Inst(rep)
                    } else {
                        v
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), t, f)) = self.blocks[use_b].term
                && let Some(&rep) = rewrite_map.get(&(use_b, u))
            {
                self.blocks[use_b].term = Some(Term::CondBr(V::Inst(rep), t, f));
            }
            let mut by_pos: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
            if let Some(groups) = inserts_by_blk.remove(&use_b) {
                for (pos, ids) in groups {
                    by_pos.entry(pos).or_default().extend(ids);
                }
            }
            let mut new_body = Vec::with_capacity(old_body.len() + 16);
            for (idx, inst_id) in old_body.into_iter().enumerate() {
                if let Some(pre_ids) = by_pos.remove(&idx) {
                    new_body.extend(pre_ids);
                }
                new_body.push(inst_id);
            }
            for (_, tail_ids) in by_pos {
                new_body.extend(tail_ids);
            }
            self.blocks[use_b].body = new_body;
        }

        self.drop_dead_insts();
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::TEST_HOST_BLACKWELL;

    fn build_shift_across_loop(space: u32) -> (Module, usize, usize, usize) {
        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let i8_ptr = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8_ptr]);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let cbuf_ret_ty = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind = m.function(
            "dx.op.createHandleFromBinding",
            f_bind_ty,
            Some(Attr::ReadNone),
            false,
        );
        let f_cbuf_ty = m.func_ty(cbuf_ret_ty, vec![i32t, handle_ty, i32t]);
        m.ptr(f_cbuf_ty);
        let f_cbuf = m.function(
            "dx.op.cbufferLoadLegacy.i32",
            f_cbuf_ty,
            Some(Attr::ReadOnly),
            false,
        );
        let f_rd_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(f_rd_ty);
        let f_rd = m.function("dx.op.bufferLoad.i32", f_rd_ty, Some(Attr::ReadOnly), false);
        let f_wr_ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(f_wr_ty);
        let f_wr = m.function("dx.op.bufferStore.i32", f_wr_ty, Some(Attr::NoUnwind), false);

        let b0 = m.new_block();
        let b1 = m.new_block();
        let b2 = m.new_block();

        let zero = m.i32(0);
        let sp = m.i32(space);
        let cls = m.i8(2);
        let bind_c = m.aggregate(bind_ty, &[zero, zero, sp, cls]);
        let op_bind = m.i32(217);
        let nu = m.bool(false);
        let handle = m.call(b0, f_bind, vec![op_bind, bind_c, zero, nu]);
        let op_cbuf = m.i32(59);
        let row = m.call(b0, f_cbuf, vec![op_cbuf, handle, zero]);
        let word = m.extract(b0, row, 0);
        let c4 = m.i32(4);
        let sh = m.bin(b0, Bin::LShr, word, c4);
        let cmask = m.i32(0x0F);
        let masked = m.bin(b0, Bin::And, sh, cmask);
        // Keep 64 live i32s across the loop header so pressure >= 64r.
        let mut live = Vec::with_capacity(64);
        for idx in 0..64u32 {
            let k = m.i32(idx);
            live.push(m.call(b0, f_rd, vec![zero, k]));
        }
        m.terminate(b0, Term::Br(b1));

        let cond = m.cmp(b1, pred::EQ, live[0], zero);
        m.terminate(b1, Term::CondBr(cond, b1, b2));

        let mut acc = masked;
        for v in live {
            acc = m.bin(b2, Bin::Add, acc, v);
        }
        m.call(b2, f_wr, vec![zero, acc]);
        m.terminate(b2, Term::Ret);
        (m, b0, b1, b2)
    }

    #[test]
    fn shifts_at_use_rematerializes_immutable_host_cbv_only_on_non_blackwell() {
        let prev_bw = TEST_HOST_BLACKWELL.replace(Some(false));
        let prev_sw = TEST_CBV_SHIFTS_AT_USE.replace(Some(true));

        let (mut m, _b0, _b1, b2) = build_shift_across_loop(3);
        let before_b2 = m.blocks[b2].body.len();
        assert!(m.shifts_at_use());
        assert!(m.blocks[b2].body.len() > before_b2);
        assert_eq!(m.verify(), Ok(()));

        // Writable/volatile guest space 2 must never be rematerialized.
        let (mut m_guest, ..) = build_shift_across_loop(2);
        assert!(!m_guest.shifts_at_use());

        // Kill-switch `LARP_CBV_SHIFTS_AT_USE=0` disables it.
        TEST_CBV_SHIFTS_AT_USE.set(Some(false));
        let (mut m_off, ..) = build_shift_across_loop(3);
        assert!(!m_off.shifts_at_use());

        // Blackwell (`host_blackwell == true`) leaves `shifts_at_use` disabled.
        TEST_CBV_SHIFTS_AT_USE.set(Some(true));
        TEST_HOST_BLACKWELL.set(Some(true));
        let (mut m_bw, ..) = build_shift_across_loop(3);
        assert!(!m_bw.shifts_at_use());

        TEST_CBV_SHIFTS_AT_USE.set(prev_sw);
        TEST_HOST_BLACKWELL.set(prev_bw);
    }
}
