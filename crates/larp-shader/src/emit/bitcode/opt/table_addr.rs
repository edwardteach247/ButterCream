//! S2: Factor translated `t252` descriptor-word addresses (`LARP_FACTOR_TABLE_ADDR`,
//! default ON; set `0`/`off`/`false`/`no` to disable for A/B profiling).
//!
//! Wave32 compute-only pass run after raw-load coalescing/reuse: for block-local groups
//! of at least 4 distinct positive 32-byte-aligned offsets sharing the same uniform,
//! non-phi-derived root `r`, rewrites:
//!
//! ```text
//! shl(lshr(add(r, C), 5), 2)   -->   and(add(lshr(r, 3), C >> 3), 0x1fff_fffc)
//! ```
//!
//! Bit-exact identity for every `r: u32` and `C = 32k` (`0 < C <= i32::MAX`):
//! `r = 8q + rem` (`rem < 8`) implies `(r + 32k) mod 2^32 = 8 * ((q + 4k) mod 2^29) + rem`,
//! so `>> 5 << 2` truncates `rem` and masks to 4-byte-aligned 29-bit units (`0x1fff_fffc`).
//! Requires `annotateHandle` `ResourceProperties == (11, 0)` (raw buffer SRV, stride 0)
//! per `L3-vibox` `aa63cca4`.
//!
//! Adapted from `L3-vibox` commits `c5e0ae10` and `aa63cca4` (`GPL-3.0-or-later`) onto
//! ButterCreme's cycle-aware [`super::super::uniform_analysis::UniformAnalysis`].
//!
//! GPL-3.0 Section 7(b) verbatim upstream notice from `L3-vibox` (`README.md`):
//! > Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).
//! > In accordance with GPL-3.0 Section 7(b), VIBox acknowledges and preserves upstream
//! > and community engineering contributions from: `larpcity/larp`, `freaky-larp`,
//! > `PengVIn`, `ATLAS`, `VIKit`, `VIctory-xmem`, `CNF-Larp-Nvidia-Linux`, `VODKA`,
//! > `DropItLikeItsHot`, `Darner`, `ReVIctory`, `MiniVI`, `Viking`, `Nerr`, `mandy`.

use super::super::uniform_analysis::{Level, Scope, UniformAnalysis};
use super::super::{Bin, Const, FxHashMap, Inst, Module, Op, Term, V, for_each_operand};
use super::{OptContext, Tree};
use crate::emit::shader::{ROOT_CBV_SPACE, SLOT_TABLES, USER_DATA_SPACE};

const DX_CBUFFER_LOAD_LEGACY: u64 = 59;
const DX_RAW_BUFFER_LOAD: u64 = 139;
const RAW_BUFFER_SRV_KIND: u64 = 11;
const WORD_ADDR_WRAP_MASK: u32 = 0x1fff_fffc;

pub(super) fn factor_table_addr_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::env_switch_default_on("LARP_FACTOR_TABLE_ADDR"))
}

#[derive(Clone, Copy)]
struct HandleFns {
    annotate: u32,
    from_binding: u32,
}

#[derive(Clone, Copy)]
struct TableAddressCand {
    load: u32,
    pos: usize,
    root: V,
    c: u32,
    add_pos: usize,
}

struct TableAddressGroup {
    root: V,
    cands: Vec<TableAddressCand>,
}

struct TableAddressPlan {
    block: usize,
    orig_body: Vec<u32>,
    groups: Vec<TableAddressGroup>,
}

impl Module {
    fn ta_handle_fns(&self) -> Option<HandleFns> {
        let annotate = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.annotateHandle")? as u32;
        let from_binding = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.createHandleFromBinding")? as u32;
        Some(HandleFns {
            annotate,
            from_binding,
        })
    }

    fn ta_bind_fields(
        &self,
        h: V,
        fns: HandleFns,
    ) -> Option<(Option<(u64, u64)>, u64, u64, u64, u64, u64, u64)> {
        let V::Inst(a) = h else { return None };
        let Op::Call(af, aargs) = &self.insts[a as usize].op else {
            return None;
        };
        if *af != fns.annotate {
            return None;
        }
        let props = match aargs.get(2) {
            Some(&V::Const(p)) => match &self.consts[p as usize].1 {
                Const::Aggregate(pf) if pf.len() == 2 => {
                    let k = self.int_k(V::Const(pf[0]))?;
                    let st = self.int_k(V::Const(pf[1]))?;
                    (k.0 == 32 && st.0 == 32).then_some((k.1, st.1))
                }
                _ => None,
            },
            _ => None,
        };
        let Some(&V::Inst(b)) = aargs.get(1) else {
            return None;
        };
        let Op::Call(bf, bargs) = &self.insts[b as usize].op else {
            return None;
        };
        if *bf != fns.from_binding || bargs.len() < 4 {
            return None;
        }
        let Some(&V::Const(bind)) = bargs.get(1) else {
            return None;
        };
        let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
            return None;
        };
        let field = |n: usize| -> Option<u64> {
            match self.consts[*fields.get(n)? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            }
        };
        let (idx_w, idx) = self.int_k(bargs[2])?;
        let (nu_w, nu) = self.int_k(bargs[3])?;
        if idx_w != 32 || nu_w != 1 {
            return None;
        }
        Some((props, field(0)?, field(1)?, field(2)?, field(3)?, idx, nu))
    }

    /// Fixed-binding root SRV `t<SLOT_TABLES>` in `ROOT_CBV_SPACE` with raw-buffer SRV
    /// `ResourceProperties == (11, 0)` (`aa63cca4`).
    fn is_fixed_table_srv_handle(&self, h: V, fns: HandleFns) -> bool {
        let Some((Some((kind, stride)), lo, hi, space, class, idx, nu)) =
            self.ta_bind_fields(h, fns)
        else {
            return false;
        };
        let slot = u64::from(SLOT_TABLES);
        kind == RAW_BUFFER_SRV_KIND
            && stride == 0
            && lo == slot
            && hi == slot
            && space == u64::from(ROOT_CBV_SPACE)
            && class == 0
            && idx == slot
            && nu == 0
    }

    fn is_const_b0_user_data_extract(&self, v: V, fns: HandleFns) -> bool {
        let V::Inst(e) = v else { return false };
        let Op::Extract(src, _) = self.insts[e as usize].op else {
            return false;
        };
        let V::Inst(ld) = src else { return false };
        let Op::Call(f, args) = &self.insts[ld as usize].op else {
            return false;
        };
        if self.funcs[*f as usize].name != "dx.op.cbufferLoadLegacy.i32"
            || args.len() != 3
            || self.int_k(args[0]) != Some((32, DX_CBUFFER_LOAD_LEGACY))
            || self.int_k(args[2]).is_none()
        {
            return false;
        }
        matches!(
            self.ta_bind_fields(args[1], fns),
            Some((_, 0, 0, space, 2, 0, 0)) if space == u64::from(USER_DATA_SPACE)
        )
    }

    fn root_not_phi_derived(&self, root: V) -> bool {
        let mut seen = vec![false; self.insts.len()];
        let mut stack = vec![root];
        while let Some(v) = stack.pop() {
            match v {
                V::Inst(i) => {
                    if seen[i as usize] {
                        continue;
                    }
                    seen[i as usize] = true;
                    let op = &self.insts[i as usize].op;
                    if matches!(op, Op::Phi(_)) {
                        return false;
                    }
                    let mut ok = true;
                    for_each_operand(op, |operand| match operand {
                        V::Inst(j) => {
                            if !seen[j as usize] {
                                stack.push(V::Inst(j));
                            }
                        }
                        V::Const(c) => {
                            if matches!(self.consts[c as usize].1, Const::Undef) {
                                ok = false;
                            }
                        }
                        _ => {}
                    });
                    if !ok {
                        return false;
                    }
                }
                V::Const(c) => {
                    if matches!(self.consts[c as usize].1, Const::Undef) {
                        return false;
                    }
                }
                V::Global(_) | V::Func(_) => {}
            }
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn match_table_address_load(
        &self,
        load: u32,
        pos: usize,
        block: usize,
        fns: HandleFns,
        def_block: &[usize],
        def_pos: &[usize],
        use_count: &[u32],
    ) -> Option<TableAddressCand> {
        let Op::Call(f, args) = &self.insts[load as usize].op else {
            return None;
        };
        let name = self.funcs[*f as usize].name.as_str();
        if (name != "dx.op.rawBufferLoad.i32" && name != "dx.op.rawBufferLoad.f32")
            || args.len() != 6
            || self.int_k(args[0]) != Some((32, DX_RAW_BUFFER_LOAD))
            || self.int_k(args[4]) != Some((8, 1))
            || self.int_k(args[5]) != Some((32, 4))
            || !self.is_fixed_table_srv_handle(args[1], fns)
        {
            return None;
        }
        let V::Const(undef_c) = args[3] else {
            return None;
        };
        if !matches!(self.consts[undef_c as usize].1, Const::Undef) {
            return None;
        }
        let V::Inst(shl_id) = args[2] else {
            return None;
        };
        let shl = &self.insts[shl_id as usize];
        if self.int_bits(shl.ty) != Some(32) {
            return None;
        }
        let Op::Bin(Bin::Shl, lshr_v, shl_amt) = shl.op else {
            return None;
        };
        if self.int_k(shl_amt) != Some((32, 2)) {
            return None;
        }
        let V::Inst(lshr_id) = lshr_v else {
            return None;
        };
        let lshr = &self.insts[lshr_id as usize];
        if self.int_bits(lshr.ty) != Some(32) {
            return None;
        }
        let Op::Bin(Bin::LShr, add_v, lshr_amt) = lshr.op else {
            return None;
        };
        if self.int_k(lshr_amt) != Some((32, 5)) {
            return None;
        }
        let V::Inst(add_id) = add_v else {
            return None;
        };
        let add = &self.insts[add_id as usize];
        if self.int_bits(add.ty) != Some(32) {
            return None;
        }
        let Op::Bin(Bin::Add, a, b) = add.op else {
            return None;
        };
        let (root, c) = match (self.int_k(a), self.int_k(b)) {
            (Some((32, c)), None) => (b, c as u32),
            (None, Some((32, c))) => (a, c as u32),
            _ => return None,
        };
        let V::Inst(root_id) = root else {
            return None;
        };
        if self.int_bits(self.type_of(root)) != Some(32)
            || c == 0
            || c % 32 != 0
            || (c as i32) <= 0
            || def_block[root_id as usize] == usize::MAX
        {
            return None;
        }
        if [add_id as usize, lshr_id as usize, shl_id as usize, load as usize]
            .iter()
            .any(|&id| def_block[id] != block)
        {
            return None;
        }
        let (add_pos, lshr_pos, shl_pos) = (
            def_pos[add_id as usize],
            def_pos[lshr_id as usize],
            def_pos[shl_id as usize],
        );
        if !(add_pos < lshr_pos && lshr_pos < shl_pos && shl_pos < pos)
            || use_count[add_id as usize] != 1
            || use_count[lshr_id as usize] != 1
            || use_count[shl_id as usize] != 1
        {
            return None;
        }
        Some(TableAddressCand {
            load,
            pos,
            root,
            c,
            add_pos,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn table_root_ok(
        &self,
        root: V,
        block: usize,
        fns: HandleFns,
        tree: &Tree,
        def_block: &[usize],
        def_pos: &[usize],
        uniform: &UniformAnalysis,
        add_pos: usize,
    ) -> bool {
        let V::Inst(root_id) = root else {
            return false;
        };
        let rb = def_block[root_id as usize];
        if rb == usize::MAX || tree.idom.get(rb).copied().unwrap_or(usize::MAX) == usize::MAX {
            return false;
        }
        if rb == block {
            if def_pos[root_id as usize] >= add_pos {
                return false;
            }
        } else if !tree.dominates(rb, block) {
            return false;
        }
        if !self.root_not_phi_derived(root) {
            return false;
        }
        self.is_const_b0_user_data_extract(root, fns) || uniform.at(root, block) <= Level::Wave
    }

    pub(super) fn factor_table_addresses(&mut self, ctx: &OptContext) -> bool {
        if self.blocks.is_empty() || !ctx.is_compute || ctx.host_wave != 32 || self.lane_pairs {
            return false;
        }
        let Some(fns) = self.ta_handle_fns() else {
            return false;
        };
        let tree = self.dominator_tree();
        let n_insts = self.insts.len();
        let mut def_block = vec![usize::MAX; n_insts];
        let mut def_pos = vec![usize::MAX; n_insts];
        let mut use_count = vec![0u32; n_insts];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &p in &blk.phis {
                if (p as usize) < n_insts {
                    def_block[p as usize] = b;
                }
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(u) = v
                        && (u as usize) < n_insts
                    {
                        use_count[u as usize] = use_count[u as usize].saturating_add(1);
                    }
                });
            }
            for (pos, &id) in blk.body.iter().enumerate() {
                if (id as usize) < n_insts {
                    def_block[id as usize] = b;
                    def_pos[id as usize] = pos;
                }
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v
                        && (u as usize) < n_insts
                    {
                        use_count[u as usize] = use_count[u as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term
                && (c as usize) < n_insts
            {
                use_count[c as usize] = use_count[c as usize].saturating_add(1);
            }
        }
        let mut syntactic = Vec::new();
        for &b in &tree.order {
            let mut cands = Vec::new();
            for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                if let Some(c) = self.match_table_address_load(
                    id,
                    pos,
                    b,
                    fns,
                    &def_block,
                    &def_pos,
                    &use_count,
                ) {
                    cands.push(c);
                }
            }
            if !cands.is_empty() {
                syntactic.push((b, cands));
            }
        }
        if syntactic.is_empty() {
            return false;
        }
        let uniform = self.uniform_analysis(Scope::of_context(ctx));
        let mut plans = Vec::new();
        for (b, cands) in syntactic {
            let mut groups: Vec<(V, Vec<TableAddressCand>)> = Vec::new();
            let mut root_index: FxHashMap<u32, usize> = FxHashMap::default();
            for cand in cands {
                if !self.table_root_ok(
                    cand.root,
                    b,
                    fns,
                    &tree,
                    &def_block,
                    &def_pos,
                    &uniform,
                    cand.add_pos,
                ) {
                    continue;
                }
                let V::Inst(rid) = cand.root else { continue };
                if let Some(&gi) = root_index.get(&rid) {
                    groups[gi].1.push(cand);
                } else {
                    root_index.insert(rid, groups.len());
                    groups.push((cand.root, vec![cand]));
                }
            }
            let mut kept = Vec::new();
            for (root, mut gc) in groups {
                gc.sort_by_key(|c| c.pos);
                let mut offsets: Vec<u32> = gc.iter().map(|c| c.c).collect();
                offsets.sort_unstable();
                offsets.dedup();
                if offsets.len() >= 4 {
                    kept.push(TableAddressGroup { root, cands: gc });
                }
            }
            if !kept.is_empty() {
                plans.push(TableAddressPlan {
                    block: b,
                    orig_body: self.blocks[b].body.clone(),
                    groups: kept,
                });
            }
        }
        if plans.is_empty() {
            return false;
        }
        let mut existing_q: FxHashMap<u32, Vec<(u32, usize, usize)>> = FxHashMap::default();
        for &b in &tree.order {
            for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                if let Op::Bin(Bin::LShr, V::Inst(root_id), sh) = self.insts[id as usize].op
                    && self.int_bits(self.insts[id as usize].ty) == Some(32)
                    && self.int_k(sh) == Some((32, 3))
                {
                    existing_q.entry(root_id).or_default().push((id, b, pos));
                }
            }
        }
        let i32t = self.int(32);
        let three = self.i32(3);
        let mask_v = self.i32(WORD_ADDR_WRAP_MASK);
        for plan in plans {
            let b = plan.block;
            let mut insertions: FxHashMap<usize, Vec<u32>> = FxHashMap::default();
            for group in plan.groups {
                let first_pos = group.cands[0].pos;
                let V::Inst(root_id) = group.root else {
                    unreachable!()
                };
                let mut q_val = existing_q.get(&root_id).and_then(|list| {
                    list.iter().find_map(|&(qid, qb, qpos)| {
                        let dom = if qb == b {
                            qpos < first_pos
                        } else {
                            tree.dominates(qb, b)
                        };
                        dom.then_some(V::Inst(qid))
                    })
                });
                let mut new_q = None;
                if q_val.is_none() {
                    let qid = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: i32t,
                        op: Op::Bin(Bin::LShr, group.root, three),
                    });
                    q_val = Some(V::Inst(qid));
                    new_q = Some(qid);
                    existing_q
                        .entry(root_id)
                        .or_default()
                        .push((qid, b, first_pos));
                }
                let q = q_val.expect("q available");
                for (gi, cand) in group.cands.iter().enumerate() {
                    let c3 = self.i32(cand.c >> 3);
                    let add_id = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: i32t,
                        op: Op::Bin(Bin::Add, q, c3),
                    });
                    let and_id = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: i32t,
                        op: Op::Bin(Bin::And, V::Inst(add_id), mask_v),
                    });
                    if let Op::Call(_, args) = &mut self.insts[cand.load as usize].op {
                        args[2] = V::Inst(and_id);
                    } else {
                        unreachable!("matched rawBufferLoad call");
                    }
                    let slot = insertions.entry(cand.pos).or_default();
                    if gi == 0
                        && let Some(qid) = new_q
                    {
                        slot.push(qid);
                    }
                    slot.push(add_id);
                    slot.push(and_id);
                }
            }
            let added: usize = insertions.values().map(Vec::len).sum();
            let mut new_body = Vec::with_capacity(plan.orig_body.len() + added);
            for (pos, &id) in plan.orig_body.iter().enumerate() {
                if let Some(ins) = insertions.remove(&pos) {
                    new_body.extend(ins);
                }
                new_body.push(id);
            }
            self.blocks[b].body = new_body;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::{Attr, Ty};

    fn table_fixture(offsets: &[u32], kind: u32, stride: u32) -> (Module, OptContext) {
        let mut m = Module::default();
        let i8t = m.int(8);
        let i1t = m.int(1);
        let i32t = m.int(32);
        let void = m.void();
        let i8_ptr = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8_ptr]);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let res_ret_ty = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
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
        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);
        let f_raw_ty = m.func_ty(res_ret_ty, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_raw_ty);
        let f_raw = m.function(
            "dx.op.rawBufferLoad.i32",
            f_raw_ty,
            Some(Attr::ReadOnly),
            false,
        );
        let f_gid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(f_gid_ty);
        let f_gid = m.function("dx.op.groupId.i32", f_gid_ty, Some(Attr::ReadNone), false);
        let f_wr_ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(f_wr_ty);
        let f_wr = m.function("dx.op.bufferStore.i32", f_wr_ty, Some(Attr::NoUnwind), false);

        let b = m.new_block();
        let slot_v = m.i32(u32::from(SLOT_TABLES));
        let space_v = m.i32(u32::from(ROOT_CBV_SPACE));
        let class_v = m.i8(0);
        let bind_c = m.aggregate(bind_ty, &[slot_v, slot_v, space_v, class_v]);
        let op_bind = m.i32(217);
        let nu = m.bool(false);
        let raw_h = m.call(b, f_bind, vec![op_bind, bind_c, slot_v, nu]);
        let kind_v = m.i32(kind);
        let stride_v = m.i32(stride);
        let props_c = m.aggregate(props_ty, &[kind_v, stride_v]);
        let op_ann = m.i32(216);
        let h252 = m.call(b, f_ann, vec![op_ann, raw_h, props_c]);
        let op_gid = m.i32(94);
        let zero = m.i32(0);
        let root = m.call(b, f_gid, vec![op_gid, zero]);
        let k5 = m.i32(5);
        let k2 = m.i32(2);
        let op_raw = m.i32(DX_RAW_BUFFER_LOAD as u32);
        let undef = m.undef(i32t);
        let mask1 = m.i8(1);
        let align4 = m.i32(4);
        let mut acc = zero;
        for &off in offsets {
            let off_v = m.i32(off);
            let add = m.bin(b, Bin::Add, root, off_v);
            let shr = m.bin(b, Bin::LShr, add, k5);
            let shl = m.bin(b, Bin::Shl, shr, k2);
            let ret = m.call(b, f_raw, vec![op_raw, h252, shl, undef, mask1, align4]);
            let val = m.extract(b, ret, 0);
            acc = m.bin(b, Bin::Add, acc, val);
        }
        m.call(b, f_wr, vec![zero, acc]);
        m.terminate(b, Term::Ret);

        let ctx = OptContext {
            is_compute: true,
            host_wave: 32,
            wave_size: Some(32),
            threads: Some([64, 1, 1]),
            ..Default::default()
        };
        let _: Ty = i32t;
        (m, ctx)
    }

    #[test]
    fn factor_table_address_identity_holds_across_wraparound() {
        for r in [0u32, 1, 7, 8, 31, 32, u32::MAX - 31, u32::MAX - 7, u32::MAX] {
            for c in [32u32, 64, 96, 128, 4096, 0x7fff_ffe0] {
                let lhs = (r.wrapping_add(c) >> 5) << 2;
                let rhs = ((r >> 3).wrapping_add(c >> 3)) & WORD_ADDR_WRAP_MASK;
                assert_eq!(lhs, rhs, "r={r:#x} c={c:#x}");
            }
        }
    }

    #[test]
    fn factors_four_offsets_and_rejects_wrong_properties_or_small_groups() {
        let (mut m, ctx) = table_fixture(&[32, 64, 96, 128], 11, 0);
        assert!(m.factor_table_addresses(&ctx));
        let has_mask = m.blocks[0].body.iter().any(|&id| {
            matches!(m.insts[id as usize].op, Op::Bin(Bin::And, _, k) if m.int_k(k) == Some((32, u64::from(WORD_ADDR_WRAP_MASK))))
        });
        assert!(has_mask);
        m.verify().expect("valid SSA after factor_table_addresses");

        // Fewer than 4 distinct offsets stays untouched.
        let (mut m3, ctx3) = table_fixture(&[32, 64, 96], 11, 0);
        assert!(!m3.factor_table_addresses(&ctx3));

        // `aa63cca4`: reject any ResourceProperties other than raw-buffer SRV `(11, 0)`.
        for (kind, stride) in [(0u32, 0u32), (12, 0), (16, 0), (11, 1), (11, 4)] {
            let (mut bad, bctx) = table_fixture(&[32, 64, 96, 128], kind, stride);
            assert!(!bad.factor_table_addresses(&bctx), "kind={kind} stride={stride}");
        }
    }
}
