//! Clean-room dominator-tree LCA hoisting of duplicate sibling-branch `t252`
//! (`SLOT_TABLES` / `SLOT_TABLES_PS`) loads (`A-36`).
//!
//! Original first-principles pure-DXIL optimization: when two or more sibling
//! branches issue identical read-only `dx.op.rawBufferLoad.i32` calls against
//! the immutable stage table list (`SLOT_TABLES = 252` or `SLOT_TABLES_PS = 247`
//! in `ROOT_CBV_SPACE = 1`) at the same normalized `(base_addr, const_offset)`,
//! hoists up to [`MAX_T252_HOISTS`] (`24`) loads to their dominator-tree lowest
//! common ancestor (`lca`) strictly when:
//! - Both `handle_id` and `base_addr` dominate `lca`,
//! - `lca` is not nested deeper in any natural loop than the occurrences,
//! - On RDNA pixel shaders with `cap_heap_handle_hoist`, avoids hoisting into
//!   entry block `0` when the shader already carries >10 heap handles.
//!
//! Automatically becomes a zero-cost no-op for shaders migrated to direct SM 6.6
//! bindless (`0` `t252`/`t247` table loads).

use super::super::{Bin, Const, Module, Op, Term, V};
use super::{FxHashMap, map_operands, resolve, successors};
use crate::emit::shader::{ROOT_CBV_SPACE, SLOT_TABLES, SLOT_TABLES_PS};

/// Hard per-shader hoist cap preventing SGPR/VGPR inflation from speculative
/// table-load hoisting across wide branch trees.
const MAX_T252_HOISTS: usize = 24;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct T252Key {
    slot: u8,
    base: V,
    const_off: u32,
    mask: u8,
    align: u32,
}

impl Module {
    /// Returns `Some((slot, handle_v, addr_v, mask, align))` iff `id` is a read-only
    /// `dx.op.rawBufferLoad.i32` reading from `SLOT_TABLES` (`t252`) or
    /// `SLOT_TABLES_PS` (`t247`) in `ROOT_CBV_SPACE`.
    fn t252_load_parts(&self, id: u32) -> Option<(u8, V, V, u8, u32)> {
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return None;
        };
        if self.funcs[*f as usize].name != "dx.op.rawBufferLoad.i32" || args.len() < 6 {
            return None;
        }
        let handle_v = args[1];
        let V::Inst(ann_id) = handle_v else {
            return None;
        };
        let Op::Call(af, aargs) = &self.insts[ann_id as usize].op else {
            return None;
        };
        if self.funcs[*af as usize].name != "dx.op.annotateHandle" || aargs.len() < 3 {
            return None;
        }
        let V::Inst(create_id) = aargs[1] else {
            return None;
        };
        let Op::Call(cf, cargs) = &self.insts[create_id as usize].op else {
            return None;
        };
        if self.funcs[*cf as usize].name != "dx.op.createHandleFromBinding" || cargs.len() < 3 {
            return None;
        }
        let V::Const(bind_ci) = cargs[1] else {
            return None;
        };
        let Const::Aggregate(fields) = &self.consts[bind_ci as usize].1 else {
            return None;
        };
        let [lower, upper, space, kind] = fields.as_slice() else {
            return None;
        };
        let (32, slot_u64) = self.int_k(V::Const(*lower))? else {
            return None;
        };
        let slot = u8::try_from(slot_u64).ok()?;
        if !matches!(slot, SLOT_TABLES | SLOT_TABLES_PS)
            || self.int_k(V::Const(*upper)) != Some((32, slot_u64))
            || self.int_k(V::Const(*space)) != Some((32, u64::from(ROOT_CBV_SPACE)))
            || self.int_k(V::Const(*kind)) != Some((8, 0))
        {
            return None;
        }
        // Require undef element-offset (`args[3]`), constant mask (`args[4]`) & alignment (`args[5]`).
        let V::Const(elem_ci) = args[3] else {
            return None;
        };
        if !matches!(self.consts[elem_ci as usize].1, Const::Undef) {
            return None;
        }
        let (_, mask_u64) = self.int_k(args[4])?;
        let (_, align_u64) = self.int_k(args[5])?;
        let mask = u8::try_from(mask_u64).ok()?;
        let align = u32::try_from(align_u64).ok()?;
        Some((slot, handle_v, args[2], mask, align))
    }

    /// Normalizes `addr` as `(base, const_off)` for `Add(base, K)` / `Add(K, base)`.
    fn t252_normalize_addr(&self, addr: V) -> (V, u32) {
        if let V::Inst(aid) = addr
            && let Op::Bin(Bin::Add, a, b) = self.insts[aid as usize].op
        {
            if let Some((32, k)) = self.int_k(b) {
                return (a, k as u32);
            }
            if let Some((32, k)) = self.int_k(a) {
                return (b, k as u32);
            }
        }
        (addr, 0)
    }

    /// Hoists up to `24` duplicate sibling-branch `t252`/`t247` table loads to their
    /// dominator-tree LCA without increasing loop nesting depth.
    pub(super) fn hoist_sibling_t252_loads(&mut self) -> bool {
        let nb = self.blocks.len();
        if nb < 3 {
            return false;
        }
        // Quick scan: skip immediately on direct SM 6.6 shaders with zero t252 loads.
        let mut has_any = false;
        let mut heap_handles = 0usize;
        for blk in &self.blocks {
            for &id in &blk.body {
                if !has_any && self.t252_load_parts(id).is_some() {
                    has_any = true;
                }
                if self.cap_heap_handle_hoist
                    && matches!(
                        &self.insts[id as usize].op,
                        Op::Call(f, _) if self.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                    )
                {
                    heap_handles += 1;
                }
            }
        }
        if !has_any {
            return false;
        }

        let tree = self.dominator_tree();
        if tree.order.len() < 3 {
            return false;
        }
        let mut dom_depth = vec![0usize; nb];
        for &b in tree.order.iter().skip(1) {
            if tree.idom[b] != usize::MAX {
                dom_depth[b] = dom_depth[tree.idom[b]] + 1;
            }
        }
        let dom_lca = |mut a: usize, mut b: usize| -> usize {
            while dom_depth[a] > dom_depth[b] {
                a = tree.idom[a];
            }
            while dom_depth[b] > dom_depth[a] {
                b = tree.idom[b];
            }
            while a != b {
                a = tree.idom[a];
                b = tree.idom[b];
            }
            a
        };

        // Natural loop nesting depth per block (guards against hoisting into deeper loops).
        let mut loop_depth = vec![0u32; nb];
        let mut visited = vec![false; nb];
        let mut stack = Vec::new();
        for &b in &tree.order {
            for &s in successors(self.blocks[b].term).iter() {
                if !Self::dominates(&tree.idom, s, b) {
                    continue;
                }
                visited.fill(false);
                visited[s] = true;
                loop_depth[s] += 1;
                if b != s {
                    visited[b] = true;
                    loop_depth[b] += 1;
                    stack.push(b);
                    while let Some(cur) = stack.pop() {
                        for &p in &tree.preds[cur] {
                            if !visited[p] {
                                visited[p] = true;
                                loop_depth[p] += 1;
                                stack.push(p);
                            }
                        }
                    }
                }
            }
        }

        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[id as usize] = b;
            }
        }
        let dom_val = |v: V, target: usize| -> bool {
            match v {
                V::Inst(id) => {
                    let db = def_block[id as usize];
                    db != usize::MAX && Self::dominates(&tree.idom, db, target)
                }
                _ => true,
            }
        };

        let mut key_order: Vec<T252Key> = Vec::new();
        let mut groups: FxHashMap<T252Key, Vec<(usize, u32, V)>> = FxHashMap::default();
        for &b in &tree.order {
            if b == 0 {
                continue;
            }
            for &id in &self.blocks[b].body {
                let Some((slot, handle_v, addr_v, mask, align)) = self.t252_load_parts(id) else {
                    continue;
                };
                let (base, const_off) = self.t252_normalize_addr(addr_v);
                let key = T252Key {
                    slot,
                    base,
                    const_off,
                    mask,
                    align,
                };
                let entry = groups.entry(key).or_insert_with(|| {
                    key_order.push(key);
                    Vec::new()
                });
                entry.push((b, id, handle_v));
            }
        }

        let sgpr_guard = self.cap_heap_handle_hoist && heap_handles > 10;
        let mut hoist_to: Vec<Vec<u32>> = vec![Vec::new(); nb];
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut hoisted_count = 0usize;

        for key in key_order {
            if hoisted_count >= MAX_T252_HOISTS {
                break;
            }
            let occs = &groups[&key];
            if occs.len() < 2 {
                continue;
            }
            let first_b = occs[0].0;
            if occs.iter().all(|&(b, _, _)| b == first_b) {
                continue;
            }
            let lca = occs.iter().skip(1).fold(first_b, |acc, &(b, _, _)| dom_lca(acc, b));
            if occs.iter().any(|&(b, _, _)| b == lca) {
                continue;
            }
            if sgpr_guard && lca == 0 {
                continue;
            }
            let min_occ_loop = occs.iter().map(|&(b, _, _)| loop_depth[b]).min().unwrap_or(0);
            if loop_depth[lca] > min_occ_loop {
                continue;
            }
            if !dom_val(key.base, lca) {
                continue;
            }
            // Pick a handle expression from the occurrences that already dominates `lca`.
            let Some(&(_, rep_id, rep_handle)) = occs.iter().find(|&&(_, _, h)| dom_val(h, lca))
            else {
                continue;
            };
            // Ensure remaining call arguments (`args[3..]` — undef/mask/align) dominate `lca`.
            let Op::Call(f, rep_args) = self.insts[rep_id as usize].op.clone() else {
                continue;
            };
            if !rep_args[3..].iter().all(|&a| dom_val(a, lca)) {
                continue;
            }
            let rep_ty = self.insts[rep_id as usize].ty;
            let hoisted_addr = if key.const_off == 0 {
                key.base
            } else {
                let off_v = self.i32(key.const_off);
                let i32t = self.int(32);
                let add_id = self.push_detached(i32t, Op::Bin(Bin::Add, key.base, off_v));
                hoist_to[lca].push(add_id);
                V::Inst(add_id)
            };
            let mut new_args = rep_args;
            new_args[1] = rep_handle;
            new_args[2] = hoisted_addr;
            let new_load = self.push_detached(rep_ty, Op::Call(f, new_args));
            hoist_to[lca].push(new_load);
            for &(_, oid, _) in occs {
                repl[oid as usize] = Some(V::Inst(new_load));
            }
            hoisted_count += 1;
        }

        if hoisted_count == 0 {
            return false;
        }
        // Extend `repl` cleanly for new IDs pushed above.
        repl.resize(self.insts.len(), None);
        for &b in &tree.order {
            self.blocks[b].body.retain(|&id| repl[id as usize].is_none());
            if !hoist_to[b].is_empty() {
                self.blocks[b].body.extend(hoist_to[b].iter().copied());
            }
        }
        for blk in &mut self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut self.insts[id as usize].op, |v| resolve(&repl, v));
            }
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::{Attr, pred};
    use crate::emit::shader::Shader;

    fn t252_raw_load(s: &mut Shader, b: usize, handle: V, addr: V) -> V {
        let ret = s.m.named_struct("dx.types.ResRet.i32", vec![s.t.i32; 5]);
        let (undef, mask, align) = (s.m.undef(s.t.i32), s.m.i8(1), s.m.i32(4));
        s.op(
            b,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            ret,
            139,
            &[handle, addr, undef, mask, align],
        )
    }

    fn count_t252_loads(m: &Module) -> usize {
        m.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&id| m.t252_load_parts(id).is_some())
            .count()
    }

    #[test]
    fn hoists_duplicate_sibling_t252_loads_to_lca() {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let then_b = s.m.new_block();
        let else_b = s.m.new_block();
        let join_b = s.m.new_block();
        let i32t = s.t.i32;
        let tid = s.op(entry, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
        let h = s.root_srv_handle(SLOT_TABLES);
        let zero = s.m.i32(0);
        let cond = s.m.cmp(entry, pred::NE, tid, zero);
        s.m.terminate(entry, Term::CondBr(cond, then_b, else_b));

        // Sibling branches independently compute `tid + 16` and load from `t252`.
        let k16 = s.m.i32(16);
        let a1 = s.m.bin(then_b, Bin::Add, tid, k16);
        let l1 = t252_raw_load(&mut s, then_b, h, a1);
        let e1 = s.m.extract(then_b, l1, 0);
        s.m.terminate(then_b, Term::Br(join_b));

        let a2 = s.m.bin(else_b, Bin::Add, k16, tid);
        let l2 = t252_raw_load(&mut s, else_b, h, a2);
        let e2 = s.m.extract(else_b, l2, 0);
        s.m.terminate(else_b, Term::Br(join_b));

        let phi = s.m.phi(join_b, i32t);
        s.m.set_phi(phi, vec![(e1, then_b), (e2, else_b)]);
        let uav = s.root_uav_handle(0);
        let (undef, mask, align, voidt) = (s.m.undef(i32t), s.m.i8(1), s.m.i32(4), s.t.void);
        s.op(
            join_b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            voidt,
            140,
            &[uav, zero, undef, phi, phi, phi, phi, mask, align],
        );
        s.m.terminate(join_b, Term::Ret);

        assert_eq!(count_t252_loads(&s.m), 2);
        assert!(s.m.hoist_sibling_t252_loads());
        assert!(s.m.verify().is_ok());
        assert_eq!(count_t252_loads(&s.m), 1);
        assert!(
            s.m.blocks[entry]
                .body
                .iter()
                .any(|&id| s.m.t252_load_parts(id).is_some()),
            "hoisted t252 load must land in LCA (entry)"
        );
    }

    #[test]
    fn enforces_max_24_cap_and_ignores_non_t252_loads() {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let then_b = s.m.new_block();
        let else_b = s.m.new_block();
        let join_b = s.m.new_block();
        let i32t = s.t.i32;
        let tid = s.op(entry, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
        let h_t252 = s.root_srv_handle(SLOT_TABLES);
        let h_other = s.root_srv_handle(10);
        let zero = s.m.i32(0);
        let cond = s.m.cmp(entry, pred::NE, tid, zero);
        s.m.terminate(entry, Term::CondBr(cond, then_b, else_b));

        // 28 distinct duplicate t252 offsets + 1 duplicate non-t252 offset.
        let mut acc1 = zero;
        let mut acc2 = zero;
        for k in 0..28u32 {
            let off = s.m.i32(k * 4);
            let a1 = s.m.bin(then_b, Bin::Add, tid, off);
            let l1 = t252_raw_load(&mut s, then_b, h_t252, a1);
            let e1 = s.m.extract(then_b, l1, 0);
            acc1 = s.m.bin(then_b, Bin::Add, acc1, e1);

            let a2 = s.m.bin(else_b, Bin::Add, tid, off);
            let l2 = t252_raw_load(&mut s, else_b, h_t252, a2);
            let e2 = s.m.extract(else_b, l2, 0);
            acc2 = s.m.bin(else_b, Bin::Add, acc2, e2);
        }
        let o1 = t252_raw_load(&mut s, then_b, h_other, tid);
        let oe1 = s.m.extract(then_b, o1, 0);
        acc1 = s.m.bin(then_b, Bin::Add, acc1, oe1);
        let o2 = t252_raw_load(&mut s, else_b, h_other, tid);
        let oe2 = s.m.extract(else_b, o2, 0);
        acc2 = s.m.bin(else_b, Bin::Add, acc2, oe2);
        s.m.terminate(then_b, Term::Br(join_b));
        s.m.terminate(else_b, Term::Br(join_b));

        let phi = s.m.phi(join_b, i32t);
        s.m.set_phi(phi, vec![(acc1, then_b), (acc2, else_b)]);
        let uav = s.root_uav_handle(0);
        let (undef, mask, align, voidt) = (s.m.undef(i32t), s.m.i8(1), s.m.i32(4), s.t.void);
        s.op(
            join_b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            voidt,
            140,
            &[uav, zero, undef, phi, phi, phi, phi, mask, align],
        );
        s.m.terminate(join_b, Term::Ret);

        assert_eq!(count_t252_loads(&s.m), 56);
        assert!(s.m.hoist_sibling_t252_loads());
        assert!(s.m.verify().is_ok());
        // 24 pairs hoisted (56 -> 32); remaining 4 pairs untouched.
        assert_eq!(count_t252_loads(&s.m), 32);
        // Non-t252 root SRV loads must stay in their original sibling branches (0 hoisted to entry).
        let other_in_entry = s.m.blocks[entry]
            .body
            .iter()
            .filter(|&&id| {
                matches!(
                    &s.m.insts[id as usize].op,
                    Op::Call(f, args)
                        if s.m.funcs[*f as usize].name == "dx.op.rawBufferLoad.i32"
                            && args.get(1) == Some(&h_other)
                )
            })
            .count();
        assert_eq!(other_in_entry, 0);
    }
}
