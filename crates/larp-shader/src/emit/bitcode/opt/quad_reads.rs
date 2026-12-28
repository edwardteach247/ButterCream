//! Clean-room pure-IR pixel-shader quad-derivative hoist (`NS3-8.3`, `opt/quad_reads.rs`).
//!
//! When a pixel shader samples a 2D texture (`dx.op.sample.f32`) inside a divergent branch using
//! UV coordinates computed from read-only descriptor-heap raw buffer SRV loads (`props0 == 11`,
//! `is_sampler == 0`), implicit quad derivatives computed inside the branch can read undefined
//! values from inactive neighbour pixels.
//!
//! This pass hoists the strictly pure + read-only heap raw SRV load slice feeding `(u, v)` to
//! the nearest dominating `CondBr` block (outside loops and within the same buffer memory
//! region), emits explicit `derivCoarseX`/`derivCoarseY` (opcodes 83/84) there, and rewrites
//! the `dx.op.sample.f32` call in place to `dx.op.sampleGrad.f32` (opcode 63).
//!
//! **Hard safety boundary:** strictly hoists pure ops and read-only view-heap raw SRV loads
//! (`raw_srv_load` + `createHandleFromHeap` with `is_sampler == 0`). Never hoists UAVs,
//! stores, atomics, barriers, discards, texture loads, wave/quad ops, phis, or side-effecting
//! calls.

use std::collections::HashSet;

use super::super::{Attr, Module, Op, Term, TypeDef, V, for_each_operand, successors};
use super::Tree;

const MAX_SLICE_INSTS: usize = 48;
const MAX_SLICE_DEPTH: usize = 16;

/// Marks every block belonging to a natural loop (detected via dominating backedges).
fn compute_in_loop(tree: &Tree, blocks_len: usize, succ_fn: impl Fn(usize) -> [Option<usize>; 2]) -> Vec<bool> {
    let mut in_loop = vec![false; blocks_len];
    for &b in &tree.order {
        for s in succ_fn(b).into_iter().flatten() {
            if tree.dominates(s, b) {
                let mut stack = vec![b];
                in_loop[s] = true;
                while let Some(cur) = stack.pop() {
                    if cur == s || in_loop[cur] {
                        continue;
                    }
                    in_loop[cur] = true;
                    for &p in &tree.preds[cur] {
                        if tree.dominates(s, p) {
                            stack.push(p);
                        }
                    }
                }
            }
        }
    }
    in_loop
}

impl Module {
    /// Hoists divergent-branch read-only view-heap raw SRV loads feeding 2D `sample.f32` UVs
    /// to their dominating branch head, emits `derivCoarseX`/`derivCoarseY`, and rewrites the
    /// sample in place to `sampleGrad.f32`.
    ///
    /// Pixel-shader only (`self.pixel`); returns `true` if any sample site was rewritten.
    pub(crate) fn hoist_quad_reads(&mut self) -> bool {
        if !self.pixel || self.blocks.is_empty() {
            return false;
        }
        let has_sample = self.funcs.iter().any(|f| f.name == "dx.op.sample.f32");
        let has_raw = self
            .funcs
            .iter()
            .any(|f| f.name.starts_with("dx.op.rawBufferLoad."));
        let has_heap = self
            .funcs
            .iter()
            .any(|f| f.name == "dx.op.createHandleFromHeap");
        if !has_sample || !has_raw || !has_heap {
            return false;
        }

        let tree = self.dominator_tree();
        let effects = self.effects();
        let has_buf_stores = self.stores_to_buffers();
        let entry_regions = has_buf_stores.then(|| self.memory_regions(&tree, &effects));
        let exit_regions = entry_regions.as_ref().map(|entry| {
            let n = self.blocks.len();
            (0..n)
                .map(|b| {
                    self.blocks[b]
                        .body
                        .iter()
                        .rev()
                        .find(|&&i| self.writes_memory(&effects, i))
                        .map_or(entry[b], |&i| n + i as usize)
                })
                .collect::<Vec<_>>()
        });
        let in_loop = compute_in_loop(&tree, self.blocks.len(), |b| {
            let s = successors(self.blocks[b].term);
            [s.first().copied(), s.get(1).copied()]
        });

        let mut def_blk = vec![usize::MAX; self.insts.len()];
        let mut def_pos = vec![0usize; self.insts.len()];
        for &b in &tree.order {
            for &id in &self.blocks[b].phis {
                def_blk[id as usize] = b;
            }
            for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                def_blk[id as usize] = b;
                def_pos[id as usize] = pos;
            }
        }

        // Gather candidate 2D `dx.op.sample.f32` sites in RPO order.
        let mut sites = Vec::new();
        for &sb in &tree.order {
            if in_loop[sb] {
                continue;
            }
            for &id in &self.blocks[sb].body {
                let Some(args) = self.call_args(V::Inst(id), "dx.op.sample.f32") else {
                    continue;
                };
                if args.len() != 11 || self.int_value(args[0]) != Some(60) {
                    continue;
                }
                let (u, v, c2, c3) = (args[3], args[4], args[5], args[6]);
                if !matches!(self.types[self.type_of(u).0 as usize], TypeDef::Float)
                    || !matches!(self.types[self.type_of(v).0 as usize], TypeDef::Float)
                    || !self.is_undef_val(c2)
                    || !self.is_undef_val(c3)
                {
                    continue;
                }
                sites.push((sb, id, u, v));
            }
        }
        if sites.is_empty() {
            return false;
        }

        let float = self.float();
        let undef_f = self.undef(float);
        let mut changed = false;

        for (sb, sample_id, u, v) in sites {
            // Walk up `idom` to the nearest dominating CondBr block outside loops.
            let mut hoist_blk = None;
            let mut cur = sb;
            while cur != 0 {
                let parent = tree.idom[cur];
                if parent == cur || parent == usize::MAX || in_loop[parent] {
                    break;
                }
                if let (Some(er), Some(xr)) = (&entry_regions, &exit_regions)
                    && xr[parent] != er[sb]
                {
                    break;
                }
                if matches!(self.blocks[parent].term, Some(Term::CondBr(..))) {
                    hoist_blk = Some(parent);
                    break;
                }
                cur = parent;
            }
            let Some(hoist_blk) = hoist_blk else {
                continue;
            };
            if let (Some(er), Some(xr)) = (&entry_regions, &exit_regions)
                && (xr[hoist_blk] != er[sb]
                    || self.blocks[sb].body[..def_pos[sample_id as usize]]
                        .iter()
                        .any(|&x| self.writes_memory(&effects, x)))
            {
                continue;
            }

            // Collect hoistable backward slice feeding `(u, v)`.
            let mut visited: HashSet<u32> = HashSet::new();
            let mut order: Vec<u32> = Vec::new();
            let mut saw_heap_raw = false;
            let ok = self.collect_quad_slice(
                u,
                hoist_blk,
                &tree,
                &def_blk,
                &def_pos,
                &in_loop,
                &effects,
                entry_regions.as_deref(),
                exit_regions.as_deref(),
                &mut visited,
                &mut order,
                &mut saw_heap_raw,
                0,
            ) && self.collect_quad_slice(
                v,
                hoist_blk,
                &tree,
                &def_blk,
                &def_pos,
                &in_loop,
                &effects,
                entry_regions.as_deref(),
                exit_regions.as_deref(),
                &mut visited,
                &mut order,
                &mut saw_heap_raw,
                0,
            );
            if !ok || !saw_heap_raw || order.is_empty() {
                continue;
            }

            // Move slice instructions in topological order to the end of `hoist_blk`.
            let moved: HashSet<u32> = order.iter().copied().collect();
            let mut touched_blocks: Vec<usize> = order.iter().map(|&id| def_blk[id as usize]).collect();
            touched_blocks.sort_unstable();
            touched_blocks.dedup();
            for b in touched_blocks {
                self.blocks[b].body.retain(|id| !moved.contains(id));
                for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                    def_pos[id as usize] = pos;
                }
            }
            for &id in &order {
                def_blk[id as usize] = hoist_blk;
                def_pos[id as usize] = self.blocks[hoist_blk].body.len();
                self.blocks[hoist_blk].body.push(id);
            }

            // Emit coarse quad derivatives at the dominating branch head.
            let dx_u = self.emit_dx_op(hoist_blk, "unary.f32", Attr::ReadNone, float, 83, &[u]);
            let dy_u = self.emit_dx_op(hoist_blk, "unary.f32", Attr::ReadNone, float, 84, &[u]);
            let dx_v = self.emit_dx_op(hoist_blk, "unary.f32", Attr::ReadNone, float, 83, &[v]);
            let dy_v = self.emit_dx_op(hoist_blk, "unary.f32", Attr::ReadNone, float, 84, &[v]);

            // Rewrite `sample.f32` in place to `sampleGrad.f32`, preserving its result ID.
            let Op::Call(_, orig_args) = &self.insts[sample_id as usize].op else {
                unreachable!()
            };
            let ret = self.insts[sample_id as usize].ty;
            let mut grad_args = orig_args[1..].to_vec();
            grad_args.splice(9..9, [dx_u, dx_v, undef_f, dy_u, dy_v, undef_f]);
            let V::Inst(tmp) =
                self.emit_dx_op(sb, "sampleGrad.f32", Attr::ReadOnly, ret, 63, &grad_args)
            else {
                unreachable!()
            };
            self.blocks[sb].body.pop();
            self.insts[sample_id as usize].op =
                std::mem::replace(&mut self.insts[tmp as usize].op, Op::Extract(undef_f, 0));
            changed = true;
        }

        if changed {
            self.drop_unused_functions();
        }
        changed
    }

    /// True when instruction `id` is a read-only view-heap raw buffer SRV load (`props0 == 11`,
    /// `is_sampler == 0`, zero UAV/coherent/ROV flags).
    fn is_heap_raw_srv_load(&self, id: u32) -> bool {
        let Some((_, _, src)) = self.raw_srv_load(id) else {
            return false;
        };
        self.call_args(src, "dx.op.createHandleFromHeap")
            .is_some_and(|args| args.len() >= 3 && matches!(self.int_k(args[2]), Some((_, 0))))
    }

    /// True when `id` is safe to hoist across a pixel-shader branch without changing semantics.
    fn is_hoistable_quad_op(&self, id: u32, saw_heap_raw: &mut bool) -> bool {
        match &self.insts[id as usize].op {
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
            Op::Call(f, args) => {
                if self.is_heap_raw_srv_load(id) {
                    *saw_heap_raw = true;
                    return true;
                }
                let name = self.funcs[*f as usize].name.as_str();
                if name == "dx.op.createHandleFromHeap" {
                    return args.len() >= 3 && matches!(self.int_k(args[2]), Some((_, 0)));
                }
                name.starts_with("dx.op.cbufferLoadLegacy")
                    || name.starts_with("dx.op.binary.")
                    || name.starts_with("dx.op.unary.")
                    || name.starts_with("dx.op.tertiary.")
                    || name.starts_with("dx.op.unaryBits.")
                    || matches!(
                        name,
                        "dx.op.legacyF16ToF32"
                            | "dx.op.legacyF32ToF16"
                            | "dx.op.createHandleFromBinding"
                            | "dx.op.annotateHandle"
                    )
            }
            // Reject phis, memory pointers, stores, atomics, UAVs, barriers, discards, wave ops.
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_quad_slice(
        &self,
        v: V,
        hoist_blk: usize,
        tree: &Tree,
        def_blk: &[usize],
        def_pos: &[usize],
        in_loop: &[bool],
        effects: &[super::Effect],
        entry_regions: Option<&[usize]>,
        exit_regions: Option<&[usize]>,
        visited: &mut HashSet<u32>,
        order: &mut Vec<u32>,
        saw_heap_raw: &mut bool,
        depth: usize,
    ) -> bool {
        let V::Inst(id) = v else {
            return true;
        };
        let b = def_blk[id as usize];
        if b == usize::MAX {
            return false;
        }
        // Already available at the end of `hoist_blk`.
        if b == hoist_blk || tree.dominates(b, hoist_blk) {
            return true;
        }
        if !visited.insert(id) {
            return true;
        }
        if depth >= MAX_SLICE_DEPTH
            || order.len() >= MAX_SLICE_INSTS
            || in_loop[b]
            || !tree.dominates(hoist_blk, b)
        {
            return false;
        }
        if let (Some(er), Some(xr)) = (entry_regions, exit_regions)
            && (xr[hoist_blk] != er[b]
                || self.blocks[b].body[..def_pos[id as usize]]
                    .iter()
                    .any(|&x| self.writes_memory(effects, x)))
        {
            return false;
        }
        if !self.is_hoistable_quad_op(id, saw_heap_raw) {
            return false;
        }
        let mut ok = true;
        for_each_operand(&self.insts[id as usize].op, |op_v| {
            if ok {
                ok = self.collect_quad_slice(
                    op_v,
                    hoist_blk,
                    tree,
                    def_blk,
                    def_pos,
                    in_loop,
                    effects,
                    entry_regions,
                    exit_regions,
                    visited,
                    order,
                    saw_heap_raw,
                    depth + 1,
                );
            }
        });
        if ok {
            order.push(id);
        }
        ok
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{Attr, Term, pred};
    use super::*;
    use crate::emit::shader::Shader;

    fn build_divergent_sample(pixel: bool, props0: u32, with_store: bool) -> (Shader, usize, usize) {
        let mut s = Shader::new(pixel);
        let entry = s.entry;
        let then_b = s.m.new_block();
        let else_b = s.m.new_block();
        let exit = s.m.new_block();

        let cbuf = s.root_cbv_handle(0);
        let r0 = s.m.i32(0);
        let row = s.op(
            entry,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            s.t.cbuf_ret,
            59,
            &[cbuf, r0],
        );
        let slot = s.m.extract(entry, row, 0);
        let off = s.m.extract(entry, row, 1);
        let cond = s.m.cmp(entry, pred::NE, off, r0);
        let tex_h = s.root_srv_handle(0);
        let samp_h = s.sampler_handle(entry, 0);
        s.m.terminate(entry, Term::CondBr(cond, then_b, else_b));

        let no = s.m.bool(false);
        let raw_h = s.op(
            then_b,
            "createHandleFromHeap",
            Attr::ReadNone,
            s.t.handle,
            218,
            &[slot, no, no],
        );
        let ann_h = s.annotate(then_b, raw_h, props0, 0);
        if with_store {
            let uav_h = s.annotate(then_b, raw_h, 11 | 0x1000, 0);
            let (iu, k7, m1, k4) = (s.m.undef(s.t.i32), s.m.i32(7), s.m.i8(1), s.m.i32(4));
            s.op(
                then_b,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[uav_h, r0, iu, k7, iu, iu, iu, m1, k4],
            );
        }
        let (iu, m3, k4) = (s.m.undef(s.t.i32), s.m.i8(3), s.m.i32(4));
        let ld = s.op(
            then_b,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            139,
            &[ann_h, off, iu, m3, k4],
        );
        let u = s.m.extract(then_b, ld, 0);
        let v = s.m.extract(then_b, ld, 1);
        let fu = s.m.undef(s.t.f32);
        let samp = s.op(
            then_b,
            "sample.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            60,
            &[tex_h, samp_h, u, v, fu, fu, r0, r0, iu, fu],
        );
        let out_r = s.m.extract(then_b, samp, 0);
        let col = s.m.i8(0);
        s.op(
            then_b,
            "storeOutput.f32",
            Attr::NoUnwind,
            s.t.void,
            5,
            &[r0, r0, col, out_r],
        );
        s.m.terminate(then_b, Term::Br(exit));
        s.m.terminate(else_b, Term::Br(exit));
        s.m.terminate(exit, Term::Ret);
        (s, entry, then_b)
    }

    #[test]
    fn hoists_heap_raw_srv_load_and_emits_coarse_sample_grad() {
        let (mut s, entry, then_b) = build_divergent_sample(true, 11, false);
        s.m.set_pixel(true);
        assert!(s.m.hoist_quad_reads());
        assert!(s.m.verify().is_ok());

        let has_in = |blk: usize, name: &str| {
            s.m.blocks[blk]
                .body
                .iter()
                .any(|&id| matches!(&s.m.insts[id as usize].op, Op::Call(f, _) if s.m.funcs[*f as usize].name == name))
        };
        assert!(has_in(entry, "dx.op.rawBufferLoad.f32"));
        assert!(!has_in(then_b, "dx.op.rawBufferLoad.f32"));
        assert!(has_in(entry, "dx.op.unary.f32"));
        assert!(has_in(then_b, "dx.op.sampleGrad.f32"));
        assert!(!has_in(then_b, "dx.op.sample.f32"));

        // Verify opcodes 83 (derivCoarseX) and 84 (derivCoarseY) in entry.
        let deriv_ops: Vec<i64> = s.m.blocks[entry]
            .body
            .iter()
            .filter_map(|&id| {
                let args = s.m.call_args(V::Inst(id), "dx.op.unary.f32")?;
                s.m.int_value(args[0])
            })
            .collect();
        assert_eq!(deriv_ops, [83, 84, 83, 84]);

        // Second run must be idempotent.
        assert!(!s.m.hoist_quad_reads());
    }

    #[test]
    fn rejects_non_pixel_uav_and_store_separated_loads() {
        // Non-pixel shader.
        let (mut s, _, _) = build_divergent_sample(false, 11, false);
        s.m.set_pixel(false);
        assert!(!s.m.hoist_quad_reads());

        // UAV raw buffer load (props0 = 11 | 0x1000).
        let (mut s, _, _) = build_divergent_sample(true, 11 | 0x1000, false);
        s.m.set_pixel(true);
        assert!(!s.m.hoist_quad_reads());

        // Intervening rawBufferStore before raw SRV load.
        let (mut s, _, _) = build_divergent_sample(true, 11, true);
        s.m.set_pixel(true);
        assert!(!s.m.hoist_quad_reads());
    }
}
