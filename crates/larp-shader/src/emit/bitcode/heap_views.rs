//! Raw buffer views taken through an unbounded descriptor table over the view heap
//! instead of `createHandleFromHeap` (`80-vcrr abdd565`, GPL-3.0-or-later).
//!
//! An NVIDIA card reads a raw buffer whose view comes from `CreateHandleFromHeap` 2-2.5x
//! slower than one bound through a descriptor table (RTX 4060 Laptop: 0.53 ms vs 0.21 ms
//! spread, 0.19 ms vs 0.10 ms uniform). Naming those views through an unbounded SRV range
//! starting at the bound view heap base keeps the exact same descriptor indices and bounds.
//!
//! **CRITICAL BC SLOT/SPACE MAPPING (ZERO COLLISIONS):**
//! - [`SLOT_HEAP_VIEWS`] = `246` (NOT upstream `247`, which collides with BC's `SLOT_TABLES_PS = 247`)
//! - [`HEAP_VIEWS_SPACE`] = `5` (NOT upstream `4`, which collides with BC's `SAMPLER_DATA_SPACE = 4`)
//!
//! Also includes LCA [`Module::share_views`] hoisting so a view used across sibling branches
//! is fetched once from the table in their nearest common dominator.

use std::collections::BTreeMap;

use super::{Attr, Bin, FxHashMap, Inst, Module, Op, Ty, V, for_each_operand, opt};

/// Root SRV slot for the unbounded view-heap mirror table (`t246` logically in `root_srvs`).
/// Strictly disjoint from BC's `SLOT_TABLES_PS = 247` and `SLOT_RTAS = 248`.
pub(crate) const SLOT_HEAP_VIEWS: u32 = crate::emit::shader::SLOT_HEAP_VIEWS as u32;

/// Register space for the unbounded view-heap mirror table (`t0..unbounded, space5`).
/// Strictly disjoint from BC's `SAMPLER_DATA_SPACE = 4`, `GLOBAL_SAMPLER_SPACE = 2`,
/// `ROOT_CBV_SPACE = 1`, `USER_DATA_SPACE = 0`, and `LAYER_CONSTANTS_SPACE = 50`.
pub(crate) const HEAP_VIEWS_SPACE: u32 = crate::emit::shader::HEAP_VIEWS_SPACE;

/// Programs measured to gain from [`Module::raw_views_from_table`] (`80-vcrr abdd565`).
/// Kept sorted for binary search. Only compute programs are rewritten in Phase 2 so
/// `GlobalGfx` stays strictly within its 64-DW root-signature budget.
#[rustfmt::skip]
const VIEWS_FROM_TABLE: &[u64] = &[
    0x0d95a0ceb34fc6f1, 0x2c21eabe9e9c0bd4, 0x2dc364df5d3278b8, 0x4a05640ec16718ad,
    0x577248728544d74b, 0x6118bc6caf96212f, 0x627936a28dc0045d, 0x6318f669e4f17d65,
    0x84fa3f0e36ec63f4, 0x87bf9e3f2bf2f052, 0x87e1b24c2ba5f304, 0x940c2635dc1312f4,
    0xea8689d4263d085e,
];

/// Whether `hash` is eligible for [`Module::raw_views_from_table`] on NVIDIA compute hosts.
pub(crate) fn views_from_table(hash: u64) -> bool {
    VIEWS_FROM_TABLE.binary_search(&hash).is_ok()
}

impl Module {
    /// Rewrites every raw SRV view (`raw`: `annotateHandle` properties `{11, 0}`) coming from
    /// `dx.op.createHandleFromHeap` (view heap only, `is_sampler == 0`) to come from the
    /// unbounded descriptor-table binding `bind` (`dx.op.createHandleFromBinding`).
    ///
    /// Returns `true` if at least one handle was rewritten.
    pub(crate) fn raw_views_from_table(&mut self, raw: V, bind: V, handle: Ty) -> bool {
        let named = |m: &Self, v: V, name: &str| -> Option<Vec<V>> {
            let V::Inst(i) = v else { return None };
            let Op::Call(f, args) = &m.insts[i as usize].op else {
                return None;
            };
            (m.funcs[*f as usize].name == name).then(|| args.clone())
        };
        let mut plan = Vec::new();
        for &i in self.blocks.iter().flat_map(|b| &b.body) {
            let Some(note) = named(self, V::Inst(i), "dx.op.annotateHandle") else {
                continue;
            };
            if note.get(2) != Some(&raw) {
                continue;
            }
            // Args: [opcode, index, is_sampler, non_uniform]
            if let Some(&[_, index, sampler, apart]) =
                named(self, note[1], "dx.op.createHandleFromHeap").as_deref()
                && self.int_value(sampler) == Some(0)
            {
                plan.push((i, index, apart));
            }
        }
        if plan.is_empty() {
            return false;
        }
        let (int, bit, bound) = (self.int(32), self.int(1), self.type_of(bind));
        let ty = self.func_ty(handle, vec![int, bound, int, bit]);
        self.ptr(ty);
        let V::Func(make) =
            self.function("dx.op.createHandleFromBinding", ty, Some(Attr::ReadNone), false)
        else {
            return false;
        };
        let code = self.i32(217);
        let mut before: FxHashMap<u32, u32> = FxHashMap::default();
        for (i, index, apart) in plan {
            let n = self.insts.len() as u32;
            self.insts.push(Inst {
                ty: handle,
                op: Op::Call(make, vec![code, bind, index, apart]),
            });
            if let Op::Call(_, args) = &mut self.insts[i as usize].op {
                args[1] = V::Inst(n);
            }
            before.insert(i, n);
        }
        for blk in &mut self.blocks {
            if blk.body.iter().any(|i| before.contains_key(i)) {
                blk.body = blk
                    .body
                    .iter()
                    .flat_map(|i| before.get(i).copied().into_iter().chain([*i]))
                    .collect();
            }
        }
        self.share_views(bind);
        self.optimise_cleanup(opt::DEAD);
        true
    }

    /// Hoists uniform `createHandleFromBinding` calls on `bind` used in multiple blocks to
    /// their lowest common dominator when every operand is available there (or is a read from
    /// a constant buffer already read in a dominating block).
    fn share_views(&mut self, bind: V) {
        let tree = self.dominator_tree();
        let mut place = vec![(usize::MAX, 0usize); self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for (k, &i) in blk.phis.iter().chain(&blk.body).enumerate() {
                place[i as usize] = (b, k);
            }
        }
        let mut numbers = Numbers::default();
        let mut takes: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        let mut reads: FxHashMap<u32, Vec<usize>> = FxHashMap::default();
        for (b, blk) in self.blocks.iter().enumerate() {
            for &i in &blk.body {
                let Op::Call(f, args) = &self.insts[i as usize].op else {
                    continue;
                };
                let name = self.funcs[*f as usize].name.as_str();
                if name == "dx.op.createHandleFromBinding"
                    && args[1] == bind
                    && self.int_value(args[3]) == Some(0)
                {
                    let n = numbers.of(self, args[2]);
                    takes.entry(n).or_default().push(i);
                } else if name.starts_with("dx.op.cbufferLoadLegacy") {
                    let n = numbers.of(self, args[1]);
                    reads.entry(n).or_default().push(b);
                }
            }
        }
        let mut now: FxHashMap<u32, u32> = FxHashMap::default();
        for takes in takes.into_values().filter(|t| t.len() > 1) {
            let mut at = place[takes[0] as usize].0;
            if at == usize::MAX
                || takes
                    .iter()
                    .any(|&i| tree.idom.get(place[i as usize].0).is_none_or(|&d| d == usize::MAX))
            {
                continue;
            }
            for &i in &takes[1..] {
                while !tree.dominates(at, place[i as usize].0) {
                    at = tree.idom[at];
                }
            }
            let first = takes
                .iter()
                .copied()
                .filter(|&i| place[i as usize].0 == at)
                .min_by_key(|&i| place[i as usize].1);
            let shared = match first {
                Some(i) => i,
                None => {
                    let mut made = Vec::new();
                    if !self.can_make(takes[0], at, &tree, &place, &mut numbers, &reads, 0) {
                        continue;
                    }
                    let V::Inst(i) = self.make_at(takes[0], at, &tree, &place, &mut made) else {
                        continue;
                    };
                    self.blocks[at].body.extend(made.iter().map(|&(_, n)| n));
                    i
                }
            };
            now.extend(takes.iter().filter(|&&i| i != shared).map(|&i| (i, shared)));
        }
        for inst in &mut self.insts {
            opt::map_operands(&mut inst.op, |v| match v {
                V::Inst(i) => V::Inst(now.get(&i).copied().unwrap_or(i)),
                v => v,
            });
        }
    }

    /// Whether `i` can be rematerialized safely at the end of block `at`.
    #[allow(clippy::too_many_arguments)]
    fn can_make(
        &self,
        i: u32,
        at: usize,
        tree: &opt::Tree,
        place: &[(usize, usize)],
        numbers: &mut Numbers,
        reads: &FxHashMap<u32, Vec<usize>>,
        depth: u32,
    ) -> bool {
        if place
            .get(i as usize)
            .is_some_and(|p| p.0 != usize::MAX && tree.dominates(p.0, at))
        {
            return true;
        }
        let op = &self.insts[i as usize].op;
        if depth > 12 || !Numbers::known(self, op) {
            return false;
        }
        if let Op::Call(f, args) = op
            && self.funcs[*f as usize].name.starts_with("dx.op.cbufferLoadLegacy")
        {
            let n = numbers.of(self, args[1]);
            if !reads
                .get(&n)
                .is_some_and(|r| r.iter().any(|&b| tree.dominates(b, at)))
            {
                return false;
            }
        }
        let mut good = true;
        for_each_operand(op, |v| {
            if let V::Inst(i) = v {
                good = good && self.can_make(i, at, tree, place, numbers, reads, depth + 1);
            }
        });
        good
    }

    /// Clones `i` and its non-dominating dependencies to the end of `at`, tracking new IDs in `made`.
    fn make_at(
        &mut self,
        i: u32,
        at: usize,
        tree: &opt::Tree,
        place: &[(usize, usize)],
        made: &mut Vec<(u32, u32)>,
    ) -> V {
        if place
            .get(i as usize)
            .is_some_and(|p| p.0 != usize::MAX && tree.dominates(p.0, at))
        {
            return V::Inst(i);
        }
        if let Some(&(_, n)) = made.iter().find(|m| m.0 == i) {
            return V::Inst(n);
        }
        let Inst { ty, mut op } = self.insts[i as usize].clone();
        opt::map_operands(&mut op, |v| match v {
            V::Inst(i) => self.make_at(i, at, tree, place, made),
            v => v,
        });
        let n = self.insts.len() as u32;
        self.insts.push(Inst { ty, op });
        made.push((i, n));
        V::Inst(n)
    }
}

/// Structural value numbering for pure handle/index expressions.
#[derive(Default)]
struct Numbers {
    of: FxHashMap<V, u32>,
    made: FxHashMap<String, u32>,
}

impl Numbers {
    /// Whether `op` is pure and safe to hoist across control flow.
    fn known(m: &Module, op: &Op) -> bool {
        match op {
            Op::Bin(b, ..) => matches!(
                b,
                Bin::Add
                    | Bin::Sub
                    | Bin::Mul
                    | Bin::And
                    | Bin::Or
                    | Bin::Xor
                    | Bin::Shl
                    | Bin::LShr
                    | Bin::AShr
            ),
            Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
            Op::Call(f, _) => {
                let name = m.funcs[*f as usize].name.as_str();
                name.starts_with("dx.op.cbufferLoadLegacy")
                    || name.starts_with("dx.op.binary.")
                    || matches!(name, "dx.op.createHandleFromBinding" | "dx.op.annotateHandle")
            }
            _ => false,
        }
    }

    fn of(&mut self, m: &Module, v: V) -> u32 {
        if let Some(&n) = self.of.get(&v) {
            return n;
        }
        let mut key = format!("{v:?}");
        if let V::Inst(i) = v
            && Self::known(m, &m.insts[i as usize].op)
        {
            let mut parts = Vec::new();
            for_each_operand(&m.insts[i as usize].op, |v| parts.push(v));
            let parts: Vec<u32> = parts.into_iter().map(|v| self.of(m, v)).collect();
            let mut op = m.insts[i as usize].op.clone();
            opt::map_operands(&mut op, |_| V::Const(0));
            key = format!("{op:?} {:?} {parts:?}", m.insts[i as usize].ty);
        }
        let next = self.made.len() as u32;
        let n = *self.made.entry(key).or_insert(next);
        self.of.insert(v, n);
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::{Term, pred};
    use crate::emit::shader::Shader;

    #[test]
    fn slot_and_space_do_not_collide_with_bc_reserved_bindings() {
        assert_eq!(SLOT_HEAP_VIEWS, 246);
        assert_eq!(HEAP_VIEWS_SPACE, 5);
        assert_ne!(SLOT_HEAP_VIEWS, u32::from(crate::emit::shader::SLOT_TABLES_PS));
        assert_ne!(HEAP_VIEWS_SPACE, crate::emit::lower::SAMPLER_DATA_SPACE);
    }

    #[test]
    fn views_from_table_list_is_sorted_unique_and_matches_expected_entries() {
        assert!(VIEWS_FROM_TABLE.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(VIEWS_FROM_TABLE.len(), 13);
        assert!(views_from_table(0x2dc3_64df_5d32_78b8));
        assert!(views_from_table(0x940c_2635_dc13_12f4));
        assert!(!views_from_table(0xdead_beef_cafe_babe));
    }

    fn raw_heap_handle(s: &mut Shader, at: usize, index: V, apart: bool, props: (u32, u32)) -> V {
        let no = s.m.bool(false);
        let nu = s.m.bool(apart);
        let h = s.op(at, "createHandleFromHeap", Attr::ReadNone, s.t.handle, 218, &[index, no, nu]);
        s.annotate(at, h, props.0, props.1)
    }

    fn views(s: &mut Shader) -> [Vec<(V, bool)>; 2] {
        s.m.terminate(s.entry, Term::Ret);
        let raw = [s.m.i32(11), s.m.i32(0)];
        let raw = s.m.aggregate(s.t.props, &raw);
        let bind = [
            s.m.i32(0),
            s.m.i32(u32::MAX),
            s.m.i32(HEAP_VIEWS_SPACE),
            s.m.i8(0),
        ];
        let bind = s.m.aggregate(s.t.bind, &bind);
        s.m.raw_views_from_table(raw, bind, s.t.handle);
        assert!(s.m.verify().is_ok());
        ["dx.op.createHandleFromHeap", "dx.op.createHandleFromBinding"].map(|name| {
            let body = s.m.blocks.iter().flat_map(|b| &b.body);
            body.filter_map(|&i| match &s.m.insts[i as usize].op {
                Op::Call(f, args) if s.m.funcs[*f as usize].name == name => {
                    let index = if name.ends_with("Heap") {
                        args[1]
                    } else {
                        args[2]
                    };
                    (name.ends_with("Heap") || args[1] == bind)
                        .then(|| (index, s.m.int_value(args[3]) != Some(0)))
                }
                _ => None,
            })
            .collect()
        })
    }

    fn read(s: &mut Shader, at: usize, h: V) {
        let (off, any, mask, align) = (s.m.i32(0), s.m.undef(s.t.i32), s.m.i8(1), s.m.i32(4));
        let r = s.op(
            at,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            139,
            &[h, off, any, mask, align],
        );
        let x = s.m.extract(at, r, 0);
        let (id, zero, col) = (s.m.i32(0), s.m.i32(0), s.m.i8(0));
        s.op(
            at,
            "storeOutput.f32",
            Attr::NoUnwind,
            s.t.void,
            5,
            &[id, zero, col, x],
        );
    }

    #[test]
    fn raw_view_is_taken_from_table_at_same_index() {
        for apart in [false, true] {
            let mut s = Shader::new(false);
            let entry = s.entry;
            let index = s.m.i32(1234);
            let h = raw_heap_handle(&mut s, entry, index, apart, (11, 0));
            read(&mut s, entry, h);
            let expected = s.m.i32(1234);
            assert_eq!(views(&mut s), [vec![], vec![(expected, apart)]]);
        }
    }

    #[test]
    fn uav_and_typed_views_stay_on_heap() {
        for props in [(11 | 0x1000, 0), (10, 0x409)] {
            let mut s = Shader::new(false);
            let entry = s.entry;
            let index = s.m.i32(7);
            let h = raw_heap_handle(&mut s, entry, index, false, props);
            read(&mut s, entry, h);
            let expected = s.m.i32(7);
            assert_eq!(views(&mut s), [vec![(expected, false)], vec![]]);
        }
    }

    fn in_two_branches(before: bool) -> Shader {
        let mut s = Shader::new(false);
        let constants = |s: &mut Shader, at, row| {
            let (one, row) = (s.m.i32(1), s.m.i32(row));
            let (space, kind) = (s.m.i32(3), s.m.i8(2));
            let bind = s.m.aggregate(s.t.bind, &[one, one, space, kind]);
            let no = s.m.bool(false);
            let h = s.op(
                at,
                "createHandleFromBinding",
                Attr::ReadNone,
                s.t.handle,
                217,
                &[bind, one, no],
            );
            let h = s.annotate(at, h, 13, 65536);
            let r = s.op(
                at,
                "cbufferLoadLegacy.i32",
                Attr::ReadOnly,
                s.t.cbuf_ret,
                59,
                &[h, row],
            );
            s.m.extract(at, r, 2)
        };
        let entry = s.entry;
        let zero = s.m.i32(0);
        let x = if before {
            constants(&mut s, entry, 0)
        } else {
            zero
        };
        let test = s.m.cmp(entry, pred::EQ, x, zero);
        let (a, b, end) = (s.m.new_block(), s.m.new_block(), s.m.new_block());
        s.m.terminate(entry, Term::CondBr(test, a, b));
        for at in [a, b] {
            let index = constants(&mut s, at, 5);
            let h = raw_heap_handle(&mut s, at, index, false, (11, 0));
            read(&mut s, at, h);
            s.m.terminate(at, Term::Br(end));
        }
        s.entry = end;
        s
    }

    #[test]
    fn two_branches_share_table_view_when_cbuffer_dominated() {
        for (before, takes) in [(true, 1), (false, 2)] {
            let mut s = in_two_branches(before);
            let [heap, table] = views(&mut s);
            assert_eq!(
                (heap.len(), table.len()),
                (0, takes),
                "constants read before: {before}"
            );
        }
    }
}
