//! Coalesce raw buffer field loads into aligned 8B/16B row loads on NVIDIA Wave32
//! (`80-vcrr e519a19`, GPL-3.0-or-later).
//!
//! On NVIDIA GPUs, a `rawBufferLoad` with alignment 4 executes as four scalar loads, whereas
//! alignment 16 executes as one 16B load (4.15 ms -> 1.53 ms in microbench; -0.5 ms across 48
//! city shaders). After [`Module::roomy_addresses`] leaves each load address as `base + field`,
//! this pass:
//! - [`Module::join_field_rows`]: when `base` is proven 16B- or 8B-aligned (`start_low_bits >= 3`),
//!   merges loads touching the same row into one aligned load (8B or 16B) at the earliest load
//!   that dominates them (same block, or dominating blocks when `across == true`).
//! - [`Module::turn_field_rows`]: when `base` is only 4B-aligned and enough fields span adjacent
//!   rows, loads the covering 16B-aligned rows and selects each dword from its shifted lane.
//!
//! Strictly guarded on `host_nvidia() && host_max_wave() <= 32`. Pure IR: without `lower.rs`
//! forcing `shift = 0` on 16B-row structured buffers, `start_low_bits` sees the dynamic `t253`
//! shift as 0-bit-aligned and safely skips unaligned loads.

use std::collections::BTreeSet;

use super::super::{Bin, FxHashMap, Inst, Module, Op, TypeDef, V, for_each_operand, pred};
use super::Tree;

/// Maximum positive field offset from element start (matching `roomy_addresses`).
const FIELD: u64 = 0x1000;

/// Recursion depth when proving element alignment or no-wrap bounds.
const DEPTH: u32 = 6;

/// Dwords read of one 8B or 16B row and the loads consuming them.
struct Row {
    block: usize,
    at: usize,
    load: u32,
    state: usize,
    dwords: u8,
    of: Vec<(u32, i32)>,
}

/// Computes `(first_dword, dmask, align_bytes)` for a non-zero row dword bitmask.
fn shape(dwords: u8) -> (u32, u32, u32) {
    let (first, last) = (dwords.trailing_zeros(), 7 - dwords.leading_zeros());
    match (first, last) {
        (a, b) if a == b => (a, 1, 4),
        (0, 1) | (2, 3) => (first, 3, 8),
        _ => (0, 15, 16),
    }
}

/// Dwords read from an element whose start is only 4B-aligned, mapped to covering 16B rows.
struct Turned {
    block: usize,
    at: usize,
    load: u32,
    state: usize,
    base: V,
    dwords: BTreeSet<u32>,
    of: Vec<(u32, u32)>,
}

/// 16B rows (counted from the row containing the element start) that dword `k` may touch.
fn rows_of(k: u32) -> std::ops::RangeInclusive<u32> {
    k / 4..=(k + 3) / 4
}

impl Turned {
    /// Drops dwords that do not share any row and groups that save fewer than two loads.
    fn trim(&mut self) -> bool {
        loop {
            let mut asked: FxHashMap<u32, u32> = FxHashMap::default();
            for r in self.dwords.iter().flat_map(|&k| rows_of(k)) {
                *asked.entry(r).or_default() += 1;
            }
            let Some(&k) = self
                .dwords
                .iter()
                .find(|&&k| rows_of(k).any(|r| asked[&r] == 1))
            else {
                break;
            };
            self.dwords.remove(&k);
        }
        let mut together: Vec<(Vec<u32>, u32, u32)> = Vec::new();
        for &k in &self.dwords {
            let (from, to) = rows_of(k).into_inner();
            match together.last_mut() {
                Some((dwords, _, last)) if from <= *last => {
                    dwords.push(k);
                    *last = to;
                }
                _ => together.push((vec![k], from, to)),
            }
        }
        self.dwords = together
            .into_iter()
            .filter(|(d, from, to)| d.len() as u32 >= to - from + 3)
            .flat_map(|(d, ..)| d)
            .collect();
        !self.dwords.is_empty()
    }
}

impl Module {
    fn is_nvidia_wave32() -> bool {
        crate::emit::lower::host_nvidia() && crate::emit::lower::host_max_wave() <= 32
    }

    /// Whether `handle` is an annotated view coming from `createHandleFromHeap`
    /// (OOB dwords on heap views are hardware-zeroed, making row widening sound).
    fn is_heap_view(&self, handle: V) -> bool {
        self.call_args(handle, "dx.op.annotateHandle")
            .and_then(|a| a.get(1).copied())
            .is_some_and(|h| self.call_args(h, "dx.op.createHandleFromHeap").is_some())
    }

    /// Guaranteed trailing zero bits of an element start address.
    fn start_low_bits(&self, v: V, depth: u32) -> u32 {
        let Some(next) = depth.checked_sub(1) else {
            return 0;
        };
        let both = |a, b| self.start_low_bits(a, next).min(self.start_low_bits(b, next));
        match self.op_of(v) {
            Some(&Op::Bin(Bin::Add, a, b)) | Some(&Op::Select(_, a, b)) => both(a, b),
            Some(Op::Phi(from)) => from
                .iter()
                .map(|&(x, _)| {
                    if x == v {
                        32
                    } else {
                        self.start_low_bits(x, next)
                    }
                })
                .min()
                .unwrap_or(0),
            Some(op) => match self.binary_i32_operands(op, 40) {
                Some((a, b)) => both(a, b),
                None => self.even_low_bits(v, DEPTH as u8),
            },
            None => self.even_low_bits(v, 0),
        }
    }

    /// Splits a constant 32-bit field offset `< FIELD` off `v` when `a + k` cannot wrap.
    fn element_and_field(&self, v: V) -> (V, u64) {
        if let Some(&Op::Bin(Bin::Add, a, k)) = self.op_of(v)
            && let Some((32, k)) = self.int_k(k)
            && k < FIELD
            && self.int_k(a).is_none()
            && self.unsigned_max(a, 32, DEPTH) <= u64::from(u32::MAX) - k
        {
            return (a, k);
        }
        (v, 0)
    }

    /// Whether instruction `i` may alter buffer contents visible to raw SRV loads.
    fn changes_buffers(&self, i: u32) -> bool {
        let Op::Call(f, _) = &self.insts[i as usize].op else {
            return false;
        };
        let name = self.func_name(*f);
        let name = name.strip_prefix("dx.op.").unwrap_or(name);
        // Group-shared barriers (mode & 6 == 0) cannot publish buffer writes.
        let views = |mode: u32| mode & 6 != 0;
        ["bufferStore", "rawBufferStore", "atomic"]
            .iter()
            .any(|n| name.starts_with(n))
            || (name.starts_with("barrier") && self.barrier_mode(i).is_none_or(views))
    }

    /// Bitmask of extracted lanes `0..=3` per instruction; bit 7 marks whole-value/status use.
    fn lanes_read(&self) -> Vec<u8> {
        let mut lanes = vec![0u8; self.insts.len()];
        for block in &self.blocks {
            for &i in block.phis.iter().chain(&block.body) {
                let op = &self.insts[i as usize].op;
                if let &Op::Extract(V::Inst(x), lane @ 0..=3) = op {
                    lanes[x as usize] |= 1 << lane;
                    continue;
                }
                for_each_operand(op, |v| {
                    if let V::Inst(id) = v {
                        lanes[id as usize] |= 1 << 7;
                    }
                });
            }
        }
        lanes
    }

    /// Matches an align-4 heap raw SRV load: `(func, handle, base, field_offset_bytes)`.
    fn field_load(&self, i: u32) -> Option<(u32, V, V, u32)> {
        let (func, args, _) = self.raw_srv_load(i)?;
        let &[_, handle, address, element, _, align] = args else {
            return None;
        };
        if !self.is_undef_val(element)
            || self.int_k(align) != Some((32, 4))
            || self.int_k(address).is_some()
            || !self.is_heap_view(handle)
        {
            return None;
        }
        let (base, start) = self.element_and_field(address);
        start.is_multiple_of(4).then_some((func, handle, base, start as u32))
    }

    /// Coalesces loads sharing an 8B/16B-aligned row into one aligned load.
    /// When `across` is true, also merges loads in dominated blocks within the same buffer region.
    pub(crate) fn join_field_rows(&mut self, across: bool) -> bool {
        if !Self::is_nvidia_wave32() || self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let rows = self.field_rows(&tree, across);
        if rows.is_empty() {
            return false;
        }
        let int = self.int(32);
        let mut now: FxHashMap<(u32, u32), (u32, u32)> = FxHashMap::default();
        let mut before: Vec<(usize, usize, u32)> = Vec::new();
        for (base, start, row) in &rows {
            let (first, mask, align) = shape(row.dwords);
            let mut address = *base;
            if start + 4 * first != 0 {
                let field = self.i32(start + 4 * first);
                let id = self.insts.len() as u32;
                self.insts.push(Inst {
                    ty: int,
                    op: Op::Bin(Bin::Add, address, field),
                });
                before.push((row.block, row.at, id));
                address = V::Inst(id);
            }
            let mask_v = self.i8(mask as u8);
            let align_v = self.i32(align);
            let Inst {
                ty,
                op: Op::Call(f, args),
            } = &self.insts[row.load as usize]
            else {
                unreachable!()
            };
            let args = vec![args[0], args[1], address, args[3], mask_v, align_v];
            let id = self.insts.len() as u32;
            self.insts.push(Inst {
                ty: *ty,
                op: Op::Call(*f, args),
            });
            before.push((row.block, row.at, id));
            for &(load, offset) in &row.of {
                for lane in 0..4 {
                    let dword = offset + lane as i32;
                    if (0..4).contains(&dword) && row.dwords & (1 << dword) != 0 {
                        now.insert((load, lane), (id, dword as u32 - first));
                    }
                }
            }
        }
        for inst in &mut self.insts {
            if let Op::Extract(V::Inst(load), lane) = inst.op
                && let Some(&(new_load, new_lane)) = now.get(&(load, lane))
            {
                inst.op = Op::Extract(V::Inst(new_load), new_lane);
            }
        }
        self.put_before(before);
        self.drop_dead();
        true
    }

    /// Rewrites dense field reads off a 4B-aligned element base into 16B-aligned row loads
    /// plus lane selects (`bit 2`, `bit 3` of `base`).
    pub(crate) fn turn_field_rows(&mut self) -> bool {
        if !Self::is_nvidia_wave32() || self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let lanes = self.lanes_read();
        let effects = self.effects();
        let states = self
            .stores_to_buffers()
            .then(|| self.memory_regions(&tree, &effects));
        let mut all: Vec<Turned> = Vec::new();
        for &b in &tree.order {
            let mut state = states.as_ref().map_or(0, |s| s[b]);
            let mut here: FxHashMap<(u32, V, V), usize> = FxHashMap::default();
            for (at, &i) in self.blocks[b].body.iter().enumerate() {
                if states.is_some() && self.changes_buffers(i) {
                    state = self.blocks.len() + i as usize;
                }
                let read = lanes[i as usize];
                if read == 0 || read >> 7 != 0 {
                    continue;
                }
                let Some((func, handle, base, start)) = self.field_load(i) else {
                    continue;
                };
                let group = here.entry((func, handle, base)).or_insert(usize::MAX);
                if all.get(*group).is_none_or(|t| t.state != state) {
                    *group = all.len();
                    all.push(Turned {
                        block: b,
                        at,
                        load: i,
                        state,
                        base,
                        dwords: BTreeSet::new(),
                        of: Vec::new(),
                    });
                }
                let t = &mut all[*group];
                t.dwords
                    .extend((0..4).filter(|l| read & (1 << l) != 0).map(|l| start / 4 + l));
                t.of.push((i, start / 4));
            }
        }
        all.retain_mut(Turned::trim);
        if all.is_empty() {
            return false;
        }
        let (int, bit) = (self.int(32), self.int(1));
        let mut now: FxHashMap<(u32, u32), Op> = FxHashMap::default();
        let mut before: Vec<(usize, usize, u32)> = Vec::new();
        for t in &all {
            let [zero, four, eight, down] = [0, 4, 8, !15u32].map(|n| self.i32(n));
            let mut put = |m: &mut Module, ty, op| {
                let id = m.insts.len() as u32;
                m.insts.push(Inst { ty, op });
                before.push((t.block, t.at, id));
                V::Inst(id)
            };
            let start = put(self, int, Op::Bin(Bin::And, t.base, down));
            let [one, two] = [four, eight].map(|size| {
                let part = put(self, int, Op::Bin(Bin::And, t.base, size));
                put(self, bit, Op::Cmp(pred::NE, part, zero))
            });
            let Inst {
                ty,
                op: Op::Call(f, args),
            } = &self.insts[t.load as usize]
            else {
                unreachable!()
            };
            let (ty, f, args) = (*ty, *f, args.clone());
            let TypeDef::Struct(_, lane_tys) = &self.types[ty.0 as usize] else {
                unreachable!()
            };
            let lane_ty = lane_tys[0];
            let rows: BTreeSet<u32> = t.dwords.iter().flat_map(|&k| rows_of(k)).collect();
            let (all_four, sixteen) = (self.i8(15), self.i32(16));
            let mut word: FxHashMap<u32, V> = FxHashMap::default();
            for &r in &rows {
                let mut address = start;
                if r != 0 {
                    let by = self.i32(16 * r);
                    address = put(self, int, Op::Bin(Bin::Add, start, by));
                }
                let ld = put(
                    self,
                    ty,
                    Op::Call(f, vec![args[0], args[1], address, args[3], all_four, sixteen]),
                );
                for lane in 0..4 {
                    word.insert(4 * r + lane, put(self, lane_ty, Op::Extract(ld, lane)));
                }
            }
            let mut near: FxHashMap<u32, V> = FxHashMap::default();
            for &d in &t.dwords {
                let [low, high] = [d, d + 2].map(|d| {
                    if let Some(&v) = near.get(&d) {
                        return v;
                    }
                    let v = put(self, lane_ty, Op::Select(one, word[&(d + 1)], word[&d]));
                    near.insert(d, v);
                    v
                });
                for &(load, first) in &t.of {
                    if (first..first + 4).contains(&d) {
                        now.insert((load, d - first), Op::Select(two, high, low));
                    }
                }
            }
        }
        for inst in &mut self.insts {
            if let Op::Extract(V::Inst(load), lane) = inst.op
                && let Some(op) = now.get(&(load, lane))
            {
                inst.op = op.clone();
            }
        }
        self.put_before(before);
        self.drop_dead();
        true
    }

    /// Inserts each new instruction into its target block right before `at`, keeping creation order.
    fn put_before(&mut self, mut new: Vec<(usize, usize, u32)>) {
        new.sort_unstable_by_key(|&(b, at, id)| std::cmp::Reverse((b, at, id)));
        for (b, at, id) in new {
            self.blocks[b].body.insert(at, id);
        }
    }

    fn field_rows(&self, tree: &Tree, across: bool) -> Vec<(V, u32, Row)> {
        let lanes = self.lanes_read();
        let effects = self.effects();
        let states = self
            .stores_to_buffers()
            .then(|| self.memory_regions(tree, &effects));
        let mut order = Vec::new();
        let mut elements: FxHashMap<(u32, V, V, u32), Vec<Row>> = FxHashMap::default();
        let mut low_cache: FxHashMap<V, u32> = FxHashMap::default();
        for &b in &tree.order {
            let mut state = states.as_ref().map_or(0, |s| s[b]);
            for (at, &i) in self.blocks[b].body.iter().enumerate() {
                if states.is_some() && self.changes_buffers(i) {
                    state = self.blocks.len() + i as usize;
                }
                let mask = lanes[i as usize];
                if mask == 0 || mask >> 7 != 0 {
                    continue;
                }
                let Some((func, handle, base, start)) = self.field_load(i) else {
                    continue;
                };
                let low = *low_cache
                    .entry(base)
                    .or_insert_with(|| self.start_low_bits(base, DEPTH));
                if low < 3 {
                    continue;
                }
                let size = if low == 3 { 8 } else { 16 };
                let (from, to) = (
                    start + 4 * mask.trailing_zeros(),
                    start + 4 * (7 - mask.leading_zeros()),
                );
                for row_idx in from / size..=to / size {
                    let row_off = row_idx * size;
                    let offset = (start as i32 - row_off as i32) / 4;
                    let dwords = (0..4)
                        .filter(|l| mask & (1 << l) != 0)
                        .map(|l| offset + l)
                        .filter(|d| (0..size as i32 / 4).contains(d))
                        .fold(0u8, |m, d| m | (1u8 << d));
                    if dwords == 0 {
                        continue;
                    }
                    let key = (func, handle, base, row_off);
                    let rows = elements.entry(key).or_insert_with(|| {
                        order.push(key);
                        Vec::new()
                    });
                    match rows.iter_mut().find(|r| {
                        r.state == state
                            && (r.block == b || (across && tree.dominates(r.block, b)))
                    }) {
                        Some(r) => {
                            r.dwords |= dwords;
                            r.of.push((i, offset));
                        }
                        None => rows.push(Row {
                            block: b,
                            at,
                            load: i,
                            state,
                            dwords,
                            of: vec![(i, offset)],
                        }),
                    }
                }
            }
        }
        let one = |r: &Row| {
            r.of.len() == 1
                && r.dwords.is_power_of_two()
                && lanes[r.load as usize].is_power_of_two()
        };
        order
            .iter()
            .flat_map(|k| {
                elements
                    .remove(k)
                    .unwrap_or_default()
                    .into_iter()
                    .map(|r| (k.2, k.3, r))
            })
            .filter(|(.., r)| !one(r))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{Attr, Cast, Term};
    use super::*;
    use crate::emit::shader::{CONSTANTS_REACH as REACH, Shader};

    struct NvW32Guard {
        nv: Option<bool>,
        w32: Option<bool>,
    }

    impl NvW32Guard {
        fn set(nv: bool, w32: bool) -> Self {
            Self {
                nv: crate::emit::lower::TEST_HOST_NVIDIA.replace(Some(nv)),
                w32: crate::emit::lower::TEST_HOST_WAVE32.replace(Some(w32)),
            }
        }
    }

    impl Drop for NvW32Guard {
        fn drop(&mut self) {
            crate::emit::lower::TEST_HOST_NVIDIA.set(self.nv);
            crate::emit::lower::TEST_HOST_WAVE32.set(self.w32);
        }
    }

    fn word(s: &mut Shader, row: u32) -> V {
        let (b, h, r) = (s.entry, s.root_cbv_handle(0), s.m.i32(row));
        let ld = s.op(
            b,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            s.t.cbuf_ret,
            59,
            &[h, r],
        );
        s.m.extract(b, ld, 0)
    }

    fn element_of(s: &mut Shader, stride: u32) -> (V, V) {
        let b = s.entry;
        let (slot, index) = (word(s, 0), word(s, 1));
        let stride_v = s.m.i32(stride);
        let base = s.m.bin(b, Bin::Mul, index, stride_v);
        let no = s.m.bool(false);
        let h = s.op(
            b,
            "createHandleFromHeap",
            Attr::ReadNone,
            s.t.handle,
            218,
            &[slot, no, no],
        );
        (s.annotate(b, h, 11, 0), base)
    }

    fn load(s: &mut Shader, b: usize, (handle, base): (V, V), field: u32, width: u32) {
        let k = s.m.i32(field);
        let sum = if field == 0 {
            base
        } else {
            s.m.bin(b, Bin::Add, base, k)
        };
        let r = s.m.i32(REACH as u32);
        let at = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[sum, r]);
        let ret = s.m.named_struct("dx.types.ResRet.i32", vec![s.t.i32; 5]);
        let (none, mask, four) = (
            s.m.undef(s.t.i32),
            s.m.i8(((1 << width) - 1) as u8),
            s.m.i32(4),
        );
        let l = s.op(
            b,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            ret,
            139,
            &[handle, at, none, mask, four],
        );
        for lane in 0..width {
            let w = s.m.extract(b, l, lane);
            let v = s.m.cast(b, Cast::Bitcast, w, s.t.f32);
            let (zero, col) = (s.m.i32(0), s.m.i8(0));
            s.op(
                b,
                "storeOutput.f32",
                Attr::NoUnwind,
                s.t.void,
                5,
                &[zero, zero, col, v],
            );
        }
    }

    fn seen(s: &Shader) -> (Vec<(u64, u32)>, Vec<u64>) {
        let (mut loads, mut shown) = (Vec::new(), Vec::new());
        for &i in s.m.blocks.iter().flat_map(|b| &b.body) {
            if let Some((_, args, _)) = s.m.raw_srv_load(i) {
                let mask = s.m.int_k(args[4]).expect("a mask").1;
                loads.push((s.m.element_and_field(args[2]).1, mask.count_ones()));
            }
            if let Some(args) = s.m.call_args(V::Inst(i), "dx.op.storeOutput.f32") {
                let Some(&Op::Cast(_, w)) = s.m.op_of(args[4]) else {
                    panic!("a cast")
                };
                let Some(&Op::Extract(V::Inst(l), lane)) = s.m.op_of(w) else {
                    panic!("a lane")
                };
                let (_, args, _) = s.m.raw_srv_load(l).expect("of a load");
                shown.push(s.m.element_and_field(args[2]).1 + 4 * u64::from(lane));
            }
        }
        (loads, shown)
    }

    #[test]
    fn skips_non_nvidia_or_wave64() {
        for (nv, w32) in [(false, true), (true, false)] {
            let _g = NvW32Guard::set(nv, w32);
            let mut s = Shader::new(false);
            let e = element_of(&mut s, 48);
            let b = s.entry;
            load(&mut s, b, e, 0, 1);
            load(&mut s, b, e, 4, 1);
            s.m.terminate(b, Term::Ret);
            assert!(s.m.roomy_addresses());
            assert!(!s.m.join_field_rows(true));
            assert!(!s.m.turn_field_rows());
        }
    }

    #[test]
    fn joins_fields_of_one_row_and_keeps_alignment() {
        let _g = NvW32Guard::set(true, true);
        let mut s = Shader::new(false);
        let e = element_of(&mut s, 48);
        let b = s.entry;
        for (field, width) in [(48, 1), (0, 1), (52, 1), (12, 1), (40, 2), (60, 1), (16, 1)] {
            load(&mut s, b, e, field, width);
        }
        s.m.terminate(b, Term::Ret);
        assert!(s.m.roomy_addresses());
        let before = seen(&s).1;
        assert!(s.m.join_field_rows(false));
        assert!(s.m.verify().is_ok());
        let (loads, shown) = seen(&s);
        assert_eq!(shown, before);
        assert_eq!(loads, [(48, 4), (0, 4), (40, 2), (16, 1)]);
    }

    #[test]
    fn respects_branch_dominance_and_stores() {
        let _g = NvW32Guard::set(true, true);
        let mut s = Shader::new(false);
        let e = element_of(&mut s, 48);
        let entry = s.entry;
        let (left, right, end) = (s.m.new_block(), s.m.new_block(), s.m.new_block());
        load(&mut s, entry, e, 16, 1);
        load(&mut s, left, e, 4, 1);
        load(&mut s, left, e, 8, 1);
        load(&mut s, right, e, 12, 1);
        load(&mut s, end, e, 0, 1);
        load(&mut s, end, e, 24, 1);
        let way = word(&mut s, 2);
        let zero = s.m.i32(0);
        let cond = s.m.cmp(entry, pred::SLT, way, zero);
        s.m.terminate(entry, Term::CondBr(cond, left, right));
        s.m.terminate(left, Term::Br(end));
        s.m.terminate(right, Term::Br(end));
        s.m.terminate(end, Term::Ret);
        assert!(s.m.roomy_addresses());
        let mut orig = seen(&s).1;
        assert!(s.m.join_field_rows(false));
        assert!(s.m.verify().is_ok());
        let (loads, mut shown) = seen(&s);
        orig.sort_unstable();
        shown.sort_unstable();
        assert_eq!(shown, orig);
        assert_eq!(loads.len(), 5);
        assert!(s.m.join_field_rows(true));
        assert!(s.m.verify().is_ok());
        let (loads, mut shown) = seen(&s);
        shown.sort_unstable();
        assert_eq!(shown, orig);
        assert_eq!(loads, [(16, 4), (0, 4), (12, 1), (0, 1)]);

        // Store between loads keeps them separate.
        let mut s = Shader::new(false);
        let e = element_of(&mut s, 48);
        let b = s.entry;
        load(&mut s, b, e, 0, 1);
        load(&mut s, b, e, 4, 1);
        let (h, at, none) = (
            s.annotate(b, e.0, 11 | 0x1000, 0),
            s.m.i32(0),
            s.m.undef(s.t.i32),
        );
        let (value, one, four) = (s.m.i32(7), s.m.i8(1), s.m.i32(4));
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[h, at, none, value, none, none, none, one, four],
        );
        load(&mut s, b, e, 8, 1);
        load(&mut s, b, e, 12, 1);
        s.m.terminate(b, Term::Ret);
        assert!(s.m.roomy_addresses());
        assert!(s.m.join_field_rows(true));
        assert!(s.m.verify().is_ok());
        assert_eq!(seen(&s).0, [(0, 2), (8, 2)]);
    }

    fn eval(s: &Shader, v: V, (base, at): (V, u32)) -> u32 {
        let of = |v| eval(s, v, (base, at));
        if v == base {
            return at;
        }
        if let Some((_, k)) = s.m.int_k(v) {
            return k as u32;
        }
        match s.m.op_of(v).expect("an instruction") {
            &Op::Bin(Bin::Add, a, b) => of(a) + of(b),
            &Op::Bin(Bin::And, a, b) => of(a) & of(b),
            &Op::Cmp(pred::NE, a, b) => u32::from(of(a) != of(b)),
            &Op::Select(c, a, b) => of(if of(c) != 0 { a } else { b }),
            &Op::Cast(_, x) => of(x),
            &Op::Extract(V::Inst(l), lane) => {
                let (_, args, _) = s.m.raw_srv_load(l).expect("of a load");
                let (from, mask, align) = (of(args[2]), of(args[4]), of(args[5]));
                assert!(
                    from.is_multiple_of(align) && (mask & (1 << lane)) != 0,
                    "{from} align {align}, mask {mask}"
                );
                from / 4 + lane
            }
            op => panic!("{op:?}"),
        }
    }

    #[test]
    fn turns_unaligned_4b_element_into_16b_rows() {
        let _g = NvW32Guard::set(true, true);
        let mut s = Shader::new(false);
        let e = element_of(&mut s, 100);
        let b = s.entry;
        let fields = [(4, 4), (28, 1), (20, 2), (32, 3), (72, 1), (88, 2)];
        for (field, width) in fields {
            load(&mut s, b, e, field, width);
        }
        s.m.terminate(b, Term::Ret);
        assert!(s.m.roomy_addresses());
        assert!(!s.m.join_field_rows(true));
        let first = *s.m.blocks[b]
            .body
            .iter()
            .find(|&&i| s.m.raw_srv_load(i).is_some())
            .expect("a load");
        let base = s.m.field_load(first).expect("a field").2;
        assert!(s.m.turn_field_rows());
        assert!(s.m.verify().is_ok());
        let load_count = s.m.blocks[b]
            .body
            .iter()
            .filter(|&&i| s.m.raw_srv_load(i).is_some())
            .count();
        assert_eq!(load_count, 4 + 2);
        let shown: Vec<V> = s.m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| Some(s.m.call_args(V::Inst(i), "dx.op.storeOutput.f32")?[4]))
            .collect();
        let asked: Vec<u32> = fields
            .iter()
            .flat_map(|&(field, width)| (0..width).map(move |l| field / 4 + l))
            .collect();
        for at in [1600, 1604, 1608, 1612] {
            let got: Vec<u32> = shown.iter().map(|&v| eval(&s, v, (base, at))).collect();
            assert_eq!(
                got,
                asked.iter().map(|k| at / 4 + k).collect::<Vec<_>>(),
                "from {at}"
            );
        }
        assert!(!s.m.turn_field_rows());
    }

    #[test]
    fn leaves_non_heap_views_alone() {
        let _g = NvW32Guard::set(true, true);
        let mut s = Shader::new(false);
        let (_, base) = element_of(&mut s, 48);
        let b = s.entry;
        let h = s.root_cbv_handle(0);
        load(&mut s, b, (h, base), 0, 1);
        load(&mut s, b, (h, base), 4, 1);
        s.m.terminate(b, Term::Ret);
        s.m.roomy_addresses();
        assert!(!s.m.join_field_rows(true));
        assert!(!s.m.turn_field_rows());
    }
}
