//! Clean-room Wave32 `exchange_halves` single-barrier trade pass (`WL-S10`).
//!
//! Original first-principles pure-DXIL IR optimization strictly guarded on
//! `host_max_wave() <= 32` (`ctx.host_wave <= 32`):
//!
//! 1. **Intra-block independent half-trade merging:** When a compute block
//!    contains multiple generic cross-half LDS exchange trades
//!    (`store lds[pair + half], v; barrier(9); lo = load lds[pair]; hi = load lds[pair + 1]; [barrier(9)]`)
//!    whose stored values (and pure operand slices) do not depend on earlier
//!    trades' loaded halves and have no intervening side effects, allocates
//!    disjoint per-trade LDS pairs (when slots collide and total LDS stays
//!    `<= 8192` dwords), hoists the stores before the first trade's barrier,
//!    and collapses all trades onto **one** barrier.
//! 2. **CFG-reachability loop-safe trailing 2nd-barrier elimination (`comes_back`):**
//!    Elides a trade's trailing `barrier(9)` whenever exact forward CFG
//!    reachability proves that neither the trade's own block (via any loop
//!    back-edge) nor any downstream reachable block (or later instruction in the
//!    same block) can write/atomic an LDS slot overlapping the trade's slot pair.
//!
//! Strictly a no-op on Wave64 hosts (`host_max_wave() > 32` or `ctx.host_wave > 32`),
//! non-compute stages, and `lane_pairs` modules. Zero new `LARP_*` flags.

use super::super::{Bin, Inst, Module, Op, Term, TypeDef, V, for_each_operand};
use super::{Effect, FxHashMap, FxHashSet, OptContext, successors};

const DX_BARRIER: i64 = 80;
const BARRIER_SYNC_TGSM: i64 = 9; // SYNC (1) | TGSM (8)
const MAX_LDS_DWORDS: u32 = 8192;

#[derive(Clone, Debug)]
struct Trade {
    block: usize,
    store_id: u32,
    store_ptr_id: u32,
    store_val: V,
    bar1_id: u32,
    lo_load_id: u32,
    lo_ptr_id: u32,
    hi_load_id: Option<u32>,
    hi_ptr_id: Option<u32>,
    bar2_id: Option<u32>,
    /// Exact inclusive-exclusive LDS dword interval `[slot_lo, slot_hi)`.
    slot_lo: u32,
    slot_hi: u32,
    /// Expression for the half bit (`0` or `1`).
    half_v: V,
    /// Expression for the console wave index (`None` on 64-thread single-wave groups).
    wave_shift_v: Option<V>,
    waves: u32,
}

impl Module {
    /// Runs both Wave32 `exchange_halves` single-barrier passes (trade merging +
    /// CFG-acyclic trailing-barrier elision). Strictly guarded on Wave32 hosts.
    pub(super) fn optimize_wave32_exchange_trades(&mut self, ctx: &OptContext) -> bool {
        if !ctx.is_compute
            || self.pixel
            || self.lane_pairs
            || ctx.host_wave > 32
            || crate::emit::lower::host_max_wave() > 32
            || self.blocks.is_empty()
        {
            return false;
        }
        let Some(threads) = ctx.threads else {
            return false;
        };
        let Some(group_size) = threads
            .iter()
            .try_fold(1u32, |acc, &d| acc.checked_mul(d))
        else {
            return false;
        };
        if group_size < 64 || !group_size.is_multiple_of(64) {
            return false;
        }
        let waves = group_size / 64;
        if self.et_find_lds_global().is_none() {
            return false;
        }

        let mut changed = false;
        if self.et_merge_independent_trades(waves, group_size) {
            changed = true;
        }
        if self.et_elide_acyclic_trailing_barriers(waves, group_size) {
            changed = true;
        }
        changed
    }

    /// Finds the unique `addrspace(3)` `[N x i32]` LDS global `(global_idx, len_dwords)`.
    fn et_find_lds_global(&self) -> Option<(u32, u32)> {
        let mut found = None;
        for (idx, g) in self.globals.iter().enumerate() {
            if g.space != 3 {
                continue;
            }
            let TypeDef::Array(len, elem) = self.types[g.ty.0 as usize] else {
                return None;
            };
            if self.int_bits(elem) != Some(32) || found.is_some() {
                return None;
            }
            found = Some((idx as u32, len));
        }
        found
    }

    fn et_resize_lds_global(&mut self, gidx: u32, new_dwords: u32) -> bool {
        if new_dwords == 0 || new_dwords > MAX_LDS_DWORDS {
            return false;
        }
        let i32t = self.int(32);
        let new_arr_ty = self.array(new_dwords, i32t);
        let new_ptr_ty = self.ptr_in(new_arr_ty, 3);
        let g = &mut self.globals[gidx as usize];
        g.ty = new_arr_ty;
        g.ptr = new_ptr_ty;
        let target = V::Global(gidx);
        for inst in &mut self.insts {
            if let Op::Gep(ref mut ty, ptr, _) = inst.op
                && *ptr == target
            {
                *ty = new_arr_ty;
            }
        }
        true
    }

    fn et_is_tgsm_sync_barrier(&self, id: u32) -> bool {
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return false;
        };
        if self.funcs[*f as usize].name != "dx.op.barrier" || args.len() < 2 {
            return false;
        }
        self.int_value(args[0]) == Some(DX_BARRIER)
            && self
                .int_value(args[1])
                .is_some_and(|m| (m & BARRIER_SYNC_TGSM) == BARRIER_SYNC_TGSM)
    }

    fn et_lds_gep(&self, ptr: V, lds_gidx: u32) -> Option<(u32, V)> {
        let V::Inst(gid) = ptr else { return None };
        let Op::Gep(_, V::Global(g), idx) = &self.insts[gid as usize].op else {
            return None;
        };
        if *g != lds_gidx {
            return None;
        }
        match idx.as_slice() {
            [zero, slot] if self.int_value(*zero) == Some(0) => Some((gid, *slot)),
            [slot] => Some((gid, *slot)),
            _ => None,
        }
    }

    fn et_is_flat_tid(&self, v: V) -> bool {
        let V::Inst(id) = v else { return false };
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return false;
        };
        let name = self.funcs[*f as usize].name.as_str();
        (name == "dx.op.flattenedThreadIdInGroup.i32"
            && args.first().and_then(|&a| self.int_value(a)) == Some(96))
            || (name == "dx.op.threadIdInGroup.i32"
                && args.first().and_then(|&a| self.int_value(a)) == Some(95)
                && args.get(1).and_then(|&a| self.int_value(a)) == Some(0))
    }

    fn et_is_console_lane(&self, v: V, group_size: u32) -> bool {
        if group_size == 64 && self.et_is_flat_tid(v) {
            return true;
        }
        let V::Inst(id) = v else { return false };
        match self.insts[id as usize].op {
            Op::Bin(Bin::And, a, b) => {
                (self.et_is_flat_tid(a) && self.int_value(b) == Some(63))
                    || (self.et_is_flat_tid(b) && self.int_value(a) == Some(63))
            }
            Op::Bin(Bin::Or, a, b) => {
                // `base | waveGetLaneIndex` where base is 0 or 32 (`lower.rs::console_lane`).
                let is_lane = |x: V| {
                    let V::Inst(i) = x else { return false };
                    matches!(
                        &self.insts[i as usize].op,
                        Op::Call(f, _) if self.funcs[*f as usize].name.starts_with("dx.op.waveGetLaneIndex")
                    )
                };
                is_lane(a) || is_lane(b)
            }
            _ => false,
        }
    }

    /// Recognizes the half-selector bit `0 | 1` (`lshr(console_lane, 5)` or `and(lshr(tid, 5), 1)`).
    fn et_is_half_bit(&self, v: V, group_size: u32) -> bool {
        let V::Inst(id) = v else { return false };
        match self.insts[id as usize].op {
            Op::Bin(Bin::LShr, x, k) if self.int_value(k) == Some(5) => {
                self.et_is_console_lane(x, group_size)
            }
            Op::Bin(Bin::And, a, b) => {
                let check = |x: V, mask: V| {
                    self.int_value(mask) == Some(1)
                        && matches!(
                            self.op_of(x),
                            Some(&Op::Bin(Bin::LShr, t, k))
                                if self.int_value(k) == Some(5) && self.et_is_flat_tid(t)
                        )
                };
                check(a, b) || check(b, a)
            }
            _ => false,
        }
    }

    /// Parses a pair-base index into `(const_base_slot, optional_wave_shift_expr)`.
    /// - Single-console-wave (`waves == 1`): constant `K` -> `(K, None)`.
    /// - Multi-wave (`waves >= 1`): `K + (wave_id << 1)` -> `(K, Some(wave_id << 1))`.
    fn et_parse_pair_base(&self, pair: V, waves: u32) -> Option<(u32, Option<V>)> {
        if let Some(k) = self.int_value(pair).and_then(|v| u32::try_from(v).ok()) {
            return (waves == 1).then_some((k, None));
        }
        let V::Inst(id) = pair else { return None };
        let Op::Bin(Bin::Add, a, b) = self.insts[id as usize].op else {
            return None;
        };
        let is_wave_x2 = |x: V| -> bool {
            let V::Inst(xi) = x else { return false };
            let Op::Bin(Bin::Shl, w, sh) = self.insts[xi as usize].op else {
                return false;
            };
            if self.int_value(sh) != Some(1) {
                return false;
            }
            matches!(
                self.op_of(w),
                Some(&Op::Bin(Bin::LShr, t, k))
                    if self.int_value(k) == Some(6) && self.et_is_flat_tid(t)
            )
        };
        if let Some(k) = self.int_value(a).and_then(|v| u32::try_from(v).ok())
            && is_wave_x2(b)
        {
            Some((k, Some(b)))
        } else if let Some(k) = self.int_value(b).and_then(|v| u32::try_from(v).ok())
            && is_wave_x2(a)
        {
            Some((k, Some(a)))
        } else {
            None
        }
    }

    fn et_is_pair_plus_one(&self, hi_idx: V, pair: V, base: u32, wave_shift: Option<V>) -> bool {
        if wave_shift.is_none() && self.int_value(hi_idx) == Some(i64::from(base + 1)) {
            return true;
        }
        let V::Inst(id) = hi_idx else { return false };
        match self.insts[id as usize].op {
            Op::Bin(Bin::Add, a, b) | Op::Bin(Bin::Or, a, b) => {
                (a == pair && self.int_value(b) == Some(1))
                    || (b == pair && self.int_value(a) == Some(1))
                    || (wave_shift.is_some()
                        && ((self.int_value(a) == Some(i64::from(base + 1))
                            && Some(b) == wave_shift)
                            || (self.int_value(b) == Some(i64::from(base + 1))
                                && Some(a) == wave_shift)))
            }
            _ => false,
        }
    }

    /// Recognizes `store_idx == pair + half_bit` (returning `(pair, half_bit)`).
    fn et_split_store_idx(&self, store_idx: V, group_size: u32) -> Option<(V, V)> {
        let V::Inst(id) = store_idx else { return None };
        let Op::Bin(Bin::Add | Bin::Or, a, b) = self.insts[id as usize].op else {
            return None;
        };
        if self.et_is_half_bit(b, group_size) {
            Some((a, b))
        } else if self.et_is_half_bit(a, group_size) {
            Some((b, a))
        } else {
            None
        }
    }

    fn et_is_side_effecting(&self, id: u32, effects: &[Effect]) -> bool {
        match &self.insts[id as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] != Effect::Pure,
            _ => false,
        }
    }

    /// Scans one basic block for `exchange_halves` trade sequences.
    fn et_find_trades_in_block(
        &self,
        b: usize,
        lds_gidx: u32,
        waves: u32,
        group_size: u32,
        effects: &[Effect],
    ) -> Vec<Trade> {
        let body = &self.blocks[b].body;
        let mut trades = Vec::new();
        let mut pos = 0usize;
        while pos < body.len() {
            let store_id = body[pos];
            let Op::Store(st_ptr, store_val) = self.insts[store_id as usize].op else {
                pos += 1;
                continue;
            };
            let Some((store_ptr_id, store_idx)) = self.et_lds_gep(st_ptr, lds_gidx) else {
                pos += 1;
                continue;
            };
            let Some((pair, half_v)) = self.et_split_store_idx(store_idx, group_size) else {
                pos += 1;
                continue;
            };
            let Some((base, wave_shift_v)) = self.et_parse_pair_base(pair, waves) else {
                pos += 1;
                continue;
            };

            // Find the immediately following barrier(80, 9) with no intervening side effects.
            let mut bar1_pos = None;
            for j in (pos + 1)..body.len() {
                let id = body[j];
                if self.et_is_tgsm_sync_barrier(id) {
                    bar1_pos = Some(j);
                    break;
                }
                if self.et_is_side_effecting(id, effects) || matches!(self.insts[id as usize].op, Op::Load(..)) {
                    break;
                }
            }
            let Some(bar1_pos) = bar1_pos else {
                pos += 1;
                continue;
            };
            let bar1_id = body[bar1_pos];

            // Scan loads immediately after `bar1` before any side effect or next barrier.
            let mut lo_load: Option<(usize, u32, u32)> = None;
            let mut hi_load: Option<(usize, u32, u32)> = None;
            let mut bar2: Option<(usize, u32)> = None;
            for j in (bar1_pos + 1)..body.len() {
                let id = body[j];
                if self.et_is_tgsm_sync_barrier(id) {
                    if lo_load.is_some() {
                        bar2 = Some((j, id));
                    }
                    break;
                }
                if let Op::Load(ld_ptr) = self.insts[id as usize].op
                    && let Some((ptr_id, ld_idx)) = self.et_lds_gep(ld_ptr, lds_gidx)
                {
                    if ld_idx == pair && lo_load.is_none() {
                        lo_load = Some((j, id, ptr_id));
                        continue;
                    }
                    if self.et_is_pair_plus_one(ld_idx, pair, base, wave_shift_v)
                        && hi_load.is_none()
                    {
                        hi_load = Some((j, id, ptr_id));
                        continue;
                    }
                }
                if self.et_is_side_effecting(id, effects) {
                    break;
                }
            }
            let Some((lo_pos, lo_load_id, lo_ptr_id)) = lo_load else {
                pos = bar1_pos + 1;
                continue;
            };
            let slot_hi = base.saturating_add(waves.saturating_mul(2));
            trades.push(Trade {
                block: b,
                store_id,
                store_ptr_id,
                store_val,
                bar1_id,
                lo_load_id,
                lo_ptr_id,
                hi_load_id: hi_load.map(|x| x.1),
                hi_ptr_id: hi_load.map(|x| x.2),
                bar2_id: bar2.map(|x| x.1),
                slot_lo: base,
                slot_hi,
                half_v,
                wave_shift_v,
                waves,
            });
            pos = bar2
                .map(|x| x.0 + 1)
                .unwrap_or_else(|| hi_load.map_or(lo_pos, |x| x.0.max(lo_pos)) + 1);
        }
        trades
    }

    /// Part 1: merges adjacent data-independent intra-block `exchange_halves` trades
    /// onto a single `barrier(80, 9)`, allocating disjoint LDS slots when needed.
    fn et_merge_independent_trades(&mut self, waves: u32, group_size: u32) -> bool {
        let mut any_changed = false;
        let reached = self.reached();
        for b in 0..self.blocks.len() {
            if !reached[b] {
                continue;
            }
            // Fixpoint per block: repeatedly fuse an adjacent pair `(t1, t2)` until none remain.
            loop {
                let Some((lds_gidx, lds_dwords)) = self.et_find_lds_global() else {
                    break;
                };
                let effects = self.effects();
                let trades = self.et_find_trades_in_block(b, lds_gidx, waves, group_size, &effects);
                if trades.len() < 2 {
                    break;
                }
                let mut fused = false;
                for pair_idx in 0..(trades.len() - 1) {
                    let t1 = &trades[pair_idx];
                    let t2 = &trades[pair_idx + 1];
                    if self.et_try_merge_pair(b, lds_gidx, lds_dwords, t1, t2, &effects) {
                        any_changed = true;
                        fused = true;
                        break;
                    }
                }
                if !fused {
                    break;
                }
            }
        }
        any_changed
    }

    fn et_try_merge_pair(
        &mut self,
        b: usize,
        lds_gidx: u32,
        lds_dwords: u32,
        t1: &Trade,
        t2: &Trade,
        effects: &[Effect],
    ) -> bool {
        let body = &self.blocks[b].body;
        let Some(bar1_pos) = body.iter().position(|&id| id == t1.bar1_id) else {
            return false;
        };
        let Some(t2_store_pos) = body.iter().position(|&id| id == t2.store_id) else {
            return false;
        };
        let Some(t2_bar1_pos) = body.iter().position(|&id| id == t2.bar1_id) else {
            return false;
        };
        if !(bar1_pos < t2_store_pos && t2_store_pos < t2_bar1_pos) {
            return false;
        }

        // Reject if any side effect (other than `t1.bar2_id` or `t1`'s own loads) stands
        // between `t1.bar1_id` and `t2.store_id`.
        let mut forbidden: FxHashSet<u32> = FxHashSet::default();
        forbidden.insert(t1.lo_load_id);
        if let Some(hi) = t1.hi_load_id {
            forbidden.insert(hi);
        }
        for &id in &body[(bar1_pos + 1)..t2_store_pos] {
            if Some(id) == t1.bar2_id || id == t1.lo_load_id || Some(id) == t1.hi_load_id {
                continue;
            }
            if self.et_is_tgsm_sync_barrier(id) || self.et_is_side_effecting(id, effects) {
                return false;
            }
            // Any load after `t1.bar1_id` may depend on `t1.bar1_id`; never hoist past it.
            if matches!(self.insts[id as usize].op, Op::Load(..)) {
                forbidden.insert(id);
            }
        }

        // Collect the minimal backward slice of instructions defined in `body[bar1_pos+1..t2_store_pos]`
        // required to compute `t2.store_val` (and `t2.store_ptr_id` if slots don't overlap).
        let mut pos_in_b: FxHashMap<u32, usize> = FxHashMap::default();
        for (p, &id) in body.iter().enumerate() {
            pos_in_b.insert(id, p);
        }
        let overlap = t1.slot_lo < t2.slot_hi && t2.slot_lo < t1.slot_hi;
        let mut hoist_set: FxHashSet<u32> = FxHashSet::default();
        let mut stack = Vec::new();
        if let V::Inst(vid) = t2.store_val {
            stack.push(vid);
        }
        if !overlap {
            stack.push(t2.store_ptr_id);
        } else if let Some(ws) = t2.wave_shift_v
            && let V::Inst(wid) = ws
        {
            stack.push(wid);
        }
        if overlap
            && let V::Inst(hid) = t2.half_v
        {
            stack.push(hid);
        }
        while let Some(cur) = stack.pop() {
            let Some(&p) = pos_in_b.get(&cur) else {
                continue;
            };
            if p <= bar1_pos {
                continue;
            }
            if forbidden.contains(&cur) || self.class(effects, cur) != Effect::Pure {
                return false;
            }
            if hoist_set.insert(cur) {
                for_each_operand(&self.insts[cur as usize].op, |v| {
                    if let V::Inst(u) = v {
                        stack.push(u);
                    }
                });
            }
        }

        // If `t1` and `t2` shared the same LDS slots, allocate a fresh disjoint slot pair for `t2`.
        let mut extra_pre_bar: Vec<u32> = Vec::new();
        let mut extra_post_bar: Vec<u32> = Vec::new();
        if overlap {
            let need = t2.waves.saturating_mul(2);
            let new_base = lds_dwords;
            let new_total = new_base.saturating_add(need);
            if !self.et_resize_lds_global(lds_gidx, new_total) {
                return false;
            }
            let i32t = self.int(32);
            let elem_ptr_ty = self.ptr_in(i32t, 3);
            let arr_ty = self.globals[lds_gidx as usize].ty;
            let lds_global = V::Global(lds_gidx);
            let zero = self.i32(0);
            let base_v = self.i32(new_base);
            let pair_v = if let Some(ws) = t2.wave_shift_v {
                let id = self.push_detached(i32t, Op::Bin(Bin::Add, base_v, ws));
                extra_pre_bar.push(id);
                V::Inst(id)
            } else {
                base_v
            };
            let st_idx = self.push_detached(i32t, Op::Bin(Bin::Add, pair_v, t2.half_v));
            extra_pre_bar.push(st_idx);
            let new_st_ptr = self.push_detached(
                elem_ptr_ty,
                Op::Gep(arr_ty, lds_global, vec![zero, V::Inst(st_idx)]),
            );
            extra_pre_bar.push(new_st_ptr);
            self.insts[t2.store_id as usize].op = Op::Store(V::Inst(new_st_ptr), t2.store_val);

            let new_lo_ptr = self.push_detached(
                elem_ptr_ty,
                Op::Gep(arr_ty, lds_global, vec![zero, pair_v]),
            );
            extra_post_bar.push(new_lo_ptr);
            self.insts[t2.lo_load_id as usize].op = Op::Load(V::Inst(new_lo_ptr));

            if let Some(hi_ld) = t2.hi_load_id {
                let hi_idx = if let Some(ws) = t2.wave_shift_v {
                    let b1 = self.i32(new_base + 1);
                    let id = self.push_detached(i32t, Op::Bin(Bin::Add, b1, ws));
                    extra_post_bar.push(id);
                    V::Inst(id)
                } else {
                    self.i32(new_base + 1)
                };
                let new_hi_ptr = self.push_detached(
                    elem_ptr_ty,
                    Op::Gep(arr_ty, lds_global, vec![zero, hi_idx]),
                );
                extra_post_bar.push(new_hi_ptr);
                self.insts[hi_ld as usize].op = Op::Load(V::Inst(new_hi_ptr));
            }
        }

        // Rebuild block body:
        // - Hoist `hoist_set` (in original relative order), `extra_pre_bar`, and `t2.store_id`
        //   immediately before `t1.bar1_id`.
        // - Drop `t1.bar2_id` and `t2.bar1_id`.
        // - Place `extra_post_bar` immediately before `t2.lo_load_id` (after `t1.bar1_id`).
        let old = std::mem::take(&mut self.blocks[b].body);
        let mut hoisted: Vec<u32> = old
            .iter()
            .copied()
            .filter(|id| hoist_set.contains(id))
            .collect();
        hoisted.extend(extra_pre_bar);
        hoisted.push(t2.store_id);

        let mut next = Vec::with_capacity(old.len() + extra_post_bar.len());
        for id in old {
            if hoist_set.contains(&id)
                || id == t2.store_id
                || Some(id) == t1.bar2_id
                || id == t2.bar1_id
            {
                continue;
            }
            if id == t1.bar1_id {
                next.extend_from_slice(&hoisted);
            }
            if id == t2.lo_load_id && !extra_post_bar.is_empty() {
                next.extend_from_slice(&extra_post_bar);
            }
            next.push(id);
        }
        self.blocks[b].body = next;
        true
    }

    /// Computes conservative LDS write intervals per block (`None` = unknown / overlaps all).
    fn et_block_lds_writes(
        &self,
        lds_gidx: u32,
        waves: u32,
        group_size: u32,
    ) -> Vec<Vec<Option<(u32, u32)>>> {
        let mut out = vec![Vec::new(); self.blocks.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &id in &blk.body {
                if let Some(span) = self.et_lds_write_span(id, lds_gidx, waves, group_size) {
                    out[b].push(span);
                }
            }
        }
        out
    }

    /// Returns `Some(Some((lo, hi)))` for an exact LDS write/atomic range, `Some(None)` for an
    /// unknown-index LDS write/atomic, or `None` if `id` does not write LDS.
    fn et_lds_write_span(
        &self,
        id: u32,
        lds_gidx: u32,
        waves: u32,
        group_size: u32,
    ) -> Option<Option<(u32, u32)>> {
        let ptr = match self.insts[id as usize].op {
            Op::Store(p, _) | Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, ..) => p,
            _ => return None,
        };
        if !matches!(self.types[self.type_of(ptr).0 as usize], TypeDef::Ptr(_, 3)) {
            return None;
        }
        let Some((_, idx)) = self.et_lds_gep(ptr, lds_gidx) else {
            return Some(None);
        };
        if let Some(k) = self.int_value(idx).and_then(|v| u32::try_from(v).ok()) {
            return Some(Some((k, k.saturating_add(1))));
        }
        if let Some((pair, _)) = self.et_split_store_idx(idx, group_size)
            && let Some((base, _)) = self.et_parse_pair_base(pair, waves)
        {
            return Some(Some((base, base.saturating_add(waves.saturating_mul(2)))));
        }
        Some(None)
    }

    /// Part 2: CFG-reachability (`comes_back`) loop-safe trailing 2nd-barrier elimination.
    /// Drops a trade's trailing `bar2_id` iff no later instruction in the same block AND no
    /// block reachable via >= 1 CFG edges (including `b` itself via any loop cycle!) can write
    /// or atomic an LDS slot overlapping `[trade.slot_lo, trade.slot_hi)`.
    fn et_elide_acyclic_trailing_barriers(&mut self, waves: u32, group_size: u32) -> bool {
        let Some((lds_gidx, _)) = self.et_find_lds_global() else {
            return false;
        };
        let nb = self.blocks.len();
        let reached = self.reached();
        let effects = self.effects();
        let block_writes = self.et_block_lds_writes(lds_gidx, waves, group_size);

        // Compute forward CFG reachability (`>= 1` edge) per block.
        let reachable_after = |start: usize| -> Vec<bool> {
            let mut seen = vec![false; nb];
            let mut stack: Vec<usize> = successors(self.blocks[start].term).to_vec();
            while let Some(cur) = stack.pop() {
                if cur >= nb || seen[cur] {
                    continue;
                }
                seen[cur] = true;
                stack.extend(successors(self.blocks[cur].term).iter().copied());
            }
            seen
        };

        let overlaps = |span: Option<(u32, u32)>, lo: u32, hi: u32| -> bool {
            match span {
                None => true,
                Some((a, b)) => a < hi && lo < b,
            }
        };

        let mut drop_bars: FxHashSet<u32> = FxHashSet::default();
        for b in 0..nb {
            if !reached[b] {
                continue;
            }
            let trades = self.et_find_trades_in_block(b, lds_gidx, waves, group_size, &effects);
            if trades.is_empty() {
                continue;
            }
            // Group trades sharing the same `bar2_id` (e.g. merged trades) so we check ALL
            // of their slot intervals before eliding their shared trailing barrier.
            let after = reachable_after(b);
            let comes_back = after[b];
            if comes_back {
                // Block lies on a CFG cycle: next iteration can overwrite the trade's slots!
                continue;
            }
            let mut by_bar2: FxHashMap<u32, (usize, Vec<(u32, u32)>)> = FxHashMap::default();
            for t in &trades {
                if let Some(b2) = t.bar2_id
                    && let Some(b1_pos) = self.blocks[b].body.iter().position(|&id| id == t.bar1_id)
                {
                    let entry = by_bar2
                        .entry(b2)
                        .or_insert_with(|| (b1_pos, Vec::new()));
                    entry.0 = entry.0.min(b1_pos);
                    entry.1.push((t.slot_lo, t.slot_hi));
                }
            }
            for (bar2_id, (earliest_bar1_pos, mut slots)) in by_bar2 {
                let Some(bar2_pos) = self.blocks[b].body.iter().position(|&id| id == bar2_id) else {
                    continue;
                };
                // Also account for any sibling LDS load hoisted onto the same barrier pair
                // (e.g. merged trades whose slots differ from the first trade matched above).
                for &id in &self.blocks[b].body[(earliest_bar1_pos + 1)..bar2_pos] {
                    if let Op::Load(p) = self.insts[id as usize].op
                        && matches!(self.types[self.type_of(p).0 as usize], TypeDef::Ptr(_, 3))
                    {
                        match self.et_lds_gep(p, lds_gidx) {
                            Some((_, idx)) => {
                                if let Some(k) =
                                    self.int_value(idx).and_then(|v| u32::try_from(v).ok())
                                {
                                    slots.push((k, k.saturating_add(1)));
                                } else if let Some((pair, _)) =
                                    self.et_split_store_idx(idx, group_size)
                                    && let Some((base, _)) = self.et_parse_pair_base(pair, waves)
                                {
                                    slots.push((base, base.saturating_add(waves.saturating_mul(2))));
                                } else if let Some((base, _)) = self.et_parse_pair_base(idx, waves) {
                                    slots.push((base, base.saturating_add(waves.saturating_mul(2))));
                                } else {
                                    slots.clear();
                                    slots.push((0, u32::MAX));
                                    break;
                                }
                            }
                            None => {
                                slots.clear();
                                slots.push((0, u32::MAX));
                                break;
                            }
                        }
                    }
                }
                // Check later instructions in the same block `b`.
                let same_blk_conflict = self.blocks[b].body[(bar2_pos + 1)..].iter().any(|&id| {
                    self.et_lds_write_span(id, lds_gidx, waves, group_size)
                        .is_some_and(|sp| slots.iter().any(|&(lo, hi)| overlaps(sp, lo, hi)))
                });
                if same_blk_conflict {
                    continue;
                }
                // Check every block reachable via `>= 1` CFG edges from `b`.
                let downstream_conflict = (0..nb).any(|r| {
                    after[r]
                        && block_writes[r]
                            .iter()
                            .any(|&sp| slots.iter().any(|&(lo, hi)| overlaps(sp, lo, hi)))
                });
                if !downstream_conflict {
                    drop_bars.insert(bar2_id);
                }
            }
        }
        if drop_bars.is_empty() {
            return false;
        }
        for blk in &mut self.blocks {
            blk.body.retain(|id| !drop_bars.contains(id));
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::Attr;
    use crate::emit::bitcode::opt::OptContext;
    use crate::emit::shader::Shader;

    struct WaveGuard(Option<bool>);
    impl WaveGuard {
        fn wave32(yes: bool) -> Self {
            Self(crate::emit::lower::TEST_HOST_WAVE32.replace(Some(yes)))
        }
    }
    impl Drop for WaveGuard {
        fn drop(&mut self) {
            crate::emit::lower::TEST_HOST_WAVE32.set(self.0);
        }
    }

    fn ctx_64(host_wave: u32) -> OptContext {
        OptContext {
            is_compute: true,
            is_mesh: false,
            pixel_stage: false,
            threads: Some([64, 1, 1]),
            wave_size: Some(32),
            host_wave,
            title_lds_dwords: 0,
            total_lds_dwords: 2,
        }
    }

    fn emit_trade(s: &mut Shader, b: usize, flat_tid: V, slot: u32, mine: V, trailing: bool) -> (V, V) {
        let lds = s.lds();
        let five = s.m.i32(5);
        let half = s.m.bin(b, Bin::LShr, flat_tid, five);
        let pair = s.m.i32(slot);
        let st_idx = s.m.bin(b, Bin::Add, pair, half);
        let st_ptr = s.m.element(b, lds, st_idx);
        s.m.store(b, st_ptr, mine);
        let mode = s.m.i32(9);
        let voidt = s.t.void;
        s.op(b, "barrier", Attr::NoDuplicate, voidt, 80, &[mode]);
        let hi_idx = s.m.i32(slot + 1);
        let p0 = s.m.element(b, lds, pair);
        let p1 = s.m.element(b, lds, hi_idx);
        let lo = s.m.load(b, p0);
        let hi = s.m.load(b, p1);
        if trailing {
            s.op(b, "barrier", Attr::NoDuplicate, voidt, 80, &[mode]);
        }
        (lo, hi)
    }

    fn count_barriers(m: &Module) -> usize {
        m.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&id| m.et_is_tgsm_sync_barrier(id))
            .count()
    }

    #[test]
    fn merges_independent_trades_and_elides_acyclic_trailing_barriers_on_wave32() {
        let _w = WaveGuard::wave32(true);
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        s.lds_dwords = 2;
        let b = s.entry;
        let i32t = s.t.i32;
        let tid = s.op(b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
        let k1 = s.m.i32(1);
        let k2 = s.m.i32(2);
        let v1 = s.m.bin(b, Bin::Add, tid, k1);
        let (lo1, hi1) = emit_trade(&mut s, b, tid, 0, v1, true);
        let v2 = s.m.bin(b, Bin::Add, tid, k2);
        let (lo2, hi2) = emit_trade(&mut s, b, tid, 0, v2, true);
        let s1 = s.m.bin(b, Bin::Add, lo1, hi1);
        let s2 = s.m.bin(b, Bin::Add, lo2, hi2);
        let sum = s.m.bin(b, Bin::Add, s1, s2);
        let uav = s.root_uav_handle(0);
        let (zero, undef, mask, align, voidt) = (
            s.m.i32(0),
            s.m.undef(i32t),
            s.m.i8(1),
            s.m.i32(4),
            s.t.void,
        );
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            voidt,
            140,
            &[uav, zero, undef, sum, sum, sum, sum, mask, align],
        );
        s.m.terminate(b, Term::Ret);

        assert_eq!(count_barriers(&s.m), 4);
        assert!(s.m.optimize_wave32_exchange_trades(&ctx_64(32)));
        assert!(s.m.verify().is_ok());
        assert_eq!(
            count_barriers(&s.m),
            1,
            "two independent trades with acyclic exit must collapse from 4 barriers to 1"
        );
    }

    #[test]
    fn keeps_trailing_barrier_inside_loop_and_skips_wave64() {
        // Loop cycle (`comes_back == true`) MUST retain the trailing barrier!
        {
            let _w = WaveGuard::wave32(true);
            let mut s = Shader::new(false);
            s.threads = Some([64, 1, 1]);
            s.lds_dwords = 2;
            let entry = s.entry;
            let loop_b = s.m.new_block();
            let exit = s.m.new_block();
            let i32t = s.t.i32;
            let tid = s.op(entry, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
            s.m.terminate(entry, Term::Br(loop_b));
            let (lo, hi) = emit_trade(&mut s, loop_b, tid, 0, tid, true);
            let sum = s.m.bin(loop_b, Bin::Add, lo, hi);
            let zero = s.m.i32(0);
            let cond = s.m.cmp(loop_b, super::super::super::pred::NE, sum, zero);
            s.m.terminate(loop_b, Term::CondBr(cond, loop_b, exit));
            s.m.terminate(exit, Term::Ret);

            assert_eq!(count_barriers(&s.m), 2);
            assert!(!s.m.optimize_wave32_exchange_trades(&ctx_64(32)));
            assert_eq!(count_barriers(&s.m), 2, "loop back-edge must keep trailing barrier");
        }

        // Wave64 host MUST skip completely!
        {
            let _w = WaveGuard::wave32(false);
            let mut s = Shader::new(false);
            s.threads = Some([64, 1, 1]);
            s.lds_dwords = 2;
            let b = s.entry;
            let i32t = s.t.i32;
            let tid = s.op(b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
            let _ = emit_trade(&mut s, b, tid, 0, tid, true);
            s.m.terminate(b, Term::Ret);

            assert!(!s.m.optimize_wave32_exchange_trades(&ctx_64(32)));
            assert!(!s.m.optimize_wave32_exchange_trades(&ctx_64(64)));
            assert_eq!(count_barriers(&s.m), 2);
        }
    }

    #[test]
    fn dependent_trades_are_not_merged() {
        let _w = WaveGuard::wave32(true);
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        s.lds_dwords = 2;
        let b = s.entry;
        let i32t = s.t.i32;
        let tid = s.op(b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
        let (lo1, _) = emit_trade(&mut s, b, tid, 0, tid, true);
        let dep = s.m.bin(b, Bin::Add, lo1, tid);
        let (lo2, _) = emit_trade(&mut s, b, tid, 0, dep, true);
        let uav = s.root_uav_handle(0);
        let (zero, undef, mask, align, voidt) = (
            s.m.i32(0),
            s.m.undef(i32t),
            s.m.i8(1),
            s.m.i32(4),
            s.t.void,
        );
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            voidt,
            140,
            &[uav, zero, undef, lo2, lo2, lo2, lo2, mask, align],
        );
        s.m.terminate(b, Term::Ret);

        // Trade 2 depends on Trade 1's load -> cannot merge, so Trade 1's trailing barrier stays
        // (same slot 0 reused by Trade 2), while Trade 2's trailing barrier is safely elided!
        assert!(s.m.optimize_wave32_exchange_trades(&ctx_64(32)));
        assert!(s.m.verify().is_ok());
        assert_eq!(count_barriers(&s.m), 3);
    }

    #[test]
    fn merged_trade_keeps_trailing_barrier_when_downstream_writes_second_slot() {
        let _w = WaveGuard::wave32(true);
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        s.lds_dwords = 2;
        let b = s.entry;
        let next = s.m.new_block();
        let i32t = s.t.i32;
        let tid = s.op(b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
        let k1 = s.m.i32(1);
        let k2 = s.m.i32(2);
        let v1 = s.m.bin(b, Bin::Add, tid, k1);
        let (lo1, hi1) = emit_trade(&mut s, b, tid, 0, v1, true);
        let v2 = s.m.bin(b, Bin::Add, tid, k2);
        let (lo2, hi2) = emit_trade(&mut s, b, tid, 0, v2, true);
        let sum = s.m.bin(b, Bin::Add, lo1, hi1);
        let sum = s.m.bin(b, Bin::Add, sum, lo2);
        let sum = s.m.bin(b, Bin::Add, sum, hi2);
        s.m.terminate(b, Term::Br(next));

        // Downstream block writes slot 2 (allocated for the merged 2nd trade), NOT slot 0!
        let lds = s.lds();
        let slot2 = s.m.i32(2);
        let p2 = s.m.element(next, lds, slot2);
        s.m.store(next, p2, sum);
        s.m.terminate(next, Term::Ret);

        assert_eq!(count_barriers(&s.m), 4);
        assert!(s.m.optimize_wave32_exchange_trades(&ctx_64(32)));
        assert!(s.m.verify().is_ok());
        assert_eq!(
            count_barriers(&s.m),
            2,
            "merged trade must keep shared trailing barrier when downstream overwrites slot 2"
        );
    }
}
