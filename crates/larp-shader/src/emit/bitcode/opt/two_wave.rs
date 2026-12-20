//! S1: Exact 64-thread two-wave entry assignment (`LARP_EXACT_TWO_WAVE`, default ON;
//! set `0`/`off`/`false`/`no` to disable for A/B profiling).
//!
//! Replaces ButterCreme's Wave64-on-Wave32 LDS atomic counter prologue (`Lower::wave_base`,
//! `store lds[slot], 0; barrier; lane = waveGetLaneIndex; add = select(lane == 0, 32, 0);
//! old = atomicrmw add lds[slot], add; base = waveReadLaneFirst(old)`) with a barrier-free,
//! LDS-free two-wave assignment:
//!
//! ```text
//! flat     = dx.op.flattenedThreadIdInGroup.i32(96)
//! has_zero = dx.op.waveAnyTrue(113, flat == 0)
//! base     = select(has_zero, 0, 32)
//! ```
//!
//! Strictly gated on exact 64-thread compute groups (`checked_mul` overflow guard),
//! `host_wave == 32`, `wave_size == Some(32)`, `!is_mesh`, `!lane_pairs`,
//! `title_lds_dwords == 0`, `total_lds_dwords == 1`, and zero other LDS loads/stores,
//! atomics, or `cmpxchg` ops anywhere in the module.
//!
//! Adapted from `L3-vibox` commits `490fdd1f` and `bc500cb3` (`GPL-3.0-or-later`).
//!
//! GPL-3.0 Section 7(b) verbatim upstream notice from `L3-vibox` (`README.md`):
//! > Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).
//! > In accordance with GPL-3.0 Section 7(b), VIBox acknowledges and preserves upstream
//! > and community engineering contributions from: `larpcity/larp`, `freaky-larp`,
//! > `PengVIn`, `ATLAS`, `VIKit`, `VIctory-xmem`, `CNF-Larp-Nvidia-Linux`, `VODKA`,
//! > `DropItLikeItsHot`, `Darner`, `ReVIctory`, `MiniVI`, `Viking`, `Nerr`, `mandy`.

use super::super::Rmw;
use super::{Attr, Inst, Module, Op, OptContext, Term, V, for_each_operand, pred};

const DX_BARRIER: u64 = 80;
const DX_FLATTENED_TID: u32 = 96;
const DX_WAVE_LANE: u64 = 111;
const DX_WAVE_ANY_TRUE: u32 = 113;
const DX_WAVE_READ_FIRST: u64 = 118;

pub(super) fn exact_two_wave_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::env_switch_default_on("LARP_EXACT_TWO_WAVE"))
}

/// Returns `threads[0] * threads[1] * threads[2]`, or `None` on `u32` overflow (`bc500cb3`).
pub(super) fn thread_group_size(threads: [u32; 3]) -> Option<u32> {
    threads
        .iter()
        .try_fold(1u32, |size, &dim| size.checked_mul(dim))
}

fn push_before(m: &mut Module, block: usize, pos: &mut usize, ty: super::Ty, op: Op) -> V {
    let id = m.insts.len() as u32;
    m.insts.push(Inst { ty, op });
    m.blocks[block].body.insert(*pos, id);
    *pos += 1;
    V::Inst(id)
}

impl Module {
    fn tw_dx(&self, v: V, name: &str, code: u64) -> Option<Vec<V>> {
        let V::Inst(i) = v else { return None };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        if self.funcs[*f as usize].name != name {
            return None;
        }
        if args.first().and_then(|&op| self.int_k(op)) != Some((32, code)) {
            return None;
        }
        Some(args[1..].to_vec())
    }

    fn tw_lds_gep(&self, v: V) -> Option<(u32, u64)> {
        let V::Inst(i) = v else { return None };
        let Op::Gep(_, V::Global(g), idx) = &self.insts[i as usize].op else {
            return None;
        };
        if self.globals.get(*g as usize)?.space != 3 {
            return None;
        }
        let slot_v = *idx.last()?;
        let (32, slot) = self.int_k(slot_v)? else {
            return None;
        };
        Some((*g, slot))
    }

    fn tw_entry_block(&self) -> Option<usize> {
        let mut b = 0usize;
        for _ in 0..4 {
            if !self.blocks.get(b)?.body.is_empty() {
                return Some(b);
            }
            match self.blocks[b].term {
                Some(Term::Br(next)) if next != b => b = next,
                _ => return None,
            }
        }
        None
    }

    /// Replaces the exact Wave64-on-Wave32 LDS atomic counter prologue in the entry block
    /// with `select(waveAnyTrue(flattenedThreadIdInGroup() == 0), 0, 32)`.
    pub(super) fn exact_two_wave_entry(&mut self, ctx: &OptContext) -> bool {
        if !ctx.is_compute
            || ctx.is_mesh
            || self.pixel
            || self.lane_pairs
            || ctx.host_wave != 32
            || ctx.wave_size != Some(32)
            || ctx.title_lds_dwords != 0
            || ctx.total_lds_dwords != 1
            || ctx.threads.and_then(thread_group_size) != Some(64)
            || self.blocks.is_empty()
        {
            return false;
        }
        let Some(entry) = self.tw_entry_block() else {
            return false;
        };
        let mut store_id = None;
        let mut barrier_id = None;
        let mut atomic_id = None;
        let mut base_id = None;
        let mut target_lds = None;
        let mut uses = vec![0u32; self.insts.len()];

        for (b, blk) in self.blocks.iter().enumerate() {
            for &id in blk.phis.iter().chain(&blk.body) {
                let op = &self.insts[id as usize].op;
                for_each_operand(op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] = uses[u as usize].saturating_add(1);
                    }
                });
                match op {
                    Op::Store(ptr, val) => {
                        if let Some((g, slot)) = self.tw_lds_gep(*ptr) {
                            if b != entry
                                || store_id.is_some()
                                || self.int_k(*val) != Some((32, 0))
                            {
                                return false;
                            }
                            store_id = Some(id);
                            target_lds = Some((g, slot));
                        } else if matches!(ptr, V::Global(g) if self.globals[*g as usize].space == 3) {
                            return false;
                        }
                    }
                    Op::Load(ptr) => {
                        if self.tw_lds_gep(*ptr).is_some()
                            || matches!(ptr, V::Global(g) if self.globals[*g as usize].space == 3)
                        {
                            return false;
                        }
                    }
                    Op::AtomicRmw(rmw, ptr, add) => {
                        if b != entry || *rmw != Rmw::Add || atomic_id.is_some() {
                            return false;
                        }
                        let Some(lds_pair) = self.tw_lds_gep(*ptr) else {
                            return false;
                        };
                        if target_lds != Some(lds_pair) {
                            return false;
                        }
                        let V::Inst(add_i) = *add else { return false };
                        let Op::Select(first, k32, k0) = self.insts[add_i as usize].op else {
                            return false;
                        };
                        if self.int_k(k32) != Some((32, 32)) || self.int_k(k0) != Some((32, 0)) {
                            return false;
                        }
                        let V::Inst(first_i) = first else {
                            return false;
                        };
                        let Op::Cmp(pred::EQ, c0, c1) = self.insts[first_i as usize].op else {
                            return false;
                        };
                        let lane = if self.int_k(c1) == Some((32, 0)) {
                            c0
                        } else if self.int_k(c0) == Some((32, 0)) {
                            c1
                        } else {
                            return false;
                        };
                        if self.tw_dx(lane, "dx.op.waveGetLaneIndex.i32", DX_WAVE_LANE).is_none()
                            && self.tw_dx(lane, "dx.op.waveGetLaneIndex", DX_WAVE_LANE).is_none()
                        {
                            return false;
                        }
                        atomic_id = Some(id);
                    }
                    Op::CmpXchg(..) => return false,
                    Op::Gep(_, V::Global(g), _) if self.globals[*g as usize].space == 3 => {
                        // Only the matched prologue store/atomic may address this LDS array.
                        // Checked below via `store_id` / `atomic_id` use count.
                    }
                    _ => {}
                }
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                uses[c as usize] = uses[c as usize].saturating_add(1);
            }
        }
        let (Some(sid), Some(aid), Some((g_lds, _))) = (store_id, atomic_id, target_lds) else {
            return false;
        };
        // Ensure no other instruction in the module addresses `g_lds` (e.g., non-constant GEP escaping).
        for &id in self.blocks.iter().flat_map(|blk| &blk.body) {
            if let Op::Gep(_, V::Global(g), _) = self.insts[id as usize].op
                && g == g_lds
            {
                let is_store_ptr =
                    matches!(self.insts[sid as usize].op, Op::Store(V::Inst(p), _) if p == id);
                let is_atomic_ptr = matches!(self.insts[aid as usize].op, Op::AtomicRmw(_, V::Inst(p), _) if p == id);
                if (!is_store_ptr && !is_atomic_ptr) || uses[id as usize] != u32::from(is_store_ptr) + u32::from(is_atomic_ptr) {
                    return false;
                }
            }
        }
        // Locate `barrier(80)` between `store` and `atomic`, and `waveReadLaneFirst(old)` right after `atomic`.
        let body = &self.blocks[entry].body;
        let Some(store_pos) = body.iter().position(|&id| id == sid) else {
            return false;
        };
        let Some(atomic_pos) = body.iter().position(|&id| id == aid) else {
            return false;
        };
        if store_pos >= atomic_pos {
            return false;
        }
        // Ensure no prior barrier or side-effecting call precedes `bid` in `entry`
        // (dropping `bid` must never leave an earlier write unfenced).
        for (pos, &id) in body[..atomic_pos].iter().enumerate() {
            if id == sid {
                continue;
            }
            if self.tw_dx(V::Inst(id), "dx.op.barrier", DX_BARRIER).is_some() {
                if pos <= store_pos || barrier_id.is_some() {
                    return false;
                }
                barrier_id = Some(id);
                continue;
            }
            match &self.insts[id as usize].op {
                Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => return false,
                Op::Call(f, _) if matches!(super::effect(&self.funcs[*f as usize]), super::Effect::Writes) => {
                    return false;
                }
                _ => {}
            }
        }
        let Some(bid) = barrier_id else {
            return false;
        };
        if uses[aid as usize] != 1 {
            return false;
        }
        for &id in &body[atomic_pos + 1..] {
            if let Some(args) = self
                .tw_dx(V::Inst(id), "dx.op.waveReadLaneFirst.i32", DX_WAVE_READ_FIRST)
                .or_else(|| self.tw_dx(V::Inst(id), "dx.op.waveReadLaneFirst", DX_WAVE_READ_FIRST))
                && args.as_slice() == [V::Inst(aid)]
            {
                base_id = Some(id);
                break;
            }
        }
        let Some(base) = base_id else {
            return false;
        };
        let Some(mut base_pos) = self.blocks[entry].body.iter().position(|&id| id == base) else {
            return false;
        };
        let i1t = self.int(1);
        let i32t = self.int(32);
        let tid_ty = self.func_ty(i32t, vec![i32t]);
        self.ptr(tid_ty);
        let V::Func(f_tid) = self.function(
            "dx.op.flattenedThreadIdInGroup.i32",
            tid_ty,
            Some(Attr::ReadNone),
            false,
        ) else {
            return false;
        };
        let any_ty = self.func_ty(i1t, vec![i32t, i1t]);
        self.ptr(any_ty);
        let V::Func(f_any) =
            self.function("dx.op.waveAnyTrue", any_ty, Some(Attr::NoUnwind), false)
        else {
            return false;
        };
        let op_tid = self.i32(DX_FLATTENED_TID);
        let op_any = self.i32(DX_WAVE_ANY_TRUE);
        let zero = self.i32(0);
        let k32 = self.i32(32);
        let flat = push_before(self, entry, &mut base_pos, i32t, Op::Call(f_tid, vec![op_tid]));
        let is_zero = push_before(self, entry, &mut base_pos, i1t, Op::Cmp(pred::EQ, flat, zero));
        let has_zero = push_before(
            self,
            entry,
            &mut base_pos,
            i1t,
            Op::Call(f_any, vec![op_any, is_zero]),
        );
        self.insts[base as usize].op = Op::Select(has_zero, zero, k32);
        self.blocks[entry]
            .body
            .retain(|&id| id != sid && id != bid && id != aid);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_two_wave_prologue(threads: [u32; 3], extra_lds_write: bool) -> (Module, usize, V, V) {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let arr = m.array(1, i32t);
        let lds = m.global("lds", arr, 3);
        let wt = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(wt);
        let writes = m.function("dx.op.bufferStore.i32", wt, Some(Attr::NoUnwind), false);
        let bt = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(bt);
        let barrier = m.function("dx.op.barrier", bt, Some(Attr::NoDuplicate), false);
        let lt = m.func_ty(i32t, vec![i32t]);
        m.ptr(lt);
        let lane_fn = m.function("dx.op.waveGetLaneIndex", lt, Some(Attr::ReadOnly), false);
        let rt = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(rt);
        let rlf_fn = m.function("dx.op.waveReadLaneFirst.i32", rt, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let e = m.new_block();
        let zero = m.i32(0);
        let k32 = m.i32(32);
        let p0 = m.element(e, lds, zero);
        m.store(e, p0, zero);
        let op_bar = m.i32(DX_BARRIER as u32);
        let mode = m.i32(1);
        m.call(e, barrier, vec![op_bar, mode]);
        let op_lane = m.i32(DX_WAVE_LANE as u32);
        let lane = m.call(e, lane_fn, vec![op_lane]);
        let first = m.cmp(e, pred::EQ, lane, zero);
        let add = m.select(e, first, k32, zero);
        let p1 = m.element(e, lds, zero);
        let old = m.atomic(e, Rmw::Add, p1, add);
        let op_rlf = m.i32(DX_WAVE_READ_FIRST as u32);
        let base = m.call(e, rlf_fn, vec![op_rlf, old]);
        if extra_lds_write {
            let p2 = m.element(e, lds, zero);
            m.store(e, p2, base);
        }
        m.call(e, writes, vec![base, lane]);
        m.terminate(e, Term::Ret);
        let _ = threads;
        (m, e, base, lds)
    }

    fn ctx64(threads: [u32; 3], total_lds_dwords: u32) -> OptContext {
        OptContext {
            is_compute: true,
            is_mesh: false,
            pixel_stage: false,
            threads: Some(threads),
            wave_size: Some(32),
            host_wave: 32,
            title_lds_dwords: 0,
            total_lds_dwords,
        }
    }

    #[test]
    fn thread_group_size_rejects_u32_overflow() {
        assert_eq!(thread_group_size([64, 1, 1]), Some(64));
        assert_eq!(thread_group_size([8, 8, 1]), Some(64));
        assert_eq!(thread_group_size([1 << 16, 1 << 16, 1]), None);
    }

    #[test]
    fn exact_two_wave_replaces_lds_atomic_prologue_on_64_thread_group() {
        let (mut m, e, base, _) = build_two_wave_prologue([8, 8, 1], false);
        assert!(m.exact_two_wave_entry(&ctx64([8, 8, 1], 1)));
        let V::Inst(base_id) = base else { unreachable!() };
        assert!(matches!(m.insts[base_id as usize].op, Op::Select(..)));
        assert!(!m.blocks[e].body.iter().any(|&id| matches!(m.insts[id as usize].op, Op::AtomicRmw(..))));
        assert!(!m.blocks[e].body.iter().any(|&id| matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.barrier")));
        assert!(m.blocks[e].body.iter().any(|&id| matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.waveAnyTrue")));
        m.optimise(super::super::DEAD);
        assert!(m.globals.is_empty(), "dead 1-dword LDS counter must drop");
        m.verify().expect("valid SSA after exact_two_wave_entry");
    }

    #[test]
    fn exact_two_wave_rejects_non_64_overflow_and_live_lds() {
        let (mut m128, _, _, _) = build_two_wave_prologue([128, 1, 1], false);
        assert!(!m128.exact_two_wave_entry(&ctx64([128, 1, 1], 1)));

        let (mut m_ovf, _, _, _) = build_two_wave_prologue([1 << 16, 1 << 16, 1], false);
        assert!(!m_ovf.exact_two_wave_entry(&ctx64([1 << 16, 1 << 16, 1], 1)));

        let (mut m_live, _, _, _) = build_two_wave_prologue([64, 1, 1], true);
        assert!(!m_live.exact_two_wave_entry(&ctx64([64, 1, 1], 1)));

        let (mut m_lds, _, _, _) = build_two_wave_prologue([64, 1, 1], false);
        assert!(!m_lds.exact_two_wave_entry(&ctx64([64, 1, 1], 2)));
    }
}
