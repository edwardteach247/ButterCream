//! Recover structured fast-skip branches around expensive private lighting,
//! shadow, and material dependency cones feeding one or more `Select` ops.
//!
//! Adapted from `01-vodka` (`opt/guarded.rs`, originally `@frizzynero` /
//! `nerofrizzy/Whiskey v0.1.1`) onto ButterCreme's cycle-aware
//! [`super::super::uniform_analysis::UniformAnalysis`].
//!
//! Env toggles (default OFF for clean A/B against `ScalarPressure` + `ngfx`):
//! - `LARP_LIGHTING_GATES`: explicit `0`/`off`/`false`/`no` disables all gating;
//!   `1`/`on`/`true`/`yes` enables static-uniform gating; unset follows
//!   `LARP_WAVE_FAST_SKIP`.
//! - `LARP_WAVE_FAST_SKIP=1`: opt-in dynamic `dx.op.waveAnyTrue(113, pred)` fast-skip
//!   on spatially coherent per-lane predicates in non-pixel stages (preserves exact
//!   per-lane `Select(cond, t, f)` inside the taken arm for mixed waves).
//! - `LARP_LOOP_LIGHTING_GATES`: default ON (set `0`/`off`/`false`/`no` to disable
//!   natural-loop interior gating while keeping outer-block gating active).
//! - `LARP_PIXEL_WAVE_SKIP=1`: permits static-uniform gating inside pixel stages;
//!   dynamic `waveAnyTrue` stays strictly forbidden in pixel stages because it
//!   excludes helper lanes and could corrupt screen-space derivatives/quad ops.

use super::super::uniform_analysis::{Level, Scope};
use super::pressure::natural_loops;
use super::{
    Attr, Bin, Effect, FxHashMap, Inst, Module, Op, OptContext, Term, TypeDef, V,
    for_each_operand, successors,
};

const UNIFORM_MIN_COST: u32 = 16;
const UNIFORM_MIN_PURE_INSTS: usize = 10;
const WAVE_SKIP_MIN_COST: u32 = 24;
const WAVE_SKIP_MIN_PURE_INSTS: usize = 18;
const MAX_GROUP_SELECTS: usize = 16;
const MAX_SCAN_BACK: usize = 192;
const MAX_GATES_PER_SHADER: usize = 16;
const MAX_BLOCKS_FOR_GATING: usize = 2048;

struct Gate {
    condition: V,
    take_true: bool,
    dynamic_uniform: bool,
    start: usize,
    end: usize,
    moved: Vec<u32>,
}

#[derive(Clone, Copy)]
struct ConeStats {
    cost: u32,
    tex_ops: u32,
    mem_ops: u32,
    insts: usize,
}

pub(crate) fn lighting_gates_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        match std::env::var("LARP_LIGHTING_GATES")
            .ok()
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("0" | "off" | "false" | "no") => false,
            Some("1" | "on" | "true" | "yes") => true,
            _ => wave_fast_skip_enabled(),
        }
    })
}

pub(crate) fn wave_fast_skip_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::env_switch_opt_in("LARP_WAVE_FAST_SKIP"))
}

pub(crate) fn loop_lighting_gates_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::env_switch_default_on("LARP_LOOP_LIGHTING_GATES"))
}

pub(crate) fn pixel_wave_skip_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::env_switch_opt_in("LARP_PIXEL_WAVE_SKIP"))
}

impl Module {
    pub(crate) fn guard_material_work(&mut self, ctx: &OptContext) -> bool {
        if !lighting_gates_enabled()
            || self.blocks.is_empty()
            || self.blocks.len() > MAX_BLOCKS_FOR_GATING
        {
            return false;
        }
        if self.pixel && !pixel_wave_skip_enabled() {
            return false;
        }
        // `dx.op.waveAnyTrue` excludes pixel helper lanes, which can corrupt
        // downstream screen-space derivatives or quad ops; disallow dynamic
        // wave skipping in pixel stages unconditionally.
        let allow_wave_skip = wave_fast_skip_enabled() && !self.pixel;
        let allow_loops = loop_lighting_gates_enabled();
        self.guard_material_work_with(ctx, true, allow_wave_skip, allow_loops)
    }

    pub(crate) fn guard_material_work_with(
        &mut self,
        ctx: &OptContext,
        allow_uniform: bool,
        allow_wave_skip: bool,
        allow_loops: bool,
    ) -> bool {
        let allow_wave_skip = allow_wave_skip && !self.pixel;
        if (!allow_uniform && !allow_wave_skip)
            || self.blocks.is_empty()
            || self.blocks.len() > MAX_BLOCKS_FOR_GATING
        {
            return false;
        }
        let uniform = self.uniform_analysis(Scope::of_context(ctx));
        let loops = if allow_loops {
            Vec::new()
        } else {
            natural_loops(&self.dominator_tree())
        };
        let effects = self.effects();
        let mut uses = vec![0usize; self.insts.len()];
        for block in &self.blocks {
            for &id in block.phis.iter().chain(&block.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(i) = v {
                        uses[i as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(i), ..)) = block.term {
                uses[i as usize] += 1;
            }
        }
        let wave_matches_host =
            ctx.wave_size == Some(ctx.host_wave) && ctx.host_wave >= 32 && !self.pixel;
        let mut remaining = MAX_GATES_PER_SHADER;
        let orig_blocks = self.blocks.len();
        let mut changed = false;
        for b in 0..orig_blocks {
            if remaining == 0 {
                break;
            }
            if (!allow_loops && loops.iter().any(|body| body[b])) || self.blocks[b].term.is_none() {
                continue;
            }
            let body = &self.blocks[b].body;
            let mut best: Option<(u32, Gate)> = None;
            let mut start = 0;
            while start < body.len() {
                let Op::Select(cond @ V::Inst(_), _, _) = self.insts[body[start] as usize].op else {
                    start += 1;
                    continue;
                };
                let mut end = start + 1;
                while end < body.len()
                    && end - start < MAX_GROUP_SELECTS
                    && matches!(self.insts[body[end] as usize].op, Op::Select(c, ..) if c == cond)
                {
                    end += 1;
                }
                let types_ok = body[start..end].iter().all(|&id| {
                    matches!(
                        self.types[self.insts[id as usize].ty.0 as usize],
                        TypeDef::Int(32) | TypeDef::Int(1) | TypeDef::Float
                    )
                });
                if types_ok {
                    let lvl = uniform.at(cond, b);
                    let is_uniform = allow_uniform
                        && (lvl == Level::Group || (wave_matches_host && lvl <= Level::Wave));
                    if is_uniform || allow_wave_skip {
                        let dynamic_uniform = !is_uniform;
                        for take_true in [true, false] {
                            if let Some((moved, stats)) = self.private_material_arm(
                                body,
                                start,
                                end,
                                take_true,
                                dynamic_uniform,
                                &uses,
                                &effects,
                            ) && best.as_ref().is_none_or(|(c, _)| stats.cost > *c)
                            {
                                best = Some((
                                    stats.cost,
                                    Gate {
                                        condition: cond,
                                        take_true,
                                        dynamic_uniform,
                                        start,
                                        end,
                                        moved,
                                    },
                                ));
                            }
                        }
                    }
                }
                start = end;
            }
            if let Some((_, gate)) = best {
                self.split_material_arm(b, gate);
                remaining -= 1;
                changed = true;
            }
        }
        changed
    }

    /// Returns `(cost, is_tex, is_mem)` if `id` is a side-effect-free,
    /// derivative-free, wave-independent operation safe to move into a
    /// guarded branch arm.
    fn safe_speculative_op(&self, id: u32, effects: &[Effect]) -> Option<(u32, bool, bool)> {
        if matches!(self.class(effects, id), Effect::Writes | Effect::Lanes) {
            return None;
        }
        match &self.insts[id as usize].op {
            Op::Bin(Bin::SDiv | Bin::UDiv | Bin::URem, ..) => Some((2, false, false)),
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Extract(..) | Op::Select(..) => {
                Some((1, false, false))
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                if name.starts_with("dx.op.textureLoad.")
                    || name.starts_with("dx.op.sampleLevel.")
                    || name.starts_with("dx.op.sampleCmpLevelZero.")
                    || name.starts_with("dx.op.textureGather.")
                    || name.starts_with("dx.op.textureGatherCmp.")
                {
                    return Some((10, true, true));
                }
                if name.starts_with("dx.op.rawBufferLoad.") || name.starts_with("dx.op.bufferLoad.")
                {
                    return Some((4, false, true));
                }
                if name.starts_with("dx.op.cbufferLoadLegacy.")
                    || name.starts_with("dx.op.cbufferLoad.")
                {
                    return Some((2, false, true));
                }
                if matches!(
                    name,
                    "dx.op.createHandleFromBinding"
                        | "dx.op.createHandleFromHeap"
                        | "dx.op.annotateHandle"
                        | "dx.op.getDimensions"
                ) {
                    return Some((1, false, false));
                }
                if matches!(
                    name,
                    "dx.op.dot2.f32"
                        | "dx.op.dot3.f32"
                        | "dx.op.dot4.f32"
                        | "dx.op.tertiary.f32"
                ) {
                    return Some((2, false, false));
                }
                if name == "dx.op.unary.f32" {
                    let code = args.first().and_then(|&v| self.int_k(v)).map(|(_, k)| k);
                    // DXIL unary.f32 opcodes 83..=86 are screen-space derivatives
                    // (DerivCoarseX/Y, DerivFineX/Y); never hoist across control flow.
                    if matches!(code, Some(83..=86)) {
                        return None;
                    }
                    let cost = if matches!(code, Some(12..=25)) { 2 } else { 1 };
                    return Some((cost, false, false));
                }
                if matches!(
                    name,
                    "dx.op.binary.f32"
                        | "dx.op.unary.i32"
                        | "dx.op.binary.i32"
                        | "dx.op.tertiary.i32"
                        | "dx.op.unaryBits.i32"
                        | "dx.op.isSpecialFloat.f32"
                        | "dx.op.legacyF16ToF32"
                        | "dx.op.legacyF32ToF16"
                        | "dx.op.makeDouble"
                        | "dx.op.splitDouble"
                ) {
                    return Some((1, false, false));
                }
                None
            }
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn private_material_arm(
        &self,
        body: &[u32],
        start: usize,
        end: usize,
        take_true: bool,
        dynamic_uniform: bool,
        uses: &[usize],
        effects: &[Effect],
    ) -> Option<(Vec<u32>, ConeStats)> {
        let mut needed: FxHashMap<u32, usize> = FxHashMap::default();
        for &id in &body[start..end] {
            let Op::Select(_, t, f) = self.insts[id as usize].op else {
                return None;
            };
            // All results become parallel PHIs at the join; a later select in this
            // group cannot consume an earlier result in the same group.
            if [t, f]
                .iter()
                .any(|v| matches!(v, V::Inst(i) if body[start..end].contains(i)))
            {
                return None;
            }
            let chosen = if take_true { t } else { f };
            if let V::Inst(src) = chosen {
                *needed.entry(src).or_default() += 1;
            }
        }
        if needed.is_empty() {
            return None;
        }
        let mut moved = Vec::new();
        let mut cost = 0u32;
        let mut tex_ops = 0u32;
        let mut mem_ops = 0u32;
        for &id in body[..start].iter().rev().take(MAX_SCAN_BACK) {
            let Some((op_cost, is_tex, is_mem)) = self.safe_speculative_op(id, effects) else {
                // Hard fence: never move across stores, barriers, wave ops, derivatives, or unknown calls.
                break;
            };
            if needed.get(&id) != Some(&uses[id as usize]) {
                continue;
            }
            moved.push(id);
            cost = cost.saturating_add(op_cost);
            tex_ops += u32::from(is_tex);
            mem_ops += u32::from(is_mem);
            for_each_operand(&self.insts[id as usize].op, |v| {
                if let V::Inst(src) = v {
                    *needed.entry(src).or_default() += 1;
                }
            });
        }
        let stats = ConeStats {
            cost,
            tex_ops,
            mem_ops,
            insts: moved.len(),
        };
        let worthwhile = if dynamic_uniform {
            stats.cost >= WAVE_SKIP_MIN_COST
                && (stats.tex_ops >= 1
                    || stats.mem_ops >= 3
                    || stats.insts >= WAVE_SKIP_MIN_PURE_INSTS)
        } else {
            stats.cost >= UNIFORM_MIN_COST
                && (stats.mem_ops >= 1 || stats.insts >= UNIFORM_MIN_PURE_INSTS)
        };
        if !worthwhile {
            return None;
        }
        moved.reverse();
        Some((moved, stats))
    }

    fn split_material_arm(&mut self, b: usize, gate: Gate) {
        let arm = self.new_block();
        let join = self.new_block();
        let mut body = std::mem::take(&mut self.blocks[b].body);
        self.blocks[join].body = body.split_off(gate.end);
        let selects = body.split_off(gate.start);
        let mut moving = gate.moved.iter().copied().peekable();
        body.retain(|id| moving.next_if_eq(id).is_none());
        self.blocks[b].body = body;
        self.blocks[arm].body = gate.moved;

        // Retarget outgoing edges of `b` (including self-loops `b -> b`) so PHIs
        // in successors receive incoming edges from `join`.
        let term = self.blocks[b].term.take();
        for &succ in successors(term).iter() {
            for &phi in &self.blocks[succ].phis {
                if let Op::Phi(ref mut incoming) = self.insts[phi as usize].op {
                    for (_, pred) in incoming {
                        if *pred == b {
                            *pred = join;
                        }
                    }
                }
            }
        }
        self.blocks[join].term = term;
        self.blocks[arm].term = Some(Term::Br(join));

        if gate.dynamic_uniform {
            let i1_ty = self.int(1);
            let i32_ty = self.int(32);
            let vote_pred = if gate.take_true {
                gate.condition
            } else {
                let true_v = self.bool(true);
                let not_id = self.insts.len() as u32;
                self.insts.push(Inst {
                    ty: i1_ty,
                    op: Op::Bin(Bin::Xor, gate.condition, true_v),
                });
                self.blocks[b].body.push(not_id);
                V::Inst(not_id)
            };
            let sig = self.func_ty(i1_ty, vec![i32_ty, i1_ty]);
            self.ptr(sig);
            let V::Func(f_any) =
                self.function("dx.op.waveAnyTrue", sig, Some(Attr::NoUnwind), false)
            else {
                unreachable!()
            };
            let op_any = self.i32(113);
            let any_id = self.insts.len() as u32;
            self.insts.push(Inst {
                ty: i1_ty,
                op: Op::Call(f_any, vec![op_any, vote_pred]),
            });
            self.blocks[b].body.push(any_id);
            self.blocks[b].term = Some(Term::CondBr(V::Inst(any_id), arm, join));

            for &id in &selects {
                let ty = self.insts[id as usize].ty;
                let Op::Select(cond, t, f) = self.insts[id as usize].op else {
                    unreachable!()
                };
                let bypass = if gate.take_true { f } else { t };
                let arm_sel_id = self.insts.len() as u32;
                self.insts.push(Inst {
                    ty,
                    op: Op::Select(cond, t, f),
                });
                self.blocks[arm].body.push(arm_sel_id);
                self.insts[id as usize].op = Op::Phi(vec![(V::Inst(arm_sel_id), arm), (bypass, b)]);
            }
        } else {
            let (yes, no) = if gate.take_true {
                (arm, join)
            } else {
                (join, arm)
            };
            self.blocks[b].term = Some(Term::CondBr(gate.condition, yes, no));
            for &id in &selects {
                let Op::Select(_, t, f) = self.insts[id as usize].op else {
                    unreachable!()
                };
                let (taken, bypass) = if gate.take_true { (t, f) } else { (f, t) };
                self.insts[id as usize].op = Op::Phi(vec![(taken, arm), (bypass, b)]);
            }
        }
        self.blocks[join].phis = selects;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::{Ty, pred};

    struct Kit {
        m: Module,
        b: usize,
        i32t: Ty,
        f32t: Ty,
        ptr_x: V,
        ptr_o0: V,
        ptr_o1: V,
        ptr_side: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let f32t = m.float();
        let void = m.void();
        let ptr_x = m.global("gx", f32t, 3);
        let ptr_o0 = m.global("go0", f32t, 3);
        let ptr_o1 = m.global("go1", f32t, 3);
        let ptr_side = m.global("gside", f32t, 3);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            i32t,
            f32t,
            ptr_x,
            ptr_o0,
            ptr_o1,
            ptr_side,
        }
    }

    fn dx_op(m: &mut Module, b: usize, name: &str, attr: Attr, ret: Ty, code: u32, args: &[V]) -> V {
        let i32t = m.int(32);
        let mut params = vec![i32t];
        params.extend(args.iter().map(|&v| m.type_of(v)));
        let fty = m.func_ty(ret, params);
        m.ptr(fty);
        let f = m.function(name, fty, Some(attr), false);
        let mut full = vec![m.i32(code)];
        full.extend_from_slice(args);
        m.call(b, f, full)
    }

    fn cone(m: &mut Module, b: usize, f32t: Ty, x: V, steps: usize) -> V {
        let one = m.f32(1.0f32.to_bits());
        let mut acc = x;
        for _ in 0..steps {
            acc = dx_op(m, b, "dx.op.tertiary.f32", Attr::ReadNone, f32t, 46, &[acc, x, one]);
        }
        acc
    }

    fn compute_ctx() -> OptContext {
        OptContext {
            is_compute: true,
            host_wave: 32,
            wave_size: Some(32),
            threads: Some([64, 1, 1]),
            ..Default::default()
        }
    }

    #[test]
    fn wave_fast_skip_emits_wave_any_true_and_preserves_mixed_lane_select() {
        let mut k = kit();
        let lane = dx_op(&mut k.m, k.b, "dx.op.waveGetLaneIndex.i32", Attr::ReadOnly, k.i32t, 111, &[]);
        let zero_i = k.m.i32(0);
        let cond = k.m.cmp(k.b, pred::NE, lane, zero_i);
        let x = k.m.load(k.b, k.ptr_x);
        let acc = cone(&mut k.m, k.b, k.f32t, x, 16);
        let r0 = dx_op(&mut k.m, k.b, "dx.op.unary.f32", Attr::ReadNone, k.f32t, 24, &[acc]);
        let one = k.m.f32(1.0f32.to_bits());
        let r1 = k.m.bin(k.b, Bin::Mul, acc, one);
        let zero_f = k.m.f32(0.0f32.to_bits());
        let sel0 = k.m.select(k.b, cond, r0, zero_f);
        let sel1 = k.m.select(k.b, cond, r1, zero_f);
        k.m.store(k.b, k.ptr_o0, sel0);
        k.m.store(k.b, k.ptr_o1, sel1);
        k.m.terminate(k.b, Term::Ret);

        let before = k.m.blocks.len();
        assert!(k.m.guard_material_work_with(&compute_ctx(), false, true, true));
        assert_eq!(k.m.blocks.len(), before + 2);
        let has_any = k.m.blocks[k.b].body.iter().any(|&id| {
            matches!(k.m.insts[id as usize].op, Op::Call(f, _) if k.m.funcs[f as usize].name == "dx.op.waveAnyTrue")
        });
        assert!(has_any);
        let arm_selects = k.m.blocks[before]
            .body
            .iter()
            .filter(|&&id| matches!(k.m.insts[id as usize].op, Op::Select(c, _, _) if c == cond))
            .count();
        assert_eq!(arm_selects, 2);
        assert_eq!(k.m.blocks[before + 1].phis.len(), 2);
        k.m.verify().expect("valid SSA after wave_fast_skip");
    }

    #[test]
    fn inverted_polarity_wave_fast_skip_emits_xor_and_wave_any_true() {
        let mut k = kit();
        let lane = dx_op(&mut k.m, k.b, "dx.op.waveGetLaneIndex.i32", Attr::ReadOnly, k.i32t, 111, &[]);
        let zero_i = k.m.i32(0);
        let cond = k.m.cmp(k.b, pred::EQ, lane, zero_i);
        let x = k.m.load(k.b, k.ptr_x);
        let acc = cone(&mut k.m, k.b, k.f32t, x, 18);
        let zero_f = k.m.f32(0.0f32.to_bits());
        let sel = k.m.select(k.b, cond, zero_f, acc);
        k.m.store(k.b, k.ptr_o0, sel);
        k.m.terminate(k.b, Term::Ret);

        let before = k.m.blocks.len();
        assert!(k.m.guard_material_work_with(&compute_ctx(), false, true, true));
        assert_eq!(k.m.blocks.len(), before + 2);
        let has_not = k.m.blocks[k.b]
            .body
            .iter()
            .any(|&id| matches!(k.m.insts[id as usize].op, Op::Bin(Bin::Xor, c, _) if c == cond));
        assert!(has_not);
        k.m.verify().expect("valid SSA after inverted wave_fast_skip");
    }

    #[test]
    fn loop_lighting_gate_retargets_self_loop_phis_cleanly() {
        let mut k = kit();
        let entry = k.b;
        let loop_b = k.m.new_block();
        let exit_b = k.m.new_block();
        let x = k.m.load(entry, k.ptr_x);
        let zero_i = k.m.i32(0);
        let one_i = k.m.i32(1);
        let four_i = k.m.i32(4);
        k.m.terminate(entry, Term::Br(loop_b));

        let iv = k.m.phi(loop_b, k.i32t);
        let lane = dx_op(&mut k.m, loop_b, "dx.op.waveGetLaneIndex.i32", Attr::ReadOnly, k.i32t, 111, &[]);
        let cond = k.m.cmp(loop_b, pred::NE, lane, iv);
        let acc = cone(&mut k.m, loop_b, k.f32t, x, 18);
        let zero_f = k.m.f32(0.0f32.to_bits());
        let sel = k.m.select(loop_b, cond, acc, zero_f);
        k.m.store(loop_b, k.ptr_o0, sel);
        let next_iv = k.m.bin(loop_b, Bin::Add, iv, one_i);
        let keep = k.m.cmp(loop_b, pred::IULT, next_iv, four_i);
        k.m.set_phi(iv, vec![(zero_i, entry), (next_iv, loop_b)]);
        k.m.terminate(loop_b, Term::CondBr(keep, loop_b, exit_b));
        k.m.terminate(exit_b, Term::Ret);

        let before = k.m.blocks.len();
        assert!(k.m.guard_material_work_with(&compute_ctx(), false, true, true));
        assert_eq!(k.m.blocks.len(), before + 2);
        let join = before + 1;
        let V::Inst(iv_id) = iv else { unreachable!() };
        let Op::Phi(ref inc) = k.m.insts[iv_id as usize].op else {
            unreachable!()
        };
        assert!(inc.contains(&(zero_i, entry)));
        assert!(inc.contains(&(next_iv, join)));
        assert!(!inc.iter().any(|&(_, p)| p == loop_b));
        k.m.verify().expect("valid SSA after loop_lighting_gate");
    }

    #[test]
    fn side_effect_fence_pixel_stage_and_derivatives_block_hoisting() {
        // 1. Store fence blocks hoisting.
        let mut s = kit();
        let lane = dx_op(&mut s.m, s.b, "dx.op.waveGetLaneIndex.i32", Attr::ReadOnly, s.i32t, 111, &[]);
        let zero_i = s.m.i32(0);
        let cond = s.m.cmp(s.b, pred::NE, lane, zero_i);
        let x = s.m.load(s.b, s.ptr_x);
        let acc = cone(&mut s.m, s.b, s.f32t, x, 18);
        let one = s.m.f32(1.0f32.to_bits());
        s.m.store(s.b, s.ptr_side, one);
        let zero_f = s.m.f32(0.0f32.to_bits());
        let sel = s.m.select(s.b, cond, acc, zero_f);
        s.m.store(s.b, s.ptr_o0, sel);
        s.m.terminate(s.b, Term::Ret);
        assert!(!s.m.guard_material_work_with(&compute_ctx(), false, true, true));

        // 2. Pixel stage never emits dynamic `waveAnyTrue` skip.
        let mut p = kit();
        p.m.pixel = true;
        let lane = dx_op(&mut p.m, p.b, "dx.op.waveGetLaneIndex.i32", Attr::ReadOnly, p.i32t, 111, &[]);
        let zero_i = p.m.i32(0);
        let cond = p.m.cmp(p.b, pred::NE, lane, zero_i);
        let x = p.m.load(p.b, p.ptr_x);
        let acc = cone(&mut p.m, p.b, p.f32t, x, 18);
        let zero_f = p.m.f32(0.0f32.to_bits());
        let sel = p.m.select(p.b, cond, acc, zero_f);
        p.m.store(p.b, p.ptr_o0, sel);
        p.m.terminate(p.b, Term::Ret);
        assert!(!p.m.guard_material_work_with(&OptContext { pixel_stage: true, ..Default::default() }, false, true, true));

        // 3. Derivative opcode 83 (`DerivCoarseX`) blocks hoisting.
        let mut d = kit();
        let lane = dx_op(&mut d.m, d.b, "dx.op.waveGetLaneIndex.i32", Attr::ReadOnly, d.i32t, 111, &[]);
        let zero_i = d.m.i32(0);
        let cond = d.m.cmp(d.b, pred::NE, lane, zero_i);
        let x = d.m.load(d.b, d.ptr_x);
        let acc = cone(&mut d.m, d.b, d.f32t, x, 18);
        let ddx = dx_op(&mut d.m, d.b, "dx.op.unary.f32", Attr::ReadNone, d.f32t, 83, &[acc]);
        let zero_f = d.m.f32(0.0f32.to_bits());
        let sel = d.m.select(d.b, cond, ddx, zero_f);
        d.m.store(d.b, d.ptr_o0, sel);
        d.m.terminate(d.b, Term::Ret);
        assert!(!d.m.guard_material_work_with(&compute_ctx(), false, true, true));
    }
}
