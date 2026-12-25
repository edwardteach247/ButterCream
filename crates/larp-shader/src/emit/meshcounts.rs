//! A mesh program's own counts in place of the declared maxima
//! (`LARP_MESH_EXACT`, `super::super::meshexact`): the lowering's side.
//!
//! - [`Lower::mesh_counts_at`] runs at the exit of the plan's block D, which
//!   every lane runs once before any export: with `1` it makes the count
//!   call and the culls there; with `report` / `verify` thread 0 of the group
//!   adds the counts to the report buffer.
//! - The exports read the counts there ([`Lower::mesh_check_vertex`],
//!   [`Lower::mesh_check_primitive`] and the guards in `export` /
//!   `emit_indices`).
//! - [`settled`] tallies each program by class and, in verify, lowers the
//!   exact form as well and compares the two.

use std::collections::{HashMap, HashSet};

use super::super::bitcode::{Attr, Bin, Cast, Term, V, pred};
use super::super::meshexact::{self, MeshExact, Shape};
use super::super::shader::{MESH_REPORT_BUCKETS, MESH_REPORT_DWORDS, flags, mesh_report_cell as cell};
use super::{FxHashMap, Lower, Lowered, Parts, Why};
use crate::gfx10::{Fields, NULL, Operand};
use crate::io::Input;
use crate::ir::{EXEC, PARKED, Program, Reg, VCC, Value};
use crate::structure::{Atom, Bool, Bools};

/// `L14-leotux c662d7c6` (`s35-meshexact-fix`): fail-closed group-uniformity
/// guard on `setMeshOutputCounts` vertex/primitive count cones (default ON;
/// `LARP_MESH_COUNTS_UNIFORM_GUARD=0` disables only for isolated bisect).
fn mesh_counts_uniform_guard_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::parse_switch_default_on("LARP_MESH_COUNTS_UNIFORM_GUARD"))
}

const NOT_UNIFORM: &str = "counts not uniform";

struct Uniformity<'a> {
    params: &'a FxHashMap<Value, (usize, u32)>,
    inputs: &'a [(Value, Input)],
    masks: &'a HashMap<Value, Bool>,
    highs: &'a HashMap<Value, Value>,
    bools: &'a Bools,
    guards: &'a [Vec<Option<Bool>>],
}

/// Conservatively proves both mesh count values are identical across every lane
/// of the group (`setMeshOutputCounts` requirement). Any un-proven cone fails
/// closed (`false`) so the caller keeps the declared maxima.
fn counts_uniform(p: &Program, values: [Value; 2], u: &Uniformity<'_>) -> bool {
    let mut def: HashMap<Value, (usize, usize)> = HashMap::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        for (i, inst) in blk.insts.iter().enumerate() {
            for &(_, w) in &inst.writes {
                def.insert(w, (b, i));
            }
        }
    }
    let mut check = UniformityCheck {
        p,
        def: &def,
        u,
        live_in: p.inputs.iter().map(|&(_, v)| v).collect(),
        inputs: u.inputs.iter().copied().collect(),
        memo: HashMap::new(),
        visiting: HashSet::new(),
    };
    values.iter().all(|&v| check.value(v))
}

struct UniformityCheck<'a, 'b> {
    p: &'a Program,
    def: &'a HashMap<Value, (usize, usize)>,
    u: &'a Uniformity<'b>,
    live_in: HashSet<Value>,
    inputs: HashMap<Value, Input>,
    memo: HashMap<Value, bool>,
    visiting: HashSet<Value>,
}

impl UniformityCheck<'_, '_> {
    fn value(&mut self, v: Value) -> bool {
        if let Some(&ok) = self.memo.get(&v) {
            return ok;
        }
        if !self.visiting.insert(v) {
            return false;
        }
        let ok = self.value_inner(v);
        self.visiting.remove(&v);
        self.memo.insert(v, ok);
        ok
    }

    fn value_inner(&mut self, v: Value) -> bool {
        let u = self.u;
        if u.masks.contains_key(&v) || u.highs.contains_key(&v) {
            return false;
        }
        if u.params.contains_key(&v) {
            return true;
        }
        if let Some(&input) = self.inputs.get(&v) {
            return matches!(input, Input::GroupId(_) | Input::MeshGroup);
        }
        if self.live_in.contains(&v) {
            return false;
        }
        let Some(&(b, i)) = self.def.get(&v) else {
            return false;
        };
        let Some(inst) = self.p.blocks.get(b).and_then(|blk| blk.insts.get(i)) else {
            return false;
        };
        if u.guards.get(b).and_then(|g| g.get(i)).is_some_and(|g| g.is_some()) {
            return false;
        }
        match &inst.fields {
            Fields::Sop { src, .. } => {
                if matches!(
                    inst.name(),
                    "s_getreg_b32" | "s_memtime" | "s_memrealtime" | "s_getpc_b64"
                ) {
                    return false;
                }
                if src.iter().any(|o| matches!(*o, Operand::Const(251 | 252))) {
                    return false;
                }
                for &(reg, rv) in &inst.reads {
                    let lane = match reg {
                        Reg::V(_) => true,
                        Reg::S(c) => {
                            c == EXEC
                                || c == EXEC + 1
                                || c == VCC
                                || c == VCC + 1
                                || c >= PARKED
                        }
                        _ => false,
                    };
                    if lane || !self.value(rv) {
                        return false;
                    }
                }
                true
            }
            Fields::Valu(valu) => {
                if valu.dpp.is_some() || valu.sdwa.is_some() {
                    return false;
                }
                match inst.name() {
                    "v_readfirstlane_b32" | "v_readlane_b32" | "v_mov_b32" => {
                        valu.src.first().is_some_and(|op| self.operand(inst, op))
                    }
                    "v_cndmask_b32" => {
                        valu.src.len() >= 3
                            && self.operand(inst, &valu.src[0])
                            && self.operand(inst, &valu.src[1])
                            && self.mask(inst, &valu.src[2])
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn operand(&mut self, inst: &crate::ir::Inst, op: &Operand) -> bool {
        match *op {
            Operand::Const(251 | 252) => false,
            Operand::Const(253) => inst.read(Reg::Scc).is_some_and(|scc| self.value(scc)),
            Operand::Const(_) | Operand::Literal(_) => true,
            Operand::Scalar { code: NULL, .. } => true,
            Operand::Scalar { code, dwords } => {
                if code == EXEC
                    || code == EXEC + 1
                    || code == VCC
                    || code == VCC + 1
                    || code >= PARKED
                {
                    return false;
                }
                (0..dwords).all(|k| inst.read(Reg::S(code + k)).is_some_and(|x| self.value(x)))
            }
            Operand::Vector { reg, dwords } => {
                (0..dwords).all(|k| inst.read(Reg::V(reg + k)).is_some_and(|x| self.value(x)))
            }
            _ => false,
        }
    }

    fn mask(&mut self, inst: &crate::ir::Inst, op: &Operand) -> bool {
        match *op {
            Operand::Scalar { code: NULL, .. } => true,
            Operand::Scalar { code, .. } => {
                let Some(mv) = inst.read(Reg::S(code)) else {
                    return false;
                };
                let Some(&mb) = self.u.masks.get(&mv) else {
                    return false;
                };
                self.bool_uniform(mb)
            }
            _ => false,
        }
    }

    fn bool_uniform(&mut self, b: Bool) -> bool {
        self.u.bools.support(b).into_iter().all(|atom| match atom {
            Atom::Uniform(v) => self.value(v),
            Atom::Constant(k) => k == 0 || k == u64::MAX,
            _ => false,
        })
    }
}

impl Lower<'_> {
    fn plan_counts_uniform(&self, plan: meshexact::Plan) -> bool {
        if !mesh_counts_uniform_guard_enabled() {
            return true;
        }
        let u = Uniformity {
            params: self.params,
            inputs: &self.x.io.inputs,
            masks: &self.x.st.masks,
            highs: &self.x.st.highs,
            bools: &self.x.st.bools,
            guards: &self.x.st.guards,
        };
        counts_uniform(self.x.p, [plan.vertices, plan.primitives], &u)
    }

    /// Whether the count call and the culls wait for the plan's block
    /// (`LARP_MESH_EXACT=1` and a plan that holds). First drops a plan whose
    /// block lies behind a branch a stripped form left out, or not every
    /// lane runs, or whose count values are not provably group-uniform.
    pub(super) fn mesh_exact_live(&mut self) -> bool {
        if let Some(plan) = self.mesh_plan {
            let why = if self.inner.get(plan.block).copied().flatten().is_some() {
                Some("gone region")
            } else if !self.all_lanes(plan.block) {
                Some("not every lane")
            } else if !self.plan_counts_uniform(plan) {
                super::super::bitcode::opt::record_mesh_counts_non_uniform_rejected(1);
                Some(NOT_UNIFORM)
            } else {
                None
            };
            if let Some(why) = why {
                self.mesh_plan = None;
                self.mesh_class = Some(why);
            }
        }
        self.mesh_mode == MeshExact::Live && self.mesh_plan.is_some()
    }

    /// The count call was made in DXIL block `block`.
    pub(super) fn mesh_counted(&mut self, block: usize) {
        self.mesh_call = Some(block);
        self.mesh_shape.count_calls += 1;
    }

    /// An output write was made in the current block: 0 a vertex output, 1 a
    /// primitive output, 2 indices.
    pub(super) fn mesh_wrote(&mut self, kind: u8) {
        self.mesh_writes.push(self.cur);
        match kind {
            0 => self.mesh_shape.vertex_stores += 1,
            1 => self.mesh_shape.primitive_stores += 1,
            _ => self.mesh_shape.index_writes += 1,
        }
    }

    /// At the exit of the plan's block (the current block): the program's
    /// own counts, clamped to the declared maxima, and what the mode does
    /// with them.
    pub(super) fn mesh_counts_at(&mut self) -> Result<(), Why> {
        let Some(plan) = self.mesh_plan else { return Ok(()) };
        let mesh = self.s.mesh.ok_or("mesh counts outside a mesh program")?;
        if !self.plan_counts_uniform(plan) {
            self.mesh_plan = None;
            self.mesh_class = Some(NOT_UNIFORM);
            super::super::bitcode::opt::record_mesh_counts_non_uniform_rejected(1);
            if self.mesh_mode == MeshExact::Live {
                let void = self.s.t.void;
                let (v, p) = (
                    self.s.m.i32(mesh.max_vertices),
                    self.s.m.i32(mesh.max_primitives),
                );
                let c = self.cur;
                self.s.op(c, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[v, p]);
                self.mesh_counted(c);
                let pre_cull = if self.mesh_static_pre_cull_skip(mesh) {
                    super::PreCullMode::Skip
                } else {
                    super::PreCullMode::Static
                };
                self.mesh_pre_cull(mesh, p, pre_cull);
            } else if self.mesh_mode.counts() {
                self.mesh_fallback_group();
            }
            return Ok(());
        }
        let counts = match (self.i32_of(plan.vertices), self.i32_of(plan.primitives)) {
            (Ok(v), Ok(p)) => Some((v, p)),
            _ => None,
        };
        let Some((vr, pr)) = counts else {
            // No value to take: the maxima, as without the switch (the call here
            // with mode 1, where the entry block has none).
            self.mesh_plan = None;
            self.mesh_class = Some("count value missing");
            if self.mesh_mode == MeshExact::Live {
                let void = self.s.t.void;
                let (v, p) = (self.s.m.i32(mesh.max_vertices), self.s.m.i32(mesh.max_primitives));
                let c = self.cur;
                self.s.op(c, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[v, p]);
                self.mesh_counted(c);
                let pre_cull = if self.mesh_static_pre_cull_skip(mesh) {
                    super::PreCullMode::Skip
                } else {
                    super::PreCullMode::Static
                };
                self.mesh_pre_cull(mesh, p, pre_cull);
            } else if self.mesh_mode.counts() {
                self.mesh_fallback_group();
            }
            return Ok(());
        };
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let (mv, mp) = (self.s.m.i32(mesh.max_vertices), self.s.m.i32(mesh.max_primitives));
        let v_in = self.s.m.cmp(c, pred::IULT, vr, mv);
        let v = self.s.m.select(c, v_in, vr, mv);
        let p_in = self.s.m.cmp(c, pred::IULT, pr, mp);
        let p = self.s.m.select(c, p_in, pr, mp);
        // Zero vertices cannot form any valid primitive: clamp `p = 0` when `v == 0`
        // so downstream rasterizer/pre-cull never references out-of-range vertex 0.
        let v_zero = self.s.m.cmp(c, pred::EQ, v, zero);
        let p = self.s.m.select(c, v_zero, zero, p);
        self.mesh_counts = Some((v, p));
        match self.mesh_mode {
            MeshExact::Live => {
                let void = self.s.t.void;
                self.s.op(c, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[v, p]);
                self.mesh_counted(c);
                self.s.m.exact_mesh_counts = true;
                if self.mesh_static_pre_cull_skip(mesh) {
                    self.mesh_pre_cull(mesh, p, super::PreCullMode::Skip);
                } else {
                    // Skip pre-cull dynamically when `p == 0` (avoids extra passes and guarantees
                    // zero `emitIndices` when the group emits no primitives).
                    let has_prims = self.s.m.cmp(self.cur, pred::NE, p, zero);
                    let at = self.begin_guarded(Some(has_prims));
                    self.mesh_pre_cull(mesh, p, super::PreCullMode::Guarded);
                    self.end_guarded(at, &[]);
                }
            }
            MeshExact::Report | MeshExact::Verify => {
                let verify = self.mesh_mode == MeshExact::Verify;
                let flat = self.mesh_thread();
                let z = self.s.m.i32(0);
                let first = self.s.m.cmp(self.cur, pred::EQ, flat, z);
                let at = self.begin_guarded(Some(first));
                let one = self.s.m.i32(1);
                self.mesh_add(cell::GROUPS, one);
                self.mesh_add(cell::VERTICES, v);
                self.mesh_add(cell::VERTICES_DECLARED, mv);
                self.mesh_add(cell::PRIMITIVES, p);
                self.mesh_add(cell::PRIMITIVES_DECLARED, mp);
                if verify {
                    let c = self.cur;
                    let ov = self.s.m.cmp(c, pred::IUGT, vr, mv);
                    let opr = self.s.m.cmp(c, pred::IUGT, pr, mp);
                    let over = self.s.m.bin(c, Bin::Or, ov, opr);
                    let over = self.s.m.cast(c, Cast::ZExt, over, self.s.t.i32);
                    self.mesh_add(cell::OVER_MAX, over);
                }
                self.end_guarded(at, &[]);
                if verify {
                    // the counts the same in every lane of each host wave
                    let (c, i1t) = (self.cur, self.s.t.i1);
                    let ev = self.s.op(c, "waveActiveAllEqual.i32", Attr::NoUnwind, i1t, 115, &[vr]);
                    let ep = self.s.op(c, "waveActiveAllEqual.i32", Attr::NoUnwind, i1t, 115, &[pr]);
                    let fl = self.s.op(c, "waveIsFirstLane", Attr::NoUnwind, i1t, 110, &[]);
                    self.s.flags |= flags::WAVE_OPS;
                    let t = self.s.m.bool(true);
                    let eq = self.s.m.bin(c, Bin::And, ev, ep);
                    let ne = self.s.m.bin(c, Bin::Xor, eq, t);
                    let bad = self.s.m.bin(c, Bin::And, ne, fl);
                    self.mesh_add_if(bad, cell::UNEQUAL);
                }
            }
            MeshExact::Off => {}
        }
        Ok(())
    }

    /// Report / verify, a program without a plan: thread 0 counts its group.
    pub(super) fn mesh_fallback_group(&mut self) {
        let flat = self.mesh_thread();
        let z = self.s.m.i32(0);
        let first = self.s.m.cmp(self.cur, pred::EQ, flat, z);
        self.mesh_add_if(first, cell::FALLBACK_GROUPS);
    }

    /// Verify, at a lane's position export (inside its guard): counted if
    /// the lane is at or past the vertex count.
    pub(super) fn mesh_check_vertex(&mut self, flat: V) {
        let Some((v, _)) = self.mesh_counts else { return };
        if self.mesh_mode != MeshExact::Verify {
            return;
        }
        let past = self.s.m.cmp(self.cur, pred::IUGE, flat, v);
        self.mesh_add_if(past, cell::CUT_VERTICES);
    }

    /// At a lane's primitive export (inside its guard), `culled` today's cull
    /// and `indices` the corners: with `1` the cull also of a primitive
    /// naming a vertex at or past the vertex count; with verify, counted
    /// where such a primitive or one of a lane at or past the primitive
    /// count is not culled. The cull to use.
    pub(super) fn mesh_check_primitive(&mut self, flat: V, culled: V, indices: [V; 3]) -> V {
        let Some((v, p)) = self.mesh_counts else { return culled };
        if !matches!(self.mesh_mode, MeshExact::Live | MeshExact::Verify) {
            return culled;
        }
        let c = self.cur;
        let mut past = self.s.m.cmp(c, pred::IUGE, indices[0], v);
        for &i in &indices[1..] {
            let k = self.s.m.cmp(c, pred::IUGE, i, v);
            past = self.s.m.bin(c, Bin::Or, past, k);
        }
        if self.mesh_mode == MeshExact::Live {
            return self.s.m.bin(c, Bin::Or, culled, past);
        }
        let t = self.s.m.bool(true);
        let live = self.s.m.bin(c, Bin::Xor, culled, t);
        let cut_indices = self.s.m.bin(c, Bin::And, live, past);
        let beyond = self.s.m.cmp(c, pred::IUGE, flat, p);
        let cut_primitive = self.s.m.bin(c, Bin::And, live, beyond);
        self.mesh_add_if(cut_indices, cell::CUT_INDICES);
        self.mesh_add_if(cut_primitive, cell::CUT_PRIMITIVES);
        culled
    }

    /// The report buffer's handle and this group's bucket's first byte,
    /// made once in the entry block.
    fn mesh_report_at(&mut self) -> (V, V) {
        if let Some(r) = self.mesh_report {
            return r;
        }
        let e = self.s.entry;
        let h = self.s.mesh_report_handle(e);
        let super::Val::I32(group) = self.compute_id("groupId.i32", 94, 0) else {
            unreachable!("a group id is a value")
        };
        let mask = self.s.m.i32(MESH_REPORT_BUCKETS - 1);
        let bucket = self.s.m.bin(e, Bin::And, group, mask);
        let bytes = self.s.m.i32(MESH_REPORT_DWORDS * 4);
        let base = self.s.m.bin(e, Bin::Mul, bucket, bytes);
        self.mesh_report = Some((h, base));
        (h, base)
    }

    /// Adds `value` to cell `cell` of this group's bucket, in the current block.
    fn mesh_add(&mut self, cell: u32, value: V) {
        let (h, base) = self.mesh_report_at();
        let c = self.cur;
        let i32t = self.s.t.i32;
        let off = self.s.m.i32(cell * 4);
        let at = self.s.m.bin(c, Bin::Add, base, off);
        let (add, iu) = (self.s.m.i32(0), self.s.m.undef(i32t));
        self.s.op(c, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, add, at, iu, iu, value]);
    }

    /// Adds 1 to cell `cell` where `cond` holds.
    fn mesh_add_if(&mut self, cond: V, cell: u32) {
        let at = self.begin_guarded(Some(cond));
        let one = self.s.m.i32(1);
        self.mesh_add(cell, one);
        self.end_guarded(at, &[]);
    }

    /// Verify (the switch, whatever mode this lowering runs in): what
    /// [`settled`] compares. `None` for every other program or mode.
    pub(super) fn mesh_shape_now(&self) -> Option<Shape> {
        let mesh = self.s.mesh?;
        if self.mesh_class.is_none() || meshexact::mesh_exact_setting().0 != MeshExact::Verify {
            return None;
        }
        let mut shape = self.mesh_shape.clone();
        shape.outputs = self.s.outputs.clone();
        shape.prims = self.s.prims.clone();
        shape.max = (mesh.max_vertices, mesh.max_primitives);
        shape.wave = self.s.wave_size;
        shape.dominated = self.mesh_call.is_some_and(|call| {
            let succ: Vec<Vec<usize>> = (0..self.s.m.block_count())
                .map(|b| match self.s.m.term(b) {
                    Some(Term::Br(t)) => vec![t],
                    Some(Term::CondBr(_, t, f)) => vec![t, f],
                    _ => Vec::new(),
                })
                .collect();
            meshexact::dominates_all(&succ, self.s.entry, call, &self.mesh_writes)
        });
        Some(shape)
    }
}

/// A mesh program lowered with the switch set (not verify's second
/// lowering): counted by class; in verify, with a plan, its exact form
/// lowered too and compared (`shape_mismatch` when they differ: other
/// outputs, maxima, wave size, a count call other than one, other numbers
/// of output writes, or an exact call that does not dominate every write;
/// or the exact form not lowered at all).
pub(super) fn settled(parts: &Parts, l: &Lowered) {
    let Some(class) = l.mesh_class else { return };
    meshexact::tally(class);
    if meshexact::mesh_exact() != MeshExact::Verify || class != "exact" {
        return;
    }
    let Some(mine) = &l.mesh_shape else { return };
    let other = meshexact::with_mode(MeshExact::Live, || super::lower(parts));
    let same = match other {
        Ok(o) => o.mesh_class == Some("exact") && o.mesh_shape.as_ref().is_some_and(|s| alike(mine, s)),
        Err(_) => false,
    };
    meshexact::tally_shape(same, crate::emit::by_hash::current_hash());
}

/// The maxima form `a` and the exact form `b` of one program agree.
fn alike(a: &Shape, b: &Shape) -> bool {
    a.count_calls == 1
        && b.count_calls == 1
        && a.vertex_stores == b.vertex_stores
        && a.primitive_stores == b.primitive_stores
        && a.index_writes == b.index_writes
        && a.outputs == b.outputs
        && a.prims == b.prims
        && a.max == b.max
        && a.wave == b.wave
        && b.dominated
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_uniform_accepts_uniform_cone_and_rejects_non_uniform() {
        // Build a minimal GFX10 program with:
        //   s_add_u32 s2, s0, 1      (uniform if s0 is GroupId/param)
        //   s_endpgm
        let words = [0x8002_8100u32, 0xBF81_0000u32];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = crate::ir::build(&code, false, 4).expect("ir::build");
        let s0 = p.blocks[0].insts[0].read(Reg::S(0)).expect("s0");
        let s2 = p.blocks[0].insts[0].writes[0].1;
        let st = crate::structure::structure(&p).expect("structure");
        let bools = &st.bools;
        let guards = vec![vec![None; p.blocks[0].insts.len()]];
        let masks = HashMap::new();
        let highs = HashMap::new();

        // 1. User-data param -> uniform.
        let mut params = FxHashMap::default();
        params.insert(s0, (0, 0));
        let inputs = Vec::new();
        let u_param = Uniformity {
            params: &params,
            inputs: &inputs,
            masks: &masks,
            highs: &highs,
            bools,
            guards: &guards,
        };
        assert!(counts_uniform(&p, [s2, s0], &u_param));

        // 2. MeshGroup hardware input -> uniform.
        let params_empty = FxHashMap::default();
        let inputs_mg = vec![(s0, Input::MeshGroup)];
        let u_mg = Uniformity {
            params: &params_empty,
            inputs: &inputs_mg,
            masks: &masks,
            highs: &highs,
            bools,
            guards: &guards,
        };
        assert!(counts_uniform(&p, [s2, s0], &u_mg));

        // 3. MergedWaveInfo -> rejected (differs per console wave).
        let inputs_mw = vec![(s0, Input::MergedWaveInfo)];
        let u_mw = Uniformity {
            params: &params_empty,
            inputs: &inputs_mw,
            masks: &masks,
            highs: &highs,
            bools,
            guards: &guards,
        };
        assert!(!counts_uniform(&p, [s2, s0], &u_mw));

        // 4. Unknown live-in -> rejected.
        let u_unk = Uniformity {
            params: &params_empty,
            inputs: &inputs,
            masks: &masks,
            highs: &highs,
            bools,
            guards: &guards,
        };
        assert!(!counts_uniform(&p, [s2, s0], &u_unk));

        // 5. Guarded definition -> rejected.
        let mut guarded = guards.clone();
        guarded[0][0] = Some(Bool::TRUE);
        let u_guarded = Uniformity {
            params: &params,
            inputs: &inputs,
            masks: &masks,
            highs: &highs,
            bools,
            guards: &guarded,
        };
        assert!(!counts_uniform(&p, [s2, s0], &u_guarded));

        // 6. Mask read as number -> rejected.
        let mut masks_bad = HashMap::new();
        masks_bad.insert(s2, Bool::TRUE);
        let u_mask = Uniformity {
            params: &params,
            inputs: &inputs,
            masks: &masks_bad,
            highs: &highs,
            bools,
            guards: &guards,
        };
        assert!(!counts_uniform(&p, [s2, s0], &u_mask));
    }
}
