//! Offline generic SSA pattern-matching reparameterization of RAGE `StrandMeshHair`
//! (`smh_sim_*`) 30 Hz-calibrated GPU formulas to continuous variable-`dt` physics.
//!
//! Runs offline inside `gfx10_dxil` after `Module::optimise` (before bitcode emission
//! and `dxil.dll` validation/signing), covering both Wave64 and Wave32 targets identically
//! with ZERO shader-hash hardcoding and ZERO runtime shader translation.
//!
//! Every rule anchors on `dt_c = FMax(1/360, dt)` (`0x3b360b61`) plus the exact physics
//! expression structure, so non-SMH shaders produce zero matches and remain byte-for-byte
//! identical. Every rewritten formula matches RAGE's original value at `dt = 1/30 s`
//! (Console-30 anchor) and remains continuous, monotonic, and bounded across 30–3000 fps:
//!
//! 1. **FTL velocity-feedback damping** (`CS_SolvePerSplineConstraint_{0..3}`,
//!    `CS_WavePerSplineConstraint_32_{0..3}`):
//!    `Saturate(FMad(dt_c, -9.9, 1.165)) * s0`  ->
//!    `d_ftl = (0.835 * s0 > 1e-6) ? Saturate(exp2(log2(max(0.835 * s0, 1e-6)) * (30 * dt_c))) : 0.0`,
//!    and `FMad(-f1a, s0, 1.0)` -> `1.0 - d_ftl`.
//!    Eliminates the 60 fps saturation knee and makes per-second FTL damping semigroup-invariant.
//!
//! 2. **FTL child-pull time scaling** (`CS_SolvePerSplineConstraint_{0..3}`,
//!    `CS_WavePerSplineConstraint_32_{0..3}`):
//!    `Saturate(900.0 * (1.0 / (inv_dt * inv_dt)))` -> `Saturate(30.0 * dt_c)`.
//!    Paired with `(1 - d_ftl) ~ O(30 * dt_c)`, preserves exact PBD `O(dt^2)` force scaling
//!    instead of `O(dt^3)` suppression, with exact anchor `1.0` at `dt = 1/30`.
//!
//! 3. **Bending XPBD compliance floor** (`CS_SolvePerSplineConstraint_{1,3}`,
//!    `CS_WavePerSplineConstraint_32_{1,3}`):
//!    `0.001 * Saturate((1/360) * inv_dt)` -> `0.001 / 12.0` (`8.333333e-5`).
//!    Prevents `alpha_min / dt^2` from blowing up as `1/dt^3` instead of XPBD's `1/dt^2`.
//!
//! 4. **Bending 120 Hz attenuation cliff** (`CS_SolvePerSplineConstraint_{1,3}`,
//!    `CS_WavePerSplineConstraint_32_{1,3}`):
//!    `Saturate((120.0 * dt_c)^2)` -> `1.0`.
//!    Eliminates the artificial softening cliff above 120 fps; exact anchor `1.0` at `dt = 1/30`.
//!
//! 5. **Rest-pose XPBD `15*dt` stiffness skew** (`CS_SolvePerVertConstraint_{1,3,5,7}`):
//!    `FMad(15.0 * (FMin(2, FMad(u, +0.6/255, 1.2)) - FMax(0, FMad(u, -0.6/255, 0.8))), dt_c, lo)`
//!    -> `1.0`.
//!    At `dt = 1/30`, the original expression evaluates identically to `0.5 * (lo + hi) = 1.0`
//!    for all `u in [0, 255]`; removing the linear `dt` skew prevents spring-frequency drift
//!    (`+25..58%` at 120 fps).
//!
//! 6. **CutInit equilibrium compliance term** (`CS_EstimateStartPosition_{1,3}`):
//!    `FMad(0.05, inv_dt, 10.0 + uitofp(iters))` -> `1.5 + (10.0 + uitofp(iters))`.
//!    Anchors `0.05 / dt` at `dt = 1/30` (`0.05 * 30 = 1.5`) so one-shot CutInit equilibrium
//!    is invariant to the single cut frame's `dt`.

use std::collections::{HashMap, HashSet};

use super::bitcode::{Attr, Bin, Cast, Module, Op, Term, V, pred};

const F32_1_OVER_360: f32 = 1.0 / 360.0;
const F32_NEG_9_9: f32 = -9.9;
const F32_1_165: f32 = 1.165;
const F32_0_835: f32 = 0.835;
const F32_1E_6: f32 = 1.0e-6;
const F32_900: f32 = 900.0;
const F32_30: f32 = 30.0;
const F32_120: f32 = 120.0;
const F32_15: f32 = 15.0;
const F32_10: f32 = 10.0;
const F32_0_05: f32 = 0.05;
const F32_1_5: f32 = 1.5;
const F32_0_001: f32 = 0.001;
const F32_BEND_FLOOR_30HZ: f32 = 0.001 / 12.0; // exact value of 0.001 * ((1/360) / (1/30))
const F32_0_8: f32 = 0.8;
const F32_1_2: f32 = 1.2;
const F32_0_6_OVER_255: f32 = 0.6 / 255.0;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SmhReparamStats {
    pub ftl_damping_exp: u32,
    pub ftl_child_pull: u32,
    pub bend_floor: u32,
    pub bend_120_cliff: u32,
    pub rest_pose_15dt: u32,
    pub est_start_005: u32,
}

impl SmhReparamStats {
    pub(crate) fn total(&self) -> u32 {
        self.ftl_damping_exp
            + self.ftl_child_pull
            + self.bend_floor
            + self.bend_120_cliff
            + self.rest_pose_15dt
            + self.est_start_005
    }
}

#[inline]
fn approx_f32(m: &Module, v: V, target: f32) -> bool {
    let Some(bits) = m.float_bits(v) else {
        return false;
    };
    let f = f32::from_bits(bits);
    if !f.is_finite() {
        return false;
    }
    let scale = target.abs().max(1.0);
    (f - target).abs() <= 1.0e-5 * scale
}

#[inline]
fn is_neg_zero(m: &Module, v: V) -> bool {
    m.float_bits(v) == Some(0x8000_0000)
}

#[inline]
fn call_dxop<'a>(m: &'a Module, id: u32) -> Option<(&'a str, u32, &'a [V])> {
    let Op::Call(fn_id, ref args) = m.insts().get(id as usize)?.op else {
        return None;
    };
    let name = m.funcs().get(fn_id as usize)?.name.as_str();
    let suffix = name.strip_prefix("dx.op.")?;
    let code = m.int_value(*args.first()?)? as u32;
    Some((suffix, code, args.as_slice()))
}

#[inline]
fn is_fmax(m: &Module, id: u32) -> Option<(V, V)> {
    let (suf, code, args) = call_dxop(m, id)?;
    (suf == "binary.f32" && code == 35 && args.len() == 3).then(|| (args[1], args[2]))
}

#[inline]
fn is_fmin(m: &Module, id: u32) -> Option<(V, V)> {
    let (suf, code, args) = call_dxop(m, id)?;
    (suf == "binary.f32" && code == 36 && args.len() == 3).then(|| (args[1], args[2]))
}

#[inline]
fn is_saturate(m: &Module, id: u32) -> Option<V> {
    let (suf, code, args) = call_dxop(m, id)?;
    (suf == "unary.f32" && code == 7 && args.len() == 2).then(|| args[1])
}

#[inline]
fn is_fmad(m: &Module, id: u32) -> Option<(V, V, V)> {
    let (suf, code, args) = call_dxop(m, id)?;
    (suf == "tertiary.f32" && code == 46 && args.len() == 4).then(|| (args[1], args[2], args[3]))
}

#[inline]
fn is_wave_read_lane_first(m: &Module, id: u32) -> Option<V> {
    let (suf, code, args) = call_dxop(m, id)?;
    (suf == "waveReadLaneFirst.i32" && code == 118 && args.len() == 2).then(|| args[1])
}

#[inline]
fn is_fmul(m: &Module, id: u32) -> Option<(V, V)> {
    match m.insts()[id as usize].op {
        Op::Bin(Bin::Mul, a, b) => Some((a, b)),
        _ => None,
    }
}

#[inline]
fn is_fadd(m: &Module, id: u32) -> Option<(V, V)> {
    match m.insts()[id as usize].op {
        Op::Bin(Bin::Add, a, b) => Some((a, b)),
        _ => None,
    }
}

#[inline]
fn is_fsub(m: &Module, id: u32) -> Option<(V, V)> {
    match m.insts()[id as usize].op {
        Op::Bin(Bin::Sub, a, b) => Some((a, b)),
        _ => None,
    }
}

#[inline]
fn is_rcp_one(m: &Module, id: u32) -> Option<V> {
    match m.insts()[id as usize].op {
        Op::Bin(Bin::SDiv, a, b) if approx_f32(m, a, 1.0) => Some(b),
        _ => None,
    }
}

fn collect_live_insts(m: &Module) -> (Vec<u32>, HashMap<u32, usize>) {
    let mut live = Vec::with_capacity(m.insts().len());
    let mut map = HashMap::with_capacity(m.insts().len());
    for (bi, blk) in m.blocks().iter().enumerate() {
        for &id in &blk.phis {
            live.push(id);
            map.insert(id, bi);
        }
        for &id in &blk.body {
            live.push(id);
            map.insert(id, bi);
        }
    }
    (live, map)
}

/// Unwraps the exact RDNA2 Wave32 `v_max_f32`/`v_min_f32` signed-zero guard:
/// `select (icmp eq (and _, 0x7fffffff), 0), signed_zero, inner_val` -> `inner_val`.
fn unwrap_signed_zero_select(m: &Module, v: V) -> V {
    let V::Inst(id) = v else { return v };
    let Op::Select(V::Inst(cond_id), _, f) = m.insts()[id as usize].op else {
        return v;
    };
    let Op::Cmp(pred::EQ, a, b) = m.insts()[cond_id as usize].op else {
        return v;
    };
    let masked = if m.int_value(b) == Some(0) {
        a
    } else if m.int_value(a) == Some(0) {
        b
    } else {
        return v;
    };
    let V::Inst(and_id) = masked else { return v };
    let Op::Bin(Bin::And, x, y) = m.insts()[and_id as usize].op else {
        return v;
    };
    if m.int_value(x) == Some(0x7fff_ffff) || m.int_value(y) == Some(0x7fff_ffff) {
        f
    } else {
        v
    }
}

fn replace_all_uses(m: &mut Module, old: V, new: V) {
    let n = m.insts().len();
    for id in 0..n as u32 {
        m.remap_inst_operands(id, |v| if v == old { new } else { v });
    }
    for blk in m.blocks_mut() {
        if let Some(Term::CondBr(ref mut c, _, _)) = blk.term
            && *c == old
        {
            *c = new;
        }
    }
}

fn insert_before(m: &mut Module, block: usize, anchor_id: u32, new_ids: &[u32]) {
    let body = &mut m.blocks_mut()[block].body;
    if let Some(pos) = body.iter().position(|&id| id == anchor_id) {
        body.splice(pos..pos, new_ids.iter().copied());
    } else {
        body.extend_from_slice(new_ids);
    }
}

fn propagate_transparent_float_aliases(
    m: &Module,
    live_ids: &[u32],
    seed_map: &mut HashMap<u32, V>,
) {
    // Propagate float value identity through `bitcast float->i32`, `waveReadLaneFirst.i32`,
    // `bitcast i32->float`, and exact w32 `v_max_f32`/`v_min_f32` signed-zero `select` wrappers.
    let mut i32_aliases: HashMap<u32, V> = HashMap::new();
    let mut changed = true;
    while changed {
        changed = false;
        for &id in live_ids {
            match m.insts()[id as usize].op {
                Op::Cast(Cast::Bitcast, V::Inst(src)) => {
                    if let Some(&dt_root) = seed_map.get(&src)
                        && !i32_aliases.contains_key(&id)
                    {
                        i32_aliases.insert(id, dt_root);
                        changed = true;
                    } else if let Some(&dt_root) = i32_aliases.get(&src)
                        && !seed_map.contains_key(&id)
                    {
                        seed_map.insert(id, dt_root);
                        changed = true;
                    }
                }
                Op::Select(..) => {
                    if !seed_map.contains_key(&id)
                        && let V::Inst(inner) = unwrap_signed_zero_select(m, V::Inst(id))
                        && inner != id
                        && let Some(&dt_root) = seed_map.get(&inner)
                    {
                        seed_map.insert(id, dt_root);
                        changed = true;
                    }
                }
                Op::Call(..) => {
                    if let Some(V::Inst(src)) = is_wave_read_lane_first(m, id)
                        && let Some(&dt_root) = i32_aliases.get(&src)
                        && !i32_aliases.contains_key(&id)
                    {
                        i32_aliases.insert(id, dt_root);
                        changed = true;
                    }
                }
                _ => {}
            }
        }
    }
}

fn declare_dxop_unary_f32(m: &mut Module) -> u32 {
    let i32t = m.int(32);
    let f32t = m.float();
    let fty = m.func_ty(f32t, vec![i32t, f32t]);
    m.ptr(fty);
    let V::Func(fid) = m.function("dx.op.unary.f32", fty, Some(Attr::ReadNone), false) else {
        unreachable!()
    };
    fid
}

fn declare_dxop_binary_f32(m: &mut Module) -> u32 {
    let i32t = m.int(32);
    let f32t = m.float();
    let fty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
    m.ptr(fty);
    let V::Func(fid) = m.function("dx.op.binary.f32", fty, Some(Attr::ReadNone), false) else {
        unreachable!()
    };
    fid
}

/// Applies all 6 generic SMH continuous-`dt` reparameterization rules to a compute shader module.
/// Returns per-rule match counts; returns all zeros without modifying the module if no SMH
/// `dt_c = FMax(1/360, dt)` formula patterns match.
pub(crate) fn rewrite_smh_time_formulas(m: &mut Module) -> SmhReparamStats {
    let mut stats = SmhReparamStats::default();

    let (live_ids, block_of) = collect_live_insts(m);

    // -------------------------------------------------------------------------
    // Step 0: Locate `dt_c = FMax(1/360, dt)` and derive `inv_dt` & `inv_dt2`
    // -------------------------------------------------------------------------
    let mut dt_canonical: HashMap<u32, V> = HashMap::new(); // alias inst_id -> dominating FMax(1/360, dt) V
    for &id in &live_ids {
        if let Some((a, b)) = is_fmax(m, id)
            && (approx_f32(m, a, F32_1_OVER_360) || approx_f32(m, b, F32_1_OVER_360))
        {
            dt_canonical.insert(id, V::Inst(id));
        }
    }
    if dt_canonical.is_empty() {
        return stats;
    }
    // Propagate `dt_c` through w32 signed-zero `select` wrappers and `waveReadLaneFirst` while
    // keeping canonical `dt_v = V::Inst(fmax_id)` (which dominates all uses and is strictly > 0).
    propagate_transparent_float_aliases(m, &live_ids, &mut dt_canonical);

    let mut inv_dt_map: HashMap<u32, V> = HashMap::new(); // inv_dt inst -> dt_c V
    for &id in &live_ids {
        if let Some(V::Inst(dt_id)) = is_rcp_one(m, id)
            && let Some(&dt_v) = dt_canonical.get(&dt_id)
        {
            inv_dt_map.insert(id, dt_v);
        }
    }
    propagate_transparent_float_aliases(m, &live_ids, &mut inv_dt_map);

    let mut inv_dt2_map: HashMap<u32, V> = HashMap::new(); // inv_dt^2 inst -> dt_c V
    for &id in &live_ids {
        if let Some((V::Inst(a), V::Inst(b))) = is_fmul(m, id)
            && let Some(&dt_v) = inv_dt_map.get(&a)
            && inv_dt_map.contains_key(&b)
        {
            inv_dt2_map.insert(id, dt_v);
        }
    }
    propagate_transparent_float_aliases(m, &live_ids, &mut inv_dt2_map);

    // -------------------------------------------------------------------------
    // Rule 1: `Saturate(FMad(dt_c, -9.9, 1.165))` -> `(0.835 * s0)^(30 * dt_c)`
    // -------------------------------------------------------------------------
    let mut f1a_seeds: HashMap<u32, V> = HashMap::new(); // sat_id -> dt_v
    for &id in &live_ids {
        if let Some(V::Inst(fmad_id)) = is_saturate(m, id)
            && let Some((a, b, c)) = is_fmad(m, fmad_id)
            && approx_f32(m, c, F32_1_165)
        {
            let matched_dt = if let V::Inst(ai) = a
                && approx_f32(m, b, F32_NEG_9_9)
            {
                dt_canonical.get(&ai).copied()
            } else if let V::Inst(bi) = b
                && approx_f32(m, a, F32_NEG_9_9)
            {
                dt_canonical.get(&bi).copied()
            } else {
                None
            };
            if let Some(dt_v) = matched_dt {
                f1a_seeds.insert(id, dt_v);
            }
        }
    }
    if !f1a_seeds.is_empty() {
        let mut f1a_aliases = f1a_seeds.clone();
        propagate_transparent_float_aliases(m, &live_ids, &mut f1a_aliases);

        // Negated `f1a`: `fsub -0.0, f1a_alias` (used in `CS_SolvePerSplineConstraint` for `1 - f1a * s0`)
        let mut neg_f1a: HashMap<u32, V> = HashMap::new();
        for &id in &live_ids {
            if let Some((a, V::Inst(bi))) = is_fsub(m, id)
                && is_neg_zero(m, a)
                && let Some(&dt_v) = f1a_aliases.get(&bi)
            {
                neg_f1a.insert(id, dt_v);
            }
        }

        // Collect consumers grouped by `(block, s0, dt_v)`:
        // - `mul_ids`: `fmul(f1a, s0)` or `fmul(s0, f1a)`
        // - `one_minus_ids`: `FMad(-f1a, s0, 1.0)` or `FMad(s0, -f1a, 1.0)`
        struct FtlGroup {
            block: usize,
            s0: V,
            dt_v: V,
            mul_ids: Vec<u32>,
            one_minus_ids: Vec<u32>,
        }
        let mut groups: Vec<FtlGroup> = Vec::new();
        let mut group_idx: HashMap<(usize, V, V), usize> = HashMap::new();

        for &id in &live_ids {
            let Some(&blk) = block_of.get(&id) else {
                continue;
            };
            if let Some((a, b)) = is_fmul(m, id) {
                let hit = if let V::Inst(ai) = a
                    && let Some(&dt_v) = f1a_aliases.get(&ai)
                {
                    Some((b, dt_v))
                } else if let V::Inst(bi) = b
                    && let Some(&dt_v) = f1a_aliases.get(&bi)
                {
                    Some((a, dt_v))
                } else {
                    None
                };
                if let Some((s0, dt_v)) = hit {
                    let gi = *group_idx.entry((blk, s0, dt_v)).or_insert_with(|| {
                        let idx = groups.len();
                        groups.push(FtlGroup {
                            block: blk,
                            s0,
                            dt_v,
                            mul_ids: Vec::new(),
                            one_minus_ids: Vec::new(),
                        });
                        idx
                    });
                    groups[gi].mul_ids.push(id);
                }
            } else if let Some((a, b, c)) = is_fmad(m, id)
                && approx_f32(m, c, 1.0)
            {
                let hit = if let V::Inst(ai) = a
                    && let Some(&dt_v) = neg_f1a.get(&ai)
                {
                    Some((b, dt_v))
                } else if let V::Inst(bi) = b
                    && let Some(&dt_v) = neg_f1a.get(&bi)
                {
                    Some((a, dt_v))
                } else {
                    None
                };
                if let Some((s0, dt_v)) = hit {
                    let gi = *group_idx.entry((blk, s0, dt_v)).or_insert_with(|| {
                        let idx = groups.len();
                        groups.push(FtlGroup {
                            block: blk,
                            s0,
                            dt_v,
                            mul_ids: Vec::new(),
                            one_minus_ids: Vec::new(),
                        });
                        idx
                    });
                    groups[gi].one_minus_ids.push(id);
                }
            }
        }

        if !groups.is_empty() {
            let f32t = m.float();
            let i1t = m.int(1);
            let unary_fid = declare_dxop_unary_f32(m);
            let binary_fid = declare_dxop_binary_f32(m);
            let c_0835 = m.f32(F32_0_835.to_bits());
            let c_1e6 = m.f32(F32_1E_6.to_bits());
            let c_30 = m.f32(F32_30.to_bits());
            let c_0 = m.f32(0.0f32.to_bits());
            let c_1 = m.f32(1.0f32.to_bits());
            let op_fmax = m.i32(35);
            let op_log2 = m.i32(23);
            let op_exp2 = m.i32(21);
            let op_sat = m.i32(7);

            for g in groups {
                // Anchor right before the earliest consumer in `g.block`.
                let mut all_targets: HashSet<u32> = HashSet::new();
                all_targets.extend(g.mul_ids.iter().copied());
                all_targets.extend(g.one_minus_ids.iter().copied());
                let Some(anchor) = m.blocks()[g.block]
                    .body
                    .iter()
                    .copied()
                    .find(|id| all_targets.contains(id))
                else {
                    continue;
                };

                let base = m.push_detached(f32t, Op::Bin(Bin::Mul, c_0835, g.s0));
                let safe = m.push_detached(
                    f32t,
                    Op::Call(binary_fid, vec![op_fmax, V::Inst(base), c_1e6]),
                );
                let logb = m.push_detached(
                    f32t,
                    Op::Call(unary_fid, vec![op_log2, V::Inst(safe)]),
                );
                let t30 = m.push_detached(f32t, Op::Bin(Bin::Mul, c_30, g.dt_v));
                let prod = m.push_detached(f32t, Op::Bin(Bin::Mul, V::Inst(logb), V::Inst(t30)));
                let pow = m.push_detached(
                    f32t,
                    Op::Call(unary_fid, vec![op_exp2, V::Inst(prod)]),
                );
                let pow_cl = m.push_detached(
                    f32t,
                    Op::Call(unary_fid, vec![op_sat, V::Inst(pow)]),
                );
                let is_pos = m.push_detached(i1t, Op::Cmp(pred::OGT, V::Inst(base), c_1e6));
                let d_ftl = m.push_detached(
                    f32t,
                    Op::Select(V::Inst(is_pos), V::Inst(pow_cl), c_0),
                );
                let mut emitted = vec![base, safe, logb, t30, prod, pow, pow_cl, is_pos, d_ftl];

                let one_m_d_opt = if !g.one_minus_ids.is_empty() {
                    let one_m_d = m.push_detached(f32t, Op::Bin(Bin::Sub, c_1, V::Inst(d_ftl)));
                    emitted.push(one_m_d);
                    Some(V::Inst(one_m_d))
                } else {
                    None
                };

                insert_before(m, g.block, anchor, &emitted);
                for mid in g.mul_ids {
                    replace_all_uses(m, V::Inst(mid), V::Inst(d_ftl));
                }
                if let Some(one_m_d) = one_m_d_opt {
                    for oid in g.one_minus_ids {
                        replace_all_uses(m, V::Inst(oid), one_m_d);
                    }
                }
                stats.ftl_damping_exp += 1;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Rule 2: `Saturate(900.0 * (1.0 / inv_dt^2))` -> `Saturate(30.0 * dt_c)`
    // -------------------------------------------------------------------------
    let mut rule2_hits: Vec<(usize, u32, V)> = Vec::new();
    for &id in &live_ids {
        if let Some(V::Inst(mul_id)) = is_saturate(m, id)
            && let Some((a, b)) = is_fmul(m, mul_id)
        {
            let dt2_cand = if approx_f32(m, a, F32_900) {
                Some(b)
            } else if approx_f32(m, b, F32_900) {
                Some(a)
            } else {
                None
            };
            if let Some(V::Inst(dt2_id)) = dt2_cand
                && let Some(V::Inst(inv2_id)) = is_rcp_one(m, dt2_id)
                && let Some(&dt_v) = inv_dt2_map.get(&inv2_id)
                && let Some(&blk) = block_of.get(&id)
            {
                rule2_hits.push((blk, id, dt_v));
            }
        }
    }
    if !rule2_hits.is_empty() {
        let f32t = m.float();
        let unary_fid = declare_dxop_unary_f32(m);
        let c_30 = m.f32(F32_30.to_bits());
        let op_sat = m.i32(7);
        for (blk, sat_id, dt_v) in rule2_hits {
            let t30 = m.push_detached(f32t, Op::Bin(Bin::Mul, c_30, dt_v));
            let sat30 = m.push_detached(f32t, Op::Call(unary_fid, vec![op_sat, V::Inst(t30)]));
            insert_before(m, blk, sat_id, &[t30, sat30]);
            replace_all_uses(m, V::Inst(sat_id), V::Inst(sat30));
            stats.ftl_child_pull += 1;
        }
    }

    // -------------------------------------------------------------------------
    // Rule 3: `0.001 * Saturate((1/360) * inv_dt)` -> `0.001 / 12.0` (constant)
    // -------------------------------------------------------------------------
    let mut rule3_hits: Vec<u32> = Vec::new();
    for &id in &live_ids {
        if let Some((a, b)) = is_fmul(m, id) {
            let sat_cand = if approx_f32(m, a, F32_0_001) {
                Some(b)
            } else if approx_f32(m, b, F32_0_001) {
                Some(a)
            } else {
                None
            };
            if let Some(V::Inst(sat_id)) = sat_cand
                && let Some(V::Inst(m1_id)) = is_saturate(m, sat_id)
                && let Some((x, y)) = is_fmul(m, m1_id)
            {
                let is_inv_dt = (approx_f32(m, x, F32_1_OVER_360)
                    && matches!(y, V::Inst(yi) if inv_dt_map.contains_key(&yi)))
                    || (approx_f32(m, y, F32_1_OVER_360)
                        && matches!(x, V::Inst(xi) if inv_dt_map.contains_key(&xi)));
                if is_inv_dt {
                    rule3_hits.push(id);
                }
            }
        }
    }
    if !rule3_hits.is_empty() {
        let c_floor = m.f32(F32_BEND_FLOOR_30HZ.to_bits());
        for id in rule3_hits {
            replace_all_uses(m, V::Inst(id), c_floor);
            stats.bend_floor += 1;
        }
    }

    // -------------------------------------------------------------------------
    // Rule 4: `Saturate((120.0 * dt_c)^2)` -> `1.0`
    // -------------------------------------------------------------------------
    let mut rule4_hits: Vec<u32> = Vec::new();
    for &id in &live_ids {
        if let Some(V::Inst(sq_id)) = is_saturate(m, id)
            && let Some((V::Inst(a), V::Inst(b))) = is_fmul(m, sq_id)
            && a == b
            && let Some((x, y)) = is_fmul(m, a)
        {
            let is_120_dt = (approx_f32(m, x, F32_120)
                && matches!(y, V::Inst(yi) if dt_canonical.contains_key(&yi)))
                || (approx_f32(m, y, F32_120)
                    && matches!(x, V::Inst(xi) if dt_canonical.contains_key(&xi)));
            if is_120_dt {
                rule4_hits.push(id);
            }
        }
    }
    if !rule4_hits.is_empty() {
        let c_one = m.f32(1.0f32.to_bits());
        for id in rule4_hits {
            replace_all_uses(m, V::Inst(id), c_one);
            stats.bend_120_cliff += 1;
        }
    }

    // -------------------------------------------------------------------------
    // Rule 5: `FMad(15.0 * (hi - lo), dt_c, lo)` -> `1.0`
    //   where `lo = FMax(0, FMad(u, -0.6/255, 0.8))`, `hi = FMin(2, FMad(u, +0.6/255, 1.2))`
    //   (each optionally wrapped in a w32 signed-zero `select`).
    // -------------------------------------------------------------------------
    let match_lo_u = |m: &Module, v: V| -> Option<V> {
        let V::Inst(id) = unwrap_signed_zero_select(m, v) else {
            return None;
        };
        let (a, b) = is_fmax(m, id)?;
        let fmad_v = if approx_f32(m, a, 0.0) {
            b
        } else if approx_f32(m, b, 0.0) {
            a
        } else {
            return None;
        };
        let V::Inst(fid) = fmad_v else { return None };
        let (ma, mb, mc) = is_fmad(m, fid)?;
        if !approx_f32(m, mc, F32_0_8) {
            return None;
        }
        if approx_f32(m, mb, -F32_0_6_OVER_255) {
            Some(ma)
        } else if approx_f32(m, ma, -F32_0_6_OVER_255) {
            Some(mb)
        } else {
            None
        }
    };
    let match_hi_u = |m: &Module, v: V| -> Option<V> {
        let V::Inst(id) = unwrap_signed_zero_select(m, v) else {
            return None;
        };
        let (a, b) = is_fmin(m, id)?;
        let fmad_v = if approx_f32(m, a, 2.0) {
            b
        } else if approx_f32(m, b, 2.0) {
            a
        } else {
            return None;
        };
        let V::Inst(fid) = fmad_v else { return None };
        let (ma, mb, mc) = is_fmad(m, fid)?;
        if !approx_f32(m, mc, F32_1_2) {
            return None;
        }
        if approx_f32(m, mb, F32_0_6_OVER_255) {
            Some(ma)
        } else if approx_f32(m, ma, F32_0_6_OVER_255) {
            Some(mb)
        } else {
            None
        }
    };

    let mut rule5_hits: Vec<u32> = Vec::new();
    for &id in &live_ids {
        if let Some((a, b, c)) = is_fmad(m, id)
            && let Some(u_lo) = match_lo_u(m, c)
        {
            let mul15_cand = if matches!(b, V::Inst(bi) if dt_canonical.contains_key(&bi)) {
                Some(a)
            } else if matches!(a, V::Inst(ai) if dt_canonical.contains_key(&ai)) {
                Some(b)
            } else {
                None
            };
            if let Some(V::Inst(m15_id)) = mul15_cand
                && let Some((ma, mb)) = is_fmul(m, m15_id)
            {
                let diff_cand = if approx_f32(m, ma, F32_15) {
                    Some(mb)
                } else if approx_f32(m, mb, F32_15) {
                    Some(ma)
                } else {
                    None
                };
                if let Some(V::Inst(diff_id)) = diff_cand
                    && let Some((hi_v, lo_v)) = is_fsub(m, diff_id)
                    && lo_v == c
                    && match_hi_u(m, hi_v) == Some(u_lo)
                {
                    rule5_hits.push(id);
                }
            }
        }
    }
    if !rule5_hits.is_empty() {
        let c_one = m.f32(1.0f32.to_bits());
        for id in rule5_hits {
            replace_all_uses(m, V::Inst(id), c_one);
            stats.rest_pose_15dt += 1;
        }
    }

    // -------------------------------------------------------------------------
    // Rule 6: `FMad(0.05, inv_dt, 10.0 + uitofp(iters))` -> `1.5 + (10.0 + uitofp(iters))`
    // -------------------------------------------------------------------------
    let mut rule6_hits: Vec<(usize, u32, V)> = Vec::new();
    for &id in &live_ids {
        if let Some((a, b, c)) = is_fmad(m, id) {
            let has_005_inv = (approx_f32(m, a, F32_0_05)
                && matches!(b, V::Inst(bi) if inv_dt_map.contains_key(&bi)))
                || (approx_f32(m, b, F32_0_05)
                    && matches!(a, V::Inst(ai) if inv_dt_map.contains_key(&ai)));
            if has_005_inv
                && let V::Inst(cid) = c
                && let Some((xa, xb)) = is_fadd(m, cid)
            {
                let other = if approx_f32(m, xa, F32_10) {
                    Some(xb)
                } else if approx_f32(m, xb, F32_10) {
                    Some(xa)
                } else {
                    None
                };
                let is_uitofp = matches!(
                    other,
                    Some(V::Inst(oi)) if matches!(m.insts()[oi as usize].op, Op::Cast(Cast::UiToFp, _))
                );
                if is_uitofp && let Some(&blk) = block_of.get(&id) {
                    rule6_hits.push((blk, id, c));
                }
            }
        }
    }
    if !rule6_hits.is_empty() {
        let f32t = m.float();
        let c_1_5 = m.f32(F32_1_5.to_bits());
        for (blk, fmad_id, base_c) in rule6_hits {
            let add_id = m.push_detached(f32t, Op::Bin(Bin::Add, c_1_5, base_c));
            insert_before(m, blk, fmad_id, &[add_id]);
            replace_all_uses(m, V::Inst(fmad_id), V::Inst(add_id));
            stats.est_start_005 += 1;
        }
    }

    stats
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::opt::ALL;
    use crate::emit::shader::Shader;

    fn make_base_cs() -> (Shader, usize, V, V, V) {
        let mut s = Shader::new(false);
        s.threads = Some([32, 1, 1]);
        s.user_data = 4;
        let b = s.entry;
        let ud = s.user_data_handle();
        let row0 = s.m.i32(0);
        let cb = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[ud, row0]);
        let raw_dt_i = s.m.extract(b, cb, 0);
        let raw_s0_i = s.m.extract(b, cb, 1);
        let raw_u_i = s.m.extract(b, cb, 2);
        let raw_dt = s.m.cast(b, Cast::Bitcast, raw_dt_i, s.t.f32);
        let raw_s0 = s.m.cast(b, Cast::Bitcast, raw_s0_i, s.t.f32);
        (s, b, raw_dt, raw_s0, raw_u_i)
    }

    fn store_f32(s: &mut Shader, b: usize, off: u32, val: V) {
        let uav = s.root_uav_handle(0);
        let off_v = s.m.i32(off);
        let undef = s.m.undef(s.t.i32);
        let mask = s.m.i8(1);
        let align = s.m.i32(4);
        let bits = s.m.cast(b, Cast::Bitcast, val, s.t.i32);
        let void = s.t.void;
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[uav, off_v, undef, bits, undef, undef, undef, mask, align],
        );
    }

    #[test]
    fn rewrites_all_6_smh_rules_and_keeps_valid_dxil() {
        let (mut s, b, raw_dt, s0, raw_u_i) = make_base_cs();
        let f32t = s.t.f32;
        let c_1_360 = s.m.f32(0x3b36_0b61);
        let c_1 = s.m.f32(1.0f32.to_bits());
        let c_neg_9_9 = s.m.f32(0xc11e_6667);
        let c_1_165 = s.m.f32(0x3f95_1eb8);
        let c_neg0 = s.m.f32(0x8000_0000);
        let c_900 = s.m.f32(900.0f32.to_bits());
        let c_001 = s.m.f32(0x3a83_126f);
        let c_120 = s.m.f32(120.0f32.to_bits());
        let c_0 = s.m.f32(0.0f32.to_bits());
        let c_2 = s.m.f32(2.0f32.to_bits());
        let c_08 = s.m.f32(0x3f4c_cccd);
        let c_12 = s.m.f32(0x3f99_999a);
        let c_n06 = s.m.f32(0xbb1a_33cf);
        let c_p06 = s.m.f32(0x3b1a_33cf);
        let c_15 = s.m.f32(15.0f32.to_bits());
        let c_005 = s.m.f32(0x3d4c_cccd);
        let c_10 = s.m.f32(10.0f32.to_bits());

        // dt_c = FMax(1/360, raw_dt); inv_dt = 1/dt_c; inv_dt2 = inv_dt^2
        let dt_c = s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[c_1_360, raw_dt]);
        let inv_dt = s.m.bin(b, Bin::SDiv, c_1, dt_c);
        let inv_dt2 = s.m.bin(b, Bin::Mul, inv_dt, inv_dt);

        // Rule 1: f1a = Saturate(FMad(dt_c, -9.9, 1.165)), both `f1a * s0` and `FMad(-f1a, s0, 1.0)`
        let f1a_raw = s.op(b, "tertiary.f32", Attr::ReadNone, f32t, 46, &[dt_c, c_neg_9_9, c_1_165]);
        let f1a = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[f1a_raw]);
        let d_ftl = s.m.bin(b, Bin::Mul, f1a, s0);
        let neg_f1a = s.m.bin(b, Bin::Sub, c_neg0, f1a);
        let one_m_d = s.op(b, "tertiary.f32", Attr::ReadNone, f32t, 46, &[neg_f1a, s0, c_1]);

        // Rule 2: Saturate(900 * (1 / inv_dt2))
        let dt2 = s.m.bin(b, Bin::SDiv, c_1, inv_dt2);
        let m900 = s.m.bin(b, Bin::Mul, c_900, dt2);
        let f1b = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[m900]);

        // Rule 3: 0.001 * Saturate((1/360) * inv_dt)
        let r3_in = s.m.bin(b, Bin::Mul, c_1_360, inv_dt);
        let r3_sat = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[r3_in]);
        let bend_floor = s.m.bin(b, Bin::Mul, c_001, r3_sat);

        // Rule 4: Saturate((120 * dt_c)^2)
        let m120 = s.m.bin(b, Bin::Mul, c_120, dt_c);
        let sq120 = s.m.bin(b, Bin::Mul, m120, m120);
        let f120 = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[sq120]);

        // Rule 5: FMad(15 * (hi - lo), dt_c, lo)
        let u_f = s.m.cast(b, Cast::UiToFp, raw_u_i, f32t);
        let lo_raw = s.op(b, "tertiary.f32", Attr::ReadNone, f32t, 46, &[u_f, c_n06, c_08]);
        let hi_raw = s.op(b, "tertiary.f32", Attr::ReadNone, f32t, 46, &[u_f, c_p06, c_12]);
        let lo = s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[c_0, lo_raw]);
        let hi = s.op(b, "binary.f32", Attr::ReadNone, f32t, 36, &[c_2, hi_raw]);
        let diff = s.m.bin(b, Bin::Sub, hi, lo);
        let m15 = s.m.bin(b, Bin::Mul, c_15, diff);
        let r5 = s.op(b, "tertiary.f32", Attr::ReadNone, f32t, 46, &[m15, dt_c, lo]);

        // Rule 6: FMad(0.05, inv_dt, 10.0 + uitofp(u))
        let add10 = s.m.bin(b, Bin::Add, c_10, u_f);
        let r6 = s.op(b, "tertiary.f32", Attr::ReadNone, f32t, 46, &[c_005, inv_dt, add10]);

        store_f32(&mut s, b, 0, d_ftl);
        store_f32(&mut s, b, 4, one_m_d);
        store_f32(&mut s, b, 8, f1b);
        store_f32(&mut s, b, 12, bend_floor);
        store_f32(&mut s, b, 16, f120);
        store_f32(&mut s, b, 20, r5);
        store_f32(&mut s, b, 24, r6);
        s.m.terminate(b, Term::Ret);

        s.m.optimise(ALL);
        let st = rewrite_smh_time_formulas(&mut s.m);
        assert_eq!(st.ftl_damping_exp, 1);
        assert_eq!(st.ftl_child_pull, 1);
        assert_eq!(st.bend_floor, 1);
        assert_eq!(st.bend_120_cliff, 1);
        assert_eq!(st.rest_pose_15dt, 1);
        assert_eq!(st.est_start_005, 1);

        s.m.optimise(ALL);
        // Verify old 30 Hz constants (-9.9, 900.0, 120.0, 15.0, 0.05) are dead & gone from live body.
        let body_consts: Vec<u32> = s.m.blocks()[b]
            .body
            .iter()
            .flat_map(|&id| {
                let mut out = Vec::new();
                match &s.m.insts()[id as usize].op {
                    Op::Bin(_, x, y) => {
                        for &v in &[x, y] {
                            if let Some(bits) = s.m.float_bits(*v) {
                                out.push(bits);
                            }
                        }
                    }
                    Op::Call(_, args) => {
                        for &v in args {
                            if let Some(bits) = s.m.float_bits(v) {
                                out.push(bits);
                            }
                        }
                    }
                    _ => {}
                }
                out
            })
            .collect();
        for forbidden in [0xc11e_6667u32, 900.0f32.to_bits(), 120.0f32.to_bits(), 15.0f32.to_bits(), 0x3d4c_cccd] {
            assert!(
                !body_consts.contains(&forbidden),
                "stale 30 Hz constant {forbidden:#x} must be DCE'd"
            );
        }

        // Validate emitted DXIL with Windows SDK dxil.dll when present.
        let mut dxil = s.finish();
        #[cfg(windows)]
        if let Some(mut v) = crate::emit::validator::Validator::default_path()
            .and_then(|p| crate::emit::validator::Validator::load(Some(&p)).ok())
        {
            v.validate(&mut dxil).expect("rewritten SMH DXIL must pass dxil.dll validation");
        }
    }

    #[test]
    fn non_smh_shader_is_untouched() {
        let (mut s, b, raw_dt, s0, _) = make_base_cs();
        let f32t = s.t.f32;
        // Different clamp (1/60 instead of 1/360) -> must NOT match any SMH rule!
        let c_1_60 = s.m.f32((1.0f32 / 60.0).to_bits());
        let c_neg_9_9 = s.m.f32(0xc11e_6667);
        let c_1_165 = s.m.f32(0x3f95_1eb8);
        let dt_c = s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[c_1_60, raw_dt]);
        let f1a_raw = s.op(b, "tertiary.f32", Attr::ReadNone, f32t, 46, &[dt_c, c_neg_9_9, c_1_165]);
        let f1a = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[f1a_raw]);
        let prod = s.m.bin(b, Bin::Mul, f1a, s0);
        store_f32(&mut s, b, 0, prod);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(ALL);
        let st = rewrite_smh_time_formulas(&mut s.m);
        assert_eq!(st.total(), 0, "non-SMH shader must have 0 matches");
    }

    #[test]
    fn reparameterized_formulas_anchor_exact_at_30hz_and_stay_bounded() {
        let dt30 = 1.0f64 / 30.0;
        // Rule 1: d_ftl at dt=1/30 matches 0.835 * s0; semigroup exact across 30/60/120/144 fps
        for s0 in [0.0f64, 0.25, 0.6, 0.85, 1.0] {
            let base = 0.835 * s0;
            let eval_r1 = |dt: f64| -> f64 {
                if base > 1e-6 {
                    (base.max(1e-6).log2() * (30.0 * dt)).exp2().clamp(0.0, 1.0)
                } else {
                    0.0
                }
            };
            assert!((eval_r1(dt30) - base).abs() < 1e-6);
            if base > 1e-6 {
                for n in [2u32, 3, 4, 5, 8] {
                    let per_step = eval_r1(dt30 / (n as f64));
                    assert!((per_step.powi(n as i32) - base).abs() < 1e-6);
                    assert!((0.0..=1.0).contains(&per_step));
                }
            }
        }
        // Rule 2: saturate(30 * dt) == 1.0 at dt=1/30, monotonic in [0, 1]
        assert!(((30.0 * dt30).clamp(0.0, 1.0) - 1.0).abs() < 1e-9);
        assert!(((30.0f64 * (1.0 / 60.0)).clamp(0.0, 1.0) - 0.5).abs() < 1e-9);
        assert!(((30.0f64 * (1.0 / 120.0)).clamp(0.0, 1.0) - 0.25).abs() < 1e-9);
        // Rule 3: constant compliance floor matches original 0.001 * ((1/360)/dt) at dt=1/30
        let orig_r3_30 = 0.001 * ((1.0 / 360.0) / dt30).clamp(0.0, 1.0);
        assert!(((F32_BEND_FLOOR_30HZ as f64) - orig_r3_30).abs() < 1e-9);
        // Rule 5: original 15*dt formula equals 1.0 at dt=1/30 for ALL u in 0..=255
        for u in 0..=255u32 {
            let uf = u as f64;
            let lo = (0.8 - (0.6 / 255.0) * uf).max(0.0);
            let hi = (1.2 + (0.6 / 255.0) * uf).min(2.0);
            let orig_30 = lo + 15.0 * (hi - lo) * dt30;
            assert!((orig_30 - 1.0).abs() < 1e-9, "u={u}: orig_30={orig_30}");
        }
        // Rule 6: 0.05 / (1/30) == 1.5
        assert!((0.05 / dt30 - 1.5).abs() < 1e-9);
    }
}
