//! Offline generic SSA pattern-matching rewrite for 3D wind-field wake velocity injection:
//! scales unweighted per-dispatch average wake accumulation
//!   `vel_new.xyz = clamp(vel_old.xyz + sum_wake.xyz * (1.0 / float(cnt)), -maxW, +maxW)`
//!   `vel_new.w   = 1.0`
//! on 3D `RWTexture3D` velocity volumes (e.g., `WindNew:CS_ApplyAeroWakesToWindField`) by the
//! shader's paired per-frame `dt` root constant (`cb0[2].w`, anchored at 30 Hz `dt = 1/30 s`):
//!   `dt_valid = (dt > 0.0)`  (ordered: false for `<= 0.0` and `NaN`)
//!   `dt_pos   = dt_valid ? dt : 0.0`
//!   `scale    = min(dt_pos * 30.0, 2.0)`
//!   `eff_inv  = (1.0 / float(cnt)) * scale`
//!   `vel_new.xyz = clamp(vel_old.xyz + sum_wake.xyz * eff_inv, -maxW, +maxW)`
//!   `vel_new.w   = dt_valid ? 1.0 : vel_old.w`
//!
//! Runs offline inside `gfx10_dxil` after `Module::optimise` (before bitcode emission and
//! `dxil.dll` validation/signing), covering both Wave64 and Wave32 targets identically with
//! ZERO shader-hash hardcoding and ZERO runtime shader translation.
//!
//! Guarantees:
//! - Exact 30 Hz anchor (`dt == 1/30 s = 0x3d088889`): `dt_pos * 30.0 == 1.0f` (0 ULP),
//!   `eff_inv == 1.0 / float(cnt)` (0 ULP), `vel_new.w == 1.0f` (0 ULP).
//! - Pause / invalid `dt` (`dt <= 0.0` or `NaN`): `scale == 0.0f`, `eff_inv == 0.0f`,
//!   `vel_new.xyz == clamp(vel_old.xyz, -maxW, +maxW)`, `vel_new.w == vel_old.w` (zero drift).
//! - Hitch clamp (`dt > 1/15 s`): `scale <= 2.0f` prevents velocity spikes after stalls.
//! - Conserves per-second wake impulse across 30 / 45 / 60 / 90 / 120+ fps.

use std::collections::HashMap;

use super::bitcode::{Attr, Bin, Cast, Const, Module, Op, Term, TypeDef, V, pred};

const F32_RATE_30HZ: f32 = 30.0;
const F32_MAX_SCALE: f32 = 2.0;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WindWakeDtStats {
    pub sites_rewritten: u32,
}

#[inline]
fn approx_f32(m: &Module, v: V, target: f32) -> bool {
    let Some(bits) = m.float_bits(v) else {
        return false;
    };
    let f = f32::from_bits(bits);
    f.is_finite() && (f - target).abs() <= 1.0e-6 * target.abs().max(1.0)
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

fn agg_const_ints(m: &Module, v: V) -> Option<Vec<i64>> {
    let V::Const(ci) = v else {
        return None;
    };
    let Const::Aggregate(ref elems) = m.consts().get(ci as usize)?.1 else {
        return None;
    };
    let mut out = Vec::with_capacity(elems.len());
    for &ec in elems {
        out.push(m.int_value(V::Const(ec))?);
    }
    Some(out)
}

/// Returns `true` iff `handle` is `annotateHandle(..., ResourceProperties { 4100, _ })` (`RWTexture3D`).
fn is_rw_texture3d_handle(m: &Module, handle: V) -> bool {
    let V::Inst(id) = handle else {
        return false;
    };
    let Some((suf, code, args)) = call_dxop(m, id) else {
        return false;
    };
    if suf != "annotateHandle" || code != 216 || args.len() < 3 {
        return false;
    }
    let Some(props) = agg_const_ints(m, args[2]) else {
        return false;
    };
    props.first().copied() == Some(4100)
}

/// Returns `true` iff `handle` is root `cb0` (`CBuffer`, bind `{0, 0, 0, 2}`) with size `>= 48` B.
fn is_cb0_ge_48b(m: &Module, handle: V) -> bool {
    let V::Inst(ann_id) = handle else {
        return false;
    };
    let Some((suf, code, args)) = call_dxop(m, ann_id) else {
        return false;
    };
    if suf != "annotateHandle" || code != 216 || args.len() < 3 {
        return false;
    }
    let Some(props) = agg_const_ints(m, args[2]) else {
        return false;
    };
    if props.len() < 2 || props[0] != 13 {
        return false;
    }
    let size = props[1] as u32;
    if size != u32::MAX && size < 48 {
        return false;
    }
    let V::Inst(bind_id) = args[1] else {
        return false;
    };
    let Some((bsuf, bcode, bargs)) = call_dxop(m, bind_id) else {
        return false;
    };
    if bsuf != "createHandleFromBinding" || bcode != 217 || bargs.len() < 4 {
        return false;
    }
    let Some(res_bind) = agg_const_ints(m, bargs[1]) else {
        return false;
    };
    res_bind.len() == 4 && res_bind[0] == 0 && res_bind[1] == 0 && res_bind[2] == 0 && res_bind[3] == 2
}

/// Returns `true` iff `val` is a non-undef `i32` SSA value or constant.
fn is_valid_i32(m: &Module, val: V) -> bool {
    let ty = m.type_of(val);
    if m.types()[Module::ty_id(ty) as usize] != TypeDef::Int(32) {
        return false;
    }
    !matches!(val, V::Const(ci) if matches!(m.consts()[ci as usize].1, Const::Undef))
}

/// Checks `id` is `fdiv 1.0, (uitofp i32 %cnt to float)` (unweighted `1/cnt` average).
fn is_inv_uint_count(m: &Module, id: u32) -> bool {
    let (num, den) = match m.insts().get(id as usize).map(|i| &i.op) {
        Some(&Op::Bin(Bin::SDiv, a, b)) => (a, b),
        _ => return false,
    };
    if !approx_f32(m, num, 1.0) {
        return false;
    }
    let V::Inst(cast_id) = den else {
        return false;
    };
    matches!(
        m.insts().get(cast_id as usize).map(|i| &i.op),
        Some(Op::Cast(Cast::UiToFp, _)) | Some(Op::Cast(Cast::SiToFp, _))
    )
}

/// Traces `v` backward through clamp ops (`FMin`, `FMax`, `Select`, `Bitcast`) up to `depth` steps
/// to find the unique `dx.op.tertiary.f32(FMad=46, a, b, vel_old_lane)` whose `c` operand is
/// `extractvalue(load_id, expected_lane)` and one of `(a, b)` is `is_inv_uint_count`.
/// Returns `(fmad_id, inv_cnt_id)`.
fn trace_clamped_fmad(
    m: &Module,
    v: V,
    load_id: u32,
    expected_lane: u32,
    depth: u8,
) -> Option<(u32, u32)> {
    if depth == 0 {
        return None;
    }
    let V::Inst(id) = v else {
        return None;
    };
    // Direct hit: FMad(sum_i, inv_cnt, vel_old_i)
    if let Some((suf, code, args)) = call_dxop(m, id)
        && suf == "tertiary.f32"
        && code == 46
        && args.len() == 4
    {
        if let V::Inst(ext_id) = args[3]
            && matches!(m.insts()[ext_id as usize].op, Op::Extract(V::Inst(lid), lane) if lid == load_id && lane == expected_lane)
        {
            if let V::Inst(b_id) = args[2]
                && is_inv_uint_count(m, b_id)
            {
                return Some((id, b_id));
            }
            if let V::Inst(a_id) = args[1]
                && is_inv_uint_count(m, a_id)
            {
                return Some((id, a_id));
            }
        }
        return None;
    }
    // Step through symmetric clamp ops: FMin (36), FMax (35), Select (NaN-safe clamp wrapper).
    match m.insts()[id as usize].op {
        Op::Select(_, t, f) => {
            let rt = trace_clamped_fmad(m, t, load_id, expected_lane, depth - 1);
            let rf = trace_clamped_fmad(m, f, load_id, expected_lane, depth - 1);
            match (rt, rf) {
                (Some(a), Some(b)) if a == b => Some(a),
                _ => None,
            }
        }
        Op::Cast(Cast::Bitcast, inner) => {
            trace_clamped_fmad(m, inner, load_id, expected_lane, depth - 1)
        }
        _ => {
            let (suf, code, args) = call_dxop(m, id)?;
            if suf == "binary.f32" && (code == 35 || code == 36) && args.len() == 3 {
                let ra = trace_clamped_fmad(m, args[1], load_id, expected_lane, depth - 1);
                let rb = trace_clamped_fmad(m, args[2], load_id, expected_lane, depth - 1);
                match (ra, rb) {
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (Some(a), Some(b)) if a == b => Some(a),
                    _ => None,
                }
            } else {
                None
            }
        }
    }
}

fn compute_dominators(m: &Module) -> Vec<Vec<u64>> {
    let n = m.blocks().len();
    let words = n.div_ceil(64).max(1);
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (bi, blk) in m.blocks().iter().enumerate() {
        match blk.term {
            Some(Term::Br(t)) if t < n => {
                succs[bi].push(t);
                preds[t].push(bi);
            }
            Some(Term::CondBr(_, t, f)) => {
                if t < n {
                    succs[bi].push(t);
                    preds[t].push(bi);
                }
                if f < n && f != t {
                    succs[bi].push(f);
                    preds[f].push(bi);
                }
            }
            _ => {}
        }
    }
    let mut reachable = vec![false; n];
    if n > 0 {
        let mut stack = vec![0usize];
        reachable[0] = true;
        while let Some(b) = stack.pop() {
            for &s in &succs[b] {
                if !reachable[s] {
                    reachable[s] = true;
                    stack.push(s);
                }
            }
        }
    }
    let mut all_reach = vec![0u64; words];
    for (bi, &r) in reachable.iter().enumerate() {
        if r {
            all_reach[bi / 64] |= 1u64 << (bi % 64);
        }
    }
    let mut dom: Vec<Vec<u64>> = vec![vec![0u64; words]; n];
    if n > 0 {
        dom[0][0] = 1;
        for bi in 1..n {
            if reachable[bi] {
                dom[bi].clone_from(&all_reach);
            }
        }
    }
    let mut tmp = vec![0u64; words];
    let mut changed = true;
    while changed {
        changed = false;
        for bi in 1..n {
            if !reachable[bi] {
                continue;
            }
            let mut first = true;
            for &p in &preds[bi] {
                if !reachable[p] {
                    continue;
                }
                if first {
                    tmp.clone_from(&dom[p]);
                    first = false;
                } else {
                    for w in 0..words {
                        tmp[w] &= dom[p][w];
                    }
                }
            }
            if first {
                tmp.fill(0);
            }
            tmp[bi / 64] |= 1u64 << (bi % 64);
            if tmp != dom[bi] {
                dom[bi].clone_from(&tmp);
                changed = true;
            }
        }
    }
    dom
}

#[inline]
fn dominates(dom: &[Vec<u64>], a: usize, b: usize) -> bool {
    (dom[b][a / 64] & (1u64 << (a % 64))) != 0
}

fn insert_before(m: &mut Module, block: usize, anchor_id: u32, new_ids: &[u32]) {
    let body = &mut m.blocks_mut()[block].body;
    if let Some(pos) = body.iter().position(|&id| id == anchor_id) {
        body.splice(pos..pos, new_ids.iter().copied());
    } else {
        body.extend_from_slice(new_ids);
    }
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

struct WakeSite {
    block: usize,
    store_id: u32,
    load_id: u32,
    inv_cnt_id: u32,
    fmad_ids: [u32; 3],
    first_fmad_id: u32,
    cb2_load_id: u32,
}

/// Rewrites unweighted 3D `RWTexture3D` average-wake accumulation (`vel_old + sum_wake / cnt`)
/// to scale the per-dispatch increment by `min(max(dt, 0.0) * 30.0, 2.0)` using the shader's
/// paired `cb0[2].w` `dt` root constant, and guards the `.w = 1.0` presence write when `dt <= 0`.
pub(crate) fn rewrite_windnew_wake_dt(m: &mut Module) -> WindWakeDtStats {
    let mut stats = WindWakeDtStats::default();
    if m.blocks().is_empty() {
        return stats;
    }

    // Collect instruction block/position map and all live `cbufferLoadLegacy.i32(cb0, 2)` loads
    // whose lane 2 is used in an integer comparison (paired count + dt root constants).
    let mut pos_map: HashMap<u32, (usize, usize)> = HashMap::with_capacity(m.insts().len());
    let mut cb2_loads: Vec<(usize, usize, u32)> = Vec::new();
    let mut lane2_extracts: HashMap<u32, u32> = HashMap::new(); // ext_id -> cb2_load_id
    let mut cmp_used_cb2: HashMap<u32, bool> = HashMap::new();

    for (bi, blk) in m.blocks().iter().enumerate() {
        for (pi, &id) in blk.phis.iter().enumerate() {
            pos_map.insert(id, (bi, pi));
        }
        let base = blk.phis.len();
        for (si, &id) in blk.body.iter().enumerate() {
            pos_map.insert(id, (bi, base + si));
            if let Some((suf, code, args)) = call_dxop(m, id)
                && suf == "cbufferLoadLegacy.i32"
                && code == 59
                && args.len() == 3
                && is_cb0_ge_48b(m, args[1])
                && m.int_value(args[2]) == Some(2)
            {
                cb2_loads.push((bi, base + si, id));
            }
        }
    }
    if cb2_loads.is_empty() {
        return stats;
    }
    for blk in m.blocks() {
        for &id in &blk.body {
            if let Op::Extract(V::Inst(src), 2) = m.insts()[id as usize].op
                && cb2_loads.iter().any(|&(_, _, cid)| cid == src)
            {
                lane2_extracts.insert(id, src);
            }
        }
    }
    for blk in m.blocks() {
        for &id in &blk.body {
            if let Op::Cmp(_, a, b) = m.insts()[id as usize].op {
                for v in [a, b] {
                    if let V::Inst(eid) = v
                        && let Some(&cid) = lane2_extracts.get(&eid)
                    {
                        cmp_used_cb2.insert(cid, true);
                    }
                }
            }
        }
    }
    cb2_loads.retain(|&(_, _, cid)| cmp_used_cb2.get(&cid).copied().unwrap_or(false));
    if cb2_loads.is_empty() {
        return stats;
    }

    let dom = compute_dominators(m);
    let mut sites: Vec<WakeSite> = Vec::new();

    for (bi, blk) in m.blocks().iter().enumerate() {
        // Index `textureLoad.f32` on `RWTexture3D` in this block by (handle, cx, cy, cz).
        let mut loads_in_blk: Vec<(u32, V, V, V, V)> = Vec::new();
        for &id in &blk.body {
            let Some((suf, code, args)) = call_dxop(m, id) else {
                continue;
            };
            if suf == "textureLoad.f32"
                && code == 66
                && args.len() >= 6
                && is_rw_texture3d_handle(m, args[1])
                && is_valid_i32(m, args[3])
                && is_valid_i32(m, args[4])
                && is_valid_i32(m, args[5])
            {
                loads_in_blk.push((id, args[1], args[3], args[4], args[5]));
            }
            if suf != "textureStore.f32" || code != 67 || args.len() != 10 {
                continue;
            }
            let (handle, cx, cy, cz) = (args[1], args[2], args[3], args[4]);
            let (v0, v1, v2, v3, mask) = (args[5], args[6], args[7], args[8], args[9]);
            if !is_rw_texture3d_handle(m, handle)
                || !is_valid_i32(m, cx)
                || !is_valid_i32(m, cy)
                || !is_valid_i32(m, cz)
                || !approx_f32(m, v3, 1.0)
                || m.int_value(mask) != Some(15)
            {
                continue;
            }
            // Find matching `textureLoad` on the exact same (handle, cx, cy, cz).
            let Some(&(load_id, _, _, _, _)) = loads_in_blk
                .iter()
                .rev()
                .find(|&&(_, lh, lcx, lcy, lcz)| lh == handle && lcx == cx && lcy == cy && lcz == cz)
            else {
                continue;
            };
            let Some((f0, inv0)) = trace_clamped_fmad(m, v0, load_id, 0, 8) else {
                continue;
            };
            let Some((f1, inv1)) = trace_clamped_fmad(m, v1, load_id, 1, 8) else {
                continue;
            };
            let Some((f2, inv2)) = trace_clamped_fmad(m, v2, load_id, 2, 8) else {
                continue;
            };
            if inv0 != inv1 || inv1 != inv2 || f0 == f1 || f1 == f2 || f0 == f2 {
                continue;
            }
            // Ensure all 3 FMads and `inv_cnt` reside in this block, with `inv_cnt` before all 3 FMads.
            let (Some(&(b0, p0)), Some(&(b1, p1)), Some(&(b2, p2)), Some(&(bi_inv, p_inv))) = (
                pos_map.get(&f0),
                pos_map.get(&f1),
                pos_map.get(&f2),
                pos_map.get(&inv0),
            ) else {
                continue;
            };
            if b0 != bi || b1 != bi || b2 != bi || bi_inv != bi {
                continue;
            }
            let first_fmad_id = [(f0, p0), (f1, p1), (f2, p2)]
                .into_iter()
                .min_by_key(|&(_, p)| p)
                .unwrap()
                .0;
            let first_fmad_pos = p0.min(p1).min(p2);
            if p_inv >= first_fmad_pos {
                continue;
            }
            // Find a dominating `cb0[2]` load.
            let Some(&(_, _, cb2_load_id)) = cb2_loads.iter().find(|&&(cb_b, cb_p, _)| {
                if cb_b == bi {
                    cb_p < first_fmad_pos
                } else {
                    dominates(&dom, cb_b, bi)
                }
            }) else {
                continue;
            };
            sites.push(WakeSite {
                block: bi,
                store_id: id,
                load_id,
                inv_cnt_id: inv0,
                fmad_ids: [f0, f1, f2],
                first_fmad_id,
                cb2_load_id,
            });
        }
    }

    if sites.is_empty() {
        return stats;
    }

    let binary_fn = declare_dxop_binary_f32(m);
    let i32t = m.int(32);
    let f32t = m.float();
    let i1t = m.int(1);

    let op_fmin = m.i32(36);
    let c_zero = m.f32(0.0f32.to_bits());
    let c_one = m.f32(1.0f32.to_bits());
    let c_rate30 = m.f32(F32_RATE_30HZ.to_bits());
    let c_max_scale = m.f32(F32_MAX_SCALE.to_bits());

    for site in sites {
        // Compute time-scaled reciprocal weight `eff_inv = (1/cnt) * min(max(dt, 0) * 30, 2.0)`:
        //   - dt == 1/30 (0x3d088889) -> 30.0 * dt == 1.0f exact (0 ULP), eff_inv == inv_cnt exact
        //   - dt <= 0.0 or NaN        -> dt_valid == false, scale == 0.0f, eff_inv == 0.0f
        let dt_i32 = m.push_detached(i32t, Op::Extract(V::Inst(site.cb2_load_id), 3));
        let dt_f32 = m.push_detached(f32t, Op::Cast(Cast::Bitcast, V::Inst(dt_i32)));
        let dt_valid = m.push_detached(i1t, Op::Cmp(pred::OGT, V::Inst(dt_f32), c_zero));
        let dt_pos = m.push_detached(f32t, Op::Select(V::Inst(dt_valid), V::Inst(dt_f32), c_zero));
        let scale_raw = m.push_strict_bin(f32t, Bin::Mul, V::Inst(dt_pos), c_rate30);
        let scale = m.push_detached(
            f32t,
            Op::Call(binary_fn, vec![op_fmin, V::Inst(scale_raw), c_max_scale]),
        );
        let eff_inv = m.push_strict_bin(f32t, Bin::Mul, V::Inst(site.inv_cnt_id), V::Inst(scale));
        insert_before(
            m,
            site.block,
            site.first_fmad_id,
            &[dt_i32, dt_f32, dt_valid, dt_pos, scale_raw, scale, eff_inv],
        );

        // Remap `inv_cnt` -> `eff_inv` inside the 3 wake-accumulation FMad instructions only.
        for fmad_id in site.fmad_ids {
            m.remap_inst_operands(fmad_id, |v| {
                if v == V::Inst(site.inv_cnt_id) {
                    V::Inst(eff_inv)
                } else {
                    v
                }
            });
        }

        // Guard channel-3 (`.w = 1.0`) presence store when `dt <= 0` / NaN so paused dispatches
        // never mutate `.w` either (`dt_valid ? 1.0 : vel_old.w`).
        let vel_old_w = m.push_detached(f32t, Op::Extract(V::Inst(site.load_id), 3));
        let out_w = m.push_detached(
            f32t,
            Op::Select(V::Inst(dt_valid), c_one, V::Inst(vel_old_w)),
        );
        insert_before(m, site.block, site.store_id, &[vel_old_w, out_w]);
        if let Op::Call(_, ref mut args) = m.insts_mut()[site.store_id as usize].op {
            args[8] = V::Inst(out_w);
        }

        stats.sites_rewritten += 1;
    }

    stats
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::opt::ALL;
    use crate::emit::shader::Shader;

    /// Builds a minimal SM 6.6 compute shader mirroring `WindNew:CS_ApplyAeroWakesToWindField`:
    /// `cb0[2].z` = wake count (`icmp eq %cnt, 0`), `cb0[2].w` = `dt`, `RWTexture3D` load+store,
    /// `inv_cnt = 1.0 / uitofp(hit_cnt)`, 3x `FMad(sum_i, inv_cnt, vel_old_i)` + symmetric clamp.
    fn build_windnew_wake_like_cs(
        user_data_dwords: u32,
        is_3d: bool,
        use_inv_cnt: bool,
        store_w: f32,
    ) -> Shader {
        let mut s = Shader::new(false);
        s.threads = Some([4, 4, 4]);
        s.user_data = user_data_dwords;
        s.flags |= crate::emit::shader::flags::RESOURCE_HEAP
            | crate::emit::shader::flags::TYPED_UAV_LOADS;

        let b0 = s.entry;
        let b1 = s.m.new_block();
        let b2 = s.m.new_block();

        let i32t = s.t.i32;
        let f32t = s.t.f32;
        let void = s.t.void;
        let cbuf_ret = s.t.cbuf_ret;

        // Thread coordinates (cx, cy, cz)
        let c0 = s.m.i32(0);
        let c1 = s.m.i32(1);
        let c2 = s.m.i32(2);
        let cx = s.op(b0, "threadId.i32", Attr::ReadNone, i32t, 93, &[c0]);
        let cy = s.op(b0, "threadId.i32", Attr::ReadNone, i32t, 93, &[c1]);
        let cz = s.op(b0, "threadId.i32", Attr::ReadNone, i32t, 93, &[c2]);

        // cb0 handle + cbufferLoadLegacy(cb0, 0) & cbufferLoadLegacy(cb0, 2)
        let ud = s.user_data_handle();
        let cb0_r0 = s.op(b0, "cbufferLoadLegacy.i32", Attr::ReadOnly, cbuf_ret, 59, &[ud, c0]);
        let desc_off = s.m.extract(b0, cb0_r0, 1);
        let cb0_r2 = s.op(b0, "cbufferLoadLegacy.i32", Attr::ReadOnly, cbuf_ret, 59, &[ud, c2]);
        let num_wakes = s.m.extract(b0, cb0_r2, 2);
        let zero_wakes = s.m.cmp(b0, pred::EQ, num_wakes, c0);
        s.m.terminate(b0, Term::CondBr(zero_wakes, b2, b1));

        // Block b1: RWTexture3D (shape 4100) or RWTexture2D (shape 4098)
        let shape = if is_3d { 4100 } else { 4098 };
        let c5 = s.m.i32(5);
        let uav_idx = s.m.bin(b1, Bin::LShr, desc_off, c5);
        let h_uav = s.heap_handle(b1, uav_idx, false, false, (shape, 1033));

        let undef_i = s.m.undef(i32t);
        let load_cz = if is_3d { cz } else { undef_i };
        let tex_ret = s.op(
            b1,
            "textureLoad.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            66,
            &[h_uav, undef_i, cx, cy, load_cz, undef_i, undef_i, undef_i],
        );
        let vx_old = s.m.extract(b1, tex_ret, 0);
        let vy_old = s.m.extract(b1, tex_ret, 1);
        let vz_old = s.m.extract(b1, tex_ret, 2);

        let cnt_f = s.m.cast(b1, Cast::UiToFp, num_wakes, f32t);
        let num_v = s.m.f32(if use_inv_cnt { 1.0f32.to_bits() } else { 0.5f32.to_bits() });
        let inv_cnt_id = s.m.push_detached(f32t, Op::Bin(Bin::SDiv, num_v, cnt_f));
        s.m.blocks_mut()[b1].body.push(inv_cnt_id);
        let inv_cnt = V::Inst(inv_cnt_id);

        let sum_x = s.m.f32(6.0f32.to_bits());
        let sum_y = s.m.f32((-3.0f32).to_bits());
        let sum_z = s.m.f32(1.5f32.to_bits());
        let max_w = s.m.f32(30.0f32.to_bits());
        let neg_max_w = s.m.f32((-30.0f32).to_bits());

        let fx = s.op(b1, "tertiary.f32", Attr::ReadNone, f32t, 46, &[sum_x, inv_cnt, vx_old]);
        let fy = s.op(b1, "tertiary.f32", Attr::ReadNone, f32t, 46, &[sum_y, inv_cnt, vy_old]);
        let fz = s.op(b1, "tertiary.f32", Attr::ReadNone, f32t, 46, &[sum_z, inv_cnt, vz_old]);

        let clamp_sym = |s: &mut Shader, v: V| -> V {
            let lo = s.op(b1, "binary.f32", Attr::ReadNone, f32t, 35, &[v, neg_max_w]);
            s.op(b1, "binary.f32", Attr::ReadNone, f32t, 36, &[lo, max_w])
        };
        let cx_out = clamp_sym(&mut s, fx);
        let cy_out = clamp_sym(&mut s, fy);
        let cz_out = clamp_sym(&mut s, fz);
        let cw_out = s.m.f32(store_w.to_bits());
        let mask15 = s.m.i8(15);
        s.op(
            b1,
            "textureStore.f32",
            Attr::NoUnwind,
            void,
            67,
            &[h_uav, cx, cy, load_cz, cx_out, cy_out, cz_out, cw_out, mask15],
        );
        s.m.terminate(b1, Term::Br(b2));
        s.m.terminate(b2, Term::Ret);
        s
    }

    #[test]
    fn rewrites_windnew_wake_pattern_and_passes_dxil_validation() {
        let mut s = build_windnew_wake_like_cs(12, true, true, 1.0);
        let ud_size = (s.user_data * 4).next_multiple_of(16);
        let old = [s.m.i32(13), s.m.i32(u32::MAX)];
        let old = s.m.aggregate(s.t.props, &old);
        let new = [s.m.i32(13), s.m.i32(ud_size)];
        let new = s.m.aggregate(s.t.props, &new);
        s.m.replace_const(old, new);

        s.m.optimise(ALL);
        let st = rewrite_windnew_wake_dt(&mut s.m);
        assert_eq!(st.sites_rewritten, 1);
        s.m.optimise(ALL);

        // Verify cb0[2].w extraction (`Extract(_, 3)`), 30.0f rate, and 2.0f clamp are live.
        let mut saw_lane3 = false;
        let mut saw_30 = false;
        let mut saw_2 = false;
        for blk in s.m.blocks() {
            for &id in &blk.body {
                match &s.m.insts()[id as usize].op {
                    Op::Extract(_, 3) => saw_lane3 = true,
                    Op::Bin(Bin::Mul, _, b) => {
                        if s.m.is_strict_inst(id)
                            && s.m.float_bits(*b) == Some(F32_RATE_30HZ.to_bits())
                        {
                            saw_30 = true;
                        }
                    }
                    Op::Call(_, args) => {
                        if args.iter().any(|&a| s.m.float_bits(a) == Some(F32_MAX_SCALE.to_bits()))
                        {
                            saw_2 = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        assert!(saw_lane3 && saw_30 && saw_2, "expected cb0[2].w * 30.0 clamped to 2.0");

        let mut dxil = s.finish();
        #[cfg(windows)]
        if let Some(mut v) = crate::emit::validator::Validator::default_path()
            .and_then(|p| crate::emit::validator::Validator::load(Some(&p)).ok())
        {
            v.validate(&mut dxil)
                .unwrap_or_else(|e| panic!("DXIL validation failed: {e}"));
        }
    }

    #[test]
    fn negative_patterns_are_never_matched() {
        // 1. 2D RWTexture (not 3D wind field)
        let mut s1 = build_windnew_wake_like_cs(12, false, true, 1.0);
        s1.m.optimise(ALL);
        assert_eq!(rewrite_windnew_wake_dt(&mut s1.m).sites_rewritten, 0);

        // 2. cb0 too small (< 48 bytes -> no cb0[2].w dt slot)
        let mut s2 = build_windnew_wake_like_cs(8, true, true, 1.0);
        let old = [s2.m.i32(13), s2.m.i32(u32::MAX)];
        let old = s2.m.aggregate(s2.t.props, &old);
        let new = [s2.m.i32(13), s2.m.i32(32)];
        let new = s2.m.aggregate(s2.t.props, &new);
        s2.m.replace_const(old, new);
        s2.m.optimise(ALL);
        assert_eq!(rewrite_windnew_wake_dt(&mut s2.m).sites_rewritten, 0);

        // 3. Not unweighted 1.0 / cnt
        let mut s3 = build_windnew_wake_like_cs(12, true, false, 1.0);
        s3.m.optimise(ALL);
        assert_eq!(rewrite_windnew_wake_dt(&mut s3.m).sites_rewritten, 0);

        // 4. Channel-3 store != 1.0
        let mut s4 = build_windnew_wake_like_cs(12, true, true, 0.0);
        s4.m.optimise(ALL);
        assert_eq!(rewrite_windnew_wake_dt(&mut s4.m).sites_rewritten, 0);
    }

    #[test]
    fn exact_30hz_anchor_pause_and_rate_invariance() {
        let eval_wake = |vel_old: f32, vel_w_old: f32, sum_wake: f32, cnt: u32, dt: f32| -> (f32, f32) {
            let dt_valid = dt > 0.0;
            let dt_pos = if dt_valid { dt } else { 0.0 };
            let scale = (dt_pos * F32_RATE_30HZ).min(F32_MAX_SCALE);
            let inv_cnt = 1.0f32 / (cnt as f32);
            let eff_inv = inv_cnt * scale;
            let v_out = (sum_wake * eff_inv + vel_old).clamp(-30.0, 30.0);
            let w_out = if dt_valid { 1.0 } else { vel_w_old };
            (v_out, w_out)
        };

        // 1. 0 ULP bit-exact identity at dt == 1/30 s (0x3d088889)
        let dt_30 = f32::from_bits(0x3d08_8889);
        assert_eq!((dt_30 * 30.0f32).to_bits(), 1.0f32.to_bits());
        for cnt in [1u32, 2, 3, 5, 16] {
            let (v, w) = eval_wake(4.25, 0.3, 12.5, cnt, dt_30);
            let orig = (12.5f32 * (1.0f32 / (cnt as f32)) + 4.25f32).clamp(-30.0, 30.0);
            assert_eq!(v.to_bits(), orig.to_bits(), "30Hz anchor drift at cnt={cnt}");
            assert_eq!(w.to_bits(), 1.0f32.to_bits());
        }

        // 2. Pause / negative / NaN -> 0 injection, vel_w preserved
        for bad_dt in [0.0f32, -0.0f32, -0.033f32, f32::NAN] {
            let (v, w) = eval_wake(7.5, 0.42, 18.0, 2, bad_dt);
            assert_eq!(v.to_bits(), 7.5f32.to_bits());
            assert_eq!(w.to_bits(), 0.42f32.to_bits());
        }

        // 3. Hitch clamp (dt = 0.5 s -> scale capped at 2.0)
        let (v_hitch, _) = eval_wake(0.0, 0.0, 5.0, 1, 0.5);
        assert_eq!(v_hitch, 10.0);

        // 4. Per-second wake injection conserved across 30 / 45 / 60 / 90 / 120 fps
        //    (Mode 3 alternating: grid updates at fps / 2 Hz)
        let ref_per_sec = 15.0f64 * 1.0 * 4.0; // 30 fps -> 15 updates/s * 4 m/s
        for fps in [30.0f64, 45.0, 60.0, 90.0, 120.0] {
            let dt = (1.0 / fps) as f32;
            let (dv, _) = eval_wake(0.0, 0.0, 4.0, 1, dt);
            let per_sec = (fps / 2.0) * (dv as f64);
            assert!(
                (per_sec - ref_per_sec).abs() < 1e-4,
                "fps={fps}: per_sec={per_sec} ref={ref_per_sec}"
            );
        }
    }
}
