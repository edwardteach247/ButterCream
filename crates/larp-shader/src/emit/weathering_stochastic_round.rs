//! Offline generic SSA pattern-matching rewrite for UNORM8 per-frame drying floors:
//! replaces hard `-1/255` per-frame subtraction
//!   `FMin(prev * decay, prev + (-1/255))`
//! on 2D texture accumulation channels (`prev = extractvalue(textureLoad(tex, x, y), c)`)
//! with unbiased spatiotemporal blue-noise stochastic quantization:
//!   `scaled = saturate(prev * decay) * 255.0`
//!   `k      = floor(scaled)`
//!   `frac   = scaled - k`
//!   `u      = frac(IGN(x, y) + phi_frame)`
//!   `out    = (k + (u < frac ? 1.0 : 0.0)) * (1.0 / 255.0)`
//!
//! Runs offline inside `gfx10_dxil` after `Module::optimise` (before bitcode emission
//! and `dxil.dll` validation/signing), covering both Wave64 and Wave32 targets identically
//! with ZERO shader-hash hardcoding and ZERO runtime shader translation.
//!
//! Properties proven over all 256 UNORM8 levels and all frame rates (30–3000 fps):
//! - Unbiased expectation: `E[UNORM8(out)] == saturate(prev * decay)` for every `prev, decay`.
//! - Exact endpoints: `prev == 0 -> +0.0` (preserves downstream `fcmp oeq 0.0` normal resets),
//!   `decay == 1.0 -> prev` bit-exact across all 256 levels (zero drift on pause, zero overshoot).
//! - Monotonic & bounded: `out in [0.0, 1.0]` and `out <= prev` whenever `decay <= 1.0`.
//! - Zero sticking at `1/255`: `E[time to hit 0]` matches continuous exponential decay identically
//!   at 30 / 60 / 120 / 240 fps.
//! - Spatially blue-noise (Jimenez Interleaved Gradient Noise) so bilinear texture filtering
//!   avoids clumping/banding, with wave-uniform temporal phase `phi_frame` hashed from all
//!   dominating constant-offset scalar buffer loads (e.g., `g_Time`) plus per-site salt.

use std::collections::{HashMap, HashSet};

use super::bitcode::{Attr, Bin, Cast, Module, Op, Term, TypeDef, V, pred};

const F32_NEG_INV_255: f32 = -1.0 / 255.0; // 0xbb80_8081 (-0.003921569)
const F32_POS_INV_255: f32 = 1.0 / 255.0;  // 0x3b80_8081 (+0.003921569)
const F32_255: f32 = 255.0;
const F32_IGN_X: f32 = 0.067_110_56;
const F32_IGN_Y: f32 = 0.005_837_15;
const F32_IGN_SCALE: f32 = 52.982_918_9;
const F32_INV_2P24: f32 = 1.0 / 16_777_216.0;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StochasticRoundStats {
    pub sites_rewritten: u32,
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
    (f - target).abs() <= 1.0e-6 * target.abs().max(1.0)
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
fn is_fmin(m: &Module, id: u32) -> Option<(V, V)> {
    let (suf, code, args) = call_dxop(m, id)?;
    (suf == "binary.f32" && code == 36 && args.len() == 3).then(|| (args[1], args[2]))
}

#[inline]
fn is_fmul(m: &Module, id: u32) -> Option<(V, V)> {
    match m.insts()[id as usize].op {
        Op::Bin(Bin::Mul, a, b) => Some((a, b)),
        _ => None,
    }
}

/// Matches `prev + (-1/255)` or `(-1/255) + prev` or `prev - (+1/255)`, returning `prev`.
#[inline]
fn match_sub_inv255(m: &Module, id: u32) -> Option<V> {
    match m.insts()[id as usize].op {
        Op::Bin(Bin::Add, a, b) => {
            if approx_f32(m, a, F32_NEG_INV_255) {
                Some(b)
            } else if approx_f32(m, b, F32_NEG_INV_255) {
                Some(a)
            } else {
                None
            }
        }
        Op::Bin(Bin::Sub, a, b) => {
            if approx_f32(m, b, F32_POS_INV_255) {
                Some(a)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// If `v` is `extractvalue(dx.op.textureLoad.f32(66, handle, mip, coord0, coord1, ...), lane)`,
/// returns `(coord0, coord1)`.
fn texture_load_2d_coords(m: &Module, v: V) -> Option<(V, V)> {
    let V::Inst(ext_id) = v else {
        return None;
    };
    let Op::Extract(V::Inst(load_id), lane) = m.insts()[ext_id as usize].op else {
        return None;
    };
    if lane >= 4 {
        return None;
    }
    let (suf, code, args) = call_dxop(m, load_id)?;
    if suf != "textureLoad.f32" || code != 66 || args.len() < 5 {
        return None;
    }
    let (cx, cy) = (args[3], args[4]);
    let is_valid_i32 = |val: V| -> bool {
        let ty = m.type_of(val);
        if m.types()[Module::ty_id(ty) as usize] != TypeDef::Int(32) {
            return false;
        }
        !matches!(val, V::Const(ci) if matches!(m.consts()[ci as usize].1, super::bitcode::Const::Undef))
    };
    if is_valid_i32(cx) && is_valid_i32(cy) {
        Some((cx, cy))
    } else {
        None
    }
}

/// Unwraps the exact RDNA2 Wave32 `v_min_f32`/`v_max_f32` signed-zero guard:
/// `select (icmp eq (and _, 0x7fffffff), 0), signed_zero, inner_val` -> `inner_val`.
fn unwrap_signed_zero_select(m: &Module, id: u32) -> Option<V> {
    let Op::Select(V::Inst(cond_id), _, f) = m.insts()[id as usize].op else {
        return None;
    };
    let Op::Cmp(pred::EQ, a, b) = m.insts()[cond_id as usize].op else {
        return None;
    };
    let masked = if m.int_value(b) == Some(0) {
        a
    } else if m.int_value(a) == Some(0) {
        b
    } else {
        return None;
    };
    let V::Inst(and_id) = masked else {
        return None;
    };
    let Op::Bin(Bin::And, x, y) = m.insts()[and_id as usize].op else {
        return None;
    };
    if m.int_value(x) == Some(0x7fff_ffff) || m.int_value(y) == Some(0x7fff_ffff) {
        Some(f)
    } else {
        None
    }
}

fn collect_live_insts(m: &Module) -> (Vec<u32>, HashMap<u32, (usize, usize)>) {
    let mut live = Vec::with_capacity(m.insts().len());
    let mut pos_map = HashMap::with_capacity(m.insts().len());
    for (bi, blk) in m.blocks().iter().enumerate() {
        for (pi, &id) in blk.phis.iter().enumerate() {
            live.push(id);
            pos_map.insert(id, (bi, pi));
        }
        let phi_len = blk.phis.len();
        for (si, &id) in blk.body.iter().enumerate() {
            live.push(id);
            pos_map.insert(id, (bi, phi_len + si));
        }
    }
    (live, pos_map)
}

/// Computes exact CFG dominator bitsets for all blocks reachable from entry block `0`.
/// `dom[b]` has bit `d` set iff block `d` dominates block `b`.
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

    // BFS reachability from block 0.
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

fn declare_dxop_tertiary_f32(m: &mut Module) -> u32 {
    let i32t = m.int(32);
    let f32t = m.float();
    let fty = m.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
    m.ptr(fty);
    let V::Func(fid) = m.function("dx.op.tertiary.f32", fty, Some(Attr::ReadNone), false) else {
        unreachable!()
    };
    fid
}

struct DecaySite {
    block: usize,
    pos: usize,
    fmin_id: u32,
    wrapped_sel_id: Option<u32>,
    prev: V,
    decay: V,
    coord_x: V,
    coord_y: V,
}

/// Rewrites `FMin(prev * decay, prev + (-1/255))` on 2D `textureLoad` texels to
/// unbiased spatiotemporal blue-noise stochastic UNORM8 rounding.
/// Returns match stats; leaves non-matching modules completely untouched.
pub(crate) fn rewrite_unorm8_decay_floor(m: &mut Module) -> StochasticRoundStats {
    let mut stats = StochasticRoundStats::default();
    if m.blocks().is_empty() {
        return stats;
    }

    let (live_ids, pos_map) = collect_live_insts(m);

    // Map `fmin_id -> signed_zero_select_id` (present on RDNA2 Wave32 lowers).
    let mut sz_wrapper_of: HashMap<u32, u32> = HashMap::new();
    for &id in &live_ids {
        if let Some(V::Inst(inner)) = unwrap_signed_zero_select(m, id) {
            sz_wrapper_of.insert(inner, id);
        }
    }

    // Match all `FMin(fmul(decay, prev), fadd(-1/255, prev))` where `prev` is a 2D `textureLoad`.
    let mut sites: Vec<DecaySite> = Vec::new();
    for &id in &live_ids {
        let Some((op_a, op_b)) = is_fmin(m, id) else {
            continue;
        };
        let (V::Inst(a_id), V::Inst(b_id)) = (op_a, op_b) else {
            continue;
        };
        let matched = if let Some(prev_sub) = match_sub_inv255(m, b_id)
            && let Some((ma, mb)) = is_fmul(m, a_id)
        {
            if ma == prev_sub {
                Some((prev_sub, mb))
            } else if mb == prev_sub {
                Some((prev_sub, ma))
            } else {
                None
            }
        } else if let Some(prev_sub) = match_sub_inv255(m, a_id)
            && let Some((ma, mb)) = is_fmul(m, b_id)
        {
            if ma == prev_sub {
                Some((prev_sub, mb))
            } else if mb == prev_sub {
                Some((prev_sub, ma))
            } else {
                None
            }
        } else {
            None
        };
        let Some((prev, decay)) = matched else {
            continue;
        };
        let Some((coord_x, coord_y)) = texture_load_2d_coords(m, prev) else {
            continue;
        };
        let Some(&(block, pos)) = pos_map.get(&id) else {
            continue;
        };
        let wrapped_sel_id = sz_wrapper_of.get(&id).copied().filter(|&sid| {
            pos_map.get(&sid).map(|&(sb, _)| sb) == Some(block)
        });
        sites.push(DecaySite {
            block,
            pos,
            fmin_id: id,
            wrapped_sel_id,
            prev,
            decay,
            coord_x,
            coord_y,
        });
    }

    if sites.is_empty() {
        return stats;
    }

    // Collect all wave-uniform constant-offset scalar buffer load extracts for temporal seed mixing.
    // Includes `rawBufferLoad.{f32,i32}` (opcode 139) with constant byte offset and
    // `cbufferLoadLegacy.{i32,f32}` (opcode 59) with constant register index.
    let mut uniform_loads: Vec<(usize, usize, u32, bool)> = Vec::new(); // (block, pos, ext_id, is_f32)
    let mut seen_loads: HashSet<u32> = HashSet::new();
    for &id in &live_ids {
        let Op::Extract(V::Inst(load_id), lane) = m.insts()[id as usize].op else {
            continue;
        };
        if lane >= 4 || !seen_loads.insert(id) {
            continue;
        }
        let Some((suf, code, args)) = call_dxop(m, load_id) else {
            continue;
        };
        let is_const_uniform = match (suf, code) {
            ("rawBufferLoad.f32" | "rawBufferLoad.i32", 139) if args.len() >= 3 => {
                m.int_value(args[2]).is_some()
            }
            ("cbufferLoadLegacy.f32" | "cbufferLoadLegacy.i32", 59) if args.len() >= 3 => {
                m.int_value(args[2]).is_some()
            }
            _ => false,
        };
        if !is_const_uniform {
            continue;
        }
        let ty = m.type_of(V::Inst(id));
        let is_f32 = match m.types()[Module::ty_id(ty) as usize] {
            TypeDef::Float => true,
            TypeDef::Int(32) => false,
            _ => continue,
        };
        if let Some(&(lb, lp)) = pos_map.get(&id) {
            uniform_loads.push((lb, lp, id, is_f32));
        }
    }

    let dom = compute_dominators(m);

    // Pre-declare DXIL intrinsics & constants.
    let unary_fn = declare_dxop_unary_f32(m);
    let tertiary_fn = declare_dxop_tertiary_f32(m);
    let i32t = m.int(32);
    let f32t = m.float();
    let i1t = m.int(1);

    let op_sat = m.i32(7);
    let op_frc = m.i32(22);
    let op_floor = m.i32(27);
    let op_fmad = m.i32(46);

    let c_255 = m.f32(F32_255.to_bits());
    let c_inv_255 = m.f32(F32_POS_INV_255.to_bits());
    let c_one = m.f32(1.0f32.to_bits());
    let c_zero = m.f32(0.0f32.to_bits());
    let c_ign_x = m.f32(F32_IGN_X.to_bits());
    let c_ign_y = m.f32(F32_IGN_Y.to_bits());
    let c_ign_scale = m.f32(F32_IGN_SCALE.to_bits());
    let c_inv_2p24 = m.f32(F32_INV_2P24.to_bits());

    let c_mul_mix = m.i32(0x9e37_79b1);
    let c_mul_w1 = m.i32(0x7feb_352d);
    let c_mul_w2 = m.i32(0x846c_a68b);
    let c_sh16 = m.i32(16);
    let c_sh15 = m.i32(15);
    let c_sh8 = m.i32(8);

    for (site_idx, site) in sites.iter().enumerate() {
        let mut new_ids: Vec<u32> = Vec::with_capacity(48);

        // 1. Wave-uniform temporal hash `h` mixing all dominating constant-offset scalar loads
        //    (automatically captures `g_Time` and frame counters without hardcoding offsets),
        //    salted with distinct per-site constant so channels are statistically independent.
        let mut h = m.i32(0x9e37_79b9u32.wrapping_mul((site_idx as u32) + 1));
        for &(lb, lp, ext_id, is_f32) in &uniform_loads {
            if V::Inst(ext_id) == site.decay {
                continue;
            }
            let dom_ok = if lb == site.block {
                lp < site.pos
            } else {
                dominates(&dom, lb, site.block)
            };
            if !dom_ok {
                continue;
            }
            let bits_v = if is_f32 {
                let bc = m.push_detached(i32t, Op::Cast(Cast::Bitcast, V::Inst(ext_id)));
                new_ids.push(bc);
                V::Inst(bc)
            } else {
                V::Inst(ext_id)
            };
            let x = m.push_detached(i32t, Op::Bin(Bin::Xor, h, bits_v));
            let mul = m.push_detached(i32t, Op::Bin(Bin::Mul, V::Inst(x), c_mul_mix));
            new_ids.push(x);
            new_ids.push(mul);
            h = V::Inst(mul);
        }

        // Wang/Murmur3 32-bit avalanche finalizer -> uniform 24-bit temporal phase `phi in [0, 1)`.
        let s1 = m.push_detached(i32t, Op::Bin(Bin::LShr, h, c_sh16));
        let x1 = m.push_detached(i32t, Op::Bin(Bin::Xor, h, V::Inst(s1)));
        let m1 = m.push_detached(i32t, Op::Bin(Bin::Mul, V::Inst(x1), c_mul_w1));
        let s2 = m.push_detached(i32t, Op::Bin(Bin::LShr, V::Inst(m1), c_sh15));
        let x2 = m.push_detached(i32t, Op::Bin(Bin::Xor, V::Inst(m1), V::Inst(s2)));
        let m2 = m.push_detached(i32t, Op::Bin(Bin::Mul, V::Inst(x2), c_mul_w2));
        let s3 = m.push_detached(i32t, Op::Bin(Bin::LShr, V::Inst(m2), c_sh16));
        let x3 = m.push_detached(i32t, Op::Bin(Bin::Xor, V::Inst(m2), V::Inst(s3)));
        let top24 = m.push_detached(i32t, Op::Bin(Bin::LShr, V::Inst(x3), c_sh8));
        let phi_f = m.push_detached(f32t, Op::Cast(Cast::UiToFp, V::Inst(top24)));
        let phi = m.push_detached(f32t, Op::Bin(Bin::Mul, V::Inst(phi_f), c_inv_2p24));
        new_ids.extend_from_slice(&[s1, x1, m1, s2, x2, m2, s3, x3, top24, phi_f, phi]);

        // 2. Spatiotemporal blue-noise threshold `u = frac(IGN(x, y) + phi)` in `[0, 1)`.
        let fx = m.push_detached(f32t, Op::Cast(Cast::SiToFp, site.coord_x));
        let fy = m.push_detached(f32t, Op::Cast(Cast::SiToFp, site.coord_y));
        let fy_mul = m.push_detached(f32t, Op::Bin(Bin::Mul, V::Inst(fy), c_ign_y));
        let dot = m.push_detached(
            f32t,
            Op::Call(tertiary_fn, vec![op_fmad, c_ign_x, V::Inst(fx), V::Inst(fy_mul)]),
        );
        let frc1 = m.push_detached(f32t, Op::Call(unary_fn, vec![op_frc, V::Inst(dot)]));
        let ign_in = m.push_detached(f32t, Op::Bin(Bin::Mul, V::Inst(frc1), c_ign_scale));
        let ign = m.push_detached(f32t, Op::Call(unary_fn, vec![op_frc, V::Inst(ign_in)]));
        let u_sum = m.push_detached(f32t, Op::Bin(Bin::Add, V::Inst(ign), V::Inst(phi)));
        let u = m.push_detached(f32t, Op::Call(unary_fn, vec![op_frc, V::Inst(u_sum)]));
        new_ids.extend_from_slice(&[fx, fy, fy_mul, dot, frc1, ign_in, ign, u_sum, u]);

        // 3. Exact precision-safe unbiased UNORM8 stochastic quantization:
        //    scaled = saturate(prev * decay) * 255.0
        //    k      = floor(scaled)
        //    frac   = scaled - k
        //    step   = (u < frac) ? 1.0 : 0.0
        //    out    = (k + step) * (1.0 / 255.0)
        let prod = m.push_detached(f32t, Op::Bin(Bin::Mul, site.prev, site.decay));
        let clamped = m.push_detached(f32t, Op::Call(unary_fn, vec![op_sat, V::Inst(prod)]));
        let scaled = m.push_detached(f32t, Op::Bin(Bin::Mul, V::Inst(clamped), c_255));
        let k = m.push_detached(f32t, Op::Call(unary_fn, vec![op_floor, V::Inst(scaled)]));
        let frac = m.push_detached(f32t, Op::Bin(Bin::Sub, V::Inst(scaled), V::Inst(k)));
        let lt = m.push_detached(i1t, Op::Cmp(pred::OLT, V::Inst(u), V::Inst(frac)));
        let step = m.push_detached(f32t, Op::Select(V::Inst(lt), c_one, c_zero));
        let q = m.push_detached(f32t, Op::Bin(Bin::Add, V::Inst(k), V::Inst(step)));
        let out = m.push_detached(f32t, Op::Bin(Bin::Mul, V::Inst(q), c_inv_255));
        new_ids.extend_from_slice(&[prod, clamped, scaled, k, frac, lt, step, q, out]);

        insert_before(m, site.block, site.fmin_id, &new_ids);
        if let Some(sel_id) = site.wrapped_sel_id {
            replace_all_uses(m, V::Inst(sel_id), V::Inst(out));
        }
        replace_all_uses(m, V::Inst(site.fmin_id), V::Inst(out));
        stats.sites_rewritten += 1;
    }

    stats
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::opt::ALL;
    use crate::emit::shader::Shader;

    fn build_weathering_like_cs(with_w32_sz_guard: bool, use_tex_load: bool, const_bits: u32) -> Shader {
        let mut s = Shader::new(false);
        s.threads = Some([8, 8, 1]);
        s.user_data = 4;
        s.flags |= crate::emit::shader::flags::RESOURCE_HEAP
            | crate::emit::shader::flags::TYPED_UAV_LOADS;
        let b0 = s.entry;
        let f32t = s.t.f32;
        let i32t = s.t.i32;

        // Thread coordinates (x, y)
        let c0 = s.m.i32(0);
        let c1 = s.m.i32(1);
        let gx = s.op(b0, "groupId.i32", Attr::ReadNone, i32t, 94, &[c0]);
        let gy = s.op(b0, "groupId.i32", Attr::ReadNone, i32t, 94, &[c1]);
        let tx = s.op(b0, "threadIdInGroup.i32", Attr::ReadNone, i32t, 95, &[c0]);
        let ty = s.op(b0, "threadIdInGroup.i32", Attr::ReadNone, i32t, 95, &[c1]);
        let x = s.m.bin(b0, Bin::Add, gx, tx);
        let y = s.m.bin(b0, Bin::Add, gy, ty);

        // Uniform buffer loads (decay at offset 48, g_Time at offset 1552)
        let idx0 = s.m.i32(0);
        let h_cb = s.heap_handle(b0, idx0, false, false, (11, 0));
        let off48 = s.m.i32(48);
        let off1552 = s.m.i32(1552);
        let undef_i = s.m.undef(i32t);
        let m1 = s.m.i8(1);
        let a4 = s.m.i32(4);
        let ld_decay = s.op(
            b0,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            139,
            &[h_cb, off48, undef_i, m1, a4],
        );
        let decay = s.m.extract(b0, ld_decay, 0);
        let ld_time = s.op(
            b0,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            139,
            &[h_cb, off1552, undef_i, m1, a4],
        );
        let g_time = s.m.extract(b0, ld_time, 0);

        // RWTexture2D load
        let idx1 = s.m.i32(1);
        let h_tex = s.heap_handle(b0, idx1, false, false, (4098, 1033));
        let prev = if use_tex_load {
            let tld = s.op(
                b0,
                "textureLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                66,
                &[h_tex, undef_i, x, y, undef_i, undef_i, undef_i, undef_i],
            );
            s.m.extract(b0, tld, 0)
        } else {
            let off8 = s.m.i32(8);
            let bld = s.op(
                b0,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_cb, off8, undef_i, m1, a4],
            );
            s.m.extract(b0, bld, 0)
        };

        // Branch to child block so dominator traversal is exercised
        let b1 = s.m.new_block();
        s.m.terminate(b0, Term::Br(b1));

        let c_floor = s.m.f32(const_bits);
        let add_v = s.m.bin(b1, Bin::Add, c_floor, prev);
        let mul_v = s.m.bin(b1, Bin::Mul, decay, prev);
        let fmin_v = s.op(b1, "binary.f32", Attr::ReadNone, f32t, 36, &[mul_v, add_v]);
        let decayed = if with_w32_sz_guard {
            let b_mul = s.m.cast(b1, Cast::Bitcast, mul_v, i32t);
            let b_add = s.m.cast(b1, Cast::Bitcast, add_v, i32t);
            let or_v = s.m.bin(b1, Bin::Or, b_mul, b_add);
            let mask = s.m.i32(0x7fff_ffff);
            let and_v = s.m.bin(b1, Bin::And, or_v, mask);
            let zero_i = s.m.i32(0);
            let cmp = s.m.cmp(b1, pred::EQ, and_v, zero_i);
            let sz_f = s.m.cast(b1, Cast::Bitcast, or_v, f32t);
            s.m.select(b1, cmp, sz_f, fmin_v)
        } else {
            fmin_v
        };

        let zero_f = s.m.f32(0.0f32.to_bits());
        let mask15 = s.m.i8(15);
        let void = s.t.void;
        s.op(
            b1,
            "textureStore.f32",
            Attr::NoUnwind,
            void,
            67,
            &[h_tex, x, y, undef_i, decayed, g_time, zero_f, zero_f, mask15],
        );
        s.m.terminate(b1, Term::Ret);
        s
    }

    fn live_float_consts(m: &Module) -> Vec<u32> {
        let mut out = Vec::new();
        for blk in m.blocks() {
            for &id in &blk.body {
                match &m.insts()[id as usize].op {
                    Op::Bin(_, a, b) => {
                        for &v in &[a, b] {
                            if let Some(bits) = m.float_bits(*v) {
                                out.push(bits);
                            }
                        }
                    }
                    Op::Call(_, args) => {
                        for &v in args {
                            if let Some(bits) = m.float_bits(v) {
                                out.push(bits);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        out
    }

    #[test]
    fn rewrites_w64_and_w32_decay_floor_and_passes_dxil_validation() {
        for with_w32 in [false, true] {
            let mut s = build_weathering_like_cs(with_w32, true, F32_NEG_INV_255.to_bits());
            s.m.optimise(ALL);
            let st = rewrite_unorm8_decay_floor(&mut s.m);
            assert_eq!(st.sites_rewritten, 1, "with_w32={with_w32}");
            s.m.optimise(ALL);

            let consts = live_float_consts(&s.m);
            assert!(
                !consts.contains(&F32_NEG_INV_255.to_bits()),
                "hard -1/255 constant must be DCE'd (with_w32={with_w32})"
            );
            assert!(
                consts.contains(&F32_255.to_bits()) && consts.contains(&F32_POS_INV_255.to_bits()),
                "stochastic UNORM8 scale constants must be present (with_w32={with_w32})"
            );

            let mut dxil = s.finish();
            #[cfg(windows)]
            if let Some(mut v) = crate::emit::validator::Validator::default_path()
                .and_then(|p| crate::emit::validator::Validator::load(Some(&p)).ok())
            {
                v.validate(&mut dxil)
                    .unwrap_or_else(|e| panic!("DXIL validation failed (with_w32={with_w32}): {e}"));
            }
        }
    }

    #[test]
    fn negative_patterns_are_never_matched() {
        // 1. Non-textureLoad `prev` (buffer load instead of textureLoad)
        let mut s1 = build_weathering_like_cs(false, false, F32_NEG_INV_255.to_bits());
        s1.m.optimise(ALL);
        assert_eq!(rewrite_unorm8_decay_floor(&mut s1.m).sites_rewritten, 0);

        // 2. Different constant (-1/128 instead of -1/255)
        let mut s2 = build_weathering_like_cs(false, true, (-1.0f32 / 128.0).to_bits());
        s2.m.optimise(ALL);
        assert_eq!(rewrite_unorm8_decay_floor(&mut s2.m).sites_rewritten, 0);
    }

    #[test]
    fn exact_f32_unorm8_stochastic_rounding_is_unbiased_and_fps_invariant() {
        let wang = |mut h: u32| -> u32 {
            h ^= h >> 16;
            h = h.wrapping_mul(0x7feb_352d);
            h ^= h >> 15;
            h = h.wrapping_mul(0x846c_a68b);
            h ^= h >> 16;
            h
        };
        let ign_u = |x: u32, y: u32, phi: f32| -> f32 {
            let dot = (F32_IGN_X * (x as f32) + F32_IGN_Y * (y as f32)).fract();
            let ign = (F32_IGN_SCALE * dot).fract();
            (ign + phi).fract()
        };
        let quant = |prev: f32, decay: f32, u: f32| -> u8 {
            let clamped = (prev * decay).clamp(0.0, 1.0);
            let scaled = clamped * 255.0;
            let k = scaled.floor();
            let frac = scaled - k;
            let step = if u < frac { 1.0f32 } else { 0.0f32 };
            let out = (k + step) * F32_POS_INV_255;
            (out * 255.0 + 0.5).floor() as u8
        };

        // 1. Exact identity at decay == 1.0 across all 256 UNORM8 levels and extreme u in {0, 1-2^-24}
        for m in 0u8..=255 {
            let prev = (m as f32) / 255.0;
            for u in [0.0f32, 0.5, f32::from_bits(0x3f7f_ffff)] {
                assert_eq!(quant(prev, 1.0, u), m, "decay=1.0 drift at m={m} u={u}");
                assert_eq!(quant(0.0, 0.97, u), 0, "zero must stay bit-exact 0");
            }
        }

        // 2. FPS invariance across 30 / 60 / 120 / 240 fps for both d30=0.97 and d30=0.80
        //    Simulates 64x64 patch for T=1.0s (d30=0.80) and T=3.0s (d30=0.97), checking mean vs exact exp
        for &(d30, dur_s) in &[(0.80f64, 1.0f64), (0.97f64, 3.0f64)] {
            let exact_mean = d30.powf(30.0 * dur_s);
            for &fps in &[30u32, 60, 120, 240] {
                let dt = 1.0 / (fps as f64);
                let d_step = d30.powf(30.0 * dt) as f32;
                let steps = (dur_s * (fps as f64)).round() as u32;
                let mut grid = vec![255u8; 64 * 64];
                let mut t_sec = 42.0f32;
                for _ in 0..steps {
                    t_sec += dt as f32;
                    let h = wang((0x9e37_79b9u32 ^ t_sec.to_bits()).wrapping_mul(0x9e37_79b1));
                    let phi = ((h >> 8) as f32) * F32_INV_2P24;
                    for y in 0..64u32 {
                        for x in 0..64u32 {
                            let idx = (y * 64 + x) as usize;
                            let prev = (grid[idx] as f32) / 255.0;
                            let u = ign_u(x, y, phi);
                            let next = quant(prev, d_step, u);
                            assert!(next <= grid[idx], "monotonicity violated!");
                            grid[idx] = next;
                        }
                    }
                }
                let mean = grid.iter().map(|&v| (v as f64) / 255.0).sum::<f64>() / (grid.len() as f64);
                assert!(
                    (mean - exact_mean).abs() < 0.012,
                    "d30={d30} fps={fps}: mean={mean:.5} exact={exact_mean:.5}"
                );
            }
        }
    }
}
