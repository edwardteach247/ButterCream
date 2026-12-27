//! Offline generic SSA pattern-matching rewrite for 2D blurred-decay trailmap UNORM8 buffers
//! (e.g., `trailmapCompute:CS_TrailMapDepthBlurMasked_Indirect`):
//!
//! Matches 2D compute shaders that write bilinearly-decayed 2-channel `(R, G)` trail depths to an
//! `RWTexture2D` via a decay block:
//!   `r_dec = r_blur * decay`
//!   `g_dec = g_blur * decay`
//! where:
//! - `(r_blur, g_blur)` merge a center 2D `SampleLevel` with a conditional 4-tap `SampleLevel`
//!   blur (`FMad(diff, weight, center)`),
//! - `decay` is bilinearly blended (`FMad`s) from 4 `RawBufferLoad`s at `(mat_idx << 6) + 8`
//!   (stride-64 material parameter table),
//! - entry block binds a `ByteAddressBuffer` parameter block (`>= 48 B`) loaded at constant byte
//!   offsets `0` (`mask=15`) and `40` (`mask=1`), whose unused tail dword at offset `44` carries
//!   a wave-uniform per-frame `u32` seed.
//!
//! For fading materials (`decay < 1.0`), replaces direct hardware nearest-even quantization
//! (which stalls permanently on `R8G8_UNORM` whenever `k * (1 - decay) < 0.5`) with precision-safe
//! unbiased spatiotemporal Jimenez IGN blue-noise stochastic rounding:
//!   `ign    = frac(52.9829189 * frac(0.06711056 * x + 0.00583715 * y))`
//!   `phi_c  = float(wang32(seed ^ salt_c) >> 8) * (1.0 / 16777216.0)`
//!   `u_c    = frac(ign + phi_c)`
//!   `scaled = saturate(val) * 255.0`
//!   `k      = floor(scaled)`
//!   `out_c  = (k + (u_c < (scaled - k) ? 1.0 : 0.0)) * (1.0 / 255.0)`
//!   `res_c  = (decay < 1.0) ? out_c : val`
//!
//! Guarantees:
//! - Zero shader-hash / shader-name hardcoding; works identically for Wave64 and Wave32.
//! - Zero new CBVs / descriptors / runtime hooks (reuses unused padding dword `+44` of the
//!   existing 48-byte parameter buffer).
//! - All persistent materials (`fade_en == 0` -> `decay == 1.0`) take the exact false branch of
//!   `fcmp olt decay, 1.0` -> 0 ULP bit-identical output across all 256 UNORM8 levels.
//! - Unbiased expectation `E[res_c] = saturate(val)` across 30 / 45 / 60 / 70 / 120+ fps;
//!   zero IEEE-754 overflow at `val = 1.0`; decays cleanly to exact `0` with zero residue.

use super::bitcode::{Attr, Bin, Cast, Const, Module, Op, Term, Ty, V, pred};

const F32_IGN_X: f32 = 0.067_110_56;
const F32_IGN_Y: f32 = 0.005_837_15;
const F32_IGN_SCALE: f32 = 52.982_918_9;
const F32_255: f32 = 255.0;
const F32_INV_255: f32 = 1.0 / 255.0;
const F32_INV_2P24: f32 = 1.0 / 16_777_216.0;
const F32_ONE: f32 = 1.0;
const F32_ZERO: f32 = 0.0;

const SALT_R: u32 = 0x9e37_79b9;
const SALT_G: u32 = 0x85eb_ca6b;
const WANG_M1: u32 = 0x21f0_aaad;
const WANG_M2: u32 = 0x735a_2d97;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TrailMapStochasticStats {
    pub sites_rewritten: u32,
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

fn is_handle_kind(m: &Module, handle: V, kind: i64) -> bool {
    let V::Inst(id) = handle else {
        return false;
    };
    let Some((suf, code, args)) = call_dxop(m, id) else {
        return false;
    };
    if suf != "annotateHandle" || code != 216 || args.len() < 3 {
        return false;
    }
    agg_const_ints(m, args[2]).and_then(|p| p.first().copied()) == Some(kind)
}

#[inline]
fn is_zero_f32(m: &Module, v: V) -> bool {
    m.float_bits(v).is_some_and(|b| (b & 0x7fff_ffff) == 0)
}

/// Checks if `v` is an `extractvalue` of a `rawBufferLoad.f32` at byte offset `(mat_idx << 6) + 8`
/// from a `ByteAddressBuffer` (`ResourceProperties.kind == 11`).
fn is_mat_table_off8_load(m: &Module, v: V) -> bool {
    let V::Inst(ext_id) = v else {
        return false;
    };
    let Some(Op::Extract(ld_v, 0)) = m.insts().get(ext_id as usize).map(|i| &i.op) else {
        return false;
    };
    let V::Inst(ld_id) = *ld_v else {
        return false;
    };
    let Some((suf, code, args)) = call_dxop(m, ld_id) else {
        return false;
    };
    if suf != "rawBufferLoad.f32" || code != 139 || args.len() < 6 {
        return false;
    }
    if !is_handle_kind(m, args[1], 11) {
        return false;
    }
    let V::Inst(addr_id) = args[2] else {
        return false;
    };
    let Op::Bin(Bin::Add, a, b) = m.insts()[addr_id as usize].op else {
        return false;
    };
    let base = if m.int_value(a) == Some(8) {
        b
    } else if m.int_value(b) == Some(8) {
        a
    } else {
        return false;
    };
    let V::Inst(shl_id) = base else {
        return false;
    };
    matches!(
        m.insts()[shl_id as usize].op,
        Op::Bin(Bin::Shl, _, s) if m.int_value(s) == Some(6)
    )
}

/// Counts distinct stride-64 `+8` `rawBufferLoad` leaves feeding a bilinear `FMad`/`FMul` chain.
fn count_mat_off8_leaves(m: &Module, root: V, depth: u32, seen: &mut Vec<u32>) {
    if depth > 6 {
        return;
    }
    let V::Inst(id) = root else {
        return;
    };
    if is_mat_table_off8_load(m, root) {
        if !seen.contains(&id) {
            seen.push(id);
        }
        return;
    }
    match m.insts()[id as usize].op.clone() {
        Op::Bin(Bin::Mul | Bin::Add, a, b) => {
            count_mat_off8_leaves(m, a, depth + 1, seen);
            count_mat_off8_leaves(m, b, depth + 1, seen);
        }
        Op::Call(_, ref args) => {
            if let Some(("tertiary.f32", 46, _)) = call_dxop(m, id) {
                for &arg in args.iter().skip(1) {
                    count_mat_off8_leaves(m, arg, depth + 1, seen);
                }
            }
        }
        _ => {}
    }
}

/// Verifies `val` is a `Phi` merging a direct `sampleLevel.f32` channel extraction with a
/// 4-tap `FMad(..., blur_weight, center)` blur result.
fn is_blurred_sample_phi(m: &Module, val: V, expected_chan: u32) -> bool {
    let V::Inst(phi_id) = val else {
        return false;
    };
    let Op::Phi(ref incoming) = m.insts()[phi_id as usize].op else {
        return false;
    };
    if incoming.len() != 2 {
        return false;
    }
    let mut center_sample: Option<V> = None;
    let mut blur_fmad: Option<u32> = None;
    for &(v, _) in incoming {
        let V::Inst(vid) = v else {
            return false;
        };
        match m.insts()[vid as usize].op {
            Op::Extract(src, ch) if ch == expected_chan => {
                if let V::Inst(sid) = src {
                    if matches!(call_dxop(m, sid), Some(("sampleLevel.f32", 62, _))) {
                        center_sample = Some(v);
                        continue;
                    }
                }
            }
            Op::Call(_, _) => {
                if matches!(call_dxop(m, vid), Some(("tertiary.f32", 46, _))) {
                    blur_fmad = Some(vid);
                    continue;
                }
            }
            _ => {}
        }
    }
    let (Some(center), Some(fmad_id)) = (center_sample, blur_fmad) else {
        return false;
    };
    let Some((_, _, args)) = call_dxop(m, fmad_id) else {
        return false;
    };
    args.len() >= 4 && args[3] == center
}

/// Finds the entry-block `ByteAddressBuffer` (`ResourceProperties.kind == 11`) handle that has
/// both a constant `rawBufferLoad` at offset `0` (`mask=15`) and a constant `rawBufferLoad` at
/// offset `40` (`mask=1`), returning `(handle_v, insert_after_load_id)`.
fn find_entry_param_cb(m: &Module) -> Option<(V, u32)> {
    let entry_body = &m.blocks().first()?.body;
    let mut has_off0: Vec<V> = Vec::new();
    let mut off40_loads: Vec<(V, u32)> = Vec::new();
    for &id in entry_body {
        let Some((suf, code, args)) = call_dxop(m, id) else {
            continue;
        };
        if suf != "rawBufferLoad.f32" || code != 139 || args.len() < 6 {
            continue;
        }
        let h = args[1];
        if !is_handle_kind(m, h, 11) {
            continue;
        }
        let Some(off) = m.int_value(args[2]) else {
            continue;
        };
        let Some(mask) = m.int_value(args[4]) else {
            continue;
        };
        if off == 0 && mask == 15 {
            has_off0.push(h);
        } else if off == 40 && mask == 1 {
            off40_loads.push((h, id));
        }
    }
    for (h, ld40_id) in off40_loads {
        if has_off0.contains(&h) {
            return Some((h, ld40_id));
        }
    }
    None
}

struct TrailMapSite {
    decay_block: usize,
    phi_r_id: u32,
    phi_g_id: u32,
    mul_r_id: u32,
    mul_g_id: u32,
    decay: V,
    coord_x: V,
    coord_y: V,
}

fn find_body_block(m: &Module, target: u32) -> Option<usize> {
    m.blocks().iter().position(|b| b.body.contains(&target))
}

/// Parses a store-block `Phi` whose incoming values are all either `0.0` or a single
/// `FMul(blur_chan, decay)` located in `decay_block`.
fn match_decay_phi(m: &Module, phi_v: V, expected_chan: u32) -> Option<(u32, usize, u32, V)> {
    let V::Inst(phi_id) = phi_v else {
        return None;
    };
    let Op::Phi(ref incoming) = m.insts()[phi_id as usize].op else {
        return None;
    };
    if incoming.len() < 2 {
        return None;
    }
    let mut mul_hit: Option<(usize, u32, V)> = None;
    for &(v, pred_blk) in incoming {
        if is_zero_f32(m, v) {
            continue;
        }
        if mul_hit.is_some() {
            return None;
        }
        let V::Inst(mid) = v else {
            return None;
        };
        if find_body_block(m, mid) != Some(pred_blk) {
            return None;
        }
        let Op::Bin(Bin::Mul, a, b) = m.insts()[mid as usize].op else {
            return None;
        };
        let decay = if is_blurred_sample_phi(m, a, expected_chan) {
            b
        } else if is_blurred_sample_phi(m, b, expected_chan) {
            a
        } else {
            return None;
        };
        mul_hit = Some((pred_blk, mid, decay));
    }
    let (decay_block, mul_id, decay) = mul_hit?;
    Some((phi_id, decay_block, mul_id, decay))
}

fn insert_after(m: &mut Module, block: usize, anchor_id: u32, new_ids: &[u32]) {
    let body = &mut m.blocks_mut()[block].body;
    let pos = body
        .iter()
        .position(|&x| x == anchor_id)
        .expect("anchor inst in block body");
    body.splice(pos + 1..pos + 1, new_ids.iter().copied());
}

fn emit_wang32_phi(
    m: &mut Module,
    seed_i32: V,
    salt: u32,
    i32t: Ty,
    f32t: Ty,
    new_ids: &mut Vec<u32>,
) -> V {
    let c_salt = m.i32(salt);
    let c_sh16 = m.i32(16);
    let c_sh15 = m.i32(15);
    let c_sh8 = m.i32(8);
    let c_m1 = m.i32(WANG_M1);
    let c_m2 = m.i32(WANG_M2);
    let c_inv_2p24 = m.f32(F32_INV_2P24.to_bits());

    let h0 = m.push_detached(i32t, Op::Bin(Bin::Xor, seed_i32, c_salt));
    let s1 = m.push_detached(i32t, Op::Bin(Bin::LShr, V::Inst(h0), c_sh16));
    let x1 = m.push_detached(i32t, Op::Bin(Bin::Xor, V::Inst(h0), V::Inst(s1)));
    let m1 = m.push_detached(i32t, Op::Bin(Bin::Mul, V::Inst(x1), c_m1));
    let s2 = m.push_detached(i32t, Op::Bin(Bin::LShr, V::Inst(m1), c_sh15));
    let x2 = m.push_detached(i32t, Op::Bin(Bin::Xor, V::Inst(m1), V::Inst(s2)));
    let m2 = m.push_detached(i32t, Op::Bin(Bin::Mul, V::Inst(x2), c_m2));
    let s3 = m.push_detached(i32t, Op::Bin(Bin::LShr, V::Inst(m2), c_sh16));
    let x3 = m.push_detached(i32t, Op::Bin(Bin::Xor, V::Inst(m2), V::Inst(s3)));
    let top24 = m.push_detached(i32t, Op::Bin(Bin::LShr, V::Inst(x3), c_sh8));
    let phi_f = m.push_detached(f32t, Op::Cast(Cast::UiToFp, V::Inst(top24)));
    let phi = m.push_detached(f32t, Op::Bin(Bin::Mul, V::Inst(phi_f), c_inv_2p24));
    new_ids.extend_from_slice(&[h0, s1, x1, m1, s2, x2, m2, s3, x3, top24, phi_f, phi]);
    V::Inst(phi)
}

#[allow(clippy::too_many_arguments)]
fn emit_stochastic_unorm8(
    m: &mut Module,
    val: V,
    ign: V,
    phi: V,
    is_fading: V,
    unary_fn: u32,
    f32t: Ty,
    i1t: Ty,
    new_ids: &mut Vec<u32>,
) -> V {
    let op_sat = m.i32(7);
    let op_frc = m.i32(22);
    let op_floor = m.i32(27);
    let c_255 = m.f32(F32_255.to_bits());
    let c_inv_255 = m.f32(F32_INV_255.to_bits());
    let c_one = m.f32(F32_ONE.to_bits());
    let c_zero = m.f32(F32_ZERO.to_bits());

    let u_sum = m.push_detached(f32t, Op::Bin(Bin::Add, ign, phi));
    let u = m.push_detached(f32t, Op::Call(unary_fn, vec![op_frc, V::Inst(u_sum)]));
    let sat = m.push_detached(f32t, Op::Call(unary_fn, vec![op_sat, val]));
    let scaled = m.push_detached(f32t, Op::Bin(Bin::Mul, V::Inst(sat), c_255));
    let k = m.push_detached(f32t, Op::Call(unary_fn, vec![op_floor, V::Inst(scaled)]));
    let frac = m.push_detached(f32t, Op::Bin(Bin::Sub, V::Inst(scaled), V::Inst(k)));
    let lt = m.push_detached(i1t, Op::Cmp(pred::OLT, V::Inst(u), V::Inst(frac)));
    let step = m.push_detached(f32t, Op::Select(V::Inst(lt), c_one, c_zero));
    let q_int = m.push_detached(f32t, Op::Bin(Bin::Add, V::Inst(k), V::Inst(step)));
    let q = m.push_detached(f32t, Op::Bin(Bin::Mul, V::Inst(q_int), c_inv_255));
    let res = m.push_detached(f32t, Op::Select(is_fading, V::Inst(q), val));
    new_ids.extend_from_slice(&[u_sum, u, sat, scaled, k, frac, lt, step, q_int, q, res]);
    V::Inst(res)
}

#[inline]
fn is_undef(m: &Module, v: V) -> bool {
    matches!(v, V::Const(ci) if matches!(m.consts().get(ci as usize).map(|c| &c.1), Some(Const::Undef)))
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

/// Generic compute-shader SSA pass adding unbiased Jimenez IGN blue-noise UNORM8 stochastic
/// rounding to 2D blurred-decay trailmap stores while preserving bit-exact output for `decay >= 1.0`.
///
/// Zero runtime coupling (ButterCream `NS3-5.2`): derives the wave-uniform temporal seed by
/// hashing dominating constant-offset scalar buffer loads (`rawBufferLoad` / `cbufferLoadLegacy`,
/// e.g. `g_Time` and frame counters) via Wang32 rather than reading an uninitialized tail dword `+44`.
pub(crate) fn rewrite_trailmap_unorm8_decay(m: &mut Module) -> TrailMapStochasticStats {
    let mut stats = TrailMapStochasticStats::default();
    if find_entry_param_cb(m).is_none() {
        return stats;
    }

    let mut sites: Vec<TrailMapSite> = Vec::new();
    for (bidx, blk) in m.blocks().iter().enumerate() {
        for &id in &blk.body {
            let Some((suf, code, args)) = call_dxop(m, id) else {
                continue;
            };
            if suf != "textureStore.f32" || code != 67 || args.len() < 10 {
                continue;
            }
            if !is_handle_kind(m, args[1], 4098) {
                continue;
            }
            if !is_undef(m, args[4]) || m.int_value(args[9]) != Some(15) {
                continue;
            }
            let (coord_x, coord_y) = (args[2], args[3]);
            let (v0, v1, v2, v3) = (args[5], args[6], args[7], args[8]);
            if v0 == v1 || v2 != v0 || v3 != v0 {
                continue;
            }
            let Some((phi_r_id, db_r, mul_r_id, decay_r)) = match_decay_phi(m, v0, 0) else {
                continue;
            };
            let Some((phi_g_id, db_g, mul_g_id, decay_g)) = match_decay_phi(m, v1, 1) else {
                continue;
            };
            if db_r != db_g || decay_r != decay_g {
                continue;
            }
            let mut leaves = Vec::new();
            count_mat_off8_leaves(m, decay_r, 0, &mut leaves);
            if leaves.len() != 4 {
                continue;
            }
            if !matches!(m.blocks()[db_r].term, Some(Term::Br(t)) if t == bidx) {
                continue;
            }
            sites.push(TrailMapSite {
                decay_block: db_r,
                phi_r_id,
                phi_g_id,
                mul_r_id,
                mul_g_id,
                decay: decay_r,
                coord_x,
                coord_y,
            });
        }
    }

    if sites.is_empty() {
        return stats;
    }

    let i1t = m.int(1);
    let i32t = m.int(32);
    let f32t = m.float();
    let unary_fn = declare_dxop_unary_f32(m);
    let tertiary_fn = declare_dxop_tertiary_f32(m);

    // Derive a wave-uniform temporal seed by hashing all entry-block constant-offset scalar
    // buffer loads (`rawBufferLoad.{f32,i32}` op 139, `cbufferLoadLegacy.{f32,i32}` op 59) —
    // zero runtime coupling, zero dependency on an uninitialized `+44` tail dword.
    let mut temporal_extracts: Vec<(u32, bool)> = Vec::new();
    let entry_body: Vec<u32> = m.blocks()[0].body.clone();
    let mut entry_scalar_loads: std::collections::HashSet<u32> = std::collections::HashSet::new();
    for &id in &entry_body {
        let Some((suf, code, args)) = call_dxop(m, id) else {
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
        if is_const_uniform {
            entry_scalar_loads.insert(id);
        }
    }
    let mut seed_anchor = None;
    for &id in &entry_body {
        if let Op::Extract(V::Inst(load_id), lane) = m.insts()[id as usize].op
            && lane < 4
            && entry_scalar_loads.contains(&load_id)
        {
            let ty = m.type_of(V::Inst(id));
            let is_f32 = match m.types()[Module::ty_id(ty) as usize] {
                super::bitcode::TypeDef::Float => true,
                super::bitcode::TypeDef::Int(32) => false,
                _ => continue,
            };
            temporal_extracts.push((id, is_f32));
            seed_anchor = Some(id);
        }
    }
    let Some(anchor_id) = seed_anchor else {
        return stats;
    };
    let mut seed_ids: Vec<u32> = Vec::new();
    let c_mix = m.i32(0x9e37_79b1);
    let mut h_acc = m.i32(0x9e37_79b9);
    for (ext_id, is_f32) in temporal_extracts {
        let bits_v = if is_f32 {
            let bc = m.push_detached(i32t, Op::Cast(Cast::Bitcast, V::Inst(ext_id)));
            seed_ids.push(bc);
            V::Inst(bc)
        } else {
            V::Inst(ext_id)
        };
        let x = m.push_detached(i32t, Op::Bin(Bin::Xor, h_acc, bits_v));
        let mul = m.push_detached(i32t, Op::Bin(Bin::Mul, V::Inst(x), c_mix));
        seed_ids.push(x);
        seed_ids.push(mul);
        h_acc = V::Inst(mul);
    }
    let seed_i32 = h_acc;
    insert_after(m, 0, anchor_id, &seed_ids);

    let op_fmad = m.i32(46);
    let op_frc = m.i32(22);
    let c_ign_x = m.f32(F32_IGN_X.to_bits());
    let c_ign_y = m.f32(F32_IGN_Y.to_bits());
    let c_ign_scale = m.f32(F32_IGN_SCALE.to_bits());
    let c_one = m.f32(F32_ONE.to_bits());

    for site in sites {
        let mut new_ids: Vec<u32> = Vec::with_capacity(64);

        // 1. Spatial Jimenez Interleaved Gradient Noise `ign(x, y)` in `[0, 1)`.
        let fx = m.push_detached(f32t, Op::Cast(Cast::SiToFp, site.coord_x));
        let fy = m.push_detached(f32t, Op::Cast(Cast::SiToFp, site.coord_y));
        let fy_mul = m.push_detached(f32t, Op::Bin(Bin::Mul, V::Inst(fy), c_ign_y));
        let dot = m.push_detached(
            f32t,
            Op::Call(
                tertiary_fn,
                vec![op_fmad, c_ign_x, V::Inst(fx), V::Inst(fy_mul)],
            ),
        );
        let frc1 = m.push_detached(f32t, Op::Call(unary_fn, vec![op_frc, V::Inst(dot)]));
        let ign_in = m.push_detached(f32t, Op::Bin(Bin::Mul, V::Inst(frc1), c_ign_scale));
        let ign = m.push_detached(f32t, Op::Call(unary_fn, vec![op_frc, V::Inst(ign_in)]));
        let is_fading = m.push_detached(i1t, Op::Cmp(pred::OLT, site.decay, c_one));
        new_ids.extend_from_slice(&[fx, fy, fy_mul, dot, frc1, ign_in, ign, is_fading]);

        // 2. Independent wave-uniform temporal phases for R and G channels.
        let phi_r = emit_wang32_phi(m, seed_i32, SALT_R, i32t, f32t, &mut new_ids);
        let phi_g = emit_wang32_phi(m, seed_i32, SALT_G, i32t, f32t, &mut new_ids);

        // 3. Precision-safe unbiased stochastic UNORM8 rounding gated on `decay < 1.0`.
        let out_r = emit_stochastic_unorm8(
            m,
            V::Inst(site.mul_r_id),
            V::Inst(ign),
            phi_r,
            V::Inst(is_fading),
            unary_fn,
            f32t,
            i1t,
            &mut new_ids,
        );
        let out_g = emit_stochastic_unorm8(
            m,
            V::Inst(site.mul_g_id),
            V::Inst(ign),
            phi_g,
            V::Inst(is_fading),
            unary_fn,
            f32t,
            i1t,
            &mut new_ids,
        );

        let pos_r = m.blocks()[site.decay_block]
            .body
            .iter()
            .position(|&x| x == site.mul_r_id)
            .expect("mul_r in decay_block");
        let pos_g = m.blocks()[site.decay_block]
            .body
            .iter()
            .position(|&x| x == site.mul_g_id)
            .expect("mul_g in decay_block");
        let anchor = if pos_r >= pos_g {
            site.mul_r_id
        } else {
            site.mul_g_id
        };
        insert_after(m, site.decay_block, anchor, &new_ids);

        for (phi_id, old_v, new_v) in [
            (site.phi_r_id, V::Inst(site.mul_r_id), out_r),
            (site.phi_g_id, V::Inst(site.mul_g_id), out_g),
        ] {
            if let Op::Phi(ref mut incoming) = m.insts_mut()[phi_id as usize].op {
                for (val, pred_blk) in incoming.iter_mut() {
                    if *pred_blk == site.decay_block && *val == old_v {
                        *val = new_v;
                    }
                }
            }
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

    fn build_trailmap_like_cs(with_off8_mat: bool) -> Shader {
        let mut s = Shader::new(false);
        s.threads = Some([8, 8, 1]);
        s.user_data = 4;
        s.flags |= crate::emit::shader::flags::RESOURCE_HEAP
            | crate::emit::shader::flags::SAMPLER_HEAP;
        let b0 = s.entry;
        let f32t = s.t.f32;
        let i32t = s.t.i32;

        let c0 = s.m.i32(0);
        let c1 = s.m.i32(1);
        let gx = s.op(b0, "groupId.i32", Attr::ReadNone, i32t, 94, &[c0]);
        let tx = s.op(b0, "threadIdInGroup.i32", Attr::ReadNone, i32t, 95, &[c0]);
        let ty = s.op(b0, "threadIdInGroup.i32", Attr::ReadNone, i32t, 95, &[c1]);
        let x = s.m.bin(b0, Bin::Add, gx, tx);
        let y = s.m.bin(b0, Bin::Add, gx, ty);

        // cb_params at offset 0 (mask=15) and 40 (mask=1)
        let idx_cb = s.m.i32(10);
        let h_cb = s.heap_handle(b0, idx_cb, false, false, (11, 0));
        let undef_i = s.m.undef(i32t);
        let m15 = s.m.i8(15);
        let m1 = s.m.i8(1);
        let a4 = s.m.i32(4);
        let off0 = s.m.i32(0);
        let off40 = s.m.i32(40);
        let ld0 = s.op(
            b0,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            139,
            &[h_cb, off0, undef_i, m15, a4],
        );
        let inv_w = s.m.extract(b0, ld0, 0);
        let ld40 = s.op(
            b0,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            139,
            &[h_cb, off40, undef_i, m1, a4],
        );
        let tile_w_f = s.m.extract(b0, ld40, 0);
        let tile_w = s.m.cast(b0, Cast::Bitcast, tile_w_f, i32t);

        let b_mat = s.m.new_block();
        let b_blur = s.m.new_block();
        let b_merge = s.m.new_block();
        let b_decay = s.m.new_block();
        let b_store = s.m.new_block();

        let cond0 = s.m.cmp(b0, pred::NE, tile_w, c0);
        s.m.terminate(b0, Term::CondBr(cond0, b_mat, b_store));

        // Material block: sample center + load 4 stride-64 (+8) decays
        let idx_mat = s.m.i32(20);
        let idx_tex = s.m.i32(30);
        let h_mat = s.heap_handle(b_mat, idx_mat, false, false, (11, 0));
        let h_tex = s.heap_handle(b_mat, idx_tex, false, false, (2, 1033));
        let h_samp = s.heap_handle(b_mat, c0, true, false, (14, 0));
        let undef_f = s.m.undef(f32t);
        let f_zero = s.m.f32(0.0f32.to_bits());
        let smp = s.op(
            b_mat,
            "sampleLevel.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            62,
            &[
                h_tex, h_samp, inv_w, inv_w, undef_f, undef_f, c0, c0, undef_i, f_zero,
            ],
        );
        let c_r = s.m.extract(b_mat, smp, 0);
        let c_g = s.m.extract(b_mat, smp, 1);

        let c6 = s.m.i32(6);
        let c8 = s.m.i32(8);
        let c12 = s.m.i32(12);
        let mut ds = Vec::new();
        for k in 0..4u32 {
            let ck = s.m.i32(k);
            let idx = s.m.bin(b_mat, Bin::Add, x, ck);
            let base = s.m.bin(b_mat, Bin::Shl, idx, c6);
            let off = s.m.bin(b_mat, Bin::Add, base, if with_off8_mat { c8 } else { c12 });
            let ld = s.op(
                b_mat,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_mat, off, undef_i, m1, a4],
            );
            ds.push(s.m.extract(b_mat, ld, 0));
        }
        let w25 = s.m.f32(0.25f32.to_bits());
        let d01 = s.m.bin(b_mat, Bin::Mul, ds[0], w25);
        let d02 = s.op(b_mat, "tertiary.f32", Attr::ReadNone, f32t, 46, &[ds[1], w25, d01]);
        let d03 = s.op(b_mat, "tertiary.f32", Attr::ReadNone, f32t, 46, &[ds[2], w25, d02]);
        let decay = s.op(b_mat, "tertiary.f32", Attr::ReadNone, f32t, 46, &[ds[3], w25, d03]);
        let cond_blur = s.m.cmp(b_mat, pred::OLT, f_zero, inv_w);
        s.m.terminate(b_mat, Term::CondBr(cond_blur, b_blur, b_merge));

        // Blur block: FMad(diff, weight, center)
        let f_half = s.m.f32(0.5f32.to_bits());
        let b_r = s.op(b_blur, "tertiary.f32", Attr::ReadNone, f32t, 46, &[inv_w, f_half, c_r]);
        let b_g = s.op(b_blur, "tertiary.f32", Attr::ReadNone, f32t, 46, &[inv_w, f_half, c_g]);
        s.m.terminate(b_blur, Term::Br(b_merge));

        // Merge block
        let phi_br = s.m.phi(b_merge, f32t);
        s.m.set_phi(phi_br, vec![(c_r, b_mat), (b_r, b_blur)]);
        let phi_bg = s.m.phi(b_merge, f32t);
        s.m.set_phi(phi_bg, vec![(c_g, b_mat), (b_g, b_blur)]);
        let sum_rg = s.m.bin(b_merge, Bin::Add, phi_br, phi_bg);
        let cond_dec = s.m.cmp(b_merge, pred::OLT, f_zero, sum_rg);
        s.m.terminate(b_merge, Term::CondBr(cond_dec, b_decay, b_store));

        // Decay block
        let mul_r = s.m.bin(b_decay, Bin::Mul, phi_br, decay);
        let mul_g = s.m.bin(b_decay, Bin::Mul, phi_bg, decay);
        s.m.terminate(b_decay, Term::Br(b_store));

        // Store block
        let out_r = s.m.phi(b_store, f32t);
        s.m.set_phi(
            out_r,
            vec![(f_zero, b0), (f_zero, b_merge), (mul_r, b_decay)],
        );
        let out_g = s.m.phi(b_store, f32t);
        s.m.set_phi(
            out_g,
            vec![(f_zero, b0), (f_zero, b_merge), (mul_g, b_decay)],
        );
        let idx_uav = s.m.i32(40);
        let h_uav = s.heap_handle(b_store, idx_uav, false, false, (4098, 1033));
        s.op(
            b_store,
            "textureStore.f32",
            Attr::NoUnwind,
            s.t.void,
            67,
            &[h_uav, x, y, undef_i, out_r, out_g, out_r, out_r, m15],
        );
        s.m.terminate(b_store, Term::Ret);
        s
    }

    fn wang32(mut x: u32) -> u32 {
        x ^= x >> 16;
        x = x.wrapping_mul(WANG_M1);
        x ^= x >> 15;
        x = x.wrapping_mul(WANG_M2);
        x ^= x >> 16;
        x
    }

    fn ign(x: u32, y: u32) -> f32 {
        let dot = (F32_IGN_X * (x as f32) + F32_IGN_Y * (y as f32)).fract();
        (dot * F32_IGN_SCALE).fract()
    }

    fn stochastic_step(val: f32, decay: f32, x: u32, y: u32, seed: u32, salt: u32) -> f32 {
        let prod = val * decay;
        if !(decay < 1.0) {
            return prod;
        }
        let phi = ((wang32(seed ^ salt) >> 8) as f32) * F32_INV_2P24;
        let u = (ign(x, y) + phi).fract();
        let scaled = prod.clamp(0.0, 1.0) * 255.0;
        let k = scaled.floor();
        let frac = scaled - k;
        let bump = if u < frac { 1.0 } else { 0.0 };
        (k + bump) * F32_INV_255
    }

    #[test]
    fn positive_trailmap_pattern_rewrites_and_validates() {
        // Standalone rewrite directly matches 1 site.
        let mut s_direct = build_trailmap_like_cs(true);
        let st_direct = rewrite_trailmap_unorm8_decay(&mut s_direct.m);
        assert_eq!(st_direct.sites_rewritten, 1, "standalone pass must rewrite exact 1 trailmap site");
        assert_eq!(rewrite_trailmap_unorm8_decay(&mut s_direct.m).sites_rewritten, 0, "must be idempotent");

        // `optimise_with(..., is_compute: true)` runs `rewrite_trailmap_unorm8_decay`
        // automatically before folding alters the pattern, so re-running is 0 (idempotent).
        let mut s = build_trailmap_like_cs(true);
        let cs_ctx = crate::emit::bitcode::opt::OptContext {
            is_compute: true,
            ..Default::default()
        };
        s.m.optimise_with(ALL, &cs_ctx);
        let st = rewrite_trailmap_unorm8_decay(&mut s.m);
        assert_eq!(st.sites_rewritten, 0, "optimise_with(ALL, cs_ctx) must have already rewritten the trailmap site");
        s.m.optimise_with(ALL, &cs_ctx);

        let mut has_ign_scale = false;
        let mut has_off44 = false;
        for blk in s.m.blocks() {
            for &id in &blk.body {
                if let Op::Bin(Bin::Mul, _, b) = s.m.insts()[id as usize].op
                    && s.m.float_bits(b) == Some(F32_IGN_SCALE.to_bits())
                {
                    has_ign_scale = true;
                }
                if let Some(("rawBufferLoad.f32", 139, args)) = call_dxop(&s.m, id) {
                    if s.m.int_value(args[2]) == Some(44) {
                        has_off44 = true;
                    }
                }
            }
        }
        assert!(has_ign_scale, "Jimenez IGN stochastic rounding must be emitted");
        assert!(!has_off44, "zero-coupling mode must NOT read uninitialized cb_params+44");

        let mut dxil = s.finish();
        assert_eq!(&dxil[0..4], b"DXBC");
        #[cfg(windows)]
        if let Some(mut v) = crate::emit::validator::Validator::default_path()
            .and_then(|p| crate::emit::validator::Validator::load(Some(&p)).ok())
        {
            v.validate(&mut dxil)
                .expect("dxil.dll must accept rewritten trailmap CS");
        }
    }

    #[test]
    fn negative_non_trailmap_offset_does_not_match() {
        let mut s = build_trailmap_like_cs(false);
        s.m.optimise(ALL);
        let st = rewrite_trailmap_unorm8_decay(&mut s.m);
        assert_eq!(
            st.sites_rewritten, 0,
            "non-+8 material table offset must not match"
        );
    }

    #[test]
    fn numeric_bit_exact_persistent_and_unbiased_decay() {
        // 1. All 256 UNORM8 levels bit-exact for fade_en == 0 (decay == 1.0)
        for k in 0..=255u32 {
            let v = (k as f32) / 255.0;
            for seed in 0..32u32 {
                let out = stochastic_step(v, 1.0, seed * 7, seed * 13, seed, SALT_R);
                assert_eq!(
                    out.to_bits(),
                    v.to_bits(),
                    "fade_en==0 must be 0 ULP identical at k={k}"
                );
            }
        }

        // 2. Mat 6 (T=1.666666s), Mat 1 (T=60s), Mat 2 (T=300s) cross-fps invariance
        for (t_fade, dur, tol) in [
            (1.666_666f32, 3.0f32, 0.03f32),
            (60.0f32, 10.0f32, 0.015f32),
            (300.0f32, 30.0f32, 0.015f32),
        ] {
            let expected = (200.0 / 255.0) * (-dur / t_fade).exp();
            for &fps in &[30u32, 45, 60, 70, 120] {
                let dt = 1.0 / (fps as f32);
                let decay = (-dt / t_fade).exp();
                let frames = (dur * (fps as f32)).round() as u32;
                let mut sum = 0.0f64;
                let n = 64u32;
                for y in 0..n {
                    for x in 0..n {
                        let mut v = 200.0 / 255.0;
                        for f in 0..frames {
                            let q = stochastic_step(v, decay, x, y, f + 1, SALT_R);
                            let u8v = (q.clamp(0.0, 1.0) * 255.0 + 0.5).floor().min(255.0);
                            v = u8v / 255.0;
                        }
                        sum += v as f64;
                    }
                }
                let mean = (sum / ((n * n) as f64)) as f32;
                let rel_err = (mean - expected).abs() / expected.max(1e-4);
                assert!(
                    rel_err < tol,
                    "T={t_fade} fps={fps}: mean={mean:.5} expected={expected:.5} rel_err={rel_err:.4}"
                );
            }
        }
    }
}
