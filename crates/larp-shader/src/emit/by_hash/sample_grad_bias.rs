//! Native Mid-IR replacement for `shaders/replace/d4f7cbbbf181e452.pixel.hlsl` (`W17B-2`).
//!
//! [`Module::road_normal_gradients`] (`emit/bitcode/opt.rs`) already converts the four
//! concrete-road normal-map `dx.op.sample.f32` reads of `d4f7cbbbf181e452` (`ROAD_MATERIAL`)
//! into `dx.op.sampleGrad.f32` calls using hoisted fine derivatives at the dominating join.
//!
//! When `LARP_SAMPLER_SECONDARY_BIAS=1` and no non-zero numeric `LARP_MIP_BIAS` override is
//! active, the console applies a negative upscaler LOD bias (`log2(render / output) - 1`,
//! never below `-2`) to material samplers. Concrete road grooves alias under that bias and
//! produce moving headlight rings. This pass mirrors `d4f7cbbbf181e452.pixel.hlsl`'s
//! `unbiased_gradients()` verbatim on the four `dx.op.sampleGrad.f32` normal-map reads:
//!
//! ```text
//! e      = t_tables.Load(((ud[2].x >> 5) + 55) << 2)
//! heap   = int(e) < 0
//! slot   = umin(heap ? HEAP_VIEW_SLOT : e, NULL_SLOT)
//! at     = heap ? ((e << 4) | ((e >> 26) & 12)) : t_shifts.Load(umin(e, SLOT_STRIDES_COUNT - 1) << 2)
//! render = asfloat(ResourceDescriptorHeap[slot].Load(at + 1996))
//! output = asfloat(ResourceDescriptorHeap[slot].Load(at + 2012))
//! sizes  = render >= 1.0 && render <= 16384.0 && output >= 1.0 && output <= 16384.0
//! g      = sizes ? clamp(2.0 * output / render, 1.0, 4.0) : 1.0
//! ```
//!
//! Includes W8D-3 off-16 `BYTES_IN_HEAP` bit-28..29 unpacking (`(e >> 26) & 12`).
//! Fail-closed: makes zero changes unless the active shader hash is `ROAD_MATERIAL`, the
//! secondary mip-bias gate is enabled, a valid published view-heap limit is active, exactly
//! four `dx.op.sampleGrad.f32` sites exist, and dominating `t252`, `t253`, and `ud[2].x`
//! definitions are found.
//!
//! Zero `isfinite()` calls; purely IEEE-754 ordered range checks (`OGE`/`OLE`).
//!
//! ## Coordinator Wiring (2 places, 0 visibility changes)
//! 1. Inside `crates/larp-shader/src/emit/bitcode/opt.rs` (child module of `opt`, full access
//!    to `Module` internals):
//!    ```rust
//!    #[path = "../by_hash/sample_grad_bias.rs"]
//!    mod sample_grad_bias;
//!    ```
//! 2. Immediately after `p.run(self, "road_normal_gradients", Self::road_normal_gradients);`:
//!    ```rust
//!    if crate::emit::by_hash::current_hash() == ROAD_MATERIAL && !self.blocks.is_empty() {
//!        p.run(self, "sample_grad_bias", sample_grad_bias::apply);
//!    }
//!    ```
//! 3. Once wired (and `LARP_SAMPLER_SECONDARY_BIAS` / `LARP_MIP_BIAS` fed into the per-hash
//!    cache key for `ROAD_MATERIAL` in `by_hash.rs`), delete
//!    `shaders/replace/d4f7cbbbf181e452.pixel.hlsl` and remove `ROADS` gating from
//!    `crates/larp-gpu/src/shader_replace.rs` (`-4,986` LOC).

use std::collections::HashMap;

use super::{Attr, Bin, Cast, Module, Op, ROAD_MATERIAL, V, pred};
use crate::emit::shader::{
    PS_USER_DATA_REG, SLOT_SHIFTS, SLOT_STRIDES_COUNT, SLOT_TABLES, SLOT_TABLES_PS,
    TABLE_SLOT_MASK, USER_DATA_SPACE, VIRTUAL_VIEWS_MAX, heap_view_slot,
    indirection_table_enabled, view_heap_limit,
};

/// `dx.op.sampleGrad.f32` opcode and argument positions (including opcode at `[0]`).
const SAMPLE_GRAD_OP: &str = "dx.op.sampleGrad.f32";
const SAMPLE_GRAD_OPCODE: i64 = 63;
const SAMPLE_GRAD_ARGS: usize = 17;
/// `[ddx0, ddx1, ddy0, ddy1]` indices inside `dx.op.sampleGrad.f32` call args.
const GRAD_ARG_INDICES: [usize; 4] = [10, 11, 13, 14];

/// Pure gate matching `crates/larp-gpu/src/shader_replace.rs::upscaler_bias_is_whole_for`.
/// Enabled strictly when `LARP_SAMPLER_SECONDARY_BIAS=1` and no non-zero numeric
/// `LARP_MIP_BIAS` override is set.
pub(super) fn enabled_for(secondary_bias: bool, mip_bias_raw: Option<&str>) -> bool {
    if !secondary_bias {
        return false;
    }
    let by_hand = mip_bias_raw.is_some_and(|v| {
        let s = v.trim();
        if s.is_empty() || s.eq_ignore_ascii_case("auto") || s.eq_ignore_ascii_case("auto-soft") {
            return false;
        }
        s.parse::<f32>().is_ok_and(|off| off != 0.0)
    });
    !by_hand
}

pub(in crate::emit) fn enabled() -> bool {
    let sec = std::env::var("LARP_SAMPLER_SECONDARY_BIAS").is_ok_and(|v| v.trim() == "1");
    let mip = std::env::var("LARP_MIP_BIAS").ok();
    enabled_for(sec, mip.as_deref())
}

static APPLIED_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn applied_count() -> u64 {
    APPLIED_COUNT.load(std::sync::atomic::Ordering::Relaxed)
}

/// Pure test for whether a view-heap limit pair is a valid published layout
/// (`set_view_heap_limit` and `set_view_title_limit` both published, with
/// `heap_view_slot() = view_title_limit() + 1` strictly below `null_slot`).
pub(super) fn valid_heap_layout(null_slot: u32, heap_slot: u32) -> bool {
    null_slot > 0 && heap_slot > 1 && heap_slot < null_slot
}

/// Scales the four normal-map `dx.op.sampleGrad.f32` gradients of `ROAD_MATERIAL`
/// (`d4f7cbbbf181e452`) by `unbiased_gradients(ud[2].x)` when `LARP_SAMPLER_SECONDARY_BIAS=1`.
pub(super) fn apply(m: &mut Module) -> bool {
    if crate::emit::by_hash::current_hash() != ROAD_MATERIAL {
        return false;
    }
    if !enabled() {
        return false;
    }
    let null_slot = view_heap_limit();
    let heap_slot = heap_view_slot();
    if !valid_heap_layout(null_slot, heap_slot) {
        return false;
    }
    if apply_with_layout_mode_ind(
        m,
        null_slot,
        heap_slot,
        crate::emit::direct_sm66_bindless(),
        indirection_table_enabled(),
    ) {
        APPLIED_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    } else {
        false
    }
}

/// Core IR rewrite parameterized on `(null_slot, heap_slot)` for deterministic unit testing.
#[cfg(test)]
pub(super) fn apply_with_layout(m: &mut Module, null_slot: u32, heap_slot: u32) -> bool {
    apply_with_layout_mode(m, null_slot, heap_slot, false)
}

/// Core IR rewrite supporting both legacy `t252`(+optional `t253`) and direct SM 6.6 bindless
/// (`LARP_DIRECT_SM66_BINDLESS=1`, where `t252`/`t253` are omitted and the view slot is either
/// indirected through `IndirectionTable` at `heap_slot + 3` on capped heaps or directly
/// `umin((ud[2].x >> 5) + 55, null_slot)` on uncapped wide heaps).
#[cfg(test)]
pub(super) fn apply_with_layout_mode(
    m: &mut Module,
    null_slot: u32,
    heap_slot: u32,
    direct_sm66: bool,
) -> bool {
    apply_with_layout_mode_ind(m, null_slot, heap_slot, direct_sm66, true)
}

pub(super) fn apply_with_layout_mode_ind(
    m: &mut Module,
    null_slot: u32,
    heap_slot: u32,
    direct_sm66: bool,
    indirection_on: bool,
) -> bool {
    if m.blocks.is_empty() || !valid_heap_layout(null_slot, heap_slot) {
        return false;
    }
    let reached = m.reached();
    let mut def_block: HashMap<u32, usize> = HashMap::new();
    let mut def_pos: HashMap<u32, usize> = HashMap::new();
    for (b, blk) in m.blocks.iter().enumerate() {
        if !reached[b] {
            continue;
        }
        for &id in &blk.phis {
            def_block.insert(id, b);
        }
        for (pos, &id) in blk.body.iter().enumerate() {
            def_block.insert(id, b);
            def_pos.insert(id, pos);
        }
    }

    // Collect the four normal-map `sampleGrad.f32` reads produced by `road_normal_gradients`.
    let mut sites: Vec<(usize, usize, u32)> = Vec::new();
    for (b, blk) in m.blocks.iter().enumerate() {
        if !reached[b] {
            continue;
        }
        for (at, &id) in blk.body.iter().enumerate() {
            let Some(args) = m.call_args(V::Inst(id), SAMPLE_GRAD_OP) else {
                continue;
            };
            if args.len() != SAMPLE_GRAD_ARGS
                || m.int_value(args[0]) != Some(SAMPLE_GRAD_OPCODE)
                || !m.undef_value(args[12])
                || !m.undef_value(args[15])
            {
                continue;
            }
            sites.push((b, at, id));
        }
    }
    if sites.len() != 4 {
        return false;
    }

    // Idempotence guard: skip if all four sites are already scaled by a common `select`.
    if already_scaled(m, &sites) {
        return false;
    }

    let tree = m.dominator_tree();
    let mut dom = sites[0].0;
    for &(b, _, _) in &sites[1..] {
        dom = tree.common(dom, b);
    }
    if !sites.iter().all(|&(b, _, _)| super::dominates(&tree.idom, dom, b)) {
        return false;
    }

    // If any site lies inside `dom` itself, insert right before the earliest one.
    let insert_at = sites
        .iter()
        .filter(|&&(b, _, _)| b == dom)
        .map(|&(_, at, _)| at)
        .min();

    let dominates_site = |id: u32| -> bool {
        let Some(&b) = def_block.get(&id) else {
            return false;
        };
        if b == dom {
            match insert_at {
                Some(limit) => def_pos.get(&id).is_some_and(|&pos| pos < limit),
                None => true,
            }
        } else {
            super::dominates(&tree.idom, b, dom)
        }
    };

    // Locate handles for `t_tables` (`t252`) and `t_shifts` (`t253`). Prefer
    // handles that already dominate `dom`, falling back to any existing handle
    // in `m` (which guarantees the resource is already declared in the root
    // signature and whose `createHandleFromBinding`/`annotateHandle` operands
    // are pure module constants that can be materialized cleanly in `dom`).
    let mut tables_dom: Option<V> = None;
    let mut shifts_dom: Option<V> = None;
    let mut tables_any: Option<V> = None;
    let mut shifts_any: Option<V> = None;
    for (b, blk) in m.blocks.iter().enumerate() {
        if !reached[b] {
            continue;
        }
        for &id in &blk.body {
            let h = V::Inst(id);
            match m.host_table_slot(h) {
                Some(SLOT_TABLES | SLOT_TABLES_PS) => {
                    if tables_any.is_none() {
                        tables_any = Some(h);
                    }
                    if tables_dom.is_none() && dominates_site(id) {
                        tables_dom = Some(h);
                    }
                }
                Some(SLOT_SHIFTS) => {
                    if shifts_any.is_none() {
                        shifts_any = Some(h);
                    }
                    if shifts_dom.is_none() && dominates_site(id) {
                        shifts_dom = Some(h);
                    }
                }
                _ => {}
            }
        }
    }
    let tables_src = tables_dom.or(tables_any);
    if tables_src.is_none() && !direct_sm66 {
        return false;
    }
    let shifts_src = shifts_dom.or(shifts_any);
    let sample_handle_ty = m
        .call_args(V::Inst(sites[0].2), SAMPLE_GRAD_OP)
        .map(|args| m.type_of(args[1]));

    // Locate `tables` (`ud[2].x`): extracted component 0 of `cbufferLoadLegacy.i32` on
    // `b0`/`b1, space0` row 2 (or `2 + row_off`), preferring one actually shifted right by 5.
    let tables = find_tables_dword(m, &reached, &dominates_site);
    let Some(tables) = tables else {
        return false;
    };

    // Emit `unbiased_gradients(tables)` into `dom` (right before `insert_at` if inside `dom`).
    let tail = insert_at.map(|at| m.blocks[dom].body.split_off(at));
    let g_unbiased = if let Some(src) = tables_src {
        let tables_h = match tables_dom {
            Some(h) => h,
            None => clone_singleton_handle(m, dom, src),
        };
        let shifts_h = match (shifts_dom, shifts_src) {
            (Some(h), _) => Some(h),
            (None, Some(sh_src)) => Some(clone_singleton_handle(m, dom, sh_src)),
            (None, None) => None, // LARP_PACKED_T252=1: 2-bit shift packed in e[29:28]
        };
        emit_unbiased_factor(m, dom, tables_h, shifts_h, tables, null_slot, heap_slot)
    } else {
        let Some(handle_ty) = sample_handle_ty else {
            return false;
        };
        let title_limit = heap_slot.saturating_sub(1);
        let use_indirection =
            indirection_on && title_limit > 0 && title_limit < VIRTUAL_VIEWS_MAX;
        if use_indirection && heap_slot.checked_add(3).is_none_or(|s| s >= null_slot) {
            return false;
        }
        emit_unbiased_factor_direct(
            m,
            dom,
            handle_ty,
            tables,
            null_slot,
            heap_slot,
            use_indirection,
        )
    };
    if let Some(rest) = tail {
        let added = m.blocks[dom].body.len() - insert_at.unwrap_or(0);
        m.blocks[dom].body.extend(rest);
        // Adjust indices for any sites that sit inside `dom`.
        for s in &mut sites {
            if s.0 == dom && s.1 >= insert_at.unwrap_or(0) {
                s.1 += added;
            }
        }
    }

    // Scale `ddx.xy` and `ddy.xy` on all four `sampleGrad.f32` sites (reverse order keeps `at`).
    sites.sort_unstable_by_key(|&(b, at, _)| (b, at));
    for &(block, at, id) in sites.iter().rev() {
        let rest = m.blocks[block].body.split_off(at);
        let mut new_args = match &m.insts[id as usize].op {
            Op::Call(_, args) => args.clone(),
            _ => unreachable!(),
        };
        for &idx in &GRAD_ARG_INDICES {
            new_args[idx] = m.bin(block, Bin::Mul, g_unbiased, new_args[idx]);
        }
        if let Op::Call(_, ref mut args) = m.insts[id as usize].op {
            *args = new_args;
        }
        m.blocks[block].body.extend(rest);
    }
    true
}

fn clone_singleton_handle(m: &mut Module, block: usize, src: V) -> V {
    let &[_, bound, props] = m
        .call_args(src, "dx.op.annotateHandle")
        .expect("verified host_table_slot handle")
    else {
        unreachable!()
    };
    let &[_, bind, index, nonuniform] = m
        .call_args(bound, "dx.op.createHandleFromBinding")
        .expect("verified host_table_slot binding")
    else {
        unreachable!()
    };
    let handle_ty = m.type_of(src);
    let new_bound = m.emit_dx_op(
        block,
        "createHandleFromBinding",
        Attr::ReadNone,
        handle_ty,
        217,
        &[bind, index, nonuniform],
    );
    m.emit_dx_op(
        block,
        "annotateHandle",
        Attr::ReadNone,
        handle_ty,
        216,
        &[new_bound, props],
    )
}

fn already_scaled(m: &Module, sites: &[(usize, usize, u32)]) -> bool {
    let mut common: Option<V> = None;
    for &(_, _, id) in sites {
        let Some(args) = m.call_args(V::Inst(id), SAMPLE_GRAD_OP) else {
            return false;
        };
        for &idx in &GRAD_ARG_INDICES {
            let Some(&Op::Bin(Bin::Mul, scale, _)) = m.op_of(args[idx]) else {
                return false;
            };
            if let Some(prev) = common {
                if prev != scale {
                    return false;
                }
            } else {
                common = Some(scale);
            }
        }
    }
    let Some(scale) = common else {
        return false;
    };
    matches!(
        m.op_of(scale),
        Some(&Op::Select(_, _, fallback))
            if m.float_k(fallback) == Some(1.0)
    )
}

fn find_tables_dword(
    m: &Module,
    reached: &[bool],
    dominates_site: &impl Fn(u32) -> bool,
) -> Option<V> {
    let mut shifted_by_5 = std::collections::HashSet::new();
    for (b, blk) in m.blocks.iter().enumerate() {
        if !reached[b] {
            continue;
        }
        for &id in &blk.body {
            if let Op::Bin(Bin::LShr, V::Inst(src), amt) = m.insts[id as usize].op
                && m.int_k(amt) == Some((32, 5))
            {
                shifted_by_5.insert(src);
            }
        }
    }

    let mut fallback = None;
    for (b, blk) in m.blocks.iter().enumerate() {
        if !reached[b] {
            continue;
        }
        for &id in &blk.body {
            if !dominates_site(id) {
                continue;
            }
            let Op::Extract(cb_load, 0) = m.insts[id as usize].op else {
                continue;
            };
            let Some(&[_, h, row]) = m.call_args(cb_load, "dx.op.cbufferLoadLegacy.i32") else {
                continue;
            };
            let Some((reg, space, class)) = m.singleton_binding(h) else {
                continue;
            };
            if class != 2
                || space != u64::from(USER_DATA_SPACE)
                || (reg != 0 && reg != u64::from(PS_USER_DATA_REG))
            {
                continue;
            }
            let is_row2 = m.int_k(row) == Some((32, 2))
                || matches!(
                    m.op_of(row),
                    Some(&Op::Bin(Bin::Add, a, b))
                        if m.int_k(a) == Some((32, 2)) || m.int_k(b) == Some((32, 2))
                );
            if !is_row2 {
                continue;
            }
            if shifted_by_5.contains(&id) {
                return Some(V::Inst(id));
            }
            if fallback.is_none() {
                fallback = Some(V::Inst(id));
            }
        }
    }
    fallback
}

fn emit_unbiased_factor(
    m: &mut Module,
    block: usize,
    tables_h: V,
    shifts_h: Option<V>,
    tables: V,
    null_slot: u32,
    heap_slot: u32,
) -> V {
    let i32t = m.int(32);
    let handle_ty = m.type_of(tables_h);
    let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
    let res_i32 = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

    let k_0 = m.i32(0);
    let k_2 = m.i32(2);
    let k_4 = m.i32(4);
    let k_5 = m.i32(5);
    let k_12 = m.i32(12);
    let k_26 = m.i32(26);
    let k_55 = m.i32(55);
    let k_1996 = m.i32(1996);
    let k_2012 = m.i32(2012);
    let k_slot_mask = m.i32(TABLE_SLOT_MASK);
    let k_null = m.i32(null_slot);
    let k_heap = m.i32(heap_slot);
    let mask1 = m.i8(1);
    let undef_i32 = m.undef(i32t);
    let b_false = m.bool(false);

    // uint e = t_tables.Load(((tables >> 5u) + 55u) << 2u);
    let t_shr = m.bin(block, Bin::LShr, tables, k_5);
    let t_idx = m.bin(block, Bin::Add, t_shr, k_55);
    let t_off = m.bin(block, Bin::Shl, t_idx, k_2);
    let ld_e = m.emit_dx_op(
        block,
        "rawBufferLoad.i32",
        Attr::ReadOnly,
        res_i32,
        139,
        &[tables_h, t_off, undef_i32, mask1, k_4],
    );
    let e = m.extract(block, ld_e, 0);

    // bool heap = int(e) < 0;
    let is_heap = m.cmp(block, pred::SLT, e, k_0);
    // uint e_slot = e & TABLE_SLOT_MASK; (strips packed shift/structure bits 28..30)
    let e_slot = m.bin(block, Bin::And, e, k_slot_mask);
    // uint slot = umin(heap ? HEAP_VIEW_SLOT : e_slot, NULL_SLOT);
    let raw_slot = m.select(block, is_heap, k_heap, e_slot);
    let slot = m.emit_dx_op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[raw_slot, k_null]);

    // W8D-3 off-16 BYTES_IN_HEAP & packed_t252 sub-16 shift decode: (e >> 26) & 12
    let e_shl4 = m.bin(block, Bin::Shl, e, k_4);
    let e_shr26 = m.bin(block, Bin::LShr, e, k_26);
    let e_sub = m.bin(block, Bin::And, e_shr26, k_12);
    let at_heap = m.bin(block, Bin::Or, e_shl4, e_sub);

    // Under LARP_PACKED_T252=1 (`shifts_h == None`), non-heap sub-16 shift lives directly
    // in `e[29:28]` (`e_sub`); under legacy `t253` (`shifts_h == Some`), load from `t253`.
    let at_shift = if let Some(sh_h) = shifts_h {
        let k_shift_max = m.i32(SLOT_STRIDES_COUNT - 1);
        let sh_idx = m.emit_dx_op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[e_slot, k_shift_max]);
        let sh_off = m.bin(block, Bin::Shl, sh_idx, k_2);
        let ld_sh = m.emit_dx_op(
            block,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            res_i32,
            139,
            &[sh_h, sh_off, undef_i32, mask1, k_4],
        );
        m.extract(block, ld_sh, 0)
    } else {
        e_sub
    };
    let at = m.select(block, is_heap, at_heap, at_shift);

    // ByteAddressBuffer raw = ResourceDescriptorHeap[slot]; (RawBuffer SRV = kind 11)
    let h_raw = m.emit_dx_op(
        block,
        "createHandleFromHeap",
        Attr::ReadNone,
        handle_ty,
        218,
        &[slot, b_false, b_false],
    );
    let k_11 = m.i32(11);
    let props = m.aggregate(props_ty, &[k_11, k_0]);
    let raw_h = m.emit_dx_op(
        block,
        "annotateHandle",
        Attr::ReadNone,
        handle_ty,
        216,
        &[h_raw, props],
    );
    emit_bias_clamp_from_raw(m, block, raw_h, Some(at), k_1996, k_2012)
}

fn emit_unbiased_factor_direct(
    m: &mut Module,
    block: usize,
    handle_ty: crate::emit::bitcode::Ty,
    tables: V,
    null_slot: u32,
    heap_slot: u32,
    use_indirection: bool,
) -> V {
    let i32t = m.int(32);
    let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
    let k_0 = m.i32(0);
    let k_5 = m.i32(5);
    let k_11 = m.i32(11);
    let k_55 = m.i32(55);
    let k_1996 = m.i32(1996);
    let k_2012 = m.i32(2012);
    let k_null = m.i32(null_slot);
    let b_false = m.bool(false);

    // Direct SM 6.6 bindless (`LARP_DIRECT_SM66_BINDLESS=1`, no `t252`/`t253`):
    // uint virt_or_slot = (tables >> 5u) + 55u;
    let t_shr = m.bin(block, Bin::LShr, tables, k_5);
    let t_idx = m.bin(block, Bin::Add, t_shr, k_55);
    let slot = if use_indirection {
        // Capped heap (`0 < title_limit < VIRTUAL_VIEWS_MAX`, e.g. 1M portable heap where
        // `null_slot = 999_999` and `heap_slot = 770_623`): resolve virtual -> physical slot
        // via `IndirectionTable` at `heap_view_slot() + 3`, matching `lower.rs` and `rayquery.rs`.
        let title_limit = heap_slot.saturating_sub(1);
        let k_vmax = m.i32(VIRTUAL_VIEWS_MAX);
        let k_2 = m.i32(2);
        let k_4 = m.i32(4);
        let k_ind_slot = m.i32(heap_slot + 3);
        let k_title = m.i32(title_limit);
        let mask1 = m.i8(1);
        let undef_i32 = m.undef(i32t);
        let res_i32 = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let virt = m.emit_dx_op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[t_idx, k_vmax]);
        let byte = m.bin(block, Bin::Shl, virt, k_2);
        let ind_raw = m.emit_dx_op(
            block,
            "createHandleFromHeap",
            Attr::ReadNone,
            handle_ty,
            218,
            &[k_ind_slot, b_false, b_false],
        );
        let props_ind = m.aggregate(props_ty, &[k_11, k_0]);
        let ind_h = m.emit_dx_op(
            block,
            "annotateHandle",
            Attr::ReadNone,
            handle_ty,
            216,
            &[ind_raw, props_ind],
        );
        let ld_phys = m.emit_dx_op(
            block,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            res_i32,
            139,
            &[ind_h, byte, undef_i32, mask1, k_4],
        );
        let phys = m.extract(block, ld_phys, 0);
        m.emit_dx_op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[phys, k_title])
    } else {
        m.emit_dx_op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[t_idx, k_null])
    };
    let h_raw = m.emit_dx_op(
        block,
        "createHandleFromHeap",
        Attr::ReadNone,
        handle_ty,
        218,
        &[slot, b_false, b_false],
    );
    let props = m.aggregate(props_ty, &[k_11, k_0]);
    let raw_h = m.emit_dx_op(
        block,
        "annotateHandle",
        Attr::ReadNone,
        handle_ty,
        216,
        &[h_raw, props],
    );
    emit_bias_clamp_from_raw(m, block, raw_h, None, k_1996, k_2012)
}

fn emit_bias_clamp_from_raw(
    m: &mut Module,
    block: usize,
    raw_h: V,
    at: Option<V>,
    k_1996: V,
    k_2012: V,
) -> V {
    let i32t = m.int(32);
    let f32t = m.float();
    let res_i32 = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
    let k_4 = m.i32(4);
    let mask1 = m.i8(1);
    let undef_i32 = m.undef(i32t);

    // float render = asfloat(raw.Load(at + 1996u));
    let off_r = match at {
        Some(base) => m.bin(block, Bin::Add, base, k_1996),
        None => k_1996,
    };
    let ld_r = m.emit_dx_op(
        block,
        "rawBufferLoad.i32",
        Attr::ReadOnly,
        res_i32,
        139,
        &[raw_h, off_r, undef_i32, mask1, k_4],
    );
    let r_bits = m.extract(block, ld_r, 0);
    let render = m.cast(block, Cast::Bitcast, r_bits, f32t);

    // float output = asfloat(raw.Load(at + 2012u));
    let off_o = match at {
        Some(base) => m.bin(block, Bin::Add, base, k_2012),
        None => k_2012,
    };
    let ld_o = m.emit_dx_op(
        block,
        "rawBufferLoad.i32",
        Attr::ReadOnly,
        res_i32,
        139,
        &[raw_h, off_o, undef_i32, mask1, k_4],
    );
    let o_bits = m.extract(block, ld_o, 0);
    let output = m.cast(block, Cast::Bitcast, o_bits, f32t);

    // bool sizes = render >= 1.0 && render <= 16384.0 && output >= 1.0 && output <= 16384.0;
    let f_1 = m.f32(1.0f32.to_bits());
    let f_2 = m.f32(2.0f32.to_bits());
    let f_4 = m.f32(4.0f32.to_bits());
    let f_16384 = m.f32(16384.0f32.to_bits());
    let r_ge = m.cmp(block, pred::OGE, render, f_1);
    let r_le = m.cmp(block, pred::OLE, render, f_16384);
    let o_ge = m.cmp(block, pred::OGE, output, f_1);
    let o_le = m.cmp(block, pred::OLE, output, f_16384);
    let r_ok = m.bin(block, Bin::And, r_ge, r_le);
    let o_ok = m.bin(block, Bin::And, o_ge, o_le);
    let sizes = m.bin(block, Bin::And, r_ok, o_ok);

    // return sizes ? clamp(2.0 * output / render, 1.0, 4.0) : 1.0;
    let twice_o = m.bin(block, Bin::Mul, f_2, output);
    let ratio = m.bin(block, Bin::SDiv, twice_o, render);
    let lo_c = m.emit_dx_op(block, "binary.f32", Attr::ReadNone, f32t, 35, &[ratio, f_1]); // FMax
    let clamped = m.emit_dx_op(block, "binary.f32", Attr::ReadNone, f32t, 36, &[lo_c, f_4]); // FMin
    m.select(block, sizes, clamped, f_1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_matches_shader_replace_contract() {
        assert!(!enabled_for(false, None));
        assert!(!enabled_for(false, Some("auto")));
        assert!(enabled_for(true, None));
        assert!(enabled_for(true, Some("")));
        assert!(enabled_for(true, Some("auto")));
        assert!(enabled_for(true, Some("auto-soft")));
        assert!(enabled_for(true, Some("0")));
        assert!(!enabled_for(true, Some("-0.5")));
        assert!(!enabled_for(true, Some("0.5")));
    }

    #[test]
    fn heap_layout_accepts_only_published_pairs() {
        assert!(valid_heap_layout(999_999, 770_623));
        assert!(valid_heap_layout(2_097_151, 1_867_775));
        assert!(!valid_heap_layout(0, 1));
        assert!(!valid_heap_layout(999_999, 1));
        assert!(!valid_heap_layout(999_999, 999_999));
    }

    #[test]
    fn apply_with_layout_scales_four_sample_grad_sites_and_is_idempotent() {
        use crate::emit::{
            bitcode::Term,
            container::SigElement,
            shader::Shader,
            validator::Validator,
        };

        let mut s = Shader::new(true);
        let entry = s.entry;
        let i32t = s.t.i32;
        let f32t = s.t.f32;
        s.inputs.push(SigElement {
            name: "TEXCOORD".into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 2,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        });
        s.outputs.push(SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        });
        s.samplers = 1;
        let k_0 = s.m.i32(0);
        let k_2 = s.m.i32(2);
        let k_5 = s.m.i32(5);
        let undef_f = s.m.undef(f32t);
        let undef_i = s.m.undef(i32t);

        let cb_h = s.user_data_handle();
        let cb_ld = s.op(entry, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[cb_h, k_2]);
        let ud2x = s.m.extract(entry, cb_ld, 0);
        let _shr = s.m.bin(entry, Bin::LShr, ud2x, k_5);
        let _tbl_h = s.root_srv_handle(SLOT_TABLES);
        let _sh_h = s.root_srv_handle(SLOT_SHIFTS);

        let tex_h = s.heap_handle(entry, k_0, false, false, (2, 0x409));
        let smp_h = s.sampler_handle(entry, 0);
        let uv = s.m.f32(0.5f32.to_bits());
        let g = s.m.f32(0.25f32.to_bits());

        let mut sg_ids = Vec::new();
        let mut acc = s.m.f32(0.0f32.to_bits());
        for _ in 0..4 {
            let sg = s.op(
                entry,
                "sampleGrad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                SAMPLE_GRAD_OPCODE as u32,
                &[tex_h, smp_h, uv, uv, undef_f, undef_f, undef_i, undef_i, undef_i, g, g, undef_f, g, g, undef_f, undef_f],
            );
            if let V::Inst(id) = sg {
                sg_ids.push(id);
            }
            let x = s.m.extract(entry, sg, 0);
            acc = s.m.bin(entry, Bin::Add, acc, x);
        }
        for col in 0..4u8 {
            let id = s.m.i32(0);
            let c = s.m.i8(col);
            s.op(entry, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &[id, k_0, c, acc]);
        }
        s.m.terminate(entry, Term::Ret);

        // Must fail closed on unknown layout and succeed once on valid 1M layout
        assert!(!apply_with_layout(&mut s.m, 0, 1));
        assert!(apply_with_layout(&mut s.m, 999_999, 770_623));
        // Second pass must be idempotent
        assert!(!apply_with_layout(&mut s.m, 999_999, 770_623));
        // Every sampleGrad site's 4 gradient args must now be multiplied by a common Select(..., 1.0)
        let mut common = None;
        for id in sg_ids {
            let args = s.m.call_args(V::Inst(id), SAMPLE_GRAD_OP).unwrap();
            for &idx in &GRAD_ARG_INDICES {
                let Some(&Op::Bin(Bin::Mul, scale, orig)) = s.m.op_of(args[idx]) else {
                    panic!("expected Mul scale on grad arg {idx}");
                };
                assert_eq!(orig, g);
                if let Some(prev) = common {
                    assert_eq!(prev, scale);
                } else {
                    common = Some(scale);
                }
            }
        }
        assert!(common.is_some());
        let mut dxil = s.finish();
        if let Some(path) = Validator::default_path() {
            let mut v = Validator::load(Some(&path)).unwrap();
            v.validate(&mut dxil).expect("sample_grad_bias DXIL must validate");
        }
    }

    #[test]
    fn apply_with_layout_packed_t252_without_t253_validates() {
        use crate::emit::{
            bitcode::Term,
            container::SigElement,
            shader::Shader,
            validator::Validator,
        };

        let mut s = Shader::new(true);
        let entry = s.entry;
        let i32t = s.t.i32;
        let f32t = s.t.f32;
        s.outputs.push(SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        });
        let k_0 = s.m.i32(0);
        let k_2 = s.m.i32(2);
        let k_5 = s.m.i32(5);
        let undef_f = s.m.undef(f32t);
        let undef_i = s.m.undef(i32t);

        let cb_h = s.user_data_handle();
        let cb_ld = s.op(entry, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[cb_h, k_2]);
        let ud2x = s.m.extract(entry, cb_ld, 0);
        let _shr = s.m.bin(entry, Bin::LShr, ud2x, k_5);
        // Only t252 (`SLOT_TABLES`) — no t253 (`SLOT_SHIFTS`), matching LARP_PACKED_T252=1.
        let _tbl_h = s.root_srv_handle(SLOT_TABLES);

        let tex_h = s.heap_handle(entry, k_0, false, false, (2, 0x409));
        let smp_h = s.sampler_handle(entry, 0);
        let uv = s.m.f32(0.5f32.to_bits());
        let g = s.m.f32(0.25f32.to_bits());

        let mut acc = s.m.f32(0.0f32.to_bits());
        for _ in 0..4 {
            let sg = s.op(
                entry,
                "sampleGrad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                SAMPLE_GRAD_OPCODE as u32,
                &[tex_h, smp_h, uv, uv, undef_f, undef_f, undef_i, undef_i, undef_i, g, g, undef_f, g, g, undef_f, undef_f],
            );
            let x = s.m.extract(entry, sg, 0);
            acc = s.m.bin(entry, Bin::Add, acc, x);
        }
        for col in 0..4u8 {
            let id = s.m.i32(0);
            let c = s.m.i8(col);
            s.op(entry, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &[id, k_0, c, acc]);
        }
        s.m.terminate(entry, Term::Ret);

        assert!(apply_with_layout(&mut s.m, 999_999, 770_623));
        assert!(!apply_with_layout(&mut s.m, 999_999, 770_623));
        let mut dxil = s.finish();
        if let Some(path) = Validator::default_path() {
            let mut v = Validator::load(Some(&path)).unwrap();
            v.validate(&mut dxil).expect("packed_t252 sample_grad_bias DXIL must validate");
        }
    }

    #[test]
    fn apply_with_layout_direct_sm66_without_t252_validates() {
        use crate::emit::{
            bitcode::Term,
            container::SigElement,
            shader::Shader,
            validator::Validator,
        };

        let mut s = Shader::new(true);
        let entry = s.entry;
        let i32t = s.t.i32;
        let f32t = s.t.f32;
        s.outputs.push(SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        });
        let k_0 = s.m.i32(0);
        let k_2 = s.m.i32(2);
        let k_5 = s.m.i32(5);
        let undef_f = s.m.undef(f32t);
        let undef_i = s.m.undef(i32t);

        // No `t252` (`SLOT_TABLES`) and no `t253` (`SLOT_SHIFTS`), matching LARP_DIRECT_SM66_BINDLESS=1.
        let cb_h = s.user_data_handle();
        let cb_ld = s.op(entry, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[cb_h, k_2]);
        let ud2x = s.m.extract(entry, cb_ld, 0);
        let _shr = s.m.bin(entry, Bin::LShr, ud2x, k_5);

        let tex_h = s.heap_handle(entry, k_0, false, false, (2, 0x409));
        let smp_h = s.sampler_handle(entry, 0);
        let uv = s.m.f32(0.5f32.to_bits());
        let g = s.m.f32(0.25f32.to_bits());

        let mut acc = s.m.f32(0.0f32.to_bits());
        for _ in 0..4 {
            let sg = s.op(
                entry,
                "sampleGrad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                SAMPLE_GRAD_OPCODE as u32,
                &[tex_h, smp_h, uv, uv, undef_f, undef_f, undef_i, undef_i, undef_i, g, g, undef_f, g, g, undef_f, undef_f],
            );
            let x = s.m.extract(entry, sg, 0);
            acc = s.m.bin(entry, Bin::Add, acc, x);
        }
        for col in 0..4u8 {
            let id = s.m.i32(0);
            let c = s.m.i8(col);
            s.op(entry, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &[id, k_0, c, acc]);
        }
        s.m.terminate(entry, Term::Ret);

        // Legacy mode without t252 must fail closed.
        assert!(!apply_with_layout(&mut s.m, 999_999, 770_623));
        // Direct SM 6.6 bindless mode succeeds without t252/t253 and is idempotent.
        assert!(apply_with_layout_mode(&mut s.m, 999_999, 770_623, true));
        assert!(!apply_with_layout_mode(&mut s.m, 999_999, 770_623, true));
        let mut raw_loads = 0usize;
        let mut heap_handles = 0usize;
        let mut ind_handles = 0usize;
        let mut table_handles = 0usize;
        for blk in &s.m.blocks {
            for &id in &blk.body {
                let v = V::Inst(id);
                if s.m.call_args(v, "dx.op.rawBufferLoad.i32").is_some() {
                    raw_loads += 1;
                }
                if let Some(args) = s.m.call_args(v, "dx.op.createHandleFromHeap") {
                    heap_handles += 1;
                    if s.m.int_k(args[1]) == Some((32, 770_623 + 3)) {
                        ind_handles += 1;
                    }
                }
                if matches!(
                    s.m.host_table_slot(v),
                    Some(SLOT_TABLES | SLOT_TABLES_PS | SLOT_SHIFTS)
                ) {
                    table_handles += 1;
                }
            }
        }
        assert_eq!(raw_loads, 3, "expected IndirectionTable + render + output rawBufferLoad.i32 on capped 1M heap");
        assert_eq!(ind_handles, 1, "expected IndirectionTable handle at heap_slot + 3 (770626)");
        assert!(heap_handles >= 3, "expected texture + IndirectionTable + direct SM 6.6 raw heap handle");
        assert_eq!(table_handles, 0, "must not emit t252/t247/t253 handles");
        let mut dxil = s.finish();
        if let Some(path) = Validator::default_path() {
            let mut v = Validator::load(Some(&path)).unwrap();
            v.validate(&mut dxil)
                .expect("direct SM 6.6 capped-heap indirected sample_grad_bias DXIL must validate cleanly");
        }
    }

    #[test]
    fn apply_with_layout_direct_sm66_wide_heap_skips_indirection() {
        use crate::emit::{
            bitcode::Term,
            container::SigElement,
            shader::Shader,
        };

        let make_shader = || {
            let mut s = Shader::new(true);
            let entry = s.entry;
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            s.outputs.push(SigElement {
                name: "SV_Target".into(),
                index: 0,
                kind: 16,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 15,
                half: false,
            });
            let k_0 = s.m.i32(0);
            let k_2 = s.m.i32(2);
            let k_5 = s.m.i32(5);
            let undef_f = s.m.undef(f32t);
            let undef_i = s.m.undef(i32t);

            let cb_h = s.user_data_handle();
            let cb_ld = s.op(entry, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[cb_h, k_2]);
            let ud2x = s.m.extract(entry, cb_ld, 0);
            let _shr = s.m.bin(entry, Bin::LShr, ud2x, k_5);
            let tex_h = s.heap_handle(entry, k_0, false, false, (2, 0x409));
            let smp_h = s.sampler_handle(entry, 0);
            let uv = s.m.f32(0.5f32.to_bits());
            let g = s.m.f32(0.25f32.to_bits());
            let mut acc = s.m.f32(0.0f32.to_bits());
            for _ in 0..4 {
                let sg = s.op(
                    entry,
                    "sampleGrad.f32",
                    Attr::ReadOnly,
                    s.t.res_ret,
                    SAMPLE_GRAD_OPCODE as u32,
                    &[tex_h, smp_h, uv, uv, undef_f, undef_f, undef_i, undef_i, undef_i, g, g, undef_f, g, g, undef_f, undef_f],
                );
                let x = s.m.extract(entry, sg, 0);
                acc = s.m.bin(entry, Bin::Add, acc, x);
            }
            for col in 0..4u8 {
                let id = s.m.i32(0);
                let c = s.m.i8(col);
                s.op(entry, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &[id, k_0, c, acc]);
            }
            s.m.terminate(entry, Term::Ret);
            s
        };

        let count_ops = |s: &Shader, ind_slot: u64| {
            let mut raw_loads = 0usize;
            let mut ind_handles = 0usize;
            for blk in &s.m.blocks {
                for &id in &blk.body {
                    let v = V::Inst(id);
                    if s.m.call_args(v, "dx.op.rawBufferLoad.i32").is_some() {
                        raw_loads += 1;
                    }
                    if let Some(args) = s.m.call_args(v, "dx.op.createHandleFromHeap")
                        && s.m.int_k(args[1]) == Some((32, ind_slot))
                    {
                        ind_handles += 1;
                    }
                }
            }
            (raw_loads, ind_handles)
        };

        // Uncapped 2M heap skips `IndirectionTable` lookup even with `indirection_on = true`.
        let mut wide = make_shader();
        assert!(apply_with_layout_mode_ind(&mut wide.m, 2_097_151, 1_867_775, true, true));
        assert_eq!(count_ops(&wide, 1_867_775 + 3), (2, 0));

        // Capped 1M heap with `indirection_on = false` skips `IndirectionTable` lookup.
        let mut capped_no_ind = make_shader();
        assert!(apply_with_layout_mode_ind(&mut capped_no_ind.m, 999_999, 770_623, true, false));
        assert_eq!(count_ops(&capped_no_ind, 770_623 + 3), (2, 0));
    }

    #[test]
    #[ignore = "offline retail corpus check against created-shaders.bin (run with LARP_SAMPLER_SECONDARY_BIAS=1)"]
    fn retail_d4f7_sample_grad_bias_applies_and_validates() {
        use crate::emit::validator::Validator;
        let path = std::env::var("LARP_INSPECT_SHADERS").unwrap_or_else(|_| {
            format!(
                "{}\\larp\\cache\\pipelines\\created-shaders.bin",
                std::env::var("LOCALAPPDATA").unwrap_or_default()
            )
        });
        let bytes = std::fs::read(&path).expect("read created-shaders.bin");
        let tag = b"VICPSHD1";
        assert!(bytes.starts_with(tag));
        let mut pos = tag.len();
        let mut found = None;
        while pos + 4 <= bytes.len() {
            let len = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            if pos + len > bytes.len() {
                break;
            }
            let c = &bytes[pos..pos + len];
            pos += len;
            let h = u64::from_be_bytes(blake3::hash(c).as_bytes()[..8].try_into().unwrap());
            if h == ROAD_MATERIAL {
                found = Some(c);
                break;
            }
        }
        let c = found.expect("d4f7cbbbf181e452 not found in created-shaders.bin");
        crate::emit::set_view_heap_limit(999_999);
        crate::emit::set_view_title_limit(770_622);
        let before = applied_count();
        let mut translated = crate::emit::translate(c).expect("translate d4f7");
        let after = applied_count();
        eprintln!(
            "RETAIL_D4F7: enabled={} before={} after={} dxil_bytes={} heap_limit={} heap_slot={}",
            enabled(),
            before,
            after,
            translated.dxil.len(),
            view_heap_limit(),
            heap_view_slot(),
        );
        if enabled() {
            assert!(after > before, "sample_grad_bias did NOT fire on real retail d4f7!");
        }
        if let Some(vp) = Validator::default_path() {
            let mut v = Validator::load(Some(&vp)).unwrap();
            v.validate(&mut translated.dxil)
                .expect("retail d4f7 with sample_grad_bias DXIL must validate");
            eprintln!("RETAIL_D4F7: dxil.dll validation OK!");
        }
    }
}
