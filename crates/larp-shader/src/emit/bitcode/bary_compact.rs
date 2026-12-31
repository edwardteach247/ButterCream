//! Clean-room pinned `SV_Barycentrics` / `attributeAtVertex` paired MS+PS DXIL
//! compaction (`WL-A12`, unlocking 17/17 previously refused `SV_Barycentrics`
//! mesh+pixel pairs inside `NS3-9.3`).
//!
//! Original first-principles implementation:
//! - Pixel shaders using `SV_Barycentrics` (`kind == 28` / D3D `sys_val == 23`)
//!   read per-vertex attributes via `dx.op.attributeAtVertex.*` (opcode `137`),
//!   whose `ISG1` `rw_mask` is `0` and whose `(row, col, cols)` slot contract
//!   with the mesh stage (`nointerpolation`) must stay intact — even when
//!   `attributeAtVertex` indexes a column dynamically!
//! - Standard pair compaction either refused the entire pair on dynamic
//!   `attributeAtVertex` columns / extended LLVM 3.7 opcodes or attempted to
//!   repack/shift `attributeAtVertex` elements across rows/columns.
//! - This module partitions surviving generic inputs into:
//!   1. **Pinned elements** (every element read by `dx.op.attributeAtVertex.*`,
//!      plus `interp == 6 | 7` and `SV_*` system values): kept at their EXACT
//!      original `(row, col, cols)` with `src_col_shift = 0` and original `rw_mask`,
//!      with their register rows reserved against collision.
//!   2. **Packable live interpolated elements** (read solely by `loadInput`/`eval*`
//!      with constant column indices): channel-trimmed and FFD bin-packed by
//!      `(primitive, comp, half, interp)` into free non-colliding 4-wide rows.
//!   3. **Dead elements** (unread by both `attributeAtVertex` and `loadInput`/`eval*`):
//!      pruned atomically from both MS (`OSG1`/`PSG1`) and PS (`ISG1`) while
//!      guarding against dead DXIL store overloads.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::ShaderError;
use crate::dxbc::{Container, FourCC, u16_at, u32_at};
use crate::emit::container::{SigElement, hash as container_hash, mesh_output_bytes};
use crate::emit::mesh_link::mesh_stage_compact::{
    PairCompactionSummary, SlotPlacement, is_generic, is_system_semantic,
    note_compaction_applied, note_link_stats,
    nv_occupancy_groups, parse_sig_with_psv_interp,
};

/// Stage 0 counter tracking `SV_Barycentrics` mesh+pixel pairs unlocked and compacted.
static BARY_PAIRS_UNLOCKED: AtomicU64 = AtomicU64::new(0);

/// Returns total `SV_Barycentrics` mesh+pixel pairs unlocked by pinned compaction.
pub fn bary_pairs_unlocked() -> u64 {
    BARY_PAIRS_UNLOCKED.load(Ordering::Relaxed)
}

/// Returns `true` when `pixel_dxil` declares `SV_Barycentrics` (`kind == 28` /
/// name `"SV_Barycentrics"`) in its `ISG1` signature.
pub(crate) fn pixel_uses_barycentrics(pixel_dxil: &[u8]) -> bool {
    let Ok(pc) = Container::parse(pixel_dxil) else {
        return false;
    };
    let Ok(isg) = parse_sig_with_psv_interp(&pc, FourCC::ISG1, true, 0) else {
        return false;
    };
    isg.iter()
        .any(|e| e.kind == 28 || e.name.eq_ignore_ascii_case("SV_Barycentrics"))
}

/// Scans `pixel_dxil` bitcode (supporting full LLVM 3.7 opcodes) and populates
/// `usage` masks for `SV_Barycentrics` `attributeAtVertex` inputs without
/// failing closed on valid non-minimal opcodes like `INSERTVAL`/`SHUFFLEVEC`.
pub(crate) fn scan_pixel_bary_usage_ex(pixel_dxil: &[u8], inputs: &mut [SigElement]) -> bool {
    let has_bary = inputs
        .iter()
        .any(|e| e.kind == 28 || e.name.eq_ignore_ascii_case("SV_Barycentrics"));
    if !has_bary {
        return false;
    }
    let fail_closed = |inputs: &mut [SigElement]| {
        for e in inputs.iter_mut() {
            if is_generic(e) && e.usage == 0 && e.cols > 0 && e.cols <= 4 {
                e.usage = (1u8 << e.cols) - 1;
            }
        }
    };
    let Ok(pc) = Container::parse(pixel_dxil) else {
        fail_closed(inputs);
        return true;
    };
    let inputs_snap = inputs.to_vec();
    let Some(prog) = BaryBcProgram::read_pixel(&pc, &inputs_snap, true) else {
        fail_closed(inputs);
        return true;
    };
    for u in &prog.uses {
        if u.side != 0 {
            continue;
        }
        let Some(&(_, row_idx)) = prog.elements_by_side[0].get(u.element) else {
            fail_closed(inputs);
            return true;
        };
        let e = &mut inputs[row_idx];
        match u.column {
            Some(col) if col < e.cols => e.usage |= 1u8 << col,
            _ if e.cols > 0 && e.cols <= 4 => e.usage = (1u8 << e.cols) - 1,
            _ => {}
        }
    }
    if prog.saw_dynamic_sig_id {
        fail_closed(inputs);
    }
    true
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct PackQual {
    primitive: bool,
    comp: u8,
    half: bool,
    interp: u8,
}

#[derive(Debug, Clone)]
struct PinnedPlan {
    keep_out: Vec<bool>,
    keep_prim: Vec<bool>,
    keep_in: Vec<bool>,
    pinned_out: Vec<bool>,
    pinned_prim: Vec<bool>,
    pinned_in: Vec<bool>,
    out_slots: Vec<Option<SlotPlacement>>,
    prim_slots: Vec<Option<SlotPlacement>>,
    in_slots: Vec<Option<SlotPlacement>>,
    summary: PairCompactionSummary,
}

fn raw_row_bytes(osg: &[SigElement], psg: &[SigElement], max_v: u32, max_p: u32) -> u64 {
    let rows = |els: &[SigElement]| -> u64 {
        els.iter()
            .filter_map(|e| e.row)
            .map(|r| u64::from(r) + 1)
            .max()
            .unwrap_or(0)
    };
    4 * (rows(osg) * 4 * u64::from(max_v).next_multiple_of(32)
        + rows(psg) * 4 * u64::from(max_p).next_multiple_of(32))
}

fn next_free_row(cursor: &mut u32, reserved: &BTreeSet<u32>) -> u32 {
    while reserved.contains(cursor) {
        *cursor += 1;
    }
    let r = *cursor;
    *cursor += 1;
    r
}

fn trimmed_span(orig_cols: u8, live_mask: u8, interp: u8) -> (u8, u8) {
    if matches!(interp, 6 | 7) || live_mask == 0 {
        return (0, orig_cols);
    }
    let live = live_mask & ((1u8 << orig_cols) - 1);
    if live == 0 {
        return (0, orig_cols);
    }
    let first = live.trailing_zeros() as u8;
    let last = 7u8 - live.leading_zeros() as u8;
    (first, last - first + 1)
}

/// Computes a pinned-barycentric compaction plan: every element in `ps_pinned`
/// stays fixed at its exact original `(row, col, cols)` slot while all other
/// live generic interpolated elements are trimmed and FFD-packed into free rows.
fn plan_pinned_compaction(
    osg: &[SigElement],
    psg: &[SigElement],
    ps_isg: &[SigElement],
    ps_pinned: &[bool],
    ps_live_mask: &[u8],
    max_v: u32,
    max_p: u32,
) -> Result<PinnedPlan, &'static str> {
    for e in osg.iter().chain(psg).chain(ps_isg) {
        if e.cols == 0 || u16::from(e.col) + u16::from(e.cols) > 4 {
            return Err("invalid signature column span");
        }
        if e.kind == 0 && !is_system_semantic(&e.name) && e.row.is_none() {
            return Err("unregistered generic signature element");
        }
    }
    let raw_bytes = mesh_output_bytes(osg, psg, max_v, max_p);
    let raw_rbytes = raw_row_bytes(osg, psg, max_v, max_p);

    let mut keep_out: Vec<bool> = osg.iter().map(|e| !is_generic(e)).collect();
    let mut keep_prim: Vec<bool> = psg.iter().map(|e| !is_generic(e)).collect();
    let mut keep_in: Vec<bool> = ps_isg.iter().map(|e| !is_generic(e)).collect();
    let mut pinned_out: Vec<bool> = osg.iter().map(|e| !is_generic(e)).collect();
    let mut pinned_prim: Vec<bool> = psg.iter().map(|e| !is_generic(e)).collect();
    let mut pinned_in: Vec<bool> = ps_isg.iter().map(|e| !is_generic(e)).collect();

    let fixed_slot = |e: &SigElement| SlotPlacement {
        row: e.row.unwrap_or(0),
        col: e.col,
        cols: e.cols,
        src_col_shift: 0,
    };
    let mut out_slots: Vec<Option<SlotPlacement>> = osg
        .iter()
        .map(|e| (!is_generic(e)).then(|| fixed_slot(e)))
        .collect();
    let mut prim_slots: Vec<Option<SlotPlacement>> = psg
        .iter()
        .map(|e| (!is_generic(e)).then(|| fixed_slot(e)))
        .collect();
    let mut in_slots: Vec<Option<SlotPlacement>> = ps_isg
        .iter()
        .map(|e| (!is_generic(e)).then(|| fixed_slot(e)))
        .collect();

    let mut reserved_v: BTreeSet<u32> = osg
        .iter()
        .filter(|e| !is_generic(e))
        .filter_map(|e| e.row)
        .collect();
    for e in ps_isg.iter().filter(|e| !is_generic(e)) {
        if let Some(r) = e.row {
            reserved_v.insert(r);
        }
    }
    let mut reserved_p: BTreeSet<u32> = psg
        .iter()
        .filter(|e| !is_generic(e))
        .filter_map(|e| e.row)
        .collect();

    #[derive(Clone, Copy)]
    struct PackItem {
        qual: PackQual,
        prod_idx: usize,
        in_idx: usize,
        orig_row: u32,
        orig_col: u8,
        orig_cols: u8,
        shift: u8,
        width: u8,
    }

    let mut pack_items = Vec::new();
    let mut channels_trimmed = 0u32;

    for (in_idx, input) in ps_isg.iter().enumerate() {
        if !is_generic(input) {
            continue;
        }
        let is_pinned = ps_pinned[in_idx] || matches!(input.interp, 6 | 7);
        let live_mask = ps_live_mask[in_idx];
        if !is_pinned && live_mask == 0 {
            continue;
        }
        let mut matches = osg
            .iter()
            .enumerate()
            .map(|(id, o)| (false, id, o))
            .chain(psg.iter().enumerate().map(|(id, p)| (true, id, p)))
            .filter(|(_, _, o)| o.index == input.index && o.name.eq_ignore_ascii_case(&input.name));
        let Some((primitive, prod_idx, output)) = matches.next() else {
            return Err("unmatched live pixel input");
        };
        if matches.next().is_some()
            || output.comp != input.comp
            || output.half != input.half
            || output.row != input.row
            || output.col != input.col
            || output.cols != input.cols
        {
            return Err("ambiguous or incompatible MS+PS element");
        }
        let keep = if primitive {
            &mut keep_prim[prod_idx]
        } else {
            &mut keep_out[prod_idx]
        };
        if *keep {
            return Err("duplicate live pixel input mapping");
        }
        *keep = true;
        keep_in[in_idx] = true;

        if is_pinned {
            let slot = fixed_slot(output);
            if primitive {
                pinned_prim[prod_idx] = true;
                prim_slots[prod_idx] = Some(slot);
                reserved_p.insert(slot.row);
            } else {
                pinned_out[prod_idx] = true;
                out_slots[prod_idx] = Some(slot);
                reserved_v.insert(slot.row);
            }
            pinned_in[in_idx] = true;
            in_slots[in_idx] = Some(slot);
        } else {
            let (shift, width) = trimmed_span(output.cols, live_mask, input.interp);
            channels_trimmed += u32::from(output.cols - width);
            pack_items.push(PackItem {
                qual: PackQual {
                    primitive,
                    comp: output.comp,
                    half: output.half,
                    interp: input.interp,
                },
                prod_idx,
                in_idx,
                orig_row: output.row.unwrap_or(0),
                orig_col: output.col,
                orig_cols: output.cols,
                shift,
                width,
            });
        }
    }

    let pruned_out: Vec<SigElement> = osg
        .iter()
        .enumerate()
        .filter(|(i, _)| keep_out[*i])
        .map(|(_, e)| e.clone())
        .collect();
    let pruned_prim: Vec<SigElement> = psg
        .iter()
        .enumerate()
        .filter(|(i, _)| keep_prim[*i])
        .map(|(_, e)| e.clone())
        .collect();
    let pruned_bytes = mesh_output_bytes(&pruned_out, &pruned_prim, max_v, max_p);

    // FFD bin-pack all non-pinned interpolated items strictly into unreserved rows.
    let mut groups: BTreeMap<PackQual, Vec<PackItem>> = BTreeMap::new();
    for item in pack_items {
        groups.entry(item.qual).or_default().push(item);
    }

    let mut next_v = 0u32;
    let mut next_p = 0u32;
    let mut rows_compacted = 0u32;
    let mut elements_packed = 0u32;

    for (qual, mut group) in groups {
        group.sort_by_key(|it| (std::cmp::Reverse(it.width), it.orig_row, it.orig_col, it.in_idx));
        let mut bins: Vec<(u32, u8)> = Vec::new();
        for it in group {
            let slot = if let Some((row, used)) = bins.iter_mut().find(|(_, u)| *u + it.width <= 4)
            {
                let col = *used;
                *used += it.width;
                if col > 0 {
                    elements_packed += 1;
                }
                SlotPlacement {
                    row: *row,
                    col,
                    cols: it.width,
                    src_col_shift: it.shift,
                }
            } else {
                let row = if qual.primitive {
                    next_free_row(&mut next_p, &reserved_p)
                } else {
                    next_free_row(&mut next_v, &reserved_v)
                };
                if row >= 32 {
                    return Err("register budget exceeded while pinning barycentrics");
                }
                bins.push((row, it.width));
                SlotPlacement {
                    row,
                    col: 0,
                    cols: it.width,
                    src_col_shift: it.shift,
                }
            };
            if slot.row != it.orig_row || slot.col != it.orig_col || slot.cols != it.orig_cols {
                rows_compacted += 1;
            }
            if qual.primitive {
                prim_slots[it.prod_idx] = Some(slot);
            } else {
                out_slots[it.prod_idx] = Some(slot);
            }
            in_slots[it.in_idx] = Some(slot);
        }
    }

    let packed_v_scalars: u64 = out_slots.iter().flatten().map(|s| u64::from(s.cols)).sum();
    let packed_p_scalars: u64 = prim_slots.iter().flatten().map(|s| u64::from(s.cols)).sum();
    let packed_bytes = 4 * (packed_v_scalars * u64::from(max_v).next_multiple_of(32)
        + packed_p_scalars * u64::from(max_p).next_multiple_of(32));
    let row_bytes = |els: &[SigElement], slots: &[Option<SlotPlacement>], max_n: u32| -> u64 {
        let rows = els
            .iter()
            .zip(slots)
            .filter_map(|(e, s)| {
                let s = (*s)?;
                if is_generic(e) { Some(s.row) } else { e.row }
            })
            .map(|r| u64::from(r) + 1)
            .max()
            .unwrap_or(0);
        4 * rows * 4 * u64::from(max_n).next_multiple_of(32)
    };
    let packed_rbytes =
        row_bytes(osg, &out_slots, max_v) + row_bytes(psg, &prim_slots, max_p);

    Ok(PinnedPlan {
        keep_out,
        keep_prim,
        keep_in,
        pinned_out,
        pinned_prim,
        pinned_in,
        out_slots,
        prim_slots,
        in_slots,
        summary: PairCompactionSummary {
            raw_bytes,
            pruned_bytes,
            packed_bytes,
            raw_row_bytes: raw_rbytes,
            packed_row_bytes: packed_rbytes,
            rows_compacted,
            channels_trimmed,
            elements_packed,
        },
    })
}

/// Compacts a paired `(mesh_dxil, pixel_dxil)` where `pixel_dxil` uses
/// `SV_Barycentrics` / `attributeAtVertex`, pinning per-vertex barycentric
/// elements at their original slots while densely packing all remaining live
/// interpolated elements and pruning dead elements.
///
/// Fails closed (returning originals untouched) on malformed containers or
/// dynamic `sig_id` operands. Dynamic column indices on *pinned*
/// `attributeAtVertex` elements are permitted safely because pinned slots never
/// move or shift columns.
pub fn compact_bary_pair_dxil(
    mesh_dxil: &[u8],
    pixel_dxil: &[u8],
) -> Result<(Vec<u8>, Vec<u8>, PairCompactionSummary), ShaderError> {
    let mc = Container::parse(mesh_dxil)?;
    let psv = mc
        .part(FourCC::PSV0)
        .ok_or(ShaderError::Malformed("missing mesh PSV"))?
        .data;
    if u32_at(psv, 0)? < 36 || psv.get(28) != Some(&13) {
        return Err(ShaderError::Malformed("expected mesh PSV"));
    }
    let max_v = u32::from(u16_at(psv, 16)?);
    let max_p = u32::from(u16_at(psv, 18)?);
    let osg = parse_sig_with_psv_interp(&mc, FourCC::OSG1, false, 1)?;
    let psg = match mc.part(FourCC::PSG1) {
        Some(_) => parse_sig_with_psv_interp(&mc, FourCC::PSG1, false, 2)?,
        None => Vec::new(),
    };
    let pc = Container::parse(pixel_dxil)?;
    let ps_isg = match pc.part(FourCC::ISG1) {
        Some(_) => parse_sig_with_psv_interp(&pc, FourCC::ISG1, true, 0)?,
        None => Vec::new(),
    };

    let passthrough = |raw: u64, row_b: u64| {
        Ok((
            mesh_dxil.to_vec(),
            pixel_dxil.to_vec(),
            PairCompactionSummary {
                raw_bytes: raw,
                pruned_bytes: raw,
                packed_bytes: raw,
                raw_row_bytes: row_b,
                packed_row_bytes: row_b,
                rows_compacted: 0,
                channels_trimmed: 0,
                elements_packed: 0,
            },
        ))
    };
    let raw_b = mesh_output_bytes(&osg, &psg, max_v, max_p);
    let raw_rb = raw_row_bytes(&osg, &psg, max_v, max_p);

    let Some(ms_prog) = BaryBcProgram::read_mesh(&mc, &osg, &psg) else {
        return passthrough(raw_b, raw_rb);
    };
    let Some(ps_prog) = BaryBcProgram::read_pixel(&pc, &ps_isg, false) else {
        return passthrough(raw_b, raw_rb);
    };
    if ms_prog.saw_dynamic_sig_id || ps_prog.saw_dynamic_sig_id {
        return passthrough(raw_b, raw_rb);
    }

    // Identify pinned pixel inputs (`attributeAtVertex` or dynamic-column reads) and exact
    // live channel masks for packable interpolated (`loadInput`/`eval*`) inputs.
    let mut ps_pinned = vec![false; ps_isg.len()];
    let mut ps_live_mask: Vec<u8> = ps_isg.iter().map(|e| e.usage).collect();
    for u in &ps_prog.uses {
        if u.side != 0 {
            continue;
        }
        let Some(&(_, row_idx)) = ps_prog.elements_by_side[0].get(u.element) else {
            return passthrough(raw_b, raw_rb);
        };
        if u.is_bary || u.column.is_none() {
            ps_pinned[row_idx] = true;
            let cols = ps_isg[row_idx].cols;
            if cols > 0 && cols <= 4 {
                ps_live_mask[row_idx] = (1u8 << cols) - 1;
            }
        } else if let Some(col) = u.column
            && col < ps_isg[row_idx].cols
        {
            ps_live_mask[row_idx] |= 1u8 << col;
        }
    }
    // Fail closed if any non-pinned mesh store uses a dynamic column index.
    for u in &ms_prog.uses {
        if u.column.is_none() {
            let Some(&(_, row_idx)) = ms_prog.elements_by_side[usize::from(u.side)].get(u.element)
            else {
                return passthrough(raw_b, raw_rb);
            };
            // Pin the corresponding pixel input if present so dynamic mesh col never shifts.
            let target = if u.side == 1 { &osg[row_idx] } else { &psg[row_idx] };
            if let Some(in_idx) = ps_isg
                .iter()
                .position(|e| e.index == target.index && e.name.eq_ignore_ascii_case(&target.name))
            {
                ps_pinned[in_idx] = true;
            } else {
                return passthrough(raw_b, raw_rb);
            }
        }
    }

    let mut plan = plan_pinned_compaction(
        &osg,
        &psg,
        &ps_isg,
        &ps_pinned,
        &ps_live_mask,
        max_v,
        max_p,
    )
    .map_err(|what| ShaderError::Unsupported { offset: 0, what })?;

    let no_work = plan.keep_out.iter().all(|&k| k)
        && plan.keep_prim.iter().all(|&k| k)
        && plan.keep_in.iter().all(|&k| k)
        && plan.summary.rows_compacted == 0
        && plan.summary.channels_trimmed == 0;
    if no_work {
        return Ok((mesh_dxil.to_vec(), pixel_dxil.to_vec(), plan.summary));
    }

    // Dead-declaration guard for DXIL `storeVertexOutput.*` / `storePrimitiveOutput.*`.
    let mut overload_rows: BTreeMap<(u8, u64), Vec<usize>> = BTreeMap::new();
    for u in &ms_prog.uses {
        if u.side == 1 || u.side == 2 {
            let row_idx = ms_prog.elements_by_side[usize::from(u.side)][u.element].1;
            overload_rows
                .entry((u.side, u.function))
                .or_default()
                .push(row_idx);
        }
    }
    let reserved_v: BTreeSet<u32> = osg
        .iter()
        .enumerate()
        .filter(|&(i, e)| !is_generic(e) || plan.pinned_out[i])
        .filter_map(|(_, e)| e.row)
        .collect();
    let reserved_p: BTreeSet<u32> = psg
        .iter()
        .enumerate()
        .filter(|&(i, e)| !is_generic(e) || plan.pinned_prim[i])
        .filter_map(|(_, e)| e.row)
        .collect();
    let next_unused = |slots: &[Option<SlotPlacement>], reserved: &BTreeSet<u32>| -> u32 {
        let mut r = slots
            .iter()
            .flatten()
            .map(|s| s.row + 1)
            .max()
            .unwrap_or(0);
        while reserved.contains(&r) {
            r += 1;
        }
        r
    };
    for ((side, _), rows) in overload_rows {
        let (els, slots, keep, pinned, reserved) = if side == 1 {
            (&osg, &mut plan.out_slots, &mut plan.keep_out, &mut plan.pinned_out, &reserved_v)
        } else {
            (&psg, &mut plan.prim_slots, &mut plan.keep_prim, &mut plan.pinned_prim, &reserved_p)
        };
        if rows.iter().all(|&r| slots[r].is_none()) {
            let Some(&keep_idx) = rows.iter().min_by_key(|&&r| els[r].cols) else {
                continue;
            };
            let free_row = next_unused(slots, reserved);
            if free_row >= 32 {
                return Ok((mesh_dxil.to_vec(), pixel_dxil.to_vec(), plan.summary));
            }
            keep[keep_idx] = true;
            pinned[keep_idx] = false;
            slots[keep_idx] = Some(SlotPlacement {
                row: free_row,
                col: 0,
                cols: els[keep_idx].cols,
                src_col_shift: 0,
            });
        }
    }

    let Some(new_mesh) = ms_prog.rewrite_mesh(
        &plan.out_slots,
        &plan.prim_slots,
        &plan.pinned_out,
        &plan.pinned_prim,
    ) else {
        return Ok((mesh_dxil.to_vec(), pixel_dxil.to_vec(), plan.summary));
    };
    let Some(new_pixel) = ps_prog.rewrite_pixel(&plan.in_slots, &plan.pinned_in) else {
        return Ok((mesh_dxil.to_vec(), pixel_dxil.to_vec(), plan.summary));
    };

    let old_rows = osg.iter().filter_map(|e| e.row).map(|r| r + 1).max().unwrap_or(0)
        + psg.iter().filter_map(|e| e.row).map(|r| r + 1).max().unwrap_or(0);
    let new_rows = plan
        .out_slots
        .iter()
        .flatten()
        .map(|s| s.row + 1)
        .max()
        .unwrap_or(0)
        + plan
            .prim_slots
            .iter()
            .flatten()
            .map(|s| s.row + 1)
            .max()
            .unwrap_or(0);
    let old_v_cols: u32 = osg.iter().map(|e| u32::from(e.cols)).sum();
    let new_v_cols: u32 = plan.out_slots.iter().flatten().map(|s| u32::from(s.cols)).sum();
    let old_p_cols: u32 = psg.iter().map(|e| u32::from(e.cols)).sum();
    let new_p_cols: u32 = plan.prim_slots.iter().flatten().map(|s| u32::from(s.cols)).sum();
    let cols_trimmed = u64::from(old_v_cols.saturating_sub(new_v_cols))
        + u64::from(old_p_cols.saturating_sub(new_p_cols));
    let groups_before = nv_occupancy_groups(max_v, max_p, old_v_cols);
    let groups_after = nv_occupancy_groups(max_v, max_p, new_v_cols);
    let new_bytes = 4 * (u64::from(new_v_cols) * u64::from(max_v).next_multiple_of(32)
        + u64::from(new_p_cols) * u64::from(max_p).next_multiple_of(32));
    note_compaction_applied(
        u64::from(old_rows.saturating_sub(new_rows)),
        cols_trimmed,
        u64::from(groups_after.saturating_sub(groups_before)),
    );
    note_link_stats(
        plan.summary.raw_bytes,
        new_bytes,
        new_rows < old_rows || plan.summary.rows_compacted > 0,
        cols_trimmed > 0,
    );
    BARY_PAIRS_UNLOCKED.fetch_add(1, Ordering::Relaxed);

    Ok((new_mesh, new_pixel, plan.summary))
}

// ---------------------------------------------------------------------------
// Clean-room LLVM 3.7 bitcode scanner & surgical signature rewriter supporting
// extended opcodes (INSERTELT, SHUFFLEVEC, STORE_OLD, INSERTVAL, FENCE) and
// pinned `attributeAtVertex` elements.
// ---------------------------------------------------------------------------

fn put_u32(data: &mut [u8], at: usize, value: u32) {
    data[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn gather_bits(bits: u8, shift: u8, cols: u8) -> u8 {
    (bits >> shift) & ((1u8 << cols) - 1)
}

fn rebuild_strings(
    table: &[u8],
    used: impl Iterator<Item = u32>,
    start: usize,
) -> Option<(Vec<u8>, BTreeMap<u32, u32>)> {
    let mut places: BTreeMap<u32, u32> = used.map(|at| (at, 0)).collect();
    let mut out = Vec::new();
    for (&from, to) in &mut places {
        *to = (start + out.len()) as u32;
        let text = table.get(from as usize..)?;
        let nul = text.iter().position(|&b| b == 0)?;
        out.extend_from_slice(&text[..=nul]);
    }
    Some((out, places))
}

fn bc_integer(record: &[u64]) -> Option<i64> {
    match *record {
        [2] => Some(0),
        [4, value] => {
            if value & 1 == 0 {
                i64::try_from(value >> 1).ok()
            } else {
                i64::try_from(value >> 1).ok().map(|v| -v)
            }
        }
        _ => None,
    }
}

fn bc_text(s: &str) -> Vec<u64> {
    s.bytes().map(u64::from).collect()
}

struct BcBits<'a> {
    data: &'a [u8],
    at: usize,
}

impl BcBits<'_> {
    fn fixed(&mut self, width: u32) -> Option<u64> {
        if width == 0 {
            return Some(0);
        }
        if width > 32 || self.at.checked_add(width as usize)? > self.data.len() * 8 {
            return None;
        }
        let data = self.data.get(self.at / 8..)?;
        let mut bytes = [0u8; 8];
        let n = data.len().min(8);
        bytes[..n].copy_from_slice(&data[..n]);
        let value = (u64::from_le_bytes(bytes) >> (self.at % 8)) & ((1u64 << width) - 1);
        self.at += width as usize;
        Some(value)
    }

    fn vbr(&mut self, width: u32) -> Option<u64> {
        let more = 1u64 << width.checked_sub(1)?;
        let (mut value, mut shift) = (0u64, 0u32);
        loop {
            let chunk = self.fixed(width)?;
            value |= (chunk & (more - 1)).checked_shl(shift)?;
            if chunk & more == 0 {
                return Some(value);
            }
            shift = shift.checked_add(width - 1)?;
        }
    }

    fn align(&mut self) {
        self.at = self.at.next_multiple_of(32);
    }

    fn abbreviation(&mut self) -> Option<Vec<BcOp>> {
        let mut ops = Vec::new();
        for _ in 0..self.vbr(5)? {
            ops.push(if self.fixed(1)? != 0 {
                BcOp::Literal(self.vbr(8)?)
            } else {
                match self.fixed(3)? {
                    1 => BcOp::Fixed(self.vbr(5)? as u32),
                    2 => BcOp::Vbr(self.vbr(5)? as u32),
                    3 => BcOp::Array,
                    4 => BcOp::Char6,
                    5 => BcOp::Blob,
                    _ => return None,
                }
            });
        }
        let known = |op: &BcOp| !matches!(op, BcOp::Fixed(33..) | BcOp::Vbr(0 | 33..));
        ops.iter().all(known).then_some(ops)
    }

    fn operand(&mut self, op: &BcOp) -> Option<u64> {
        match *op {
            BcOp::Literal(value) => Some(value),
            BcOp::Fixed(width) => self.fixed(width),
            BcOp::Vbr(width) => self.vbr(width),
            BcOp::Char6 => {
                let set = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._";
                Some(u64::from(*set.get(self.fixed(6)? as usize)?))
            }
            BcOp::Array | BcOp::Blob => None,
        }
    }

    fn record(&mut self, abbrev: Option<&[BcOp]>, out: &mut Vec<u64>) -> Option<bool> {
        let Some(ops) = abbrev else {
            out.push(self.vbr(6)?);
            let n = self.vbr(6)?;
            for _ in 0..n {
                out.push(self.vbr(6)?);
            }
            return Some(true);
        };
        let mut it = ops.iter();
        while let Some(op) = it.next() {
            match op {
                BcOp::Array => {
                    let each = it.next()?;
                    for _ in 0..self.vbr(6)? {
                        out.push(self.operand(each)?);
                    }
                }
                BcOp::Blob => {
                    let len = self.vbr(6)? as usize;
                    self.align();
                    self.at = self.at.checked_add(len.checked_mul(8)?)?;
                    if self.at > self.data.len() * 8 {
                        return None;
                    }
                    self.align();
                    return Some(false);
                }
                _ => out.push(self.operand(op)?),
            }
        }
        Some(true)
    }
}

#[derive(Clone)]
enum BcOp {
    Literal(u64),
    Fixed(u32),
    Vbr(u32),
    Array,
    Char6,
    Blob,
}

#[derive(Default)]
struct BcOut {
    bytes: Vec<u8>,
    held: u64,
    count: u32,
}

impl BcOut {
    fn fixed(&mut self, value: u64, width: u32) {
        self.held |= value << self.count;
        self.count += width;
        if self.count >= 32 {
            self.bytes
                .extend_from_slice(&(self.held as u32).to_le_bytes());
            self.held >>= 32;
            self.count -= 32;
        }
    }

    fn vbr(&mut self, mut value: u64, width: u32) {
        let more = 1u64 << (width - 1);
        while value >= more {
            self.fixed((value & (more - 1)) | more, width);
            value >>= width - 1;
        }
        self.fixed(value, width);
    }

    fn align(&mut self) {
        if self.count != 0 {
            self.fixed(0, 32 - self.count);
        }
    }

    fn copy(&mut self, data: &[u8], bits: &Range<usize>) {
        let mut from = BcBits {
            data,
            at: bits.start,
        };
        while from.at < bits.end {
            let width = (bits.end - from.at).min(32) as u32;
            self.fixed(from.fixed(width).unwrap_or_default(), width);
        }
    }

    fn record(&mut self, record: &[u64], width: u32) {
        self.fixed(3, width);
        self.vbr(record[0], 6);
        self.vbr((record.len() - 1) as u64, 6);
        for &op in &record[1..] {
            self.vbr(op, 6);
        }
    }
}

const BC_INFO: u32 = 0;
const BC_MODULE: u32 = 8;
const BC_PARAMATTR: u32 = 9;
const BC_PARAMATTR_GROUP: u32 = 10;
const BC_CONSTANTS: u32 = 11;
const BC_FUNCTION: u32 = 12;
const BC_SYMBOLS: u32 = 14;
const BC_METADATA: u32 = 15;
const BC_ATTACHMENTS: u32 = 16;
const BC_TYPES: u32 = 17;

enum BcWhat {
    Enter,
    Leave,
    Record(Range<usize>),
    Other,
}

struct BcItem {
    what: BcWhat,
    block: u32,
    width: u32,
    bits: Range<usize>,
}

struct BcModule<'a> {
    data: &'a [u8],
    items: Vec<BcItem>,
    records: Vec<u64>,
}

type BcEdits = HashMap<usize, Vec<Vec<u64>>>;

impl<'a> BcModule<'a> {
    fn parse(data: &'a [u8]) -> Option<Self> {
        struct Open {
            block: u32,
            width: u32,
            end: usize,
            abbrevs: Vec<Vec<BcOp>>,
        }
        let mut bits = BcBits { data, at: 0 };
        if bits.fixed(32)? != 0xdec0_4342 {
            return None;
        }
        let (mut items, mut records) = (Vec::new(), Vec::new());
        let mut shared: HashMap<u32, Vec<Vec<BcOp>>> = HashMap::new();
        let mut about = 0u32;
        let mut open: Vec<Open> = Vec::new();
        loop {
            let from = bits.at;
            let (block, width) = open.last().map_or((BC_INFO, 2), |o| (o.block, o.width));
            let what = match bits.fixed(width)? {
                0 => {
                    bits.align();
                    if open.pop()?.end != bits.at {
                        return None;
                    }
                    BcWhat::Leave
                }
                1 => {
                    let (sub_block, inner) = (bits.vbr(8)? as u32, bits.vbr(4)? as u32);
                    let header = from..bits.at;
                    bits.align();
                    let end = (bits.fixed(32)? as usize).checked_mul(32)?.checked_add(bits.at)?;
                    let known = matches!(
                        sub_block,
                        BC_INFO | BC_MODULE..=BC_FUNCTION | BC_SYMBOLS..=BC_TYPES
                    );
                    if !known
                        || !(2..=32).contains(&inner)
                        || open.is_empty() != (sub_block == BC_MODULE)
                    {
                        return None;
                    }
                    let abbrevs = shared.get(&sub_block).cloned().unwrap_or_default();
                    open.push(Open {
                        block: sub_block,
                        width: inner,
                        end,
                        abbrevs,
                    });
                    items.push(BcItem {
                        what: BcWhat::Enter,
                        block: sub_block,
                        width,
                        bits: header,
                    });
                    continue;
                }
                2 => {
                    let abbrev = bits.abbreviation()?;
                    if block == BC_INFO {
                        shared.entry(about).or_default().push(abbrev);
                    } else {
                        open.last_mut()?.abbrevs.push(abbrev);
                    }
                    BcWhat::Other
                }
                number => {
                    let first = records.len();
                    let abbrevs = &open.last()?.abbrevs;
                    let abbrev = match number {
                        3 => None,
                        n => Some(&abbrevs.get(n as usize - 4)?[..]),
                    };
                    let has_rec = bits.record(abbrev, &mut records)?;
                    if !has_rec {
                        BcWhat::Other
                    } else if block == BC_INFO {
                        if let [1, target] = records[first..] {
                            about = target as u32;
                        }
                        BcWhat::Other
                    } else {
                        BcWhat::Record(first..records.len())
                    }
                }
            };
            items.push(BcItem {
                what,
                block,
                width,
                bits: from..bits.at,
            });
            if open.is_empty() {
                return (bits.at == data.len() * 8).then_some(Self {
                    data,
                    items,
                    records,
                });
            }
        }
    }

    fn record(&self, item: usize) -> &[u64] {
        match &self.items[item].what {
            BcWhat::Record(place) => &self.records[place.clone()],
            _ => &[],
        }
    }

    fn with_edits(&self, edits: &BcEdits) -> Option<Vec<u8>> {
        let mut out = BcOut::default();
        let mut lengths = Vec::new();
        out.fixed(0xdec0_4342, 32);
        for (i, item) in self.items.iter().enumerate() {
            match (&item.what, edits.get(&i)) {
                (BcWhat::Enter, _) => {
                    out.copy(self.data, &item.bits);
                    out.align();
                    lengths.push(out.bytes.len());
                    out.fixed(0, 32);
                }
                (BcWhat::Leave, _) => {
                    out.fixed(0, item.width);
                    out.align();
                    let at = lengths.pop()?;
                    let words = (out.bytes.len() - at) / 4 - 1;
                    put_u32(&mut out.bytes, at, words as u32);
                }
                (_, Some(recs)) => {
                    for r in recs {
                        out.record(r, item.width);
                    }
                }
                _ => out.copy(self.data, &item.bits),
            }
        }
        Some(out.bytes)
    }
}

struct BaryBcUse {
    item: usize,
    instruction: u64,
    next: u64,
    function: u64,
    side: u8,
    element: usize,
    column: Option<u8>,
    is_bary: bool,
}

struct BaryBcProgram<'a> {
    container: &'a Container<'a>,
    is_mesh: bool,
    osg: &'a [SigElement],
    psg: &'a [SigElement],
    isg: &'a [SigElement],
    module: BcModule<'a>,
    type_count: usize,
    types: Vec<usize>,
    metadata: Vec<usize>,
    named: HashMap<Vec<u64>, usize>,
    constants: HashMap<u64, (u64, usize)>,
    shared: HashMap<(u64, i64), u64>,
    elements_by_side: [Vec<(u64, usize)>; 3],
    uses: Vec<BaryBcUse>,
    entry: u64,
    signatures: u64,
    saw_dynamic_sig_id: bool,
}

impl<'a> BaryBcProgram<'a> {
    fn read_pixel(
        container: &'a Container<'a>,
        isg: &'a [SigElement],
        scan_only: bool,
    ) -> Option<Self> {
        let mut p = Self::init(container, false, &[], &[], isg)?;
        p.scan(scan_only)?;
        p.find_elements(scan_only)?;
        Some(p)
    }

    fn read_mesh(
        container: &'a Container<'a>,
        osg: &'a [SigElement],
        psg: &'a [SigElement],
    ) -> Option<Self> {
        let mut p = Self::init(container, true, osg, psg, &[])?;
        p.scan(false)?;
        p.find_elements(false)?;
        Some(p)
    }

    fn init(
        container: &'a Container<'a>,
        is_mesh: bool,
        osg: &'a [SigElement],
        psg: &'a [SigElement],
        isg: &'a [SigElement],
    ) -> Option<Self> {
        let dxil = container.part(FourCC::DXIL)?.data;
        if u32_at(dxil, 16).ok()? != 16 || u32_at(dxil, 20).ok()? as usize + 24 != dxil.len() {
            return None;
        }
        let module = BcModule::parse(&dxil[24..])?;
        Some(Self {
            container,
            is_mesh,
            osg,
            psg,
            isg,
            module,
            type_count: 0,
            types: Vec::new(),
            metadata: Vec::new(),
            named: HashMap::new(),
            constants: HashMap::new(),
            shared: HashMap::new(),
            elements_by_side: [Vec::new(), Vec::new(), Vec::new()],
            uses: Vec::new(),
            entry: 0,
            signatures: 0,
            saw_dynamic_sig_id: false,
        })
    }

    fn scan(&mut self, scan_only: bool) -> Option<()> {
        let module = &self.module;
        let mut functions: HashMap<u64, String> = HashMap::new();
        let mut calls = Vec::new();
        let (mut values, mut kind, mut name, mut instruction) = (0u64, 0u64, &[][..], 0u64);
        let (mut inside, mut own, mut bodies) = (false, 0u64, 0usize);
        for (i, item) in module.items.iter().enumerate() {
            if let (BcWhat::Enter | BcWhat::Leave, BC_FUNCTION) = (&item.what, item.block) {
                inside = matches!(item.what, BcWhat::Enter);
                own = values;
                bodies += usize::from(inside);
            }
            let r = module.record(i);
            let next = if inside { &mut own } else { &mut values };
            match (item.block, r) {
                (_, []) => {}
                (BC_PARAMATTR | BC_PARAMATTR_GROUP, _) => {}
                (BC_TYPES, [1, _]) => self.type_count = i,
                (BC_TYPES, [19, ..]) => {}
                (BC_TYPES, _) => self.types.push(i),
                (BC_MODULE, [1, version @ ..]) if version != [1] => return None,
                (BC_MODULE, [7 | 9 | 14, ..]) => *next += 1,
                (BC_MODULE, [8, ty_idx, _, declared, ..]) => {
                    if *declared == 0
                        && module.record(*self.types.get(*ty_idx as usize)?).len() != 3
                        && !scan_only
                    {
                        return None;
                    }
                    *next += 1;
                }
                (BC_CONSTANTS, [1, of]) => kind = *of,
                (BC_CONSTANTS, r) => {
                    self.constants.insert(*next, (kind, i));
                    if let (false, [7, width], Some(value)) = (
                        inside,
                        module.record(*self.types.get(kind as usize)?),
                        bc_integer(r),
                    ) {
                        self.shared.entry((*width, value)).or_insert(*next);
                    }
                    *next += 1;
                }
                (BC_METADATA, _) if inside => return None,
                (BC_METADATA, [1 | 2 | 3 | 5, ..]) => self.metadata.push(i),
                (BC_METADATA, [4, text @ ..]) => name = text,
                (BC_METADATA, [10, ..]) => {
                    self.named.insert(name.to_vec(), i);
                }
                (BC_METADATA, [6, ..]) => {}
                (BC_METADATA, _) if !scan_only => return None,
                (BC_SYMBOLS, [1, value, text @ ..]) if !inside => {
                    functions.insert(*value, text.iter().map(|&c| char::from(c as u8)).collect());
                }
                (BC_FUNCTION, [1 | 33 | 35, ..]) => {}
                (BC_FUNCTION, [code, ..]) => {
                    // Support full LLVM 3.7 value-producing vs void instruction codes
                    // (including INSERTELT=7, SHUFFLEVEC=23, STORE_OLD=24, INSERTVAL=27,
                    // FENCE=36, ATOMICRMW_OLD=38, GEP_OLD=43/47, STORE=44, CMPXCHG=46).
                    let makes = match (code, r) {
                        (34, [_, _, flags, of, _, ..])
                            if (flags >> 15) & 1 != 0 && (flags >> 17) & 1 == 0 =>
                        {
                            calls.push((i, instruction, *next));
                            let &[21, _, returns, ..] =
                                module.record(*self.types.get(*of as usize)?)
                            else {
                                return None;
                            };
                            module.record(*self.types.get(returns as usize)?) != [2]
                        }
                        (
                            2 | 3 | 6 | 7 | 16 | 19 | 20 | 23 | 26 | 27 | 28 | 29 | 38 | 43 | 46
                            | 47,
                            _,
                        ) => true,
                        (10 | 11 | 12 | 24 | 36 | 44, _) => false,
                        _ => return None,
                    };
                    *next += u64::from(makes);
                    instruction += 1;
                }
                _ => {}
            }
        }
        for (item, instruction, next) in calls {
            let r = module.record(item);
            let function = next.checked_sub(*r.get(4)?)?;
            let Some(fname) = functions.get(&function) else {
                continue;
            };
            let Some(op_stem) = fname.split('.').nth(2) else {
                continue;
            };
            let (side, is_bary) = if !self.is_mesh
                && matches!(
                    op_stem,
                    "loadInput" | "evalSnapped" | "evalSampleIndex" | "evalCentroid"
                ) {
                (0u8, false)
            } else if !self.is_mesh && op_stem == "attributeAtVertex" {
                (0u8, true)
            } else if self.is_mesh && op_stem == "storeVertexOutput" {
                (1u8, false)
            } else if self.is_mesh && op_stem == "storePrimitiveOutput" {
                (2u8, false)
            } else {
                continue;
            };
            let elem_opt = r
                .get(6)
                .and_then(|&rel| next.checked_sub(rel))
                .and_then(|id| self.integer(id))
                .and_then(|v| usize::try_from(v).ok());
            let Some(element) = elem_opt else {
                self.saw_dynamic_sig_id = true;
                continue;
            };
            let column = r
                .get(8)
                .and_then(|&rel| next.checked_sub(rel))
                .and_then(|id| self.integer(id))
                .and_then(|v| u8::try_from(v).ok());
            self.uses.push(BaryBcUse {
                item,
                instruction,
                next,
                function,
                side,
                element,
                column,
                is_bary,
            });
        }
        (bodies == 1).then_some(())
    }

    fn find_elements(&mut self, scan_only: bool) -> Option<()> {
        let &[10, entry] = self.module.record(*self.named.get(&bc_text("dx.entryPoints"))?)
        else {
            return None;
        };
        self.entry = entry + 1;
        self.signatures = *self.meta(self.entry)?.get(3)?;
        let sigs_rec = self.meta(self.signatures)?.to_vec();
        let sides: &[u8] = if self.is_mesh { &[1, 2] } else { &[0] };
        for &side in sides {
            let rows = self.slot_rows(usize::from(side));
            let list_ref = sigs_rec.get(1 + usize::from(side)).copied().unwrap_or(0);
            let list = if list_ref == 0 {
                Vec::new()
            } else {
                self.meta(list_ref)?[1..].to_vec()
            };
            let mut mapped = Vec::with_capacity(list.len());
            for (number, element) in list.into_iter().enumerate() {
                let &[_, id, name, _, _, indices, _, _, _, _, _, _] = self.meta(element)? else {
                    return None;
                };
                let ([1, name_bytes @ ..], &[_, idx_ref]) =
                    (self.meta(name)?, self.meta(indices)?)
                else {
                    return None;
                };
                let index = self.meta_integer(idx_ref)?;
                let row_idx = rows.iter().position(|r| {
                    i64::from(r.index) == index
                        && r.name.bytes().map(u64::from).eq(name_bytes.iter().copied())
                })?;
                if self.meta_integer(id)? != number as i64 {
                    return None;
                }
                mapped.push((element, row_idx));
            }
            if mapped.len() != rows.len() {
                return None;
            }
            self.elements_by_side[usize::from(side)] = mapped;
        }
        if !scan_only {
            for u in &self.uses {
                let rows = self.slot_rows(usize::from(u.side));
                let Some(&(_, row_idx)) = self.elements_by_side[usize::from(u.side)].get(u.element)
                else {
                    return None;
                };
                if let Some(col) = u.column
                    && col >= rows[row_idx].cols
                {
                    return None;
                }
            }
        }
        Some(())
    }

    fn slot_rows(&self, side: usize) -> &[SigElement] {
        match side {
            0 => self.isg,
            1 => self.osg,
            _ => self.psg,
        }
    }

    fn integer(&self, value: u64) -> Option<i64> {
        bc_integer(self.module.record(self.constants.get(&value)?.1))
    }

    fn meta(&self, reference: u64) -> Option<&[u64]> {
        Some(
            self.module
                .record(*self.metadata.get(reference.checked_sub(1)? as usize)?),
        )
    }

    fn meta_integer(&self, reference: u64) -> Option<i64> {
        match *self.meta(reference)? {
            [2, _, value] => self.integer(value),
            _ => None,
        }
    }

    fn meta_constant(&self, width: u64, value: i64) -> Option<Vec<u64>> {
        let cid = *self.shared.get(&(width, value))?;
        Some(vec![2, self.constants.get(&cid)?.0, cid])
    }

    fn append_after(&self, edits: &mut BcEdits, item: usize, new: Vec<Vec<u64>>) {
        edits
            .entry(item)
            .or_insert_with(|| vec![self.module.record(item).to_vec()])
            .extend(new);
    }

    fn scalar_extent(rows: &[SigElement], slots: &[Option<SlotPlacement>]) -> usize {
        rows.iter()
            .zip(slots)
            .filter_map(|(e, s)| {
                let s = (*s)?;
                if is_generic(e) {
                    Some(s.row as usize * 4 + usize::from(s.col + s.cols))
                } else {
                    e.row.map(|r| r as usize * 4 + usize::from(e.col + e.cols))
                }
            })
            .max()
            .unwrap_or(0)
    }

    fn reg_count(rows: &[SigElement], slots: &[Option<SlotPlacement>]) -> usize {
        rows.iter()
            .zip(slots)
            .filter_map(|(e, s)| {
                let s = (*s)?;
                if is_generic(e) {
                    Some(s.row as usize + 1)
                } else {
                    e.row.map(|r| r as usize + 1)
                }
            })
            .max()
            .unwrap_or(0)
    }

    fn move_scalar_table<T: Copy + Default>(
        rows: &[SigElement],
        slots: &[Option<SlotPlacement>],
        table: &[T],
        each: usize,
        out_cols: usize,
    ) -> Option<Vec<T>> {
        let mut new = vec![T::default(); each.checked_mul(out_cols)?];
        for (e, slot) in rows.iter().zip(slots) {
            let Some(s) = slot else { continue };
            let Some(orig_row) = e.row else { continue };
            let (dst_row, dst_col, shift, cols) = if is_generic(e) {
                (s.row, s.col, s.src_col_shift, s.cols)
            } else {
                (orig_row, e.col, 0, e.cols)
            };
            for k in 0..cols {
                let from = orig_row as usize * 4 + usize::from(e.col + shift + k);
                let to = dst_row as usize * 4 + usize::from(dst_col + k);
                if let (Some(src), Some(dst)) = (
                    table.get(each * from..each * (from + 1)),
                    new.get_mut(each * to..each * (to + 1)),
                ) {
                    dst.copy_from_slice(src);
                }
            }
        }
        Some(new)
    }

    fn rewrite_pixel(&self, in_slots: &[Option<SlotPlacement>], pinned_in: &[bool]) -> Option<Vec<u8>> {
        let empty_s: [Option<SlotPlacement>; 0] = [];
        let empty_p: [bool; 0] = [];
        self.rewrite_container([in_slots, &empty_s, &empty_s], [pinned_in, &empty_p, &empty_p], &[0])
    }

    fn rewrite_mesh(
        &self,
        out_slots: &[Option<SlotPlacement>],
        prim_slots: &[Option<SlotPlacement>],
        pinned_out: &[bool],
        pinned_prim: &[bool],
    ) -> Option<Vec<u8>> {
        let empty_s: [Option<SlotPlacement>; 0] = [];
        let empty_p: [bool; 0] = [];
        let sides: &[u8] = if self.container.part(FourCC::PSG1).is_some() {
            &[1, 2]
        } else {
            &[1]
        };
        self.rewrite_container(
            [&empty_s, out_slots, prim_slots],
            [&empty_p, pinned_out, pinned_prim],
            sides,
        )
    }

    fn rewrite_container(
        &self,
        slots_by_side: [&[Option<SlotPlacement>]; 3],
        pinned_by_side: [&[bool]; 3],
        sides: &[u8],
    ) -> Option<Vec<u8>> {
        let mut edits = BcEdits::new();
        let mut new_ids: [Vec<Option<u32>>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for &side_u8 in sides {
            let side = usize::from(side_u8);
            let slots = slots_by_side[side];
            let mut next = 0u32;
            for &(_, row_idx) in &self.elements_by_side[side] {
                let live = slots[row_idx].is_some();
                new_ids[side].push(live.then_some(next));
                next += u32::from(live);
            }
        }

        let mut gone: Vec<u64> = Vec::new();
        for u in &self.uses {
            let side = usize::from(u.side);
            let Some(&(_, row_idx)) = self.elements_by_side[side].get(u.element) else {
                return None;
            };
            let Some(slot) = slots_by_side[side][row_idx] else {
                if u.side == 0 {
                    return None;
                }
                gone.push(u.instruction);
                edits.insert(u.item, Vec::new());
                continue;
            };
            let is_pinned = pinned_by_side[side][row_idx] || !is_generic(&self.slot_rows(side)[row_idx]);
            let new_sig_id = new_ids[side][u.element]?;
            let mut call = self.module.record(u.item).to_vec();
            let mut changed = false;
            if new_sig_id != u.element as u32 {
                let cid = *self.shared.get(&(32, i64::from(new_sig_id)))?;
                call[6] = u.next.checked_sub(cid)?;
                changed = true;
            }
            if !is_pinned {
                let orig_col = u.column?;
                if orig_col < slot.src_col_shift || orig_col >= slot.src_col_shift + slot.cols {
                    if u.side == 0 {
                        return None;
                    }
                    gone.push(u.instruction);
                    edits.insert(u.item, Vec::new());
                    continue;
                }
                let new_col = orig_col - slot.src_col_shift;
                if new_col != orig_col {
                    let cid = *self.shared.get(&(8, i64::from(new_col)))?;
                    call[8] = u.next.checked_sub(cid)?;
                    changed = true;
                }
            }
            if changed {
                edits.insert(u.item, vec![call]);
            }
        }
        gone.sort_unstable();

        if !gone.is_empty() {
            for (i, item) in self.module.items.iter().enumerate() {
                let r = self.module.record(i);
                if item.block == BC_ATTACHMENTS && r.len() >= 2 && r.len() % 2 == 0 {
                    let new = match gone.binary_search(&r[1]) {
                        Ok(_) => Vec::new(),
                        Err(before) => {
                            let mut patched = r.to_vec();
                            patched[1] = r[1].checked_sub(before as u64)?;
                            vec![patched]
                        }
                    };
                    edits.insert(i, new);
                }
            }
        }

        self.edit_view_state(slots_by_side, &mut edits)?;

        let mut new_md: Vec<Vec<u64>> = Vec::new();
        let base_md = self.metadata.len();
        let mut add_md = |rec: Vec<u64>| -> u64 {
            new_md.push(rec);
            (base_md + new_md.len()) as u64
        };
        let mut signatures = self.meta(self.signatures)?.to_vec();
        for &side_u8 in sides {
            let side = usize::from(side_u8);
            let rows = self.slot_rows(side);
            let slots = slots_by_side[side];
            let pinned = pinned_by_side[side];
            let mut list = vec![3u64];
            for (old_id, &(md_ref, row_idx)) in self.elements_by_side[side].iter().enumerate() {
                let Some(slot) = slots[row_idx] else {
                    continue;
                };
                let new_id = new_ids[side][old_id]?;
                let orig = &rows[row_idx];
                let is_pinned = pinned[row_idx] || !is_generic(orig);
                let mut el_rec = self.meta(md_ref)?.to_vec();
                let mut dirty = false;
                if new_id != old_id as u32 {
                    el_rec[1] = add_md(self.meta_constant(32, i64::from(new_id))?);
                    dirty = true;
                }
                if !is_pinned
                    && (slot.row != orig.row.unwrap_or(0)
                        || slot.col != orig.col
                        || slot.cols != orig.cols)
                {
                    if slot.cols != orig.cols {
                        el_rec[8] = add_md(self.meta_constant(8, i64::from(slot.cols))?);
                    }
                    if Some(slot.row) != orig.row {
                        el_rec[9] = add_md(self.meta_constant(32, i64::from(slot.row))?);
                    }
                    if slot.col != orig.col {
                        el_rec[10] = add_md(self.meta_constant(8, i64::from(slot.col))?);
                    }
                    if el_rec[11] != 0 && (slot.src_col_shift > 0 || slot.cols < orig.cols) {
                        let &[code, tag, _] = self.meta(el_rec[11])? else {
                            return None;
                        };
                        if self.meta_integer(tag)? != 3 {
                            return None;
                        }
                        let new_usage = gather_bits(orig.usage, slot.src_col_shift, slot.cols);
                        let usage_val = add_md(self.meta_constant(32, i64::from(new_usage))?);
                        el_rec[11] = add_md(vec![code, tag, usage_val]);
                    }
                    dirty = true;
                }
                list.push(if dirty { add_md(el_rec) } else { md_ref });
            }
            signatures[1 + side] = if list.len() == 1 { 0 } else { add_md(list) };
        }
        let mut entry = self.meta(self.entry)?.to_vec();
        entry[3] = add_md(signatures);
        let entry_ref = add_md(entry);
        edits.insert(
            *self.named.get(&bc_text("dx.entryPoints"))?,
            vec![vec![10, entry_ref - 1]],
        );
        self.append_after(&mut edits, *self.metadata.last()?, new_md);

        let mut dxil = self.container.part(FourCC::DXIL)?.data[..24].to_vec();
        let code = self.module.with_edits(&edits)?;
        put_u32(&mut dxil, 4, ((24 + code.len()) / 4) as u32);
        put_u32(&mut dxil, 20, code.len() as u32);
        dxil.extend(code);

        let mut parts: Vec<(FourCC, Cow<'_, [u8]>)> = Vec::with_capacity(self.container.parts.len());
        for p in &self.container.parts {
            let data = match p.fourcc {
                FourCC::DXIL => Cow::Owned(std::mem::take(&mut dxil)),
                FourCC::PSV0 => Cow::Owned(self.rewrite_psv(p.data, slots_by_side, pinned_by_side, sides)?),
                FourCC::HASH => Cow::Owned(vec![0u8; p.data.len()]),
                FourCC::ISG1 if !self.is_mesh => {
                    Cow::Owned(self.rewrite_sig_part(p.data, 0, slots_by_side[0], pinned_by_side[0], true)?)
                }
                FourCC::OSG1 if self.is_mesh => {
                    Cow::Owned(self.rewrite_sig_part(p.data, 1, slots_by_side[1], pinned_by_side[1], false)?)
                }
                FourCC::PSG1 if self.is_mesh => {
                    Cow::Owned(self.rewrite_sig_part(p.data, 2, slots_by_side[2], pinned_by_side[2], false)?)
                }
                _ => Cow::Borrowed(p.data),
            };
            parts.push((p.fourcc, data));
        }
        Some(build_dxbc(&parts))
    }

    fn edit_view_state(
        &self,
        slots_by_side: [&[Option<SlotPlacement>]; 3],
        edits: &mut BcEdits,
    ) -> Option<()> {
        let Some(&named) = self.named.get(&bc_text("dx.viewIdState")) else {
            return Some(());
        };
        let &[_, node] = self.module.record(named) else {
            return None;
        };
        let &[_, reference] = self.meta(node + 1)? else {
            return None;
        };
        let &[2, kind, value] = self.meta(reference)? else {
            return None;
        };
        let &[11, length, of] = self.module.record(*self.types.get(kind as usize)?) else {
            return None;
        };
        let constant = self.constants.get(&value)?.1;
        let old: Vec<u64> = match self.module.record(constant) {
            [2] => vec![0; length as usize],
            [22, words @ ..] => words.to_vec(),
            [7, values @ ..] => values
                .iter()
                .map(|&v| self.integer(v).map(|x| x as u32 as u64))
                .collect::<Option<_>>()?,
            _ => return None,
        };
        let new = if self.is_mesh {
            let &[0, _, _] = old.as_slice() else {
                return None;
            };
            vec![
                0,
                Self::scalar_extent(self.osg, slots_by_side[1]) as u64,
                Self::scalar_extent(self.psg, slots_by_side[2]) as u64,
            ]
        } else {
            let &[inputs, outputs, ref table @ ..] = old.as_slice() else {
                return None;
            };
            let each = (outputs as usize).div_ceil(32);
            if table.len() != (inputs as usize).checked_mul(each)? {
                return None;
            }
            let new_in = Self::scalar_extent(self.isg, slots_by_side[0]);
            let moved = Self::move_scalar_table(self.isg, slots_by_side[0], table, each, new_in)?;
            [vec![new_in as u64, outputs], moved].concat()
        };
        let array = [11u64, new.len() as u64, of];
        let ty_num = self
            .types
            .iter()
            .position(|&t| self.module.record(t) == array)
            .unwrap_or(self.types.len()) as u64;
        if ty_num == self.types.len() as u64 {
            edits.insert(self.type_count, vec![vec![1, ty_num + 1]]);
            self.append_after(edits, *self.types.last()?, vec![array.to_vec()]);
        }
        edits.insert(
            constant,
            vec![vec![1, ty_num], [vec![22], new].concat(), vec![1, kind]],
        );
        edits.insert(
            self.metadata[reference as usize - 1],
            vec![vec![2, ty_num, value]],
        );
        Some(())
    }

    fn rewrite_sig_part(
        &self,
        old: &[u8],
        side: usize,
        slots: &[Option<SlotPlacement>],
        pinned: &[bool],
        is_input: bool,
    ) -> Option<Vec<u8>> {
        let count = u32_at(old, 0).ok()? as usize;
        let base = u32_at(old, 4).ok()? as usize;
        if base != 8 || old.len() < base + count * 32 {
            return None;
        }
        let rows = self.slot_rows(side);
        let mut kept: Vec<(Vec<u8>, u32)> = Vec::new();
        for (idx, e) in rows.iter().enumerate() {
            let Some(slot) = slots[idx] else { continue };
            let mut row_bytes = old[base + idx * 32..base + (idx + 1) * 32].to_vec();
            let orig_name_off = u32_at(&row_bytes, 4).ok()?;
            // Pinned elements preserve their exact original `(row, mask, rw_mask)`.
            if is_generic(e) && !pinned[idx] {
                put_u32(&mut row_bytes, 20, slot.row);
                let new_mask = ((1u8 << slot.cols) - 1) << slot.col;
                let used_rel = gather_bits(e.usage, slot.src_col_shift, slot.cols);
                let used_abs = used_rel << slot.col;
                row_bytes[24] = new_mask;
                row_bytes[25] = if is_input {
                    used_abs
                } else {
                    (!used_abs) & 0x0f
                };
            }
            kept.push((row_bytes, orig_name_off));
        }
        let (mut names, places) = rebuild_strings(
            old,
            kept.iter().map(|(_, off)| *off),
            8 + 32 * kept.len(),
        )?;
        if u32_at(self.container.part(FourCC::PSV0)?.data, 0).ok()? >= 52 {
            names.resize(names.len().next_multiple_of(4), 0);
        }
        let mut ordered: Vec<(Vec<u8>, u32)> = kept
            .into_iter()
            .map(|(mut rb, off)| {
                let new_off = *places.get(&off)?;
                put_u32(&mut rb, 4, new_off);
                Some((rb, new_off))
            })
            .collect::<Option<Vec<_>>>()?;
        ordered.sort_by_key(|(rb, new_off)| (u32_at(rb, 20).unwrap_or(u32::MAX), *new_off));
        let mut out = [(ordered.len() as u32).to_le_bytes(), 8u32.to_le_bytes()].concat();
        for (rb, _) in ordered {
            out.extend_from_slice(&rb);
        }
        out.extend_from_slice(&names);
        Some(out)
    }

    fn rewrite_psv(
        &self,
        old: &[u8],
        slots_by_side: [&[Option<SlotPlacement>]; 3],
        pinned_by_side: [&[bool]; 3],
        sides: &[u8],
    ) -> Option<Vec<u8>> {
        let size = u32_at(old, 0).ok()? as usize;
        if size < 36 || old.len() < 4 + size {
            return None;
        }
        let mut info = old[4..4 + size].to_vec();
        if info[25] != 0 {
            return None;
        }
        let mut at = 4 + size;
        let mut take = |n: usize| -> Option<&[u8]> {
            let end = at.checked_add(n)?;
            let slice = old.get(at..end)?;
            at = end;
            Some(slice)
        };
        let res_count = u32_at(take(4)?, 0).ok()? as usize;
        let mut resources = (res_count as u32).to_le_bytes().to_vec();
        if res_count != 0 {
            let each = take(4)?;
            resources.extend_from_slice(each);
            let stride = u32_at(each, 0).ok()? as usize;
            resources.extend_from_slice(take(res_count.checked_mul(stride)?)?);
        }
        let text_len = u32_at(take(4)?, 0).ok()? as usize;
        let texts = take(text_len)?;
        let idx_len = u32_at(take(4)?, 0).ok()? as usize;
        let indices = take(idx_len.checked_mul(4)?)?;
        let orig_counts = [info[28], info[29], info[30]].map(usize::from);
        let total: usize = orig_counts.iter().sum();
        if total != 0 && u32_at(take(4)?, 0).ok()? != 16 {
            return None;
        }
        let orig_elems = take(total.checked_mul(16)?)?;
        let mut new_elems: Vec<Vec<u8>> = Vec::with_capacity(total);
        let mut cursor = 0usize;
        for side in 0..3usize {
            let count = orig_counts[side];
            let slice = &orig_elems[cursor * 16..(cursor + count) * 16];
            cursor += count;
            if !sides.contains(&(side as u8)) {
                for el in slice.chunks_exact(16) {
                    new_elems.push(el.to_vec());
                }
                continue;
            }
            let slots = slots_by_side[side];
            let pinned = pinned_by_side[side];
            let rows = self.slot_rows(side);
            for (local_id, el) in slice.chunks_exact(16).enumerate() {
                let &(_, row_idx) = self.elements_by_side[side].get(local_id)?;
                let Some(slot) = slots[row_idx] else {
                    continue;
                };
                let mut el_vec = el.to_vec();
                if is_generic(&rows[row_idx]) && !pinned[row_idx] {
                    el_vec[9] = u8::try_from(slot.row).ok()?;
                    el_vec[10] = 0x40 | (slot.col << 4) | (slot.cols & 0x0f);
                }
                new_elems.push(el_vec);
            }
            info[28 + side] = slots.iter().filter(|s| s.is_some()).count() as u8;
            let regs = Self::reg_count(rows, slots) as u8;
            match side {
                0 => info[31] = regs,
                1 => info[32] = regs,
                2 if self.is_mesh => info[26] = regs,
                _ => {}
            }
        }
        let orig_in_vecs = usize::from(old[4 + 31]);
        let orig_out_vecs = usize::from(old[4 + 32]);
        let each = (orig_out_vecs * 4).div_ceil(32) * 4;
        let table = &old[at..];
        let new_table = if !self.is_mesh {
            if table.len() != orig_in_vecs.checked_mul(4)?.checked_mul(each)? {
                return None;
            }
            let new_in_vecs = usize::from(info[31]);
            Self::move_scalar_table(self.isg, slots_by_side[0], table, each, new_in_vecs * 4)?
        } else {
            if orig_in_vecs != 0 || !table.is_empty() {
                return None;
            }
            Vec::new()
        };

        let entry_name = if size >= 52 {
            u32_at(&info, 48).ok()?
        } else {
            0
        };
        let used_strs = new_elems
            .iter()
            .filter_map(|e| u32_at(e, 0).ok())
            .chain([0, entry_name]);
        let (mut new_texts, str_places) = rebuild_strings(texts, used_strs, 0)?;
        new_texts.resize(new_texts.len().next_multiple_of(4), 0);
        if size >= 52 {
            put_u32(&mut info, 48, *str_places.get(&entry_name)?);
        }
        let mut idx_lists: BTreeMap<(u32, u8), u32> = new_elems
            .iter()
            .filter_map(|e| Some(((u32_at(e, 4).ok()?, e[8]), 0)))
            .collect();
        let mut new_indices = Vec::new();
        for (&(from, rows), to) in &mut idx_lists {
            *to = (new_indices.len() / 4) as u32;
            let start = (from as usize).checked_mul(4)?;
            let end = start.checked_add(usize::from(rows).checked_mul(4)?)?;
            new_indices.extend_from_slice(indices.get(start..end)?);
        }
        for e in &mut new_elems {
            let name_off = u32_at(e, 0).ok()?;
            let list_off = u32_at(e, 4).ok()?;
            let rows_byte = e[8];
            put_u32(e, 0, *str_places.get(&name_off)?);
            put_u32(e, 4, *idx_lists.get(&(list_off, rows_byte))?);
        }
        let mut out = old[..4].to_vec();
        out.extend_from_slice(&info);
        out.extend_from_slice(&resources);
        out.extend_from_slice(&(new_texts.len() as u32).to_le_bytes());
        out.extend_from_slice(&new_texts);
        out.extend_from_slice(&((new_indices.len() / 4) as u32).to_le_bytes());
        out.extend_from_slice(&new_indices);
        if !new_elems.is_empty() {
            out.extend_from_slice(&16u32.to_le_bytes());
            for e in new_elems {
                out.extend_from_slice(&e);
            }
        }
        out.extend_from_slice(&new_table);
        Some(out)
    }
}

fn build_dxbc(parts: &[(FourCC, Cow<'_, [u8]>)]) -> Vec<u8> {
    let mut out = b"DXBC".to_vec();
    out.extend_from_slice(&[0u8; 16]);
    for w in [1u32, 0u32, parts.len() as u32] {
        out.extend_from_slice(&w.to_le_bytes());
    }
    let mut at = 32 + 4 * parts.len();
    for (_, data) in parts {
        out.extend_from_slice(&(at as u32).to_le_bytes());
        at += 8 + data.len();
    }
    put_u32(&mut out, 24, at as u32);
    for (fourcc, data) in parts {
        out.extend_from_slice(&fourcc.0);
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
    }
    let digest = container_hash(&out[20..]);
    out[4..20].copy_from_slice(&digest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::{Attr, Bin, Term};
    use crate::emit::shader::{Mesh, Shader};

    fn sig(name: &str, index: u32, kind: u8, comp: u8, interp: u8, row: Option<u32>, cols: u8, usage: u8) -> SigElement {
        SigElement {
            name: name.into(),
            index,
            kind,
            comp,
            interp,
            row,
            col: 0,
            cols,
            usage,
            half: false,
        }
    }

    fn build_bary_pair(dyn_bary_col: bool) -> (Vec<u8>, Vec<u8>) {
        // Mesh shader exports:
        //  0: SV_Position @ row 0 (float4)
        //  1: TEXCOORD0   @ row 1 (u32x2, nointerpolation — read via attributeAtVertex!)
        //  2: TEXCOORD1   @ row 2 (float4 — DEAD, unread by PS)
        //  3: TEXCOORD2   @ row 3 (float2 — live interpolated)
        //  4: TEXCOORD3   @ row 4 (float2 — live interpolated, should pack with TEXCOORD2!)
        let mut ms = Shader::new(false);
        ms.mesh = Some(Mesh {
            max_vertices: 64,
            max_primitives: 64,
            topology: 2,
        });
        ms.threads = Some([64, 1, 1]);
        ms.outputs = vec![
            sig("SV_Position", 0, 3, 9, 0, Some(0), 4, 0b1111),
            sig("TEXCOORD", 0, 0, 5, 1, Some(1), 2, 0b0011),
            sig("TEXCOORD", 1, 0, 9, 2, Some(2), 4, 0b1111),
            sig("TEXCOORD", 2, 0, 9, 2, Some(3), 2, 0b0011),
            sig("TEXCOORD", 3, 0, 9, 2, Some(4), 2, 0b0011),
        ];
        let b = ms.entry;
        let (i32t, _f32t, voidt) = (ms.t.i32, ms.t.f32, ms.t.void);
        let lane = ms.op(b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
        let (k0, k1, k2, k3, k4, k64) = (
            ms.m.i32(0),
            ms.m.i32(1),
            ms.m.i32(2),
            ms.m.i32(3),
            ms.m.i32(4),
            ms.m.i32(64),
        );
        ms.op(b, "setMeshOutputCounts", Attr::NoUnwind, voidt, 168, &[k64, k64]);
        ms.op(b, "emitIndices", Attr::NoUnwind, voidt, 169, &[lane, k0, k0, k0]);
        let one_f = ms.m.f32(1.0f32.to_bits());
        for col in 0..4u8 {
            let c = ms.m.i8(col);
            ms.op(b, "storeVertexOutput.f32", Attr::NoUnwind, voidt, 171, &[k0, k0, c, one_f, lane]);
            ms.op(b, "storeVertexOutput.f32", Attr::NoUnwind, voidt, 171, &[k2, k0, c, one_f, lane]);
        }
        for col in 0..2u8 {
            let c = ms.m.i8(col);
            ms.op(b, "storeVertexOutput.i32", Attr::NoUnwind, voidt, 171, &[k1, k0, c, lane, lane]);
            ms.op(b, "storeVertexOutput.f32", Attr::NoUnwind, voidt, 171, &[k3, k0, c, one_f, lane]);
            ms.op(b, "storeVertexOutput.f32", Attr::NoUnwind, voidt, 171, &[k4, k0, c, one_f, lane]);
        }
        ms.m.terminate(b, Term::Ret);
        let ms_dxil = ms.finish();

        // Pixel shader reads:
        //  0: SV_Barycentrics (kind=28, row=None)
        //  1: TEXCOORD0 @ row 1 via attributeAtVertex (usage=0 in ISG1!)
        //  2: TEXCOORD1 @ row 2 (DEAD!)
        //  3: TEXCOORD2 @ row 3 via loadInput (float2)
        //  4: TEXCOORD3 @ row 4 via loadInput (float2)
        let mut ps = Shader::new(true);
        ps.inputs = vec![
            sig("SV_Barycentrics", 0, 28, 9, 0, None, 3, 0b111),
            sig("TEXCOORD", 0, 0, 5, 1, Some(1), 2, 0),
            sig("TEXCOORD", 1, 0, 9, 2, Some(2), 4, 0),
            sig("TEXCOORD", 2, 0, 9, 2, Some(3), 2, 0b0011),
            sig("TEXCOORD", 3, 0, 9, 2, Some(4), 2, 0b0011),
        ];
        ps.outputs = vec![sig("SV_Target", 0, 16, 9, 0, Some(0), 4, 0b1111)];
        let pb = ps.entry;
        let (pi32, pf32, pvoid) = (ps.t.i32, ps.t.f32, ps.t.void);
        let (pk0, pk1, pk3, pk4, undef) = (
            ps.m.i32(0),
            ps.m.i32(1),
            ps.m.i32(3),
            ps.m.i32(4),
            ps.m.undef(pi32),
        );
        let bary_col = if dyn_bary_col {
            // Dynamic i8 column on pinned attributeAtVertex must NOT refuse compaction!
            let c0 = ps.m.i8(0);
            let b0 = ps.op(pb, "loadInput.f32", Attr::ReadNone, pf32, 4, &[pk0, pk0, c0, undef]);
            let bi = ps.m.cast(pb, crate::emit::bitcode::Cast::FpToUi, b0, pi32);
            let k1 = ps.m.i32(1);
            let masked = ps.m.bin(pb, Bin::And, bi, k1);
            let i8t = ps.m.int(8);
            ps.m.cast(pb, crate::emit::bitcode::Cast::Trunc, masked, i8t)
        } else {
            ps.m.i8(0)
        };
        let aav = ps.op(
            pb,
            "attributeAtVertex.i32",
            Attr::ReadNone,
            pi32,
            137,
            &[pk1, pk0, bary_col, pk0],
        );
        let aav_f = ps.m.cast(pb, crate::emit::bitcode::Cast::UiToFp, aav, pf32);
        let c0 = ps.m.i8(0);
        let c1 = ps.m.i8(1);
        let t2x = ps.op(pb, "loadInput.f32", Attr::ReadNone, pf32, 4, &[pk3, pk0, c0, undef]);
        let t2y = ps.op(pb, "loadInput.f32", Attr::ReadNone, pf32, 4, &[pk3, pk0, c1, undef]);
        let t3x = ps.op(pb, "loadInput.f32", Attr::ReadNone, pf32, 4, &[pk4, pk0, c0, undef]);
        let t3y = ps.op(pb, "loadInput.f32", Attr::ReadNone, pf32, 4, &[pk4, pk0, c1, undef]);
        let s0 = ps.m.bin(pb, Bin::Add, aav_f, t2x);
        let s1 = ps.m.bin(pb, Bin::Add, t2y, t3x);
        let s2 = ps.m.bin(pb, Bin::Add, s0, t3y);
        ps.op(pb, "storeOutput.f32", Attr::NoUnwind, pvoid, 5, &[pk0, pk0, c0, s2]);
        ps.op(pb, "storeOutput.f32", Attr::NoUnwind, pvoid, 5, &[pk0, pk0, c1, s1]);
        let c2 = ps.m.i8(2);
        let c3 = ps.m.i8(3);
        ps.op(pb, "storeOutput.f32", Attr::NoUnwind, pvoid, 5, &[pk0, pk0, c2, s0]);
        ps.op(pb, "storeOutput.f32", Attr::NoUnwind, pvoid, 5, &[pk0, pk0, c3, t3y]);
        ps.m.terminate(pb, Term::Ret);
        let ps_dxil = ps.finish();
        (ms_dxil, ps_dxil)
    }

    #[test]
    fn pins_barycentric_row_and_packs_remaining_interpolated_outputs() {
        for dyn_col in [false, true] {
            let (ms_dxil, ps_dxil) = build_bary_pair(dyn_col);
            assert!(pixel_uses_barycentrics(&ps_dxil));
            let before_unlocked = bary_pairs_unlocked();
            let (new_ms, new_ps, summary) =
                compact_bary_pair_dxil(&ms_dxil, &ps_dxil).expect("bary pair compaction succeeds");
            assert!(
                bary_pairs_unlocked() > before_unlocked,
                "dyn_col={dyn_col}: must unlock and compact bary pair"
            );
            assert!(
                summary.packed_row_bytes < summary.raw_row_bytes,
                "dyn_col={dyn_col}: dead row + float2+float2 packing must reduce row footprint"
            );
            let mc = Container::parse(&new_ms).expect("valid MS DXBC");
            let pc = Container::parse(&new_ps).expect("valid PS DXBC");
            let new_osg = parse_sig_with_psv_interp(&mc, FourCC::OSG1, false, 1).unwrap();
            let new_isg = parse_sig_with_psv_interp(&pc, FourCC::ISG1, true, 0).unwrap();

            // Dead TEXCOORD1 is pruned on both sides.
            assert!(
                !new_osg.iter().any(|e| e.name == "TEXCOORD" && e.index == 1),
                "dead TEXCOORD1 must be pruned from OSG1"
            );
            assert!(
                !new_isg.iter().any(|e| e.name == "TEXCOORD" && e.index == 1),
                "dead TEXCOORD1 must be pruned from ISG1"
            );

            // Pinned attributeAtVertex TEXCOORD0 MUST stay at exact original row 1, col 0, cols 2!
            let ms_t0 = new_osg
                .iter()
                .find(|e| e.name == "TEXCOORD" && e.index == 0)
                .expect("pinned TEXCOORD0 in OSG1");
            let ps_t0 = new_isg
                .iter()
                .find(|e| e.name == "TEXCOORD" && e.index == 0)
                .expect("pinned TEXCOORD0 in ISG1");
            assert_eq!((ms_t0.row, ms_t0.col, ms_t0.cols), (Some(1), 0, 2));
            assert_eq!((ps_t0.row, ps_t0.col, ps_t0.cols), (Some(1), 0, 2));
            assert_eq!(ps_t0.usage, 0, "pinned attributeAtVertex rw_mask must remain 0");

            // Surviving interpolated TEXCOORD2 + TEXCOORD3 must pack tightly into one shared row (row 2)!
            let ms_t2 = new_osg.iter().find(|e| e.name == "TEXCOORD" && e.index == 2).unwrap();
            let ms_t3 = new_osg.iter().find(|e| e.name == "TEXCOORD" && e.index == 3).unwrap();
            let ps_t2 = new_isg.iter().find(|e| e.name == "TEXCOORD" && e.index == 2).unwrap();
            let ps_t3 = new_isg.iter().find(|e| e.name == "TEXCOORD" && e.index == 3).unwrap();
            assert_eq!(ms_t2.row, Some(2));
            assert_eq!(ms_t3.row, Some(2));
            assert_eq!((ms_t2.row, ms_t2.col, ms_t2.cols), (ps_t2.row, ps_t2.col, ps_t2.cols));
            assert_eq!((ms_t3.row, ms_t3.col, ms_t3.cols), (ps_t3.row, ps_t3.col, ps_t3.cols));
            assert_ne!(ms_t2.col, ms_t3.col, "packed float2 outputs must occupy disjoint columns");
        }
    }

    #[test]
    fn mesh_link_compact_pair_routes_bary_pairs_through_bary_compact() {
        let (ms_dxil, ps_dxil) = build_bary_pair(true);
        let before_unlocked = bary_pairs_unlocked();
        let (new_ms, new_ps_opt, summary) =
            crate::emit::mesh_link::compact_pair_dxil(&ms_dxil, Some(&ps_dxil))
                .expect("mesh_link::compact_pair_dxil dispatches bary pair");
        let new_ps = new_ps_opt.expect("paired pixel output preserved");
        assert!(
            bary_pairs_unlocked() > before_unlocked,
            "mesh_link::compact_pair_dxil must route SV_Barycentrics pairs to compact_bary_pair_dxil"
        );
        assert!(summary.packed_row_bytes < summary.raw_row_bytes);
        let mc = Container::parse(&new_ms).expect("valid MS DXBC");
        let pc = Container::parse(&new_ps).expect("valid PS DXBC");
        let new_osg = parse_sig_with_psv_interp(&mc, FourCC::OSG1, false, 1).unwrap();
        let new_isg = parse_sig_with_psv_interp(&pc, FourCC::ISG1, true, 0).unwrap();
        let ms_t0 = new_osg.iter().find(|e| e.name == "TEXCOORD" && e.index == 0).unwrap();
        let ps_t0 = new_isg.iter().find(|e| e.name == "TEXCOORD" && e.index == 0).unwrap();
        assert_eq!((ms_t0.row, ms_t0.col, ms_t0.cols), (Some(1), 0, 2));
        assert_eq!((ps_t0.row, ps_t0.col, ps_t0.cols), (Some(1), 0, 2));
    }
}
