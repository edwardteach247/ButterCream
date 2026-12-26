//! Clean-room MS+PS inter-stage signature compaction (`NS3-5.1` Wave 2 Lane 3).
//!
//! Original first-principles implementation addressing the D3D12 mesh shader
//! `32 KiB` output budget (`MESH_OUTPUT_LIMIT`) and `8 KiB` occupancy target
//! (`MESH_OCCUPANCY_TARGET_BYTES`):
//!
//! 1. **Dead-element pruning:** drops generic `OSG1`/`PSG1` outputs that no live
//!    pixel `ISG1` input consumes (including `usage == 0` non-special-interp
//!    elements when linking against an unpruned or replaced pixel stage).
//! 2. **Dense row-hole compaction:** collapses sparse register gaps left after
//!    dead-element pruning into contiguous rows while preserving every `SV_*`
//!    system-value register untouched (and avoiding row collisions with them).
//! 3. **Same-qualifier sub-vec4 channel packing:** trims unread channel bits
//!    (`usage`) and packs surviving sub-vec4 generic elements sharing the exact
//!    `(domain, comp, interp)` qualifier tuple into 4-component rows using
//!    first-fit-decreasing bin packing. Never mixes vertex and primitive domains,
//!    component types (`f32`/`i32`/`u32`), interpolation modes, or `SV_*` values.
//!
//! Fail-closed: dynamic, malformed, colliding, or incompatible stage interfaces
//! return `Err` without modifying any row or channel.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::emit::container::{MESH_OUTPUT_LIMIT, SigElement, mesh_output_bytes};

/// Stage 0 counters tracking real compaction work performed during linking.
static PAIRS_ANALYZED: AtomicU64 = AtomicU64::new(0);
static PAIRS_COMPACTED_OVER_32K: AtomicU64 = AtomicU64::new(0);
static PAIRS_COMPACTED_ROWS: AtomicU64 = AtomicU64::new(0);
static PAIRS_COMPACTED_CHANNELS: AtomicU64 = AtomicU64::new(0);
static BYTES_SAVED_TOTAL: AtomicU64 = AtomicU64::new(0);

/// Snapshot of [`mesh_stage_compact`] Stage 0 activation counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CompactCounters {
    pub pairs_analyzed: u64,
    pub pairs_compacted_over_32k: u64,
    pub pairs_compacted_rows: u64,
    pub pairs_compacted_channels: u64,
    pub bytes_saved_total: u64,
}

/// Reads current Stage 0 compaction counters.
pub fn counters() -> CompactCounters {
    CompactCounters {
        pairs_analyzed: PAIRS_ANALYZED.load(Ordering::Relaxed),
        pairs_compacted_over_32k: PAIRS_COMPACTED_OVER_32K.load(Ordering::Relaxed),
        pairs_compacted_rows: PAIRS_COMPACTED_ROWS.load(Ordering::Relaxed),
        pairs_compacted_channels: PAIRS_COMPACTED_CHANNELS.load(Ordering::Relaxed),
        bytes_saved_total: BYTES_SAVED_TOTAL.load(Ordering::Relaxed),
    }
}

/// Records one link-time compaction pass into Stage 0 counters.
pub(crate) fn note_link_stats(raw_bytes: u64, pruned_bytes: u64, rows_moved: bool, chans_trimmed: bool) {
    PAIRS_ANALYZED.fetch_add(1, Ordering::Relaxed);
    if raw_bytes > MESH_OUTPUT_LIMIT && pruned_bytes <= MESH_OUTPUT_LIMIT {
        PAIRS_COMPACTED_OVER_32K.fetch_add(1, Ordering::Relaxed);
    }
    if rows_moved {
        PAIRS_COMPACTED_ROWS.fetch_add(1, Ordering::Relaxed);
    }
    if chans_trimmed {
        PAIRS_COMPACTED_CHANNELS.fetch_add(1, Ordering::Relaxed);
    }
    if raw_bytes > pruned_bytes {
        BYTES_SAVED_TOTAL.fetch_add(raw_bytes - pruned_bytes, Ordering::Relaxed);
    }
}

/// True when `name` uses the HLSL system-value semantic prefix (`SV_*`).
#[inline]
pub(crate) fn is_system_semantic(name: &str) -> bool {
    name.get(..3)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("SV_"))
}

/// True when an element is a generic interpolator (non-system, registered row).
#[inline]
pub(crate) fn is_generic(e: &SigElement) -> bool {
    e.kind == 0 && e.row.is_some() && !is_system_semantic(&e.name)
}

/// True when a pixel input actually needs its producing mesh output row.
///
/// Always keeps system values, dynamic/unknown elements, elements with non-zero
/// read usage masks, and special barycentric/attribute interpolation modes (`6 | 7`).
#[inline]
pub(crate) fn is_live_pixel_input(e: &SigElement) -> bool {
    !is_generic(e) || e.usage != 0 || matches!(e.interp, 6 | 7)
}

/// Packing compatibility key: only generic elements sharing domain, component
/// type, and interpolation mode may share a 4-component register row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct QualKey {
    primitive: bool,
    comp: u8,
    interp: u8,
}

/// New `(row, col, cols)` slot assigned to one surviving signature element.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SlotPlacement {
    pub row: u32,
    pub col: u8,
    pub cols: u8,
    /// Relative starting offset within the original element's column range
    /// (`0` when full element kept; `>0` if leading unread channels were trimmed).
    pub src_col_shift: u8,
}

/// Complete clean-room compaction plan for a paired `(OSG1, PSG1, PS ISG1)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PairCompactionPlan {
    pub keep_out: Vec<bool>,
    pub keep_prim: Vec<bool>,
    pub keep_in: Vec<bool>,
    pub out_slots: Vec<Option<SlotPlacement>>,
    pub prim_slots: Vec<Option<SlotPlacement>>,
    pub in_slots: Vec<Option<SlotPlacement>>,
    pub raw_bytes: u64,
    pub pruned_bytes: u64,
    pub packed_bytes: u64,
    pub raw_row_bytes: u64,
    pub packed_row_bytes: u64,
    pub rows_compacted: u32,
    pub channels_trimmed: u32,
    pub elements_packed: u32,
}

fn validate_sig_elem(e: &SigElement) -> Result<(), &'static str> {
    if e.cols == 0 || u16::from(e.col) + u16::from(e.cols) > 4 {
        return Err("signature element column range exceeds vec4");
    }
    if e.kind == 0 && !is_system_semantic(&e.name) && e.row.is_none() {
        return Err("dynamic or unregistered generic signature element");
    }
    Ok(())
}

/// Computes the padded row-footprint bytes (`max_row + 1` rows * 4 scalars * 4 B * align32(max)).
fn row_footprint_bytes(
    els: &[SigElement],
    slots: &[Option<SlotPlacement>],
    max_count: u32,
) -> u64 {
    let mut max_row: Option<u32> = None;
    for (e, slot) in els.iter().zip(slots) {
        let Some(p) = slot else { continue };
        let row = if is_generic(e) { Some(p.row) } else { e.row };
        if let Some(r) = row {
            max_row = Some(max_row.map_or(r, |m| m.max(r)));
        }
    }
    let rows = max_row.map_or(0u64, |r| u64::from(r) + 1);
    4 * rows * 4 * u64::from(max_count).next_multiple_of(32)
}

fn raw_row_bytes(osg: &[SigElement], psg: &[SigElement], max_v: u32, max_p: u32) -> u64 {
    let max_rows = |els: &[SigElement]| -> u64 {
        els.iter()
            .filter_map(|e| e.row)
            .map(|r| u64::from(r) + 1)
            .max()
            .unwrap_or(0)
    };
    4 * (max_rows(osg) * 4 * u64::from(max_v).next_multiple_of(32)
        + max_rows(psg) * 4 * u64::from(max_p).next_multiple_of(32))
}

/// Returns the contiguous trimmed `[rel_start, width]` slice inside an element
/// matching the pixel consumer's `usage` mask (never drops bits for `interp 6|7`
/// or `usage == 0`).
fn trimmed_span(orig_cols: u8, ps_usage: u8, interp: u8) -> (u8, u8) {
    if matches!(interp, 6 | 7) || ps_usage == 0 {
        return (0, orig_cols);
    }
    let live = ps_usage & ((1u8 << orig_cols) - 1);
    if live == 0 {
        return (0, orig_cols);
    }
    let first = live.trailing_zeros() as u8;
    let last = 7u8 - live.leading_zeros() as u8;
    (first, last - first + 1)
}

/// Allocates the next register row index that is not reserved by any `SV_*`
/// system value in the same domain.
fn next_free_row(cursor: &mut u32, reserved: &BTreeSet<u32>) -> u32 {
    while reserved.contains(cursor) {
        *cursor += 1;
    }
    let r = *cursor;
    *cursor += 1;
    r
}

/// Computes a clean-room paired `(MS OSG1, MS PSG1, PS ISG1)` compaction plan.
///
/// Leaves all `SV_*` system values at their original `(row, col, cols)`.
/// Packs surviving generic elements sharing `(domain, comp, interp)` tightly
/// into 4-component register rows using first-fit-decreasing bin packing.
pub(crate) fn plan_pair_compaction(
    osg: &[SigElement],
    psg: &[SigElement],
    ps_isg: &[SigElement],
    max_vertices: u32,
    max_primitives: u32,
) -> Result<PairCompactionPlan, &'static str> {
    for e in osg.iter().chain(psg).chain(ps_isg) {
        validate_sig_elem(e)?;
    }

    let raw_bytes = mesh_output_bytes(osg, psg, max_vertices, max_primitives);
    let raw_rbytes = raw_row_bytes(osg, psg, max_vertices, max_primitives);

    let mut keep_out: Vec<bool> = osg.iter().map(|e| !is_generic(e)).collect();
    let mut keep_prim: Vec<bool> = psg.iter().map(|e| !is_generic(e)).collect();
    let mut keep_in: Vec<bool> = ps_isg.iter().map(|e| !is_generic(e)).collect();
    let mut out_slots: Vec<Option<SlotPlacement>> = osg
        .iter()
        .map(|e| {
            (!is_generic(e)).then(|| SlotPlacement {
                row: e.row.unwrap_or(0),
                col: e.col,
                cols: e.cols,
                src_col_shift: 0,
            })
        })
        .collect();
    let mut prim_slots: Vec<Option<SlotPlacement>> = psg
        .iter()
        .map(|e| {
            (!is_generic(e)).then(|| SlotPlacement {
                row: e.row.unwrap_or(0),
                col: e.col,
                cols: e.cols,
                src_col_shift: 0,
            })
        })
        .collect();
    let mut in_slots: Vec<Option<SlotPlacement>> = ps_isg
        .iter()
        .map(|e| {
            (!is_generic(e)).then(|| SlotPlacement {
                row: e.row.unwrap_or(0),
                col: e.col,
                cols: e.cols,
                src_col_shift: 0,
            })
        })
        .collect();

    // Reserve every row occupied by a non-generic (system-value) element so
    // packed generics never collide with SV_Position / SV_ClipDistance / etc.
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
    let reserved_p: BTreeSet<u32> = psg
        .iter()
        .filter(|e| !is_generic(e))
        .filter_map(|e| e.row)
        .collect();

    #[derive(Clone, Copy)]
    struct Item {
        qual: QualKey,
        prod_idx: usize,
        in_idx: usize,
        orig_row: u32,
        orig_col: u8,
        orig_cols: u8,
        shift: u8,
        width: u8,
    }

    let mut items = Vec::new();
    let mut channels_trimmed = 0u32;

    for (in_idx, input) in ps_isg.iter().enumerate() {
        if !is_generic(input) || !is_live_pixel_input(input) {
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

        let (shift, width) = trimmed_span(output.cols, input.usage, input.interp);
        channels_trimmed += u32::from(output.cols - width);
        items.push(Item {
            qual: QualKey {
                primitive,
                comp: output.comp,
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
    let pruned_bytes = mesh_output_bytes(&pruned_out, &pruned_prim, max_vertices, max_primitives);

    // Group surviving items by qualifier tuple and pack each group FFD into 4-wide rows.
    let mut groups: BTreeMap<QualKey, Vec<Item>> = BTreeMap::new();
    for item in items {
        groups.entry(item.qual).or_default().push(item);
    }

    let mut next_v = 0u32;
    let mut next_p = 0u32;
    let mut rows_compacted = 0u32;
    let mut elements_packed = 0u32;

    for (qual, mut group) in groups {
        // Largest width first for tightest packing; break ties deterministically by original location.
        group.sort_by_key(|it| (std::cmp::Reverse(it.width), it.orig_row, it.orig_col, it.in_idx));
        let mut bins: Vec<(u32, u8)> = Vec::new(); // (row, used_cols)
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

    let packed_v_scalars: u64 = out_slots
        .iter()
        .flatten()
        .map(|s| u64::from(s.cols))
        .sum();
    let packed_p_scalars: u64 = prim_slots
        .iter()
        .flatten()
        .map(|s| u64::from(s.cols))
        .sum();
    let packed_bytes = 4 * (packed_v_scalars * u64::from(max_vertices).next_multiple_of(32)
        + packed_p_scalars * u64::from(max_primitives).next_multiple_of(32));
    let packed_rbytes = row_footprint_bytes(osg, &out_slots, max_vertices)
        + row_footprint_bytes(psg, &prim_slots, max_primitives);

    Ok(PairCompactionPlan {
        keep_out,
        keep_prim,
        keep_in,
        out_slots,
        prim_slots,
        in_slots,
        raw_bytes,
        pruned_bytes,
        packed_bytes,
        raw_row_bytes: raw_rbytes,
        packed_row_bytes: packed_rbytes,
        rows_compacted,
        channels_trimmed,
        elements_packed,
    })
}

/// Public summary returned by [`summarize_pair_dxil`] for offline verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PairCompactionSummary {
    pub raw_bytes: u64,
    pub pruned_bytes: u64,
    pub packed_bytes: u64,
    pub raw_row_bytes: u64,
    pub packed_row_bytes: u64,
    pub rows_compacted: u32,
    pub channels_trimmed: u32,
    pub elements_packed: u32,
}

/// Applies a [`PairCompactionPlan`] to paired `(OSG1, PSG1, PS ISG1)` signature slices,
/// emitting compacted, non-overlapping element lists while keeping system values intact.
pub(crate) fn apply_signature_plan(
    osg: &[SigElement],
    psg: &[SigElement],
    ps_isg: &[SigElement],
    plan: &PairCompactionPlan,
) -> (Vec<SigElement>, Vec<SigElement>, Vec<SigElement>) {
    let rewrite = |els: &[SigElement], slots: &[Option<SlotPlacement>]| -> Vec<SigElement> {
        els.iter()
            .zip(slots)
            .filter_map(|(e, slot)| {
                let s = (*slot)?;
                let mut out = e.clone();
                if is_generic(&out) {
                    out.row = Some(s.row);
                    out.col = s.col;
                    out.cols = s.cols;
                    if s.src_col_shift > 0 || s.cols < e.cols {
                        out.usage = (out.usage >> s.src_col_shift) & ((1u8 << s.cols) - 1);
                    }
                }
                Some(out)
            })
            .collect()
    };
    (
        rewrite(osg, &plan.out_slots),
        rewrite(psg, &plan.prim_slots),
        rewrite(ps_isg, &plan.in_slots),
    )
}

/// Parses a D3D12 `ISG1`/`OSG1`/`PSG1` signature part preserving real `rw_mask`
/// (`usage` relative to `col`), unlike `emit::signature` which hardcodes `usage: 0`.
pub(crate) fn parse_sig_with_usage(
    part: &[u8],
    is_input: bool,
) -> Result<Vec<SigElement>, crate::ShaderError> {
    use crate::dxbc::u32_at;
    let count = u32_at(part, 0)? as usize;
    let base = u32_at(part, 4)? as usize;
    if base < 8 || base > part.len() || count > (part.len() - base) / 32 {
        return Err(crate::ShaderError::Malformed("invalid stage signature extent"));
    }
    let mut els = super::super::signature(part)?;
    for (i, e) in els.iter_mut().enumerate() {
        let at = base + 32 * i;
        let rw = *part
            .get(at + 25)
            .ok_or(crate::ShaderError::Malformed("truncated signature rw_mask"))?;
        let mask = ((1u8 << e.cols) - 1) << e.col;
        let raw_used = if is_input { rw & mask } else { (!rw) & mask };
        e.usage = raw_used >> e.col;
    }
    Ok(els)
}

/// Analyzes a DXBC/DXIL mesh container paired with an optional pixel container
/// and reports exact dead-output, row-hole, and same-qualifier channel packing savings.
pub fn summarize_pair_dxil(
    mesh_bytes: &[u8],
    pixel_bytes: Option<&[u8]>,
) -> Result<PairCompactionSummary, crate::ShaderError> {
    use crate::dxbc::{Container, FourCC, u16_at, u32_at};
    let mc = Container::parse(mesh_bytes)?;
    let psv = mc
        .part(FourCC::PSV0)
        .ok_or(crate::ShaderError::Malformed("missing mesh PSV"))?
        .data;
    if u32_at(psv, 0)? < 36 || psv.get(28) != Some(&13) {
        return Err(crate::ShaderError::Malformed("expected mesh PSV"));
    }
    let max_v = u32::from(u16_at(psv, 16)?);
    let max_p = u32::from(u16_at(psv, 18)?);
    let osg_data = mc
        .part(FourCC::OSG1)
        .ok_or(crate::ShaderError::Malformed("missing mesh OSG1"))?
        .data;
    let osg = parse_sig_with_usage(osg_data, false)?;
    let psg = match mc.part(FourCC::PSG1) {
        Some(p) => parse_sig_with_usage(p.data, false)?,
        None => Vec::new(),
    };
    let ps_isg = match pixel_bytes {
        None => Vec::new(),
        Some(pb) => {
            let pc = Container::parse(pb)?;
            match pc.part(FourCC::ISG1) {
                Some(p) => parse_sig_with_usage(p.data, true)?,
                None => Vec::new(),
            }
        }
    };
    let plan = plan_pair_compaction(&osg, &psg, &ps_isg, max_v, max_p)
        .map_err(|what| crate::ShaderError::Unsupported { offset: 0, what })?;
    let (_out, _prim, _inp) = apply_signature_plan(&osg, &psg, &ps_isg, &plan);
    Ok(PairCompactionSummary {
        raw_bytes: plan.raw_bytes,
        pruned_bytes: plan.pruned_bytes,
        packed_bytes: plan.packed_bytes,
        raw_row_bytes: plan.raw_row_bytes,
        packed_row_bytes: plan.packed_row_bytes,
        rows_compacted: plan.rows_compacted,
        channels_trimmed: plan.channels_trimmed,
        elements_packed: plan.elements_packed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn elem(name: &str, index: u32, kind: u8, comp: u8, interp: u8, row: u32, col: u8, cols: u8, usage: u8) -> SigElement {
        SigElement {
            name: name.into(),
            index,
            kind,
            comp,
            interp,
            row: Some(row),
            col,
            cols,
            usage,
            half: false,
        }
    }

    #[test]
    fn compacts_dead_rows_holes_and_same_qualifier_sub_vec4_without_mixing() {
        let sv_pos = elem("SV_Position", 0, 3, 9, 0, 1, 0, 4, 15);
        let dead = elem("TEXCOORD", 9, 0, 9, 2, 2, 0, 4, 15);
        let a_xy = elem("TEXCOORD", 0, 0, 9, 2, 4, 0, 4, 0b0011); // trim to xy (2)
        let b_w = elem("TEXCOORD", 1, 0, 9, 2, 7, 0, 4, 0b1000);  // trim to w (1), shift=3
        let c_u32 = elem("COLOR", 0, 0, 5, 1, 9, 0, 1, 0b0001);   // different (comp, interp) -> own row!
        let p_cull = elem("SV_CullPrimitive", 0, 30, 1, 0, 0, 0, 1, 1);
        let p_dead = elem("PRIMATTR", 1, 0, 5, 1, 1, 0, 4, 15);
        let p_live = elem("PRIMATTR", 0, 0, 5, 1, 5, 0, 2, 0b0001);

        let osg = vec![sv_pos.clone(), dead.clone(), a_xy.clone(), b_w.clone(), c_u32.clone()];
        let psg = vec![p_cull.clone(), p_dead, p_live.clone()];
        let ps_isg = vec![
            sv_pos.clone(),
            SigElement { usage: 0, ..dead },
            a_xy.clone(),
            b_w.clone(),
            c_u32.clone(),
            p_live.clone(),
        ];

        let plan = plan_pair_compaction(&osg, &psg, &ps_isg, 128, 128).unwrap();
        assert_eq!(plan.keep_out, [true, false, true, true, true]);
        assert_eq!(plan.keep_prim, [true, false, true]);
        assert_eq!(plan.channels_trimmed, 2 + 3 + 1);
        assert!(plan.packed_bytes < plan.pruned_bytes);
        assert!(plan.pruned_bytes < plan.raw_bytes);
        assert!(plan.packed_row_bytes < plan.raw_row_bytes);
        assert_eq!(plan.elements_packed, 1, "a_xy and b_w pack into the same f32 linear row");

        let (out, prim, inp) = apply_signature_plan(&osg, &psg, &ps_isg, &plan);
        assert_eq!(out[0].row, Some(1), "SV_Position must keep row 1");
        let o_a = out.iter().find(|e| e.name == "TEXCOORD" && e.index == 0).unwrap();
        let o_b = out.iter().find(|e| e.name == "TEXCOORD" && e.index == 1).unwrap();
        let o_c = out.iter().find(|e| e.name == "COLOR" && e.index == 0).unwrap();
        assert_eq!(o_a.row, o_b.row, "same-qualifier f32 linear elements must share row");
        assert_ne!(o_a.row, Some(1), "must never collide with SV_Position row 1");
        assert_ne!(o_c.row, o_a.row, "u32 flat must never share row with f32 linear");
        assert_eq!((o_a.col, o_a.cols), (0, 2));
        assert_eq!((o_b.col, o_b.cols), (2, 1));
        assert_eq!(inp.len(), 5, "dead usage==0 PS input dropped");
        assert_eq!(prim[0].name, "SV_CullPrimitive");
        assert_eq!(prim[1].cols, 1);
    }

    #[test]
    fn fails_closed_on_dynamic_or_mismatched_signatures() {
        let mut dyn_e = elem("TEXCOORD", 0, 0, 9, 2, 0, 0, 4, 15);
        dyn_e.row = None;
        assert!(plan_pair_compaction(&[dyn_e], &[], &[], 64, 64).is_err());

        let o = elem("TEXCOORD", 0, 0, 9, 2, 0, 0, 4, 15);
        let bad = SigElement { comp: 5, ..o.clone() };
        assert!(plan_pair_compaction(&[o], &[], &[bad], 64, 64).is_err());
    }
}
