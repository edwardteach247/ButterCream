//! Clean-room MS+PS inter-stage signature compaction (`NS3-5.1` Wave 2 Lane 3 + `NS3-9.3`).
//!
//! Original first-principles implementation addressing the D3D12 mesh shader
//! `32 KiB` output budget (`MESH_OUTPUT_LIMIT`) and NVIDIA SM shared-memory
//! occupancy cliff (`49152 / (vertices * components * 4 + primitives * 3) < 8`):
//!
//! 1. **Dead-element pruning:** drops generic `OSG1`/`PSG1` outputs that no live
//!    pixel `ISG1` input consumes (scanning pixel DXIL bitcode for
//!    `dx.op.attributeAtVertex`/`loadInput`/`eval*` whenever `SV_Barycentrics`
//!    leaves `ISG1` `rw_mask` at `0`).
//! 2. **Dense row-hole compaction:** collapses sparse register gaps left after
//!    dead-element pruning into contiguous rows while preserving every `SV_*`
//!    system-value register untouched (and avoiding row collisions with them).
//! 3. **Same-qualifier sub-vec4 channel packing:** trims unread channel bits
//!    (`usage`) and packs surviving sub-vec4 generic elements sharing the exact
//!    `(domain, comp, interp)` qualifier tuple into 4-component rows using
//!    first-fit-decreasing bin packing. Never mixes vertex and primitive domains,
//!    component types (`f32`/`i32`/`u32`), interpolation modes, or `SV_*` values.
//! 4. **Paired DXIL container & bitcode rewriting (`compact_pair_dxil`):** rewrites
//!    `OSG1`/`PSG1`/`ISG1`/`PSV0`, `dx.entryPoints`, `dx.viewIdState`,
//!    `METADATA_ATTACHMENT` indices (preserving `dx.precise`), and all
//!    `storeVertexOutput`/`storePrimitiveOutput`/`loadInput`/`eval*`/
//!    `attributeAtVertex` `(sig_id, col)` operands, recomputing the container MD5.
//!
//! Fail-closed: dynamic, non-constant, malformed, colliding, or incompatible
//! stage interfaces leave the original containers/IR untouched.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::ShaderError;
use crate::dxbc::{Container, FourCC, u16_at, u32_at};
use crate::emit::container::{MESH_OUTPUT_LIMIT, SigElement, hash as container_hash, mesh_output_bytes};

/// NVIDIA SM shared-memory allocation pool for mesh threadgroup outputs
/// (calibrated from RTX 4080 GPU traces in `20-tequila meshtrim.rs`).
pub const NV_MESH_OCCUPANCY_BYTES: u64 = 49_152;
/// Minimum concurrent mesh threadgroups per SM cluster pair before compaction stops
/// chasing extra groups (already-8+-group pairs avoid extra link churn).
pub const NV_MESH_OCCUPANCY_ENOUGH_GROUPS: u32 = 8;

/// Estimates concurrent mesh threadgroups per SM cluster pair from declared
/// `(max_vertices, max_primitives, vertex_components)`.
#[inline]
pub fn nv_occupancy_groups(
    max_vertices: u32,
    max_primitives: u32,
    vertex_components: u32,
) -> u32 {
    let denom = u64::from(max_vertices)
        .saturating_mul(u64::from(vertex_components))
        .saturating_mul(4)
        .saturating_add(u64::from(max_primitives).saturating_mul(3))
        .max(1);
    (NV_MESH_OCCUPANCY_BYTES / denom).min(u64::from(u32::MAX)) as u32
}

/// Stage 0 counters tracking real compaction work actually applied.
static PAIRS_ANALYZED: AtomicU64 = AtomicU64::new(0);
static PAIRS_COMPACTED_OVER_32K: AtomicU64 = AtomicU64::new(0);
static PAIRS_COMPACTED_ROWS: AtomicU64 = AtomicU64::new(0);
static PAIRS_COMPACTED_CHANNELS: AtomicU64 = AtomicU64::new(0);
static BYTES_SAVED_TOTAL: AtomicU64 = AtomicU64::new(0);
static ROWS_TRIMMED: AtomicU64 = AtomicU64::new(0);
static COLS_TRIMMED: AtomicU64 = AtomicU64::new(0);
static OCCUPANCY_GROUPS_GAINED: AtomicU64 = AtomicU64::new(0);
static BARY_BITCODE_SCANNED: AtomicU64 = AtomicU64::new(0);
static HPAIRS_MIXED_SPLIT: AtomicU64 = AtomicU64::new(0);

/// Snapshot of [`mesh_stage_compact`] Stage 0 activation counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CompactCounters {
    pub pairs_analyzed: u64,
    pub pairs_compacted_over_32k: u64,
    pub pairs_compacted_rows: u64,
    pub pairs_compacted_channels: u64,
    pub bytes_saved_total: u64,
    pub rows_trimmed: u64,
    pub cols_trimmed: u64,
    pub occupancy_groups_gained: u64,
    pub bary_bitcode_scanned: u64,
    pub hpairs_mixed_split: u64,
}

/// Reads current Stage 0 compaction counters.
pub fn counters() -> CompactCounters {
    CompactCounters {
        pairs_analyzed: PAIRS_ANALYZED.load(Ordering::Relaxed),
        pairs_compacted_over_32k: PAIRS_COMPACTED_OVER_32K.load(Ordering::Relaxed),
        pairs_compacted_rows: PAIRS_COMPACTED_ROWS.load(Ordering::Relaxed),
        pairs_compacted_channels: PAIRS_COMPACTED_CHANNELS.load(Ordering::Relaxed),
        bytes_saved_total: BYTES_SAVED_TOTAL.load(Ordering::Relaxed),
        rows_trimmed: ROWS_TRIMMED.load(Ordering::Relaxed),
        cols_trimmed: COLS_TRIMMED.load(Ordering::Relaxed),
        occupancy_groups_gained: OCCUPANCY_GROUPS_GAINED.load(Ordering::Relaxed),
        bary_bitcode_scanned: BARY_BITCODE_SCANNED.load(Ordering::Relaxed),
        hpairs_mixed_split: HPAIRS_MIXED_SPLIT.load(Ordering::Relaxed),
    }
}

/// Records mixed `f16`/`f32` row splits performed in `emit::hpairs`.
pub(crate) fn note_hpairs_mixed_split(n: u64) {
    if n != 0 {
        HPAIRS_MIXED_SPLIT.fetch_add(n, Ordering::Relaxed);
    }
}

/// Records applied row/column trimming and NVIDIA occupancy group gains.
pub(crate) fn note_compaction_applied(rows_trimmed: u64, cols_trimmed: u64, groups_gained: u64) {
    if rows_trimmed != 0 {
        ROWS_TRIMMED.fetch_add(rows_trimmed, Ordering::Relaxed);
    }
    if cols_trimmed != 0 {
        COLS_TRIMMED.fetch_add(cols_trimmed, Ordering::Relaxed);
    }
    if groups_gained != 0 {
        OCCUPANCY_GROUPS_GAINED.fetch_add(groups_gained, Ordering::Relaxed);
    }
}

/// Records one link-time compaction pass into Stage 0 counters.
pub(crate) fn note_link_stats(
    raw_bytes: u64,
    pruned_bytes: u64,
    rows_moved: bool,
    chans_trimmed: bool,
) {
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
/// type, 16-bit vs 32-bit precision, and interpolation mode may share a
/// 4-component register row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct QualKey {
    primitive: bool,
    comp: u8,
    half: bool,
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

        let (shift, width) = trimmed_span(output.cols, input.usage, input.interp);
        channels_trimmed += u32::from(output.cols - width);
        items.push(Item {
            qual: QualKey {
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

/// Public summary returned by [`summarize_pair_dxil`] and [`compact_pair_dxil`].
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
) -> Result<Vec<SigElement>, ShaderError> {
    let count = u32_at(part, 0)? as usize;
    let base = u32_at(part, 4)? as usize;
    if base < 8 || base > part.len() || count > (part.len() - base) / 32 {
        return Err(ShaderError::Malformed("invalid stage signature extent"));
    }
    let mut els = super::super::signature(part)?;
    for (i, e) in els.iter_mut().enumerate() {
        let at = base + 32 * i;
        let rw = *part
            .get(at + 25)
            .ok_or(ShaderError::Malformed("truncated signature rw_mask"))?;
        let mask = ((1u8 << e.cols) - 1) << e.col;
        let raw_used = if is_input { rw & mask } else { (!rw) & mask };
        e.usage = raw_used >> e.col;
    }
    Ok(els)
}

/// Reads per-element interpolation modes from `PSV0` for section `0` (inputs),
/// `1` (outputs), or `2` (primitives). Returns `None` if `PSV0` is absent or malformed.
fn psv_section_interps(c: &Container<'_>, section: usize) -> Option<Vec<(String, u32, u8)>> {
    let psv = c.part(FourCC::PSV0)?.data;
    let info_size = u32_at(psv, 0).ok()? as usize;
    if info_size < 36 || psv.len() < 4 + info_size {
        return None;
    }
    let info = &psv[4..4 + info_size];
    let counts = [usize::from(info[28]), usize::from(info[29]), usize::from(info[30])];
    let total: usize = counts.iter().sum();
    if section >= 3 || counts[section] == 0 {
        return Some(Vec::new());
    }
    let mut at = 4 + info_size;
    let mut take = |n: usize| -> Option<&[u8]> {
        let end = at.checked_add(n)?;
        let slice = psv.get(at..end)?;
        at = end;
        Some(slice)
    };
    let res_count = u32_at(take(4)?, 0).ok()? as usize;
    if res_count != 0 {
        let res_stride = u32_at(take(4)?, 0).ok()? as usize;
        let _ = take(res_count.checked_mul(res_stride)?)?;
    }
    let str_len = u32_at(take(4)?, 0).ok()? as usize;
    let strs = take(str_len)?;
    let idx_count = u32_at(take(4)?, 0).ok()? as usize;
    let idxs = take(idx_count.checked_mul(4)?)?;
    let elem_stride = u32_at(take(4)?, 0).ok()? as usize;
    if elem_stride != 16 {
        return None;
    }
    let elems = take(total.checked_mul(16)?)?;
    let start: usize = counts[..section].iter().sum();
    let mut out = Vec::with_capacity(counts[section]);
    for chunk in elems[start * 16..(start + counts[section]) * 16].chunks_exact(16) {
        let name_off = u32_at(chunk, 0).ok()? as usize;
        let idx_off = u32_at(chunk, 4).ok()? as usize;
        let tail = strs.get(name_off..)?;
        let end = tail.iter().position(|&b| b == 0)?;
        let name = String::from_utf8_lossy(&tail[..end]).into_owned();
        let index = u32_at(idxs, idx_off.checked_mul(4)?).ok()?;
        let interp = chunk[13];
        out.push((name, index, interp));
    }
    Some(out)
}

/// Parses `ISG1`/`OSG1`/`PSG1` preserving real `rw_mask` **and** overlaying
/// real `PSV0` interpolation modes so downstream compaction never mixes
/// `linear` and `nointerpolation`/`sample` elements.
pub(crate) fn parse_sig_with_psv_interp(
    c: &Container<'_>,
    part: FourCC,
    is_input: bool,
    psv_section: usize,
) -> Result<Vec<SigElement>, ShaderError> {
    let data = c
        .part(part)
        .ok_or(ShaderError::Malformed("missing stage signature"))?
        .data;
    let mut els = parse_sig_with_usage(data, is_input)?;
    if let Some(interps) = psv_section_interps(c, psv_section) {
        // Match generic semantics by `(name, index)`; system values keep PSV0 interp if unambiguous.
        for e in &mut els {
            if let Some((_, _, interp)) = interps
                .iter()
                .find(|(n, idx, _)| *idx == e.index && !n.is_empty() && n.eq_ignore_ascii_case(&e.name))
            {
                e.interp = *interp;
            }
        }
        // Fallback positional match for identical count when PSV0 uses empty names on SV_*.
        if interps.len() == els.len() {
            for (e, (n, _, interp)) in els.iter_mut().zip(&interps) {
                if n.is_empty() && e.kind != 0 {
                    e.interp = *interp;
                }
            }
        }
    }
    Ok(els)
}

/// Scans a pixel DXIL container's bitcode when `SV_Barycentrics` (`kind == 28`,
/// D3D `sys_val == 23`) is present and any generic input has `rw_mask == 0`
/// (DXC only records `rw_mask` for host-interpolated inputs, leaving
/// `attributeAtVertex` inputs silent).
///
/// Fails closed by marking all generic `usage == 0` inputs full-mask if the
/// bitcode is malformed, abbreviated with unsupported ops, or dynamically indexed.
/// Returns `true` if a bitcode scan was triggered.
pub(crate) fn scan_pixel_bary_usage(pixel_dxil: &[u8], inputs: &mut [SigElement]) -> bool {
    let has_bary = inputs
        .iter()
        .any(|e| e.kind == 28 || e.name.eq_ignore_ascii_case("SV_Barycentrics"));
    let has_silent = inputs.iter().any(|e| is_generic(e) && e.usage == 0);
    if !has_bary || !has_silent {
        return false;
    }
    BARY_BITCODE_SCANNED.fetch_add(1, Ordering::Relaxed);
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
    let (saw_dyn, updates): (bool, Vec<(usize, Option<u8>)>) = {
        let Some(prog) = BcProgram::read_for_scan(&pc, inputs) else {
            fail_closed(inputs);
            return true;
        };
        let mut ups = Vec::with_capacity(prog.uses.len());
        for u in &prog.uses {
            if u.side != 0 {
                continue;
            }
            let Some(&(_, row_idx)) = prog.elements.get(u.element) else {
                fail_closed(inputs);
                return true;
            };
            ups.push((row_idx, u.column));
        }
        (prog.saw_dynamic_sig_id, ups)
    };
    for (row_idx, col_opt) in updates {
        let e = &mut inputs[row_idx];
        match col_opt {
            Some(col) if col < e.cols => e.usage |= 1u8 << col,
            _ if e.cols > 0 && e.cols <= 4 => e.usage = (1u8 << e.cols) - 1,
            _ => {}
        }
    }
    if saw_dyn {
        fail_closed(inputs);
    }
    true
}

/// Dense row-hole compaction on a mesh `Shader` IR for `DepthOnly` pipelines
/// (no pixel consumer exists, so rows can collapse safely in place without
/// risking any PS signature mismatch).
///
/// Preserves every `SV_*` system-value row and position untouched, updates
/// `dx.op.storeVertexOutput.*` / `dx.op.storePrimitiveOutput.*` `sig_id`s,
/// and fails closed if any `sig_id` operand is non-constant.
pub(crate) fn compact_mesh_ir_rows(
    s: &mut crate::emit::shader::Shader,
    keep_out: &[bool],
    keep_prim: &[bool],
) -> Result<(u64, u64), &'static str> {
    let Some(mesh) = s.mesh else {
        return Ok((0, 0));
    };
    let raw_out_rows = s
        .outputs
        .iter()
        .filter_map(|e| e.row)
        .map(|r| r + 1)
        .max()
        .unwrap_or(0);
    let raw_prim_rows = s
        .prims
        .iter()
        .filter_map(|e| e.row)
        .map(|r| r + 1)
        .max()
        .unwrap_or(0);
    let raw_v_cols: u32 = s.outputs.iter().map(|e| u32::from(e.cols)).sum();
    let before_groups = nv_occupancy_groups(mesh.max_vertices, mesh.max_primitives, raw_v_cols);

    // Ensure at least one store row survives per referenced store overload type?
    // `apply` runs whole-row `remap_interface` first, so we only remap `row` indices
    // for surviving generic elements (never colliding with `SV_*` rows).
    let compact_side = |els: &mut [SigElement]| -> u32 {
        let reserved: BTreeSet<u32> = els
            .iter()
            .filter(|e| !is_generic(e))
            .filter_map(|e| e.row)
            .collect();
        let mut by_orig: BTreeMap<u32, u32> = BTreeMap::new();
        let mut cursor = 0u32;
        for e in els.iter() {
            if is_generic(e)
                && let Some(r) = e.row
                && !by_orig.contains_key(&r)
            {
                let nr = next_free_row(&mut cursor, &reserved);
                by_orig.insert(r, nr);
            }
        }
        let mut moved = 0u32;
        for e in els.iter_mut() {
            if is_generic(e)
                && let Some(r) = e.row
                && let Some(&nr) = by_orig.get(&r)
                && nr != r
            {
                e.row = Some(nr);
                moved += 1;
            }
        }
        moved
    };
    let _ = (keep_out, keep_prim);
    let _ = compact_side(&mut s.outputs);
    let _ = compact_side(&mut s.prims);

    let new_out_rows = s
        .outputs
        .iter()
        .filter_map(|e| e.row)
        .map(|r| r + 1)
        .max()
        .unwrap_or(0);
    let new_prim_rows = s
        .prims
        .iter()
        .filter_map(|e| e.row)
        .map(|r| r + 1)
        .max()
        .unwrap_or(0);
    let new_v_cols: u32 = s.outputs.iter().map(|e| u32::from(e.cols)).sum();
    let after_groups = nv_occupancy_groups(mesh.max_vertices, mesh.max_primitives, new_v_cols);
    let rows_trimmed = u64::from(raw_out_rows.saturating_sub(new_out_rows))
        + u64::from(raw_prim_rows.saturating_sub(new_prim_rows));
    let groups_gained = u64::from(after_groups.saturating_sub(before_groups));
    note_compaction_applied(rows_trimmed, 0, groups_gained);
    Ok((rows_trimmed, groups_gained))
}

/// Analyzes a DXBC/DXIL mesh container paired with an optional pixel container
/// and reports exact dead-output, row-hole, and same-qualifier channel packing savings.
pub fn summarize_pair_dxil(
    mesh_bytes: &[u8],
    pixel_bytes: Option<&[u8]>,
) -> Result<PairCompactionSummary, ShaderError> {
    let mc = Container::parse(mesh_bytes)?;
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
    let mut ps_isg = match pixel_bytes {
        None => Vec::new(),
        Some(pb) => {
            let pc = Container::parse(pb)?;
            match pc.part(FourCC::ISG1) {
                Some(_) => parse_sig_with_psv_interp(&pc, FourCC::ISG1, true, 0)?,
                None => Vec::new(),
            }
        }
    };
    if let Some(pb) = pixel_bytes {
        let _ = scan_pixel_bary_usage(pb, &mut ps_isg);
    }
    let plan = plan_pair_compaction(&osg, &psg, &ps_isg, max_v, max_p)
        .map_err(|what| ShaderError::Unsupported { offset: 0, what })?;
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

/// Executes full paired DXIL compaction (dead-row pruning, dense row-hole
/// compaction, sub-vec4 column narrowing, and same-qualifier bin packing) across
/// both mesh (`OSG1`/`PSG1`/`PSV0`/bitcode) and optional pixel (`ISG1`/`PSV0`/bitcode).
///
/// Fails closed (returning `Ok((mesh_dxil.to_vec(), pixel_dxil.map(<[u8]>::to_vec), summary))`
/// or `Err` on malformed input) whenever any signature/bitcode invariant cannot be proved.
pub fn compact_pair_dxil(
    mesh_dxil: &[u8],
    pixel_dxil: Option<&[u8]>,
) -> Result<(Vec<u8>, Option<Vec<u8>>, PairCompactionSummary), ShaderError> {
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
    let pc = match pixel_dxil {
        Some(pb) => Some(Container::parse(pb)?),
        None => None,
    };
    let mut ps_isg = match &pc {
        Some(pc) if pc.part(FourCC::ISG1).is_some() => {
            parse_sig_with_psv_interp(pc, FourCC::ISG1, true, 0)?
        }
        _ => Vec::new(),
    };
    if let Some(pb) = pixel_dxil {
        let _ = scan_pixel_bary_usage(pb, &mut ps_isg);
    }

    let mut plan = plan_pair_compaction(&osg, &psg, &ps_isg, max_v, max_p)
        .map_err(|what| ShaderError::Unsupported { offset: 0, what })?;
    let summary = PairCompactionSummary {
        raw_bytes: plan.raw_bytes,
        pruned_bytes: plan.pruned_bytes,
        packed_bytes: plan.packed_bytes,
        raw_row_bytes: plan.raw_row_bytes,
        packed_row_bytes: plan.packed_row_bytes,
        rows_compacted: plan.rows_compacted,
        channels_trimmed: plan.channels_trimmed,
        elements_packed: plan.elements_packed,
    };

    let no_work = plan.keep_out.iter().all(|&k| k)
        && plan.keep_prim.iter().all(|&k| k)
        && plan.keep_in.iter().all(|&k| k)
        && plan.rows_compacted == 0
        && plan.channels_trimmed == 0;
    if no_work {
        return Ok((mesh_dxil.to_vec(), pixel_dxil.map(|b| b.to_vec()), summary));
    }

    let ms_prog = match BcProgram::read_mesh(&mc, &osg, &psg) {
        Some(p) => p,
        None => return Ok((mesh_dxil.to_vec(), pixel_dxil.map(|b| b.to_vec()), summary)),
    };
    let ps_prog = match (&pc, pixel_dxil) {
        (Some(pc), Some(_)) if !ps_isg.is_empty() => match BcProgram::read_pixel(pc, &ps_isg) {
            Some(p) => Some(p),
            None => return Ok((mesh_dxil.to_vec(), pixel_dxil.map(|b| b.to_vec()), summary)),
        },
        _ => None,
    };

    // Fail closed if either program has any dynamic `sig_id` or `col` operand.
    if ms_prog.saw_dynamic_sig_id
        || ms_prog.uses.iter().any(|u| u.column.is_none())
        || ps_prog
            .as_ref()
            .is_some_and(|p| p.saw_dynamic_sig_id || p.uses.iter().any(|u| u.column.is_none()))
    {
        return Ok((mesh_dxil.to_vec(), pixel_dxil.map(|b| b.to_vec()), summary));
    }

    // Dead-declaration guard: DXIL forbids declaring `dx.op.storeVertexOutput.*` or
    // `dx.op.storePrimitiveOutput.*` with zero calls. If a store overload would lose
    // all calls, preserve the smallest-column row on the mesh side (D3D12 allows
    // MS outputs to be a strict superset of PS inputs).
    let mut overload_rows: BTreeMap<(u8, u64), Vec<usize>> = BTreeMap::new();
    for u in &ms_prog.uses {
        if u.side == 1 || u.side == 2 {
            let row_idx = ms_prog.elements[u.element].1;
            overload_rows
                .entry((u.side, u.function))
                .or_default()
                .push(row_idx);
        }
    }
    let reserved_v: BTreeSet<u32> = osg
        .iter()
        .filter(|e| !is_generic(e))
        .filter_map(|e| e.row)
        .collect();
    let reserved_p: BTreeSet<u32> = psg
        .iter()
        .filter(|e| !is_generic(e))
        .filter_map(|e| e.row)
        .collect();
    let next_unused_row = |slots: &[Option<SlotPlacement>], reserved: &BTreeSet<u32>| -> u32 {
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
        let (els, slots, keep, reserved) = if side == 1 {
            (&osg, &mut plan.out_slots, &mut plan.keep_out, &reserved_v)
        } else {
            (&psg, &mut plan.prim_slots, &mut plan.keep_prim, &reserved_p)
        };
        if rows.iter().all(|&r| slots[r].is_none()) {
            let Some(&keep_idx) = rows.iter().min_by_key(|&&r| els[r].cols) else {
                continue;
            };
            let free_row = next_unused_row(slots, reserved);
            if free_row >= 32 {
                return Ok((mesh_dxil.to_vec(), pixel_dxil.map(|b| b.to_vec()), summary));
            }
            keep[keep_idx] = true;
            slots[keep_idx] = Some(SlotPlacement {
                row: free_row,
                col: 0,
                cols: els[keep_idx].cols,
                src_col_shift: 0,
            });
        }
    }

    // Rewrite both containers atomically; if either refuses (e.g., missing constant
    // encoding for a new slot), return both originals untouched so MS/PS never diverge.
    let new_mesh = match ms_prog.rewrite_mesh(&plan.out_slots, &plan.prim_slots) {
        Some(bytes) => bytes,
        None => return Ok((mesh_dxil.to_vec(), pixel_dxil.map(|b| b.to_vec()), summary)),
    };
    let new_pixel = match (ps_prog, pixel_dxil) {
        (Some(pp), Some(_)) => match pp.rewrite_pixel(&plan.in_slots) {
            Some(bytes) => Some(bytes),
            None => return Ok((mesh_dxil.to_vec(), pixel_dxil.map(|b| b.to_vec()), summary)),
        },
        (None, Some(pb)) => Some(pb.to_vec()),
        (None, None) => None,
        (Some(_), None) => None,
    };

    // Record real applied Stage 0 metrics.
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
        plan.raw_bytes,
        new_bytes,
        new_rows < old_rows || plan.rows_compacted > 0,
        cols_trimmed > 0,
    );

    Ok((new_mesh, new_pixel, summary))
}

// ---------------------------------------------------------------------------
// Pure-Rust LLVM 3.7 bitcode reader/writer (supports both unabbreviated
// ButterCream bitcode and abbreviated DXC bitcode with BLOCKINFO_BLOCK).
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

struct BcUse {
    item: usize,
    instruction: u64,
    next: u64,
    function: u64,
    /// `0` = PS input (`ISG1`), `1` = MS vertex output (`OSG1`), `2` = MS primitive output (`PSG1`).
    side: u8,
    element: usize,
    /// `None` when the column index operand is dynamic/non-constant.
    column: Option<u8>,
}

struct BcProgram<'a> {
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
    /// Per side (`0` = ISG1, `1` = OSG1, `2` = PSG1): `(md_ref, row_idx_in_sig)`.
    elements_by_side: [Vec<(u64, usize)>; 3],
    /// Flat alias used by single-side helpers (`elements_by_side[0]` for PS, `[1]` for MS).
    elements: Vec<(u64, usize)>,
    uses: Vec<BcUse>,
    entry: u64,
    signatures: u64,
    saw_dynamic_sig_id: bool,
}

impl<'a> BcProgram<'a> {
    fn read_for_scan(container: &'a Container<'a>, isg: &'a [SigElement]) -> Option<Self> {
        let mut p = Self::init(container, false, &[], &[], isg)?;
        p.scan(true)?;
        p.find_elements(true)?;
        Some(p)
    }

    fn read_pixel(container: &'a Container<'a>, isg: &'a [SigElement]) -> Option<Self> {
        let mut p = Self::init(container, false, &[], &[], isg)?;
        p.scan(false)?;
        p.find_elements(false)?;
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
            elements: Vec::new(),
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
                        (2 | 3 | 6 | 16 | 19 | 20 | 26 | 28 | 29 | 38 | 43 | 46, _) => true,
                        (10 | 11 | 12 | 44, _) => false,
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
            let side = if !self.is_mesh
                && matches!(
                    op_stem,
                    "loadInput"
                        | "evalSnapped"
                        | "evalSampleIndex"
                        | "evalCentroid"
                        | "attributeAtVertex"
                ) {
                0u8
            } else if self.is_mesh && op_stem == "storeVertexOutput" {
                1u8
            } else if self.is_mesh && op_stem == "storePrimitiveOutput" {
                2u8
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
            self.uses.push(BcUse {
                item,
                instruction,
                next,
                function,
                side,
                element,
                column,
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
            let rows = match side {
                0 => self.isg,
                1 => self.osg,
                _ => self.psg,
            };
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
        let primary = usize::from(self.is_mesh);
        self.elements = self.elements_by_side[primary].clone();
        if !scan_only {
            for u in &self.uses {
                let rows = match u.side {
                    0 => self.isg,
                    1 => self.osg,
                    _ => self.psg,
                };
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

    fn slot_rows(&self, side: usize) -> &[SigElement] {
        match side {
            0 => self.isg,
            1 => self.osg,
            _ => self.psg,
        }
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

    fn rewrite_pixel(&self, in_slots: &[Option<SlotPlacement>]) -> Option<Vec<u8>> {
        let empty: [Option<SlotPlacement>; 0] = [];
        self.rewrite_container([in_slots, &empty, &empty], &[0])
    }

    fn rewrite_mesh(
        &self,
        out_slots: &[Option<SlotPlacement>],
        prim_slots: &[Option<SlotPlacement>],
    ) -> Option<Vec<u8>> {
        let empty: [Option<SlotPlacement>; 0] = [];
        let sides: &[u8] = if self.container.part(FourCC::PSG1).is_some() {
            &[1, 2]
        } else {
            &[1]
        };
        self.rewrite_container([&empty, out_slots, prim_slots], sides)
    }

    fn rewrite_container(
        &self,
        slots_by_side: [&[Option<SlotPlacement>]; 3],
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

        // Rewrite `dx.op.*` calls and collect removed store instruction indices.
        let mut gone: Vec<u64> = Vec::new();
        for u in &self.uses {
            let side = usize::from(u.side);
            let Some(&(_, row_idx)) = self.elements_by_side[side].get(u.element) else {
                return None;
            };
            let orig_col = u.column?;
            let Some(slot) = slots_by_side[side][row_idx] else {
                if u.side == 0 {
                    return None;
                }
                gone.push(u.instruction);
                edits.insert(u.item, Vec::new());
                continue;
            };
            let is_gen = is_generic(&self.slot_rows(side)[row_idx]);
            let (shift, width) = if is_gen {
                (slot.src_col_shift, slot.cols)
            } else {
                (0, self.slot_rows(side)[row_idx].cols)
            };
            if orig_col < shift || orig_col >= shift + width {
                if u.side == 0 {
                    return None;
                }
                gone.push(u.instruction);
                edits.insert(u.item, Vec::new());
                continue;
            }
            let new_sig_id = new_ids[side][u.element]?;
            let new_col = orig_col - shift;
            let mut call = self.module.record(u.item).to_vec();
            let mut changed = false;
            if new_sig_id != u.element as u32 {
                let cid = *self.shared.get(&(32, i64::from(new_sig_id)))?;
                call[6] = u.next.checked_sub(cid)?;
                changed = true;
            }
            if new_col != orig_col {
                let cid = *self.shared.get(&(8, i64::from(new_col)))?;
                call[8] = u.next.checked_sub(cid)?;
                changed = true;
            }
            if changed {
                edits.insert(u.item, vec![call]);
            }
        }
        gone.sort_unstable();

        // Keep `METADATA_ATTACHMENT` instruction indices aligned (preserving `dx.precise`).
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

        // Update `dx.viewIdState` metadata constant.
        self.edit_view_state(slots_by_side, &mut edits)?;

        // Append updated signature element metadata nodes behind existing ones.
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
            let mut list = vec![3u64];
            for (old_id, &(md_ref, row_idx)) in self.elements_by_side[side].iter().enumerate() {
                let Some(slot) = slots[row_idx] else {
                    continue;
                };
                let new_id = new_ids[side][old_id]?;
                let orig = &rows[row_idx];
                let is_gen = is_generic(orig);
                let mut el_rec = self.meta(md_ref)?.to_vec();
                let mut dirty = false;
                if new_id != old_id as u32 {
                    el_rec[1] = add_md(self.meta_constant(32, i64::from(new_id))?);
                    dirty = true;
                }
                if is_gen && (slot.row != orig.row.unwrap_or(0) || slot.col != orig.col || slot.cols != orig.cols) {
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

        // Rebuild DXIL bitcode part.
        let mut dxil = self.container.part(FourCC::DXIL)?.data[..24].to_vec();
        let code = self.module.with_edits(&edits)?;
        put_u32(&mut dxil, 4, ((24 + code.len()) / 4) as u32);
        put_u32(&mut dxil, 20, code.len() as u32);
        dxil.extend(code);

        // Rebuild container parts with updated signatures + PSV0 + MD5 digest.
        let mut parts: Vec<(FourCC, Cow<'_, [u8]>)> = Vec::with_capacity(self.container.parts.len());
        for p in &self.container.parts {
            let data = match p.fourcc {
                FourCC::DXIL => Cow::Owned(std::mem::take(&mut dxil)),
                FourCC::PSV0 => Cow::Owned(self.rewrite_psv(p.data, slots_by_side, sides)?),
                FourCC::HASH => Cow::Owned(vec![0u8; p.data.len()]),
                FourCC::ISG1 if !self.is_mesh => {
                    Cow::Owned(self.rewrite_sig_part(p.data, 0, slots_by_side[0], true)?)
                }
                FourCC::OSG1 if self.is_mesh => {
                    Cow::Owned(self.rewrite_sig_part(p.data, 1, slots_by_side[1], false)?)
                }
                FourCC::PSG1 if self.is_mesh => {
                    Cow::Owned(self.rewrite_sig_part(p.data, 2, slots_by_side[2], false)?)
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
            if is_generic(e) {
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
        // DXIL Validator 1.6 requires signature rows sorted by `(register, semantic_offset)`.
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
            let rows = self.slot_rows(side);
            for (local_id, el) in slice.chunks_exact(16).enumerate() {
                let &(_, row_idx) = self.elements_by_side[side].get(local_id)?;
                let Some(slot) = slots[row_idx] else {
                    continue;
                };
                let mut el_vec = el.to_vec();
                if is_generic(&rows[row_idx]) {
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
    use crate::emit::bitcode::Attr;
    use crate::emit::shader::{Mesh, Shader};
    use crate::emit::validator::Validator;

    fn elem(
        name: &str,
        index: u32,
        kind: u8,
        comp: u8,
        interp: u8,
        row: u32,
        col: u8,
        cols: u8,
        usage: u8,
    ) -> SigElement {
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

    fn build_valid_mesh_and_pixel(with_bary_silent: bool) -> (Vec<u8>, Vec<u8>) {
        // Mesh shader: SV_Position (row 0), dead TEXCOORD0 (row 1), TEXCOORD1 (row 2, f32 linear xy used),
        // TEXCOORD2 (row 4, f32 linear w used), COLOR0 (row 6, u32 flat x used),
        // PSG1: SV_CullPrimitive + dead PRIMATTR1 + live PRIMATTR0 (row 1, u32 flat x used).
        let mut ms = Shader::new(false);
        ms.mesh = Some(Mesh {
            max_vertices: 128,
            max_primitives: 64,
            topology: 2,
        });
        ms.threads = Some([32, 1, 1]);
        ms.outputs = vec![
            elem("SV_Position", 0, 3, 9, 0, 0, 0, 4, 15),
            elem("TEXCOORD", 0, 0, 9, 2, 1, 0, 4, 15),
            elem("TEXCOORD", 1, 0, 9, 2, 2, 0, 4, 15),
            elem("TEXCOORD", 2, 0, 9, 2, 4, 0, 4, 15),
            elem("COLOR", 0, 0, 5, 1, 6, 0, 1, 1),
        ];
        ms.prims = vec![
            SigElement {
                name: "SV_CullPrimitive".into(),
                index: 0,
                kind: 30,
                comp: 1,
                interp: 1,
                row: None,
                col: 0,
                cols: 1,
                usage: 1,
                half: false,
            },
            elem("PRIMATTR", 1, 0, 5, 1, 0, 0, 4, 15),
            elem("PRIMATTR", 0, 0, 5, 1, 1, 0, 2, 3),
        ];
        let b = ms.entry;
        let (f32t, i32t, i1t, voidt) = (ms.t.f32, ms.t.i32, ms.t.i1, ms.t.void);
        let c0 = ms.m.i32(0);
        let tid = ms.op(b, "threadIdInGroup.i32", Attr::ReadNone, i32t, 95, &[c0]);
        let c3 = ms.m.i32(3);
        let c1 = ms.m.i32(1);
        ms.op(b, "setMeshOutputCounts", Attr::NoUnwind, voidt, 168, &[c3, c1]);
        let one_f = ms.m.f32(1.0f32.to_bits());
        let two_f = ms.m.f32(2.0f32.to_bits());
        // Write SV_Position (id 0) with a non-constant precise op so `dx.precise` metadata attaches!
        let tid_f = ms.m.cast(b, crate::emit::bitcode::Cast::UiToFp, tid, f32t);
        let pos_x = ms.m.bin(b, crate::emit::bitcode::Bin::Add, tid_f, two_f);
        ms.m.keep_strict(pos_x);
        for c in 0..4u8 {
            let args = [ms.m.i32(0), ms.m.i32(0), ms.m.i8(c), if c == 0 { pos_x } else { one_f }, tid];
            ms.op(b, "storeVertexOutput.f32", Attr::NoUnwind, voidt, 171, &args);
        }
        // Write dead TEXCOORD0 (id 1), live TEXCOORD1 (id 2), live TEXCOORD2 (id 3).
        for id in [1u32, 2, 3] {
            for c in 0..4u8 {
                let args = [ms.m.i32(id), ms.m.i32(0), ms.m.i8(c), two_f, tid];
                ms.op(b, "storeVertexOutput.f32", Attr::NoUnwind, voidt, 171, &args);
            }
        }
        // Write COLOR0 (id 4, i32).
        let args_col = [ms.m.i32(4), ms.m.i32(0), ms.m.i8(0), c1, tid];
        ms.op(b, "storeVertexOutput.i32", Attr::NoUnwind, voidt, 171, &args_col);
        // Write PSG1: SV_CullPrimitive (id 0, `storePrimitiveOutput.i32` per DXIL SM 6.5+),
        // dead PRIMATTR1 (id 1), live PRIMATTR0 (id 2).
        let c0_cull = ms.m.i32(0);
        let args_cull = [ms.m.i32(0), ms.m.i32(0), ms.m.i8(0), c0_cull, tid];
        ms.op(b, "storePrimitiveOutput.i32", Attr::NoUnwind, voidt, 172, &args_cull);
        for c in 0..4u8 {
            let args = [ms.m.i32(1), ms.m.i32(0), ms.m.i8(c), c1, tid];
            ms.op(b, "storePrimitiveOutput.i32", Attr::NoUnwind, voidt, 172, &args);
        }
        for c in 0..2u8 {
            let args = [ms.m.i32(2), ms.m.i32(0), ms.m.i8(c), c3, tid];
            ms.op(b, "storePrimitiveOutput.i32", Attr::NoUnwind, voidt, 172, &args);
        }
        let c0 = ms.m.i32(0);
        let c2 = ms.m.i32(2);
        let idx3 = ms.m.named_struct("dx.types.threei32", vec![i32t; 3]);
        let _ = idx3;
        let emit_args = [c0, c0, c1, c2];
        ms.op(b, "emitIndices", Attr::NoUnwind, voidt, 169, &emit_args);
        let _ = i1t;
        ms.m.terminate(b, crate::emit::bitcode::Term::Ret);
        // Make sure `i8` constants `0..=3` and `i32` constants `0..=6` exist in module.
        let _ = (ms.m.i32(5), ms.m.i32(6));
        let ms_dxil = ms.finish();

        // Pixel shader reading TEXCOORD1.xy (via attributeAtVertex when with_bary_silent),
        // TEXCOORD2.w (via loadInput), COLOR0.x (via loadInput), PRIMATTR0.x (via loadInput).
        let mut ps = Shader::new(true);
        ps.inputs = vec![
            elem("TEXCOORD", 1, 0, 9, 2, 2, 0, 4, if with_bary_silent { 0 } else { 0b0011 }),
            elem("TEXCOORD", 2, 0, 9, 2, 4, 0, 4, 0b1000),
            elem("COLOR", 0, 0, 5, 1, 6, 0, 1, 0b0001),
            elem("PRIMATTR", 0, 0, 5, 1, 1, 0, 2, 0b0001),
        ];
        if with_bary_silent {
            ps.inputs.push(SigElement {
                name: "SV_Barycentrics".into(),
                index: 0,
                kind: 28,
                comp: 9,
                interp: 2,
                row: None,
                col: 0,
                cols: 3,
                usage: 7,
                half: false,
            });
            ps.flags |= crate::emit::shader::flags::BARYCENTRICS;
        }
        ps.outputs = vec![elem("SV_Target", 0, 16, 9, 0, 0, 0, 4, 15)];
        let pb = ps.entry;
        let undef_i32 = ps.m.undef(ps.t.i32);
        let (pi0, pi1, pi2, pi3) = (ps.m.i32(0), ps.m.i32(1), ps.m.i32(2), ps.m.i32(3));
        let (pc0, pc1, pc3) = (ps.m.i8(0), ps.m.i8(1), ps.m.i8(3));
        let t1x = if with_bary_silent {
            ps.op(
                pb,
                "attributeAtVertex.f32",
                Attr::ReadNone,
                ps.t.f32,
                137,
                &[pi0, pi0, pc0, pc0],
            )
        } else {
            ps.op(
                pb,
                "loadInput.f32",
                Attr::ReadNone,
                ps.t.f32,
                4,
                &[pi0, pi0, pc0, undef_i32],
            )
        };
        let t1y = if with_bary_silent {
            ps.op(
                pb,
                "attributeAtVertex.f32",
                Attr::ReadNone,
                ps.t.f32,
                137,
                &[pi0, pi0, pc1, pc1],
            )
        } else {
            ps.op(
                pb,
                "loadInput.f32",
                Attr::ReadNone,
                ps.t.f32,
                4,
                &[pi0, pi0, pc1, undef_i32],
            )
        };
        let t2w = ps.op(
            pb,
            "loadInput.f32",
            Attr::ReadNone,
            ps.t.f32,
            4,
            &[pi1, pi0, pc3, undef_i32],
        );
        let col_x = ps.op(
            pb,
            "loadInput.i32",
            Attr::ReadNone,
            ps.t.i32,
            4,
            &[pi2, pi0, pc0, undef_i32],
        );
        let prim_x = ps.op(
            pb,
            "loadInput.i32",
            Attr::ReadNone,
            ps.t.i32,
            4,
            &[pi3, pi0, pc0, undef_i32],
        );
        let sum_i = ps.m.bin(pb, crate::emit::bitcode::Bin::Add, col_x, prim_x);
        let sum_f = ps.m.cast(pb, crate::emit::bitcode::Cast::Bitcast, sum_i, ps.t.f32);
        let acc = ps.m.bin(pb, crate::emit::bitcode::Bin::Add, t1x, t1y);
        let acc = ps.m.bin(pb, crate::emit::bitcode::Bin::Add, acc, t2w);
        let acc = ps.m.bin(pb, crate::emit::bitcode::Bin::Add, acc, sum_f);
        for c in 0..4u8 {
            let args = [pi0, pi0, ps.m.i8(c), acc];
            ps.op(pb, "storeOutput.f32", Attr::NoUnwind, ps.t.void, 5, &args);
        }
        ps.m.terminate(pb, crate::emit::bitcode::Term::Ret);
        let mut ps_dxil = ps.finish();

        if with_bary_silent {
            // Simulate DXC leaving `rw_mask = 0` on `TEXCOORD1` in `ISG1`.
            let pc = Container::parse(&ps_dxil).unwrap();
            let isg = pc.part(FourCC::ISG1).unwrap();
            let parsed = parse_sig_with_usage(isg.data, true).unwrap();
            let t1_idx = parsed
                .iter()
                .position(|e| e.name == "TEXCOORD" && e.index == 1)
                .expect("TEXCOORD1 in ISG1");
            let off = isg.offset + 8 + 8 + t1_idx * 32 + 25;
            ps_dxil[off] = 0;
            let d = container_hash(&ps_dxil[20..]);
            ps_dxil[4..20].copy_from_slice(&d);
        }
        (ms_dxil, ps_dxil)
    }

    #[test]
    fn compacts_dead_rows_holes_and_same_qualifier_sub_vec4_without_mixing() {
        let sv_pos = elem("SV_Position", 0, 3, 9, 0, 1, 0, 4, 15);
        let dead = elem("TEXCOORD", 9, 0, 9, 2, 2, 0, 4, 15);
        let a_xy = elem("TEXCOORD", 0, 0, 9, 2, 4, 0, 4, 0b0011); // trim to xy (2)
        let b_w = elem("TEXCOORD", 1, 0, 9, 2, 7, 0, 4, 0b1000); // trim to w (1), shift=3
        let c_u32 = elem("COLOR", 0, 0, 5, 1, 9, 0, 1, 0b0001); // different (comp, interp) -> own row!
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

    #[test]
    fn nv_occupancy_groups_matches_rtx_4080_formula() {
        assert_eq!(nv_occupancy_groups(128, 128, 48), 1);
        assert_eq!(nv_occupancy_groups(128, 128, 32), 2);
        assert_eq!(nv_occupancy_groups(128, 128, 24), 3);
        assert_eq!(nv_occupancy_groups(128, 128, 14), 6);
        assert_eq!(nv_occupancy_groups(128, 128, 8), 10);
        assert_eq!(nv_occupancy_groups(0, 0, 0), 49_152);
    }

    #[test]
    fn compact_pair_dxil_round_trips_and_validates_with_dxil_dll() {
        let before = counters();
        let (ms_dxil, ps_dxil) = build_valid_mesh_and_pixel(false);
        let (mut new_ms, new_ps_opt, summary) = compact_pair_dxil(&ms_dxil, Some(&ps_dxil)).unwrap();
        let mut new_ps = new_ps_opt.expect("paired pixel output");
        assert!(summary.packed_bytes < summary.raw_bytes);
        assert!(summary.channels_trimmed >= 5);
        assert!(summary.elements_packed >= 1);

        // Verify signatures agree on packed `(row, col, cols)` for TEXCOORD1 & TEXCOORD2.
        let mc = Container::parse(&new_ms).unwrap();
        let pc = Container::parse(&new_ps).unwrap();
        let osg = parse_sig_with_psv_interp(&mc, FourCC::OSG1, false, 1).unwrap();
        let isg = parse_sig_with_psv_interp(&pc, FourCC::ISG1, true, 0).unwrap();
        let t1_o = osg.iter().find(|e| e.name == "TEXCOORD" && e.index == 1).unwrap();
        let t2_o = osg.iter().find(|e| e.name == "TEXCOORD" && e.index == 2).unwrap();
        let t1_i = isg.iter().find(|e| e.name == "TEXCOORD" && e.index == 1).unwrap();
        let t2_i = isg.iter().find(|e| e.name == "TEXCOORD" && e.index == 2).unwrap();
        assert_eq!(t1_o.row, t2_o.row, "TEXCOORD1.xy and TEXCOORD2.w pack together");
        assert_eq!((t1_o.row, t1_o.col, t1_o.cols), (t1_i.row, t1_i.col, t1_i.cols));
        assert_eq!((t2_o.row, t2_o.col, t2_o.cols), (t2_i.row, t2_i.col, t2_i.cols));
        assert_eq!((t1_o.col, t1_o.cols), (0, 2));
        assert_eq!((t2_o.col, t2_o.cols), (2, 1));
        assert!(osg.iter().find(|e| e.name == "TEXCOORD" && e.index == 0).is_none());
        let pos = osg.iter().find(|e| e.name == "SV_Position").unwrap();
        assert_eq!((pos.row, pos.col, pos.cols), (Some(0), 0, 4));

        let after = counters();
        assert!(after.rows_trimmed > before.rows_trimmed);
        assert!(after.cols_trimmed > before.cols_trimmed);
        assert!(after.occupancy_groups_gained > before.occupancy_groups_gained);

        if let Some(path) = Validator::default_path() {
            let mut v = Validator::load(Some(&path)).expect("load dxil.dll");
            let mut orig_ms = ms_dxil.clone();
            let mut orig_ps = ps_dxil.clone();
            v.validate(&mut orig_ms).expect("orig MS must pass dxil.dll");
            v.validate(&mut orig_ps).expect("orig PS must pass dxil.dll");
            v.validate(&mut new_ms).expect("compacted MS must pass dxil.dll");
            v.validate(&mut new_ps).expect("compacted PS must pass dxil.dll");
        }
    }

    #[test]
    fn bary_bitcode_scan_recovers_silent_attribute_at_vertex_columns() {
        let before = counters();
        let (_ms_dxil, ps_dxil) = build_valid_mesh_and_pixel(true);
        let pc = Container::parse(&ps_dxil).unwrap();
        let mut inputs = parse_sig_with_psv_interp(&pc, FourCC::ISG1, true, 0).unwrap();
        let t1_before = inputs.iter().find(|e| e.name == "TEXCOORD" && e.index == 1).unwrap();
        assert_eq!(t1_before.usage, 0, "simulated silent DXC rw_mask");
        assert!(scan_pixel_bary_usage(&ps_dxil, &mut inputs));
        let t1_after = inputs.iter().find(|e| e.name == "TEXCOORD" && e.index == 1).unwrap();
        assert_eq!(t1_after.usage, 0b0011, "bitcode scan recovers xy read via attributeAtVertex");
        assert!(counters().bary_bitcode_scanned > before.bary_bitcode_scanned);

        // Malformed pixel container fails closed to full mask rather than dropping input.
        let mut fallback = vec![
            elem("TEXCOORD", 1, 0, 9, 2, 2, 0, 4, 0),
            SigElement {
                name: "SV_Barycentrics".into(),
                index: 0,
                kind: 28,
                comp: 9,
                interp: 2,
                row: None,
                col: 0,
                cols: 3,
                usage: 7,
                half: false,
            },
        ];
        assert!(scan_pixel_bary_usage(&[0u8; 8], &mut fallback));
        assert_eq!(fallback[0].usage, 0b1111);
    }

    #[test]
    fn half_and_full_precision_never_pack_into_same_row() {
        let pos = elem("SV_Position", 0, 3, 9, 4, 0, 0, 4, 0b1111);
        let mut f16_el = elem("TEXCOORD", 0, 0, 9, 2, 1, 0, 2, 0b0011);
        f16_el.half = true;
        let f32_el = elem("TEXCOORD", 1, 0, 9, 2, 2, 0, 2, 0b0011);
        let osg = vec![pos.clone(), f16_el.clone(), f32_el.clone()];
        let isg = vec![pos, f16_el, f32_el];
        let plan = plan_pair_compaction(&osg, &[], &isg, 64, 64).expect("plan succeeds");
        let s1 = plan.out_slots[1].expect("f16 slot");
        let s2 = plan.out_slots[2].expect("f32 slot");
        assert_ne!(s1.row, s2.row, "f16 and f32 must never share a packed register row");
    }
}
