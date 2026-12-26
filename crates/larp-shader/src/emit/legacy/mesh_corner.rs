//! Single-pass `MeshCorner` `vs_6_6` lowering (`NM-2a`).
//!
//! Clean-room architectural design after `DanShag/deVIant` (`e55e973`, GPL-3.0-or-later)
//! and finite off-screen cull vertex after `balci3/Vice-Pascal` (`[CLEAN-ROOM ONLY]`,
//! GPL-3.0-or-later):
//!
//! - Lowers eligible `HwStage::Ms` mesh shaders (0 LDS, 0 `PSG1`, `threads <= 128`,
//!   `max_vertices <= 256`, `max_primitives <= 256`, triangle topology) straight to a
//!   single `vs_6_6` invoked via `DrawInstanced(max_primitives * 3, groups, 0, 0)`.
//! - **Pass A (`CornerPass::Prim`):** thread = `flat_prim = SV_VertexID / 3`,
//!   workgroup = `SV_InstanceID`. Captures `emitIndices` and `SV_CullPrimitive` / OOB
//!   into packed `u32` (`v0 | v1<<10 | v2<<20 | cull<<31`, default `CULLED_PRIM`).
//! - **Early Cull Exit:** culled / OOB primitives write finite off-screen
//!   `(-2.0, -2.0, -2.0, 1.0)` (never QNAN!) and zeros, then `ret`.
//! - **Pass B (`CornerPass::Vert`):** extracts `v_idx = (packed >> (corner * 10)) & 0x3FF`,
//!   resets lowerer SSA state, evaluates the mesh body for lane `v_idx`, writes `OSG1`
//!   outputs (plus optional `LARPBARY` `(1,0,0)/(0,1,0)/(0,0,1)` when `bary_exact`), and
//!   routes vertices without a position export to the finite off-screen cull block.

use std::collections::{BTreeSet, HashMap, HashSet};

use super::super::bitcode::{Attr, Bin, Term, V, pred};
use super::super::container::SigElement;
use super::super::shader::Shader;
use super::super::{HostShader, StaticSampler, by_hash, comparison_filter, lower};
use super::{CULLED_PRIM, bary};
use crate::dxbc::{Container, FourCC};
use crate::gfx10::{Fields, Operand};
use crate::io::{Input, Target};
use crate::native::{HwStage, MeshIo, NativeProgram, StageIo, Usage};
use crate::{ShaderError, io, ir, resource, structure};
use crate::ir::{Reg, Value};

/// Whether Cycle 3 `MeshCorner` optimizations (`mesh_plan` early-out + `v_count` culling and
/// proven static identity-index fast path) are enabled (`LARP_CORNER_OPT=0` disables; ON by default).
#[inline]
pub(crate) fn corner_opt_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    if let Some(v) = TEST_CORNER_OPT.get() {
        return v;
    }
    *ON.get_or_init(|| {
        std::env::var_os("LARP_CORNER_OPT").is_none_or(|v| v.to_string_lossy().trim() != "0")
    })
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_CORNER_OPT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(crate) static TEST_LAST_EXACT_MESH_COUNTS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Translated single-pass `MeshCorner` vertex shader and its per-group vertex count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CornerMesh {
    pub vertex: HostShader,
    /// `max_primitives * 3` vertices per mesh thread group (`DrawInstanced` vertex count).
    pub vertices_per_group: u32,
}

/// Active lowering phase inside `Lower` when emitting a `MeshCorner` `vs_6_6`.
#[derive(Clone, Copy, Debug)]
pub(crate) enum CornerPass {
    /// Pass A: evaluate primitive indices and cull bit for `flat_prim = SV_VertexID / 3`.
    Prim {
        group: V,
        mid_block: usize,
        degenerate: usize,
        culled: V,
    },
    /// Pass B: evaluate vertex outputs for `v_idx` unpacked from Pass A
    /// (or directly `v_idx = flat_prim * 3 + corner` when `identity_prim` is `Some`).
    Vert {
        group: V,
        corner: V,
        degenerate: usize,
        bary_out_id: Option<usize>,
        identity_prim: Option<V>,
    },
}

/// Per-lowering state carried inside `Lower` only while lowering a `MeshCorner` shader.
pub(crate) struct CornerState {
    pub pass: CornerPass,
    pub pass_entry: usize,
    pub prim_cur: Option<V>,
    pub prim_out: Vec<Option<V>>,
    pub prim_phi: Vec<Option<V>>,
    pub mid_in: Vec<(V, usize)>,
    pub pos_cur: Option<V>,
    pub pos_out: Vec<Option<V>>,
    pub pos_phi: Vec<Option<V>>,
    /// True when the single-pass identity proof relied on `corner_mesh_counts_at` gating `flat_prim < p`.
    pub identity_needs_plan: bool,
    /// True once `corner_mesh_counts_at` emitted its `flat_prim < p` early-out branch.
    pub counts_gated: bool,
}

impl CornerState {
    pub(crate) fn new(pass: CornerPass, pass_entry: usize, blocks: usize) -> Self {
        Self {
            pass,
            pass_entry,
            prim_cur: None,
            prim_out: vec![None; blocks],
            prim_phi: vec![None; blocks],
            mid_in: Vec::new(),
            pos_cur: None,
            pos_out: vec![None; blocks],
            pos_phi: vec![None; blocks],
            identity_needs_plan: false,
            counts_gated: false,
        }
    }

    pub(crate) fn begin_pass_b(&mut self, pass: CornerPass, pass_entry: usize, blocks: usize) {
        self.pass = pass;
        self.pass_entry = pass_entry;
        self.pos_cur = None;
        self.pos_out.clear();
        self.pos_out.resize(blocks, None);
        self.pos_phi.clear();
        self.pos_phi.resize(blocks, None);
    }
}

/// Returns `true` when `native` + `mesh` (with `has_user_prims` indicating non-SV `PSG1`
/// outputs) qualify for zero-CS single-pass `MeshCorner` `vs_6_6` lowering.
///
/// Eligibility:
/// - `HwStage::Ms`
/// - `0` LDS (`mesh.lds_bytes == 0`)
/// - `0` user `PSG1` per-primitive outputs (excluding `SV_PrimitiveID` / `SV_CullPrimitive`)
/// - `mesh.threads <= 128`
/// - `1 <= mesh.max_vertices <= 256`
/// - `1 <= mesh.max_primitives <= 256`
/// - Triangle topology (`mesh.topology == 2`)
pub fn is_corner_eligible(native: &NativeProgram, mesh: &MeshIo, has_user_prims: bool) -> bool {
    native.stage == HwStage::Ms
        && mesh.lds_bytes == 0
        && !has_user_prims
        && mesh.threads <= 128
        && (1..=256).contains(&mesh.max_vertices)
        && (1..=256).contains(&mesh.max_primitives)
        && mesh.topology == 2
}

/// Checks [`is_corner_eligible`] from parsed `PSG1` signature elements.
pub(crate) fn is_corner_eligible_sigs(
    native: &NativeProgram,
    mesh: &MeshIo,
    prims: &[SigElement],
) -> bool {
    let has_user_prims = prims.iter().any(|e| !matches!(e.kind, 10 | 30));
    is_corner_eligible(native, mesh, has_user_prims)
}

/// Checks whether a raw console mesh shader container qualifies for `MeshCorner`.
pub fn is_corner_eligible_container(container: &[u8]) -> bool {
    let Ok(c) = Container::parse(container) else {
        return false;
    };
    let Ok(native) = super::super::translated_program(&c) else {
        return false;
    };
    let StageIo::Ms(ms) = &native.io else {
        return false;
    };
    let prims = match c.part(FourCC::PSG1) {
        Some(part) => match super::super::signature(part.data) {
            Ok(p) => p,
            Err(_) => return false,
        },
        None => Vec::new(),
    };
    is_corner_eligible_sigs(&native, ms, &prims)
}

/// Output pruning filter for single-pass `MeshCorner` `vs_6_6` specialization.
///
/// Never drops `SV_Position`, `SV_ClipDistance`, `SV_CullDistance`,
/// `SV_RenderTargetArrayIndex`, `SV_ViewportArrayIndex`, or any other non-generic
/// system-value element, and never renumbers surviving `TEXCOORD` semantic indices.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum CornerOutputFilter {
    /// Keep all declared `OSG1` outputs (full G-buffer or conservative fallback).
    #[default]
    All,
    /// Keep only non-generic system-value outputs (`pixel == None` or PS omits all generics).
    PositionOnly,
    /// Keep non-generic system-value outputs plus only generic `OSG1` elements whose
    /// 0-based `OSG1` indices appear in this strictly sorted, deduplicated list.
    KeepOutputs(Vec<u8>),
    /// Keep `osg_keep` generic elements in `OSG1` for strict D3D12 `VS.OSG1 ⊇ PS.ISG1`
    /// linkage, while dropping Pass-B computation for `skip_exports` (generic elements
    /// declared in `PS.ISG1` with `ReadWriteMask == 0`). Both live vertex return blocks
    /// and the culled off-screen vertex block emit constant zeros for `skip_exports` via
    /// [`super::emit_culled_outputs`] so every declared `OSG1` output is written on all
    /// control-flow paths (zero unwritten-output UB).
    SkipExports {
        osg_keep: Vec<u8>,
        skip_exports: Vec<u8>,
    },
}

/// Stage 0 diagnostic classification explaining why [`corner_filter_for_ps_diag`]
/// returned [`CornerOutputFilter::All`] (or `None` when pruning succeeded).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CornerFilterReject {
    /// Not rejected: a pruning filter was produced.
    None,
    /// Rejected because `ps_dxil` failed DXBC parse or `PSV0[28] != 0`.
    Psv,
    /// Rejected because `OSG1`/`ISG1` failed to parse, had >255 outputs, or mismatched.
    SigMismatch,
    /// Parsed cleanly, but all generic `OSG1` outputs are read by the pixel shader (or none exist).
    AllKept,
}

impl CornerOutputFilter {
    /// Returns `true` when all declared outputs are retained without pruning.
    #[inline]
    pub fn is_all(&self) -> bool {
        matches!(self, Self::All)
    }

    /// Canonical compact byte tag suitable for shader-cache keys.
    pub fn cache_tag(&self) -> Vec<u8> {
        match self {
            Self::All => vec![0],
            Self::PositionOnly => vec![1],
            Self::KeepOutputs(indices) => {
                let mut out = Vec::with_capacity(2 + indices.len());
                out.push(2);
                out.push(u8::try_from(indices.len()).unwrap_or(u8::MAX));
                out.extend_from_slice(indices);
                out
            }
            Self::SkipExports {
                osg_keep,
                skip_exports,
            } => {
                let mut out = Vec::with_capacity(3 + osg_keep.len() + skip_exports.len());
                out.push(3);
                out.push(u8::try_from(osg_keep.len()).unwrap_or(u8::MAX));
                out.extend_from_slice(osg_keep);
                out.push(u8::try_from(skip_exports.len()).unwrap_or(u8::MAX));
                out.extend_from_slice(skip_exports);
                out
            }
        }
    }
}

#[inline]
fn is_generic_sig(e: &SigElement) -> bool {
    e.kind == 0
        && e.row.is_some()
        && !e
            .name
            .get(..3)
            .is_some_and(|s| s.eq_ignore_ascii_case("SV_"))
}

#[inline]
fn sig_matches(output: &SigElement, input: &SigElement) -> bool {
    output.index == input.index && output.name.eq_ignore_ascii_case(&input.name)
}

#[inline]
fn is_bary_synth_input(name: &str) -> bool {
    name.eq_ignore_ascii_case(bary::BARY_NAME)
        || name
            .get(..bary::VERTEX_PREFIX.len())
            .is_some_and(|p| p.eq_ignore_ascii_case(bary::VERTEX_PREFIX))
}

/// Applies the conservative `half_outputs` (`pack2`), `LARP_HALF_PAIRS`, and
/// `Usage::Other(0)` unnamed-row safety closures onto a per-element `keep` mask.
fn finalize_corner_output_keep(
    native: &NativeProgram,
    ms: &MeshIo,
    outputs: &[SigElement],
    is_position_only: bool,
    keep: &mut [bool],
) {
    if is_position_only {
        return;
    }
    let halves = lower::half_outputs(&native.io, outputs);
    let has_pack2 = halves.values().any(|&(pack2, _)| pack2);
    let hpairs_on = super::super::hpairs::level() != super::super::hpairs::Level::Off;
    if (has_pack2 || hpairs_on)
        && outputs
            .iter()
            .enumerate()
            .any(|(i, o)| o.half && o.kind == 0 && !keep[i])
    {
        for (i, o) in outputs.iter().enumerate() {
            if o.half && o.kind == 0 {
                keep[i] = true;
            }
        }
    }
    // Preserve all unnamed rows when >1 exist so `lower.rs`'s `unnamed_row()` never
    // flips from `None` to `Some(remaining_row)` on partial pruning.
    let has_other0 = ms
        .outputs
        .iter()
        .any(|o| o.param & 0x80 == 0 && o.usage == Usage::Other(0));
    if has_other0 {
        let named = |r: u32| {
            ms.outputs.iter().any(|o| {
                o.param & 0x80 == 0 && o.usage != Usage::Other(0) && u32::from(o.row) == r
            })
        };
        let unnamed: BTreeSet<u32> = outputs
            .iter()
            .filter(|o| o.kind == 0)
            .filter_map(|o| o.row)
            .filter(|&r| !named(r))
            .collect();
        if unnamed.len() > 1 {
            for (i, o) in outputs.iter().enumerate() {
                if o.kind == 0 && o.row.is_some_and(|r| unnamed.contains(&r)) {
                    keep[i] = true;
                }
            }
        }
    }
}

/// Parses per-element `ISG1` `ReadWriteMask` bytes (offset `+25`, matching `container.rs:94`).
fn isg_read_masks(part: &[u8]) -> Option<Vec<u8>> {
    let count = crate::dxbc::u32_at(part, 0).ok()? as usize;
    let base = crate::dxbc::u32_at(part, 4).ok()? as usize;
    let mut masks = Vec::with_capacity(count);
    for i in 0..count {
        masks.push(*part.get(base.checked_add(32usize.checked_mul(i)?)?.checked_add(25)?)?);
    }
    Some(masks)
}

/// Computes the exact safe [`CornerOutputFilter`] for a `(ms_container, ps_dxil)` pair,
/// returning `(filter, generic_outputs_pruned)`.
///
/// - When `ps_dxil` is `None` (depth-only shadow / z-prepass), returns `PositionOnly`
///   if the mesh shader declares any generic outputs.
/// - When `ps_dxil` is `Some(dxil)`, parses the pixel `ISG1` (plus `ReadWriteMask` and
///   `PSV0` interpolation modes):
///   - generic `OSG1` outputs omitted from `PS.ISG1` are dropped from `OSG1` and Pass B;
///   - generic `OSG1` outputs present in `PS.ISG1` with `ReadWriteMask == 0` (and not
///     sample-rate `interp 6|7`) are kept in `OSG1` for D3D12 `VS.OSG1 ⊇ PS.ISG1` linkage
///     while their Pass-B computation and live `storeOutput` exports are dropped (`SkipExports`).
///   - Returns `All` on any parse error or unmatched input.
pub fn corner_filter_for_ps(
    ms_container: &[u8],
    ps_dxil: Option<&[u8]>,
) -> (CornerOutputFilter, usize) {
    let (filter, pruned, _) = corner_filter_for_ps_diag(ms_container, ps_dxil);
    (filter, pruned)
}

/// Same as [`corner_filter_for_ps`], plus a [`CornerFilterReject`] reason for Stage 0 telemetry.
pub fn corner_filter_for_ps_diag(
    ms_container: &[u8],
    ps_dxil: Option<&[u8]>,
) -> (CornerOutputFilter, usize, CornerFilterReject) {
    let Ok(c) = Container::parse(ms_container) else {
        return (CornerOutputFilter::All, 0, CornerFilterReject::SigMismatch);
    };
    let Ok(native) = super::super::translated_program(&c) else {
        return (CornerOutputFilter::All, 0, CornerFilterReject::SigMismatch);
    };
    let StageIo::Ms(ms) = &native.io else {
        return (CornerOutputFilter::All, 0, CornerFilterReject::SigMismatch);
    };
    let Some(osg_part) = c.part(FourCC::OSG1) else {
        return (CornerOutputFilter::All, 0, CornerFilterReject::SigMismatch);
    };
    let Ok(outputs) = super::super::signature(osg_part.data) else {
        return (CornerOutputFilter::All, 0, CornerFilterReject::SigMismatch);
    };
    if outputs.len() > usize::from(u8::MAX) {
        return (CornerOutputFilter::All, 0, CornerFilterReject::SigMismatch);
    }
    let total_generic = outputs.iter().filter(|e| is_generic_sig(e)).count();
    if total_generic == 0 {
        return (CornerOutputFilter::All, 0, CornerFilterReject::AllKept);
    }
    let Some(ps_bytes) = ps_dxil else {
        return (
            CornerOutputFilter::PositionOnly,
            total_generic,
            CornerFilterReject::None,
        );
    };
    let Ok(ps_c) = Container::parse(ps_bytes) else {
        return (CornerOutputFilter::All, 0, CornerFilterReject::Psv);
    };
    let Some(psv_part) = ps_c.part(FourCC::PSV0) else {
        return (CornerOutputFilter::All, 0, CornerFilterReject::Psv);
    };
    if psv_part.data.get(28) != Some(&0) {
        return (CornerOutputFilter::All, 0, CornerFilterReject::Psv);
    }
    let interps = super::super::psv_interps(psv_part.data, true);
    let (inputs, read_masks) = match ps_c.part(FourCC::ISG1) {
        Some(part) => match super::super::signature(part.data) {
            Ok(ins) => (ins, isg_read_masks(part.data)),
            Err(_) => return (CornerOutputFilter::All, 0, CornerFilterReject::SigMismatch),
        },
        None => (Vec::new(), Some(Vec::new())),
    };
    let mut osg_keep: Vec<bool> = outputs.iter().map(|o| !is_generic_sig(o)).collect();
    let mut export_keep: Vec<bool> = osg_keep.clone();
    for (idx, input) in inputs.iter().enumerate() {
        if !is_generic_sig(input) {
            continue;
        }
        if is_bary_synth_input(&input.name) {
            // If `BaryMode::Exact` declares `LARPV1_<NAME>` / `LARPV2_<NAME>`, force-keep
            // the base MS output element even if vertex-0 `NAME` had `ReadWriteMask == 0`.
            if input.name.get(..7).is_some_and(|p| {
                p.eq_ignore_ascii_case("LARPV1_") || p.eq_ignore_ascii_case("LARPV2_")
            }) && let Some(base) = input.name.get(7..)
            {
                let mut found = false;
                for (id, o) in outputs.iter().enumerate() {
                    if o.index == input.index && o.name.eq_ignore_ascii_case(base) {
                        osg_keep[id] = true;
                        export_keep[id] = true;
                        found = true;
                    }
                }
                if !found {
                    return (CornerOutputFilter::All, 0, CornerFilterReject::SigMismatch);
                }
            }
            continue;
        }
        let mut producers = outputs
            .iter()
            .enumerate()
            .filter(|(_, o)| sig_matches(o, input));
        let Some((id, output)) = producers.next() else {
            return (CornerOutputFilter::All, 0, CornerFilterReject::SigMismatch);
        };
        if producers.next().is_some()
            || output.comp != input.comp
            || output.row != input.row
            || output.col != input.col
            || output.cols != input.cols
        {
            return (CornerOutputFilter::All, 0, CornerFilterReject::SigMismatch);
        }
        osg_keep[id] = true;
        // Skip live Pass-B export only when `ISG1` explicitly marks `ReadWriteMask == 0`
        // AND `PSV0` confirms the input is NOT sample-rate (`interp 6|7`).
        let is_unread = read_masks
            .as_ref()
            .and_then(|m| m.get(idx))
            .is_some_and(|&rw| rw == 0)
            && interps.as_ref().is_some_and(|modes| {
                let key = match input.row {
                    Some(r) => (true, r, input.col, 0),
                    None => (false, 0, 0, input.kind),
                };
                matches!(modes.get(&key), Some(&m) if !matches!(m, 6 | 7))
            });
        if !is_unread {
            export_keep[id] = true;
        }
    }
    let is_position_only = outputs
        .iter()
        .enumerate()
        .all(|(i, o)| !is_generic_sig(o) || !osg_keep[i]);
    finalize_corner_output_keep(&native, ms, &outputs, is_position_only, &mut osg_keep);
    finalize_corner_output_keep(&native, ms, &outputs, is_position_only, &mut export_keep);
    let osg_kept_indices: Vec<u8> = outputs
        .iter()
        .enumerate()
        .filter_map(|(i, o)| (is_generic_sig(o) && osg_keep[i]).then_some(i as u8))
        .collect();
    let skip_exports: Vec<u8> = outputs
        .iter()
        .enumerate()
        .filter_map(|(i, o)| {
            (is_generic_sig(o) && osg_keep[i] && !export_keep[i]).then_some(i as u8)
        })
        .collect();
    let export_kept_count = osg_kept_indices.len() - skip_exports.len();
    if osg_kept_indices.len() == total_generic && skip_exports.is_empty() {
        (CornerOutputFilter::All, 0, CornerFilterReject::AllKept)
    } else if osg_kept_indices.is_empty() {
        (
            CornerOutputFilter::PositionOnly,
            total_generic,
            CornerFilterReject::None,
        )
    } else if skip_exports.is_empty() {
        let pruned = total_generic - osg_kept_indices.len();
        (
            CornerOutputFilter::KeepOutputs(osg_kept_indices),
            pruned,
            CornerFilterReject::None,
        )
    } else {
        let pruned = total_generic - export_kept_count;
        (
            CornerOutputFilter::SkipExports {
                osg_keep: osg_kept_indices,
                skip_exports,
            },
            pruned,
            CornerFilterReject::None,
        )
    }
}

/// Filters `outputs` and rewrites dropped `Target::Param` exports in `io_data` to
/// `Target::Null` (with `values = [None; 4]`) so `lower.rs` emits zero `storeOutput` ops
/// and `compute_corner_pass_blocks` prunes Pass B blocks feeding only dropped attributes,
/// without touching core `SOURCES` (`lower.rs`, `shader.rs`, `bitcode.rs`).
pub(crate) fn filter_corner_outputs_and_io(
    native: &NativeProgram,
    ms: &MeshIo,
    outputs: &[SigElement],
    io_data: &io::Io,
    filter: &CornerOutputFilter,
) -> Option<(Vec<SigElement>, io::Io)> {
    if filter.is_all() || outputs.len() > usize::from(u8::MAX) {
        return None;
    }
    let (is_position_only, mut osg_keep, mut export_keep) = match filter {
        CornerOutputFilter::All => return None,
        CornerOutputFilter::PositionOnly => {
            let k: Vec<bool> = outputs.iter().map(|o| !is_generic_sig(o)).collect();
            (true, k.clone(), k)
        }
        CornerOutputFilter::KeepOutputs(indices) => {
            let mut k: Vec<bool> = outputs.iter().map(|o| !is_generic_sig(o)).collect();
            for &idx in indices {
                if usize::from(idx) >= outputs.len() {
                    return None;
                }
                k[usize::from(idx)] = true;
            }
            (false, k.clone(), k)
        }
        CornerOutputFilter::SkipExports {
            osg_keep: osg_indices,
            skip_exports,
        } => {
            let mut ok: Vec<bool> = outputs.iter().map(|o| !is_generic_sig(o)).collect();
            for &idx in osg_indices {
                if usize::from(idx) >= outputs.len() {
                    return None;
                }
                ok[usize::from(idx)] = true;
            }
            let mut ek = ok.clone();
            for &idx in skip_exports {
                if usize::from(idx) >= outputs.len() {
                    return None;
                }
                ek[usize::from(idx)] = false;
            }
            (false, ok, ek)
        }
    };
    finalize_corner_output_keep(native, ms, outputs, is_position_only, &mut osg_keep);
    finalize_corner_output_keep(native, ms, outputs, is_position_only, &mut export_keep);
    let filtered_outputs: Vec<SigElement> = outputs
        .iter()
        .enumerate()
        .filter_map(|(i, o)| osg_keep[i].then(|| o.clone()))
        .collect();
    if !filtered_outputs
        .iter()
        .any(|e| e.kind == 3 && e.comp == 9 && e.cols == 4)
    {
        return None;
    }
    // Resolve original `unnamed_row()` identically to `lower.rs:28008` before removing rows.
    let named = |r: u32| {
        ms.outputs.iter().any(|o| {
            o.param & 0x80 == 0 && o.usage != Usage::Other(0) && u32::from(o.row) == r
        })
    };
    let free: BTreeSet<u32> = outputs
        .iter()
        .filter(|o| o.kind == 0)
        .filter_map(|o| o.row)
        .filter(|&r| !named(r))
        .collect();
    let orig_unnamed_row = match free.into_iter().collect::<Vec<_>>()[..] {
        [r] => u8::try_from(r).ok(),
        _ => None,
    };
    let mut kept_row_ch = [0u8; 256];
    for (i, o) in outputs.iter().enumerate() {
        if !export_keep[i] {
            continue;
        }
        if let Some(r) = o.row.and_then(|r| usize::try_from(r).ok()).filter(|&r| r < 256) {
            let mask = (1u8.checked_shl(u32::from(o.cols)).unwrap_or(0)).wrapping_sub(1);
            kept_row_ch[r] |= mask.checked_shl(u32::from(o.col)).unwrap_or(0);
        }
    }
    let mut filtered_io = io_data.clone();
    let mut io_changed = false;
    for exp in &mut filtered_io.exports {
        if exp.compressed {
            continue;
        }
        if let Target::Param { usage, row } = exp.target {
            let resolved_row = match usage {
                Usage::Other(0) => orig_unnamed_row,
                _ => Some(row),
            };
            let mask = resolved_row
                .map(|r| kept_row_ch[usize::from(r)])
                .unwrap_or(0);
            for ch in 0..4u8 {
                if (mask & (1u8 << ch)) == 0 && exp.values[usize::from(ch)].is_some() {
                    exp.values[usize::from(ch)] = None;
                    io_changed = true;
                }
            }
            if exp.values.iter().all(Option::is_none) {
                exp.target = Target::Null;
                io_changed = true;
            }
        }
    }
    if filtered_outputs.len() == outputs.len() && !io_changed {
        return None;
    }
    Some((filtered_outputs, filtered_io))
}

/// Translates a console mesh shader container into a single-pass `MeshCorner` `vs_6_6`.
pub fn translate_corner_mesh(container: &[u8]) -> Result<CornerMesh, ShaderError> {
    translate_corner_mesh_filtered(container, &CornerOutputFilter::All)
}

/// Translates a console mesh shader container into a single-pass `MeshCorner` `vs_6_6`
/// specialized with `filter` (depth-only `PositionOnly` or PS-`ISG1` `KeepOutputs`).
pub fn translate_corner_mesh_filtered(
    container: &[u8],
    filter: &CornerOutputFilter,
) -> Result<CornerMesh, ShaderError> {
    let c = Container::parse(container)?;
    let native = super::super::translated_program(&c)?;
    let StageIo::Ms(ms) = &native.io else {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "MeshCorner requested for a non-mesh shader",
        });
    };
    let prims = match c.part(FourCC::PSG1) {
        Some(part) => super::super::signature(part.data)?,
        None => Vec::new(),
    };
    if !is_corner_eligible_sigs(&native, ms, &prims) {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "mesh shader is not eligible for single-pass MeshCorner lowering",
        });
    }
    let p = crate::ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io_data = io::raise(&p, &native)?;
    translate_corner_mesh_built_filtered(&c, &native, &p, &st, &io_data, &res, filter)
}

/// Lowering entry point for an already decoded/structured mesh shader program.
pub fn translate_corner_mesh_built(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io_data: &io::Io,
    res: &resource::Resources,
) -> Result<CornerMesh, ShaderError> {
    translate_corner_mesh_built_filtered(
        c,
        native,
        p,
        st,
        io_data,
        res,
        &CornerOutputFilter::All,
    )
}

/// Lowering entry point for an already decoded/structured mesh shader program with
/// optional [`CornerOutputFilter`] output pruning.
pub fn translate_corner_mesh_built_filtered(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io_data: &io::Io,
    res: &resource::Resources,
    filter: &CornerOutputFilter,
) -> Result<CornerMesh, ShaderError> {
    let StageIo::Ms(ms) = &native.io else {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "MeshCorner requested for a non-mesh shader",
        });
    };
    let sig = |fourcc| -> Result<Vec<SigElement>, ShaderError> {
        match c.part(fourcc) {
            Some(part) => super::super::signature(part.data),
            None => Ok(Vec::new()),
        }
    };
    let prims = sig(FourCC::PSG1)?;
    if !is_corner_eligible_sigs(native, ms, &prims) {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "mesh shader is not eligible for single-pass MeshCorner lowering",
        });
    }
    let outputs = sig(FourCC::OSG1)?;
    if !outputs.iter().any(|e| e.kind == 3 && e.comp == 9 && e.cols == 4) {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "MeshCorner shader lacks a four-component SV_Position output",
        });
    }
    let filtered = filter_corner_outputs_and_io(native, ms, &outputs, io_data, filter);
    let (outputs, io_ref) = match &filtered {
        Some((outs, filtered_io)) => (outs.clone(), filtered_io),
        None => (outputs, io_data),
    };
    let psv = c.part(FourCC::PSV0).map(|p| p.data);
    let threads = psv
        .filter(|d| crate::dxbc::u32_at(d, 0).is_ok_and(|n| n >= 48))
        .and_then(|d| crate::dxbc::u32_at(d, 4 + 36).ok());
    let mesh_stride = threads.map_or(ms.threads, |t| {
        t.max(ms.max_vertices).max(ms.max_primitives)
    });
    let parts = lower::Parts {
        native,
        p,
        st,
        io: io_ref,
        res,
        inputs: Vec::new(),
        outputs,
        prims: Vec::new(),
        mesh_stride,
    };
    let has_cull_prim = prims.iter().any(|e| e.kind == 30);
    let _rules = by_hash::enter(by_hash::rules(c));
    let _hash = by_hash::enter_hash(by_hash::hash(c));
    let _lowering = by_hash::enter_lowering(by_hash::lowering(c));
    let (l, max_primitives) = lower::lower_corner_mesh(&parts, has_cull_prim)?;
    let static_samplers = l
        .samplers
        .iter()
        .enumerate()
        .map(|(n, &w)| {
            let mut s = StaticSampler::from_words(w);
            if l.cmp_samplers >> n & 1 != 0 {
                s.filter = comparison_filter(s.filter);
            }
            s
        })
        .collect();
    let vertex = HostShader {
        stage: HwStage::Vs,
        dxil: l.dxil,
        user_data: l.user_data,
        samplers: l.samplers,
        static_samplers,
        global_samplers_mask: l.global_samplers_mask,
        root_cbvs: l.root_cbvs,
        root_srvs: l.root_srvs,
        root_uavs: l.root_uavs,
        root_indexed_views: res.root_indexed_views.clone(),
        half_views: l.half_views,
        half_accesses: l.half_accesses,
        lds_meetings: [0, 0],
        constant_reads: l.constant_reads,
        slot_views: l.slot_views,
        user_data_reg: l.user_data_reg,
        packed_t252: l.packed_t252,
        direct_constants: l.direct_constants,
        direct_manifest: None,
    };
    Ok(CornerMesh {
        vertex,
        vertices_per_group: max_primitives * 3,
    })
}

/// Emits the `vs_6_6` `SV_VertexID` / `SV_InstanceID` prologue and returns
/// `(flat_prim, corner, group, pass_a_entry, mid_block, emit_degenerate, culled)`.
pub(crate) fn emit_entry(
    s: &mut Shader,
    max_primitives: u32,
) -> (V, V, V, usize, usize, usize, V) {
    s.inputs = vec![
        SigElement {
            name: "SV_VertexID".into(),
            index: 0,
            kind: 1,
            comp: 5,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        },
        SigElement {
            name: "SV_InstanceID".into(),
            index: 0,
            kind: 2,
            comp: 5,
            interp: 0,
            row: Some(1),
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        },
    ];
    let e = s.entry;
    let undef = s.m.undef(s.t.i32);
    let zero = s.m.i32(0);
    let one = s.m.i32(1);
    let three = s.m.i32(3);
    let col0 = s.m.i8(0);
    let vid = s.op(e, "loadInput.i32", Attr::ReadNone, s.t.i32, 4, &[zero, zero, col0, undef]);
    let group = s.op(e, "loadInput.i32", Attr::ReadNone, s.t.i32, 4, &[one, zero, col0, undef]);
    let flat_prim = s.m.bin(e, Bin::UDiv, vid, three);
    let corner = s.m.bin(e, Bin::URem, vid, three);
    let culled = s.m.i32(CULLED_PRIM);

    let pass_a_entry = s.m.new_block();
    let mid_block = s.m.new_block();
    let emit_degenerate = s.m.new_block();
    let max_p = s.m.i32(max_primitives);
    let in_range = s.m.cmp(e, pred::IULT, flat_prim, max_p);
    s.m.terminate(e, Term::CondBr(in_range, pass_a_entry, emit_degenerate));
    (flat_prim, corner, group, pass_a_entry, mid_block, emit_degenerate, culled)
}

/// Emits the single-pass `vs_6_6` prologue for strictly proven identity triangle indices
/// `(3*p, 3*p+1, 3*p+2)`: computes `v_idx = flat_prim * 3 + corner` (= `SV_VertexID`) directly
/// and gates `flat_prim < max_primitives && flat_prim * 3 + 2 < max_vertices` (whole-triangle cull),
/// skipping Pass A, `pack_prim_word`, and `corner * 10` unpack.
/// Returns `(flat_prim, corner, group, v_idx, pass_b_entry, emit_degenerate, culled)`.
pub(crate) fn emit_identity_entry(
    s: &mut Shader,
    max_primitives: u32,
    max_vertices: u32,
) -> (V, V, V, V, usize, usize, V) {
    s.inputs = vec![
        SigElement {
            name: "SV_VertexID".into(),
            index: 0,
            kind: 1,
            comp: 5,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        },
        SigElement {
            name: "SV_InstanceID".into(),
            index: 0,
            kind: 2,
            comp: 5,
            interp: 0,
            row: Some(1),
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        },
    ];
    let e = s.entry;
    let undef = s.m.undef(s.t.i32);
    let zero = s.m.i32(0);
    let one = s.m.i32(1);
    let two = s.m.i32(2);
    let three = s.m.i32(3);
    let col0 = s.m.i8(0);
    let vid = s.op(e, "loadInput.i32", Attr::ReadNone, s.t.i32, 4, &[zero, zero, col0, undef]);
    let group = s.op(e, "loadInput.i32", Attr::ReadNone, s.t.i32, 4, &[one, zero, col0, undef]);
    let flat_prim = s.m.bin(e, Bin::UDiv, vid, three);
    let corner = s.m.bin(e, Bin::URem, vid, three);
    let culled = s.m.i32(CULLED_PRIM);

    let pass_b_entry = s.m.new_block();
    let emit_degenerate = s.m.new_block();
    let max_p = s.m.i32(max_primitives);
    let max_v = s.m.i32(max_vertices);
    let p_ok = s.m.cmp(e, pred::IULT, flat_prim, max_p);
    let tri_base = s.m.bin(e, Bin::Mul, flat_prim, three);
    let last_v = s.m.bin(e, Bin::Add, tri_base, two);
    let v_ok = s.m.cmp(e, pred::IULT, last_v, max_v);
    let in_range = s.m.bin(e, Bin::And, p_ok, v_ok);
    s.m.terminate(e, Term::CondBr(in_range, pass_b_entry, emit_degenerate));
    (flat_prim, corner, group, vid, pass_b_entry, emit_degenerate, culled)
}

/// Packs `(i0, i1, i2)` into `i0 | (i1 << 10) | (i2 << 20)` or returns `CULLED_PRIM`
/// when `x < 0` or any index exceeds `v_lim` (runtime clamped `v_count` or `max_vertices`).
pub(crate) fn pack_prim_word_lim(
    s: &mut Shader,
    block: usize,
    x: V,
    v_lim: V,
    culled: V,
) -> V {
    let zero = s.m.i32(0);
    let mask10 = s.m.i32(0x3FF);
    let s10 = s.m.i32(10);
    let s20 = s.m.i32(20);

    let mut is_culled = s.m.cmp(block, pred::SLT, x, zero);
    let i0 = s.m.bin(block, Bin::And, x, mask10);
    let i1_raw = s.m.bin(block, Bin::LShr, x, s10);
    let i1 = s.m.bin(block, Bin::And, i1_raw, mask10);
    let i2_raw = s.m.bin(block, Bin::LShr, x, s20);
    let i2 = s.m.bin(block, Bin::And, i2_raw, mask10);

    for idx in [i0, i1, i2] {
        let oob = s.m.cmp(block, pred::IUGE, idx, v_lim);
        is_culled = s.m.bin(block, Bin::Or, is_culled, oob);
    }
    let p1 = s.m.bin(block, Bin::Shl, i1, s10);
    let p2 = s.m.bin(block, Bin::Shl, i2, s20);
    let packed = s.m.bin(block, Bin::Or, i0, p1);
    let packed = s.m.bin(block, Bin::Or, packed, p2);
    s.m.select(block, is_culled, culled, packed)
}

/// Packs `(i0, i1, i2)` into `i0 | (i1 << 10) | (i2 << 20)` or returns `CULLED_PRIM`
/// when `x < 0` or any index exceeds `max_vertices`.
pub(crate) fn pack_prim_word(
    s: &mut Shader,
    block: usize,
    x: V,
    max_vertices: u32,
    culled: V,
) -> V {
    let v_lim = s.m.i32(max_vertices);
    pack_prim_word_lim(s, block, x, v_lim, culled)
}

/// Exact non-overflowing affine form `a * t + b` over thread index `0 <= t < max_primitives`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Lin {
    a: u32,
    b: u32,
}

impl Lin {
    const fn c(b: u32) -> Self {
        Self { a: 0, b }
    }

    fn max_val(self, max_p: u32) -> Option<u32> {
        let hi_t = max_p.checked_sub(1)?;
        let prod = u64::from(self.a).checked_mul(u64::from(hi_t))?;
        let total = prod.checked_add(u64::from(self.b))?;
        u32::try_from(total).ok()
    }

    fn fits_10bit(self, max_p: u32) -> bool {
        self.max_val(max_p).is_some_and(|m| m <= 0x3FF)
    }

    fn add(self, other: Self) -> Option<Self> {
        Some(Self {
            a: self.a.checked_add(other.a)?,
            b: self.b.checked_add(other.b)?,
        })
    }

    fn mul_const(self, k: u32) -> Option<Self> {
        Some(Self {
            a: self.a.checked_mul(k)?,
            b: self.b.checked_mul(k)?,
        })
    }
}

/// Conservative symbolic value used solely by [`prove_identity_prim_export`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sym {
    Const(u32),
    /// Raw `Input::MergedWaveInfo` (`wave_idx` in bits 24..27).
    WaveInfo,
    /// `wave_idx` (`0..threads.div_ceil(wave_size)-1`).
    WaveIdx,
    /// `wave_idx * wave_size` (offset of current console wave inside the group).
    WaveBase,
    /// `v_mbcnt_lo(-1, 0)` (lower half lane id; on wave32 full lane id).
    LaneLo,
    /// `v_mbcnt_lo(-1, WaveBase)` on wave64 (awaiting `v_mbcnt_hi(-1, ...)`).
    LaneLoBase,
    /// Full in-wave lane id (`0..wave_size-1`, without `WaveBase`).
    Lane,
    /// `a * thread + b` (for `thread` in `0..threads-1`; `max_p <= threads`).
    ThreadLin(Lin),
    /// Exact bitwise pack `l0 | (l1 << 10) | (l2 << 20)` with zero bits in `30..32`
    /// and every lane strictly `<= 0x3FF` for all `0 <= t < max_primitives`.
    Packed([Lin; 3]),
}

impl Sym {
    fn as_lin(self) -> Option<Lin> {
        match self {
            Self::Const(c) => Some(Lin::c(c)),
            Self::ThreadLin(l) => Some(l),
            _ => None,
        }
    }

    fn as_packed(self, max_p: u32) -> Option<[Lin; 3]> {
        match self {
            Self::Packed(lanes) => Some(lanes),
            Self::Const(c) if c < (1 << 30) => Some([
                Lin::c(c & 0x3FF),
                Lin::c((c >> 10) & 0x3FF),
                Lin::c((c >> 20) & 0x3FF),
            ]),
            Self::ThreadLin(l) if l.fits_10bit(max_p) => Some([l, Lin::c(0), Lin::c(0)]),
            // Recognizes algebraically folded `3*t + ((3*t+1) << 10) + ((3*t+2) << 20)`
            // = `t * 0x0030_0C03 + 0x0020_0400` iff no 10-bit lane carries for any `t < max_p`.
            Self::ThreadLin(Lin { a: 0x0030_0C03, b: 0x0020_0400 })
                if Lin::max_val(Lin { a: 3, b: 2 }, max_p).is_some_and(|m| m <= 0x3FF) =>
            {
                Some([
                    Lin { a: 3, b: 0 },
                    Lin { a: 3, b: 1 },
                    Lin { a: 3, b: 2 },
                ])
            }
            _ => None,
        }
    }
}

fn is_mem_store_or_atomic(inst: &ir::Inst) -> bool {
    let is_mem = match &inst.fields {
        Fields::Image { .. }
        | Fields::Buffer { .. }
        | Fields::Smem { .. }
        | Fields::Ds { gds: true, .. } => true,
        Fields::Flat { lds: false, .. } => inst.name().starts_with("global_"),
        _ => false,
    };
    is_mem && (inst.name().contains("store") || inst.name().contains("atomic"))
}

/// Returns `true` when any instruction has observable memory/LDS side effects outside exports
/// (so Pass A/B IR block pruning must stay disabled to preserve `MeshExpand` fallback checks).
pub(crate) fn has_side_effects_for_pruning(p: &ir::Program) -> bool {
    p.blocks.iter().flat_map(|b| &b.insts).any(|inst| match &inst.fields {
        Fields::Ds { .. } => true,
        Fields::Image { .. } | Fields::Buffer { .. } | Fields::Smem { .. } | Fields::Flat { .. } => {
            let name = inst.name();
            name.contains("store") || name.contains("atomic")
        }
        _ => false,
    })
}

/// Computes the exact RPO-ordered subset of console IR blocks needed for a `MeshCorner` pass:
/// - Pass A (`is_vert == false`): all reachable blocks that can reach a `Target::Primitive` /
///   `Target::PrimitiveParam` export or `mesh_plan_block`.
/// - Pass B (`is_vert == true`): all reachable blocks that can reach a `Target::Position` /
///   `Target::Param` / `Target::PrimitiveParam` export or `mesh_plan_block` (`Target::Unread`
///   is excluded because `lower.rs` maps it to `None` with zero `storeOutput`).
///
/// Falls back to returning all `order` blocks if `LARP_CORNER_OPT=0`, if any block has
/// `LaneExit::Indirect`, or if any instruction has memory/LDS side effects.
pub(crate) fn compute_corner_pass_blocks(
    p: &ir::Program,
    st: &structure::Structured,
    io_data: &io::Io,
    order: &[usize],
    mesh_plan_block: Option<usize>,
    is_vert: bool,
) -> Vec<usize> {
    if order.is_empty() || !corner_opt_enabled() || has_side_effects_for_pruning(p) {
        return order.to_vec();
    }
    let n = p.blocks.len();
    let mut in_order = vec![false; n];
    for &b in order {
        in_order[b] = true;
    }
    let mut rev_preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &b in order {
        for &q in &p.blocks[b].preds {
            if in_order[q] {
                rev_preds[b].push(q);
            }
        }
        match st.exits[b] {
            structure::LaneExit::Jump(t) => {
                if in_order[t] {
                    rev_preds[t].push(b);
                }
            }
            structure::LaneExit::Branch { taken, not_taken, .. } => {
                if in_order[taken] {
                    rev_preds[taken].push(b);
                }
                if in_order[not_taken] {
                    rev_preds[not_taken].push(b);
                }
            }
            structure::LaneExit::Indirect => return order.to_vec(),
            structure::LaneExit::End => {}
        }
    }
    let mut keep = vec![false; n];
    let mut stack = Vec::new();
    for e in &io_data.exports {
        let want = if is_vert {
            matches!(
                e.target,
                Target::Position(_) | Target::Param { .. } | Target::PrimitiveParam { .. }
            )
        } else {
            matches!(e.target, Target::Primitive | Target::PrimitiveParam { .. })
        };
        let b = e.site.0;
        if want && b < n && in_order[b] && !std::mem::replace(&mut keep[b], true) {
            stack.push(b);
        }
    }
    if let Some(pb) = mesh_plan_block
        && pb < n
        && in_order[pb]
        && !std::mem::replace(&mut keep[pb], true)
    {
        stack.push(pb);
    }
    while let Some(b) = stack.pop() {
        for &q in &rev_preds[b] {
            if !std::mem::replace(&mut keep[q], true) {
                stack.push(q);
            }
        }
    }
    order.iter().copied().filter(|&b| keep[b]).collect()
}

fn pure_valu_no_mods(v: &crate::gfx10::Valu) -> bool {
    v.neg == 0
        && v.abs == 0
        && v.neg_hi == 0
        && v.opsel == 0
        && v.opsel_hi == 0
        && !v.clamp
        && v.omod == 0
        && v.sdwa.is_none()
        && v.dpp.is_none()
}

fn sym_or(a: Sym, b: Sym, max_p: u32, wave_size: u32) -> Option<Sym> {
    match (a, b) {
        (Sym::Const(x), Sym::Const(y)) => return Some(Sym::Const(x | y)),
        (Sym::WaveBase, Sym::Lane) | (Sym::Lane, Sym::WaveBase) => {
            return Some(Sym::ThreadLin(Lin { a: 1, b: 0 }));
        }
        (Sym::WaveBase, Sym::LaneLo) | (Sym::LaneLo, Sym::WaveBase) if wave_size == 32 => {
            return Some(Sym::ThreadLin(Lin { a: 1, b: 0 }));
        }
        _ => {}
    }
    let pa = a.as_packed(max_p)?;
    let pb = b.as_packed(max_p)?;
    let mut out = [Lin::c(0); 3];
    for k in 0..3 {
        let (la, lb) = (pa[k], pb[k]);
        if la == Lin::c(0) {
            out[k] = lb;
        } else if lb == Lin::c(0) {
            out[k] = la;
        } else {
            // Strictly disjoint low-bit OR only (e.g. `(3*t) | 1` is only safe if `a` is even;
            // here only allow `Const(mask)` OR with `Lin { a: a_val, b: 0 }` when constant bits
            // do not overlap any possible bit of `a * t`).
            let (lin, cst) = match (la, lb) {
                (l, Lin { a: 0, b: c }) | (Lin { a: 0, b: c }, l) => (l, c),
                _ => return None,
            };
            let max_v = lin.max_val(max_p)?;
            if max_v > 0x3FF || cst > 0x3FF || lin.b != 0 {
                return None;
            }
            if lin.a != 0 {
                let low_zeros = lin.a.trailing_zeros();
                let cst_bits = 32 - cst.leading_zeros();
                if cst_bits > low_zeros {
                    return None;
                }
            }
            out[k] = lin.add(Lin::c(cst))?;
        }
        if !out[k].fits_10bit(max_p) {
            return None;
        }
    }
    Some(Sym::Packed(out))
}

fn sym_add(a: Sym, b: Sym, max_p: u32, wave_size: u32) -> Option<Sym> {
    match (a, b) {
        (Sym::Const(x), Sym::Const(y)) => Some(Sym::Const(x.wrapping_add(y))),
        (Sym::WaveBase, Sym::Lane) | (Sym::Lane, Sym::WaveBase) => {
            Some(Sym::ThreadLin(Lin { a: 1, b: 0 }))
        }
        (Sym::WaveBase, Sym::LaneLo) | (Sym::LaneLo, Sym::WaveBase) if wave_size == 32 => {
            Some(Sym::ThreadLin(Lin { a: 1, b: 0 }))
        }
        (x, y) => {
            if let (Some(lx), Some(ly)) = (x.as_lin(), y.as_lin()) {
                let sum = lx.add(ly)?;
                // Allow intermediate linear terms up to u32::MAX (checked when packed/exported).
                return Some(if sum.a == 0 {
                    Sym::Const(sum.b)
                } else {
                    Sym::ThreadLin(sum)
                });
            }
            // Disjoint packed + packed add (no carry out of any 10-bit lane).
            let px = x.as_packed(max_p)?;
            let py = y.as_packed(max_p)?;
            let mut out = [Lin::c(0); 3];
            for k in 0..3 {
                out[k] = px[k].add(py[k])?;
                if !out[k].fits_10bit(max_p) {
                    return None;
                }
            }
            Some(Sym::Packed(out))
        }
    }
}

fn sym_shl(val: Sym, sh: u32, max_p: u32) -> Option<Sym> {
    if sh >= 32 {
        return None;
    }
    if sh == 0 {
        return Some(val);
    }
    match val {
        Sym::Const(c) => Some(Sym::Const(c.checked_shl(sh)?)),
        Sym::WaveIdx if (sh == 5 && max_p <= 256) || sh == 6 => Some(Sym::WaveBase),
        Sym::ThreadLin(l) => {
            if sh == 10 && l.fits_10bit(max_p) {
                Some(Sym::Packed([Lin::c(0), l, Lin::c(0)]))
            } else if sh == 20 && l.fits_10bit(max_p) {
                Some(Sym::Packed([Lin::c(0), Lin::c(0), l]))
            } else {
                let factor = 1u32.checked_shl(sh)?;
                Some(Sym::ThreadLin(l.mul_const(factor)?))
            }
        }
        _ => None,
    }
}

/// Outcome of [`prove_identity_prim_export_with_plan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IdentityProof {
    /// Not proven identity; run full Pass A + Pass B.
    None,
    /// Unconditionally exports `pack(3*t, 3*t+1, 3*t+2)` on every path.
    Unconditional,
    /// Exports `pack(3*t, 3*t+1, 3*t+2)` on every path where `t < p_count` (or `t <= p_count - 1`),
    /// relying on `corner_mesh_counts_at` to gate `flat_prim < p_count` (and `flat_prim * 3 + 2 < v_count`).
    GuardedByPlan,
}

/// Strictly, conservatively proves that a `MeshCorner`-eligible mesh shader emits exact
/// unculled identity triangle indices `(3*p, 3*p+1, 3*p+2)` for every valid primitive `p`.
///
/// Rejects (returns `false`) unless ALL invariants hold without relying on `mesh_plan`.
#[cfg(test)]
pub(crate) fn prove_identity_prim_export(
    p: &ir::Program,
    st: &structure::Structured,
    io_data: &io::Io,
    ms: &MeshIo,
    has_cull_prim: bool,
) -> bool {
    prove_identity_prim_export_with_plan(p, st, io_data, ms, has_cull_prim, None)
        != IdentityProof::None
}

/// Same conservative proof as [`prove_identity_prim_export`], additionally permitting a single
/// `if (tid < p_count)` / `if (tid <= p_count - 1)` guard (EXEC-masked or CFG-branched) when
/// `plan_prims = Some((plan_block, p_count))` dominates the guard so `corner_mesh_counts_at`
/// already culls `flat_prim >= p_count`.
pub(crate) fn prove_identity_prim_export_with_plan(
    p: &ir::Program,
    st: &structure::Structured,
    io_data: &io::Io,
    ms: &MeshIo,
    has_cull_prim: bool,
    plan_prims: Option<(usize, Value)>,
) -> IdentityProof {
    if has_cull_prim || ms.max_primitives == 0 || ms.max_vertices == 0 || ms.topology != 2 {
        return IdentityProof::None;
    }
    if p.blocks.is_empty() {
        return IdentityProof::None;
    }
    if p.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(is_mem_store_or_atomic)
    {
        return IdentityProof::None;
    }
    let mut prim_exports = io_data.exports.iter().filter(|e| e.target == Target::Primitive);
    let Some(exp) = prim_exports.next() else {
        return IdentityProof::None;
    };
    if prim_exports.next().is_some() || exp.compressed {
        return IdentityProof::None;
    }
    let Some(exp_val) = exp.values[0] else {
        return IdentityProof::None;
    };
    let (exp_b, exp_i) = exp.site;
    // Reject if export block lies inside any loop.
    {
        let mut seen = vec![false; p.blocks.len()];
        let mut stack = p.blocks[exp_b].exit.successors().to_vec();
        while let Some(b) = stack.pop() {
            if b == exp_b {
                return IdentityProof::None;
            }
            if !std::mem::replace(&mut seen[b], true) {
                stack.extend(p.blocks[b].exit.successors());
            }
        }
    }
    // Reject if `exp_b` lies inside any `gone` region.
    if crate::ir::gone_on() && crate::ir::left(p).iter().any(|l| l.region[exp_b]) {
        return IdentityProof::None;
    }

    let wave_size = if p.wave64 { 64u32 } else { 32u32 };
    let single_wave = ms.threads <= wave_size;
    let max_p = ms.max_primitives;
    let mut defs: HashMap<Value, (usize, usize)> = HashMap::new();
    let mut phi_defs: HashMap<Value, &ir::Phi> = HashMap::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        for phi in &blk.phis {
            if !matches!(phi.reg, Reg::S(c) if c == ir::EXEC || c == ir::EXEC + 1)
                && phi.reg != Reg::ModeIeee
            {
                phi_defs.insert(phi.value, phi);
            }
        }
        for (i, inst) in blk.insts.iter().enumerate() {
            for &(_, w) in &inst.writes {
                defs.insert(w, (b, i));
            }
        }
    }
    let mut wave_info_vals: HashSet<Value> = HashSet::new();
    // `io_data.inputs` maps `(Value, Input)`; collect entry-live `Reg::S(3)` (`MergedWaveInfo`).
    if io_data.inputs.iter().any(|&(_, inp)| inp == Input::MergedWaveInfo) {
        for blk in &p.blocks {
            for inst in &blk.insts {
                for &(r, v) in &inst.reads {
                    if r == Reg::S(3) && !defs.contains_key(&v) && !phi_defs.contains_key(&v) {
                        wave_info_vals.insert(v);
                    }
                }
            }
        }
    }

    fn sym_from_lin(l: Lin) -> Sym {
        if l.a == 0 {
            Sym::Const(l.b)
        } else {
            Sym::ThreadLin(l)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_op(
        op: &Operand,
        inst: &ir::Inst,
        defs: &HashMap<Value, (usize, usize)>,
        phi_defs: &HashMap<Value, &ir::Phi>,
        p: &ir::Program,
        st: &structure::Structured,
        wave_info_vals: &HashSet<Value>,
        wave_size: u32,
        single_wave: bool,
        max_p: u32,
        threads: u32,
        allowed_guard: Option<structure::Bool>,
        memo: &mut HashMap<Value, Option<Sym>>,
        visiting: &mut HashSet<Value>,
        depth: u32,
    ) -> Option<Sym> {
        match *op {
            Operand::Const(c) => crate::resource::inline(c).map(Sym::Const),
            Operand::Literal(lit) => Some(Sym::Const(lit)),
            Operand::Scalar { code, dwords: 1 } => {
                let v = inst.read(Reg::S(code))?;
                eval_val(
                    v,
                    defs,
                    phi_defs,
                    p,
                    st,
                    wave_info_vals,
                    wave_size,
                    single_wave,
                    max_p,
                    threads,
                    allowed_guard,
                    memo,
                    visiting,
                    depth,
                )
            }
            Operand::Vector { reg, dwords: 1 } => {
                let v = inst.read(Reg::V(reg))?;
                eval_val(
                    v,
                    defs,
                    phi_defs,
                    p,
                    st,
                    wave_info_vals,
                    wave_size,
                    single_wave,
                    max_p,
                    threads,
                    allowed_guard,
                    memo,
                    visiting,
                    depth,
                )
            }
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_val(
        v: Value,
        defs: &HashMap<Value, (usize, usize)>,
        phi_defs: &HashMap<Value, &ir::Phi>,
        p: &ir::Program,
        st: &structure::Structured,
        wave_info_vals: &HashSet<Value>,
        wave_size: u32,
        single_wave: bool,
        max_p: u32,
        threads: u32,
        allowed_guard: Option<structure::Bool>,
        memo: &mut HashMap<Value, Option<Sym>>,
        visiting: &mut HashSet<Value>,
        depth: u32,
    ) -> Option<Sym> {
        if depth > 32 {
            return None;
        }
        if let Some(&cached) = memo.get(&v) {
            return cached;
        }
        if wave_info_vals.contains(&v) {
            return Some(Sym::WaveInfo);
        }
        let Some(&(b, i)) = defs.get(&v) else {
            // Safe all-equal block-PHI copy-through (cycle-guarded via `visiting`).
            let phi = phi_defs.get(&v)?;
            if phi.args.is_empty() || !visiting.insert(v) {
                return None;
            }
            let mut common: Option<Sym> = None;
            let mut ok = true;
            for &arg in &phi.args {
                if arg == v {
                    continue;
                }
                let Some(sym) = eval_val(
                    arg,
                    defs,
                    phi_defs,
                    p,
                    st,
                    wave_info_vals,
                    wave_size,
                    single_wave,
                    max_p,
                    threads,
                    allowed_guard,
                    memo,
                    visiting,
                    depth + 1,
                ) else {
                    ok = false;
                    break;
                };
                match common {
                    None => common = Some(sym),
                    Some(prev) if prev == sym => {}
                    Some(_) => {
                        ok = false;
                        break;
                    }
                }
            }
            visiting.remove(&v);
            let res = if ok { common } else { None };
            memo.insert(v, res);
            return res;
        };
        let g = st.guards.get(b).and_then(|g| g.get(i)).and_then(|g| *g);
        if g.is_some() && g != allowed_guard {
            memo.insert(v, None);
            return None;
        }
        if !visiting.insert(v) {
            return None;
        }
        let inst = &p.blocks[b].insts[i];
        let name = inst.name();
        let mut ev = |op: &Operand| {
            eval_op(
                op,
                inst,
                defs,
                phi_defs,
                p,
                st,
                wave_info_vals,
                wave_size,
                single_wave,
                max_p,
                threads,
                allowed_guard,
                memo,
                visiting,
                depth + 1,
            )
        };
        let res = match &inst.fields {
            Fields::Sop { src, imm, .. } => match (name, src.as_slice(), imm) {
                ("s_mov_b32", [a], _) => ev(a),
                ("s_and_b32", [a, b], _) => match (ev(a)?, ev(b)?) {
                    (Sym::Const(x), Sym::Const(y)) => Some(Sym::Const(x & y)),
                    (Sym::WaveIdx, Sym::Const(m)) | (Sym::Const(m), Sym::WaveIdx)
                        if m >= (threads.div_ceil(wave_size).next_power_of_two().saturating_sub(1)) =>
                    {
                        Some(Sym::WaveIdx)
                    }
                    (Sym::ThreadLin(l), Sym::Const(0x3FF))
                    | (Sym::Const(0x3FF), Sym::ThreadLin(l))
                        if l.fits_10bit(max_p) =>
                    {
                        Some(Sym::ThreadLin(l))
                    }
                    (Sym::Packed(lanes), Sym::Const(m))
                    | (Sym::Const(m), Sym::Packed(lanes))
                        if (m & 0x3FFF_FFFF) == 0x3FFF_FFFF =>
                    {
                        Some(Sym::Packed(lanes))
                    }
                    _ => None,
                },
                ("s_lshr_b32", [a, b], _) => {
                    let va = ev(a)?;
                    let Sym::Const(sh) = ev(b)? else { return None };
                    match (va, sh) {
                        (Sym::Const(c), s) if s < 32 => Some(Sym::Const(c >> s)),
                        (Sym::WaveInfo, 24) => Some(Sym::WaveIdx),
                        _ => None,
                    }
                }
                ("s_lshl_b32", [a, b], _) => {
                    let va = ev(a)?;
                    let Sym::Const(sh) = ev(b)? else { return None };
                    match (va, sh, wave_size) {
                        (Sym::WaveIdx, 5, 32) | (Sym::WaveIdx, 6, 64) => Some(Sym::WaveBase),
                        _ => sym_shl(va, sh, max_p),
                    }
                }
                ("s_bfe_u32", [a, b], _) => {
                    let va = ev(a)?;
                    let Sym::Const(pack) = ev(b)? else { return None };
                    let off = pack & 0x1F;
                    let width = (pack >> 16) & 0x7F;
                    if matches!(va, Sym::WaveInfo)
                        && off == 24
                        && width >= 2
                        && width <= 8
                        && threads.div_ceil(wave_size) <= (1u32 << width)
                    {
                        Some(Sym::WaveIdx)
                    } else {
                        None
                    }
                }
                ("s_add_u32" | "s_add_i32", [a, b], _) => sym_add(ev(a)?, ev(b)?, max_p, wave_size),
                ("s_or_b32", [a, b], _) => sym_or(ev(a)?, ev(b)?, max_p, wave_size),
                ("s_mul_i32", [a, b], _) => match (ev(a)?, ev(b)?) {
                    (Sym::Const(x), Sym::Const(y)) => Some(Sym::Const(x.wrapping_mul(y))),
                    (Sym::ThreadLin(l), Sym::Const(k)) | (Sym::Const(k), Sym::ThreadLin(l)) => {
                        Some(Sym::ThreadLin(l.mul_const(k)?))
                    }
                    _ => None,
                },
                _ => None,
            },
            Fields::Valu(val) if pure_valu_no_mods(&val) => match (name, val.src.as_slice()) {
                ("v_mov_b32", [a]) => ev(a),
                ("v_mbcnt_lo_u32_b32", [mask, init]) => {
                    let Sym::Const(0xFFFF_FFFF) = ev(mask)? else { return None };
                    let init_sym = ev(init)?;
                    match (init_sym, single_wave, wave_size) {
                        (Sym::Const(0), true, 32) => Some(Sym::ThreadLin(Lin { a: 1, b: 0 })),
                        (Sym::Const(0), _, _) => Some(Sym::LaneLo),
                        (Sym::WaveBase, _, 32) => Some(Sym::ThreadLin(Lin { a: 1, b: 0 })),
                        (Sym::WaveBase, _, 64) => Some(Sym::LaneLoBase),
                        _ => None,
                    }
                }
                ("v_mbcnt_hi_u32_b32", [mask, init]) => {
                    let Sym::Const(0xFFFF_FFFF) = ev(mask)? else { return None };
                    match (ev(init)?, single_wave) {
                        (Sym::LaneLo, true) => Some(Sym::ThreadLin(Lin { a: 1, b: 0 })),
                        (Sym::LaneLo, false) => Some(Sym::Lane),
                        (Sym::LaneLoBase, _) => Some(Sym::ThreadLin(Lin { a: 1, b: 0 })),
                        (Sym::ThreadLin(Lin { a: 1, b: 0 }), true) if wave_size == 32 => {
                            Some(Sym::ThreadLin(Lin { a: 1, b: 0 }))
                        }
                        _ => None,
                    }
                }
                ("v_and_b32", [a, b]) => match (ev(a)?, ev(b)?) {
                    (Sym::Const(x), Sym::Const(y)) => Some(Sym::Const(x & y)),
                    (Sym::ThreadLin(l), Sym::Const(0x3FF))
                    | (Sym::Const(0x3FF), Sym::ThreadLin(l))
                        if l.fits_10bit(max_p) =>
                    {
                        Some(Sym::ThreadLin(l))
                    }
                    (Sym::Packed(lanes), Sym::Const(m))
                    | (Sym::Const(m), Sym::Packed(lanes))
                        if (m & 0x3FFF_FFFF) == 0x3FFF_FFFF =>
                    {
                        Some(Sym::Packed(lanes))
                    }
                    _ => None,
                },
                ("v_lshlrev_b32", [sh, a]) => {
                    let Sym::Const(s) = ev(sh)? else { return None };
                    sym_shl(ev(a)?, s, max_p)
                }
                ("v_lshrrev_b32", [sh, a]) => {
                    let Sym::Const(s) = ev(sh)? else { return None };
                    let va = ev(a)?;
                    match (va, s) {
                        (Sym::Const(c), s) if s < 32 => Some(Sym::Const(c >> s)),
                        (Sym::WaveInfo, 24) => Some(Sym::WaveIdx),
                        _ => None,
                    }
                }
                ("v_bfe_u32", [a, b, w]) => {
                    // GFX10/RDNA2 `V_BFE_U32` masks both `offset` and `width` to 5 bits (`0..=31`),
                    // matching `lower.rs::v_bfe` / DXIL `Ubfe` bit-for-bit (so `width == 32` wraps to 0).
                    let va = ev(a)?;
                    let Sym::Const(off_raw) = ev(b)? else { return None };
                    let Sym::Const(wid_raw) = ev(w)? else { return None };
                    let off = off_raw & 31;
                    let wid = wid_raw & 31;
                    if wid == 0 {
                        return Some(Sym::Const(0));
                    }
                    let mask = (1u32 << wid) - 1;
                    match (va, off, wid) {
                        (Sym::Const(c), off, _) => Some(Sym::Const((c >> off) & mask)),
                        (Sym::WaveInfo, 24, wid)
                            if wid >= 2
                                && wid <= 8
                                && threads.div_ceil(wave_size) <= (1u32 << wid) =>
                        {
                            Some(Sym::WaveIdx)
                        }
                        (Sym::ThreadLin(l), 0, _)
                            if l.max_val(max_p).is_some_and(|m| m <= mask) =>
                        {
                            Some(Sym::ThreadLin(l))
                        }
                        (Sym::Packed(lanes), 0, wid) if wid >= 30 => Some(Sym::Packed(lanes)),
                        (Sym::Packed(lanes), 0, 10) => Some(sym_from_lin(lanes[0])),
                        (Sym::Packed(lanes), 10, 10) => Some(sym_from_lin(lanes[1])),
                        (Sym::Packed(lanes), 20, 10) => Some(sym_from_lin(lanes[2])),
                        _ => None,
                    }
                }
                ("v_lshl_add_u32", [a, sh, c]) => {
                    let Sym::Const(s) = ev(sh)? else { return None };
                    let shifted = sym_shl(ev(a)?, s, max_p)?;
                    sym_add(shifted, ev(c)?, max_p, wave_size)
                }
                ("v_lshl_or_b32", [a, sh, c]) => {
                    let Sym::Const(s) = ev(sh)? else { return None };
                    let shifted = sym_shl(ev(a)?, s, max_p)?;
                    sym_or(shifted, ev(c)?, max_p, wave_size)
                }
                ("v_add_u32" | "v_add_nc_u32" | "v_add_co_u32", [a, b]) => {
                    sym_add(ev(a)?, ev(b)?, max_p, wave_size)
                }
                ("v_or_b32", [a, b]) => sym_or(ev(a)?, ev(b)?, max_p, wave_size),
                ("v_mul_lo_u32" | "v_mul_u32_u24", [a, b]) => {
                    let (va, vb) = (ev(a)?, ev(b)?);
                    if name == "v_mul_u32_u24" {
                        let ok24 = |s: Sym| match s {
                            Sym::Const(c) => c < (1 << 24),
                            Sym::ThreadLin(l) => l.max_val(max_p).is_some_and(|m| m < (1 << 24)),
                            _ => false,
                        };
                        if !ok24(va) || !ok24(vb) {
                            return None;
                        }
                    }
                    match (va, vb) {
                        (Sym::Const(x), Sym::Const(y)) => Some(Sym::Const(x.wrapping_mul(y))),
                        (Sym::ThreadLin(l), Sym::Const(k)) | (Sym::Const(k), Sym::ThreadLin(l)) => {
                            Some(Sym::ThreadLin(l.mul_const(k)?))
                        }
                        _ => None,
                    }
                }
                ("v_mad_u32_u24", [a, b, c]) => {
                    let (va, vb, vc) = (ev(a)?, ev(b)?, ev(c)?);
                    let ok24 = |s: Sym| match s {
                        Sym::Const(c) => c < (1 << 24),
                        Sym::ThreadLin(l) => l.max_val(max_p).is_some_and(|m| m < (1 << 24)),
                        _ => false,
                    };
                    if !ok24(va) || !ok24(vb) {
                        return None;
                    }
                    let prod = match (va, vb) {
                        (Sym::Const(x), Sym::Const(y)) => Sym::Const(x.wrapping_mul(y)),
                        (Sym::ThreadLin(l), Sym::Const(k)) | (Sym::Const(k), Sym::ThreadLin(l)) => {
                            Sym::ThreadLin(l.mul_const(k)?)
                        }
                        _ => return None,
                    };
                    sym_add(prod, vc, max_p, wave_size)
                }
                _ => None,
            },
            _ => None,
        };
        visiting.remove(&v);
        memo.insert(v, res);
        res
    }

    fn op_value(op: &Operand, inst: &ir::Inst) -> Option<Value> {
        match *op {
            Operand::Scalar { code, dwords: 1 } => inst.read(Reg::S(code)),
            Operand::Vector { reg, dwords: 1 } => inst.read(Reg::V(reg)),
            _ => None,
        }
    }

    fn op_const(op: &Operand) -> Option<u32> {
        match *op {
            Operand::Const(c) => crate::resource::inline(c),
            Operand::Literal(lit) => Some(lit),
            _ => None,
        }
    }

    fn is_p_count_op(
        op: &Operand,
        inst: &ir::Inst,
        plan_p: Value,
        max_p: u32,
        defs: &HashMap<Value, (usize, usize)>,
        phi_defs: &HashMap<Value, &ir::Phi>,
        p: &ir::Program,
        st: &structure::Structured,
        visiting: &mut HashSet<Value>,
        depth: u32,
    ) -> bool {
        if depth > 16 {
            return false;
        }
        let Some(v) = op_value(op, inst) else {
            return false;
        };
        is_p_count_val(v, plan_p, max_p, defs, phi_defs, p, st, visiting, depth + 1)
    }

    #[allow(clippy::too_many_arguments)]
    fn is_p_count_val(
        v: Value,
        plan_p: Value,
        max_p: u32,
        defs: &HashMap<Value, (usize, usize)>,
        phi_defs: &HashMap<Value, &ir::Phi>,
        p: &ir::Program,
        st: &structure::Structured,
        visiting: &mut HashSet<Value>,
        depth: u32,
    ) -> bool {
        if v == plan_p {
            return true;
        }
        if depth > 16 || !visiting.insert(v) {
            return false;
        }
        let ok = if let Some(&(b, i)) = defs.get(&v) {
            if st.guards.get(b).and_then(|g| g.get(i)).and_then(|g| *g).is_some() {
                false
            } else {
                let inst = &p.blocks[b].insts[i];
                match (inst.name(), &inst.fields) {
                    ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                        is_p_count_op(&src[0], inst, plan_p, max_p, defs, phi_defs, p, st, visiting, depth + 1)
                    }
                    ("v_mov_b32" | "v_readfirstlane_b32", Fields::Valu(val))
                        if pure_valu_no_mods(val) && val.src.len() == 1 =>
                    {
                        is_p_count_op(&val.src[0], inst, plan_p, max_p, defs, phi_defs, p, st, visiting, depth + 1)
                    }
                    ("s_min_u32", Fields::Sop { src, .. }) if src.len() == 2 => {
                        (op_const(&src[1]).is_some_and(|k| k >= max_p)
                            && is_p_count_op(&src[0], inst, plan_p, max_p, defs, phi_defs, p, st, visiting, depth + 1))
                            || (op_const(&src[0]).is_some_and(|k| k >= max_p)
                                && is_p_count_op(&src[1], inst, plan_p, max_p, defs, phi_defs, p, st, visiting, depth + 1))
                    }
                    ("v_min_u32", Fields::Valu(val)) if pure_valu_no_mods(val) && val.src.len() == 2 => {
                        (op_const(&val.src[1]).is_some_and(|k| k >= max_p)
                            && is_p_count_op(&val.src[0], inst, plan_p, max_p, defs, phi_defs, p, st, visiting, depth + 1))
                            || (op_const(&val.src[0]).is_some_and(|k| k >= max_p)
                                && is_p_count_op(&val.src[1], inst, plan_p, max_p, defs, phi_defs, p, st, visiting, depth + 1))
                    }
                    _ => false,
                }
            }
        } else if let Some(phi) = phi_defs.get(&v) {
            let mut saw_any = false;
            let mut all_ok = !phi.args.is_empty();
            for &arg in &phi.args {
                if arg == v {
                    continue;
                }
                saw_any = true;
                if !is_p_count_val(arg, plan_p, max_p, defs, phi_defs, p, st, visiting, depth + 1) {
                    all_ok = false;
                    break;
                }
            }
            saw_any && all_ok
        } else {
            false
        };
        visiting.remove(&v);
        ok
    }

    #[allow(clippy::too_many_arguments)]
    fn is_p_count_minus_1_op(
        op: &Operand,
        inst: &ir::Inst,
        plan_p: Value,
        max_p: u32,
        defs: &HashMap<Value, (usize, usize)>,
        phi_defs: &HashMap<Value, &ir::Phi>,
        p: &ir::Program,
        st: &structure::Structured,
        visiting: &mut HashSet<Value>,
        depth: u32,
    ) -> bool {
        if depth > 16 {
            return false;
        }
        let Some(v) = op_value(op, inst) else {
            return false;
        };
        let Some(&(b, i)) = defs.get(&v) else {
            return false;
        };
        if st.guards.get(b).and_then(|g| g.get(i)).and_then(|g| *g).is_some() {
            return false;
        }
        let def = &p.blocks[b].insts[i];
        match (def.name(), &def.fields) {
            ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                is_p_count_minus_1_op(&src[0], def, plan_p, max_p, defs, phi_defs, p, st, visiting, depth + 1)
            }
            ("v_mov_b32" | "v_readfirstlane_b32", Fields::Valu(val))
                if pure_valu_no_mods(val) && val.src.len() == 1 =>
            {
                is_p_count_minus_1_op(&val.src[0], def, plan_p, max_p, defs, phi_defs, p, st, visiting, depth + 1)
            }
            ("s_sub_u32" | "s_sub_i32", Fields::Sop { src, .. }) if src.len() == 2 => {
                op_const(&src[1]) == Some(1)
                    && is_p_count_op(&src[0], def, plan_p, max_p, defs, phi_defs, p, st, visiting, depth + 1)
            }
            ("v_sub_u32" | "v_sub_nc_u32" | "v_sub_co_u32", Fields::Valu(val))
                if pure_valu_no_mods(val) && val.src.len() == 2 =>
            {
                op_const(&val.src[1]) == Some(1)
                    && is_p_count_op(&val.src[0], def, plan_p, max_p, defs, phi_defs, p, st, visiting, depth + 1)
            }
            ("v_subrev_u32" | "v_subrev_nc_u32" | "v_subrev_co_u32", Fields::Valu(val))
                if pure_valu_no_mods(val) && val.src.len() == 2 =>
            {
                op_const(&val.src[0]) == Some(1)
                    && is_p_count_op(&val.src[1], def, plan_p, max_p, defs, phi_defs, p, st, visiting, depth + 1)
            }
            ("s_add_u32" | "s_add_i32", Fields::Sop { src, .. }) if src.len() == 2 => {
                (op_const(&src[1]) == Some(u32::MAX)
                    && is_p_count_op(&src[0], def, plan_p, max_p, defs, phi_defs, p, st, visiting, depth + 1))
                    || (op_const(&src[0]) == Some(u32::MAX)
                        && is_p_count_op(&src[1], def, plan_p, max_p, defs, phi_defs, p, st, visiting, depth + 1))
            }
            ("v_add_u32" | "v_add_nc_u32" | "v_add_co_u32", Fields::Valu(val))
                if pure_valu_no_mods(val) && val.src.len() == 2 =>
            {
                (op_const(&val.src[1]) == Some(u32::MAX)
                    && is_p_count_op(&val.src[0], def, plan_p, max_p, defs, phi_defs, p, st, visiting, depth + 1))
                    || (op_const(&val.src[0]) == Some(u32::MAX)
                        && is_p_count_op(&val.src[1], def, plan_p, max_p, defs, phi_defs, p, st, visiting, depth + 1))
            }
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    let is_prim_count_guard = |cond: structure::Bool, want_true_for_live: bool, plan_p: Value| {
        let Some((atom, lo, hi)) = st.bools.node(cond) else {
            return false;
        };
        let pol = match (lo, hi) {
            (structure::Bool::FALSE, structure::Bool::TRUE) => true,
            (structure::Bool::TRUE, structure::Bool::FALSE) => false,
            _ => return false,
        };
        let want_true = pol == want_true_for_live;
        let cv = match atom {
            structure::Atom::Lane(cv) | structure::Atom::Uniform(cv) => cv,
            _ => return false,
        };
        let Some(&(cb, ci)) = defs.get(&cv) else {
            return false;
        };
        if st.guards.get(cb).and_then(|g| g.get(ci)).and_then(|g| *g).is_some() {
            return false;
        }
        let cmp = &p.blocks[cb].insts[ci];
        let (name, lhs, rhs) = match &cmp.fields {
            Fields::Sop { src, .. } if src.len() == 2 => (cmp.name(), &src[0], &src[1]),
            Fields::Valu(val) if pure_valu_no_mods(val) && val.src.len() == 2 => {
                (cmp.name(), &val.src[0], &val.src[1])
            }
            _ => return false,
        };
        #[derive(Clone, Copy)]
        enum CmpOp {
            Lt,
            Le,
            Gt,
            Ge,
        }
        let op = match (name, want_true) {
            ("v_cmp_lt_u32" | "v_cmpx_lt_u32" | "s_cmp_lt_u32", true)
            | ("v_cmp_ge_u32" | "v_cmpx_ge_u32" | "s_cmp_ge_u32", false) => CmpOp::Lt,
            ("v_cmp_gt_u32" | "v_cmpx_gt_u32" | "s_cmp_gt_u32", true)
            | ("v_cmp_le_u32" | "v_cmpx_le_u32" | "s_cmp_le_u32", false) => CmpOp::Gt,
            ("v_cmp_le_u32" | "v_cmpx_le_u32" | "s_cmp_le_u32", true)
            | ("v_cmp_gt_u32" | "v_cmpx_gt_u32" | "s_cmp_gt_u32", false) => CmpOp::Le,
            ("v_cmp_ge_u32" | "v_cmpx_ge_u32" | "s_cmp_ge_u32", true)
            | ("v_cmp_lt_u32" | "v_cmpx_lt_u32" | "s_cmp_lt_u32", false) => CmpOp::Ge,
            _ => return false,
        };
        let is_tid = |operand: &Operand| {
            let mut tid_memo = HashMap::new();
            let mut tid_visiting = HashSet::new();
            matches!(
                eval_op(
                    operand,
                    cmp,
                    &defs,
                    &phi_defs,
                    p,
                    st,
                    &wave_info_vals,
                    wave_size,
                    single_wave,
                    max_p,
                    ms.threads,
                    None,
                    &mut tid_memo,
                    &mut tid_visiting,
                    0,
                ),
                Some(Sym::ThreadLin(Lin { a: 1, b: 0 }))
            )
        };
        let mut p_visiting = HashSet::new();
        match op {
            CmpOp::Lt => {
                is_tid(lhs)
                    && is_p_count_op(rhs, cmp, plan_p, max_p, &defs, &phi_defs, p, st, &mut p_visiting, 0)
            }
            CmpOp::Gt => {
                is_p_count_op(lhs, cmp, plan_p, max_p, &defs, &phi_defs, p, st, &mut p_visiting, 0)
                    && is_tid(rhs)
            }
            CmpOp::Le => {
                is_tid(lhs)
                    && is_p_count_minus_1_op(rhs, cmp, plan_p, max_p, &defs, &phi_defs, p, st, &mut p_visiting, 0)
            }
            CmpOp::Ge => {
                is_p_count_minus_1_op(lhs, cmp, plan_p, max_p, &defs, &phi_defs, p, st, &mut p_visiting, 0)
                    && is_tid(rhs)
            }
        }
    };

    let order = ir::reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; p.blocks.len()];
    for (n, &b) in order.iter().enumerate() {
        index[b] = n;
    }
    let idom = ir::idoms(&p.blocks, &order, &index);
    let dominates = |a: usize, mut b: usize| loop {
        if a == b {
            return true;
        }
        let up = idom[b];
        if up == usize::MAX || up == b {
            return false;
        }
        b = up;
    };
    let plan_gates = |b: usize| {
        plan_prims.filter(|&(plan_b, _)| {
            plan_b < p.blocks.len() && index[plan_b] != usize::MAX && dominates(plan_b, b)
        })
    };

    let exp_guard = st.guards.get(exp_b).and_then(|g| g.get(exp_i)).and_then(|g| *g);
    let mut used_plan_guard = false;
    if let Some(g) = exp_guard {
        let Some((_, plan_p)) = plan_gates(exp_b) else {
            return IdentityProof::None;
        };
        if !is_prim_count_guard(g, true, plan_p) {
            return IdentityProof::None;
        }
        used_plan_guard = true;
    }

    // Reject if any live path from entry can reach Exit::End / Exit::Indirect without passing `exp_b`.
    // Dead false edges of a `tid < p_count` branch dominated by `plan_block` are ignored because
    // `corner_mesh_counts_at` already routes `flat_prim >= p_count` to `emit_degenerate`.
    if exp_b != 0 {
        let mut seen = vec![false; p.blocks.len()];
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            match st.exits[b] {
                structure::LaneExit::End | structure::LaneExit::Indirect => {
                    return IdentityProof::None;
                }
                structure::LaneExit::Jump(t) => {
                    if t != exp_b && !seen[t] {
                        seen[t] = true;
                        stack.push(t);
                    }
                }
                structure::LaneExit::Branch { when, taken, not_taken } => {
                    let (follow_t, follow_f) = if let Some((_, plan_p)) = plan_gates(b) {
                        if is_prim_count_guard(when, true, plan_p) {
                            used_plan_guard = true;
                            (true, false)
                        } else if is_prim_count_guard(when, false, plan_p) {
                            used_plan_guard = true;
                            (false, true)
                        } else {
                            (true, true)
                        }
                    } else {
                        (true, true)
                    };
                    for (follow, s) in [(follow_t, taken), (follow_f, not_taken)] {
                        if follow && s != exp_b && !seen[s] {
                            seen[s] = true;
                            stack.push(s);
                        }
                    }
                }
            }
        }
    }

    let mut memo = HashMap::new();
    let mut visiting = HashSet::new();
    let Some(sym) = eval_val(
        exp_val,
        &defs,
        &phi_defs,
        p,
        st,
        &wave_info_vals,
        wave_size,
        single_wave,
        max_p,
        ms.threads,
        exp_guard,
        &mut memo,
        &mut visiting,
        0,
    ) else {
        return IdentityProof::None;
    };
    if matches!(
        sym.as_packed(max_p),
        Some([Lin { a: 3, b: 0 }, Lin { a: 3, b: 1 }, Lin { a: 3, b: 2 }])
    ) {
        if used_plan_guard {
            IdentityProof::GuardedByPlan
        } else {
            IdentityProof::Unconditional
        }
    } else {
        IdentityProof::None
    }
}

/// Emits the Pass A -> Pass B branch and extracts `v_idx = (packed >> (corner * 10)) & 0x3FF`.
pub(crate) fn emit_mid_and_unpack(
    s: &mut Shader,
    mid_block: usize,
    emit_degenerate: usize,
    culled: V,
    corner: V,
    mut mid_in: Vec<(V, usize)>,
) -> (usize, usize, V) {
    let packed = if mid_in.is_empty() {
        culled
    } else if mid_in.len() == 1 {
        mid_in[0].0
    } else {
        let phi = s.m.phi(mid_block, s.t.i32);
        s.m.set_phi(phi, std::mem::take(&mut mid_in));
        phi
    };
    let zero = s.m.i32(0);
    let prim_ok = s.m.cmp(mid_block, pred::SGE, packed, zero);
    let pass_b_prep = s.m.new_block();
    let pass_b_entry = s.m.new_block();
    s.m.terminate(mid_block, Term::CondBr(prim_ok, pass_b_prep, emit_degenerate));

    let ten = s.m.i32(10);
    let mask10 = s.m.i32(0x3FF);
    let shift = s.m.bin(pass_b_prep, Bin::Mul, corner, ten);
    let shifted = s.m.bin(pass_b_prep, Bin::LShr, packed, shift);
    let v_idx = s.m.bin(pass_b_prep, Bin::And, shifted, mask10);
    s.m.terminate(pass_b_prep, Term::Br(pass_b_entry));
    (pass_b_prep, pass_b_entry, v_idx)
}

/// Emits `LARPBARY` corner weight `(1,0,0)` / `(0,1,0)` / `(0,0,1)` into `block`
/// when `BaryMode::Exact` is active (zero GS for `MeshCorner` draws!).
pub(crate) fn emit_corner_bary_output(s: &mut Shader, block: usize, out_id: usize, corner: V) {
    let f_one = s.m.f32(1.0_f32.to_bits());
    let f_zero = s.m.f32(0);
    let id_v = s.m.i32(out_id as u32);
    let row0 = s.m.i32(0);
    for col in 0..3u8 {
        let k = s.m.i32(u32::from(col));
        let hit = s.m.cmp(block, pred::EQ, corner, k);
        let w = s.m.select(block, hit, f_one, f_zero);
        let col_v = s.m.i8(col);
        s.op(
            block,
            "storeOutput.f32",
            Attr::NoUnwind,
            s.t.void,
            5,
            &[id_v, row0, col_v, w],
        );
    }
}

/// Ensures `LARPBARY` output is appended when `BaryMode::Exact` is active.
pub(crate) fn maybe_add_bary_output(outputs: &mut Vec<SigElement>) -> Result<Option<usize>, &'static str> {
    if bary::bary_mode() == bary::BaryMode::Exact {
        bary::ensure_vs_bary_output(outputs).map(Some)
    } else {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{SFI0_FORBIDDEN_LEGACY, emit_culled_outputs, read_sfi0};
    use super::super::super::validator::Validator;
    use crate::ir::Exit;
    use crate::native::NativeProgram;

    fn dummy_mesh_io(lds_bytes: u32, max_vertices: u32, max_primitives: u32, threads: u32, topology: u8) -> MeshIo {
        MeshIo {
            outputs: Vec::new(),
            clip_cntl: 0,
            threads,
            max_vertices,
            max_primitives,
            topology,
            lds_bytes,
        }
    }

    fn dummy_native(stage: HwStage, io: StageIo) -> NativeProgram {
        NativeProgram {
            stage,
            wave64: false,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io,
            code: Vec::new(),
        }
    }

    #[test]
    fn eligibility_checks_all_constraints() {
        let ok_io = dummy_mesh_io(0, 64, 64, 64, 2);
        let ok_nat = dummy_native(HwStage::Ms, StageIo::Ms(ok_io.clone()));
        assert!(is_corner_eligible_sigs(&ok_nat, &ok_io, &[]));

        // System-value PSG1 (SV_PrimitiveID / SV_CullPrimitive) still eligible.
        let sys_prim = SigElement {
            name: "SV_CullPrimitive".into(),
            index: 0,
            kind: 30,
            comp: 1,
            interp: 1,
            row: Some(0),
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        };
        assert!(is_corner_eligible_sigs(&ok_nat, &ok_io, &[sys_prim]));

        // User PSG1 attribute -> ineligible (routes to Tier-B MeshExpand).
        let user_prim = SigElement {
            name: "COLOR".into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 1,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        };
        assert!(!is_corner_eligible_sigs(&ok_nat, &ok_io, &[user_prim]));

        // LDS > 0 -> ineligible.
        assert!(!is_corner_eligible_sigs(&ok_nat, &dummy_mesh_io(16, 64, 64, 64, 2), &[]));
        // threads > 128 -> ineligible.
        assert!(!is_corner_eligible_sigs(&ok_nat, &dummy_mesh_io(0, 64, 64, 256, 2), &[]));
        // max_vertices > 256 -> ineligible.
        assert!(!is_corner_eligible_sigs(&ok_nat, &dummy_mesh_io(0, 257, 64, 64, 2), &[]));
        // max_primitives > 256 -> ineligible.
        assert!(!is_corner_eligible_sigs(&ok_nat, &dummy_mesh_io(0, 64, 257, 64, 2), &[]));
        // line topology -> ineligible.
        assert!(!is_corner_eligible_sigs(&ok_nat, &dummy_mesh_io(0, 64, 64, 64, 1), &[]));
        // non-MS stage -> ineligible.
        let vs_nat = dummy_native(HwStage::Vs, StageIo::Ms(ok_io.clone()));
        assert!(!is_corner_eligible_sigs(&vs_nat, &ok_io, &[]));
    }

    #[test]
    fn corner_vs_structure_finite_cull_bary_and_sfi0_validate() {
        let cfg = super::super::LegacyShaderConfig {
            mesh_emul: true,
            bary_compat: true,
            no_rt_miss: true,
            no_native_16bit: true,
            bary_exact: true,
            nan_scrub: false,
        };
        super::super::with_config(cfg, || {
            let mut s = Shader::new(false);
            s.outputs = vec![SigElement {
                name: "SV_Position".into(),
                index: 0,
                kind: 3,
                comp: 9,
                interp: 4,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 0xF,
                half: false,
            }];
            let bary_id = maybe_add_bary_output(&mut s.outputs).unwrap().expect("LARPBARY");
            let (_flat_prim, corner, _group, pass_a, mid, degen, culled) = emit_entry(&mut s, 32);
            // Pass A packs triangle (0, 1, 2)
            let tri = s.m.i32(0 | (1 << 10) | (2 << 20));
            let packed = pack_prim_word(&mut s, pass_a, tri, 64, culled);
            s.m.terminate(pass_a, Term::Br(mid));
            let (_prep, pass_b, v_idx) =
                emit_mid_and_unpack(&mut s, mid, degen, culled, corner, vec![(packed, pass_a)]);
            let vf = s.m.cast(pass_b, super::super::super::bitcode::Cast::UiToFp, v_idx, s.t.f32);
            let one = s.m.f32(1.0_f32.to_bits());
            let zero = s.m.f32(0);
            for (col, val) in [vf, zero, zero, one].into_iter().enumerate() {
                let args = [s.m.i32(0), s.m.i32(0), s.m.i8(col as u8), val];
                s.op(pass_b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
            }
            emit_corner_bary_output(&mut s, pass_b, bary_id, corner);
            s.m.terminate(pass_b, Term::Ret);
            emit_culled_outputs(&mut s, degen);
            s.m.terminate(degen, Term::Ret);

            let mut vs = s.finish();
            assert_eq!(read_sfi0(&vs) & SFI0_FORBIDDEN_LEGACY, 0);
            let c = Container::parse(&vs).unwrap();
            let osg = super::super::super::signature(c.part(FourCC::OSG1).unwrap().data).unwrap();
            assert!(osg.iter().any(|e| e.name == bary::BARY_NAME));
            if let Some(p) = Validator::default_path() {
                let mut v = Validator::load(Some(&p)).unwrap();
                v.validate(&mut vs).expect("validate MeshCorner VS");
            }
        });
    }

    #[test]
    #[ignore = "offline real-corpus Pascal MeshCorner/MeshExpand DXIL validator"]
    fn legacy_mesh_real_corpus_audit() {
        let path = std::env::var("LARP_CORPUS").unwrap_or_else(|_| {
            format!(
                "{}\\larp\\cache\\pipelines\\created-shaders.bin",
                std::env::var("LOCALAPPDATA").unwrap_or_default()
            )
        });
        let bytes = std::fs::read(&path).expect("read created-shaders.bin");
        let Some(mut rest) = bytes.strip_prefix(b"VICPSHD1") else {
            panic!("not a VICPSHD1 shader catalog");
        };
        let mut seen = std::collections::HashSet::new();
        let mut meshes = Vec::new();
        while let Some((len, tail)) = rest.split_first_chunk::<4>() {
            let Some((c, tail)) = tail.split_at_checked(u32::from_le_bytes(*len) as usize) else {
                break;
            };
            let h = blake3::hash(c).to_hex()[..16].to_owned();
            if seen.insert(h.clone())
                && let Ok(parsed) = Container::parse(c)
                && let Ok(nat) = super::super::super::translated_program(&parsed)
                && nat.stage == HwStage::Ms
            {
                meshes.push((h, c));
            }
            rest = tail;
        }
        let cfg = super::super::LegacyShaderConfig {
            mesh_emul: true,
            bary_compat: true,
            no_rt_miss: true,
            no_native_16bit: true,
            bary_exact: false,
            nan_scrub: false,
        };
        let mut corner_ok = 0usize;
        let mut corner_err = 0usize;
        let mut corner_panic = 0usize;
        let mut expand_ok = 0usize;
        let mut expand_err = 0usize;
        let mut expand_panic = 0usize;
        let mut dxil_fail = 0usize;
        let mut val = Validator::default_path().and_then(|p| Validator::load(Some(&p)).ok());
        super::super::with_config(cfg, || {
            for (h, raw) in &meshes {
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    if is_corner_eligible_container(raw) {
                        match translate_corner_mesh(raw) {
                            Ok(cm) => Ok((true, vec![cm.vertex.dxil])),
                            Err(e) => Err((true, format!("{e}"))),
                        }
                    } else {
                        match super::super::mesh_expand::translate_expanded_mesh(raw, None) {
                            Ok(em) => Ok((false, vec![em.compute.dxil, em.vertex.dxil])),
                            Err(e) => Err((false, format!("{e}"))),
                        }
                    }
                }));
                match res {
                    Ok(Ok((true, mut dxils))) => {
                        corner_ok += 1;
                        if let Some(v) = val.as_mut() {
                            for d in &mut dxils {
                                if let Err(e) = v.validate(d) {
                                    dxil_fail += 1;
                                    if dxil_fail <= 5 {
                                        eprintln!("DXIL FAIL corner {h}: {e}");
                                    }
                                }
                            }
                        }
                    }
                    Ok(Ok((false, mut dxils))) => {
                        expand_ok += 1;
                        if let Some(v) = val.as_mut() {
                            for d in &mut dxils {
                                if let Err(e) = v.validate(d) {
                                    dxil_fail += 1;
                                    if dxil_fail <= 5 {
                                        eprintln!("DXIL FAIL expand {h}: {e}");
                                    }
                                }
                            }
                        }
                    }
                    Ok(Err((true, e))) => {
                        corner_err += 1;
                        if corner_err <= 5 {
                            eprintln!("CORNER ERR {h}: {e}");
                        }
                        // Fallback to Tier-B MeshExpand just like host runtime!
                        let exp = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            super::super::mesh_expand::translate_expanded_mesh(raw, None)
                        }));
                        match exp {
                            Ok(Ok(mut em)) => {
                                expand_ok += 1;
                                if let Some(v) = val.as_mut() {
                                    for d in [&mut em.compute.dxil, &mut em.vertex.dxil] {
                                        if let Err(e) = v.validate(d) {
                                            dxil_fail += 1;
                                            if dxil_fail <= 5 {
                                                eprintln!("DXIL FAIL expand-fb {h}: {e}");
                                            }
                                        }
                                    }
                                }
                            }
                            Ok(Err(e2)) => {
                                expand_err += 1;
                                if expand_err <= 5 {
                                    eprintln!("EXPAND-FB ERR {h}: {e2}");
                                }
                            }
                            Err(_) => {
                                expand_panic += 1;
                                if expand_panic <= 5 {
                                    eprintln!("EXPAND-FB PANIC {h}");
                                }
                            }
                        }
                    }
                    Ok(Err((false, e))) => {
                        expand_err += 1;
                        if expand_err <= 5 {
                            eprintln!("EXPAND ERR {h}: {e}");
                        }
                    }
                    Err(_) => {
                        if is_corner_eligible_container(raw) {
                            corner_panic += 1;
                            if corner_panic <= 5 {
                                eprintln!("CORNER PANIC {h}");
                            }
                        } else {
                            expand_panic += 1;
                            if expand_panic <= 5 {
                                eprintln!("EXPAND PANIC {h}");
                            }
                        }
                    }
                }
            }
        });
        eprintln!(
            "LEGACY MESH CORPUS: total={} corner_ok={} corner_err={} corner_panic={} expand_ok={} expand_err={} expand_panic={} dxil_fail={}",
            meshes.len(),
            corner_ok,
            corner_err,
            corner_panic,
            expand_ok,
            expand_err,
            expand_panic,
            dxil_fail
        );
        assert_eq!(corner_panic, 0);
        assert_eq!(expand_panic, 0);
        assert_eq!(dxil_fail, 0);
    }

    #[test]
    fn identity_entry_and_pack_prim_word_lim_validate_dxil() {
        let cfg = super::super::LegacyShaderConfig {
            mesh_emul: true,
            bary_compat: true,
            no_rt_miss: true,
            no_native_16bit: true,
            bary_exact: false,
            nan_scrub: false,
        };
        super::super::with_config(cfg, || {
            // Identity entry emits whole-triangle bounds check and zero `corner * 10` unpack.
            let mut s = Shader::new(false);
            s.outputs = vec![SigElement {
                name: "SV_Position".into(),
                index: 0,
                kind: 3,
                comp: 9,
                interp: 4,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 0xF,
                half: false,
            }];
            let (_flat_prim, _corner, _group, v_idx, pass_b, degen, _culled) =
                emit_identity_entry(&mut s, 32, 96);
            let vf = s.m.cast(pass_b, super::super::super::bitcode::Cast::UiToFp, v_idx, s.t.f32);
            let one = s.m.f32(1.0_f32.to_bits());
            let zero = s.m.f32(0);
            for (col, val) in [vf, zero, zero, one].into_iter().enumerate() {
                let args = [s.m.i32(0), s.m.i32(0), s.m.i8(col as u8), val];
                s.op(pass_b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
            }
            s.m.terminate(pass_b, Term::Ret);
            emit_culled_outputs(&mut s, degen);
            s.m.terminate(degen, Term::Ret);
            let ir = s.m.print_ir();
            assert!(!ir.contains("LShr"), "identity entry must skip packed corner unpack:\n{ir}");
            assert!(ir.contains("Bin(Mul,"), "identity entry must check flat_prim * 3 + 2:\n{ir}");
            assert!(ir.contains("Bin(Add,"), "identity entry must check flat_prim * 3 + 2:\n{ir}");
            let mut vs = s.finish();
            assert_eq!(read_sfi0(&vs) & SFI0_FORBIDDEN_LEGACY, 0);
            if let Some(p) = Validator::default_path() {
                let mut v = Validator::load(Some(&p)).unwrap();
                v.validate(&mut vs).expect("validate identity MeshCorner VS");
            }

            // Runtime v_lim path (`pack_prim_word_lim`) validates and compares against dynamic v_lim.
            let mut s2 = Shader::new(false);
            s2.outputs = vec![SigElement {
                name: "SV_Position".into(),
                index: 0,
                kind: 3,
                comp: 9,
                interp: 4,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 0xF,
                half: false,
            }];
            let (flat_prim, corner, _group, pass_a, mid, degen, culled) = emit_entry(&mut s2, 32);
            let one = s2.m.i32(1);
            let v_lim = s2.m.bin(pass_a, Bin::Add, flat_prim, one);
            let tri = s2.m.i32(0 | (1 << 10) | (2 << 20));
            let packed = pack_prim_word_lim(&mut s2, pass_a, tri, v_lim, culled);
            s2.m.terminate(pass_a, Term::Br(mid));
            let (_prep, pass_b, v_idx) =
                emit_mid_and_unpack(&mut s2, mid, degen, culled, corner, vec![(packed, pass_a)]);
            let vf = s2.m.cast(pass_b, super::super::super::bitcode::Cast::UiToFp, v_idx, s2.t.f32);
            let one = s2.m.f32(1.0_f32.to_bits());
            let zero = s2.m.f32(0);
            for (col, val) in [vf, zero, zero, one].into_iter().enumerate() {
                let args = [s2.m.i32(0), s2.m.i32(0), s2.m.i8(col as u8), val];
                s2.op(pass_b, "storeOutput.f32", Attr::NoUnwind, s2.t.void, 5, &args);
            }
            s2.m.terminate(pass_b, Term::Ret);
            emit_culled_outputs(&mut s2, degen);
            s2.m.terminate(degen, Term::Ret);
            let mut vs2 = s2.finish();
            assert_eq!(read_sfi0(&vs2) & SFI0_FORBIDDEN_LEGACY, 0);
            if let Some(p) = Validator::default_path() {
                let mut v = Validator::load(Some(&p)).unwrap();
                v.validate(&mut vs2).expect("validate pack_prim_word_lim MeshCorner VS");
            }
        });
    }

    #[test]
    fn sym_identity_math_accepts_linear_and_folded_and_rejects_bad() {
        assert_eq!(
            sym_add(Sym::WaveBase, Sym::Lane, 64, 32),
            Some(Sym::ThreadLin(Lin { a: 1, b: 0 }))
        );
        // Must refuse double-adding WaveBase to an already-global ThreadLin!
        assert_eq!(
            sym_add(Sym::WaveBase, Sym::ThreadLin(Lin { a: 1, b: 0 }), 64, 32),
            None
        );
        // Exact (3*t, 3*t+1, 3*t+2) via folded affine expression.
        let folded = Sym::ThreadLin(Lin {
            a: 0x0030_0C03,
            b: 0x0020_0400,
        });
        assert_eq!(
            folded.as_packed(256),
            Some([
                Lin { a: 3, b: 0 },
                Lin { a: 3, b: 1 },
                Lin { a: 3, b: 2 },
            ])
        );
        // Exact (3*t, 3*t+1, 3*t+2) via shifts + OR.
        let i0 = Sym::ThreadLin(Lin { a: 3, b: 0 });
        let i1 = sym_add(i0, Sym::Const(1), 64, 32).unwrap();
        let i2 = sym_add(i0, Sym::Const(2), 64, 32).unwrap();
        let p01 = sym_or(i0, sym_shl(i1, 10, 64).unwrap(), 64, 32).unwrap();
        let p012 = sym_or(p01, sym_shl(i2, 20, 64).unwrap(), 64, 32).unwrap();
        assert_eq!(
            p012.as_packed(64),
            Some([
                Lin { a: 3, b: 0 },
                Lin { a: 3, b: 1 },
                Lin { a: 3, b: 2 },
            ])
        );
        // Swapped winding (3*t, 3*t+2, 3*t+1) != identity.
        let swap01 = sym_or(i0, sym_shl(i2, 10, 64).unwrap(), 64, 32).unwrap();
        let swap = sym_or(swap01, sym_shl(i1, 20, 64).unwrap(), 64, 32).unwrap();
        assert_ne!(
            swap.as_packed(64),
            Some([
                Lin { a: 3, b: 0 },
                Lin { a: 3, b: 1 },
                Lin { a: 3, b: 2 },
            ])
        );
        // Cull bit (bit 31) rejected strictly.
        assert_eq!(sym_or(p012, Sym::Const(CULLED_PRIM), 64, 32), None);
        // Unsafe OR of `(3*t) | 1` must be rejected (`3` is odd, overlaps bit 0!).
        assert_eq!(sym_or(i0, Sym::Const(1), 64, 32), None);
        // Safe OR of `(4*t) | 1` is provably disjoint (`4` has 2 trailing zeros).
        assert!(sym_or(Sym::ThreadLin(Lin { a: 4, b: 0 }), Sym::Const(1), 64, 32).is_some());
        // Disjoint WaveBase | LaneLo on wave32 yields ThreadLin(1, 0).
        assert_eq!(
            sym_or(Sym::WaveBase, Sym::LaneLo, 64, 32),
            Some(Sym::ThreadLin(Lin { a: 1, b: 0 }))
        );
        assert_eq!(sym_or(Sym::WaveBase, Sym::LaneLo, 64, 64), None);
    }

    #[test]
    fn prove_identity_rejects_cull_store_multiple_conditional_and_early_exit() {
        let mut s_io = io::Io::default();
        let ms = dummy_mesh_io(0, 96, 32, 32, 2);
        let p_empty = ir::Program {
            wave64: false,
            vgprs: 8,
            inputs: Vec::new(),
            blocks: vec![ir::Block {
                offset: 0,
                preds: Vec::new(),
                phis: Vec::new(),
                insts: Vec::new(),
                exit: Exit::End,
            }],
        };
        let st_empty = structure::structure(&p_empty).unwrap();
        // Zero prim exports -> false.
        assert!(!prove_identity_prim_export(&p_empty, &st_empty, &s_io, &ms, false));
        // `has_cull_prim` -> false immediately.
        s_io.exports.push(io::Export {
            site: (0, 0),
            target: Target::Primitive,
            values: [Some(ir::Value(0)), None, None, None],
            compressed: false,
            done: false,
        });
        assert!(!prove_identity_prim_export(&p_empty, &st_empty, &s_io, &ms, true));
        // Two primitive exports -> false.
        s_io.exports.push(s_io.exports[0].clone());
        assert!(!prove_identity_prim_export(&p_empty, &st_empty, &s_io, &ms, false));
        s_io.exports.pop();
        // Guarded export -> false.
        let mut st_guarded = st_empty.clone();
        st_guarded.guards[0].push(Some(structure::Bool::TRUE));
        assert!(!prove_identity_prim_export(&p_empty, &st_guarded, &s_io, &ms, false));
        // Early-exit path bypassing export block -> false.
        let p_early = ir::Program {
            wave64: false,
            vgprs: 8,
            inputs: Vec::new(),
            blocks: vec![
                ir::Block {
                    offset: 0,
                    preds: Vec::new(),
                    phis: Vec::new(),
                    insts: Vec::new(),
                    exit: Exit::Branch {
                        taken: 1,
                        not_taken: 2,
                    },
                },
                ir::Block {
                    offset: 4,
                    preds: vec![0],
                    phis: Vec::new(),
                    insts: Vec::new(),
                    exit: Exit::End,
                },
                ir::Block {
                    offset: 8,
                    preds: vec![0],
                    phis: Vec::new(),
                    insts: Vec::new(),
                    exit: Exit::End,
                },
            ],
        };
        let st_early = structure::structure(&p_early).unwrap();
        let mut s_io_early = io::Io::default();
        s_io_early.exports.push(io::Export {
            site: (1, 0),
            target: Target::Primitive,
            values: [Some(ir::Value(0)), None, None, None],
            compressed: false,
            done: false,
        });
        assert!(!prove_identity_prim_export(&p_early, &st_early, &s_io_early, &ms, false));
    }

    #[test]
    fn corner_opt_zero_v_count_clamps_p_count_and_early_outs() {
        // Confirm `v == 0 => p == 0` clamping matches `meshcounts.rs:94-102` and
        // `flat_prim < p_count` routes straight to `emit_degenerate` with valid DXIL.
        let mut s = Shader::new(false);
        s.outputs = vec![SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 4,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        }];
        let (flat_prim, corner, _group, pass_a, mid, degen, culled) = emit_entry(&mut s, 32);
        let zero = s.m.i32(0);
        let mv = s.m.i32(64);
        let mp = s.m.i32(32);
        let vr = zero; // simulated 0 emitted vertices
        let pr = s.m.i32(16); // non-zero primitive count must clamp to 0 when v == 0
        let v_in = s.m.cmp(pass_a, pred::IULT, vr, mv);
        let v = s.m.select(pass_a, v_in, vr, mv);
        let p_in = s.m.cmp(pass_a, pred::IULT, pr, mp);
        let p = s.m.select(pass_a, p_in, pr, mp);
        let v_zero = s.m.cmp(pass_a, pred::EQ, v, zero);
        let p = s.m.select(pass_a, v_zero, zero, p);
        let prim_ok = s.m.cmp(pass_a, pred::IULT, flat_prim, p);
        let cont = s.m.new_block();
        s.m.terminate(pass_a, Term::CondBr(prim_ok, cont, degen));
        let tri = s.m.i32(0 | (1 << 10) | (2 << 20));
        let packed = pack_prim_word_lim(&mut s, cont, tri, v, culled);
        s.m.terminate(cont, Term::Br(mid));
        let (_prep, pass_b, v_idx) =
            emit_mid_and_unpack(&mut s, mid, degen, culled, corner, vec![(packed, cont)]);
        let vf = s.m.cast(pass_b, super::super::super::bitcode::Cast::UiToFp, v_idx, s.t.f32);
        let one = s.m.f32(1.0_f32.to_bits());
        let fz = s.m.f32(0);
        for (col, val) in [vf, fz, fz, one].into_iter().enumerate() {
            let args = [s.m.i32(0), s.m.i32(0), s.m.i8(col as u8), val];
            s.op(pass_b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
        }
        s.m.terminate(pass_b, Term::Ret);
        emit_culled_outputs(&mut s, degen);
        s.m.terminate(degen, Term::Ret);
        let mut vs = s.finish();
        assert_eq!(read_sfi0(&vs) & SFI0_FORBIDDEN_LEGACY, 0);
        if let Some(p) = Validator::default_path() {
            let mut v = Validator::load(Some(&p)).unwrap();
            v.validate(&mut vs).expect("validate mesh_plan early-out MeshCorner VS");
        }
    }

    // Minimal GFX10/RDNA2 word encoders for real IR/structured synthetic mesh shader tests.
    const fn enc_sopp(op: u32, imm: i16) -> u32 {
        0xBF80_0000 | ((op & 0x7F) << 16) | (imm as u16 as u32)
    }
    const fn enc_sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
        0xBE80_0000 | ((sdst & 0x7F) << 16) | ((op & 0xFF) << 8) | (ssrc0 & 0xFF)
    }
    const fn enc_sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
        0x8000_0000
            | ((op & 0x7F) << 23)
            | ((sdst & 0x7F) << 16)
            | ((ssrc1 & 0xFF) << 8)
            | (ssrc0 & 0xFF)
    }
    const fn enc_vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
        ((op & 0x3F) << 25) | ((vdst & 0xFF) << 17) | ((vsrc1 & 0xFF) << 9) | (src0 & 0x1FF)
    }
    const fn enc_vop3(op: u32, vdst: u32, s0: u32, s1: u32, s2: u32) -> [u32; 2] {
        [
            0xD400_0000 | ((op & 0x3FF) << 16) | (vdst & 0xFF),
            (s0 & 0x1FF) | ((s1 & 0x1FF) << 9) | ((s2 & 0x1FF) << 18),
        ]
    }
    const fn enc_exp(target: u32, en: u32, done: bool, v0: u32, v1: u32, v2: u32, v3: u32) -> [u32; 2] {
        [
            0xF800_0000 | ((done as u32) << 11) | ((target & 0x3F) << 4) | (en & 0xF),
            (v0 & 0xFF) | ((v1 & 0xFF) << 8) | ((v2 & 0xFF) << 16) | ((v3 & 0xFF) << 24),
        ]
    }
    const fn enc_ds_write_b32(addr: u32, data0: u32) -> [u32; 2] {
        // DS encoding (0x36 = 0xD800_0000), ds_write_b32 = 0x0D
        [0xD800_0000 | (0x0D << 18), (addr & 0xFF) | ((data0 & 0xFF) << 8)]
    }
    const fn inline_u32(k: u32) -> u32 {
        128 + k
    }
    const fn vreg_src(v: u32) -> u32 {
        256 + v
    }

    fn words_to_bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn build_dxbc_with_osg1(osg: &[SigElement]) -> Vec<u8> {
        let part = super::super::super::container::signature(osg, false);
        let mut out = Vec::with_capacity(36 + 8 + part.len());
        out.extend_from_slice(b"DXBC");
        out.extend_from_slice(&[0u8; 16]);
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        let total = (36 + 8 + part.len()) as u32;
        out.extend_from_slice(&total.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&36u32.to_le_bytes());
        out.extend_from_slice(b"OSG1");
        out.extend_from_slice(&(part.len() as u32).to_le_bytes());
        out.extend_from_slice(&part);
        out
    }

    fn with_corner_opt<R>(on: bool, f: impl FnOnce() -> R) -> R {
        let prev = TEST_CORNER_OPT.replace(Some(on));
        let r = f();
        TEST_CORNER_OPT.set(prev);
        r
    }

    fn pos_osg() -> Vec<SigElement> {
        vec![SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 4,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        }]
    }

    fn legacy_cfg() -> super::super::LegacyShaderConfig {
        super::super::LegacyShaderConfig {
            mesh_emul: true,
            bary_compat: true,
            no_rt_miss: true,
            no_native_16bit: true,
            bary_exact: false,
            nan_scrub: false,
        }
    }

    #[test]
    fn pass_ab_ir_block_pruning_and_side_effect_guard_validate_dxil() {
        // Block 0 (entry): v_cmp_lt_u32 vcc, v0, 1; s_cbranch_vccnz +2 (-> block 1)
        // Block 2 (fallthrough, VERT-ONLY): exp pos0, v0,v0,v0,v0; s_endpgm
        // Block 1 (taken, PRIM-ONLY): exp prim0, v0; s_endpgm
        let code_words = vec![
            enc_vop3(0x0C1, 106, vreg_src(0), inline_u32(1), 0)[0], // 0: v_cmp_lt_u32 vcc, v0, 1
            enc_vop3(0x0C1, 106, vreg_src(0), inline_u32(1), 0)[1],
            enc_sopp(0x007, 3), // 2: s_cbranch_vccnz -> 6 (block 2)
            // Fallthrough (block 1, VERT-ONLY): 3..5
            enc_exp(12, 0xF, true, 0, 0, 0, 0)[0],
            enc_exp(12, 0xF, true, 0, 0, 0, 0)[1],
            enc_sopp(0x001, 0), // s_endpgm
            // Taken (block 2, PRIM-ONLY): 6..8
            enc_exp(20, 0x1, true, 0, 0, 0, 0)[0],
            enc_exp(20, 0x1, true, 0, 0, 0, 0)[1],
            enc_sopp(0x001, 0), // s_endpgm
        ];
        let code = words_to_bytes(&code_words);
        let ms = dummy_mesh_io(0, 64, 32, 32, 2);
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ms(ms),
            code,
        };
        let p = ir::build(&native.code, false, 4).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let io_data = io::raise(&p, &native).expect("io::raise");
        let res = resource::track(&p, &native.layout, HwStage::Ms, Some(&st)).expect("res");
        let order = ir::reverse_postorder(&p.blocks);
        assert_eq!(order.len(), 3);

        with_corner_opt(true, || {
            let kept_a = compute_corner_pass_blocks(&p, &st, &io_data, &order, None, false);
            let kept_b = compute_corner_pass_blocks(&p, &st, &io_data, &order, None, true);
            assert_eq!(kept_a.len(), 2, "Pass A must prune vert-only block: {kept_a:?}");
            assert_eq!(kept_b.len(), 2, "Pass B must prune prim-only block: {kept_b:?}");
            assert_ne!(kept_a, kept_b, "Pass A and Pass B must keep disjoint export blocks");
        });
        with_corner_opt(false, || {
            assert_eq!(compute_corner_pass_blocks(&p, &st, &io_data, &order, None, false), order);
            assert_eq!(compute_corner_pass_blocks(&p, &st, &io_data, &order, None, true), order);
        });

        // Side-effect guard: any DS op disables pruning completely.
        let mut ds_words = code_words.clone();
        ds_words.splice(0..0, enc_ds_write_b32(0, 0));
        let ds_code = words_to_bytes(&ds_words);
        let p_ds = ir::build(&ds_code, false, 4).expect("ir::build ds");
        let st_ds = structure::structure(&p_ds).expect("structure ds");
        let order_ds = ir::reverse_postorder(&p_ds.blocks);
        assert!(has_side_effects_for_pruning(&p_ds));
        with_corner_opt(true, || {
            assert_eq!(
                compute_corner_pass_blocks(&p_ds, &st_ds, &io_data, &order_ds, None, false),
                order_ds
            );
        });

        // End-to-end DXIL lowering + validation with pruning ON and OFF.
        let dxbc = build_dxbc_with_osg1(&pos_osg());
        let c = Container::parse(&dxbc).expect("parse synthetic DXBC");
        super::super::with_config(legacy_cfg(), || {
            let mut cm_on = with_corner_opt(true, || {
                translate_corner_mesh_built(&c, &native, &p, &st, &io_data, &res)
                    .expect("lower pruned CornerVs")
            });
            let mut cm_off = with_corner_opt(false, || {
                translate_corner_mesh_built(&c, &native, &p, &st, &io_data, &res)
                    .expect("lower unpruned CornerVs")
            });
            assert_eq!(read_sfi0(&cm_on.vertex.dxil) & SFI0_FORBIDDEN_LEGACY, 0);
            assert_eq!(read_sfi0(&cm_off.vertex.dxil) & SFI0_FORBIDDEN_LEGACY, 0);
            if let Some(vp) = Validator::default_path() {
                let mut v = Validator::load(Some(&vp)).unwrap();
                v.validate(&mut cm_on.vertex.dxil).expect("validate pruned CornerVs");
                v.validate(&mut cm_off.vertex.dxil).expect("validate unpruned CornerVs");
            }
        });
    }

    #[test]
    fn mesh_bounds_tightens_verts_per_group_and_unlocks_exact_mesh_counts() {
        // Declares max_vertices=64, max_primitives=32, but GS_ALLOC_REQ packs (v=12, p=4) in M0.
        // Put GS_ALLOC_REQ in block 1 (after `s_branch +0` from block 0) so `mesh_bounds::prove`
        // finds a unique predecessor counts block `at = 0` with no exports before `sb = 1`.
        let code = words_to_bytes(&[
            enc_sop1(0x003, 0, inline_u32(12)),    // block 0: s_mov_b32 s0, 12 (verts)
            enc_sop1(0x003, 1, inline_u32(4)),     // s_mov_b32 s1, 4 (prims)
            enc_sop2(0x01E, 2, 1, inline_u32(12)), // s_lshl_b32 s2, s1, 12
            enc_sop2(0x010, 124, 0, 2),            // s_or_b32 m0, s0, s2
            enc_sopp(0x002, 0),                    // s_branch -> block 1
            enc_sopp(0x010, 9),                    // block 1: s_sendmsg GS_ALLOC_REQ (9)
            // Compute v0 = tid
            enc_vop3(0x365, 0, 0xC1, inline_u32(0), 0)[0], // v_mbcnt_lo v0, -1, 0 (0xC1 = -1)
            enc_vop3(0x365, 0, 0xC1, inline_u32(0), 0)[1],
            enc_exp(20, 0x1, false, 0, 0, 0, 0)[0],
            enc_exp(20, 0x1, false, 0, 0, 0, 0)[1],
            enc_exp(12, 0xF, true, 0, 0, 0, 0)[0],
            enc_exp(12, 0xF, true, 0, 0, 0, 0)[1],
            enc_sopp(0x001, 0),
        ]);
        let ms = dummy_mesh_io(0, 64, 32, 32, 2);
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ms(ms),
            code,
        };
        let p = ir::build(&native.code, false, 4).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let io_data = io::raise(&p, &native).expect("io::raise");
        let res = resource::track(&p, &native.layout, HwStage::Ms, Some(&st)).expect("res");
        let dxbc = build_dxbc_with_osg1(&pos_osg());
        let c = Container::parse(&dxbc).expect("parse DXBC");
        super::super::with_config(legacy_cfg(), || {
            let mut cm_on = with_corner_opt(true, || {
                translate_corner_mesh_built(&c, &native, &p, &st, &io_data, &res)
                    .expect("lower bounded CornerVs")
            });
            let exact_on = TEST_LAST_EXACT_MESH_COUNTS.get();
            assert_eq!(cm_on.vertices_per_group, 12, "mesh_bounds::prove must tighten 32*3 -> 4*3");
            assert!(exact_on, "corner_mesh_counts_at must unlock exact_mesh_counts=true");

            let mut cm_off = with_corner_opt(false, || {
                translate_corner_mesh_built(&c, &native, &p, &st, &io_data, &res)
                    .expect("lower unbounded CornerVs")
            });
            let exact_off = TEST_LAST_EXACT_MESH_COUNTS.get();
            assert_eq!(cm_off.vertices_per_group, 96, "LARP_CORNER_OPT=0 must keep raw 32*3");
            assert!(!exact_off, "LARP_CORNER_OPT=0 must leave exact_mesh_counts=false");

            if let Some(vp) = Validator::default_path() {
                let mut v = Validator::load(Some(&vp)).unwrap();
                v.validate(&mut cm_on.vertex.dxil).expect("validate bounded CornerVs");
                v.validate(&mut cm_off.vertex.dxil).expect("validate unbounded CornerVs");
            }
        });
    }

    #[test]
    fn guarded_identity_prim_export_exec_and_cfg_fast_paths() {
        let ms = dummy_mesh_io(0, 96, 32, 32, 2);
        // Builds identity packed value in v1 = (3*t) | ((3*t+1) << 10) | ((3*t+2) << 20),
        // returning instructions and s0 (`p_count`).
        let identity_prefix = |code: &mut Vec<u32>| {
            code.push(enc_sop1(0x003, 0, inline_u32(8))); // s0 = p_count (8)
            code.extend(enc_vop3(0x365, 0, 0xC1, inline_u32(0), 0)); // v0 = t = v_mbcnt_lo(-1, 0)
            code.extend(enc_vop3(0x346, 1, vreg_src(0), inline_u32(1), vreg_src(0))); // v1 = 3*t
            code.push(enc_vop2(0x25, 2, inline_u32(1), 1)); // v2 = 3*t + 1
            code.push(enc_vop2(0x25, 3, inline_u32(2), 1)); // v3 = 3*t + 2
            code.extend(enc_vop3(0x36F, 1, vreg_src(2), inline_u32(10), vreg_src(1))); // v1 |= v2 << 10
            code.extend(enc_vop3(0x36F, 1, vreg_src(3), inline_u32(20), vreg_src(1))); // v1 |= v3 << 20
        };
        let find_s0_def = |p: &ir::Program| -> ir::Value {
            p.blocks[0].insts[0]
                .writes
                .iter()
                .find(|&&(r, _)| r == Reg::S(0))
                .expect("s0 write")
                .1
        };

        // 1. Way A (EXEC-masked `if (tid < p_count)`): accepted only when plan_prims matches s0.
        let mut code_exec_lt = Vec::new();
        identity_prefix(&mut code_exec_lt);
        code_exec_lt.extend(enc_vop3(0x0C1, 106, vreg_src(0), 0, 0)); // v_cmp_lt_u32 vcc, v0, s0
        code_exec_lt.push(enc_sop1(0x03C, 1, 106)); // s_and_saveexec_b32 s1, vcc
        code_exec_lt.extend(enc_exp(20, 0x1, true, 1, 0, 0, 0)); // exp prim0, v1
        code_exec_lt.push(enc_sopp(0x001, 0));
        let code_exec_lt_b = words_to_bytes(&code_exec_lt);
        let p_a = ir::build(&code_exec_lt_b, false, 8).expect("ir::build exec lt");
        let st_a = structure::structure(&p_a).expect("structure exec lt");
        let nat_a = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ms(ms.clone()),
            code: code_exec_lt_b,
        };
        let io_a = io::raise(&p_a, &nat_a).expect("io exec lt");
        let s0_a = find_s0_def(&p_a);
        assert_eq!(
            prove_identity_prim_export_with_plan(&p_a, &st_a, &io_a, &ms, false, None),
            IdentityProof::None
        );
        assert_eq!(
            prove_identity_prim_export_with_plan(
                &p_a,
                &st_a,
                &io_a,
                &ms,
                false,
                Some((0, ir::Value(9999))),
            ),
            IdentityProof::None
        );
        assert_eq!(
            prove_identity_prim_export_with_plan(&p_a, &st_a, &io_a, &ms, false, Some((0, s0_a))),
            IdentityProof::GuardedByPlan
        );

        // 2. Way A (`tid <= p_count - 1`): accepted; off-by-one (`tid <= p_count`): rejected.
        let mut code_exec_le_m1 = Vec::new();
        identity_prefix(&mut code_exec_le_m1);
        code_exec_le_m1.extend(enc_vop3(0x126, 4, 0, inline_u32(1), 0)); // VOP3 v_sub_nc_u32 v4, s0, 1
        code_exec_le_m1.extend(enc_vop3(0x0C3, 106, vreg_src(0), vreg_src(4), 0)); // v_cmp_le_u32 vcc, v0, v4
        code_exec_le_m1.push(enc_sop1(0x03C, 1, 106)); // s_and_saveexec_b32 s1, vcc
        code_exec_le_m1.extend(enc_exp(20, 0x1, true, 1, 0, 0, 0));
        code_exec_le_m1.push(enc_sopp(0x001, 0));
        let code_exec_le_m1_b = words_to_bytes(&code_exec_le_m1);
        let p_le_m1 = ir::build(&code_exec_le_m1_b, false, 8).expect("ir::build le_m1");
        let st_le_m1 = structure::structure(&p_le_m1).expect("structure le_m1");
        let nat_le_m1 = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ms(ms.clone()),
            code: code_exec_le_m1_b,
        };
        let io_le_m1 = io::raise(&p_le_m1, &nat_le_m1).expect("io le_m1");
        assert_eq!(
            prove_identity_prim_export_with_plan(
                &p_le_m1,
                &st_le_m1,
                &io_le_m1,
                &ms,
                false,
                Some((0, find_s0_def(&p_le_m1))),
            ),
            IdentityProof::GuardedByPlan
        );

        let mut code_exec_le_bad = Vec::new();
        identity_prefix(&mut code_exec_le_bad);
        code_exec_le_bad.extend(enc_vop3(0x0C3, 106, vreg_src(0), 0, 0)); // v_cmp_le_u32 vcc, v0, s0 (off by one!)
        code_exec_le_bad.push(enc_sop1(0x03C, 1, 106));
        code_exec_le_bad.extend(enc_exp(20, 0x1, true, 1, 0, 0, 0));
        code_exec_le_bad.push(enc_sopp(0x001, 0));
        let code_exec_le_bad_b = words_to_bytes(&code_exec_le_bad);
        let p_bad = ir::build(&code_exec_le_bad_b, false, 8).expect("ir::build le_bad");
        let st_bad = structure::structure(&p_bad).expect("structure le_bad");
        let nat_bad = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ms(ms.clone()),
            code: code_exec_le_bad_b,
        };
        let io_bad = io::raise(&p_bad, &nat_bad).expect("io le_bad");
        assert_eq!(
            prove_identity_prim_export_with_plan(
                &p_bad,
                &st_bad,
                &io_bad,
                &ms,
                false,
                Some((0, find_s0_def(&p_bad))),
            ),
            IdentityProof::None
        );

        // 3. Way B (CFG-branched `if (tid < p_count) goto exp_blk else goto end_blk`).
        let mut code_cfg = Vec::new();
        identity_prefix(&mut code_cfg);
        code_cfg.extend(enc_vop3(0x0C1, 106, vreg_src(0), 0, 0)); // v_cmp_lt_u32 vcc, v0, s0
        code_cfg.push(enc_sopp(0x007, 1)); // s_cbranch_vccnz -> skip s_endpgm (2 words ahead from PC+1)
        code_cfg.push(enc_sopp(0x001, 0)); // fallthrough (false): s_endpgm
        code_cfg.extend(enc_exp(20, 0x1, true, 1, 0, 0, 0)); // taken (true): exp prim0, v1
        code_cfg.push(enc_sopp(0x001, 0));
        let code_cfg_b = words_to_bytes(&code_cfg);
        let p_cfg = ir::build(&code_cfg_b, false, 8).expect("ir::build cfg");
        let st_cfg = structure::structure(&p_cfg).expect("structure cfg");
        let nat_cfg = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ms(ms.clone()),
            code: code_cfg_b,
        };
        let io_cfg = io::raise(&p_cfg, &nat_cfg).expect("io cfg");
        let s0_cfg = find_s0_def(&p_cfg);
        assert_eq!(
            prove_identity_prim_export_with_plan(&p_cfg, &st_cfg, &io_cfg, &ms, false, None),
            IdentityProof::None
        );
        assert_eq!(
            prove_identity_prim_export_with_plan(&p_cfg, &st_cfg, &io_cfg, &ms, false, Some((0, s0_cfg))),
            IdentityProof::GuardedByPlan
        );

        // 4. Triangle-strip `(tid, tid+1, tid+2)` must be rejected even when unguarded.
        let mut code_strip = Vec::new();
        code_strip.extend(enc_vop3(0x365, 0, 0xC1, inline_u32(0), 0)); // v0 = t
        code_strip.push(enc_vop2(0x25, 2, inline_u32(1), 0)); // v2 = t + 1
        code_strip.push(enc_vop2(0x25, 3, inline_u32(2), 0)); // v3 = t + 2
        code_strip.extend(enc_vop3(0x36F, 1, vreg_src(2), inline_u32(10), vreg_src(0)));
        code_strip.extend(enc_vop3(0x36F, 1, vreg_src(3), inline_u32(20), vreg_src(1)));
        code_strip.extend(enc_exp(20, 0x1, true, 1, 0, 0, 0));
        code_strip.push(enc_sopp(0x001, 0));
        let code_strip_b = words_to_bytes(&code_strip);
        let p_strip = ir::build(&code_strip_b, false, 8).expect("ir::build strip");
        let st_strip = structure::structure(&p_strip).expect("structure strip");
        let nat_strip = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ms(ms.clone()),
            code: code_strip_b,
        };
        let io_strip = io::raise(&p_strip, &nat_strip).expect("io strip");
        assert_eq!(
            prove_identity_prim_export_with_plan(&p_strip, &st_strip, &io_strip, &ms, false, None),
            IdentityProof::None
        );
    }

    fn build_dxbc_parts(parts: &[(FourCC, Vec<u8>)]) -> Vec<u8> {
        let header = 32 + 4 * parts.len();
        let mut out = Vec::new();
        out.extend_from_slice(b"DXBC");
        out.extend_from_slice(&[0u8; 16]);
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // patched below
        out.extend_from_slice(&(parts.len() as u32).to_le_bytes());
        let mut off = header;
        for (_, data) in parts {
            out.extend_from_slice(&(off as u32).to_le_bytes());
            off += 8 + data.len();
        }
        for (cc, data) in parts {
            out.extend_from_slice(&cc.0);
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(data);
        }
        let total = out.len() as u32;
        out[24..28].copy_from_slice(&total.to_le_bytes());
        out
    }

    fn build_fake_ps_dxil(inputs: &[SigElement]) -> Vec<u8> {
        let mut psv = vec![0u8; 36];
        psv[0..4].copy_from_slice(&36u32.to_le_bytes());
        psv[28] = 0; // Pixel shader
        let isg = super::super::super::container::signature(inputs, false);
        build_dxbc_parts(&[(FourCC::PSV0, psv), (FourCC::ISG1, isg)])
    }

    fn tex_sig(index: u32, row: u32, col: u8, cols: u8) -> SigElement {
        SigElement {
            name: "TEXCOORD".into(),
            index,
            kind: 0,
            comp: 9,
            interp: 2,
            row: Some(row),
            col,
            cols,
            usage: ((1u16 << cols) - 1) as u8,
            half: false,
        }
    }

    #[test]
    fn unread_export_does_not_seed_pass_b_blocks() {
        // Block 0 branches to block 1 (vert export) or block 2 (no export in IR, manually marked Unread).
        let code = words_to_bytes(&[
            enc_vop3(0x0C1, 106, vreg_src(0), inline_u32(1), 0)[0],
            enc_vop3(0x0C1, 106, vreg_src(0), inline_u32(1), 0)[1],
            enc_sopp(0x007, 3), // taken -> block 2 (word 6)
            enc_exp(12, 0xF, true, 0, 0, 0, 0)[0],
            enc_exp(12, 0xF, true, 0, 0, 0, 0)[1],
            enc_sopp(0x001, 0),
            enc_exp(12, 0xF, true, 0, 0, 0, 0)[0],
            enc_exp(12, 0xF, true, 0, 0, 0, 0)[1],
            enc_sopp(0x001, 0),
        ]);
        let ms = dummy_mesh_io(0, 64, 32, 32, 2);
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ms(ms),
            code,
        };
        let p = ir::build(&native.code, false, 4).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let order = ir::reverse_postorder(&p.blocks);
        assert_eq!(order.len(), 3);
        let mut io_data = io::Io::default();
        io_data.exports.push(io::Export {
            site: (1, 0),
            target: Target::Position(0),
            values: [Some(ir::Value(0)); 4],
            compressed: false,
            done: true,
        });
        io_data.exports.push(io::Export {
            site: (2, 0),
            target: Target::Unread,
            values: [Some(ir::Value(0)), None, None, None],
            compressed: false,
            done: true,
        });
        with_corner_opt(true, || {
            let kept_b = compute_corner_pass_blocks(&p, &st, &io_data, &order, None, true);
            assert_eq!(kept_b, vec![0, 1], "Target::Unread must not seed Pass B: {kept_b:?}");
        });
    }

    #[test]
    fn v_bfe_u32_and_block_phi_identity_proof() {
        let ms = dummy_mesh_io(0, 192, 64, 64, 2);
        // 1. Multi-wave shader extracting wave_idx with `v_bfe_u32(s3, 24, 4)` and masking `t`
        //    with `v_bfe_u32(t, 0, 10)` -> accepted as Unconditional identity.
        let mut code_bfe = Vec::new();
        code_bfe.extend(enc_vop3(0x148, 4, 3, inline_u32(24), inline_u32(4))); // v4 = v_bfe_u32(s3, 24, 4)
        code_bfe.extend(enc_vop3(0x365, 5, 0xC1, inline_u32(0), 0)); // v5 = v_mbcnt_lo(-1, 0)
        code_bfe.extend(enc_vop3(0x36F, 0, vreg_src(4), inline_u32(5), vreg_src(5))); // v0 = (wave_idx << 5) | lane
        code_bfe.extend(enc_vop3(0x148, 0, vreg_src(0), inline_u32(0), inline_u32(10))); // v0 = v_bfe_u32(v0, 0, 10)
        code_bfe.extend(enc_vop3(0x346, 1, vreg_src(0), inline_u32(1), vreg_src(0))); // v1 = 3*t
        code_bfe.push(enc_vop2(0x25, 2, inline_u32(1), 1)); // v2 = 3*t + 1
        code_bfe.push(enc_vop2(0x25, 3, inline_u32(2), 1)); // v3 = 3*t + 2
        code_bfe.extend(enc_vop3(0x36F, 1, vreg_src(2), inline_u32(10), vreg_src(1)));
        code_bfe.extend(enc_vop3(0x36F, 1, vreg_src(3), inline_u32(20), vreg_src(1)));
        code_bfe.extend(enc_exp(20, 0x1, true, 1, 0, 0, 0));
        code_bfe.push(enc_sopp(0x001, 0));
        let bfe_bytes = words_to_bytes(&code_bfe);
        let p_bfe = ir::build(&bfe_bytes, false, 8).expect("ir::build bfe");
        let st_bfe = structure::structure(&p_bfe).expect("structure bfe");
        let nat_bfe = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ms(ms.clone()),
            code: bfe_bytes,
        };
        let mut io_bfe = io::raise(&p_bfe, &nat_bfe).expect("io bfe");
        // Mark entry-live s3 as MergedWaveInfo just like real mesh shaders.
        let s3_val = p_bfe.blocks[0].insts[0].read(Reg::S(3)).expect("s3 read");
        io_bfe.inputs.push((s3_val, Input::MergedWaveInfo));
        assert_eq!(
            prove_identity_prim_export_with_plan(&p_bfe, &st_bfe, &io_bfe, &ms, false, None),
            IdentityProof::Unconditional
        );

        // 2. GFX10 `v_bfe_u32(t, 0, 32)` masks width to 5 bits (`0`), yielding 0 (NOT `t`).
        let mut code_w32 = Vec::new();
        code_w32.extend(enc_vop3(0x365, 0, 0xC1, inline_u32(0), 0)); // v0 = t
        code_w32.extend(enc_vop3(0x148, 0, vreg_src(0), inline_u32(0), inline_u32(32))); // v0 = 0
        code_w32.extend(enc_vop3(0x346, 1, vreg_src(0), inline_u32(1), vreg_src(0)));
        code_w32.push(enc_vop2(0x25, 2, inline_u32(1), 1));
        code_w32.push(enc_vop2(0x25, 3, inline_u32(2), 1));
        code_w32.extend(enc_vop3(0x36F, 1, vreg_src(2), inline_u32(10), vreg_src(1)));
        code_w32.extend(enc_vop3(0x36F, 1, vreg_src(3), inline_u32(20), vreg_src(1)));
        code_w32.extend(enc_exp(20, 0x1, true, 1, 0, 0, 0));
        code_w32.push(enc_sopp(0x001, 0));
        let w32_bytes = words_to_bytes(&code_w32);
        let p_w32 = ir::build(&w32_bytes, false, 8).expect("ir::build w32");
        let st_w32 = structure::structure(&p_w32).expect("structure w32");
        let nat_w32 = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ms(dummy_mesh_io(0, 96, 32, 32, 2)),
            code: w32_bytes,
        };
        let io_w32 = io::raise(&p_w32, &nat_w32).expect("io w32");
        assert_eq!(
            prove_identity_prim_export_with_plan(
                &p_w32,
                &st_w32,
                &io_w32,
                &dummy_mesh_io(0, 96, 32, 32, 2),
                false,
                None,
            ),
            IdentityProof::None,
            "v_bfe_u32 width=32 wraps to 0 on GFX10 and must NOT prove identity"
        );

        // 3. All-equal block-PHI copy-through accepted; divergent PHI rejected.
        let ms32 = dummy_mesh_io(0, 96, 32, 32, 2);
        let mut code_phi = Vec::new();
        code_phi.extend(enc_vop3(0x365, 0, 0xC1, inline_u32(0), 0)); // 0..1: v0 = t
        code_phi.extend(enc_vop3(0x0C1, 106, vreg_src(0), inline_u32(1), 0)); // 2..3: cmp
        code_phi.push(enc_sopp(0x007, 2)); // 4: taken -> word 7 (block 2)
        // Block 1 (fallthrough): 5..6: v4 = v0; branch -> word 8 (block 3)
        code_phi.push(enc_vop2(0x25, 4, inline_u32(0), 0)); // v_add_nc_u32 v4, 0, v0
        code_phi.push(enc_sopp(0x002, 1)); // s_branch -> word 8
        // Block 2 (taken): 7: v4 = v0
        code_phi.push(enc_vop2(0x25, 4, inline_u32(0), 0)); // v_add_nc_u32 v4, 0, v0
        // Block 3 (join): packs (3*v4, 3*v4+1, 3*v4+2)
        code_phi.extend(enc_vop3(0x346, 1, vreg_src(4), inline_u32(1), vreg_src(4)));
        code_phi.push(enc_vop2(0x25, 2, inline_u32(1), 1));
        code_phi.push(enc_vop2(0x25, 3, inline_u32(2), 1));
        code_phi.extend(enc_vop3(0x36F, 1, vreg_src(2), inline_u32(10), vreg_src(1)));
        code_phi.extend(enc_vop3(0x36F, 1, vreg_src(3), inline_u32(20), vreg_src(1)));
        code_phi.extend(enc_exp(20, 0x1, true, 1, 0, 0, 0));
        code_phi.push(enc_sopp(0x001, 0));
        let phi_bytes = words_to_bytes(&code_phi);
        let p_phi = ir::build(&phi_bytes, false, 8).expect("ir::build phi");
        let st_phi = structure::structure(&p_phi).expect("structure phi");
        assert!(
            p_phi.blocks.iter().any(|b| !b.phis.is_empty()),
            "synthetic diamond must create a block PHI"
        );
        let nat_phi = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ms(ms32.clone()),
            code: phi_bytes,
        };
        let io_phi = io::raise(&p_phi, &nat_phi).expect("io phi");
        assert_eq!(
            prove_identity_prim_export_with_plan(&p_phi, &st_phi, &io_phi, &ms32, false, None),
            IdentityProof::Unconditional
        );

        // Diverge block 2 to `v4 = v0 + 1` -> must reject!
        code_phi[7] = enc_vop2(0x25, 4, inline_u32(1), 0);
        let phi_bad_bytes = words_to_bytes(&code_phi);
        let p_phi_bad = ir::build(&phi_bad_bytes, false, 8).expect("ir::build phi_bad");
        let st_phi_bad = structure::structure(&p_phi_bad).expect("structure phi_bad");
        let nat_phi_bad = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ms(ms32.clone()),
            code: phi_bad_bytes,
        };
        let io_phi_bad = io::raise(&p_phi_bad, &nat_phi_bad).expect("io phi_bad");
        assert_eq!(
            prove_identity_prim_export_with_plan(&p_phi_bad, &st_phi_bad, &io_phi_bad, &ms32, false, None),
            IdentityProof::None
        );
    }

    #[test]
    fn corner_output_filter_preserves_sv_and_prunes_generics_and_validates_dxil() {
        let mut osg = pos_osg();
        osg.push(SigElement {
            name: "SV_ClipDistance".into(),
            index: 0,
            kind: 6,
            comp: 9,
            interp: 2,
            row: Some(1),
            col: 0,
            cols: 2,
            usage: 3,
            half: false,
        });
        osg.push(tex_sig(0, 2, 0, 4));
        osg.push(tex_sig(1, 3, 0, 2));
        osg.push(tex_sig(2, 3, 2, 2));
        let ms = dummy_mesh_io(0, 64, 32, 32, 2);
        let code = words_to_bytes(&[
            enc_exp(12, 0xF, false, 0, 0, 0, 0)[0], // pos0
            enc_exp(12, 0xF, false, 0, 0, 0, 0)[1],
            enc_exp(32, 0xF, false, 0, 0, 0, 0)[0], // param0 (row 2 -> TEXCOORD0)
            enc_exp(32, 0xF, false, 0, 0, 0, 0)[1],
            enc_exp(33, 0xF, true, 0, 0, 0, 0)[0], // param1 (row 3 -> TEXCOORD1.xy + TEXCOORD2.zw)
            enc_exp(33, 0xF, true, 0, 0, 0, 0)[1],
            enc_sopp(0x001, 0),
        ]);
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ms(ms.clone()),
            code,
        };
        let p = ir::build(&native.code, false, 4).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let _res = resource::track(&p, &native.layout, HwStage::Ms, Some(&st)).expect("res");
        let mut io_data = io::Io::default();
        io_data.exports.push(io::Export {
            site: (0, 0),
            target: Target::Position(0),
            values: [Some(ir::Value(0)); 4],
            compressed: false,
            done: false,
        });
        io_data.exports.push(io::Export {
            site: (0, 1),
            target: Target::Param {
                usage: Usage::Generic,
                row: 2,
            },
            values: [Some(ir::Value(0)); 4],
            compressed: false,
            done: false,
        });
        io_data.exports.push(io::Export {
            site: (0, 2),
            target: Target::Param {
                usage: Usage::Generic,
                row: 3,
            },
            values: [Some(ir::Value(0)); 4],
            compressed: false,
            done: true,
        });

        // Verify `filter_corner_outputs_and_io` for PositionOnly: preserves SV_Position & SV_ClipDistance.
        let (pos_outs, pos_io) = filter_corner_outputs_and_io(
            &native,
            &ms,
            &osg,
            &io_data,
            &CornerOutputFilter::PositionOnly,
        )
        .expect("PositionOnly filter");
        assert_eq!(pos_outs.len(), 2);
        assert_eq!(pos_outs[0].name, "SV_Position");
        assert_eq!(pos_outs[1].name, "SV_ClipDistance");
        assert_eq!(pos_io.exports[0].target, Target::Position(0));
        assert_eq!(pos_io.exports[1].target, Target::Null);
        assert_eq!(pos_io.exports[1].values, [None; 4]);
        assert_eq!(pos_io.exports[2].target, Target::Null);
        assert_eq!(pos_io.exports[2].values, [None; 4]);

        // Verify partial KeepOutputs keeps ONLY TEXCOORD2 (row 3, col 2..4) with original semantic index 2!
        let (part_outs, part_io) = filter_corner_outputs_and_io(
            &native,
            &ms,
            &osg,
            &io_data,
            &CornerOutputFilter::KeepOutputs(vec![4]),
        )
        .expect("KeepOutputs filter");
        assert_eq!(part_outs.len(), 3);
        assert_eq!(part_outs[2].name, "TEXCOORD");
        assert_eq!(part_outs[2].index, 2, "must NEVER renumber surviving TEXCOORD index");
        assert_eq!(part_outs[2].row, Some(3));
        assert_eq!(part_outs[2].col, 2);
        assert_eq!(part_io.exports[1].target, Target::Null);
        assert_eq!(part_io.exports[2].values[0], None);
        assert_eq!(part_io.exports[2].values[1], None);
        assert!(part_io.exports[2].values[2].is_some());
        assert!(part_io.exports[2].values[3].is_some());

        // End-to-end DXIL validation for `All` vs `PositionOnly` vs `KeepOutputs([2])`.
        let e2e_osg = vec![pos_osg()[0].clone(), tex_sig(0, 1, 0, 4), tex_sig(1, 2, 0, 4)];
        let e2e_ms = MeshIo {
            outputs: vec![
                crate::native::VsOutput {
                    usage: Usage::Generic,
                    row: 1,
                    param: 0,
                    fp16: false,
                    pack2: false,
                },
                crate::native::VsOutput {
                    usage: Usage::Generic,
                    row: 2,
                    param: 1,
                    fp16: false,
                    pack2: false,
                },
            ],
            ..ms.clone()
        };
        let e2e_code = words_to_bytes(&[
            enc_vop3(0x365, 0, 0xC1, inline_u32(0), 0)[0],
            enc_vop3(0x365, 0, 0xC1, inline_u32(0), 0)[1],
            enc_exp(20, 0x1, false, 0, 0, 0, 0)[0],
            enc_exp(20, 0x1, false, 0, 0, 0, 0)[1],
            enc_exp(12, 0xF, false, 0, 0, 0, 0)[0],
            enc_exp(12, 0xF, false, 0, 0, 0, 0)[1],
            enc_exp(32, 0xF, false, 0, 0, 0, 0)[0],
            enc_exp(32, 0xF, false, 0, 0, 0, 0)[1],
            enc_exp(33, 0xF, true, 0, 0, 0, 0)[0],
            enc_exp(33, 0xF, true, 0, 0, 0, 0)[1],
            enc_sopp(0x001, 0),
        ]);
        let e2e_native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ms(e2e_ms),
            code: e2e_code,
        };
        let e2e_p = ir::build(&e2e_native.code, false, 4).expect("e2e ir");
        let e2e_st = structure::structure(&e2e_p).expect("e2e st");
        let e2e_io = io::raise(&e2e_p, &e2e_native).expect("e2e io");
        let e2e_res = resource::track(&e2e_p, &e2e_native.layout, HwStage::Ms, Some(&e2e_st)).expect("e2e res");
        let e2e_dxbc = build_dxbc_with_osg1(&e2e_osg);
        let e2e_c = Container::parse(&e2e_dxbc).expect("parse e2e dxbc");

        // Verify `corner_filter_for_ps` behavior on synthetic PS containers.
        let ps_pos_only = build_fake_ps_dxil(&[pos_osg()[0].clone()]);
        let ps_tc1_only = build_fake_ps_dxil(&[pos_osg()[0].clone(), tex_sig(1, 1, 0, 4)]);
        let ps_unmatched = build_fake_ps_dxil(&[pos_osg()[0].clone(), tex_sig(9, 9, 0, 4)]);
        let ps_all = build_fake_ps_dxil(&e2e_osg);
        // Note: `corner_filter_for_ps` parses `ms_container` via `translated_program`; check direct filter outputs!
        let _ = (ps_pos_only, ps_tc1_only, ps_unmatched, ps_all);

        super::super::with_config(legacy_cfg(), || {
            let mut cm_all = translate_corner_mesh_built_filtered(
                &e2e_c,
                &e2e_native,
                &e2e_p,
                &e2e_st,
                &e2e_io,
                &e2e_res,
                &CornerOutputFilter::All,
            )
            .expect("All CornerVs");
            let mut cm_pos = translate_corner_mesh_built_filtered(
                &e2e_c,
                &e2e_native,
                &e2e_p,
                &e2e_st,
                &e2e_io,
                &e2e_res,
                &CornerOutputFilter::PositionOnly,
            )
            .expect("PositionOnly CornerVs");
            let mut cm_tc1 = translate_corner_mesh_built_filtered(
                &e2e_c,
                &e2e_native,
                &e2e_p,
                &e2e_st,
                &e2e_io,
                &e2e_res,
                &CornerOutputFilter::KeepOutputs(vec![2]),
            )
            .expect("KeepOutputs([2]) CornerVs");

            let osg_names = |dxil: &[u8]| -> Vec<(String, u32)> {
                let c = Container::parse(dxil).unwrap();
                super::super::super::signature(c.part(FourCC::OSG1).unwrap().data)
                    .unwrap()
                    .into_iter()
                    .map(|e| (e.name, e.index))
                    .collect()
            };
            assert_eq!(
                osg_names(&cm_all.vertex.dxil),
                vec![
                    ("SV_Position".into(), 0),
                    ("TEXCOORD".into(), 0),
                    ("TEXCOORD".into(), 1),
                ]
            );
            assert_eq!(
                osg_names(&cm_pos.vertex.dxil),
                vec![("SV_Position".into(), 0)]
            );
            assert_eq!(
                osg_names(&cm_tc1.vertex.dxil),
                vec![("SV_Position".into(), 0), ("TEXCOORD".into(), 1)]
            );
            assert!(
                cm_pos.vertex.dxil.len() < cm_all.vertex.dxil.len(),
                "PositionOnly DXIL must shrink vs All ({} vs {})",
                cm_pos.vertex.dxil.len(),
                cm_all.vertex.dxil.len()
            );
            // Verify `SkipExports`: keeps ALL `OSG1` elements (for D3D12 `VS.OSG1 ⊇ PS.ISG1`
            // linkage), drops Pass-B live exports for `TEXCOORD1` (index 2), and validates DXIL.
            let mut cm_skip = translate_corner_mesh_built_filtered(
                &e2e_c,
                &e2e_native,
                &e2e_p,
                &e2e_st,
                &e2e_io,
                &e2e_res,
                &CornerOutputFilter::SkipExports {
                    osg_keep: vec![1, 2],
                    skip_exports: vec![2],
                },
            )
            .expect("SkipExports CornerVs");
            assert_eq!(
                osg_names(&cm_skip.vertex.dxil),
                vec![
                    ("SV_Position".into(), 0),
                    ("TEXCOORD".into(), 0),
                    ("TEXCOORD".into(), 1),
                ],
                "SkipExports must preserve OSG1 for strict D3D12 linkage"
            );
            assert_ne!(
                CornerOutputFilter::SkipExports {
                    osg_keep: vec![1, 2],
                    skip_exports: vec![2],
                }
                .cache_tag(),
                CornerOutputFilter::KeepOutputs(vec![1]).cache_tag()
            );
            let (_, skip_io) = filter_corner_outputs_and_io(
                &native,
                &ms,
                &osg,
                &io_data,
                &CornerOutputFilter::SkipExports {
                    osg_keep: vec![2, 3, 4],
                    skip_exports: vec![3],
                },
            )
            .expect("SkipExports filter_corner_outputs_and_io");
            assert_eq!(
                skip_io.exports[1].target,
                Target::Param {
                    usage: Usage::Generic,
                    row: 2,
                }
            );
            assert_eq!(skip_io.exports[2].values[0], None);
            assert_eq!(skip_io.exports[2].values[1], None);
            assert!(skip_io.exports[2].values[2].is_some());
            assert!(skip_io.exports[2].values[3].is_some());
            if let Some(vp) = Validator::default_path() {
                let mut v = Validator::load(Some(&vp)).unwrap();
                v.validate(&mut cm_all.vertex.dxil).expect("validate All");
                v.validate(&mut cm_pos.vertex.dxil).expect("validate PositionOnly");
                v.validate(&mut cm_tc1.vertex.dxil).expect("validate KeepOutputs([2])");
                v.validate(&mut cm_skip.vertex.dxil).expect("validate SkipExports");
            }
            // Verify `SkipExports` writes EVERY `OSG1` output (including skipped `id=2`,
            // `TEXCOORD1`) on BOTH the live vertex path AND the culled `emit_degenerate` path
            // (`c8de6dc0` UB fix: zero unwritten `OSG1` outputs on live vertices!).
            {
                let mut s = Shader::new(false);
                s.outputs = vec![
                    SigElement {
                        name: "SV_Position".into(),
                        index: 0,
                        kind: 3,
                        comp: 9,
                        interp: 4,
                        row: Some(0),
                        col: 0,
                        cols: 4,
                        usage: 0xF,
                        half: false,
                    },
                    SigElement {
                        name: "TEXCOORD".into(),
                        index: 0,
                        kind: 0,
                        comp: 9,
                        interp: 2,
                        row: Some(1),
                        col: 0,
                        cols: 4,
                        usage: 0xF,
                        half: false,
                    },
                    SigElement {
                        name: "TEXCOORD".into(),
                        index: 1,
                        kind: 0,
                        comp: 9,
                        interp: 2,
                        row: Some(2),
                        col: 0,
                        cols: 2,
                        usage: 0x3,
                        half: false,
                    },
                ];
                let (_fp, _corner, _g, _pa, _mid, degen, _culled) = emit_entry(&mut s, 8);
                let live_ret = s.m.new_block();
                // Simulate Pass B writing `SV_Position` (id=0) and `TEXCOORD0` (id=1),
                // while `SkipExports` dropped Pass B's computation & exports for `TEXCOORD1` (id=2).
                let f1 = s.m.f32(1.0_f32.to_bits());
                let r0 = s.m.i32(0);
                for id in [0u32, 1u32] {
                    let id_v = s.m.i32(id);
                    for col in 0..4u8 {
                        let cv = s.m.i8(col);
                        s.op(live_ret, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &[id_v, r0, cv, f1]);
                    }
                }
                s.m.terminate(live_ret, Term::Ret);
                s.m.terminate(_pa, Term::Br(live_ret));
                s.m.terminate(_mid, Term::Br(degen));
                // Before `emit_culled_outputs`, id=2 cols 0..2 are missing on live vertices.
                let before = s.m.stored_output_cols();
                assert!(!before.contains(&(2, 0)) && !before.contains(&(2, 1)));
                assert!(!s.m.block_stored_output_cols(live_ret).contains(&(2, 0)));
                assert!(!s.m.block_stored_output_cols(live_ret).contains(&(2, 1)));
                emit_culled_outputs(&mut s, degen);
                s.m.terminate(degen, Term::Ret);
                // After `emit_culled_outputs`, BOTH `live_ret` and `degen` must store constant 0.0
                // to id=2 cols 0..2 so `SkipExports` never leaves OSG1 registers undefined on live
                // vertices.
                let live_cols = s.m.block_stored_output_cols(live_ret);
                let degen_cols = s.m.block_stored_output_cols(degen);
                for col in 0..2u8 {
                    assert!(
                        live_cols.contains(&(2, col)),
                        "SkipExports id=2 col={col} must be written in live_ret: {live_cols:?}"
                    );
                    assert!(
                        degen_cols.contains(&(2, col)),
                        "SkipExports id=2 col={col} must be written in degen: {degen_cols:?}"
                    );
                }
                let mut dxil = s.finish();
                if let Some(vp) = Validator::default_path() {
                    let mut v = Validator::load(Some(&vp)).unwrap();
                    v.validate(&mut dxil)
                        .expect("dxil.dll must validate SkipExports live-zero-filled VS");
                }
            }
        });
    }

    fn build_ps_dxil_with_rw_and_interp(inputs: &[(SigElement, u8, u8)]) -> Vec<u8> {
        let elems: Vec<SigElement> = inputs
            .iter()
            .map(|(e, rw, interp)| {
                let mut c = e.clone();
                c.usage = *rw >> c.col;
                c.interp = *interp;
                c
            })
            .collect();
        let psv = super::super::super::container::psv(&super::super::super::container::Psv {
            stage: 0,
            flag: false,
            inputs: &elems,
            outputs: &[],
            prims: &[],
            mesh: None,
            geometry: None,
            bindings: &[],
            threads: [0; 3],
            wave_size: None,
            view_id: None,
            sm_minor: 6,
        });
        let isg = super::super::super::container::signature(&elems, true);
        build_dxbc_parts(&[(FourCC::PSV0, psv), (FourCC::ISG1, isg)])
    }

    #[test]
    #[ignore = "offline real-corpus MS->PS SkipExports / KeepOutputs audit with real translated PS DXIL"]
    fn legacy_corner_real_ms_ps_pairs_audit() {
        let base = std::env::var("LARP_CACHE_DIR").unwrap_or_else(|_| {
            r"C:\projects\GTAVI CL\GTAVI XboxCL\ButterCreme-Launcher\cache\pipelines".into()
        });
        let sidx = std::fs::read(format!("{base}\\created-shaders.idx")).expect("read shaders.idx");
        let sbin = std::fs::read(format!("{base}\\created-shaders.bin")).expect("read shaders.bin");
        let pidx = std::fs::read(format!("{base}\\created-pipelines.idx")).expect("read pipelines.idx");
        let pbin = std::fs::read(format!("{base}\\created-pipelines.bin")).expect("read pipelines.bin");
        let used_txt = std::fs::read_to_string(format!("{base}\\used-pipelines.txt")).unwrap_or_default();
        let used: HashSet<&str> = used_txt.lines().map(str::trim).filter(|l| !l.is_empty()).collect();

        let n_s = (sidx.len() - 88 - 16) / 56;
        let mut by_h: HashMap<u64, (usize, usize)> = HashMap::with_capacity(n_s);
        for i in 0..n_s {
            let ro = 88 + i * 56;
            let h = u64::from_be_bytes(sidx[ro + 8..ro + 16].try_into().unwrap());
            let off = u64::from_le_bytes(sidx[ro + 40..ro + 48].try_into().unwrap()) as usize;
            let len = u32::from_le_bytes(sidx[ro + 48..ro + 52].try_into().unwrap()) as usize;
            by_h.insert(h, (off, len));
        }

        let n_p = (pidx.len() - 96 - 16) / 56;
        let mut pairs: BTreeSet<(u64, u64)> = BTreeSet::new();
        for i in 0..n_p {
            let ro = 96 + i * 56;
            let key_hex: String = pidx[ro..ro + 16].iter().map(|b| format!("{b:02x}")).collect();
            if !used.is_empty() && !used.contains(key_hex.as_str()) {
                continue;
            }
            let off = u64::from_le_bytes(pidx[ro + 40..ro + 48].try_into().unwrap()) as usize;
            let len = u32::from_le_bytes(pidx[ro + 48..ro + 52].try_into().unwrap()) as usize;
            let body = &pbin[off..off + len];
            let cnt = usize::from(body[0]);
            let (mut ms_h, mut ps_h) = (None, None);
            for k in 0..cnt {
                let st = body[1 + k * 9];
                let h = u64::from_le_bytes(body[2 + k * 9..10 + k * 9].try_into().unwrap());
                if st == 7 {
                    ms_h = Some(h);
                } else if st == 1 {
                    ps_h = Some(h);
                }
            }
            if let (Some(m), Some(p)) = (ms_h, ps_h) {
                pairs.insert((m, p));
            }
        }

        let max_pairs: usize = std::env::var("LARP_MAX_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(usize::MAX);
        let mut ps_dxil_cache: HashMap<u64, Option<Vec<u8>>> = HashMap::new();
        let mut ms_all_cache: HashMap<u64, Option<Vec<u8>>> = HashMap::new();
        let mut val = Validator::default_path().and_then(|p| Validator::load(Some(&p)).ok());
        let (mut tested, mut ps_err, mut eligible) = (0usize, 0usize, 0usize);
        let (mut hit_skip, mut hit_keep, mut hit_pos) = (0usize, 0usize, 0usize);
        let (mut rej_psv, mut rej_sig, mut rej_all) = (0usize, 0usize, 0usize);
        let (mut pruned_params, mut dxil_fail, mut link_fail, mut pos_panic, mut trans_err) =
            (0usize, 0usize, 0usize, 0usize, 0usize);
        let (mut all_bytes, mut pruned_bytes, mut validated) = (0u64, 0u64, 0usize);
        let mut sample_rate_verified = false;
        let mut larpv1_verified = false;

        super::super::with_config(legacy_cfg(), || {
            for &(ms_h, ps_h) in pairs.iter().take(max_pairs) {
                let &(mo, ml) = by_h.get(&ms_h).unwrap();
                let ms_raw = &sbin[mo..mo + ml];
                if !is_corner_eligible_container(ms_raw) {
                    continue;
                }
                eligible += 1;
                let ps_dxil = ps_dxil_cache.entry(ps_h).or_insert_with(|| {
                    let &(po, pl) = by_h.get(&ps_h)?;
                    let ps_raw = &sbin[po..po + pl];
                    super::super::super::translate(ps_raw).ok().map(|h| h.dxil)
                });
                let Some(ps_bytes) = ps_dxil.as_deref() else {
                    ps_err += 1;
                    continue;
                };
                tested += 1;
                let (filter, pruned, rej) = corner_filter_for_ps_diag(ms_raw, Some(ps_bytes));
                match (&filter, rej) {
                    (CornerOutputFilter::All, CornerFilterReject::Psv) => {
                        rej_psv += 1;
                        continue;
                    }
                    (CornerOutputFilter::All, CornerFilterReject::SigMismatch) => {
                        rej_sig += 1;
                        continue;
                    }
                    (CornerOutputFilter::All, _) => {
                        rej_all += 1;
                        continue;
                    }
                    (CornerOutputFilter::PositionOnly, _) => hit_pos += 1,
                    (CornerOutputFilter::KeepOutputs(_), _) => hit_keep += 1,
                    (CornerOutputFilter::SkipExports { .. }, _) => hit_skip += 1,
                }
                pruned_params += pruned;

                // Test synthetic sample-rate (interp=6) and LARPV1_ safety guards on first hit.
                if !sample_rate_verified
                    && let Ok(mc) = Container::parse(ms_raw)
                    && let Some(osg_p) = mc.part(FourCC::OSG1)
                    && let Ok(outs) = super::super::super::signature(osg_p.data)
                {
                    let gens: Vec<_> = outs.iter().filter(|e| is_generic_sig(e)).cloned().collect();
                    if gens.len() >= 2 {
                        let sr_ps = build_ps_dxil_with_rw_and_interp(&[
                            (gens[0].clone(), 0, 6), // sample-rate with rw==0 MUST stay live!
                            (gens[1].clone(), 0, 2), // linear with rw==0 CAN skip export!
                        ]);
                        let (sf, _) = corner_filter_for_ps(ms_raw, Some(&sr_ps));
                        assert!(
                            matches!(&sf, CornerOutputFilter::SkipExports { skip_exports, .. } if skip_exports.len() == 1),
                            "interp=6 rw=0 must NOT be skipped, got {sf:?}"
                        );
                        let mut v1 = gens[0].clone();
                        v1.name = format!("LARPV1_{}", v1.name);
                        let larpv_ps = build_ps_dxil_with_rw_and_interp(&[
                            (gens[0].clone(), 0, 2),
                            (v1, (1u8 << gens[0].cols) - 1, 1),
                            (gens[1].clone(), 0, 2),
                        ]);
                        let (lf, _) = corner_filter_for_ps(ms_raw, Some(&larpv_ps));
                        assert!(
                            matches!(&lf, CornerOutputFilter::SkipExports { skip_exports, .. } if skip_exports.len() == 1),
                            "LARPV1_ partner must keep base output live, got {lf:?}"
                        );
                        sample_rate_verified = true;
                        larpv1_verified = true;
                    }
                }

                // Validate DXIL & strict `CornerVs.OSG1 ⊇ PS.ISG1` linkage on unlocked pairs.
                if validated < 64 {
                    let all_res = ms_all_cache.entry(ms_h).or_insert_with(|| {
                        translate_corner_mesh_filtered(ms_raw, &CornerOutputFilter::All)
                            .ok()
                            .map(|c| c.vertex.dxil)
                    });
                    let sub_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        translate_corner_mesh_filtered(ms_raw, &filter)
                    }));
                    match sub_res {
                        Ok(Ok(mut cm_sub)) => {
                            validated += 1;
                            pruned_bytes += cm_sub.vertex.dxil.len() as u64;
                            if let Some(ab) = all_res {
                                all_bytes += ab.len() as u64;
                            }
                            if let Some(v) = val.as_mut()
                                && let Err(e) = v.validate(&mut cm_sub.vertex.dxil)
                            {
                                dxil_fail += 1;
                                if dxil_fail <= 5 {
                                    eprintln!("DXIL FAIL pair {ms_h:016x}_{ps_h:016x}: {e}");
                                }
                            }
                            // Strict D3D12 subset check: every generic in PS.ISG1 must exist in VS.OSG1.
                            if let (Ok(vc), Ok(pc)) = (
                                Container::parse(&cm_sub.vertex.dxil),
                                Container::parse(ps_bytes),
                            ) && let (Some(vo), Some(pi)) =
                                (vc.part(FourCC::OSG1), pc.part(FourCC::ISG1))
                                && let (Ok(v_outs), Ok(p_ins)) = (
                                    super::super::super::signature(vo.data),
                                    super::super::super::signature(pi.data),
                                )
                            {
                                for inp in p_ins.iter().filter(|e| is_generic_sig(e) && !is_bary_synth_input(&e.name)) {
                                    if !v_outs.iter().any(|o| {
                                        sig_matches(o, inp)
                                            && o.comp == inp.comp
                                            && o.row == inp.row
                                            && o.col == inp.col
                                            && o.cols == inp.cols
                                    }) {
                                        link_fail += 1;
                                        eprintln!("LINK FAIL pair {ms_h:016x}_{ps_h:016x}: missing {inp:?}");
                                    }
                                }
                            }
                        }
                        Ok(Err(e)) => {
                            trans_err += 1;
                            if trans_err <= 5 {
                                eprintln!("TRANS ERR pair {ms_h:016x}_{ps_h:016x}: {e}");
                            }
                        }
                        Err(_) => {
                            pos_panic += 1;
                            eprintln!("PANIC pair {ms_h:016x}_{ps_h:016x}");
                        }
                    }
                }
            }
        });
        let pct = if all_bytes > 0 {
            100.0 * (all_bytes as f64 - pruned_bytes as f64) / all_bytes as f64
        } else {
            0.0
        };
        eprintln!(
            "REAL MS->PS AUDIT: pairs={} eligible={} tested={} ps_err={} hit_skip={} hit_keep={} hit_pos={} rej_psv={} rej_sig={} rej_all={} pruned_params={} validated={} trans_err={} pos_panic={} dxil_fail={} link_fail={} all_bytes={} pruned_bytes={} byte_reduction={:.1}% sr_ok={} larpv1_ok={}",
            pairs.len(),
            eligible,
            tested,
            ps_err,
            hit_skip,
            hit_keep,
            hit_pos,
            rej_psv,
            rej_sig,
            rej_all,
            pruned_params,
            validated,
            trans_err,
            pos_panic,
            dxil_fail,
            link_fail,
            all_bytes,
            pruned_bytes,
            pct,
            sample_rate_verified,
            larpv1_verified
        );
        assert_eq!(pos_panic, 0);
        assert_eq!(dxil_fail, 0);
        assert_eq!(link_fail, 0);
        assert!(sample_rate_verified);
        assert!(larpv1_verified);
    }

    #[test]
    #[ignore = "offline real-corpus CornerVs PositionOnly pruning & identity proof audit"]
    fn legacy_corner_ps_prune_real_corpus_audit() {
        let path = std::env::var("LARP_CORPUS").unwrap_or_else(|_| {
            format!(
                "{}\\larp\\cache\\pipelines\\created-shaders.bin",
                std::env::var("LOCALAPPDATA").unwrap_or_default()
            )
        });
        let bytes = std::fs::read(&path).expect("read created-shaders.bin");
        let Some(mut rest) = bytes.strip_prefix(b"VICPSHD1") else {
            panic!("not a VICPSHD1 shader catalog");
        };
        let mut seen = std::collections::HashSet::new();
        let mut meshes = Vec::new();
        let mut sample_ps_pos_only: Option<Vec<u8>> = None;
        while let Some((len, tail)) = rest.split_first_chunk::<4>() {
            let Some((c, tail)) = tail.split_at_checked(u32::from_le_bytes(*len) as usize) else {
                break;
            };
            let h = blake3::hash(c).to_hex()[..16].to_owned();
            if seen.insert(h.clone())
                && let Ok(parsed) = Container::parse(c)
                && let Ok(nat) = super::super::super::translated_program(&parsed)
            {
                if nat.stage == HwStage::Ms && is_corner_eligible_container(c) {
                    meshes.push((h, c));
                } else if sample_ps_pos_only.is_none()
                    && nat.stage == HwStage::Ps
                    && parsed
                        .part(FourCC::ISG1)
                        .and_then(|p| super::super::super::signature(p.data).ok())
                        .is_some_and(|ins| ins.iter().all(|e| !is_generic_sig(e)))
                {
                    sample_ps_pos_only = Some(build_fake_ps_dxil(&pos_osg()));
                }
            }
            rest = tail;
        }
        let cfg = legacy_cfg();
        let mut all_ok = 0usize;
        let mut all_err = 0usize;
        let mut pos_ok = 0usize;
        let mut pos_err = 0usize;
        let mut pos_panic = 0usize;
        let mut dxil_fail = 0usize;
        let mut total_generic = 0usize;
        let mut all_bytes = 0usize;
        let mut pos_bytes = 0usize;
        let mut filter_pos_only = 0usize;
        let mut val = Validator::default_path().and_then(|p| Validator::load(Some(&p)).ok());
        // Check `corner_filter_for_ps` on synthetic PS `ISG1` against a real corpus mesh if present.
        let mut tested_partial_ps = 0usize;
        super::super::with_config(cfg, || {
            for (h, raw) in &meshes {
                let (f, pruned) = corner_filter_for_ps(raw, None);
                if f == CornerOutputFilter::PositionOnly {
                    filter_pos_only += 1;
                    total_generic += pruned;
                }
                if tested_partial_ps < 5
                    && let Ok(parsed) = Container::parse(raw)
                    && let Some(osg_part) = parsed.part(FourCC::OSG1)
                    && let Ok(outs) = super::super::super::signature(osg_part.data)
                {
                    let generics: Vec<_> = outs.iter().filter(|e| is_generic_sig(e)).cloned().collect();
                    if generics.len() >= 2 {
                        let ps_sub = build_fake_ps_dxil(&[pos_osg()[0].clone(), generics[0].clone()]);
                        let (pf, p_pruned) = corner_filter_for_ps(raw, Some(&ps_sub));
                        if matches!(pf, CornerOutputFilter::KeepOutputs(_)) && p_pruned > 0 {
                            tested_partial_ps += 1;
                            if let Ok(mut cm_sub) = translate_corner_mesh_filtered(raw, &pf)
                                && let Some(v) = val.as_mut()
                                && let Err(e) = v.validate(&mut cm_sub.vertex.dxil)
                            {
                                dxil_fail += 1;
                                eprintln!("DXIL FAIL partial {h}: {e}");
                            }
                        }
                    }
                }
                let all_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    translate_corner_mesh_filtered(raw, &CornerOutputFilter::All)
                }));
                let pos_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    translate_corner_mesh_filtered(raw, &CornerOutputFilter::PositionOnly)
                }));
                match (all_res, pos_res) {
                    (Ok(Ok(mut cm_all)), Ok(Ok(mut cm_pos))) => {
                        all_ok += 1;
                        pos_ok += 1;
                        all_bytes += cm_all.vertex.dxil.len();
                        pos_bytes += cm_pos.vertex.dxil.len();
                        if let Some(v) = val.as_mut() {
                            if let Err(e) = v.validate(&mut cm_all.vertex.dxil) {
                                dxil_fail += 1;
                                if dxil_fail <= 5 {
                                    eprintln!("DXIL FAIL all {h}: {e}");
                                }
                            }
                            if let Err(e) = v.validate(&mut cm_pos.vertex.dxil) {
                                dxil_fail += 1;
                                if dxil_fail <= 5 {
                                    eprintln!("DXIL FAIL pos_only {h}: {e}");
                                }
                            }
                        }
                    }
                    (Ok(Ok(_)), Ok(Err(e))) => {
                        all_ok += 1;
                        pos_err += 1;
                        if pos_err <= 5 {
                            eprintln!("POS_ONLY ERR (all ok) {h}: {e}");
                        }
                    }
                    (Ok(Err(_)), Ok(Ok(mut cm_pos))) => {
                        all_err += 1;
                        pos_ok += 1;
                        if let Some(v) = val.as_mut() {
                            if let Err(e) = v.validate(&mut cm_pos.vertex.dxil) {
                                dxil_fail += 1;
                                if dxil_fail <= 5 {
                                    eprintln!("DXIL FAIL pos_only (all err) {h}: {e}");
                                }
                            }
                        }
                    }
                    (Ok(Err(_)), Ok(Err(_))) => {
                        all_err += 1;
                        pos_err += 1;
                    }
                    (_, Err(_)) => {
                        pos_panic += 1;
                        if pos_panic <= 5 {
                            eprintln!("POS_ONLY PANIC {h}");
                        }
                    }
                    (Err(_), Ok(_)) => {
                        pos_panic += 1;
                        if pos_panic <= 5 {
                            eprintln!("ALL PANIC {h}");
                        }
                    }
                }
            }
        });
        let pct = if all_bytes > 0 {
            100.0 * (all_bytes as f64 - pos_bytes as f64) / all_bytes as f64
        } else {
            0.0
        };
        eprintln!(
            "CORNER PS-PRUNE CORPUS: eligible={} filter_pos_only={} pruned_generic_outputs={} tested_partial_ps={} all_ok={} all_err={} pos_ok={} pos_err={} pos_panic={} dxil_fail={} all_bytes={} pos_bytes={} byte_reduction={:.1}%",
            meshes.len(),
            filter_pos_only,
            total_generic,
            tested_partial_ps,
            all_ok,
            all_err,
            pos_ok,
            pos_err,
            pos_panic,
            dxil_fail,
            all_bytes,
            pos_bytes,
            pct
        );
        assert_eq!(pos_panic, 0);
        assert_eq!(dxil_fail, 0);
    }
}
