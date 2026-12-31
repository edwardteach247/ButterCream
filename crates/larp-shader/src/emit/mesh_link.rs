//! Specialise a mesh interface after lowering and optimisation.
//! The pixel stage selects whole fields. Register packing, half conversion,
//! live channels, system values and the original binding plans stay intact.
//!
//! Includes clean-room 4-tier vertex/primitive output row pruning (`W18D-4`):
//! `DepthOnly`, `ShadowOnly`, `TrimmedAttributes`, and `Full` (plus fail-closed
//! preservation whenever the consumer signature is dynamic or unknown).

use super::container::{MESH_OUTPUT_LIMIT, SigElement, mesh_output_bytes};
pub use super::dxc_opt::{FinalizeSummary, finalize_summary, log_finalize_summary};
use super::{Container, FourCC, HostShader, HwStage, ShaderError, shader::Shader};
use crate::dxbc::{u16_at, u32_at};
use std::cell::RefCell;

#[path = "by_hash/mesh_stage_compact.rs"]
pub mod mesh_stage_compact;

/// Occupancy target for non-full mesh shaders: pruning unused generic rows
/// whenever output storage exceeds `8 KiB` (primitive fallback) or when NVIDIA
/// SM shared-memory occupancy drops below 8 concurrent groups per cluster pair.
pub const MESH_OCCUPANCY_TARGET_BYTES: u64 = 8 * 1024;

/// Clean-room 4-tier mesh output row pruning classification (`W18D-4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshOutputTier {
    /// Tier 0: No pixel consumer (`pixel == None`) or pixel consumer reads zero
    /// generic attributes; only mandatory system values survive.
    DepthOnly,
    /// Tier 1: Shadow / depth-alpha-test pixel consumer (no `SV_Target` color
    /// outputs); keeps system values plus only the generic rows explicitly read
    /// by the consumer (e.g., alpha-mask UV), dropping lighting/G-buffer rows.
    ShadowOnly,
    /// Tier 2: Color consumer (`SV_Target*`) that consumes a strict subset of
    /// generic `OSG1`/`PSG1` rows; drops all unconsumed interpolated rows.
    TrimmedAttributes,
    /// Tier 3: Every generic `OSG1`/`PSG1` row is consumed by the pixel stage,
    /// or the signature is dynamic/unknown (fail closed with zero rows pruned).
    Full,
}

/// Result of clean-room 4-tier pruning analysis over `(OSG1, PSG1, PS ISG1)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MeshPrunePlan {
    pub tier: MeshOutputTier,
    pub keep_out: Vec<bool>,
    pub keep_prim: Vec<bool>,
    pub rows_pruned: u64,
}

fn fields(c: &Container<'_>, part: FourCC) -> Result<Vec<SigElement>, ShaderError> {
    let bytes = c
        .part(part)
        .ok_or(ShaderError::Malformed("missing stage signature"))?
        .data;
    let n = u32_at(bytes, 0)? as usize;
    let start = u32_at(bytes, 4)? as usize;
    if start < 8 || start > bytes.len() || n > (bytes.len() - start) / 32 {
        return Err(ShaderError::Malformed("invalid stage signature extent"));
    }
    super::signature(bytes)
}

fn mesh_psv_info(c: &Container<'_>) -> Result<(u32, u32), ShaderError> {
    let p = c
        .part(FourCC::PSV0)
        .ok_or(ShaderError::Malformed("missing mesh PSV"))?
        .data;
    if u32_at(p, 0)? < 36 || p.get(28) != Some(&13) {
        return Err(ShaderError::Malformed("expected a mesh PSV"));
    }
    Ok((u32::from(u16_at(p, 16)?), u32::from(u16_at(p, 18)?)))
}

/// Whether the mesh shader strictly exceeds D3D12's 32 KiB hard output limit.
pub fn exceeds_output_limit(dxil: &[u8]) -> Result<bool, ShaderError> {
    let c = Container::parse(dxil)?;
    let (vertices, primitives) = mesh_psv_info(&c)?;
    let outputs = fields(&c, FourCC::OSG1)?;
    let prims = match c.part(FourCC::PSG1) {
        Some(_) => fields(&c, FourCC::PSG1)?,
        None => Vec::new(),
    };
    Ok(mesh_output_bytes(&outputs, &prims, vertices, primitives) > MESH_OUTPUT_LIMIT)
}

/// Inspect the final PC declaration, including primitive attributes and
/// NVIDIA SM shared-memory occupancy (`49152 / (vertices * components * 4 + primitives * 3)`).
/// Returns `true` when outputs exceed the 32 KiB hard limit, when pruning generic
/// vertex rows can raise occupancy from `< 8` groups/SM cluster pair, or when
/// prunable primitive rows push output bytes above [`MESH_OCCUPANCY_TARGET_BYTES`].
pub fn needs_link(dxil: &[u8]) -> Result<bool, ShaderError> {
    let c = Container::parse(dxil)?;
    let (vertices, primitives) = mesh_psv_info(&c)?;
    let outputs = fields(&c, FourCC::OSG1)?;
    let prims = match c.part(FourCC::PSG1) {
        Some(_) => fields(&c, FourCC::PSG1)?,
        None => Vec::new(),
    };
    let bytes = mesh_output_bytes(&outputs, &prims, vertices, primitives);
    if bytes > MESH_OUTPUT_LIMIT {
        return Ok(true);
    }
    let has_generic_out = outputs.iter().any(generic);
    let has_generic_prim = prims.iter().any(generic);
    if !has_generic_out && !has_generic_prim {
        return Ok(false);
    }
    if has_generic_out {
        let all_v_cols: u32 = outputs.iter().map(|e| u32::from(e.cols)).sum();
        let sys_v_cols: u32 = outputs
            .iter()
            .filter(|e| !generic(e))
            .map(|e| u32::from(e.cols))
            .sum();
        let groups_now = mesh_stage_compact::nv_occupancy_groups(vertices, primitives, all_v_cols);
        let groups_best = mesh_stage_compact::nv_occupancy_groups(vertices, primitives, sys_v_cols);
        if groups_now < mesh_stage_compact::NV_MESH_OCCUPANCY_ENOUGH_GROUPS
            && groups_best > groups_now
        {
            return Ok(true);
        }
    }
    Ok(has_generic_prim && bytes > MESH_OCCUPANCY_TARGET_BYTES)
}

#[derive(Clone)]
struct MeshLinkRequest {
    inputs: Vec<SigElement>,
    pixel_writes_color: bool,
    has_pixel: bool,
    /// When `true` (used by `mesh()`), an unpruned mesh that already fits in
    /// `MESH_OUTPUT_LIMIT` fails closed without pruning on dynamic/unknown signatures.
    fail_closed_under_limit: bool,
}

enum Link {
    Pixel,
    Mesh(MeshLinkRequest),
}

thread_local! {
    static REQUEST: RefCell<Option<Link>> = const { RefCell::new(None) };
}

// All translation retries see the same interface. Restore the previous
// request on every exit, including an unwinding translator on a worker.
fn scoped<T>(link: Link, run: impl FnOnce() -> T) -> T {
    struct Restore(Option<Link>);
    impl Drop for Restore {
        fn drop(&mut self) {
            REQUEST.replace(self.0.take());
        }
    }
    let _guard = Restore(REQUEST.replace(Some(link)));
    run()
}

/// Translate the real consumer first, including its quad variant.
pub fn pixel(source: &[u8], quad: bool) -> Result<HostShader, ShaderError> {
    scoped(Link::Pixel, || {
        if quad {
            super::translate_quad_masked(source)
        } else {
            super::translate(source)
        }
    })
}

fn inspect_pixel_consumer(dxil: &[u8]) -> Result<(Vec<SigElement>, bool), ShaderError> {
    let c = Container::parse(dxil)?;
    let p = c
        .part(FourCC::PSV0)
        .ok_or(ShaderError::Malformed("expected a pixel PSV"))?
        .data;
    if u32_at(p, 0)? < 36 || p.get(28) != Some(&0) {
        return Err(ShaderError::Malformed("expected a pixel PSV"));
    }
    let in_count = usize::from(*p.get(32).ok_or(ShaderError::Malformed("truncated pixel PSV"))?);
    let out_count = usize::from(*p.get(33).ok_or(ShaderError::Malformed("truncated pixel PSV"))?);
    let mut inputs = match c.part(FourCC::ISG1) {
        Some(_) => mesh_stage_compact::parse_sig_with_psv_interp(&c, FourCC::ISG1, true, 0)?,
        None if in_count == 0 => Vec::new(),
        None => return Err(ShaderError::Malformed("missing pixel ISG1")),
    };
    if super::bitcode::bary_compact::pixel_uses_barycentrics(dxil) {
        let _ = super::bitcode::bary_compact::scan_pixel_bary_usage_ex(dxil, &mut inputs);
    } else {
        let _ = mesh_stage_compact::scan_pixel_bary_usage(dxil, &mut inputs);
    }
    inputs.retain(|e| is_unknown_dynamic(e) || mesh_stage_compact::is_live_pixel_input(e));
    let outputs = match c.part(FourCC::OSG1) {
        Some(_) => fields(&c, FourCC::OSG1)?,
        None if out_count == 0 => Vec::new(),
        None => return Err(ShaderError::Malformed("missing pixel OSG1")),
    };
    let writes_color = outputs
        .iter()
        .any(|o| o.kind == 16 || o.name.eq_ignore_ascii_case("SV_Target"));
    Ok((inputs, writes_color))
}

/// The consumer is the translated pixel program, or `None` for depth-only (`DepthOnly`).
pub fn mesh(source: &[u8], pixel: Option<&[u8]>) -> Result<HostShader, ShaderError> {
    let has_pixel = pixel.is_some();
    let (inputs, pixel_writes_color) = match pixel {
        None => (Vec::new(), false),
        Some(dxil) => inspect_pixel_consumer(dxil)?,
    };
    let run = |inputs: Vec<SigElement>| {
        scoped(
            Link::Mesh(MeshLinkRequest {
                inputs,
                pixel_writes_color,
                has_pixel,
                fail_closed_under_limit: true,
            }),
            || super::translate(source),
        )
    };
    let mut ms = run(inputs.clone())?;
    // When `LARP_HALF_PAIRS` is active against an unpacked replaced pixel DXIL, retry
    // unpacked once if packed translation fails the output budget or misses compatibility.
    if has_pixel
        && super::hpairs::current() == super::hpairs::Level::On
        && (ms.stage != HwStage::Ms || exceeds_output_limit(&ms.dxil)?)
    {
        ms = super::hpairs::with_level(super::hpairs::Level::Off, || run(inputs))?;
    }
    if ms.stage != HwStage::Ms || exceeds_output_limit(&ms.dxil)? {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "mesh interface still exceeds the output budget",
        });
    }
    Ok(ms)
}

pub use super::bitcode::bary_compact::bary_pairs_unlocked;

/// Compacts a paired `(mesh_dxil, pixel_dxil)` atomically across BOTH containers,
/// routing `SV_Barycentrics` pixel consumers through pinned `bary_compact` and all
/// other pairs (including depth-only `None`) through [`mesh_stage_compact::compact_pair_dxil`].
///
/// Fails closed to originals on refusal so MS and PS never diverge.
pub fn compact_pair_dxil(
    mesh_dxil: &[u8],
    pixel_dxil: Option<&[u8]>,
) -> Result<(Vec<u8>, Option<Vec<u8>>, mesh_stage_compact::PairCompactionSummary), ShaderError> {
    if let Some(ps) = pixel_dxil {
        if super::bitcode::bary_compact::pixel_uses_barycentrics(ps) {
            return super::bitcode::bary_compact::compact_bary_pair_dxil(mesh_dxil, ps)
                .map(|(new_ms, new_ps, summary)| (new_ms, Some(new_ps), summary));
        }
    }
    mesh_stage_compact::compact_pair_dxil(mesh_dxil, pixel_dxil)
}

/// Translates and compacts a paired `(mesh_source, pixel_dxil)`, applying real
/// column narrowing, dense row compaction, and same-qualifier sub-vec4 packing
/// atomically across BOTH containers (failing closed to originals on refusal).
///
/// Note: `larp-gpu::pipeline::host` caches `mesh()` via `shader_cache::linked_mesh`
/// and invokes [`compact_pair_dxil`] directly so warm-disk caching is preserved while
/// sharing the exact same `SV_Barycentrics` dispatch.
pub fn link_pair(mesh_source: &[u8], pixel_dxil: &[u8]) -> Result<(HostShader, Vec<u8>), ShaderError> {
    let mut ms = mesh(mesh_source, Some(pixel_dxil))?;
    match compact_pair_dxil(&ms.dxil, Some(pixel_dxil)) {
        Ok((new_ms, Some(new_ps), _)) => {
            ms.dxil = new_ms;
            Ok((ms, new_ps))
        }
        Ok((new_ms, None, _)) => {
            ms.dxil = new_ms;
            Ok((ms, pixel_dxil.to_vec()))
        }
        Err(_) => Ok((ms, pixel_dxil.to_vec())),
    }
}

fn is_system_name(name: &str) -> bool {
    name.get(..3)
        .is_some_and(|s| s.eq_ignore_ascii_case("SV_"))
}

fn is_unknown_dynamic(e: &SigElement) -> bool {
    if e.cols == 0 || u16::from(e.col) + u16::from(e.cols) > 4 {
        return true;
    }
    e.kind == 0 && !is_system_name(&e.name) && e.row.is_none()
}

fn generic(e: &SigElement) -> bool {
    e.kind == 0 && e.row.is_some() && !is_system_name(&e.name)
}

fn matches(output: &SigElement, input: &SigElement) -> bool {
    output.index == input.index && output.name.eq_ignore_ascii_case(&input.name)
}

/// Determines which per-vertex (`OSG1`) and per-primitive (`PSG1`) mesh outputs survive
/// for a paired pixel shader's `ISG1` inputs. System values in both signatures
/// always survive; every generic pixel input must match a unique, layout-compatible element
/// across `OSG1 ∪ PSG1`. Rejects dynamic/unknown signatures cleanly.
fn mesh_fields(
    outputs: &[SigElement],
    prims: &[SigElement],
    inputs: &[SigElement],
) -> Result<(Vec<bool>, Vec<bool>), &'static str> {
    if outputs
        .iter()
        .chain(prims)
        .chain(inputs)
        .any(is_unknown_dynamic)
    {
        return Err("unknown or dynamic stage interface");
    }
    let mut keep_out: Vec<_> = outputs.iter().map(|o| !generic(o)).collect();
    let mut keep_prim: Vec<_> = prims.iter().map(|p| !generic(p)).collect();
    for input in inputs.iter().filter(|e| generic(e)) {
        let mut producers = outputs
            .iter()
            .enumerate()
            .map(|(id, o)| (false, id, o))
            .chain(prims.iter().enumerate().map(|(id, p)| (true, id, p)))
            .filter(|(_, _, o)| matches(o, input));
        let Some((is_prim, id, output)) = producers.next() else {
            return Err("unmatched pixel input");
        };
        let keep = if is_prim {
            &mut keep_prim
        } else {
            &mut keep_out
        };
        if producers.next().is_some()
            || keep[id]
            || output.comp != input.comp
            || output.row != input.row
            || output.col != input.col
            || output.cols != input.cols
        {
            return Err("ambiguous or incompatible stage interface");
        }
        keep[id] = true;
    }
    Ok((keep_out, keep_prim))
}

/// Computes the clean-room 4-tier pruning plan for a mesh shader paired with a
/// pixel consumer's `ISG1` signature and whether that pixel stage writes `SV_Target`.
pub(crate) fn plan_mesh_pruning(
    outputs: &[SigElement],
    prims: &[SigElement],
    inputs: &[SigElement],
    pixel_writes_color: bool,
) -> Result<MeshPrunePlan, &'static str> {
    let (keep_out, keep_prim) = mesh_fields(outputs, prims, inputs)?;
    let dropped_out = keep_out.iter().filter(|&&k| !k).count() as u64;
    let dropped_prim = keep_prim.iter().filter(|&&k| !k).count() as u64;
    let rows_pruned = dropped_out + dropped_prim;
    let reads_any_generic = inputs.iter().any(generic);
    let tier = if !reads_any_generic {
        MeshOutputTier::DepthOnly
    } else if !pixel_writes_color {
        MeshOutputTier::ShadowOnly
    } else if rows_pruned > 0 {
        MeshOutputTier::TrimmedAttributes
    } else {
        MeshOutputTier::Full
    };
    Ok(MeshPrunePlan {
        tier,
        keep_out,
        keep_prim,
        rows_pruned,
    })
}

/// Classifies the 4-tier mesh pruning tier from final PC DXIL containers.
/// Fails closed to [`MeshOutputTier::Full`] when the pixel signature is
/// dynamic, malformed, or incompatible.
pub fn classify_tier(mesh_dxil: &[u8], pixel_dxil: Option<&[u8]>) -> Result<MeshOutputTier, ShaderError> {
    let mc = Container::parse(mesh_dxil)?;
    let _ = mesh_psv_info(&mc)?;
    let outputs = fields(&mc, FourCC::OSG1)?;
    let prims = match mc.part(FourCC::PSG1) {
        Some(_) => fields(&mc, FourCC::PSG1)?,
        None => Vec::new(),
    };
    let (inputs, writes_color) = match pixel_dxil {
        None => (Vec::new(), false),
        Some(px) => inspect_pixel_consumer(px)?,
    };
    match plan_mesh_pruning(&outputs, &prims, &inputs, writes_color) {
        Ok(plan) => Ok(plan.tier),
        Err(_) => Ok(MeshOutputTier::Full),
    }
}

fn retain_signature(fields: &mut Vec<SigElement>, keep: &[bool]) -> Vec<Option<u32>> {
    let mut ids = Vec::with_capacity(fields.len());
    let mut next = 0;
    fields.retain(|_| {
        let live = keep[ids.len()];
        ids.push(live.then_some(next));
        next += u32::from(live);
        live
    });
    ids
}

pub(super) fn apply(s: &mut Shader) -> Result<(), &'static str> {
    REQUEST.with_borrow(|request| match request {
        None => Ok(()),
        Some(Link::Pixel) if s.pixel => {
            let keep: Vec<bool> = s
                .inputs
                .iter()
                .map(|e| !generic(e) || is_unknown_dynamic(e) || e.usage != 0 || matches!(e.interp, 6 | 7))
                .collect();
            let ids = retain_signature(&mut s.inputs, &keep);
            if s.inputs.len() != ids.len() {
                s.m.remap_interface(&ids, true)?;
            }
            Ok(())
        }
        Some(Link::Mesh(req)) if s.mesh.is_some() => {
            let mesh = s.mesh.expect("checked is_some");
            let plan = match plan_mesh_pruning(
                &s.outputs,
                &s.prims,
                &req.inputs,
                req.pixel_writes_color,
            ) {
                Ok(plan) => plan,
                Err(err) => {
                    let bytes = mesh_output_bytes(
                        &s.outputs,
                        &s.prims,
                        mesh.max_vertices,
                        mesh.max_primitives,
                    );
                    if req.fail_closed_under_limit && bytes <= MESH_OUTPUT_LIMIT {
                        return Ok(());
                    }
                    return Err(err);
                }
            };
            let raw_bytes =
                mesh_output_bytes(&s.outputs, &s.prims, mesh.max_vertices, mesh.max_primitives);
            let raw_out_rows = s.outputs.iter().filter_map(|e| e.row).map(|r| r + 1).max().unwrap_or(0);
            let raw_prim_rows = s.prims.iter().filter_map(|e| e.row).map(|r| r + 1).max().unwrap_or(0);
            let out_ids = retain_signature(&mut s.outputs, &plan.keep_out);
            let out_changed = s.outputs.len() != out_ids.len();
            if out_changed {
                s.m.remap_interface(&out_ids, false)?;
            }
            let mut prim_changed = false;
            if !s.prims.is_empty() {
                let prim_ids = retain_signature(&mut s.prims, &plan.keep_prim);
                prim_changed = s.prims.len() != prim_ids.len();
                if prim_changed {
                    s.m.remap_primitive_interface(&prim_ids)?;
                }
            }
            // Depth-only pipelines have no pixel consumer, so dense row-hole compaction
            // runs safely right here without risking any PS signature mismatch.
            if !req.has_pixel {
                let _ = mesh_stage_compact::compact_mesh_ir_rows(s, &plan.keep_out, &plan.keep_prim);
            } else {
                let new_out_rows = s.outputs.iter().filter_map(|e| e.row).map(|r| r + 1).max().unwrap_or(0);
                let new_prim_rows = s.prims.iter().filter_map(|e| e.row).map(|r| r + 1).max().unwrap_or(0);
                let rows_trimmed = u64::from(raw_out_rows.saturating_sub(new_out_rows))
                    + u64::from(raw_prim_rows.saturating_sub(new_prim_rows));
                let raw_v_cols = mesh_output_bytes(
                    &s.outputs,
                    &[],
                    mesh.max_vertices,
                    mesh.max_primitives,
                );
                let _ = raw_v_cols;
                mesh_stage_compact::note_compaction_applied(rows_trimmed, 0, 0);
            }
            let pruned_bytes =
                mesh_output_bytes(&s.outputs, &s.prims, mesh.max_vertices, mesh.max_primitives);
            mesh_stage_compact::note_link_stats(raw_bytes, pruned_bytes, out_changed || prim_changed, false);
            super::dxc_opt::note_mesh_rows_pruned(plan.rows_pruned);
            Ok(())
        }
        Some(_) => Err("unexpected stage in mesh link"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(row: u32) -> SigElement {
        SigElement {
            name: "TEXCOORD".into(),
            index: row,
            kind: 0,
            comp: 9,
            interp: 2,
            row: Some(row),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        }
    }

    #[test]
    fn only_the_consumers_whole_fields_plus_system_outputs_survive() {
        let mut fields: Vec<_> = (0..17).map(field).collect();
        fields[8].name = "SV_Position".into();
        fields[8].kind = 3;
        let mut reads = fields[..16].to_vec();
        reads.remove(8);
        reads[3].usage = 1;
        reads[3].name.make_ascii_lowercase();
        let (mask, prim_mask) = mesh_fields(&fields, &[], &reads).unwrap();
        assert_eq!(mask, (0..17).map(|i| i < 16).collect::<Vec<_>>());
        assert!(prim_mask.is_empty());
        assert_eq!(
            mesh_output_bytes(&fields[..16], &[], 128, 128),
            MESH_OUTPUT_LIMIT
        );
        assert!(mesh_output_bytes(&fields, &[], 128, 128) > MESH_OUTPUT_LIMIT);
        assert!(mesh_output_bytes(&fields[..16], &[field(0)], 128, 1) > MESH_OUTPUT_LIMIT);
        let (depth, _) = mesh_fields(&fields, &[], &[]).unwrap();
        assert_eq!(depth.iter().filter(|&&k| k).count(), 1);
        assert!(depth[8]);
        for bad in [
            SigElement {
                cols: 3,
                ..field(2)
            },
            SigElement {
                row: Some(5),
                ..field(2)
            },
            SigElement {
                comp: 5,
                ..field(2)
            },
            field(18),
        ] {
            assert!(mesh_fields(&fields, &[], &[bad]).is_err());
        }
        assert!(mesh_fields(&fields, &[], &[field(1), field(1)]).is_err());
        assert!(mesh_fields(&[field(2), field(2)], &[], &[field(2)]).is_err());
    }

    #[test]
    fn psg1_per_primitive_attributes_are_pruned_alongside_osg1_and_system_values_stay() {
        use super::super::shader::Mesh;

        let mut pos = field(0);
        pos.name = "SV_Position".into();
        pos.kind = 3;
        let v0 = field(1);
        let v1 = field(2);

        let cull = SigElement {
            name: "SV_CullPrimitive".into(),
            index: 0,
            kind: 30,
            comp: 1,
            interp: 0,
            row: None,
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        };
        let p_read = SigElement {
            name: "PRIMATTR".into(),
            index: 0,
            kind: 0,
            comp: 5,
            interp: 1,
            row: Some(10),
            col: 0,
            cols: 4,
            usage: 0,
            half: false,
        };
        let p_unread = SigElement {
            name: "PRIMATTR".into(),
            index: 1,
            kind: 0,
            comp: 5,
            interp: 1,
            row: Some(11),
            col: 0,
            cols: 4,
            usage: 0,
            half: false,
        };

        let outputs = vec![pos.clone(), v0.clone(), v1.clone()];
        let prims = vec![cull.clone(), p_read.clone(), p_unread.clone()];

        // Pixel reads v0 (from OSG1) and p_read (from PSG1, different case).
        let mut p_in = p_read.clone();
        p_in.name.make_ascii_lowercase();
        let inputs = vec![v0.clone(), p_in.clone()];

        let (keep_out, keep_prim) = mesh_fields(&outputs, &prims, &inputs).unwrap();
        assert_eq!(keep_out, [true, true, false]);
        assert_eq!(keep_prim, [true, true, false]);

        // Depth-only keeps only SV_Position and SV_CullPrimitive.
        let (depth_out, depth_prim) = mesh_fields(&outputs, &prims, &[]).unwrap();
        assert_eq!(depth_out, [true, false, false]);
        assert_eq!(depth_prim, [true, false, false]);

        // Ambiguous semantic duplicated across OSG1 and PSG1 is rejected.
        assert!(mesh_fields(&[pos.clone(), p_read.clone()], &[p_read.clone()], &[p_in.clone()]).is_err());
        // Incompatible PSG1 layout (wrong row/comp/cols) is rejected.
        assert!(
            mesh_fields(
                &outputs,
                &prims,
                &[SigElement {
                    cols: 2,
                    ..p_read.clone()
                }]
            )
            .is_err()
        );

        // Apply on a mesh Shader prunes both OSG1 (v1) and unread PSG1 (p_unread), dropping
        // the total payload from above 32 KiB to within budget.
        let mut s = Shader::new(false);
        s.mesh = Some(Mesh {
            max_vertices: 128,
            max_primitives: 128,
            topology: 2,
        });
        let mut heavy_outs: Vec<SigElement> = (0..16).map(field).collect();
        heavy_outs[0] = pos;
        s.outputs = heavy_outs;
        s.prims = prims;
        assert!(
            mesh_output_bytes(&s.outputs, &s.prims, 128, 128) > MESH_OUTPUT_LIMIT,
            "unpruned OSG1 + PSG1 must exceed 32 KiB"
        );
        scoped(
            Link::Mesh(MeshLinkRequest {
                inputs: vec![field(1), p_in],
                pixel_writes_color: true,
                has_pixel: true,
                fail_closed_under_limit: false,
            }),
            || apply(&mut s).unwrap(),
        );
        assert_eq!(s.outputs.len(), 2);
        assert_eq!(s.outputs[0].name, "SV_Position");
        assert_eq!(s.outputs[1].index, 1);
        assert_eq!(s.prims.len(), 2);
        assert_eq!(s.prims[0].name, "SV_CullPrimitive");
        assert_eq!(s.prims[1].name, "PRIMATTR");
        assert_eq!(s.prims[1].index, 0);
        assert!(
            mesh_output_bytes(&s.outputs, &s.prims, 128, 128) <= MESH_OUTPUT_LIMIT,
            "pruned OSG1 + PSG1 must fit within 32 KiB"
        );

        // Interior unread written PSG1 element (`usage != 0`) is now compacted cleanly
        // via `Module::remap_primitive_interface`, leaving only system values when no
        // pixel primitive inputs exist.
        let mut s_written = Shader::new(false);
        s_written.mesh = Some(Mesh {
            max_vertices: 64,
            max_primitives: 64,
            topology: 2,
        });
        let written_prim = SigElement {
            usage: 15,
            ..p_read
        };
        s_written.prims = vec![cull, written_prim, p_unread];
        scoped(
            Link::Mesh(MeshLinkRequest {
                inputs: vec![],
                pixel_writes_color: false,
                has_pixel: false,
                fail_closed_under_limit: false,
            }),
            || apply(&mut s_written).unwrap(),
        );
        assert_eq!(s_written.prims.len(), 1);
        assert_eq!(s_written.prims[0].name, "SV_CullPrimitive");
    }

    #[test]
    fn link_state_is_nested_and_thread_local() {
        scoped(Link::Pixel, || {
            std::thread::spawn(|| REQUEST.with_borrow(|r| assert!(r.is_none())))
                .join()
                .unwrap();
            let failed = scoped(
                Link::Mesh(MeshLinkRequest {
                    inputs: vec![],
                    pixel_writes_color: false,
                    has_pixel: false,
                    fail_closed_under_limit: false,
                }),
                || apply(&mut Shader::new(true)),
            );
            assert!(failed.is_err());
            let mut s = Shader::new(true);
            s.inputs = vec![
                SigElement {
                    usage: 0,
                    ..field(0)
                },
                SigElement {
                    usage: 0,
                    interp: 6,
                    ..field(1)
                },
                field(2),
            ];
            apply(&mut s).unwrap();
            assert_eq!(s.inputs.iter().map(|e| e.index).collect::<Vec<_>>(), [1, 2]);
        });
        REQUEST.with_borrow(|r| assert!(r.is_none()));
    }

    #[test]
    fn malformed_signatures_do_not_become_depth_only() {
        use super::super::container;
        for data in [&[][..], &[255; 8], &[1, 0, 0, 0, 8, 0, 0, 0]] {
            let b = container::build(&[(b"ISG1", data)]);
            let c = Container::parse(&b).unwrap();
            assert!(fields(&c, FourCC::ISG1).is_err());
            assert!(needs_link(&b).is_err());
        }
    }

    #[test]
    fn four_tier_pruning_covers_all_tiers_occupancy_and_fail_closed() {
        use super::super::container::{self, Psv};
        use super::super::dxc_opt::tls_phase4_stats;
        use super::super::shader::Mesh;

        let sv_pos = SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        };
        let sv_cull = SigElement {
            name: "SV_CullPrimitive".into(),
            index: 0,
            kind: 30,
            comp: 1,
            interp: 0,
            row: None,
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        };
        let sv_target = SigElement {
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
        };
        let sv_depth = SigElement {
            name: "SV_Depth".into(),
            index: 0,
            kind: 17,
            comp: 9,
            interp: 0,
            row: None,
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        };
        let prim_attr = SigElement {
            name: "PRIMATTR".into(),
            index: 0,
            kind: 0,
            comp: 5,
            interp: 1,
            row: Some(6),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        };
        let mesh_out = vec![sv_pos.clone(), field(1), field(2), field(3), field(4)];
        let mesh_prim = vec![sv_cull.clone(), prim_attr.clone()];

        // Tier 0: DepthOnly (no generic reads) keeps only SV_Position + SV_CullPrimitive.
        let p_depth = plan_mesh_pruning(&mesh_out, &mesh_prim, &[], false).unwrap();
        assert_eq!(p_depth.tier, MeshOutputTier::DepthOnly);
        assert_eq!(p_depth.keep_out, [true, false, false, false, false]);
        assert_eq!(p_depth.keep_prim, [true, false]);
        assert_eq!(p_depth.rows_pruned, 5);

        // Tier 1: ShadowOnly (alpha-test PS reads TEXCOORD1, writes no SV_Target).
        let p_shadow = plan_mesh_pruning(&mesh_out, &mesh_prim, &[field(1)], false).unwrap();
        assert_eq!(p_shadow.tier, MeshOutputTier::ShadowOnly);
        assert_eq!(p_shadow.keep_out, [true, true, false, false, false]);
        assert_eq!(p_shadow.keep_prim, [true, false]);
        assert_eq!(p_shadow.rows_pruned, 4);

        // Tier 2: TrimmedAttributes (color PS reads TEXCOORD1 + PRIMATTR0).
        let p_trim =
            plan_mesh_pruning(&mesh_out, &mesh_prim, &[field(1), prim_attr.clone()], true).unwrap();
        assert_eq!(p_trim.tier, MeshOutputTier::TrimmedAttributes);
        assert_eq!(p_trim.keep_out, [true, true, false, false, false]);
        assert_eq!(p_trim.keep_prim, [true, true]);
        assert_eq!(p_trim.rows_pruned, 3);

        // Tier 3: Full (color PS reads every generic OSG1 + PSG1 element).
        let all_in = vec![field(1), field(2), field(3), field(4), prim_attr.clone()];
        let p_full = plan_mesh_pruning(&mesh_out, &mesh_prim, &all_in, true).unwrap();
        assert_eq!(p_full.tier, MeshOutputTier::Full);
        assert_eq!(p_full.rows_pruned, 0);
        assert!(p_full.keep_out.iter().all(|&k| k));
        assert!(p_full.keep_prim.iter().all(|&k| k));

        // Occupancy-driven `needs_link` fires between 8 KiB and 32 KiB when generic rows exist,
        // and stays false once pruned down to <= 8 KiB.
        let build_mesh_dxil = |outs: &[SigElement], prims: &[SigElement], verts: u32, ps: u32| {
            let osg1 = container::signature(outs, false);
            let psg1 = container::signature(prims, false);
            let psv0 = container::psv(&Psv {
                stage: 13,
                flag: true,
                inputs: &[],
                outputs: outs,
                prims,
                mesh: Some((
                    Mesh {
                        max_vertices: verts,
                        max_primitives: ps,
                        topology: 2,
                    },
                    0,
                )),
                geometry: None,
                bindings: &[],
                threads: [128, 1, 1],
                wave_size: Some(32),
                view_id: None,
                sm_minor: 6,
            });
            container::build(&[(b"OSG1", &osg1), (b"PSG1", &psg1), (b"PSV0", &psv0)])
        };
        let build_ps_dxil = |ins: &[SigElement], outs: &[SigElement], drop_isg1: bool, drop_osg1: bool| {
            let isg1 = container::signature(ins, true);
            let osg1 = container::signature(outs, false);
            let psv0 = container::psv(&Psv {
                stage: 0,
                flag: outs.iter().any(|o| o.kind == 17),
                inputs: ins,
                outputs: outs,
                prims: &[],
                mesh: None,
                geometry: None,
                bindings: &[],
                threads: [0; 3],
                wave_size: None,
                view_id: None,
                sm_minor: 6,
            });
            let mut parts: Vec<(&[u8; 4], &[u8])> = vec![(b"PSV0", &psv0)];
            if !drop_isg1 {
                parts.push((b"ISG1", &isg1));
            }
            if !drop_osg1 {
                parts.push((b"OSG1", &osg1));
            }
            container::build(&parts)
        };
        // 128 vertices * 5 float4 = 10,240 B (> 8 KiB occupancy target, <= 32 KiB limit).
        let ms_10k = build_mesh_dxil(&mesh_out, &mesh_prim, 128, 64);
        assert!(needs_link(&ms_10k).unwrap());
        assert!(!exceeds_output_limit(&ms_10k).unwrap());
        let ms_depth_only = build_mesh_dxil(&[sv_pos.clone()], &[sv_cull.clone()], 128, 64);
        assert!(!needs_link(&ms_depth_only).unwrap());

        let ps_shadow = build_ps_dxil(&[field(1)], &[sv_depth], false, false);
        let ps_trim = build_ps_dxil(&[field(1), prim_attr], &[sv_target.clone()], false, false);
        let ps_full = build_ps_dxil(&all_in, &[sv_target.clone()], false, false);
        assert_eq!(classify_tier(&ms_10k, None).unwrap(), MeshOutputTier::DepthOnly);
        assert_eq!(classify_tier(&ms_10k, Some(&ps_shadow)).unwrap(), MeshOutputTier::ShadowOnly);
        assert_eq!(classify_tier(&ms_10k, Some(&ps_trim)).unwrap(), MeshOutputTier::TrimmedAttributes);
        assert_eq!(classify_tier(&ms_10k, Some(&ps_full)).unwrap(), MeshOutputTier::Full);

        // Missing ISG1 when PSV0 reports in_count > 0 or missing OSG1 when out_count > 0 fails closed.
        let ps_no_isg1 = build_ps_dxil(&[field(1)], &[sv_target.clone()], true, false);
        let ps_no_osg1 = build_ps_dxil(&[field(1)], &[sv_target], false, true);
        assert!(inspect_pixel_consumer(&ps_no_isg1).is_err());
        assert!(inspect_pixel_consumer(&ps_no_osg1).is_err());

        // Dynamic/unknown generic signature (`row: None`, `cols: 0`, `col + cols > 4`) fails closed!
        let dyn_in = SigElement { row: None, ..field(1) };
        let bad_cols = SigElement { cols: 0, ..field(1) };
        let overflow_cols = SigElement { col: 3, cols: 2, ..field(1) };
        for bad in [dyn_in.clone(), bad_cols, overflow_cols] {
            assert!(plan_mesh_pruning(&mesh_out, &mesh_prim, &[bad], true).is_err());
        }
        let mut s_fc = Shader::new(false);
        s_fc.mesh = Some(Mesh {
            max_vertices: 128,
            max_primitives: 64,
            topology: 2,
        });
        s_fc.outputs = mesh_out.clone();
        s_fc.prims = mesh_prim.clone();
        let before_pruned = tls_phase4_stats().mesh_rows_pruned;
        scoped(
            Link::Mesh(MeshLinkRequest {
                inputs: vec![dyn_in],
                pixel_writes_color: true,
                has_pixel: true,
                fail_closed_under_limit: true,
            }),
            || apply(&mut s_fc).unwrap(),
        );
        assert_eq!(s_fc.outputs.len(), mesh_out.len(), "fail-closed must keep all OSG1 rows");
        assert_eq!(s_fc.prims.len(), mesh_prim.len(), "fail-closed must keep all PSG1 rows");
        assert_eq!(tls_phase4_stats().mesh_rows_pruned, before_pruned);

        // Pruning a valid ShadowOnly shader increments `mesh_rows_pruned`.
        scoped(
            Link::Mesh(MeshLinkRequest {
                inputs: vec![field(1)],
                pixel_writes_color: false,
                has_pixel: true,
                fail_closed_under_limit: true,
            }),
            || apply(&mut s_fc).unwrap(),
        );
        assert_eq!(s_fc.outputs.len(), 2);
        assert_eq!(s_fc.prims.len(), 1);
        assert_eq!(tls_phase4_stats().mesh_rows_pruned, before_pruned + 4);

        // NV occupancy cliff: 128v/128p/14c (7,168 B < 8 KiB) has only 6 groups (< 8) -> needs_link!
        let c14 = vec![
            sv_pos.clone(),
            field(1),
            field(2),
            SigElement { cols: 2, ..field(3) },
        ];
        let ms_6grp = build_mesh_dxil(&c14, &[sv_cull.clone()], 128, 128);
        assert!(needs_link(&ms_6grp).unwrap(), "6 groups/SM must trigger needs_link");
        // 128v/128p/8c has 10 groups (>= 8) -> no over-linking!
        let c8 = vec![sv_pos, field(1)];
        let ms_10grp = build_mesh_dxil(&c8, &[sv_cull], 128, 128);
        assert!(!needs_link(&ms_10grp).unwrap(), "10 groups/SM must skip needs_link");
    }
}
