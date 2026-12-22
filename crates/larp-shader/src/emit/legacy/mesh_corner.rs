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

use super::super::bitcode::{Attr, Bin, Term, V, pred};
use super::super::container::SigElement;
use super::super::shader::Shader;
use super::super::{HostShader, StaticSampler, by_hash, comparison_filter, lower};
use super::{CULLED_PRIM, bary};
use crate::dxbc::{Container, FourCC};
use crate::native::{HwStage, MeshIo, NativeProgram, StageIo};
use crate::{ShaderError, io, ir, resource, structure};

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
    /// Pass B: evaluate vertex outputs for `v_idx` unpacked from Pass A.
    Vert {
        group: V,
        corner: V,
        degenerate: usize,
        bary_out_id: Option<usize>,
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

/// Translates a console mesh shader container into a single-pass `MeshCorner` `vs_6_6`.
pub fn translate_corner_mesh(container: &[u8]) -> Result<CornerMesh, ShaderError> {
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
    translate_corner_mesh_built(&c, &native, &p, &st, &io_data, &res)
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
        io: io_data,
        res,
        inputs: Vec::new(),
        outputs,
        prims: Vec::new(),
        mesh_stride,
    };
    let _rules = by_hash::enter(by_hash::rules(c));
    let _hash = by_hash::enter_hash(by_hash::hash(c));
    let _lowering = by_hash::enter_lowering(by_hash::lowering(c));
    let l = lower::lower_corner_mesh(&parts)?;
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
    };
    Ok(CornerMesh {
        vertex,
        vertices_per_group: ms.max_primitives * 3,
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

/// Packs `(i0, i1, i2)` into `i0 | (i1 << 10) | (i2 << 20)` or returns `CULLED_PRIM`
/// when `x < 0` or any index exceeds `max_vertices`.
pub(crate) fn pack_prim_word(
    s: &mut Shader,
    block: usize,
    x: V,
    max_vertices: u32,
    culled: V,
) -> V {
    let zero = s.m.i32(0);
    let mask10 = s.m.i32(0x3FF);
    let s10 = s.m.i32(10);
    let s20 = s.m.i32(20);
    let v_lim = s.m.i32(max_vertices);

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
}
