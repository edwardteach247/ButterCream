//! Tier-B lazy SoA compute mesh expansion fallback (`NM-3a`).
//!
//! Covers the `<0.2%` of title mesh shaders ineligible for single-pass [`super::mesh_corner`]
//! (LDS / `PSG1` per-primitive attributes / `threads > 128` / `>256` prims).
//!
//! Clean-room synthesis after:
//! - `gabztoo/LumeGX-RDNA1`: component-major coalesced SoA record planes
//! - `balci3/Vice-Pascal` (`[CLEAN-ROOM ONLY]`): finite off-screen `(-2,-2,-2,1)` cull
//! - `bymsec/victory-rx580`: `meta` (`u1, space2`) base/counter layout
//! - `BluTiger/larp-amd-rdna1`: clean `space2` separation from `ROOT_CBV_SPACE` (`space1`)
//! All `GPL-3.0-or-later`.
//!
//! Bindings (all in dedicated [`LEGACY_MESH_SPACE`] = `space2`):
//! - Compute (`cs_6_6`): `u0, space2` coalesced SoA records; `u1, space2` draw metadata (`base_dword`).
//! - Pull-VS (`vs_6_6`): `t0, space2` SRV view of the same coalesced SoA records.

use super::super::bitcode::{Attr, Bin, Cast, Term, V, pred};
use super::super::container::SigElement;
use super::super::shader::Shader;
use super::super::{HostShader, StaticSampler, by_hash, comparison_filter, lower};
use super::{CULLED_PRIM, bary, emit_culled_outputs};
use crate::dxbc::{Container, FourCC};
use crate::native::{HwStage, MeshIo, NativeProgram, StageIo};
use crate::{ShaderError, io, ir, resource, structure};

/// Dedicated HLSL register space (`space2`) for Tier-B mesh expansion scratch buffers.
pub const LEGACY_MESH_SPACE: u32 = 2;
/// `u0, space2` in `cs_6_6`: coalesced SoA vertex/primitive/index record buffer.
pub const SLOT_MESH_RECORDS: u8 = 0;
/// `u1, space2` in `cs_6_6`: per-draw metadata buffer (dword 0 = base record dword offset).
pub const SLOT_MESH_META: u8 = 1;
/// `t0, space2` in pull-`vs_6_6`: SRV view of the coalesced SoA record buffer.
pub const SLOT_MESH_SRV: u8 = 0;

/// Header dwords per group record: `[vertex_count, prim_count, 0, 0]`.
const HEADER_DWORDS: u32 = 4;
const MAX_ROWS: u32 = 32;

/// Coalesced SoA record layout shared between `cs_6_6` and pull-`vs_6_6`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpandedMeshLayout {
    pub max_vertices: u32,
    pub max_primitives: u32,
    pub vertex_dwords: u32,
    pub prim_dwords: u32,
    pub indices_at: u32,
    pub prims_at: u32,
    pub vertices_at: u32,
    pub record_dwords: u32,
    pub(crate) outputs: Vec<SigElement>,
    pub(crate) prims: Vec<SigElement>,
}

impl ExpandedMeshLayout {
    /// Computes the component-major SoA layout for `outputs` (`OSG1`) and `prims` (`PSG1`).
    pub(crate) fn new(
        outputs: &[SigElement],
        prims: &[SigElement],
        max_vertices: u32,
        max_primitives: u32,
    ) -> Result<Self, &'static str> {
        if outputs.iter().chain(prims).any(|e| e.row.is_none()) {
            return Err("mesh_expand: output element lacks a register row");
        }
        if !(1..=1023).contains(&max_vertices) || !(1..=1023).contains(&max_primitives) {
            return Err("mesh_expand: vertex/primitive maxima outside 1..=1023");
        }
        let max_rows = |els: &[SigElement]| {
            els.iter()
                .filter_map(|e| e.row)
                .map(|r| r + 1)
                .max()
                .unwrap_or(0)
        };
        let (v_rows, p_rows) = (max_rows(outputs), max_rows(prims));
        if v_rows > MAX_ROWS || p_rows > MAX_ROWS {
            return Err("mesh_expand: signature exceeds 32 register rows");
        }
        let vertex_dwords = v_rows.max(1) * 4;
        let prim_dwords = p_rows * 4;
        let indices_at = HEADER_DWORDS;
        let prims_at = indices_at + max_primitives;
        let vertices_at = prims_at + max_primitives * prim_dwords;
        let record_dwords = (vertices_at + max_vertices * vertex_dwords).next_multiple_of(4);
        Ok(Self {
            max_vertices,
            max_primitives,
            vertex_dwords,
            prim_dwords,
            indices_at,
            prims_at,
            vertices_at,
            record_dwords,
            outputs: outputs.to_vec(),
            prims: prims.to_vec(),
        })
    }

    /// Bytes occupied by one thread group's record (always a multiple of 16).
    pub fn record_bytes(&self) -> u32 {
        self.record_dwords * 4
    }

    /// Vertices pulled per thread group (`DrawInstanced(corners, groups, 0, 0)`).
    pub fn corners(&self) -> u32 {
        self.max_primitives * 3
    }

    /// Start dword and plane stride for vertex (`false`) or primitive (`true`) outputs.
    #[inline]
    pub fn plane(&self, primitive: bool) -> (u32, u32) {
        if primitive {
            (self.prims_at, self.max_primitives)
        } else {
            (self.vertices_at, self.max_vertices)
        }
    }

    #[inline]
    pub fn component(row: u32, col: u8) -> u32 {
        row * 4 + u32::from(col)
    }
}

/// Translated Tier-B compute expansion shader plus its matching pull-VS.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpandedMesh {
    pub compute: HostShader,
    pub vertex: HostShader,
    pub layout: ExpandedMeshLayout,
    pub vertices_per_group: u32,
}

/// Per-lowering state carried inside `Lower` while lowering a Tier-B `cs_6_6`.
pub(crate) struct ExpandState {
    pub layout: ExpandedMeshLayout,
    pub records_uav: V,
    pub group_base: V,
}

/// Returns `true` when `native` + `mesh` can be lowered through Tier-B SoA compute fallback.
pub fn is_expand_eligible(native: &NativeProgram, mesh: &MeshIo) -> bool {
    native.stage == HwStage::Ms
        && mesh.topology == 2
        && (1..=1023).contains(&mesh.max_vertices)
        && (1..=1023).contains(&mesh.max_primitives)
        && mesh.threads >= 1
}

/// Translates an ineligible `HwStage::Ms` container into `(cs_6_6, pull vs_6_6)`.
pub fn translate_expanded_mesh(
    container: &[u8],
    ps_dxil: Option<&[u8]>,
) -> Result<ExpandedMesh, ShaderError> {
    let c = Container::parse(container)?;
    let native = super::super::translated_program(&c)?;
    let StageIo::Ms(ms) = &native.io else {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "MeshExpand requested for a non-mesh shader",
        });
    };
    if !is_expand_eligible(&native, ms) {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "mesh shader is not eligible for Tier-B MeshExpand fallback",
        });
    }
    let p = crate::ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io_data = io::raise(&p, &native)?;
    let ps_inputs = match ps_dxil {
        Some(dxil) => {
            let pc = Container::parse(dxil)?;
            match pc.part(FourCC::ISG1) {
                Some(part) => Some(super::super::signature(part.data)?),
                None => Some(Vec::new()),
            }
        }
        None => None,
    };
    translate_expanded_mesh_built(&c, &native, &p, &st, &io_data, &res, ps_inputs.as_deref())
}

/// Lowering entry point for an already decoded/structured mesh shader program.
pub(crate) fn translate_expanded_mesh_built(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io_data: &io::Io,
    res: &resource::Resources,
    ps_inputs: Option<&[SigElement]>,
) -> Result<ExpandedMesh, ShaderError> {
    let StageIo::Ms(ms) = &native.io else {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "MeshExpand requested for a non-mesh shader",
        });
    };
    if !is_expand_eligible(native, ms) {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "mesh shader is not eligible for Tier-B MeshExpand fallback",
        });
    }
    let sig = |fourcc| -> Result<Vec<SigElement>, ShaderError> {
        match c.part(fourcc) {
            Some(part) => super::super::signature(part.data),
            None => Ok(Vec::new()),
        }
    };
    let outputs = sig(FourCC::OSG1)?;
    let mut prims = sig(FourCC::PSG1)?;
    prims.retain(|e| !matches!(e.kind, 10 | 30));
    for e in &mut prims {
        e.interp = 1;
    }
    let layout = ExpandedMeshLayout::new(&outputs, &prims, ms.max_vertices, ms.max_primitives)
        .map_err(|what| ShaderError::Unsupported { offset: 0, what })?;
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
        prims,
        mesh_stride,
    };
    let _rules = by_hash::enter(by_hash::rules(c));
    let _hash = by_hash::enter_hash(by_hash::hash(c));
    let _lowering = by_hash::enter_lowering(by_hash::lowering(c));
    let l = lower_expanded_with_widen(native, p, st, io_data, res, ms, &parts, &layout)?;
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
    let compute = HostShader {
        stage: HwStage::Cs,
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
        lds_meetings: l.lds_meetings,
        constant_reads: l.constant_reads,
        slot_views: l.slot_views,
        user_data_reg: l.user_data_reg,
        packed_t252: l.packed_t252,
        direct_constants: l.direct_constants,
        direct_manifest: None,
    };
    let bary_exact = bary::bary_mode() == bary::BaryMode::Exact;
    let vs_dxil = build_pull_vs(&layout, ps_inputs, bary_exact)?;
    let vertex = HostShader {
        stage: HwStage::Vs,
        dxil: vs_dxil,
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        global_samplers_mask: 0,
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0, 0],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
        user_data_reg: 0,
        packed_t252: false,
        direct_constants: Vec::new(),
        direct_manifest: None,
    };
    let vertices_per_group = layout.corners();
    Ok(ExpandedMesh {
        compute,
        vertex,
        layout,
        vertices_per_group,
    })
}

/// Lowers Tier-B `MeshExpand` `cs_6_6`, adding NVIDIA-only (`wave64 && host_uses_wave32()`)
/// recovery when `wave64 -> wave32` half-wave exchange hits a divergent branch (`GH #36`):
/// - For whole 64-lane console-wave groups (`threads >= 64 && threads % 64 == 0 && threads <= 2048`,
///   including `lds_bytes > 0`, e.g. `threads=128` or `256` with TGSM + uniform barriers), lowers
///   as exact 64-lane `lane_pairs` (each host Wave32 runs console lanes `n` and `n + 32` with
///   zero cross-wave exchange barriers). Multi-wave `pair_lanes` (`emit/bitcode/pairs.rs`) keeps
///   non-TGSM uninitialized globals and per-lane waiting barriers strictly rejected, while
///   uniform `dx.op.barrier(80, 1|8)` synchronizes all host waves across the group.
/// - For single-console-wave groups (`threads <= 64`), falls back to the widened-branch
///   retry loop.
///
/// AMD wave64 (`!host_uses_wave32()`) takes the untouched single-pass path identically.
#[inline]
fn can_try_lane_pairs(ms: &MeshIo) -> bool {
    ms.threads.is_multiple_of(64) && ms.threads >= 64 && ms.threads <= 2048
}

#[allow(clippy::too_many_arguments)]
fn lower_expanded_with_widen(
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io_data: &io::Io,
    res: &resource::Resources,
    ms: &MeshIo,
    base_parts: &lower::Parts<'_>,
    layout: &ExpandedMeshLayout,
) -> Result<lower::Lowered, ShaderError> {
    if !(native.wave64 && lower::host_uses_wave32()) {
        return lower::lower_expanded_mesh(base_parts, layout.clone());
    }
    lower::take_needs();
    let initial = lower::lower_expanded_mesh(base_parts, layout.clone());
    let mut needs = lower::take_needs();
    let mut stuck = !needs.is_empty()
        && matches!(&initial, Err(ShaderError::Unsupported { what, .. })
            if lower::needs_every_lane(what) || *what == lower::LANE_MASK);
    if !stuck {
        return initial;
    }
    if can_try_lane_pairs(ms)
        && let Ok(paired) =
            lower_expanded_lane_pairs(native, p, st, io_data, res, base_parts, layout)
    {
        return Ok(paired);
    }
    // Only widen when the whole threadgroup fits in one console wave (`<= 64` threads)
    // so `exchange_halves` barriers cannot diverge across multiple console waves.
    if ms.threads > 64 {
        return initial;
    }
    let mut wide: std::collections::HashSet<usize> =
        lower::branches_around_of(p, st, res, &needs)
            .unwrap_or_default()
            .into_iter()
            .collect();
    if wide.is_empty() {
        return initial;
    }
    let mut last_res;
    loop {
        let st_w = structure::structure_wide(p, &wide)?;
        let res_w = resource::track(p, &native.layout, native.stage, Some(&st_w))?;
        let parts_w = lower::Parts {
            native,
            p,
            st: &st_w,
            io: io_data,
            res: &res_w,
            inputs: Vec::new(),
            outputs: base_parts.outputs.clone(),
            prims: base_parts.prims.clone(),
            mesh_stride: base_parts.mesh_stride,
        };
        lower::take_needs();
        let attempt = lower::lower_expanded_mesh(&parts_w, layout.clone());
        needs = lower::take_needs();
        stuck = !needs.is_empty()
            && matches!(&attempt, Err(ShaderError::Unsupported { what, .. })
                if lower::needs_every_lane(what) || *what == lower::LANE_MASK);
        if !stuck {
            return attempt;
        }
        let more: Vec<usize> = lower::branches_around_of(p, &st_w, &res_w, &needs)
            .unwrap_or_default()
            .into_iter()
            .filter(|b| !wide.contains(b))
            .collect();
        last_res = attempt;
        if more.is_empty() {
            return last_res;
        }
        wide.extend(more);
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_expanded_lane_pairs(
    native: &NativeProgram,
    p: &ir::Program,
    per_lane: &structure::Structured,
    io_data: &io::Io,
    per_lane_res: &resource::Resources,
    base_parts: &lower::Parts<'_>,
    layout: &ExpandedMeshLayout,
) -> Result<lower::Lowered, ShaderError> {
    let wide: std::collections::HashSet<usize> = (0..p.blocks.len())
        .filter(|&b| per_lane.wave_any.get(b).copied().flatten().is_some())
        .collect();
    let st_lp = structure::structure_wide(p, &wide)?;
    let tracked = resource::track(p, &native.layout, native.stage, Some(&st_lp)).ok();
    let res_lp = tracked.as_ref().unwrap_or(per_lane_res);
    let parts_lp = lower::Parts {
        native,
        p,
        st: &st_lp,
        io: io_data,
        res: res_lp,
        inputs: Vec::new(),
        outputs: base_parts.outputs.clone(),
        prims: base_parts.prims.clone(),
        mesh_stride: base_parts.mesh_stride,
    };
    lower::take_needs();
    let r = lower::with_lane_pairs(|| lower::lower_expanded_mesh(&parts_lp, layout.clone()));
    lower::take_needs();
    r
}

/// Same as [`emit_cs_prologue_with_block`], returning `(records_uav, group_base, body_block)`.
pub(crate) fn emit_cs_prologue_with_block(
    s: &mut Shader,
    layout: &ExpandedMeshLayout,
) -> (V, V, usize) {
    let e = s.entry;
    let records = s.raw_uav_handle_in_space(LEGACY_MESH_SPACE, SLOT_MESH_RECORDS);
    let meta = s.raw_uav_handle_in_space(LEGACY_MESH_SPACE, SLOT_MESH_META);
    let zero = s.m.i32(0);
    let four = s.m.i32(4);
    let undef = s.m.undef(s.t.i32);

    let mask1 = s.m.i8(1);
    let i32t = s.t.i32;
    let res_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
    let base_ret = s.op(
        e,
        "rawBufferLoad.i32",
        Attr::ReadOnly,
        res_i32,
        139,
        &[meta, zero, undef, mask1, four],
    );
    let base_dword = s.m.extract(e, base_ret, 0);
    let gid = s.op(e, "groupId.i32", Attr::ReadNone, s.t.i32, 94, &[zero]);
    let rec_dw = s.m.i32(layout.record_dwords);
    let g_off = s.m.bin(e, Bin::Mul, gid, rec_dw);
    let group_base = s.m.bin(e, Bin::Add, base_dword, g_off);

    let flat = s.op(e, "flattenedThreadIdInGroup.i32", Attr::ReadNone, s.t.i32, 96, &[]);
    let is_t0 = s.m.cmp(e, pred::EQ, flat, zero);
    let hdr_blk = s.m.new_block();
    let precull_blk = s.m.new_block();
    s.m.terminate(e, Term::CondBr(is_t0, hdr_blk, precull_blk));

    let v_cnt = s.m.i32(layout.max_vertices);
    let p_cnt = s.m.i32(layout.max_primitives);
    let byte0 = s.m.bin(hdr_blk, Bin::Mul, group_base, four);
    let mask_f = s.m.i8(0xF);
    s.op(
        hdr_blk,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[records, byte0, undef, v_cnt, p_cnt, zero, zero, mask_f, four],
    );
    s.m.terminate(hdr_blk, Term::Br(precull_blk));

    let threads = s.threads.map(|t| t[0]).unwrap_or(64).max(1);
    let passes = layout.max_primitives.div_ceil(threads);
    let culled = s.m.i32(CULLED_PRIM);
    let mut cur = precull_blk;
    for pass in 0..passes {
        let idx = if pass == 0 {
            flat
        } else {
            let off = s.m.i32(pass * threads);
            s.m.bin(cur, Bin::Add, flat, off)
        };
        let in_b = s.m.cmp(cur, pred::IULT, idx, p_cnt);
        let st_blk = s.m.new_block();
        let nx_blk = s.m.new_block();
        s.m.terminate(cur, Term::CondBr(in_b, st_blk, nx_blk));
        let dw = s.m.i32(layout.indices_at);
        let dw = s.m.bin(st_blk, Bin::Add, dw, idx);
        let dw = s.m.bin(st_blk, Bin::Add, group_base, dw);
        let byte = s.m.bin(st_blk, Bin::Mul, dw, four);
        store_u32(s, st_blk, records, byte, culled);
        s.m.terminate(st_blk, Term::Br(nx_blk));
        cur = nx_blk;
    }
    let body = s.m.new_block();
    s.m.terminate(cur, Term::Br(body));
    (records, group_base, body)
}

/// Stores one component-major SoA output dword into `u0, space2`.
pub(crate) fn store_soa_component(
    s: &mut Shader,
    block: usize,
    state: &ExpandState,
    primitive: bool,
    row: u32,
    col: u8,
    flat: V,
    val_bits: V,
) {
    let (start, count) = state.layout.plane(primitive);
    let comp = ExpandedMeshLayout::component(row, col);
    let base = s.m.i32(start + comp * count);
    let dw = s.m.bin(block, Bin::Add, base, flat);
    let dw = s.m.bin(block, Bin::Add, state.group_base, dw);
    let four = s.m.i32(4);
    let byte = s.m.bin(block, Bin::Mul, dw, four);
    store_u32(s, block, state.records_uav, byte, val_bits);
}

/// Stores one packed primitive index dword (or `CULLED_PRIM`) into `u0, space2`.
pub(crate) fn store_prim_index(
    s: &mut Shader,
    block: usize,
    state: &ExpandState,
    flat: V,
    packed: V,
) {
    let base = s.m.i32(state.layout.indices_at);
    let dw = s.m.bin(block, Bin::Add, base, flat);
    let dw = s.m.bin(block, Bin::Add, state.group_base, dw);
    let four = s.m.i32(4);
    let byte = s.m.bin(block, Bin::Mul, dw, four);
    store_u32(s, block, state.records_uav, byte, packed);
}

fn store_u32(s: &mut Shader, block: usize, handle: V, byte: V, val: V) {
    let undef = s.m.undef(s.t.i32);
    let mask = s.m.i8(1);
    let align = s.m.i32(4);
    s.op(
        block,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[handle, byte, undef, val, undef, undef, undef, mask, align],
    );
}

fn load_u32(s: &mut Shader, block: usize, handle: V, byte: V) -> V {
    let undef = s.m.undef(s.t.i32);
    let mask = s.m.i8(1);
    let align = s.m.i32(4);
    let i32t = s.t.i32;
    let res_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
    let ret = s.op(
        block,
        "rawBufferLoad.i32",
        Attr::ReadOnly,
        res_i32,
        139,
        &[handle, byte, undef, mask, align],
    );
    s.m.extract(block, ret, 0)
}

#[derive(Clone, Copy)]
enum PullSource {
    Vertex(u32, u8),
    Prim(u32, u8),
    Weights,
    Zero,
}

fn same_sem(want: &SigElement, have: &SigElement) -> bool {
    want.kind == have.kind
        && want.index == have.index
        && (want.kind != 0 || want.name.eq_ignore_ascii_case(&have.name))
}

fn default_interp(kind: u8, comp: u8) -> u8 {
    match (kind, comp) {
        (3, _) => 4,
        (0 | 6 | 7, 9) => 2,
        (0, _) => 1,
        _ => 0,
    }
}

/// Builds the matching pull-VS (`vs_6_6`) reading `t0, space2`.
///
/// Features:
/// - Finite `(-2.0, -2.0, -2.0, 1.0)` cull (never QNAN!)
/// - Skips dead PS `ISG1` components when `ps_inputs` is `Some(...)`
/// - Forwards `PSG1` per-primitive attributes as `nointerpolation` (`interp = 1`)
/// - Emits optional `LARPBARY` `(1,0,0)/(0,1,0)/(0,0,1)` when `bary_exact` is true
pub(crate) fn build_pull_vs(
    layout: &ExpandedMeshLayout,
    ps_inputs: Option<&[SigElement]>,
    bary_exact: bool,
) -> Result<Vec<u8>, ShaderError> {
    let unsupported = |what| ShaderError::Unsupported { offset: 0, what };
    let find_src = |e: &SigElement| -> PullSource {
        if e.kind == 0 && e.name == bary::BARY_NAME {
            return PullSource::Weights;
        }
        if let Some(h) = layout.outputs.iter().find(|h| same_sem(e, h)) {
            return PullSource::Vertex(
                ExpandedMeshLayout::component(h.row.expect("checked"), h.col),
                h.cols,
            );
        }
        if let Some(h) = layout.prims.iter().find(|h| same_sem(e, h)) {
            return PullSource::Prim(
                ExpandedMeshLayout::component(h.row.expect("checked"), h.col),
                h.cols,
            );
        }
        PullSource::Zero
    };

    let mut out: Vec<(SigElement, PullSource)> = Vec::new();
    match ps_inputs {
        Some(ps) => {
            for e in ps.iter().filter(|e| matches!(e.kind, 0 | 3 | 4 | 5 | 6 | 7)) {
                if e.row.is_none() {
                    return Err(unsupported("mesh_expand pull-VS: PS input lacks a row"));
                }
                let src = find_src(e);
                let mut o = e.clone();
                if matches!(src, PullSource::Prim(_, _)) {
                    o.interp = 1; // PSG1 flat forwarding
                } else if o.interp == 0 {
                    o.interp = default_interp(o.kind, o.comp);
                }
                o.usage = (1u8 << o.cols) - 1;
                o.half = false;
                out.push((o, src));
            }
            // Keep rasterizer outputs (`SV_Position`, clip/cull) even if PS ignores them.
            for h in layout
                .outputs
                .iter()
                .filter(|h| matches!(h.kind, 3 | 4 | 5 | 6 | 7))
            {
                if !out.iter().any(|(e, _)| e.kind == h.kind && e.index == h.index) {
                    let row = out.iter().filter_map(|(e, _)| e.row).map(|r| r + 1).max().unwrap_or(0);
                    if row >= MAX_ROWS {
                        return Err(unsupported("mesh_expand pull-VS: exceeds 32 output rows"));
                    }
                    let mut o = h.clone();
                    o.row = Some(row);
                    o.interp = default_interp(o.kind, o.comp);
                    o.usage = (1u8 << o.cols) - 1;
                    let src = PullSource::Vertex(
                        ExpandedMeshLayout::component(h.row.expect("checked"), h.col),
                        h.cols,
                    );
                    out.push((o, src));
                }
            }
        }
        None => {
            for h in &layout.outputs {
                let mut o = h.clone();
                o.interp = default_interp(o.kind, o.comp);
                o.usage = (1u8 << o.cols) - 1;
                let src = PullSource::Vertex(
                    ExpandedMeshLayout::component(h.row.expect("checked"), h.col),
                    h.cols,
                );
                out.push((o, src));
            }
            for p in &layout.prims {
                let prow = p.row.expect("checked");
                let overlaps = out.iter().any(|(o, _)| {
                    o.row == Some(prow)
                        && (o.interp != 1 || (o.col < p.col + p.cols && p.col < o.col + o.cols))
                });
                let row = if overlaps {
                    out.iter().filter_map(|(e, _)| e.row).map(|r| r + 1).max().unwrap_or(0)
                } else {
                    prow
                };
                if row >= MAX_ROWS {
                    return Err(unsupported("mesh_expand pull-VS: exceeds 32 output rows"));
                }
                let mut o = p.clone();
                o.row = Some(row);
                o.interp = 1; // flat PSG1
                o.usage = (1u8 << o.cols) - 1;
                let src = PullSource::Prim(ExpandedMeshLayout::component(prow, p.col), p.cols);
                out.push((o, src));
            }
            if bary_exact {
                let row = out.iter().filter_map(|(e, _)| e.row).map(|r| r + 1).max().unwrap_or(0);
                if row >= MAX_ROWS {
                    return Err(unsupported("mesh_expand pull-VS: exceeds 32 rows for LARPBARY"));
                }
                out.push((
                    SigElement {
                        name: bary::BARY_NAME.into(),
                        index: 0,
                        kind: 0,
                        comp: 9,
                        interp: 2,
                        row: Some(row),
                        col: 0,
                        cols: 3,
                        usage: 0x7,
                        half: false,
                    },
                    PullSource::Weights,
                ));
            }
        }
    }
    // DXIL requires all elements packed into the same output register row to share one
    // compatible interpolation mode: any integer or flat (`1`) element forces the row flat,
    // otherwise all siblings in the row adopt the first element's mode.
    {
        let mut rows: std::collections::HashMap<u32, (bool, Option<u8>)> =
            std::collections::HashMap::new();
        for (e, _) in &out {
            if e.interp == 0 {
                continue;
            }
            let Some(row) = e.row else { continue };
            let entry = rows.entry(row).or_insert((false, None));
            if e.interp == 1 || !matches!(e.comp, 8 | 9) {
                entry.0 = true;
            } else if entry.1.is_none() {
                entry.1 = Some(e.interp);
            }
        }
        for (e, _) in &mut out {
            if e.interp == 0 {
                continue;
            }
            let Some(&(flat, first)) = e.row.and_then(|r| rows.get(&r)) else {
                continue;
            };
            if flat {
                e.interp = 1;
            } else if let Some(mode) = first {
                e.interp = mode;
            }
        }
    }
    if !out.iter().any(|(e, _)| e.kind == 3) {
        return Err(unsupported("mesh_expand pull-VS: missing SV_Position output"));
    }

    let mut s = Shader::new(false);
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
    s.outputs = out.iter().map(|(e, _)| e.clone()).collect();

    let e = s.entry;
    let srv = s.raw_srv_handle_in_space(LEGACY_MESH_SPACE, SLOT_MESH_SRV);
    let undef = s.m.undef(s.t.i32);
    let zero = s.m.i32(0);
    let one = s.m.i32(1);
    let three = s.m.i32(3);
    let four = s.m.i32(4);

    let col0 = s.m.i8(0);
    let vid = s.op(e, "loadInput.i32", Attr::ReadNone, s.t.i32, 4, &[zero, zero, col0, undef]);
    let gid = s.op(e, "loadInput.i32", Attr::ReadNone, s.t.i32, 4, &[one, zero, col0, undef]);
    let prim = s.m.bin(e, Bin::UDiv, vid, three);
    let corner = s.m.bin(e, Bin::URem, vid, three);

    let rec_dw = s.m.i32(layout.record_dwords);
    let group_base = s.m.bin(e, Bin::Mul, gid, rec_dw);

    let v_byte = s.m.bin(e, Bin::Mul, group_base, four);
    let v_cnt = load_u32(&mut s, e, srv, v_byte);
    let p_cnt_dw = s.m.bin(e, Bin::Add, group_base, one);
    let p_byte = s.m.bin(e, Bin::Mul, p_cnt_dw, four);
    let p_cnt = load_u32(&mut s, e, srv, p_byte);

    let degen_blk = s.m.new_block();
    let idx_blk = s.m.new_block();
    let emit_blk = s.m.new_block();

    let max_p = s.m.i32(layout.max_primitives);
    let p_cap = s.m.op_min_u32(e, p_cnt, max_p);
    let p_ok = s.m.cmp(e, pred::IULT, prim, p_cap);
    s.m.terminate(e, Term::CondBr(p_ok, idx_blk, degen_blk));

    let indices_at_v = s.m.i32(layout.indices_at);
    let idx_off = s.m.bin(idx_blk, Bin::Add, group_base, indices_at_v);
    let idx_off = s.m.bin(idx_blk, Bin::Add, idx_off, prim);
    let idx_byte = s.m.bin(idx_blk, Bin::Mul, idx_off, four);
    let packed = load_u32(&mut s, idx_blk, srv, idx_byte);
    let not_culled = s.m.cmp(idx_blk, pred::SGE, packed, zero);
    let ten = s.m.i32(10);
    let mask10 = s.m.i32(0x3FF);
    let shift = s.m.bin(idx_blk, Bin::Mul, corner, ten);
    let v_idx = s.m.bin(idx_blk, Bin::LShr, packed, shift);
    let v_idx = s.m.bin(idx_blk, Bin::And, v_idx, mask10);
    let max_v = s.m.i32(layout.max_vertices);
    let v_cap = s.m.op_min_u32(idx_blk, v_cnt, max_v);
    let v_ok = s.m.cmp(idx_blk, pred::IULT, v_idx, v_cap);
    let ok = s.m.bin(idx_blk, Bin::And, not_culled, v_ok);
    s.m.terminate(idx_blk, Term::CondBr(ok, emit_blk, degen_blk));

    let f_zero = s.m.f32(0);
    let f_one = s.m.f32(1.0_f32.to_bits());
    let i_zero = s.m.i32(0);
    for (out_id, (o, src)) in out.iter().enumerate() {
        let is_float = o.comp == 9;
        let op_name = if is_float {
            "storeOutput.f32"
        } else {
            "storeOutput.i32"
        };
        let id_v = s.m.i32(out_id as u32);
        let row0 = s.m.i32(0);
        for col in 0..o.cols {
            let val = match *src {
                PullSource::Vertex(first_comp, avail) if col < avail => {
                    let (start, count) = layout.plane(false);
                    let dw_off = s.m.i32(start + (first_comp + u32::from(col)) * count);
                    let dw = s.m.bin(emit_blk, Bin::Add, group_base, dw_off);
                    let dw = s.m.bin(emit_blk, Bin::Add, dw, v_idx);
                    let byte = s.m.bin(emit_blk, Bin::Mul, dw, four);
                    let raw = load_u32(&mut s, emit_blk, srv, byte);
                    if is_float {
                        s.m.cast(emit_blk, Cast::Bitcast, raw, s.t.f32)
                    } else {
                        raw
                    }
                }
                PullSource::Prim(first_comp, avail) if col < avail => {
                    let (start, count) = layout.plane(true);
                    let dw_off = s.m.i32(start + (first_comp + u32::from(col)) * count);
                    let dw = s.m.bin(emit_blk, Bin::Add, group_base, dw_off);
                    let dw = s.m.bin(emit_blk, Bin::Add, dw, prim);
                    let byte = s.m.bin(emit_blk, Bin::Mul, dw, four);
                    let raw = load_u32(&mut s, emit_blk, srv, byte);
                    if is_float {
                        s.m.cast(emit_blk, Cast::Bitcast, raw, s.t.f32)
                    } else {
                        raw
                    }
                }
                PullSource::Weights if col < 3 => {
                    let col_i = s.m.i32(u32::from(col));
                    let hit = s.m.cmp(emit_blk, pred::EQ, corner, col_i);
                    s.m.select(emit_blk, hit, f_one, f_zero)
                }
                _ => {
                    if is_float {
                        f_zero
                    } else {
                        i_zero
                    }
                }
            };
            let col_v = s.m.i8(col);
            s.op(
                emit_blk,
                op_name,
                Attr::NoUnwind,
                s.t.void,
                5,
                &[id_v, row0, col_v, val],
            );
        }
    }
    s.m.terminate(emit_blk, Term::Ret);

    emit_culled_outputs(&mut s, degen_blk);
    s.m.terminate(degen_blk, Term::Ret);
    Ok(s.finish())
}

/// Extension trait for clean unsigned min inside `build_pull_vs`.
trait MinU32 {
    fn op_min_u32(&mut self, block: usize, a: V, b: V) -> V;
}

impl MinU32 for super::super::bitcode::Module {
    fn op_min_u32(&mut self, block: usize, a: V, b: V) -> V {
        let lt = self.cmp(block, pred::IULT, a, b);
        self.select(block, lt, a, b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{SFI0_FORBIDDEN_LEGACY, read_sfi0};
    use super::super::super::validator::Validator;

    fn sig_el(name: &str, kind: u8, comp: u8, interp: u8, row: u32, cols: u8) -> SigElement {
        SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp,
            interp,
            row: Some(row),
            col: 0,
            cols,
            usage: (1u8 << cols) - 1,
            half: false,
        }
    }

    #[test]
    fn expanded_cs_and_pull_vs_validate_with_clean_sfi0() {
        let outputs = vec![
            sig_el("SV_Position", 3, 9, 4, 0, 4),
            sig_el("TEXCOORD", 0, 9, 2, 1, 2),
        ];
        let prims = vec![sig_el("COLOR", 0, 9, 1, 0, 4)];
        let layout = ExpandedMeshLayout::new(&outputs, &prims, 64, 32).unwrap();
        assert_eq!(layout.record_bytes() % 16, 0);
        assert_eq!(layout.corners(), 96);

        // Synthetic Tier-B compute expansion shader (u0, u1 in space2).
        let mut cs = Shader::new(false);
        cs.threads = Some([64, 1, 1]);
        let (records, group_base, body) = emit_cs_prologue_with_block(&mut cs, &layout);
        let state = ExpandState {
            layout: layout.clone(),
            records_uav: records,
            group_base,
        };
        let flat = cs.op(body, "flattenedThreadIdInGroup.i32", Attr::ReadNone, cs.t.i32, 96, &[]);
        let v_one = cs.m.i32(1.0_f32.to_bits());
        let v_half = cs.m.i32(0.5_f32.to_bits());
        let v_tri = cs.m.i32(0 | (1 << 10) | (2 << 20));
        store_soa_component(&mut cs, body, &state, false, 0, 3, flat, v_one);
        store_soa_component(&mut cs, body, &state, true, 0, 0, flat, v_half);
        store_prim_index(&mut cs, body, &state, flat, v_tri);
        cs.m.terminate(body, Term::Ret);
        let mut cs_dxil = cs.finish();
        assert_eq!(read_sfi0(&cs_dxil) & SFI0_FORBIDDEN_LEGACY, 0);

        // Matching pull-VS (t0 in space2) with PSG1 flat forwarding + LARPBARY.
        let mut vs_dxil = build_pull_vs(&layout, None, true).unwrap();
        assert_eq!(read_sfi0(&vs_dxil) & SFI0_FORBIDDEN_LEGACY, 0);
        let vs_c = Container::parse(&vs_dxil).unwrap();
        let osg = super::super::super::signature(vs_c.part(FourCC::OSG1).unwrap().data).unwrap();
        assert!(osg.iter().any(|e| e.name == bary::BARY_NAME));
        let color_el = osg.iter().find(|e| e.name == "COLOR").expect("COLOR output");
        let psv_modes =
            super::super::super::psv_interps(vs_c.part(FourCC::PSV0).unwrap().data, false)
                .expect("PSV0 interps");
        let color_row = color_el.row.expect("COLOR row");
        assert_eq!(
            psv_modes.get(&(true, color_row, color_el.col, 0)).copied(),
            Some(1),
            "PSG1 COLOR attribute must be marked flat (nointerpolation = 1) in PSV0"
        );

        // Dead PS component elimination: PS only reads SV_Position + COLOR.
        let ps_in = vec![
            sig_el("SV_Position", 3, 9, 4, 0, 4),
            sig_el("COLOR", 0, 9, 1, 1, 4),
        ];
        let mut vs_pruned = build_pull_vs(&layout, Some(&ps_in), false).unwrap();
        let vp_osg = super::super::super::signature(
            Container::parse(&vs_pruned).unwrap().part(FourCC::OSG1).unwrap().data,
        )
        .unwrap();
        assert!(!vp_osg.iter().any(|e| e.name == "TEXCOORD"));
        assert!(!vp_osg.iter().any(|e| e.name == bary::BARY_NAME));

        let parse_psv_bindings = |dxil: &[u8]| -> Vec<(u32, u32, u32)> {
            let c = Container::parse(dxil).unwrap();
            let psv = c.part(FourCC(*b"PSV0")).unwrap().data;
            let info_sz = u32::from_le_bytes(psv[0..4].try_into().unwrap()) as usize;
            let mut pos = 4 + info_sz;
            let cnt = u32::from_le_bytes(psv[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            let mut out = Vec::with_capacity(cnt);
            if cnt > 0 {
                let sz = u32::from_le_bytes(psv[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                for i in 0..cnt {
                    let b = &psv[pos + i * sz..pos + (i + 1) * sz];
                    let kind = u32::from_le_bytes(b[0..4].try_into().unwrap());
                    let space = u32::from_le_bytes(b[4..8].try_into().unwrap());
                    let reg = u32::from_le_bytes(b[8..12].try_into().unwrap());
                    out.push((kind, space, reg));
                }
            }
            out
        };
        // `RAW_BUFFERS` (1 << 4) lives in DXIL `dx.entryPoints` ShaderFlags (not `SFI0`, where
        // `0x10` is legacy min-precision); verify `PSV0` `ResBind` + `dxil.dll` validation here.
        let cs_binds = parse_psv_bindings(&cs_dxil);
        assert!(
            cs_binds.contains(&(7, LEGACY_MESH_SPACE, u32::from(SLOT_MESH_RECORDS))),
            "ExpandedCS PSV0 missing u0,space2: {cs_binds:?}"
        );
        let vs_binds = parse_psv_bindings(&vs_dxil);
        assert!(
            vs_binds.contains(&(4, LEGACY_MESH_SPACE, u32::from(SLOT_MESH_SRV))),
            "pull-VS PSV0 missing t0,space2: {vs_binds:?}"
        );
        let vp_binds = parse_psv_bindings(&vs_pruned);
        assert!(
            vp_binds.contains(&(4, LEGACY_MESH_SPACE, u32::from(SLOT_MESH_SRV))),
            "pruned pull-VS PSV0 missing t0,space2: {vp_binds:?}"
        );

        // PS inputs with interp=0 (e.g. adb3ace5/45f08139 SV_Position & SV_ClipDistance) must
        // receive default DXIL interpolation modes (4=noperspective, 2=linear).
        let clip_outputs = vec![
            sig_el("SV_Position", 3, 9, 4, 0, 4),
            sig_el("SV_ClipDistance", 6, 9, 2, 1, 4),
            sig_el("TEXCOORD", 0, 9, 2, 2, 2),
        ];
        let clip_layout = ExpandedMeshLayout::new(&clip_outputs, &[], 64, 32).unwrap();
        let ps_zero_interp = vec![
            sig_el("SV_Position", 3, 9, 0, 0, 4),
            sig_el("SV_ClipDistance", 6, 9, 0, 1, 4),
            sig_el("TEXCOORD", 0, 9, 2, 2, 2),
        ];
        let mut vs_interp = build_pull_vs(&clip_layout, Some(&ps_zero_interp), false).unwrap();
        assert_eq!(read_sfi0(&vs_interp) & SFI0_FORBIDDEN_LEGACY, 0);
        assert!(parse_psv_bindings(&vs_interp).contains(&(4, LEGACY_MESH_SPACE, u32::from(SLOT_MESH_SRV))));
        let vi_c = Container::parse(&vs_interp).unwrap();
        let vi_modes =
            super::super::super::psv_interps(vi_c.part(FourCC::PSV0).unwrap().data, false)
                .expect("PSV0 interps");
        assert_eq!(vi_modes.get(&(true, 0, 0, 0)).copied(), Some(4), "SV_Position must be noperspective (4)");
        assert_eq!(vi_modes.get(&(true, 1, 0, 0)).copied(), Some(2), "SV_ClipDistance must be linear (2)");

        if let Some(p) = Validator::default_path() {
            let mut v = Validator::load(Some(&p)).unwrap();
            v.validate(&mut cs_dxil).expect("validate MeshExpand CS");
            v.validate(&mut vs_dxil).expect("validate MeshExpand pull-VS");
            v.validate(&mut vs_pruned).expect("validate pruned MeshExpand pull-VS");
            v.validate(&mut vs_interp).expect("validate default-interp MeshExpand pull-VS");
        }
    }

    #[test]
    fn lane_pairs_gate_and_multi_wave_lds_mesh_expand_validate() {
        let mesh_io = |threads: u32, lds_bytes: u32| MeshIo {
            outputs: Vec::new(),
            clip_cntl: 0,
            threads,
            max_vertices: 64,
            max_primitives: 32,
            topology: 2,
            lds_bytes,
        };
        assert!(can_try_lane_pairs(&mesh_io(64, 256)));
        assert!(can_try_lane_pairs(&mesh_io(128, 256)));
        assert!(can_try_lane_pairs(&mesh_io(256, 1024)));
        assert!(!can_try_lane_pairs(&mesh_io(0, 0)));
        assert!(!can_try_lane_pairs(&mesh_io(96, 256)));
        assert!(!can_try_lane_pairs(&mesh_io(2112, 256)));

        let outputs = vec![sig_el("SV_Position", 3, 9, 4, 0, 4)];
        let layout = ExpandedMeshLayout::new(&outputs, &[], 64, 32).unwrap();

        let build_cs = |threads: u32, lds_dwords: u32| {
            let mut cs = Shader::new(false);
            cs.threads = Some([threads, 1, 1]);
            cs.wave_size = Some(64);
            cs.lds_dwords = lds_dwords;
            let (records, group_base, body) = emit_cs_prologue_with_block(&mut cs, &layout);
            let state = ExpandState {
                layout: layout.clone(),
                records_uav: records,
                group_base,
            };
            let flat = cs.op(body, "flattenedThreadIdInGroup.i32", Attr::ReadNone, cs.t.i32, 96, &[]);
            let lds = cs.lds();
            let mask = cs.m.i32(lds_dwords - 1);
            let w_idx = cs.m.bin(body, Bin::And, flat, mask);
            let w_ptr = cs.m.element(body, lds, w_idx);
            cs.m.store(body, w_ptr, flat);
            // Uniform group memory barrier synchronizes all physical Wave32 host waves.
            let bar_mode = cs.m.i32(1 | 8);
            cs.op(body, "barrier", Attr::NoDuplicate, cs.t.void, 80, &[bar_mode]);
            let xor64 = cs.m.i32(64);
            let peer = cs.m.bin(body, Bin::Xor, flat, xor64);
            let r_idx = cs.m.bin(body, Bin::And, peer, mask);
            let r_ptr = cs.m.element(body, lds, r_idx);
            let val = cs.m.load(body, r_ptr);
            let max_v = cs.m.i32(layout.max_vertices);
            let in_v = cs.m.cmp(body, pred::IULT, flat, max_v);
            let st_blk = cs.m.new_block();
            let done_blk = cs.m.new_block();
            cs.m.terminate(body, Term::CondBr(in_v, st_blk, done_blk));
            store_soa_component(&mut cs, st_blk, &state, false, 0, 0, flat, val);
            cs.m.terminate(st_blk, Term::Br(done_blk));
            cs.m.terminate(done_blk, Term::Ret);
            cs
        };

        for (threads, lds_dwords) in [(128u32, 128u32), (256u32, 256u32)] {
            let mut cs = build_cs(threads, lds_dwords);
            cs.pair_lanes(1 | 8)
                .unwrap_or_else(|e| panic!("pair_lanes failed for threads={threads}: {e}"));
            assert_eq!(cs.threads, Some([threads / 2, 1, 1]));
            assert_eq!(cs.wave_size, Some(32));
            let mut dxil = cs.finish();
            assert_eq!(read_sfi0(&dxil) & SFI0_FORBIDDEN_LEGACY, 0);
            if let Some(p) = Validator::default_path() {
                let mut v = Validator::load(Some(&p)).unwrap();
                v.validate(&mut dxil)
                    .unwrap_or_else(|e| panic!("DXIL invalid for threads={threads}: {e}"));
            } else {
                panic!("dxil.dll validator not found");
            }
        }

        // Non-multiple-of-64 wave groups (`threads == 96`) remain refused cleanly.
        let mut cs96 = build_cs(96, 128);
        assert!(cs96.pair_lanes(1 | 8).is_err());
    }

    #[test]
    #[ignore = "offline wave32 MeshExpand probe over real corpus"]
    fn legacy_mesh_wave32_corpus_probe() {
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
        let cfg = super::super::LegacyShaderConfig {
            mesh_emul: true,
            bary_compat: true,
            no_rt_miss: true,
            no_native_16bit: true,
            bary_exact: false,
            nan_scrub: false,
        };
        let targets: std::collections::HashSet<&'static str> = [
            "170cce65ba18927b",
            "303fb5f0bcdd4ced",
            "42b6510162772158",
            "63083c777948927a",
            "0bd4d80ad23b106b",
            "e448056c76f7cba9",
            "3e3a42eff1581db4",
            "08af929a0b50ab01",
        ]
        .into_iter()
        .collect();
        struct WaveGuard(Option<bool>);
        impl Drop for WaveGuard {
            fn drop(&mut self) {
                lower::TEST_HOST_WAVE32.set(self.0);
            }
        }
        let _wg = WaveGuard(lower::TEST_HOST_WAVE32.replace(Some(true)));
        let mut seen = std::collections::HashSet::new();
        let mut val = Validator::default_path().and_then(|p| Validator::load(Some(&p)).ok());
        let (mut ok, mut err, mut dxil_fail, mut target_ok, mut target_err) = (0, 0, 0, 0, 0);
        let probe_all = std::env::var_os("LARP_PROBE_ALL").is_some_and(|v| v == "1");
        super::super::with_config(cfg, || {
            while let Some((len, tail)) = rest.split_first_chunk::<4>() {
                let Some((raw, tail)) = tail.split_at_checked(u32::from_le_bytes(*len) as usize) else {
                    break;
                };
                rest = tail;
                let h = blake3::hash(raw).to_hex()[..16].to_owned();
                if !seen.insert(h.clone()) {
                    continue;
                }
                let is_target = targets.contains(h.as_str());
                if !probe_all && !is_target && super::super::mesh_corner::is_corner_eligible_container(raw) {
                    continue;
                }
                let Ok(parsed) = Container::parse(raw) else { continue };
                let Ok(nat) = super::super::super::translated_program(&parsed) else { continue };
                let StageIo::Ms(ref ms) = nat.io else { continue };
                let need_expand = is_target
                    || !super::super::mesh_corner::is_corner_eligible_container(raw)
                    || (probe_all && super::super::mesh_corner::translate_corner_mesh(raw).is_err());
                if !need_expand {
                    continue;
                }
                match translate_expanded_mesh(raw, None) {
                    Ok(mut em) => {
                        ok += 1;
                        if is_target {
                            target_ok += 1;
                            eprintln!(
                                "TARGET OK {h}: threads={} wave64={} lds={} max_v={} max_p={} wave_size_cs=ok",
                                ms.threads, nat.wave64, ms.lds_bytes, ms.max_vertices, ms.max_primitives
                            );
                        }
                        if let Some(v) = val.as_mut() {
                            for d in [&mut em.compute.dxil, &mut em.vertex.dxil] {
                                if let Err(e) = v.validate(d) {
                                    dxil_fail += 1;
                                    eprintln!("DXIL FAIL {h}: {e}");
                                }
                            }
                        }
                    }
                    Err(e) => {
                        err += 1;
                        if is_target {
                            target_err += 1;
                        }
                        eprintln!(
                            "EXPAND-W32 ERR {h} (target={is_target}): threads={} wave64={} lds={} max_v={} max_p={} err={e}",
                            ms.threads, nat.wave64, ms.lds_bytes, ms.max_vertices, ms.max_primitives
                        );
                    }
                }
            }
        });
        eprintln!(
            "WAVE32 MESH EXPAND PROBE: ok={ok} err={err} dxil_fail={dxil_fail} target_ok={target_ok} target_err={target_err}"
        );
        assert_eq!(dxil_fail, 0);
    }
}
