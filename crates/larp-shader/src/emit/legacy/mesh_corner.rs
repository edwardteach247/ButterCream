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

use std::collections::{HashMap, HashSet};

use super::super::bitcode::{Attr, Bin, Term, V, pred};
use super::super::container::SigElement;
use super::super::shader::Shader;
use super::super::{HostShader, StaticSampler, by_hash, comparison_filter, lower};
use super::{CULLED_PRIM, bary};
use crate::dxbc::{Container, FourCC};
use crate::gfx10::{Fields, Operand};
use crate::io::{Input, Target};
use crate::native::{HwStage, MeshIo, NativeProgram, StageIo};
use crate::{ShaderError, io, ir, resource, structure};
use crate::ir::{Exit, Reg, Value};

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
    let has_cull_prim = prims.iter().any(|e| e.kind == 30);
    let _rules = by_hash::enter(by_hash::rules(c));
    let _hash = by_hash::enter_hash(by_hash::hash(c));
    let _lowering = by_hash::enter_lowering(by_hash::lowering(c));
    let l = lower::lower_corner_mesh(&parts, has_cull_prim)?;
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

fn sym_or(a: Sym, b: Sym, max_p: u32) -> Option<Sym> {
    if let (Sym::Const(x), Sym::Const(y)) = (a, b) {
        return Some(Sym::Const(x | y));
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

/// Strictly, conservatively proves that a `MeshCorner`-eligible mesh shader emits exact
/// unculled identity triangle indices `(3*p, 3*p+1, 3*p+2)` for every valid primitive `p`.
///
/// Rejects (returns `false`) unless ALL invariants hold:
/// - Zero `SV_CullPrimitive` (`!has_cull_prim`)
/// - Zero memory/UAV stores or atomics anywhere in the program
/// - Exactly one `Target::Primitive` export, uncompressed, unguarded (`st.guards == None`)
/// - Export block is outside all loops and `gone` regions and dominates every reachable exit
/// - Exported value is symbolically proven equal to `pack(3*t, 3*t+1, 3*t+2)` with zero
///   cull bit (bit 31 == 0), zero edge flags, and zero remapping, where `t` is the exact
///   flattened console thread index in `0..threads-1`.
pub(crate) fn prove_identity_prim_export(
    p: &ir::Program,
    st: &structure::Structured,
    io_data: &io::Io,
    ms: &MeshIo,
    has_cull_prim: bool,
) -> bool {
    if has_cull_prim || ms.max_primitives == 0 || ms.max_vertices == 0 || ms.topology != 2 {
        return false;
    }
    if p.blocks.is_empty() {
        return false;
    }
    if p.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(is_mem_store_or_atomic)
    {
        return false;
    }
    let mut prim_exports = io_data.exports.iter().filter(|e| e.target == Target::Primitive);
    let Some(exp) = prim_exports.next() else {
        return false;
    };
    if prim_exports.next().is_some() || exp.compressed {
        return false;
    }
    let Some(exp_val) = exp.values[0] else {
        return false;
    };
    let (exp_b, exp_i) = exp.site;
    if st.guards.get(exp_b).and_then(|g| g.get(exp_i)).and_then(|g| *g).is_some() {
        return false;
    }
    // Reject if export block lies inside any loop.
    {
        let mut seen = vec![false; p.blocks.len()];
        let mut stack = p.blocks[exp_b].exit.successors().to_vec();
        while let Some(b) = stack.pop() {
            if b == exp_b {
                return false;
            }
            if !std::mem::replace(&mut seen[b], true) {
                stack.extend(p.blocks[b].exit.successors());
            }
        }
    }
    // Reject if any path from entry can reach Exit::End / Exit::Indirect without passing `exp_b`.
    if exp_b != 0 {
        let mut seen = vec![false; p.blocks.len()];
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            if matches!(p.blocks[b].exit, Exit::End | Exit::Indirect) {
                return false;
            }
            for s in p.blocks[b].exit.successors() {
                if s != exp_b && !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
    }
    // Reject if `exp_b` lies inside any `gone` region.
    if crate::ir::gone_on() && crate::ir::left(p).iter().any(|l| l.region[exp_b]) {
        return false;
    }

    let wave_size = if p.wave64 { 64u32 } else { 32u32 };
    let single_wave = ms.threads <= wave_size;
    let max_p = ms.max_primitives;
    let mut defs: HashMap<Value, (usize, usize)> = HashMap::new();
    for (b, blk) in p.blocks.iter().enumerate() {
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
                    if r == Reg::S(3) && !defs.contains_key(&v) {
                        wave_info_vals.insert(v);
                    }
                }
            }
        }
    }

    fn eval_op(
        op: &Operand,
        inst: &ir::Inst,
        defs: &HashMap<Value, (usize, usize)>,
        p: &ir::Program,
        st: &structure::Structured,
        wave_info_vals: &HashSet<Value>,
        wave_size: u32,
        single_wave: bool,
        max_p: u32,
        threads: u32,
        memo: &mut HashMap<Value, Option<Sym>>,
        depth: u32,
    ) -> Option<Sym> {
        match *op {
            Operand::Const(c) => crate::resource::inline(c).map(Sym::Const),
            Operand::Literal(lit) => Some(Sym::Const(lit)),
            Operand::Scalar { code, dwords: 1 } => {
                let v = inst.read(Reg::S(code))?;
                eval_val(v, defs, p, st, wave_info_vals, wave_size, single_wave, max_p, threads, memo, depth)
            }
            Operand::Vector { reg, dwords: 1 } => {
                let v = inst.read(Reg::V(reg))?;
                eval_val(v, defs, p, st, wave_info_vals, wave_size, single_wave, max_p, threads, memo, depth)
            }
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_val(
        v: Value,
        defs: &HashMap<Value, (usize, usize)>,
        p: &ir::Program,
        st: &structure::Structured,
        wave_info_vals: &HashSet<Value>,
        wave_size: u32,
        single_wave: bool,
        max_p: u32,
        threads: u32,
        memo: &mut HashMap<Value, Option<Sym>>,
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
            return None;
        };
        if st.guards.get(b).and_then(|g| g.get(i)).and_then(|g| *g).is_some() {
            memo.insert(v, None);
            return None;
        }
        let inst = &p.blocks[b].insts[i];
        let name = inst.name();
        let mut ev = |op: &Operand| {
            eval_op(
                op,
                inst,
                defs,
                p,
                st,
                wave_info_vals,
                wave_size,
                single_wave,
                max_p,
                threads,
                memo,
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
                ("s_or_b32", [a, b], _) => sym_or(ev(a)?, ev(b)?, max_p),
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
                ("v_lshl_add_u32", [a, sh, c]) => {
                    let Sym::Const(s) = ev(sh)? else { return None };
                    let shifted = sym_shl(ev(a)?, s, max_p)?;
                    sym_add(shifted, ev(c)?, max_p, wave_size)
                }
                ("v_lshl_or_b32", [a, sh, c]) => {
                    let Sym::Const(s) = ev(sh)? else { return None };
                    let shifted = sym_shl(ev(a)?, s, max_p)?;
                    sym_or(shifted, ev(c)?, max_p)
                }
                ("v_add_u32" | "v_add_nc_u32" | "v_add_co_u32", [a, b]) => {
                    sym_add(ev(a)?, ev(b)?, max_p, wave_size)
                }
                ("v_or_b32", [a, b]) => sym_or(ev(a)?, ev(b)?, max_p),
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
        memo.insert(v, res);
        res
    }

    let mut memo = HashMap::new();
    let Some(sym) = eval_val(
        exp_val,
        &defs,
        p,
        st,
        &wave_info_vals,
        wave_size,
        single_wave,
        max_p,
        ms.threads,
        &mut memo,
        0,
    ) else {
        return false;
    };
    matches!(
        sym.as_packed(max_p),
        Some([Lin { a: 3, b: 0 }, Lin { a: 3, b: 1 }, Lin { a: 3, b: 2 }])
    )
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
        let p01 = sym_or(i0, sym_shl(i1, 10, 64).unwrap(), 64).unwrap();
        let p012 = sym_or(p01, sym_shl(i2, 20, 64).unwrap(), 64).unwrap();
        assert_eq!(
            p012.as_packed(64),
            Some([
                Lin { a: 3, b: 0 },
                Lin { a: 3, b: 1 },
                Lin { a: 3, b: 2 },
            ])
        );
        // Swapped winding (3*t, 3*t+2, 3*t+1) != identity.
        let swap01 = sym_or(i0, sym_shl(i2, 10, 64).unwrap(), 64).unwrap();
        let swap = sym_or(swap01, sym_shl(i1, 20, 64).unwrap(), 64).unwrap();
        assert_ne!(
            swap.as_packed(64),
            Some([
                Lin { a: 3, b: 0 },
                Lin { a: 3, b: 1 },
                Lin { a: 3, b: 2 },
            ])
        );
        // Cull bit (bit 31) rejected strictly.
        assert_eq!(sym_or(p012, Sym::Const(CULLED_PRIM), 64), None);
        // Unsafe OR of `(3*t) | 1` must be rejected (`3` is odd, overlaps bit 0!).
        assert_eq!(sym_or(i0, Sym::Const(1), 64), None);
        // Safe OR of `(4*t) | 1` is provably disjoint (`4` has 2 trailing zeros).
        assert!(sym_or(Sym::ThreadLin(Lin { a: 4, b: 0 }), Sym::Const(1), 64).is_some());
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
}
