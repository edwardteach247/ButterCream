//! Barycentrics compatibility wall (`NM-1a` Fast zero-GS default, `NM-1b` Exact opt-in).
//!
//! Clean-room synthesis after:
//! - `DanShag/deVIant` (`f1c6092`, zero-GS `Mode::NoGs` hardware-interpolation fallback)
//! - `gabztoo/LumeGX-RDNA1` & `BluTiger/larp-amd-rdna1` (synthetic `LARPBARY` / `LARPV1_*`
//!   / `LARPV2_*` inputs + 3-vertex passthrough triangle-inputs GS for VS+PS pipelines)
//! All `GPL-3.0-or-later`.

use super::super::bitcode::{Attr, Term, V};
use super::super::container::SigElement;
use super::super::shader::{Geometry, Shader};
use crate::ShaderError;
use crate::dxbc::{Container, FourCC};

/// Synthetic float3 barycentric weights semantic (`(1,0,0)`, `(0,1,0)`, `(0,0,1)`).
pub const BARY_NAME: &str = "LARPBARY";
/// Prefix for synthetic flat per-vertex attribute copies (`LARPV1_<NAME>`, `LARPV2_<NAME>`).
pub const VERTEX_PREFIX: &str = "LARPV";

/// Maximum output scalars per GS invocation (`vertices * components`).
const MAX_SCALARS: u32 = 1024;
/// Maximum semantic register rows in D3D12 signatures.
const MAX_ROWS: u32 = 32;

/// Active barycentrics lowering mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BaryMode {
    /// Hardware `SV_Barycentrics` & `attributeAtVertex` (RTX 20+, RDNA 2+, Arc).
    Native,
    /// `NM-1a` default on `!caps.barycentrics`: constant `(1/3, 1/3)` weights and
    /// standard interpolated `loadInput` (zero Geometry Shaders, maximum FPS).
    NoGs,
    /// `NM-1b` opt-in (`LARP_LEGACY_BARY=exact`): synthetic `LARPBARY` float3 input and
    /// flat `LARPV1_*`/`LARPV2_*` inputs (`SFI0_BARYCENTRICS == 0`). Zero GS for
    /// `MeshCorner` draws; minimal 3-vertex passthrough GS for non-mesh VS+PS draws.
    Exact,
}

/// Returns the currently active barycentrics lowering mode.
#[inline]
pub fn bary_mode() -> BaryMode {
    if !super::bary_compat() {
        BaryMode::Native
    } else if super::bary_exact() {
        BaryMode::Exact
    } else {
        BaryMode::NoGs
    }
}

/// Returns `true` when `SV_Barycentrics` must be stripped from PS `ISG1`.
#[inline]
pub(crate) fn drops_barycentrics() -> bool {
    bary_mode() != BaryMode::Native
}

/// Returns the semantic name holding vertex `k` (`1` or `2`) of attribute `name`.
pub fn vertex_copy_name(k: u8, name: &str) -> String {
    format!("{VERTEX_PREFIX}{k}_{name}")
}

/// True when `e` is a synthetic input produced by `MeshCorner` or the passthrough GS.
fn is_synthetic(e: &SigElement) -> bool {
    e.kind == 0 && (e.name == BARY_NAME || e.name.starts_with(VERTEX_PREFIX))
}

/// Returns the next unused register row in `elements`, rejecting overflow past 32 rows.
fn next_free_row(elements: &[SigElement]) -> Result<u32, &'static str> {
    let row = elements
        .iter()
        .filter_map(|e| e.row)
        .map(|r| r + 1)
        .max()
        .unwrap_or(0);
    if row >= MAX_ROWS {
        return Err("legacy barycentrics: signature exceeds 32 register rows");
    }
    Ok(row)
}

/// Finds or appends a synthetic `LARPBARY` float3 input element with interpolation `mode`
/// for `BaryMode::Exact`. Never sets `SFI0_BARYCENTRICS`.
pub(crate) fn synthetic_bary_input(
    inputs: &mut Vec<SigElement>,
    mode: u8,
) -> Result<usize, &'static str> {
    if let Some(id) = inputs
        .iter()
        .position(|e| e.kind == 0 && e.name == BARY_NAME && e.interp == mode)
    {
        return Ok(id);
    }
    let index = inputs
        .iter()
        .filter(|e| e.kind == 0 && e.name == BARY_NAME)
        .count() as u32;
    let row = next_free_row(inputs)?;
    inputs.push(SigElement {
        name: BARY_NAME.into(),
        index,
        kind: 0,
        comp: 9,
        interp: mode,
        row: Some(row),
        col: 0,
        cols: 3,
        usage: 0,
        half: false,
    });
    Ok(inputs.len() - 1)
}

/// Appends a synthetic `LARPBARY` float3 output element (linear, `index = 0`) to a
/// `MeshCorner` or `MeshExpand` vertex shader for zero-GS exact barycentrics.
pub(crate) fn ensure_vs_bary_output(outputs: &mut Vec<SigElement>) -> Result<usize, &'static str> {
    if let Some(id) = outputs
        .iter()
        .position(|e| e.kind == 0 && e.name == BARY_NAME && e.index == 0)
    {
        return Ok(id);
    }
    let row = next_free_row(outputs)?;
    outputs.push(SigElement {
        name: BARY_NAME.into(),
        index: 0,
        kind: 0,
        comp: 9,
        interp: 2,
        row: Some(row),
        col: 0,
        cols: 3,
        usage: 0x7,
        half: false,
    });
    Ok(outputs.len() - 1)
}

/// Finds or appends a flat `LARPV{k}_{name}` input copying attribute `src_elem_id` for
/// `vertex_k` (`1` or `2`). Vertex `0` uses the original flat input directly.
pub(crate) fn synthetic_vertex_copy(
    inputs: &mut Vec<SigElement>,
    src_elem_id: usize,
    vertex_k: u8,
) -> Result<usize, &'static str> {
    if !matches!(vertex_k, 1 | 2) {
        return Err("legacy barycentrics: vertex copy requested for vertex outside 1..=2");
    }
    let (name, index, comp, cols) = {
        let src = inputs
            .get(src_elem_id)
            .ok_or("legacy barycentrics: missing source input element")?;
        (vertex_copy_name(vertex_k, &src.name), src.index, src.comp, src.cols)
    };
    if let Some(id) = inputs
        .iter()
        .position(|e| e.kind == 0 && e.name == name && e.index == index)
    {
        return Ok(id);
    }
    let row = next_free_row(inputs)?;
    inputs.push(SigElement {
        name,
        index,
        kind: 0,
        comp,
        interp: 1, // nointerpolation (flat)
        row: Some(row),
        col: 0,
        cols,
        usage: 0,
        half: false,
    });
    Ok(inputs.len() - 1)
}

/// Returns `true` if pixel shader DXIL `ps_dxil` consumes synthetic `LARPBARY` or
/// `LARPV1_*`/`LARPV2_*` inputs requiring either `MeshCorner` corner weights or the
/// passthrough triangle-inputs GS.
pub fn needs_barycentrics_gs(ps_dxil: &[u8]) -> bool {
    let Ok(c) = Container::parse(ps_dxil) else {
        return false;
    };
    let Some(part) = c.part(FourCC::ISG1) else {
        return false;
    };
    super::super::signature(part.data).is_ok_and(|inputs| inputs.iter().any(is_synthetic))
}

/// Default interpolation mode for vertex/geometry stage signatures.
fn default_interp(kind: u8, comp: u8) -> u8 {
    match (kind, comp) {
        (3, _) => 4,
        (0 | 6 | 7, 9) => 2,
        (0, _) => 1,
        _ => 0,
    }
}

fn same_semantic(want: &SigElement, have: &SigElement) -> bool {
    want.kind == have.kind
        && want.index == have.index
        && (want.kind != 0 || want.name.eq_ignore_ascii_case(&have.name))
}

#[derive(Clone, Copy, Debug)]
enum Source {
    /// Forward `inputs[idx]` from the emitted vertex.
    Pass(usize),
    /// Broadcast `inputs[idx]` from fixed triangle vertex `k` (`1` or `2`).
    Vertex(usize, u32),
    /// Emit `(1,0,0)` / `(0,1,0)` / `(0,0,1)` for vertex `0` / `1` / `2`.
    Weights,
    /// Forward `SV_PrimitiveID`.
    Primitive,
    /// Missing attribute fallback (zeros).
    Zero,
}

/// Synthesizes a minimal 3-vertex triangle-strip passthrough `gs_6_6` for non-mesh
/// `VS + PS` pipelines when `ps_dxil` consumes `LARPBARY` or `LARPV1_*`/`LARPV2_*`.
///
/// Returns `Ok(None)` when `ps_dxil` does not consume any synthetic barycentric inputs
/// (e.g. `BaryMode::NoGs` or ordinary pixel shaders).
pub fn synthesize_triangle_inputs_gs(
    vs_dxil: &[u8],
    ps_dxil: &[u8],
) -> Result<Option<Vec<u8>>, ShaderError> {
    if !needs_barycentrics_gs(ps_dxil) {
        return Ok(None);
    }
    let sig = |dxil: &[u8], fourcc| -> Result<Vec<SigElement>, ShaderError> {
        let c = Container::parse(dxil)?;
        match c.part(fourcc) {
            Some(part) => super::super::signature(part.data),
            None => Ok(Vec::new()),
        }
    };
    let vs_outputs = sig(vs_dxil, FourCC::OSG1)?;
    let mut ps_inputs = sig(ps_dxil, FourCC::ISG1)?;
    let modes = Container::parse(ps_dxil)?
        .part(FourCC::PSV0)
        .and_then(|p| super::super::psv_interps(p.data, true));
    for e in &mut ps_inputs {
        let key = match e.row {
            Some(r) => (true, r, e.col, 0),
            None => (false, 0, 0, e.kind),
        };
        e.interp = modes
            .as_ref()
            .and_then(|m| m.get(&key).copied())
            .filter(|&mode| mode != 0)
            .unwrap_or_else(|| default_interp(e.kind, e.comp));
    }
    build_passthrough_gs(vs_outputs, &ps_inputs).map(Some)
}

/// Builds the 3-vertex passthrough triangle-strip `gs_6_6` container from signatures.
pub(crate) fn build_passthrough_gs(
    mut inputs: Vec<SigElement>,
    ps_inputs: &[SigElement],
) -> Result<Vec<u8>, ShaderError> {
    let unsupported = |what| ShaderError::Unsupported { offset: 0, what };
    if inputs.iter().any(|e| e.row.is_none()) {
        return Err(unsupported(
            "triangle-inputs GS: vertex output without a register row",
        ));
    }
    for e in &mut inputs {
        e.interp = default_interp(e.kind, e.comp);
        e.usage = (1u8 << e.cols) - 1;
        e.half = false;
    }

    let source_for = |e: &SigElement| -> Source {
        if e.kind == 0 && e.name == BARY_NAME {
            return Source::Weights;
        }
        if e.kind == 0
            && let Some(rest) = e.name.strip_prefix(VERTEX_PREFIX)
            && let Some((k_str, attr_name)) = rest.split_once('_')
            && let Ok(k @ 1..=2) = k_str.parse::<u32>()
        {
            let attr = SigElement {
                name: attr_name.into(),
                ..e.clone()
            };
            return match inputs.iter().position(|h| same_semantic(&attr, h)) {
                Some(idx) => Source::Vertex(idx, k),
                None => Source::Zero,
            };
        }
        match inputs.iter().position(|h| same_semantic(e, h)) {
            Some(idx) => Source::Pass(idx),
            None if e.kind == 10 => Source::Primitive,
            None => Source::Zero,
        }
    };

    let mut out: Vec<(SigElement, Source)> = Vec::new();
    for e in ps_inputs
        .iter()
        .filter(|e| matches!(e.kind, 0 | 3 | 4 | 5 | 6 | 7 | 10))
    {
        if e.row.is_none() {
            return Err(unsupported(
                "triangle-inputs GS: pixel input without a register row",
            ));
        }
        let mut o = e.clone();
        o.usage = (1u8 << o.cols) - 1;
        o.half = false;
        out.push((o, source_for(e)));
    }

    // Compact / forward any rasterizer-consumed VS outputs omitted by the PS.
    let missing_raster: Vec<usize> = (0..inputs.len())
        .filter(|&i| matches!(inputs[i].kind, 3 | 4 | 5 | 6 | 7))
        .filter(|&i| {
            !out.iter()
                .any(|(e, _)| e.kind == inputs[i].kind && e.index == inputs[i].index)
        })
        .collect();
    for idx in missing_raster {
        let row = out
            .iter()
            .filter_map(|(e, _)| e.row)
            .map(|r| r + 1)
            .max()
            .unwrap_or(0);
        if row >= MAX_ROWS {
            return Err(unsupported(
                "triangle-inputs GS: compacted outputs exceed 32 register rows",
            ));
        }
        let mut o = inputs[idx].clone();
        o.row = Some(row);
        o.interp = default_interp(o.kind, o.comp);
        out.push((o, Source::Pass(idx)));
    }

    if !out
        .iter()
        .any(|(e, src)| e.kind == 3 && matches!(src, Source::Pass(_)))
    {
        return Err(unsupported(
            "triangle-inputs GS: vertex shader lacks SV_Position",
        ));
    }
    let scalars: u32 = out.iter().map(|(e, _)| u32::from(e.cols)).sum();
    if scalars * 3 > MAX_SCALARS {
        return Err(unsupported(
            "triangle-inputs GS: emitted scalars exceed GS limit (1024)",
        ));
    }

    let mut s = Shader::new(false);
    s.geometry = Some(Geometry { max_vertices: 3 });
    s.inputs = inputs;
    s.outputs = out.iter().map(|(e, _)| e.clone()).collect();
    let b = s.entry;

    let prim_id = out
        .iter()
        .any(|(_, src)| matches!(src, Source::Primitive))
        .then(|| s.op(b, "primitiveID.i32", Attr::ReadNone, s.t.i32, 108, &[]));

    // Preload vertex values for all forwarded / broadcast inputs.
    let mut loaded: Vec<Vec<[V; 3]>> = Vec::new();
    let f_zero = s.m.f32(0);
    let f_one = s.m.f32(1.0_f32.to_bits());
    let i_zero = s.m.i32(0);

    for (o, src) in &out {
        let mut cols_vals = Vec::with_capacity(usize::from(o.cols));
        for col in 0..o.cols {
            let vals = match *src {
                Source::Pass(id) => [0, 1, 2].map(|v| load_gs_input(&mut s, b, id, col, v)),
                Source::Vertex(id, k) => {
                    let v = load_gs_input(&mut s, b, id, col, k);
                    [v; 3]
                }
                Source::Weights => {
                    if col < 3 {
                        [0u8, 1, 2].map(|v| if v == col { f_one } else { f_zero })
                    } else {
                        [f_zero; 3]
                    }
                }
                Source::Primitive => {
                    let p = prim_id.unwrap_or(i_zero);
                    [p; 3]
                }
                Source::Zero => {
                    let z = if o.comp == 9 { f_zero } else { i_zero };
                    [z; 3]
                }
            };
            cols_vals.push(vals);
        }
        loaded.push(cols_vals);
    }

    let stream = s.m.i8(0);
    for vertex in 0..3usize {
        for (out_id, (o, _)) in out.iter().enumerate() {
            let is_float = o.comp == 9;
            let op_name = if is_float {
                "storeOutput.f32"
            } else {
                "storeOutput.i32"
            };
            let id_v = s.m.i32(out_id as u32);
            let row0 = s.m.i32(0);
            for col in 0..o.cols {
                let col_v = s.m.i8(col);
                let val = loaded[out_id][usize::from(col)][vertex];
                s.op(
                    b,
                    op_name,
                    Attr::NoUnwind,
                    s.t.void,
                    5,
                    &[id_v, row0, col_v, val],
                );
            }
        }
        s.op(b, "emitStream", Attr::NoUnwind, s.t.void, 97, &[stream]);
    }
    s.m.terminate(b, Term::Ret);
    Ok(s.finish())
}

fn load_gs_input(s: &mut Shader, block: usize, id: usize, col: u8, vertex: u32) -> V {
    let is_float = s.inputs[id].comp == 9;
    let (name, ty) = if is_float {
        ("loadInput.f32", s.t.f32)
    } else {
        ("loadInput.i32", s.t.i32)
    };
    let args = [
        s.m.i32(id as u32),
        s.m.i32(0),
        s.m.i8(col),
        s.m.i32(vertex),
    ];
    s.op(block, name, Attr::ReadNone, ty, 4, &args)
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

    fn dummy_ps_with_exact_bary() -> Vec<u8> {
        let mut s = Shader::new(true);
        s.inputs = vec![
            sig_el("SV_Position", 3, 9, 4, 0, 4),
            sig_el("TEXCOORD", 0, 9, 1, 1, 4),
        ];
        let bary_id = synthetic_bary_input(&mut s.inputs, 2).unwrap();
        let v1_id = synthetic_vertex_copy(&mut s.inputs, 1, 1).unwrap();
        let v2_id = synthetic_vertex_copy(&mut s.inputs, 1, 2).unwrap();
        s.outputs = vec![sig_el("SV_Target", 16, 9, 0, 0, 4)];
        let b = s.entry;
        let undef = s.m.undef(s.t.i32);
        let load = |s: &mut Shader, id: usize, col: u8| {
            let a = [s.m.i32(id as u32), s.m.i32(0), s.m.i8(col), undef];
            s.outputs[0].usage |= 1;
            s.inputs[id].usage |= 1 << col;
            s.op(b, "loadInput.f32", Attr::ReadNone, s.t.f32, 4, &a)
        };
        let bi = load(&mut s, bary_id, 1);
        let bj = load(&mut s, bary_id, 2);
        let p0 = load(&mut s, 1, 0);
        let p1 = load(&mut s, v1_id, 0);
        let p2 = load(&mut s, v2_id, 0);
        let d1 = s.m.bin(b, super::super::super::bitcode::Bin::Sub, p1, p0);
        let d2 = s.m.bin(b, super::super::super::bitcode::Bin::Sub, p2, p0);
        let m1 = s.m.bin(b, super::super::super::bitcode::Bin::Mul, bi, d1);
        let m2 = s.m.bin(b, super::super::super::bitcode::Bin::Mul, bj, d2);
        let a1 = s.m.bin(b, super::super::super::bitcode::Bin::Add, p0, m1);
        let out = s.m.bin(b, super::super::super::bitcode::Bin::Add, a1, m2);
        for col in 0..4u8 {
            let args = [s.m.i32(0), s.m.i32(0), s.m.i8(col), out];
            s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
        }
        s.m.terminate(b, Term::Ret);
        s.finish()
    }

    fn dummy_vs() -> Vec<u8> {
        let mut s = Shader::new(false);
        s.inputs = vec![sig_el("SV_VertexID", 1, 5, 0, 0, 1)];
        s.outputs = vec![
            sig_el("SV_Position", 3, 9, 4, 0, 4),
            sig_el("TEXCOORD", 0, 9, 2, 1, 4),
        ];
        let b = s.entry;
        let zero = s.m.f32(0);
        let one = s.m.f32(1.0_f32.to_bits());
        for (id, cols) in [(0u32, 4u8), (1, 4)] {
            for col in 0..cols {
                let v = if id == 0 && col == 3 { one } else { zero };
                let args = [s.m.i32(id), s.m.i32(0), s.m.i8(col), v];
                s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
            }
        }
        s.m.terminate(b, Term::Ret);
        s.finish()
    }

    #[test]
    fn exact_bary_ps_and_passthrough_gs_validate_with_clean_sfi0() {
        let mut ps = dummy_ps_with_exact_bary();
        let vs = dummy_vs();
        assert!(needs_barycentrics_gs(&ps));
        assert_eq!(read_sfi0(&ps) & SFI0_FORBIDDEN_LEGACY, 0);

        let mut gs = synthesize_triangle_inputs_gs(&vs, &ps)
            .expect("gs synthesis")
            .expect("ps needs gs");
        assert_eq!(read_sfi0(&gs) & SFI0_FORBIDDEN_LEGACY, 0);

        let psv = Container::parse(&gs).unwrap().part(FourCC::PSV0).unwrap().data;
        assert_eq!(&psv[30..32], &3u16.to_le_bytes(), "max_vertices must be 3");

        let mut validator =
            Validator::default_path().map(|p| Validator::load(Some(&p)).expect("load dxil.dll"));
        if let Some(v) = &mut validator {
            v.validate(&mut ps).expect("validate exact bary PS");
            v.validate(&mut gs).expect("validate passthrough GS");
        }
    }

    #[test]
    fn nogs_bary_ps_needs_no_gs_and_has_clean_sfi0() {
        let mut s = Shader::new(true);
        s.inputs = vec![
            sig_el("SV_Position", 3, 9, 4, 0, 4),
            sig_el("TEXCOORD", 0, 9, 2, 1, 4),
        ];
        s.outputs = vec![sig_el("SV_Target", 16, 9, 0, 0, 4)];
        let b = s.entry;
        let third = s.m.f32((1.0_f32 / 3.0).to_bits());
        let args = [s.m.i32(1), s.m.i32(0), s.m.i8(0), s.m.undef(s.t.i32)];
        let attr = s.op(b, "loadInput.f32", Attr::ReadNone, s.t.f32, 4, &args);
        let prod = s.m.bin(b, super::super::super::bitcode::Bin::Mul, attr, third);
        for col in 0..4u8 {
            let st = [s.m.i32(0), s.m.i32(0), s.m.i8(col), prod];
            s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &st);
        }
        s.m.terminate(b, Term::Ret);
        let mut ps = s.finish();
        let vs = dummy_vs();
        assert!(!needs_barycentrics_gs(&ps));
        assert_eq!(synthesize_triangle_inputs_gs(&vs, &ps).unwrap(), None);
        assert_eq!(read_sfi0(&ps) & SFI0_FORBIDDEN_LEGACY, 0);
        if let Some(p) = Validator::default_path() {
            let mut v = Validator::load(Some(&p)).unwrap();
            v.validate(&mut ps).expect("validate NoGs bary PS");
        }
    }
}
