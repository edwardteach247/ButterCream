//! Specialise an oversized mesh interface after lowering and optimisation.
//! The pixel stage selects whole fields. Register packing, half conversion,
//! live channels, system values and the original binding plans stay intact.
//! Ported from `37-legend fc9bb4c` (GPL-3.0-or-later; see LarpCity #3386),
//! extended with per-primitive `PSG1` pruning (`46-ravana dfe1d8ff+a62db552+50c7cfc4`,
//! `Sandakelum Senevirathna`, GPL-3.0-or-later, `W12D-2`).

use super::container::{MESH_OUTPUT_LIMIT, SigElement, mesh_output_bytes};
use super::{Container, FourCC, HostShader, HwStage, ShaderError, shader::Shader};
use crate::dxbc::{u16_at, u32_at};
use std::cell::RefCell;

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

/// Inspect the final PC declaration, including primitive attributes and
/// the maxima after the existing one-output-per-lane bound.
pub fn needs_link(dxil: &[u8]) -> Result<bool, ShaderError> {
    let c = Container::parse(dxil)?;
    let p = c
        .part(FourCC::PSV0)
        .ok_or(ShaderError::Malformed("missing mesh PSV"))?
        .data;
    if u32_at(p, 0)? < 36 || p.get(28) != Some(&13) {
        return Err(ShaderError::Malformed("expected a mesh PSV"));
    }
    let vertices = u32::from(u16_at(p, 16)?);
    let primitives = u32::from(u16_at(p, 18)?);
    let outputs = fields(&c, FourCC::OSG1)?;
    let prims = match c.part(FourCC::PSG1) {
        Some(_) => fields(&c, FourCC::PSG1)?,
        None => Vec::new(),
    };
    Ok(mesh_output_bytes(&outputs, &prims, vertices, primitives) > MESH_OUTPUT_LIMIT)
}

enum Link {
    Pixel,
    Mesh(Vec<SigElement>),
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

/// The consumer is the translated pixel program, or None for depth only.
pub fn mesh(source: &[u8], pixel: Option<&[u8]>) -> Result<HostShader, ShaderError> {
    let inputs = match pixel {
        None => Vec::new(),
        Some(dxil) => {
            let c = Container::parse(dxil)?;
            if c.part(FourCC::PSV0).and_then(|p| p.data.get(28)) != Some(&0) {
                return Err(ShaderError::Malformed("expected a pixel PSV"));
            }
            match c.part(FourCC::ISG1) {
                Some(_) => fields(&c, FourCC::ISG1)?,
                None => Vec::new(),
            }
        }
    };
    let ms = scoped(Link::Mesh(inputs), || super::translate(source))?;
    if ms.stage != HwStage::Ms || needs_link(&ms.dxil)? {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "mesh interface still exceeds the output budget",
        });
    }
    Ok(ms)
}

fn generic(e: &SigElement) -> bool {
    e.kind == 0
        && e.row.is_some()
        && !e
            .name
            .get(..3)
            .is_some_and(|s| s.eq_ignore_ascii_case("SV_"))
}

fn matches(output: &SigElement, input: &SigElement) -> bool {
    output.index == input.index && output.name.eq_ignore_ascii_case(&input.name)
}

/// Determines which per-vertex (`OSG1`) and per-primitive (`PSG1`) mesh outputs survive
/// for a paired pixel shader's `ISG1` inputs (`W12D-2`). System values in both signatures
/// always survive; every generic pixel input must match a unique, layout-compatible element
/// across `OSG1 ∪ PSG1`.
fn mesh_fields(
    outputs: &[SigElement],
    prims: &[SigElement],
    inputs: &[SigElement],
) -> Result<(Vec<bool>, Vec<bool>), &'static str> {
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

/// Keeps `PSG1` signature indices sound with `dx.op.storePrimitiveOutput` calls in bitcode
/// (`usage != 0` marks written primitive elements) until `Module::remap_primitive_interface`
/// is wired in `bitcode.rs` post-merge: any element at or before the last written primitive
/// output retains its slot while all unread trailing `usage == 0` attributes are pruned.
fn safe_prim_keep(prims: &[SigElement], keep_prim: &[bool]) -> Vec<bool> {
    let last_written = prims.iter().rposition(|p| p.usage != 0);
    keep_prim
        .iter()
        .enumerate()
        .map(|(i, &k)| k || last_written.is_some_and(|w| i <= w))
        .collect()
}

pub(super) fn apply(s: &mut Shader) -> Result<(), &'static str> {
    REQUEST.with_borrow(|request| match request {
        None => Ok(()),
        Some(Link::Pixel) if s.pixel => {
            let keep: Vec<bool> = s
                .inputs
                .iter()
                .map(|e| !generic(e) || e.usage != 0 || matches!(e.interp, 6 | 7))
                .collect();
            let ids = retain_signature(&mut s.inputs, &keep);
            if s.inputs.len() != ids.len() {
                s.m.remap_interface(&ids, true)?;
            }
            Ok(())
        }
        Some(Link::Mesh(inputs)) if s.mesh.is_some() => {
            let (keep_out, keep_prim) = mesh_fields(&s.outputs, &s.prims, inputs)?;
            let out_ids = retain_signature(&mut s.outputs, &keep_out);
            if s.outputs.len() != out_ids.len() {
                s.m.remap_interface(&out_ids, false)?;
            }
            if !s.prims.is_empty() {
                let safe_keep = safe_prim_keep(&s.prims, &keep_prim);
                let _prim_ids = retain_signature(&mut s.prims, &safe_keep);
            }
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
        scoped(Link::Mesh(vec![field(1), p_in]), || apply(&mut s).unwrap());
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

        // Soundness guard: a written PSG1 element (`usage != 0`) stays pinned so
        // `storePrimitiveOutput` bitcode IDs never dangle, while trailing `usage == 0`
        // unread primitive attributes are still pruned cleanly.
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
        scoped(Link::Mesh(vec![]), || apply(&mut s_written).unwrap());
        assert_eq!(s_written.prims.len(), 2);
        assert_eq!(s_written.prims[1].index, 0);
    }

    #[test]
    fn link_state_is_nested_and_thread_local() {
        scoped(Link::Pixel, || {
            std::thread::spawn(|| REQUEST.with_borrow(|r| assert!(r.is_none())))
                .join()
                .unwrap();
            let failed = scoped(Link::Mesh(vec![]), || apply(&mut Shader::new(true)));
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
}
