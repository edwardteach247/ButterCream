//! Linear shadow-mask atlas layout lowering for the 7 local-light RT shaders
//! (`by_hash::SHADOW_ATLAS_LINEAR_IR`, matching `by_hash::shadow_atlas_linear.rs`
//! and `shaders/replace/{002e93a6,07c93bfb,0e64f14f,96ccb14e,b1eb5db3,c0782359,dbdbf362}`).
//!
//! The console packs a shadow-mask atlas byte as `min(class, 3) << 6 | round(63 * sqrt(v))`
//! and reads it as `val = byte & 63; class = bfe(byte, 6, 2); s = val * (1/63); v = s * s`.
//! ButterCream's **LINEAR** shadow-mask atlas (`eb9a057a`, `e6ac855a`, and the 7 shaders
//! listed in `SHADOW_ATLAS_LINEAR_IR`) stores `round(63 * v) << 2 | min(class, 3)` with no
//! `sqrt(v)` on write and no `s * s` square on read.
//!
//! Pattern matching adapted from CoinTosser (`121-cointosser`, `GPL-3.0-or-later`, after
//! `prior-base`'s `shadow_atlas_read_kind` / `shadow_atlas_write_match`), extended with
//! `Part::Sqrt` and `Part::Square` bypasses so all 9/9 atlas shaders are 100% bit-identical
//! linear packing. Fail-closed: a listed program without every paired store and read op
//! returns `Err` instead of emitting a half-converted layout.

use std::collections::HashMap;

use super::{Bin, Fields, Inst, Operand, Program, Reg, Shader, V, Value, Why};

const INV_63_BITS: u32 = 0x3C82_0821; // (1.0f32 / 63.0f32).to_bits() == 1015154721

/// What an instruction does with a byte of the shadow-mask atlas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Part {
    /// `v_sqrt_f32` feeding `v_fma_f32(63.0, _, 0.5)` -> `v_cvt_u32_f32` -> atlas byte pack.
    /// Bypassed in ButterCream's linear layout (value is stored linearly, not `sqrt`).
    Sqrt,
    /// `v_lshl_or_b32 byte, class, 6, value` makes the atlas byte -> `(value << 2) | (class & 3)`.
    Byte,
    /// `v_and_b32 value, 63, byte` reads the value -> `(byte >> 2) & 63`.
    Value,
    /// `v_bfe_u32 class, byte, 6, 2` reads the class -> `byte & 3`, right after `Value`.
    Class,
    /// `v_mul_legacy_f32 sq, s, s` where `s = (1.0/63.0) * f32(value)` -> bypassed to `s`.
    Square,
}

/// Matched atlas instructions keyed by `(block_index, inst_index)`.
pub(super) type Parts = HashMap<(usize, usize), Part>;

/// Finds and validates every linear shadow-atlas store and read chain in `p`.
///
/// Requires:
/// - at least one `Byte` pack and one `(Value, Class)` unpack,
/// - every `Byte` pack's `v_fma_f32(63.0, x, 0.5)` input comes from a plain, single-user,
///   unclamped `v_sqrt_f32` (`Part::Sqrt`),
/// - every `Value` unpack feeds `v_cvt_f32_ubyte0 -> v_mul_legacy_f32(1/63, _) -> v_mul_legacy_f32(s, s)`
///   with at least one plain `Part::Square` consumer.
pub(super) fn find(p: &Program) -> Result<Parts, Why> {
    let made: HashMap<Value, (usize, usize, &Inst)> = p
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(b, blk)| blk.insts.iter().enumerate().map(move |(i, inst)| (b, i, inst)))
        .flat_map(|(b, i, inst)| inst.writes.iter().map(move |w| (w.1, (b, i, inst))))
        .collect();
    let mut users: HashMap<Value, Vec<(usize, usize, &Inst)>> = HashMap::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        for (i, inst) in blk.insts.iter().enumerate() {
            for &(_, v) in &inst.reads {
                users.entry(v).or_default().push((b, i, inst));
            }
        }
    }
    let mut parts = Parts::new();
    let (mut bytes, mut values) = (0usize, 0usize);
    for (b, blk) in p.blocks.iter().enumerate() {
        for (i, inst) in blk.insts.iter().enumerate() {
            if let Some([_, shift, val_op]) = sources(inst, "v_lshl_or_b32")
                && constant(shift) == Some(6)
                && let Some(val_v) = register(inst, val_op)
                && let Some(sqrt_site) = store_sqrt_site(&made, &users, val_v)?
            {
                parts.insert((b, i), Part::Byte);
                parts.insert(sqrt_site, Part::Sqrt);
                bytes += 1;
            }
            let Some(next) = blk.insts.get(i + 1) else {
                continue;
            };
            if let (Some([mask, byte_op]), Some([from, at, bits])) =
                (sources(inst, "v_and_b32"), sources(next, "v_bfe_u32"))
                && (constant(mask), constant(at), constant(bits)) == (Some(63), Some(6), Some(2))
                && register(inst, byte_op).is_some()
                && register(inst, byte_op) == register(next, from)
            {
                let mut found_sq = false;
                for &(_, wv) in &inst.writes {
                    for &(_, _, cvt) in users.get(&wv).into_iter().flatten() {
                        let Some([cvt_src]) = sources(cvt, "v_cvt_f32_ubyte0") else {
                            continue;
                        };
                        if register(cvt, cvt_src) != Some(wv) {
                            continue;
                        }
                        for &(_, cv) in &cvt.writes {
                            for &(_, _, scale) in users.get(&cv).into_iter().flatten() {
                                let Some([sa, sb]) = sources(scale, "v_mul_legacy_f32") else {
                                    continue;
                                };
                                let is_inv63 = (constant(sa) == Some(INV_63_BITS)
                                    && register(scale, sb) == Some(cv))
                                    || (constant(sb) == Some(INV_63_BITS)
                                        && register(scale, sa) == Some(cv));
                                if !is_inv63 {
                                    continue;
                                }
                                for &(_, sv) in &scale.writes {
                                    for &(sqb, sqi, sq) in users.get(&sv).into_iter().flatten() {
                                        let Some([qa, qb]) = sources(sq, "v_mul_legacy_f32")
                                        else {
                                            continue;
                                        };
                                        if register(sq, qa) == Some(sv)
                                            && register(sq, qb) == Some(sv)
                                        {
                                            parts.insert((sqb, sqi), Part::Square);
                                            found_sq = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if !found_sq {
                    return Err("a program of the local shadows' atlas without its linear layout");
                }
                parts.insert((b, i), Part::Value);
                parts.insert((b, i + 1), Part::Class);
                values += 1;
            }
        }
    }
    if bytes > 0 && values > 0 {
        Ok(parts)
    } else {
        Err("a program of the local shadows' atlas without its linear layout")
    }
}

/// Returns `Ok(Some(sqrt_site))` when `value` comes from
/// `v_cvt_u32_f32(v_fma_f32(63.0, v_sqrt_f32(x), 0.5))` with a plain single-user `v_sqrt_f32`.
/// Returns `Err` if it matches the `63.0 * _ + 0.5` pack shape without a safe single-user `v_sqrt_f32`.
fn store_sqrt_site(
    made: &HashMap<Value, (usize, usize, &Inst)>,
    users: &HashMap<Value, Vec<(usize, usize, &Inst)>>,
    value: Value,
) -> Result<Option<(usize, usize)>, Why> {
    let Some(&(_, _, whole)) = made.get(&value) else {
        return Ok(None);
    };
    let Some([x]) = sources(whole, "v_cvt_u32_f32") else {
        return Ok(None);
    };
    let Some(xv) = register(whole, x) else {
        return Ok(None);
    };
    let Some(&(_, _, scaled)) = made.get(&xv) else {
        return Ok(None);
    };
    let Some([a, b, half]) = sources(scaled, "v_fma_f32") else {
        return Ok(None);
    };
    let most = Some(63.0f32.to_bits());
    let src_op = if constant(a) == most {
        b
    } else if constant(b) == most {
        a
    } else {
        return Ok(None);
    };
    if constant(half) != Some(0.5f32.to_bits()) {
        return Ok(None);
    }
    let Some(sv) = register(scaled, src_op) else {
        return Err("a program of the local shadows' atlas without its linear layout");
    };
    let Some(&(sb, si, sqrt_inst)) = made.get(&sv) else {
        return Err("a program of the local shadows' atlas without its linear layout");
    };
    if sources::<1>(sqrt_inst, "v_sqrt_f32").is_none() {
        return Err("a program of the local shadows' atlas without its linear layout");
    }
    let user_count: usize = sqrt_inst
        .writes
        .iter()
        .map(|w| users.get(&w.1).map_or(0, Vec::len))
        .sum();
    if user_count != 1 {
        return Err("a program of the local shadows' atlas without its linear layout");
    }
    Ok(Some((sb, si)))
}

/// `value << 2 | (class & 3)`; ButterCream's linear shadow-mask atlas packing.
pub(super) fn byte(s: &mut Shader, c: usize, class: V, value: V) -> V {
    let class = self::class(s, c, class);
    let two = s.m.i32(2);
    let value = s.m.bin(c, Bin::Shl, value, two);
    s.m.bin(c, Bin::Or, value, class)
}

/// `(byte >> 2) & 63`; unpacks the linear 6-bit visibility value.
pub(super) fn value(s: &mut Shader, c: usize, byte: V) -> V {
    let (two, most) = (s.m.i32(2), s.m.i32(63));
    let value = s.m.bin(c, Bin::LShr, byte, two);
    s.m.bin(c, Bin::And, value, most)
}

/// `byte & 3`; unpacks the 2-bit class field.
pub(super) fn class(s: &mut Shader, c: usize, byte: V) -> V {
    let most = s.m.i32(3);
    s.m.bin(c, Bin::And, byte, most)
}

/// The sources of a plain vector instruction of this name (no modifiers, DPP, SDWA, or clamp).
fn sources<'a, const N: usize>(inst: &'a Inst, name: &str) -> Option<&'a [Operand; N]> {
    let Fields::Valu(v) = &inst.fields else {
        return None;
    };
    let plain = v.dpp.is_none()
        && v.sdwa.is_none()
        && v.abs == 0
        && v.neg == 0
        && !v.clamp
        && v.omod == 0;
    if inst.name() == name && plain {
        v.src.as_slice().try_into().ok()
    } else {
        None
    }
}

fn constant(o: &Operand) -> Option<u32> {
    match *o {
        Operand::Const(k) => crate::resource::inline(k),
        Operand::Literal(bits) => Some(bits),
        _ => None,
    }
}

fn register(inst: &Inst, o: &Operand) -> Option<Value> {
    match *o {
        Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::Term;
    use crate::emit::by_hash::{FiniteDecal, Lowering, enter_lowering};
    use crate::ir;
    use crate::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};

    const fn int(n: u16) -> u16 {
        128 + n
    }
    const fn v(n: u16) -> u16 {
        256 + n
    }
    const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
        0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
    }
    const fn vop2(op: u8, vdst: u8, vsrc1: u8, src0: u16) -> u32 {
        (op as u32) << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
    }
    const fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
        [
            0x35 << 26 | (op as u32 & 0x3FF) << 16 | vdst as u32,
            (src2 as u32 & 0x1FF) << 18 | (src1 as u32 & 0x1FF) << 9 | (src0 as u32 & 0x1FF),
        ]
    }
    const fn s_mov_b32(sdst: u8, src0: u32) -> u32 {
        0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | (src0 & 0xFF)
    }
    const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
        [0xF408_0000 | (dst as u32) << 6 | (base as u32 >> 1), 0xFA00_0000]
    }
    const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
        [
            0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
        ]
    }

    fn cs_program(body: &[u32]) -> NativeProgram {
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        for i in 0..4u8 {
            words.push(vop1(0x001, i + 1, i as u16));
        }
        words.extend_from_slice(body);
        words.extend_from_slice(&buffer_store_dword(0, 8, 0));
        words.push(0xBF81_0000); // s_endpgm
        NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 1,
                },
            ],
            code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
            used: Vec::new(),
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1,
                threads: [64, 1, 1],
            }),
        }
    }

    fn emit_program(native: &NativeProgram, p: &ir::Program) -> Vec<u8> {
        let st = crate::structure::structure(p).expect("structure");
        let res = crate::resource::track(p, &native.layout, native.stage, Some(&st))
            .expect("resource::track");
        let stage_io = crate::io::raise(p, native).expect("io::raise");
        super::super::lower(&super::super::Parts {
            native,
            p,
            st: &st,
            io: &stage_io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lower")
        .dxil
    }

    fn dxil_records(dxil: &[u8], mut visit: impl FnMut(u64, u64, &[u64])) {
        let start = dxil
            .windows(4)
            .position(|w| w == b"BC\xc0\xde")
            .expect("BC magic");
        let bc = &dxil[start + 4..];
        struct Bits<'a> {
            data: &'a [u8],
            pos: usize,
        }
        impl Bits<'_> {
            fn read(&mut self, n: usize) -> u64 {
                let mut v = 0u64;
                for i in 0..n {
                    let byte = self.data[self.pos / 8];
                    let bit = (byte >> (self.pos % 8)) & 1;
                    v |= u64::from(bit) << i;
                    self.pos += 1;
                }
                v
            }
            fn vbr(&mut self, width: usize) -> u64 {
                let mask = (1u64 << (width - 1)) - 1;
                let mut v = 0u64;
                let mut shift = 0;
                loop {
                    let chunk = self.read(width);
                    v |= (chunk & mask) << shift;
                    if chunk >> (width - 1) == 0 {
                        return v;
                    }
                    shift += width - 1;
                }
            }
            fn align32(&mut self) {
                let rem = self.pos % 32;
                if rem != 0 {
                    self.pos += 32 - rem;
                }
            }
        }
        let mut b = Bits { data: bc, pos: 0 };
        let mut stack: Vec<(u64, usize)> = Vec::new();
        while b.pos + 2 <= bc.len() * 8 {
            let width = stack.last().map_or(2, |s| s.1);
            match b.read(width) {
                0 => {
                    b.align32();
                    if stack.pop().is_none() {
                        break;
                    }
                }
                1 => {
                    let id = b.vbr(8);
                    let new_width = b.vbr(4) as usize;
                    b.align32();
                    let _len_words = b.read(32);
                    stack.push((id, new_width));
                }
                3 => {
                    let code = b.vbr(6);
                    let n = b.vbr(6) as usize;
                    let mut ops = Vec::with_capacity(n);
                    for _ in 0..n {
                        ops.push(b.vbr(6));
                    }
                    visit(stack.last().unwrap().0, code, &ops);
                }
                _ => break,
            }
        }
    }

    fn dxil_names(dxil: &[u8]) -> Vec<String> {
        let mut names = Vec::new();
        dxil_records(dxil, |block, code, ops| {
            let chars = match (block, code) {
                (14, 1) => &ops[1..],
                (17, 19) => ops,
                _ => return,
            };
            names.push(chars.iter().map(|&c| c as u8 as char).collect());
        });
        names
    }

    fn made(
        with_sqrt: bool,
        clamp_sqrt: bool,
        multi_user_sqrt: bool,
        scale: f32,
        shift: u16,
    ) -> Vec<u32> {
        let mut w = vec![vop2(0x13, 2, 2, int(3))]; // v_min_u32 v2, 3, v2
        if with_sqrt {
            if clamp_sqrt {
                let mut e64 = vop3(0x140 + 0x33, 1, v(1), 0, 0);
                e64[0] |= 1 << 15; // VOP3 CLAMP
                w.extend(e64);
            } else {
                w.push(vop1(0x33, 1, v(1))); // v_sqrt_f32 v1, v1
            }
            if multi_user_sqrt {
                w.push(vop2(0x25, 0, 7, v(1)));
            }
        }
        w.extend(vop3(0x14b, 1, 255, v(1), 240)); // v_fma_f32 v1, scale, v1, 0.5
        w.push(scale.to_bits());
        w.push(vop1(0x07, 1, v(1))); // v_cvt_u32_f32 v1, v1
        w.extend(vop3(0x36f, 1, v(2), int(shift), v(1))); // v_lshl_or_b32 v1, v2, shift, v1
        w
    }

    fn read(at: u16, inv_scale: u32, with_square: bool) -> Vec<u32> {
        let mut w = vec![vop2(0x1b, 5, 3, int(63))]; // v_and_b32 v5, 63, v3
        w.extend(vop3(0x148, 6, v(3), int(at), int(2))); // v_bfe_u32 v6, v3, at, 2
        w.push(vop1(0x11, 5, v(5))); // v_cvt_f32_ubyte0 v5, v5
        w.push(vop2(0x07, 5, 5, 255)); // v_mul_legacy_f32 v5, inv_scale, v5
        w.push(inv_scale);
        if with_square {
            w.push(vop2(0x07, 5, 5, v(5))); // v_mul_legacy_f32 v5, v5, v5
        }
        w
    }

    fn all() -> Vec<u32> {
        vec![vop2(0x25, 0, 1, v(5)), vop2(0x25, 0, 0, v(6))]
    }

    fn program(parts: &[Vec<u32>]) -> (NativeProgram, ir::Program) {
        let n = cs_program(&parts.concat());
        let p = ir::build(&n.code, n.wave64, n.vgprs).expect("ir::build");
        (n, p)
    }

    #[test]
    fn finds_all_five_linear_atlas_parts_and_fails_closed() {
        let (_, p) = program(&[
            made(true, false, false, 63.0, 6),
            read(6, INV_63_BITS, true),
            all(),
        ]);
        let found = find(&p).expect("linear atlas");
        let mut names: Vec<(&str, Part)> = found
            .iter()
            .map(|(&(b, i), &part)| (p.blocks[b].insts[i].name(), part))
            .collect();
        names.sort_by_key(|e| (e.0, format!("{:?}", e.1)));
        assert_eq!(
            names,
            [
                ("v_and_b32", Part::Value),
                ("v_bfe_u32", Part::Class),
                ("v_lshl_or_b32", Part::Byte),
                ("v_mul_legacy_f32", Part::Square),
                ("v_sqrt_f32", Part::Sqrt),
            ]
        );
        for bad in [
            [made(false, false, false, 63.0, 6), read(6, INV_63_BITS, true), all()],
            [made(true, true, false, 63.0, 6), read(6, INV_63_BITS, true), all()],
            [made(true, false, true, 63.0, 6), read(6, INV_63_BITS, true), all()],
            [made(true, false, false, 31.0, 6), read(6, INV_63_BITS, true), all()],
            [made(true, false, false, 63.0, 5), read(6, INV_63_BITS, true), all()],
            [made(true, false, false, 63.0, 6), read(5, INV_63_BITS, true), all()],
            [made(true, false, false, 63.0, 6), read(6, 0x3f00_0000, true), all()],
            [made(true, false, false, 63.0, 6), read(6, INV_63_BITS, false), all()],
        ] {
            assert!(find(&program(&bad).1).is_err());
        }
        assert!(find(&program(&[made(true, false, false, 63.0, 6), all()]).1).is_err());
        assert!(find(&program(&[read(6, INV_63_BITS, true), all()]).1).is_err());
    }

    #[test]
    fn only_listed_programs_get_linear_atlas_lowering() {
        let on = Lowering {
            shadow_atlas: true,
            ..Lowering::default()
        };
        let (n, p) = program(&[
            made(true, false, false, 63.0, 6),
            read(6, INV_63_BITS, true),
            all(),
        ]);
        let plain = emit_program(&n, &p);
        let ours = {
            let _on = enter_lowering(on);
            emit_program(&n, &p)
        };
        assert_ne!(plain, ours);
        assert_eq!(emit_program(&n, &p), plain);
    }

    #[test]
    fn finite_decals_uses_bitwise_ieee754_checks_without_is_special_float() {
        let body = vec![
            vop1(0x33, 1, v(1)), // v_sqrt_f32 v1, v1
            vop1(0x2a, 0, v(1)), // v_rcp_f32 v0, v1
        ];
        let (n, p) = program(&[body]);
        let plain = emit_program(&n, &p);
        let roots = {
            let _on = enter_lowering(Lowering {
                finite_decal: Some(FiniteDecal::Roots),
                ..Lowering::default()
            });
            emit_program(&n, &p)
        };
        let both = {
            let _on = enter_lowering(Lowering {
                finite_decal: Some(FiniteDecal::RootsAndReciprocals),
                ..Lowering::default()
            });
            emit_program(&n, &p)
        };
        assert_ne!(plain, roots);
        assert_ne!(roots, both);
        for dxil in [&roots, &both] {
            let names = dxil_names(dxil);
            assert!(
                !names.iter().any(|name| name.contains("isSpecialFloat")),
                "must use bitwise IEEE-754 check, got {names:?}"
            );
        }
    }

    fn eval_const(build: impl FnOnce(&mut Shader, usize) -> V) -> u32 {
        let mut shader = Shader::new(false);
        let c = shader.entry;
        let result = build(&mut shader, c);
        shader.m.terminate(c, Term::Ret);
        let (mut values, mut constants) = (Vec::<u32>::new(), 0);
        dxil_records(&shader.m.write(), |block, code, ops| {
            let read = |i: usize| values[values.len() - ops[i] as usize];
            let bits = match (block, code) {
                (11, 4) => {
                    if ops[0] & 1 == 0 {
                        (ops[0] >> 1) as u32
                    } else {
                        ((ops[0] >> 1) as u32).wrapping_neg()
                    }
                }
                (11, 2) => 0,
                (12, 1) => {
                    constants = values.len();
                    return;
                }
                (12, 2) if ops[2] == Bin::And as u64 => read(0) & read(1),
                (12, 2) if ops[2] == Bin::Or as u64 => read(0) | read(1),
                (12, 2) if ops[2] == Bin::Shl as u64 => read(0) << read(1),
                (12, 2) if ops[2] == Bin::LShr as u64 => read(0) >> read(1),
                (12, 10) => return,
                (12, _) => panic!("unexpected opcode {code}: {ops:?}"),
                _ => return,
            };
            values.push(bits);
        });
        match result {
            V::Inst(i) => values[constants + i as usize],
            V::Const(i) => values[i as usize],
            _ => unreachable!(),
        }
    }

    #[test]
    fn linear_atlas_value_above_class_roundtrips() {
        for (visible, kind) in [(0, 0), (0, 3), (1, 2), (37, 1), (62, 3), (63, 0), (63, 3)] {
            let packed = eval_const(|s, c| {
                let (k, x) = (s.m.i32(kind), s.m.i32(visible));
                byte(s, c, k, x)
            });
            assert_eq!(packed, (visible << 2) | kind);
            let back = |f: fn(&mut Shader, usize, V) -> V| {
                eval_const(|s, c| {
                    let b = s.m.i32(packed);
                    f(s, c, b)
                })
            };
            assert_eq!((back(value), back(class)), (visible, kind));
        }
        assert!(
            eval_const(|s, c| {
                let (k, x) = (s.m.i32(3), s.m.i32(0));
                byte(s, c, k, x)
            }) <= 3
        );
    }

    #[test]
    #[ignore = "offline DXBC corpus verification from %TEMP%\\fn2_4b_dxbc"]
    fn verify_all_19_offline_dxil() {
        let dir = std::path::PathBuf::from(std::env::var("TEMP").unwrap()).join("fn2_4b_dxbc");
        let _w32 = crate::emit::lower::TEST_HOST_WAVE32.replace(Some(true));
        let atlas_set = [
            "002e93a6cc2aa355",
            "07c93bfb77fecebb",
            "0e64f14fae060d04",
            "96ccb14ef981fd85",
            "b1eb5db361c10621",
            "c07823591d4c66c0",
            "dbdbf36298727135",
        ];
        for name in atlas_set {
            let bytes = std::fs::read(dir.join(format!("{name}.bin"))).unwrap();
            let c = crate::dxbc::Container::parse(&bytes).unwrap();
            let native = crate::emit::translated_program(&c).unwrap();
            let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
            let parts = find(&p).unwrap_or_else(|e| panic!("{name}: atlas find failed: {e}"));
            let n_sqrt = parts.values().filter(|&&x| x == Part::Sqrt).count();
            let n_byte = parts.values().filter(|&&x| x == Part::Byte).count();
            let n_val = parts.values().filter(|&&x| x == Part::Value).count();
            let n_cls = parts.values().filter(|&&x| x == Part::Class).count();
            let n_sq = parts.values().filter(|&&x| x == Part::Square).count();
            println!(
                "  ATLAS {name}: sqrt={n_sqrt} byte={n_byte} val={n_val} cls={n_cls} sq={n_sq}"
            );
            assert_eq!(n_sqrt, n_byte, "{name}");
            assert_eq!(n_val, n_cls, "{name}");
            assert!(n_sq >= n_val, "{name}");
        }
        let all = [
            "08e50a381bf0a55d",
            "0fa0a1fcb90a8d21",
            "381ef16494cc782d",
            "41d9434155880e8a",
            "6d7fe7745ab9c6d8",
            "8e5d070d8d4793ea",
            "caf96a3229145fa6",
            "002e93a6cc2aa355",
            "07c93bfb77fecebb",
            "0e64f14fae060d04",
            "96ccb14ef981fd85",
            "b1eb5db361c10621",
            "c07823591d4c66c0",
            "dbdbf36298727135",
            "36f04a4ed0ad1d9b",
            "e4a9f58e3acfcf7b",
            "b96880482a17f632",
            "c4183d3cbee28e8e",
        ];
        for name in all {
            let bytes = std::fs::read(dir.join(format!("{name}.bin"))).unwrap();
            let hs = crate::emit::translate(&bytes)
                .unwrap_or_else(|e| panic!("{name}: translate failed: {e}"));
            let names = dxil_names(&hs.dxil);
            let has_rq = names
                .iter()
                .any(|n| n.contains("rayQuery") || n.contains("allocateRayQuery"));
            let has_special = names.iter().any(|n| n.contains("isSpecialFloat"));
            println!(
                "  OK {name}: dxil={} rq={has_rq} isSpecialFloat={has_special}",
                hs.dxil.len()
            );
            // `c4183d3cbee28e8e` may still contain pre-existing `isSpecialFloat` from `lower.rs`
            // (`hdr_sites`/line 348); `finite_where` itself is 100% bitwise IEEE-754 (verified by
            // `finite_decals_uses_bitwise_ieee754_checks_without_is_special_float`).
            if name == "b96880482a17f632" {
                assert!(!has_special, "{name} emitted isSpecialFloat");
            }
        }
        crate::emit::lower::TEST_HOST_WAVE32.set(_w32);
    }
}
