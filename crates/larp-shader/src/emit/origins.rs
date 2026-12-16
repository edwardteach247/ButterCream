//! Where a scalar value comes from, so that the edges of a join bringing one
//! value under different names count as bringing one (`17-revive 70f0e6a` /
//! `iamsandakelum/ravana 4806dcc4`, GPL-3.0-or-later; `W8D-6`).

use super::bitcode::FxHashMap as HashMap;

use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Inst, PARKED, Program, Reg, Value};

/// How many moves, joins and load addresses a value is followed through.
const DEPTH: u32 = 32;

/// The last SGPR that holds a dword rather than a condition register.
const LAST_DWORD_SGPR: u8 = 105;

/// The parts of names of scalar instructions whose writes depend on more than
/// their operands: the program counter, hardware registers, relative register
/// moves and calls.
const IMPURE: [&str; 7] = [
    "getpc", "getreg", "movrel", "setpc", "swappc", "call", "rfe",
];

/// Inline integer constant source codes (0..=64, -1..=-16).
const INLINE_INTEGERS: std::ops::RangeInclusive<u8> = 128..=208;

/// Inline float constant source codes.
const INLINE_FLOATS: std::ops::RangeInclusive<u8> = 240..=248;

/// Where an SSA value is defined in [`Program`].
#[derive(Debug, Clone, Copy)]
enum Def {
    Inst { block: usize, inst: usize, write: usize },
    Phi { block: usize, index: usize },
}

/// An operand of a scalar computation, by what it holds.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum KeyOperand {
    Inline(u8),
    Literal(u32),
    Null,
    Read(Value),
}

/// What two values made apart can both hold: a scalar instruction's write from
/// its operands, or a dword a scalar load reads.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Held {
    /// Write `write` of a pure scalar instruction named `name`.
    Computed {
        name: &'static str,
        write: usize,
        operands: Vec<KeyOperand>,
        immediate: Option<u16>,
        reads: Vec<Value>,
    },
    /// A dword a scalar load reads without asking for coherence.
    Dword {
        buffer: bool,
        address: Vec<Value>,
        soffset_const: Option<u8>,
        byte: i64,
    },
}

/// Whether `reg` is a dword SGPR or a scalar parked in a VGPR lane by `ir::unspill`.
#[inline]
fn is_scalar_data_reg(reg: Reg) -> bool {
    matches!(reg, Reg::S(c) if c <= LAST_DWORD_SGPR || c >= PARKED)
}

/// The dwords `inst` writes paired with those it copies when it is an
/// `s_mov_b32` or `s_mov_b64` reading and writing only scalar data registers,
/// as many of each.
fn scalar_copy(inst: &Inst) -> Option<impl Iterator<Item = (Value, Value)> + '_> {
    if !matches!(inst.name(), "s_mov_b32" | "s_mov_b64") {
        return None;
    }
    if inst.writes.is_empty() || inst.writes.len() != inst.reads.len() {
        return None;
    }
    let all_scalar = |list: &[(Reg, Value)]| list.iter().all(|&(r, _)| is_scalar_data_reg(r));
    if !all_scalar(&inst.writes) || !all_scalar(&inst.reads) {
        return None;
    }
    Some(
        inst.writes
            .iter()
            .zip(&inst.reads)
            .map(|(&(_, dst), &(_, src))| (dst, src)),
    )
}

/// The origins of a program's scalar values, found as asked.
pub(super) struct Origins<'a> {
    ir: &'a Program,
    defs: HashMap<Value, Def>,
    found: HashMap<Value, Value>,
    held: HashMap<Held, Value>,
}

impl<'a> Origins<'a> {
    /// Builds the origin index for `ir`.
    pub(super) fn new(ir: &'a Program) -> Self {
        let mut defs = HashMap::default();
        for (block, b) in ir.blocks.iter().enumerate() {
            for (index, phi) in b.phis.iter().enumerate() {
                defs.insert(phi.value, Def::Phi { block, index });
            }
            for (inst, op) in b.insts.iter().enumerate() {
                for (write, &(_, v)) in op.writes.iter().enumerate() {
                    defs.insert(v, Def::Inst { block, inst, write });
                }
            }
        }
        Self {
            ir,
            defs,
            found: HashMap::default(),
            held: HashMap::default(),
        }
    }

    /// Whether every value of `values` comes from one origin.
    pub(super) fn one(&mut self, values: &[Value]) -> bool {
        let Some((&first, rest)) = values.split_first() else {
            return true;
        };
        let origin = self.origin(first, DEPTH);
        rest.iter().all(|&value| self.origin(value, DEPTH) == origin)
    }

    /// The origin of `value`, followed through at most `depth` more steps.
    fn origin(&mut self, value: Value, depth: u32) -> Value {
        if let Some(&found) = self.found.get(&value) {
            return found;
        }
        if depth == 0 {
            return value;
        }
        self.found.insert(value, value);
        let ir = self.ir;
        let origin = match self.defs.get(&value).copied() {
            Some(Def::Inst { block, inst, write }) => {
                self.written(&ir.blocks[block].insts[inst], write, value, depth - 1)
            }
            Some(Def::Phi { block, index }) => {
                let args = &ir.blocks[block].phis[index].args;
                self.joined(args, value, depth - 1)
            }
            None => value,
        };
        self.found.insert(value, origin);
        origin
    }

    fn written(&mut self, op: &Inst, write: usize, value: Value, depth: u32) -> Value {
        if let Some((_, copied)) = scalar_copy(op).and_then(|mut pairs| pairs.nth(write)) {
            return self.origin(copied, depth);
        }
        let held = self
            .computed(op, write, depth)
            .or_else(|| self.dword(op, write, depth));
        held.map_or(value, |held| *self.held.entry(held).or_insert(value))
    }

    fn computed(&mut self, op: &Inst, write: usize, depth: u32) -> Option<Held> {
        let Fields::Sop { src, imm, .. } = &op.fields else {
            return None;
        };
        let name = op.name();
        if name.is_empty() || IMPURE.iter().any(|part| name.contains(part)) {
            return None;
        }
        let mut operands = Vec::with_capacity(src.len());
        for &field in src {
            match field {
                Operand::Const(code)
                    if INLINE_INTEGERS.contains(&code) || INLINE_FLOATS.contains(&code) =>
                {
                    operands.push(KeyOperand::Inline(code));
                }
                Operand::Literal(lit) => {
                    operands.push(KeyOperand::Literal(lit));
                }
                Operand::Scalar { code: NULL, .. } => {
                    operands.push(KeyOperand::Null);
                }
                Operand::Scalar { code, dwords } => {
                    for at in 0..dwords {
                        let read = op.read(Reg::S(code.checked_add(at)?))?;
                        operands.push(KeyOperand::Read(self.origin(read, depth)));
                    }
                }
                _ => return None,
            }
        }
        let mut reads = Vec::with_capacity(op.reads.len());
        for &(_, read) in &op.reads {
            reads.push(self.origin(read, depth));
        }
        Some(Held::Computed {
            name,
            write,
            operands,
            immediate: *imm,
            reads,
        })
    }

    fn joined(&mut self, args: &[Value], value: Value, depth: u32) -> Value {
        let mut brought = None;
        for &arg in args {
            let origin = self.origin(arg, depth);
            if origin == value || brought == Some(origin) {
                continue;
            }
            if brought.is_some() {
                return value;
            }
            brought = Some(origin);
        }
        brought.unwrap_or(value)
    }

    fn dword(&mut self, op: &Inst, write: usize, depth: u32) -> Option<Held> {
        let Fields::Smem {
            data,
            base,
            offset,
            soffset,
            cache,
        } = &op.fields
        else {
            return None;
        };
        let name = op.name();
        let buffer = name.starts_with("s_buffer_load_dword");
        if !buffer && !name.starts_with("s_load_dword") {
            return None;
        }
        if cache.glc || cache.dlc {
            return None;
        }
        let Some(Operand::Scalar { code: data_code, .. }) = *data else {
            return None;
        };
        let (Reg::S(reg_code), _) = *op.writes.get(write)? else {
            return None;
        };
        let place = reg_code.checked_sub(data_code)?;
        let mut address = Vec::new();
        let Operand::Scalar { code: base_code, dwords: base_dwords } = *base else {
            return None;
        };
        for at in 0..base_dwords {
            let read = op.read(Reg::S(base_code.checked_add(at)?))?;
            address.push(self.origin(read, depth));
        }
        let soffset_const = match *soffset {
            Operand::Scalar { code: NULL, .. } => None,
            Operand::Scalar { code, dwords } => {
                for at in 0..dwords {
                    let read = op.read(Reg::S(code.checked_add(at)?))?;
                    address.push(self.origin(read, depth));
                }
                None
            }
            Operand::Const(c) if INLINE_INTEGERS.contains(&c) => Some(c),
            _ => return None,
        };
        Some(Held::Dword {
            buffer,
            address,
            soffset_const,
            byte: i64::from(*offset) + 4 * i64::from(place),
        })
    }
}
