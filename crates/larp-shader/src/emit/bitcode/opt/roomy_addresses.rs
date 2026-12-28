//! Raw buffer load addresses with one clamp per base element (`80-vcrr aa52c8d`, GPL-3.0-or-later).
//!
//! Lowering clamps raw buffer addresses twice, `min(min(base + field, R) + shift, R)` with
//! [`CONSTANTS_REACH`] as `R`, once per load. When `field < 0x1000` and `shift <= R`, two values
//! of at most `R` plus `field` sum strictly below `2^32`, so `min(base, R) + shift + field`
//! preserves exact out-of-bounds semantics while sharing `min(base, R) + shift` across every
//! field of the element (458 -> 111 clamps in heavy material pixel shaders).

use super::super::{Attr, Bin, Inst, Module, Op, V};
use super::{CseScope, DescMode, FOLD, LicmMode, OptConfig, REUSE, SinkRematMode};
use crate::emit::shader::CONSTANTS_REACH as REACH;

/// Maximum positive field offset lifted outside the [`REACH`] clamp.
/// Negative offsets (encoded as large `u32` values) stay inside the clamp.
const FIELD: u64 = 0x1000;

/// Recursion depth when proving a value is bounded by [`REACH`].
const DEPTH: u32 = 6;

impl Module {
    /// Strips an outer `UMin(_, k)` where `k >= REACH`.
    fn past_limit(&self, v: V) -> (V, bool) {
        match self.op_of(v).and_then(|op| self.binary_i32_operands(op, 40)) {
            Some((x, k)) if self.int_k(k).is_some_and(|(_, k)| k >= REACH) => (x, true),
            Some((k, x)) if self.int_k(k).is_some_and(|(_, k)| k >= REACH) => (x, true),
            _ => (v, false),
        }
    }

    /// Splits a small non-negative constant field offset (`< FIELD`) off `v`.
    fn past_field(&self, v: V) -> (V, u64) {
        if let Some(&Op::Bin(Bin::Add, a, b)) = self.op_of(v) {
            for (x, k) in [(a, b), (b, a)] {
                if let Some((32, k)) = self.int_k(k)
                    && k < FIELD
                    && self.int_k(x).is_none()
                {
                    return (x, k);
                }
            }
        }
        (v, 0)
    }

    /// Returns `(base, needs_limit, shift, field)` for a clamped raw-buffer byte address.
    ///
    /// Because BC's `Op::Bin` carries no `nuw` bit, an un-clamped `base + shift` arm is split
    /// only when both `base` and `shift` are proven `<= REACH` via `unsigned_max` (guaranteeing
    /// zero 32-bit wrap even after adding `field < FIELD`).
    fn limited_address(&self, v: V) -> Option<(V, bool, Option<V>, u64)> {
        let (mut v, mut limited, mut field) = (v, false, 0);
        for _ in 0..3 {
            let (x, was) = self.past_limit(v);
            let (x, k) = self.past_field(x);
            (v, limited, field) = (x, limited | was, field + k);
        }
        let under = |v: V| self.unsigned_max(v, 32, DEPTH) <= REACH;
        if let Some(&Op::Bin(Bin::Add, a, b)) = self.op_of(v) {
            for (base, shift) in [(a, b), (b, a)] {
                let (x, was) = self.past_limit(base);
                if (was || (limited && under(base))) && under(shift) {
                    let (x, k) = self.past_field(x);
                    let limit = was && !under(x);
                    return (self.int_k(x).is_none() && field + k < FIELD)
                        .then_some((x, limit, Some(shift), field + k));
                }
            }
        }
        (limited && self.int_k(v).is_none() && field < FIELD)
            .then_some((v, !under(v), None, field))
    }

    /// Shares raw-buffer address clamps across fields of the same base element.
    /// Returns `true` if any `rawBufferLoad.*` address was rewritten.
    pub(crate) fn roomy_addresses(&mut self) -> bool {
        let mut plan = Vec::new();
        for (b, block) in self.blocks.iter().enumerate() {
            for (at, &i) in block.body.iter().enumerate() {
                if let Op::Call(f, args) = &self.insts[i as usize].op
                    && self.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad.")
                    && args.len() > 3
                    && let Some(address) = self.limited_address(args[2])
                {
                    plan.push((b, at, i, address));
                }
            }
        }
        if plan.is_empty() {
            return false;
        }
        let int = self.int(32);
        let ty = self.func_ty(int, vec![int, int, int]);
        self.ptr(ty);
        let V::Func(binary) = self.function("dx.op.binary.i32", ty, Some(Attr::ReadNone), false)
        else {
            return false;
        };
        let (min, reach) = (self.i32(40), self.i32(REACH as u32));
        let mut before: Vec<(usize, usize, Vec<u32>)> = Vec::with_capacity(plan.len());
        for (b, at, load, (base, limit, shift, field)) in plan {
            let mut new = Vec::new();
            let mut push = |m: &mut Self, op: Op| {
                let id = m.insts.len() as u32;
                m.insts.push(Inst { ty: int, op });
                new.push(id);
                V::Inst(id)
            };
            let mut address = base;
            if limit {
                address = push(self, Op::Call(binary, vec![min, base, reach]));
            }
            if let Some(shift) = shift {
                address = push(self, Op::Bin(Bin::Add, address, shift));
            }
            if field != 0 {
                let field_v = self.i32(field as u32);
                address = push(self, Op::Bin(Bin::Add, address, field_v));
            }
            let Op::Call(_, args) = &mut self.insts[load as usize].op else {
                unreachable!()
            };
            args[2] = address;
            before.push((b, at, new));
        }
        // Splice back-to-front so earlier indices stay valid.
        for (b, at, new) in before.into_iter().rev() {
            self.blocks[b].body.splice(at..at, new);
        }
        let cfg = OptConfig {
            cse: CseScope::AllCrossBlock,
            dom_loads: false,
            hoist_heap_handles: false,
            licm: LicmMode::None,
            descriptors: DescMode::None,
            sink_remat: SinkRematMode::None,
            wide_shifted_loads: false,
        };
        while self.merge(REUSE | FOLD, cfg, &mut None) {}
        self.drop_dead();
        true
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{Cast, Term, pred};
    use super::*;
    use crate::emit::shader::Shader;

    fn load(s: &mut Shader, handle: V, base: V, field: u32, shift: V) -> V {
        let b = s.entry;
        let min = |s: &mut Shader, x: V| {
            let r = s.m.i32(REACH as u32);
            s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[x, r])
        };
        let k = s.m.i32(field);
        let x = s.m.bin(b, Bin::Add, base, k);
        let x = min(s, x);
        let x = s.m.bin(b, Bin::Add, x, shift);
        let x = min(s, x);
        let ret = s.m.named_struct("dx.types.ResRet.i32", vec![s.t.i32; 5]);
        let (none, one, four) = (s.m.undef(s.t.i32), s.m.i8(1), s.m.i32(4));
        s.op(
            b,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            ret,
            139,
            &[handle, x, none, one, four],
        )
    }

    fn word(s: &mut Shader, row: u32) -> V {
        let (b, h, r) = (s.entry, s.root_cbv_handle(0), s.m.i32(row));
        let load = s.op(
            b,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            s.t.cbuf_ret,
            59,
            &[h, r],
        );
        s.m.extract(b, load, 0)
    }

    fn output(s: &mut Shader, load: V) {
        let w = s.m.extract(s.entry, load, 0);
        let v = s.m.cast(s.entry, Cast::Bitcast, w, s.t.f32);
        let (zero, col) = (s.m.i32(0), s.m.i8(0));
        s.op(
            s.entry,
            "storeOutput.f32",
            Attr::NoUnwind,
            s.t.void,
            5,
            &[zero, zero, col, v],
        );
    }

    fn limits(s: &Shader) -> usize {
        s.m.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&i| s.m.binary_i32_operands(&s.m.insts[i as usize].op, 40).is_some())
            .count()
    }

    fn parts(s: &mut Shader) -> (V, V, V) {
        let b = s.entry;
        let (slot, base, w) = (word(s, 0), word(s, 1), word(s, 2));
        let no = s.m.bool(false);
        let h = s.op(
            b,
            "createHandleFromHeap",
            Attr::ReadNone,
            s.t.handle,
            218,
            &[slot, no, no],
        );
        let handle = s.annotate(b, h, 11, 0);
        let (k27, k12, k4, zero, r) = (
            s.m.i32(27),
            s.m.i32(12),
            s.m.i32(4),
            s.m.i32(0),
            s.m.i32(REACH as u32),
        );
        let near = s.m.bin(b, Bin::LShr, w, k27);
        let near = s.m.bin(b, Bin::And, near, k12);
        let far = s.m.bin(b, Bin::Shl, w, k4);
        let far = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[far, r]);
        let in_heap = s.m.cmp(b, pred::SLT, w, zero);
        (handle, base, s.m.select(b, in_heap, far, near))
    }

    fn done(s: &mut Shader) -> bool {
        s.m.terminate(s.entry, Term::Ret);
        let changed = s.m.roomy_addresses();
        assert!(s.m.verify().is_ok());
        changed
    }

    #[test]
    fn fields_of_one_element_share_one_limit() {
        let mut s = Shader::new(false);
        let (handle, base, shift) = parts(&mut s);
        for field in [16, 20, 24, 0] {
            let l = load(&mut s, handle, base, field, shift);
            output(&mut s, l);
        }
        assert_eq!(limits(&s), 9, "2 limits per load plus 1 for shift");
        assert!(done(&mut s));
        assert_eq!(limits(&s), 2, "one shared limit for base and one for shift");
        let mut fields = Vec::new();
        for &i in &s.m.blocks[0].body {
            if let Op::Call(f, args) = &s.m.insts[i as usize].op
                && s.m.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad.")
            {
                let (_, k) = s.m.past_field(args[2]);
                fields.push(k);
            }
        }
        assert_eq!(fields, [16, 20, 24, 0]);
    }

    #[test]
    fn negative_offset_stays_under_limit() {
        let mut s = Shader::new(false);
        let (handle, base, shift) = parts(&mut s);
        let l = load(&mut s, handle, base, 16u32.wrapping_neg(), shift);
        output(&mut s, l);
        done(&mut s);
        let whole = s.m.blocks[0].body.iter().any(|&i| {
            match s.m.binary_i32_operands(&s.m.insts[i as usize].op, 40) {
                Some((x, _)) => matches!(
                    s.m.op_of(x),
                    Some(&Op::Bin(Bin::Add, _, k)) if s.m.int_k(k) == Some((32, 0xffff_fff0))
                ),
                None => false,
            }
        });
        assert!(whole, "negative offset must stay inside the UMin clamp");
    }
}
