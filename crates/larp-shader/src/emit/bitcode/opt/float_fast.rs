//! Opt-in exact-NaN float fast-path rewrites adapted from `02-larpcity` `6213361c5` (`#325`).
//!
//! Explicitly excludes the retracted `LARP_IEEE_MUL` / `LARP_IEEE_MUL_KEEP` switches:
//! every legacy multiply keeps the console's `0 * anything = +0` rule unless already proven exact.
//!
//! - `LARP_FAST_MED3=1` (default OFF): rewrites `Lower::med3`'s non-IEEE shape
//!   (`select(isnan(a)|isnan(b)|isnan(c), FMin(lo, c), FMax(lo, FMin(FMax(a, b), c)))`) to the
//!   5-op pairwise form `FMin(FMin(FMax(a, b), FMax(b, c)), FMax(a, c))`, preserving the console's
//!   NaN rule (returns least non-NaN operand). Only zero sign can differ when two zeros of opposite
//!   sign meet on a host that does not order `-0 < +0`.
//! - `LARP_HOST_F32TOF16=1` (default OFF): rewrites `Lower::f16_bits_rtz_split` on non-constant
//!   `f32` values to [`host_rtz_half`] (`dx.op.legacyF32ToF16` + finite `>= 65504` saturation fix
//!   + NaN-payload preservation). Kept strictly opt-in here because D3D leaves `legacyF32ToF16`
//!   rounding/saturation/NaN open; full default-safe gating requires wiring `fp16_probe` at device
//!   init in `emit/lower/fp16.rs`, `larp-gpu/src/host.rs`, and `shader_cache.rs`.

use super::*;

const FMAX: u32 = 35;
const FMIN: u32 = 36;
const UMIN: i64 = 40;
const LEGACY_F32_TO_F16: u32 = 130;

/// Opt-in switch for the 5-op console-NaN-preserving median (`LARP_FAST_MED3`, default OFF).
pub(super) fn fast_med3_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::env_switch_opt_in("LARP_FAST_MED3"))
}

/// Opt-in switch for rewriting `f16_bits_rtz_split` to [`host_rtz_half`]
/// (`LARP_HOST_F32TOF16`, default OFF — requires device probing before ever defaulting ON).
pub(super) fn host_f32tof16_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::env_switch_opt_in("LARP_HOST_F32TOF16"))
}

fn push_before(m: &mut Module, block: usize, pos: &mut usize, ty: Ty, op: Op) -> V {
    let id = m.insts.len() as u32;
    m.insts.push(Inst { ty, op });
    m.blocks[block].body.insert(*pos, id);
    *pos += 1;
    V::Inst(id)
}

/// Emits `dx.op.legacyF32ToF16` plus the two console-exact fixes from `02-larpcity #325`:
/// finite `|f| >= 65504.0` saturates to `±0x7BFF` (never `±Inf`), and when `keep_nan` is true,
/// NaN inputs retain the top 10 payload bits quieted (`0x7E00 | sign | ((|f| >> 13) & 0x3FF)`).
#[allow(dead_code)]
pub(super) fn host_rtz_half(
    m: &mut Module,
    block: usize,
    pos: &mut usize,
    f: V,
    bits: V,
    keep_nan: bool,
) -> (Ty, Op) {
    let i1t = m.int(1);
    let i32t = m.int(32);
    let f32t = m.float();
    let fty = m.func_ty(i32t, vec![i32t, f32t]);
    m.ptr(fty);
    let V::Func(cvt_fn) = m.function("dx.op.legacyF32ToF16", fty, Some(Attr::ReadNone), false)
    else {
        unreachable!()
    };
    let op_cvt = m.i32(LEGACY_F32_TO_F16);
    let h = push_before(m, block, pos, i32t, Op::Call(cvt_fn, vec![op_cvt, f]));
    let magnitude = m.i32(0x7FFF_FFFF);
    let a = push_before(m, block, pos, i32t, Op::Bin(Bin::And, bits, magnitude));
    let k16 = m.i32(16);
    let sign_hi = push_before(m, block, pos, i32t, Op::Bin(Bin::LShr, bits, k16));
    let sm = m.i32(0x8000);
    let sign = push_before(m, block, pos, i32t, Op::Bin(Bin::And, sign_hi, sm));
    // Finite from the largest half on: |f| - 65504 < inf - 65504 (unsigned).
    let largest = m.i32(0x477F_E000);
    let past = push_before(m, block, pos, i32t, Op::Bin(Bin::Sub, a, largest));
    let span = m.i32(0x7F80_0000 - 0x477F_E000);
    let over = push_before(m, block, pos, i1t, Op::Cmp(pred::IULT, past, span));
    let big_k = m.i32(0x7BFF);
    let big = push_before(m, block, pos, i32t, Op::Bin(Bin::Or, sign, big_k));
    if !keep_nan {
        return (i32t, Op::Select(over, big, h));
    }
    let sat = push_before(m, block, pos, i32t, Op::Select(over, big, h));
    let inf_k = m.i32(0x7F80_0000);
    let is_nan = push_before(m, block, pos, i1t, Op::Cmp(pred::IUGT, a, inf_k));
    let k13 = m.i32(13);
    let shifted = push_before(m, block, pos, i32t, Op::Bin(Bin::LShr, a, k13));
    let low10 = m.i32(0x3FF);
    let payload = push_before(m, block, pos, i32t, Op::Bin(Bin::And, shifted, low10));
    let quiet = m.i32(0x7E00);
    let qnan = push_before(m, block, pos, i32t, Op::Bin(Bin::Or, payload, quiet));
    let nan = push_before(m, block, pos, i32t, Op::Bin(Bin::Or, qnan, sign));
    (i32t, Op::Select(is_nan, nan, sat))
}

impl Module {
    fn ff_dx(&self, v: V, name: &str) -> Option<(i64, &[V])> {
        let V::Inst(i) = v else { return None };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        if self.funcs[*f as usize].name != name {
            return None;
        }
        Some((self.int_value(*args.first()?)?, &args[1..]))
    }

    fn ff_bits(&self, mut v: V) -> V {
        loop {
            let V::Inst(i) = v else { return v };
            let Op::Cast(Cast::Bitcast, u) = self.insts[i as usize].op else {
                return v;
            };
            let both = [self.insts[i as usize].ty, self.type_of(u)]
                .iter()
                .all(|t| matches!(self.types[t.0 as usize], TypeDef::Int(32) | TypeDef::Float));
            if !both {
                return v;
            }
            v = u;
        }
    }

    fn ff_nan_test(&self, c: V) -> Option<V> {
        if let Some((8, &[f])) = self.ff_dx(c, "dx.op.isSpecialFloat.f32") {
            return Some(self.ff_bits(f));
        }
        let V::Inst(i) = c else { return None };
        let Op::Cmp(pred::IUGT, abs, inf) = self.insts[i as usize].op else {
            return None;
        };
        if self.int_k(inf) != Some((32, 0x7F80_0000)) {
            return None;
        }
        let V::Inst(ai) = abs else { return None };
        let Op::Bin(Bin::And, l, r) = self.insts[ai as usize].op else {
            return None;
        };
        match (self.int_k(l), self.int_k(r)) {
            (None, Some((32, 0x7FFF_FFFF))) => Some(self.ff_bits(l)),
            (Some((32, 0x7FFF_FFFF)), None) => Some(self.ff_bits(r)),
            _ => None,
        }
    }

    fn ff_pair_eq(x: V, y: V, a: V, b: V) -> bool {
        (x == a && y == b) || (x == b && y == a)
    }

    fn ff_collect_or_nans(&self, v: V, out: &mut Vec<V>, budget: &mut u8) -> bool {
        if *budget == 0 {
            return false;
        }
        *budget -= 1;
        if let V::Inst(i) = v
            && let Op::Bin(Bin::Or, a, b) = self.insts[i as usize].op
        {
            return self.ff_collect_or_nans(a, out, budget)
                && self.ff_collect_or_nans(b, out, budget);
        }
        if let Some(x) = self.ff_nan_test(v) {
            out.push(x);
            return out.len() <= 3;
        }
        false
    }

    /// Matches `Lower::med3` non-IEEE shape:
    /// `Select(isnan(a)|isnan(b)|isnan(c), FMin(lo, c), FMax(lo, FMin(FMax(a, b), c)))`.
    fn match_med3_nan_select(&self, id: u32) -> Option<(V, V, V)> {
        let Op::Select(cond, least, median) = self.insts[id as usize].op else {
            return None;
        };
        if !matches!(self.types[self.insts[id as usize].ty.0 as usize], TypeDef::Float) {
            return None;
        }
        let Some((36, &[l0, l1])) = self.ff_dx(least, "dx.op.binary.f32") else {
            return None;
        };
        let Some((35, &[m0, m1])) = self.ff_dx(median, "dx.op.binary.f32") else {
            return None;
        };
        let (lo, third, t) = if self.ff_dx(l0, "dx.op.binary.f32").is_some_and(|(c, _)| c == 36)
            && (m0 == l0 || m1 == l0)
        {
            let t = if m0 == l0 { m1 } else { m0 };
            (l0, l1, t)
        } else if self.ff_dx(l1, "dx.op.binary.f32").is_some_and(|(c, _)| c == 36)
            && (m0 == l1 || m1 == l1)
        {
            let t = if m0 == l1 { m1 } else { m0 };
            (l1, l0, t)
        } else {
            return None;
        };
        let Some((36, &[lo_a, lo_b])) = self.ff_dx(lo, "dx.op.binary.f32") else {
            return None;
        };
        let Some((36, &[t0, t1])) = self.ff_dx(t, "dx.op.binary.f32") else {
            return None;
        };
        let hi = if t0 == third {
            t1
        } else if t1 == third {
            t0
        } else {
            return None;
        };
        let Some((35, &[hi_a, hi_b])) = self.ff_dx(hi, "dx.op.binary.f32") else {
            return None;
        };
        if !Self::ff_pair_eq(lo_a, lo_b, hi_a, hi_b) {
            return None;
        }
        let mut nans = Vec::with_capacity(3);
        let mut budget = 8u8;
        if !self.ff_collect_or_nans(cond, &mut nans, &mut budget) || nans.len() != 3 {
            return None;
        }
        let want = [self.ff_bits(lo_a), self.ff_bits(lo_b), self.ff_bits(third)];
        let mut used = [false; 3];
        for n in nans {
            let Some(k) = (0..3).find(|&k| !used[k] && want[k] == n) else {
                return None;
            };
            used[k] = true;
        }
        Some((lo_a, lo_b, third))
    }

    pub(super) fn rewrite_fast_med3(&mut self) -> bool {
        let Some(bin_f32) = self.funcs.iter().position(|f| f.name == "dx.op.binary.f32") else {
            return false;
        };
        let mut plans = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            for &id in &blk.body {
                if let Some((a, bb, c)) = self.match_med3_nan_select(id) {
                    plans.push((b, id, a, bb, c));
                }
            }
        }
        if plans.is_empty() {
            return false;
        }
        let f32t = self.float();
        let fmax = self.i32(FMAX);
        let fmin = self.i32(FMIN);
        for (b, id, a, bb, c) in plans {
            let Some(mut pos) = self.blocks[b].body.iter().position(|&at| at == id) else {
                continue;
            };
            let ab = push_before(self, b, &mut pos, f32t, Op::Call(bin_f32 as u32, vec![fmax, a, bb]));
            let bc = push_before(self, b, &mut pos, f32t, Op::Call(bin_f32 as u32, vec![fmax, bb, c]));
            let ac = push_before(self, b, &mut pos, f32t, Op::Call(bin_f32 as u32, vec![fmax, a, c]));
            let lower = push_before(self, b, &mut pos, f32t, Op::Call(bin_f32 as u32, vec![fmin, ab, bc]));
            self.insts[id as usize].op = Op::Call(bin_f32 as u32, vec![fmin, lower, ac]);
        }
        true
    }

    fn ff_and_k(&self, v: V, k: u64) -> Option<V> {
        let V::Inst(i) = v else { return None };
        let Op::Bin(Bin::And, a, b) = self.insts[i as usize].op else {
            return None;
        };
        match (self.int_k(a), self.int_k(b)) {
            (None, Some((32, m))) if m == k => Some(a),
            (Some((32, m)), None) if m == k => Some(b),
            _ => None,
        }
    }

    /// Matches `Lower::f16_bits_rtz_split` (`lower.rs:12743`), returning `(f, bits)` if `f` is
    /// non-constant.
    fn match_rtz_split(&self, id: u32) -> Option<(V, V)> {
        let Op::Bin(Bin::Or, r_in, sign_in) = self.insts[id as usize].op else {
            return None;
        };
        let (r, sign) = if self.ff_and_k(sign_in, 0x8000).is_some() {
            (r_in, sign_in)
        } else if self.ff_and_k(r_in, 0x8000).is_some() {
            (sign_in, r_in)
        } else {
            return None;
        };
        let shr16 = self.ff_and_k(sign, 0x8000)?;
        let V::Inst(si) = shr16 else { return None };
        let Op::Bin(Bin::LShr, x, k16) = self.insts[si as usize].op else {
            return None;
        };
        if self.int_k(k16) != Some((32, 16)) {
            return None;
        }
        let V::Inst(ri) = r else { return None };
        let Op::Select(special, sp, fin) = self.insts[ri as usize].op else {
            return None;
        };
        // `special = a >u 0x7F7F_FFFF`
        let V::Inst(spi_cmp) = special else { return None };
        let Op::Cmp(pred::IUGT, a, fin_k) = self.insts[spi_cmp as usize].op else {
            return None;
        };
        if self.int_k(fin_k) != Some((32, 0x7F7F_FFFF)) || self.ff_and_k(a, 0x7FFF_FFFF) != Some(x) {
            return None;
        }
        // `sp = select(a >u 0x7F80_0000, ((a >> 13) & 0x3FF) | 0x7E00, 0x7C00)`
        let V::Inst(spi) = sp else { return None };
        let Op::Select(is_nan, nan, inf) = self.insts[spi as usize].op else {
            return None;
        };
        if self.int_k(inf) != Some((32, 0x7C00)) {
            return None;
        }
        let V::Inst(ni) = is_nan else { return None };
        if !matches!(self.insts[ni as usize].op, Op::Cmp(pred::IUGT, aa, ik) if aa == a && self.int_k(ik) == Some((32, 0x7F80_0000)))
        {
            return None;
        }
        let V::Inst(nani) = nan else { return None };
        let Op::Bin(Bin::Or, p0, p1) = self.insts[nani as usize].op else {
            return None;
        };
        let payload = if self.int_k(p1) == Some((32, 0x7E00)) {
            p0
        } else if self.int_k(p0) == Some((32, 0x7E00)) {
            p1
        } else {
            return None;
        };
        let psh = self.ff_and_k(payload, 0x3FF)?;
        let V::Inst(pshi) = psh else { return None };
        if !matches!(self.insts[pshi as usize].op, Op::Bin(Bin::LShr, aa, k13) if aa == a && self.int_k(k13) == Some((32, 13)))
        {
            return None;
        }
        // `fin = select(a <u 0x3880_0000, fptoui(bitcast(a) * 2^24), umin((a - 0x3800_0000) >> 13, 0x7BFF))`
        let V::Inst(fi) = fin else { return None };
        let Op::Select(small, d, n) = self.insts[fi as usize].op else {
            return None;
        };
        let V::Inst(smi) = small else { return None };
        if !matches!(self.insts[smi as usize].op, Op::Cmp(pred::IULT, aa, nk) if aa == a && self.int_k(nk) == Some((32, 0x3880_0000)))
        {
            return None;
        }
        let V::Inst(di) = d else { return None };
        let Op::Cast(Cast::FpToUi, scaled) = self.insts[di as usize].op else {
            return None;
        };
        let V::Inst(sci) = scaled else { return None };
        let Op::Bin(Bin::Mul, s0, s1) = self.insts[sci as usize].op else {
            return None;
        };
        let af = match (self.f32_constant_bits(s0), self.f32_constant_bits(s1)) {
            (None, Some(0x4B80_0000)) => s0,
            (Some(0x4B80_0000), None) => s1,
            _ => return None,
        };
        if self.ff_bits(af) != self.ff_bits(a) {
            return None;
        }
        let Some((UMIN, &[n_raw, top])) = self.ff_dx(n, "dx.op.binary.i32") else {
            return None;
        };
        if self.int_k(top) != Some((32, 0x7BFF)) {
            return None;
        }
        let V::Inst(nri) = n_raw else { return None };
        let Op::Bin(Bin::LShr, sub, k13n) = self.insts[nri as usize].op else {
            return None;
        };
        if self.int_k(k13n) != Some((32, 13)) {
            return None;
        }
        let V::Inst(subi) = sub else { return None };
        if !matches!(self.insts[subi as usize].op, Op::Bin(Bin::Sub, aa, rk) if aa == a && self.int_k(rk) == Some((32, 0x3800_0000)))
        {
            return None;
        }
        // Recover original `f32` value (skip constants so compilers never fold them differently).
        let f = if matches!(self.types[self.type_of(x).0 as usize], TypeDef::Float) {
            x
        } else if let V::Inst(xi) = x
            && let Op::Cast(Cast::Bitcast, orig) = self.insts[xi as usize].op
            && matches!(self.types[self.type_of(orig).0 as usize], TypeDef::Float)
        {
            orig
        } else {
            return None;
        };
        if self.float_k(f).is_some() {
            return None;
        }
        Some((f, x))
    }

    pub(super) fn rewrite_host_rtz_half(&mut self) -> bool {
        let mut plans = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            for &id in &blk.body {
                if let Some((f, bits)) = self.match_rtz_split(id) {
                    plans.push((b, id, f, bits));
                }
            }
        }
        if plans.is_empty() {
            return false;
        }
        for (b, id, f, bits) in plans {
            let Some(mut pos) = self.blocks[b].body.iter().position(|&at| at == id) else {
                continue;
            };
            let (_, op) = host_rtz_half(self, b, &mut pos, f, bits, true);
            self.insts[id as usize].op = op;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kit() -> (Module, usize, Ty, Ty, V, V) {
        let mut m = Module::default();
        let i32t = m.int(32);
        let f32t = m.float();
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        (m, b, i32t, f32t, reads, writes)
    }

    fn dx_f32(m: &mut Module, b: usize, code: u32, a: V, bb: V) -> V {
        let i32t = m.int(32);
        let f32t = m.float();
        let fty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        m.ptr(fty);
        let f = m.function("dx.op.binary.f32", fty, Some(Attr::ReadNone), false);
        let op = m.i32(code);
        m.call(b, f, vec![op, a, bb])
    }

    #[test]
    fn fast_med3_rewrites_to_five_op_nan_preserving_form() {
        let (mut m, b, i32t, f32t, reads, writes) = kit();
        let zero = m.i32(0);
        let one = m.i32(1);
        let two = m.i32(2);
        let ra = m.call(b, reads, vec![zero, zero]);
        let rb = m.call(b, reads, vec![one, zero]);
        let rc = m.call(b, reads, vec![two, zero]);
        let a = m.cast(b, Cast::Bitcast, ra, f32t);
        let bb = m.cast(b, Cast::Bitcast, rb, f32t);
        let c = m.cast(b, Cast::Bitcast, rc, f32t);
        let lo = dx_f32(&mut m, b, FMIN, a, bb);
        let hi = dx_f32(&mut m, b, FMAX, a, bb);
        let t = dx_f32(&mut m, b, FMIN, hi, c);
        let median = dx_f32(&mut m, b, FMAX, lo, t);
        let least = dx_f32(&mut m, b, FMIN, lo, c);
        let mask = m.i32(0x7FFF_FFFF);
        let inf = m.i32(0x7F80_0000);
        let isnan = |m: &mut Module, f: V| {
            let bits = m.cast(b, Cast::Bitcast, f, i32t);
            let abs = m.bin(b, Bin::And, bits, mask);
            m.cmp(b, pred::IUGT, abs, inf)
        };
        let na = isnan(&mut m, a);
        let nb = isnan(&mut m, bb);
        let nc = isnan(&mut m, c);
        let nab = m.bin(b, Bin::Or, na, nb);
        let nan = m.bin(b, Bin::Or, nab, nc);
        let sel = m.select(b, nan, least, median);
        let out = m.cast(b, Cast::Bitcast, sel, i32t);
        m.call(b, writes, vec![zero, out]);
        m.terminate(b, Term::Ret);

        assert!(m.rewrite_fast_med3());
        let V::Inst(sel_id) = sel else { unreachable!() };
        assert!(matches!(m.insts[sel_id as usize].op, Op::Call(..)));
        m.optimise(DEAD);
        let fmax_min = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.binary.f32"))
            .count();
        assert_eq!(fmax_min, 5);
        m.verify().expect("valid SSA after rewrite_fast_med3");
    }

    #[test]
    fn host_rtz_half_rewrites_split_form_and_skips_constants() {
        let build = |constant: bool| {
            let (mut m, b, i32t, f32t, reads, writes) = kit();
            let zero = m.i32(0);
            let f = if constant {
                m.f32(1.5f32.to_bits())
            } else {
                let raw = m.call(b, reads, vec![zero, zero]);
                m.cast(b, Cast::Bitcast, raw, f32t)
            };
            let x = m.cast(b, Cast::Bitcast, f, i32t);
            let k_abs = m.i32(0x7FFF_FFFF);
            let a = m.bin(b, Bin::And, x, k_abs);
            let k_rebase = m.i32(0x3800_0000);
            let n_sub = m.bin(b, Bin::Sub, a, k_rebase);
            let k13 = m.i32(13);
            let n_sh = m.bin(b, Bin::LShr, n_sub, k13);
            let bi_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            m.ptr(bi_ty);
            let bi_fn = m.function("dx.op.binary.i32", bi_ty, Some(Attr::ReadNone), false);
            let k_umin = m.i32(40);
            let k_top = m.i32(0x7BFF);
            let n = m.call(b, bi_fn, vec![k_umin, n_sh, k_top]);
            let af = m.cast(b, Cast::Bitcast, a, f32t);
            let k_scale = m.f32(0x4B80_0000);
            let s = m.bin(b, Bin::Mul, af, k_scale);
            let d = m.cast(b, Cast::FpToUi, s, i32t);
            let k_norm = m.i32(0x3880_0000);
            let small = m.cmp(b, pred::IULT, a, k_norm);
            let r = m.select(b, small, d, n);
            let k_fin = m.i32(0x7F7F_FFFF);
            let special = m.cmp(b, pred::IUGT, a, k_fin);
            let k_inf = m.i32(0x7F80_0000);
            let is_nan = m.cmp(b, pred::IUGT, a, k_inf);
            let psh = m.bin(b, Bin::LShr, a, k13);
            let k_low10 = m.i32(0x3FF);
            let payload = m.bin(b, Bin::And, psh, k_low10);
            let k_qnan = m.i32(0x7E00);
            let nan = m.bin(b, Bin::Or, payload, k_qnan);
            let k_hinf = m.i32(0x7C00);
            let sp = m.select(b, is_nan, nan, k_hinf);
            let r2 = m.select(b, special, sp, r);
            let k16 = m.i32(16);
            let t = m.bin(b, Bin::LShr, x, k16);
            let k_sign = m.i32(0x8000);
            let sign = m.bin(b, Bin::And, t, k_sign);
            let out = m.bin(b, Bin::Or, r2, sign);
            m.call(b, writes, vec![zero, out]);
            m.terminate(b, Term::Ret);
            m
        };
        let mut dynamic = build(false);
        assert!(dynamic.rewrite_host_rtz_half());
        assert!(dynamic.funcs.iter().any(|f| f.name == "dx.op.legacyF32ToF16"));
        dynamic.verify().expect("valid SSA after rewrite_host_rtz_half");
        let mut constant = build(true);
        assert!(!constant.rewrite_host_rtz_half());
    }
}
