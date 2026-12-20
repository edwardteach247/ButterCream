//! Exact DXIL instruction reverter, part of [`super::FOLD`] (gated by `LARP_DXIL_REVERT`,
//! default ON after per-scene benchmarks showed `=1` beat `=0` across Vice Beach
//! (`+1.1..+2.0 FPS`, `p99 -4.4 ms`), Brickell (`+0.6..+0.9`), Keys (`+1.3`), and
//! NorthBeach (`+0.6..+0.7`); set `0`/`off`/`false`/`no` to disable for A/B profiling).
//!
//! Recognises sequences emitted when the console compiler lowered operations RDNA 2 lacks
//! (32-bit unsigned divide/remainder, median-of-three clamp, low-bit shift masks, and
//! translator-inserted `UMin` bounds) by exact IR shape (never by program hash) and restores
//! the equivalent operation with identical results for every input.
//!
//! Ported from `70-fidelity` (`8b7e6c5`) / Bandaid 0.0.4 (`dasidk/bandaid`, `c42c70b`), exact
//! rules only, extended to match ButterCreme's `dx.op.binaryWithTwoOuts.i32(42, ...)` `mul_hi`
//! lowering as well as the 64-bit `trunc(lshr(mul(zext, zext), 32))` form.

use super::*;

/// `(2^32 - 512)` as an `f32`: scale of the reciprocal estimate.
const RCP_SCALE: u32 = 0x4F7F_FFFE;

/// `dx.op.binary.f32` opcodes.
const FMAX: i64 = 35;
const FMIN: i64 = 36;
/// `dx.op.binary.i32` opcodes.
const UMAX: i64 = 39;
const UMIN: i64 = 40;
/// `dx.op.binaryWithTwoOuts.i32` opcode for unsigned 32x32->64 multiply (`{hi, lo}`).
const UMUL_HI: i64 = 42;

/// `dx.op` opcodes allowed by [`Module::rv_lanes_agree`].
const MATH: std::ops::RangeInclusive<i64> = 6..=56;
const CREATE_HANDLE: i64 = 57;
const CBUFFER_LOAD_LEGACY: i64 = 59;
const BUFFER_LOAD: i64 = 68;
const GROUP_ID: i64 = 94;
const WAVE_READ_LANE_FIRST: i64 = 118;
const RAW_BUFFER_LOAD: i64 = 139;
const IS_HELPER_LANE: i64 = 221;
const ANNOTATE_HANDLE: i64 = 216;
const CREATE_HANDLE_FROM_BINDING: i64 = 217;
const CREATE_HANDLE_FROM_HEAP: i64 = 218;

/// Maximum graph nodes inspected per range or uniformity proof.
const PROOF_VISITS: u32 = 1 << 14;

/// Runtime switch for the exact DXIL reverter (`LARP_DXIL_REVERT`, default ON).
pub(super) fn revert_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::env_switch_default_on("LARP_DXIL_REVERT"))
}

#[cfg(test)]
thread_local! {
    /// Sites reverted on this thread: quotients, remainders, clamps, medians skipped for zero
    /// bounds on unordered-zero hosts, masks, bounds, and divides skipped for non-uniform divisor.
    pub(crate) static SITES: std::cell::Cell<[u32; 7]> = const { std::cell::Cell::new([0; 7]) };
}

fn count(_n: usize) {
    #[cfg(test)]
    SITES.with(|s| {
        let mut sites = s.get();
        sites[_n] += 1;
        s.set(sites);
    });
}

#[derive(Clone, Debug)]
enum MinMax {
    X(V),
    K(f32),
    Min(Box<MinMax>, Box<MinMax>),
    Max(Box<MinMax>, Box<MinMax>),
}

fn host_min(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() || a < b || (a == b && a.is_sign_negative()) {
        a
    } else {
        b
    }
}

fn host_max(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() || a > b || (a == b && a.is_sign_positive()) {
        a
    } else {
        b
    }
}

fn zeros_ordered() -> bool {
    crate::emit::lower::host_float_bits() & 1 != 0
}

impl MinMax {
    fn at(&self, x: f32) -> f32 {
        match self {
            Self::X(_) => x,
            Self::K(k) => *k,
            Self::Min(a, b) => host_min(a.at(x), b.at(x)),
            Self::Max(a, b) => host_max(a.at(x), b.at(x)),
        }
    }

    fn constants(&self, into: &mut Vec<f32>) {
        match self {
            Self::X(_) => {}
            Self::K(k) => into.push(*k),
            Self::Min(a, b) | Self::Max(a, b) => {
                a.constants(into);
                b.constants(into);
            }
        }
    }

    fn variable(&self) -> Option<V> {
        match self {
            Self::X(v) => Some(*v),
            Self::K(_) => None,
            Self::Min(a, b) | Self::Max(a, b) => a.variable().or_else(|| b.variable()),
        }
    }
}

fn float_above(k: f32) -> f32 {
    let bits = k.to_bits();
    f32::from_bits(if k > 0.0 { bits + 1 } else { bits - 1 })
}

fn float_below(k: f32) -> f32 {
    let bits = k.to_bits();
    f32::from_bits(if k > 0.0 { bits - 1 } else { bits + 1 })
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Div {
    x: V,
    y: V,
    q0: V,
    r0: V,
    read: Option<V>,
}

struct Flow {
    block_of: Vec<u32>,
    loops: Vec<Vec<bool>>,
}

impl Flow {
    fn same_pass(&self, i: u32, at: usize) -> bool {
        let b = self.block_of[i as usize];
        b != u32::MAX && self.loops.iter().all(|body| !body[b as usize] || body[at])
    }
}

impl Module {
    /// Runs every exact reverter rule once; returns whether the module changed.
    pub(super) fn revert(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let mut changed = self.revert_udiv();
        changed |= self.revert_clamp();
        changed |= self.revert_masks_and_bounds();
        changed
    }

    fn rv_plain(&self, mut v: V) -> V {
        loop {
            let V::Inst(i) = v else { return v };
            let Op::Cast(Cast::Bitcast, w) = self.insts[i as usize].op else {
                return v;
            };
            let V::Inst(j) = w else { return v };
            let Op::Cast(Cast::Bitcast, u) = self.insts[j as usize].op else {
                return v;
            };
            if self.type_of(u) != self.insts[i as usize].ty {
                return v;
            }
            v = u;
        }
    }

    fn rv_op(&self, v: V) -> Option<&Op> {
        match self.rv_plain(v) {
            V::Inst(i) => Some(&self.insts[i as usize].op),
            _ => None,
        }
    }

    fn rv_is_i32(&self, v: V) -> bool {
        matches!(self.types[self.type_of(v).0 as usize], TypeDef::Int(32))
    }

    fn rv_is_f32(&self, v: V) -> bool {
        matches!(self.types[self.type_of(v).0 as usize], TypeDef::Float)
    }

    fn rv_float_bits(&self, v: V) -> Option<u32> {
        let V::Const(i) = v else { return None };
        match self.consts[i as usize] {
            (ty, Const::Float(bits)) if matches!(self.types[ty.0 as usize], TypeDef::Float) => {
                Some(bits)
            }
            _ => None,
        }
    }

    fn rv_existing_i32(&self, k: u32) -> Option<V> {
        let ty = self.ty_i32?;
        self.const_ids
            .get(&(ty, Const::Int(i64::from(k as i32))))
            .map(|&i| V::Const(i))
    }

    fn rv_int_bin(&self, v: V, op: Bin) -> Option<(V, V)> {
        let v = self.rv_plain(v);
        match self.rv_op(v)? {
            &Op::Bin(o, a, b) if o == op && self.rv_is_i32(v) => {
                Some((self.rv_plain(a), self.rv_plain(b)))
            }
            _ => None,
        }
    }

    fn rv_plus_one(&self, v: V) -> Option<V> {
        let (a, b) = self.rv_int_bin(v, Bin::Add)?;
        match (self.int_value(a), self.int_value(b)) {
            (Some(1), None) => Some(b),
            (None, Some(1)) => Some(a),
            _ => None,
        }
    }

    /// Matches unsigned 32x32 high half in either ButterCreme's native
    /// `extract(dx.op.binaryWithTwoOuts.i32(42, a, b), 0)` form or the 64-bit
    /// `trunc(lshr(mul(zext a, zext b), 32))` form.
    fn rv_umulh(&self, v: V) -> Option<(V, V)> {
        let v = self.rv_plain(v);
        let V::Inst(i) = v else { return None };
        if !self.rv_is_i32(v) {
            return None;
        }
        if let Op::Extract(prod, 0) = self.insts[i as usize].op
            && let Some((UMUL_HI, &[a, b])) = self.rv_dx(prod, "dx.op.binaryWithTwoOuts.i32")
            && self.rv_is_i32(a)
            && self.rv_is_i32(b)
        {
            return Some((self.rv_plain(a), self.rv_plain(b)));
        }
        let Op::Cast(Cast::Trunc, high) = self.insts[i as usize].op else {
            return None;
        };
        let V::Inst(h) = high else { return None };
        let Op::Bin(Bin::LShr, product, by) = self.insts[h as usize].op else {
            return None;
        };
        if !matches!(
            self.types[self.insts[h as usize].ty.0 as usize],
            TypeDef::Int(64)
        ) || self.int_k(by) != Some((64, 32))
        {
            return None;
        }
        let V::Inst(p) = product else { return None };
        let Op::Bin(Bin::Mul, a, b) = self.insts[p as usize].op else {
            return None;
        };
        let operand = |x: V| -> Option<V> {
            if let Some((64, k)) = self.int_k(x) {
                return u32::try_from(k).ok().and_then(|k| self.rv_existing_i32(k));
            }
            let V::Inst(xi) = x else { return None };
            let Op::Cast(Cast::ZExt, y) = self.insts[xi as usize].op else {
                return None;
            };
            self.rv_is_i32(y).then(|| self.rv_plain(y))
        };
        Some((operand(a)?, operand(b)?))
    }

    fn rv_select(&self, v: V) -> Option<(V, V, V)> {
        match self.rv_op(v)? {
            &Op::Select(c, t, f) => Some((c, self.rv_plain(t), self.rv_plain(f))),
            _ => None,
        }
    }

    fn rv_is_ule(&self, c: V, y: V, r: V) -> bool {
        let Some(&Op::Cmp(p, a, b)) = self.rv_op(c) else {
            return false;
        };
        let (a, b) = (self.rv_plain(a), self.rv_plain(b));
        (p == pred::IULE && a == y && b == r) || (p == pred::IUGE && a == r && b == y)
    }

    fn rv_reciprocal(&self, z: V) -> Option<(V, Option<V>)> {
        let (a, b) = self.rv_int_bin(z, Bin::Add)?;
        [(a, b), (b, a)].into_iter().find_map(|(z0, h)| {
            let (e, read) = self.rv_first_lane(z0);
            let &Op::Cast(Cast::FpToUi, scaled) = self.rv_op(e)? else {
                return None;
            };
            if !self.rv_is_i32(e) {
                return None;
            }
            let (h0, h1) = self.rv_umulh(h)?;
            let t = if h0 == z0 {
                h1
            } else if h1 == z0 {
                h0
            } else {
                return None;
            };
            let (t0, t1) = self.rv_int_bin(t, Bin::Mul)?;
            let neg = if t0 == z0 {
                t1
            } else if t1 == z0 {
                t0
            } else {
                return None;
            };
            let rcp = self.rv_unscaled(scaled)?;
            let f = self.rv_reciprocal_of(rcp)?;
            let &Op::Cast(Cast::UiToFp, of) = self.rv_op(f)? else {
                return None;
            };
            let y = self.rv_plain(of);
            (self.rv_is_i32(y) && self.rv_negates(neg, y)).then_some((y, read))
        })
    }

    fn rv_negates(&self, neg: V, y: V) -> bool {
        if let Some((zero, of)) = self.rv_int_bin(neg, Bin::Sub)
            && self.int_value(zero) == Some(0)
        {
            return of == y;
        }
        self.rv_bin_k(neg, Bin::Xor, u32::MAX)
            .is_some_and(|w| self.rv_bin_k(y, Bin::Add, 1) == Some(w))
    }

    fn rv_first_lane(&self, v: V) -> (V, Option<V>) {
        let v = self.rv_plain(v);
        let read_of = |r: V| match self.rv_dx(r, "dx.op.waveReadLaneFirst.i32") {
            Some((WAVE_READ_LANE_FIRST, &[u])) => Some(self.rv_plain(u)),
            _ => None,
        };
        if let Some(u) = read_of(v) {
            return (u, Some(v));
        }
        if let Some((c, own, first)) = self.rv_select(v)
            && matches!(
                self.rv_dx(c, "dx.op.isHelperLane.i1"),
                Some((IS_HELPER_LANE, []))
            )
            && read_of(first) == Some(own)
        {
            return (own, Some(first));
        }
        (v, None)
    }

    fn rv_unscaled(&self, scaled: V) -> Option<V> {
        let scaled = self.rv_plain(scaled);
        if !self.rv_is_f32(scaled) {
            return None;
        }
        let product = |p: V| -> Option<V> {
            let &Op::Bin(Bin::Mul, s0, s1) = self.rv_op(p)? else {
                return None;
            };
            let (s0, s1) = (self.rv_plain(s0), self.rv_plain(s1));
            match (self.rv_float_bits(s0), self.rv_float_bits(s1)) {
                (Some(RCP_SCALE), None) => Some(s1),
                (None, Some(RCP_SCALE)) => Some(s0),
                _ => None,
            }
        };
        if let Some(rcp) = product(scaled) {
            return Some(rcp);
        }
        let (c, zero, p) = self.rv_select(scaled)?;
        let rcp = product(p)?;
        let &Op::Cmp(pred::OEQ, a, b) = self.rv_op(c)? else {
            return None;
        };
        let (a, b) = (self.rv_plain(a), self.rv_plain(b));
        let tested = match (self.rv_float_bits(a), self.rv_float_bits(b)) {
            (None, Some(0)) => a,
            (Some(0), None) => b,
            _ => return None,
        };
        (self.rv_float_bits(zero) == Some(0) && tested == rcp).then_some(rcp)
    }

    fn rv_reciprocal_of(&self, rcp: V) -> Option<V> {
        let rcp = self.rv_plain(rcp);
        if !self.rv_is_f32(rcp) {
            return None;
        }
        self.rv_one_over(rcp).or_else(|| self.rv_rounded(rcp))
    }

    fn rv_one_over(&self, r: V) -> Option<V> {
        let &Op::Bin(Bin::SDiv, one, f) = self.rv_op(r)? else {
            return None;
        };
        (self.rv_is_f32(r) && self.rv_float_bits(self.rv_plain(one)) == Some(1.0f32.to_bits()))
            .then_some(self.rv_plain(f))
    }

    fn rv_bin_k(&self, v: V, op: Bin, k: u32) -> Option<V> {
        let (a, b) = self.rv_int_bin(v, op)?;
        let is_k = |x: V| self.int_k(x) == Some((32, u64::from(k)));
        if is_k(b) {
            Some(a)
        } else if is_k(a) && matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor) {
            Some(b)
        } else {
            None
        }
    }

    fn rv_other_factor(&self, v: V, of: V) -> Option<V> {
        let (a, b) = self.rv_int_bin(v, Bin::Mul)?;
        if a == of {
            Some(b)
        } else if b == of {
            Some(a)
        } else {
            None
        }
    }

    fn rv_rounded(&self, rcp: V) -> Option<V> {
        let V::Inst(i) = rcp else { return None };
        let Op::Cast(Cast::Bitcast, s) = self.insts[i as usize].op else {
            return None;
        };
        if !self.rv_is_i32(s) {
            return None;
        }
        let (normal, fixed, r0) = self.rv_select(s)?;
        let f = self.rv_one_over(self.rv_bits(r0))?;
        if !self.rv_is_i32(r0) {
            return None;
        }
        let is_ab = |v: V| self.rv_is_i32(v) && self.rv_bits(v) == f;
        let mantissa = |v: V| -> Option<V> {
            let low = self.rv_bin_k(v, Bin::Or, 0x80_0000)?;
            self.rv_bin_k(low, Bin::And, 0x7F_FFFF)
        };
        let &Op::Cmp(p, a, b) = self.rv_op(normal)? else {
            return None;
        };
        let (a, b) = (self.rv_plain(a), self.rv_plain(b));
        let top = |v: V| self.int_k(v) == Some((32, 250));
        let e1 = match p {
            pred::IULE if top(b) => a,
            pred::IUGE if top(a) => b,
            _ => return None,
        };
        let e = self.rv_bin_k(e1, Bin::Sub, 1)?;
        let field = self.rv_bin_k(e, Bin::And, 0xFF)?;
        if !is_ab(self.rv_bin_k(field, Bin::LShr, 23)?) {
            return None;
        }
        let flag = |v: V| -> Option<V> {
            let (c, one, zero) = self.rv_select(v)?;
            (self.rv_is_i32(v)
                && self.int_k(one) == Some((32, 1))
                && self.int_k(zero) == Some((32, 0)))
            .then_some(c)
        };
        let above = |c: V| -> Option<(V, V)> {
            let &Op::Cmp(p, a, b) = self.rv_op(c)? else {
                return None;
            };
            let (a, b) = (self.rv_plain(a), self.rv_plain(b));
            match p {
                pred::SGT => Some((a, b)),
                pred::SLT => Some((b, a)),
                _ => None,
            }
        };
        let (s0, s1) = self.rv_int_bin(fixed, Bin::Add)?;
        let (less, up) = [(s0, s1), (s1, s0)]
            .into_iter()
            .find(|&(less, up)| self.rv_int_bin(less, Bin::Sub).is_some() && flag(up).is_some())?;
        let (rb, down) = self.rv_int_bin(less, Bin::Sub)?;
        let (d2, ma) = above(flag(down)?)?;
        let (nma, d2_up) = above(flag(up)?)?;
        if d2_up != d2 {
            return None;
        }
        let (zero, nma_of) = self.rv_int_bin(nma, Bin::Sub)?;
        if self.int_k(zero) != Some((32, 0)) || nma_of != ma || !is_ab(mantissa(ma)?) {
            return None;
        }
        let product = self.rv_bin_k(d2, Bin::Shl, 1)?;
        if mantissa(self.rv_other_factor(product, ma)?)? != rb {
            return None;
        }
        let (from, off) = self.rv_int_bin(rb, Bin::Sub)?;
        if from != r0 {
            return None;
        }
        let &Op::Cast(Cast::FpToSi, rounded) = self.rv_op(off)? else {
            return None;
        };
        let Some((26, &[scaled])) = self.rv_dx(self.rv_plain(rounded), "dx.op.unary.f32") else {
            return None;
        };
        let scaled = self.rv_plain(scaled);
        let V::Inst(si) = scaled else { return None };
        let Op::Bin(Bin::Mul, s0, s1) = self.insts[si as usize].op else {
            return None;
        };
        let distance = |v: V| -> bool {
            let Some(&Op::Cast(Cast::SiToFp, d)) = self.rv_op(v) else {
                return false;
            };
            self.rv_other_factor(d, ma)
                .and_then(mantissa)
                .is_some_and(|m| m == r0)
        };
        let (s0, s1) = (self.rv_plain(s0), self.rv_plain(s1));
        let inv = if distance(s0) {
            s1
        } else if distance(s1) {
            s0
        } else {
            return None;
        };
        let V::Inst(ii) = inv else { return None };
        let Op::Bin(Bin::Mul, i0, i1) = self.insts[ii as usize].op else {
            return None;
        };
        let (i0, i1) = (self.rv_plain(i0), self.rv_plain(i1));
        let both = match (self.rv_float_bits(i0), self.rv_float_bits(i1)) {
            (None, Some(0x3400_0000)) => i0,
            (Some(0x3400_0000), None) => i1,
            _ => return None,
        };
        let V::Inst(bi) = both else { return None };
        let Op::Bin(Bin::Mul, b0, b1) = self.insts[bi as usize].op else {
            return None;
        };
        let bits_of = |v: V, k: u32| -> Option<V> {
            let v = self.rv_plain(v);
            let V::Inst(vi) = v else { return None };
            let Op::Cast(Cast::Bitcast, w) = self.insts[vi as usize].op else {
                return None;
            };
            self.rv_bin_k(w, Bin::And, k)
        };
        let factors = [b0, b1].map(|v| (bits_of(v, 0x7FFF_FFFF), bits_of(v, 0x7F80_0000)));
        let ok = |(abs, _): (Option<V>, Option<V>), (_, exp): (Option<V>, Option<V>)| {
            abs == Some(r0) && exp.is_some_and(is_ab)
        };
        let typed =
            [rcp, inv, both, scaled].iter().all(|&v| self.rv_is_f32(v)) && self.rv_is_i32(off);
        (typed && (ok(factors[0], factors[1]) || ok(factors[1], factors[0]))).then_some(f)
    }

    fn rv_estimate(&self, q0: V) -> Option<(V, V, Option<V>)> {
        let (a, b) = self.rv_umulh(q0)?;
        [(a, b), (b, a)]
            .into_iter()
            .find_map(|(x, z)| self.rv_reciprocal(z).map(|(y, read)| (x, y, read)))
            .filter(|&(x, ..)| self.rv_is_i32(x))
    }

    fn rv_first_remainder(&self, r0: V) -> Option<Div> {
        let r0 = self.rv_plain(r0);
        let (x, p) = self.rv_int_bin(r0, Bin::Sub)?;
        let (p0, p1) = self.rv_int_bin(p, Bin::Mul)?;
        [(p0, p1), (p1, p0)].into_iter().find_map(|(q0, y)| {
            let (ex, ey, read) = self.rv_estimate(q0)?;
            (ex == x && ey == y).then_some(Div { x, y, q0, r0, read })
        })
    }

    fn rv_second_remainder(&self, r1: V) -> Option<Div> {
        let (c, taken, r0) = self.rv_select(r1)?;
        let d = self.rv_first_remainder(r0)?;
        (self.rv_int_bin(taken, Bin::Sub)? == (d.r0, d.y) && self.rv_is_ule(c, d.y, d.r0))
            .then_some(d)
    }

    fn rv_second_quotient(&self, q1: V) -> Option<Div> {
        let (c, taken, q0) = self.rv_select(q1)?;
        if self.rv_plus_one(taken)? != q0 {
            return None;
        }
        let (x, y, read) = self.rv_estimate(q0)?;
        let &Op::Cmp(p, a, b) = self.rv_op(c)? else {
            return None;
        };
        let (a, b) = (self.rv_plain(a), self.rv_plain(b));
        let r0 = match p {
            pred::IULE if a == y => b,
            pred::IUGE if b == y => a,
            _ => return None,
        };
        let d = self.rv_first_remainder(r0)?;
        (d == Div {
            x,
            y,
            q0,
            r0: d.r0,
            read,
        })
        .then_some(d)
    }

    fn rv_second_step(&self, c: V, d: Div) -> Option<V> {
        let &Op::Cmp(p, a, b) = self.rv_op(c)? else {
            return None;
        };
        let (a, b) = (self.rv_plain(a), self.rv_plain(b));
        let r1 = match p {
            pred::IULE if a == d.y => b,
            pred::IUGE if b == d.y => a,
            _ => return None,
        };
        (self.rv_second_remainder(r1)? == d).then_some(r1)
    }

    fn rv_divide(&self, v: V) -> Option<(Div, bool)> {
        let (c, taken, kept) = self.rv_select(v)?;
        if let Some(q1) = self.rv_plus_one(taken).filter(|&q1| q1 == kept) {
            let d = self.rv_second_quotient(q1)?;
            self.rv_second_step(c, d)?;
            return Some((d, true));
        }
        let d = self.rv_second_remainder(kept)?;
        let r1 = self.rv_second_step(c, d)?;
        (r1 == kept && self.rv_int_bin(taken, Bin::Sub)? == (r1, d.y)).then_some((d, false))
    }

    fn rv_insert(&mut self, block: usize, pos: &mut usize, ty: Ty, op: Op) -> V {
        let id = self.insts.len() as u32;
        self.insts.push(Inst { ty, op });
        self.blocks[block].body.insert(*pos, id);
        *pos += 1;
        V::Inst(id)
    }

    fn rv_flow(&self) -> Flow {
        let mut block_of = vec![u32::MAX; self.insts.len()];
        for (b, block) in self.blocks.iter().enumerate() {
            for &i in block.phis.iter().chain(&block.body) {
                block_of[i as usize] = b as u32;
            }
        }
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let (mut enter, mut leave) = (vec![usize::MAX; n], vec![0; n]);
        let mut clock = 1;
        enter[0] = 0;
        let mut stack = vec![(0usize, 0usize)];
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match tree.children[b].get(k) {
                Some(&c) => {
                    enter[c] = clock;
                    clock += 1;
                    stack.push((c, 0));
                }
                None => {
                    leave[b] = clock;
                    clock += 1;
                    stack.pop();
                }
            }
        }
        let dominates = |a: usize, b: usize| {
            enter[a] != usize::MAX
                && enter[b] != usize::MAX
                && enter[a] <= enter[b]
                && leave[b] <= leave[a]
        };
        let mut loops = Vec::new();
        for &b in &tree.order {
            for &h in successors(self.blocks[b].term).iter() {
                if !dominates(h, b) {
                    continue;
                }
                let mut body = vec![false; n];
                body[h] = true;
                let mut work = vec![b];
                while let Some(x) = work.pop() {
                    if !std::mem::replace(&mut body[x], true) {
                        work.extend(tree.preds[x].iter().copied());
                    }
                }
                loops.push(body);
            }
        }
        Flow { block_of, loops }
    }

    fn rv_lanes_agree(&self, v: V, at: usize, flow: &Flow) -> bool {
        let mut seen = vec![false; self.insts.len()];
        let mut visits = 0u32;
        let mut work = vec![v];
        while let Some(v) = work.pop() {
            let i = match v {
                V::Const(_) => continue,
                V::Inst(i) => i,
                _ => return false,
            };
            if std::mem::replace(&mut seen[i as usize], true) {
                continue;
            }
            visits += 1;
            if visits > PROOF_VISITS {
                return false;
            }
            match &self.insts[i as usize].op {
                Op::Bin(_, a, b) | Op::Cmp(_, a, b) => work.extend([*a, *b]),
                Op::Cast(_, a) | Op::Extract(a, _) => work.push(*a),
                Op::Select(c, a, b) => work.extend([*c, *a, *b]),
                Op::Call(f, args) if self.funcs[*f as usize].name.starts_with("dx.op.") => {
                    let Some(code) = args.first().and_then(|&k| self.int_value(k)) else {
                        return false;
                    };
                    match code {
                        GROUP_ID => {}
                        WAVE_READ_LANE_FIRST if flow.same_pass(i, at) => {}
                        RAW_BUFFER_LOAD | BUFFER_LOAD if flow.same_pass(i, at) => {
                            work.extend_from_slice(&args[1..])
                        }
                        CREATE_HANDLE
                        | CBUFFER_LOAD_LEGACY
                        | ANNOTATE_HANDLE
                        | CREATE_HANDLE_FROM_BINDING
                        | CREATE_HANDLE_FROM_HEAP => work.extend_from_slice(&args[1..]),
                        code if MATH.contains(&code) => work.extend_from_slice(&args[1..]),
                        _ => return false,
                    }
                }
                _ => return false,
            }
        }
        true
    }

    /// Rule 1: reciprocal divide quotients and remainders back to `udiv` / `urem` (with zero-divisor
    /// guard matching the console's `q = x == 0 ? 2 : x + 1`, `r = x` for dynamic divisors).
    pub(super) fn revert_udiv(&mut self) -> bool {
        let scale = (0..self.consts.len() as u32)
            .any(|k| self.rv_float_bits(V::Const(k)) == Some(RCP_SCALE));
        if !scale || self.blocks.is_empty() {
            return false;
        }
        let reached = self.reached();
        let mut flow: Option<Flow> = None;
        let mut plans: Vec<(usize, u32, Div, bool)> = Vec::new();
        for (b, block) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &block.body {
                if !matches!(self.insts[i as usize].op, Op::Select(..))
                    || !self.rv_is_i32(V::Inst(i))
                {
                    continue;
                }
                let Some((d, quotient)) = self.rv_divide(V::Inst(i)) else {
                    continue;
                };
                if self.int_value(d.y) == Some(0) {
                    continue;
                }
                if let Some(V::Inst(read)) = d.read {
                    let flow = flow.get_or_insert_with(|| self.rv_flow());
                    let at = flow.block_of[read as usize];
                    if at == u32::MAX || !self.rv_lanes_agree(d.y, at as usize, flow) {
                        count(6);
                        continue;
                    }
                }
                plans.push((b, i, d, quotient));
            }
        }
        if plans.is_empty() {
            return false;
        }
        let (i1, i32t) = (self.int(1), self.int(32));
        let (zero, one, two) = (self.i32(0), self.i32(1), self.i32(2));
        let umax_ty = self.func_ty(i32t, vec![i32t; 3]);
        self.ptr(umax_ty);
        let V::Func(umax) =
            self.function("dx.op.binary.i32", umax_ty, Some(Attr::ReadNone), false)
        else {
            return false;
        };
        let umax_code = self.i32(UMAX as u32);
        for &(b, i, d, quotient) in &plans {
            let op = if quotient { Bin::UDiv } else { Bin::URem };
            count(if quotient { 0 } else { 1 });
            if self.int_value(d.y).is_some() {
                self.insts[i as usize].op = Op::Bin(op, d.x, d.y);
                continue;
            }
            let Some(mut pos) = self.blocks[b].body.iter().position(|&at| at == i) else {
                continue;
            };
            let by_zero = self.rv_insert(b, &mut pos, i1, Op::Cmp(pred::EQ, d.y, zero));
            let safe = self.rv_insert(b, &mut pos, i32t, Op::Call(umax, vec![umax_code, d.y, one]));
            let divided = self.rv_insert(b, &mut pos, i32t, Op::Bin(op, d.x, safe));
            let console = if quotient {
                let none = self.rv_insert(b, &mut pos, i1, Op::Cmp(pred::EQ, d.x, zero));
                let next = self.rv_insert(b, &mut pos, i32t, Op::Bin(Bin::Add, d.x, one));
                self.rv_insert(b, &mut pos, i32t, Op::Select(none, two, next))
            } else {
                d.x
            };
            self.insts[i as usize].op = Op::Select(by_zero, console, divided);
        }
        true
    }

    fn rv_bits(&self, mut v: V) -> V {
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

    fn rv_dx(&self, v: V, name: &str) -> Option<(i64, &[V])> {
        let V::Inst(i) = v else { return None };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        if self
            .funcs
            .get(*f as usize)
            .is_none_or(|func| func.name != name)
        {
            return None;
        }
        Some((self.int_value(*args.first()?)?, &args[1..]))
    }

    fn rv_nan_test(&self, c: V) -> Option<V> {
        if let Some((8, &[f])) = self.rv_dx(c, "dx.op.isSpecialFloat.f32") {
            return Some(self.rv_bits(f));
        }
        let V::Inst(i) = c else { return None };
        let Op::Cmp(pred::IUGT, abs, inf) = self.insts[i as usize].op else {
            return None;
        };
        if self.int_value(inf) != Some(0x7F80_0000) {
            return None;
        }
        let V::Inst(a) = abs else { return None };
        let Op::Bin(Bin::And, l, r) = self.insts[a as usize].op else {
            return None;
        };
        match (self.int_value(l), self.int_value(r)) {
            (None, Some(0x7FFF_FFFF)) => Some(self.rv_bits(l)),
            (Some(0x7FFF_FFFF), None) => Some(self.rv_bits(r)),
            _ => None,
        }
    }

    fn rv_min_max(&self, v: V, x: V, depth: u8, zeros: bool) -> Option<MinMax> {
        if !self.rv_is_f32(v) {
            return None;
        }
        if let Some(bits) = self.rv_float_bits(v) {
            let k = f32::from_bits(bits);
            return (!k.is_nan() && (zeros || k != 0.0)).then_some(MinMax::K(k));
        }
        if self.rv_bits(v) == x {
            return Some(MinMax::X(v));
        }
        let Some((code, &[a, b])) = self.rv_dx(v, "dx.op.binary.f32") else {
            return None;
        };
        if depth == 0 || (code != FMIN && code != FMAX) {
            return None;
        }
        let (a, b) = (
            self.rv_min_max(a, x, depth - 1, zeros)?,
            self.rv_min_max(b, x, depth - 1, zeros)?,
        );
        Some(if code == FMIN {
            MinMax::Min(Box::new(a), Box::new(b))
        } else {
            MinMax::Max(Box::new(a), Box::new(b))
        })
    }

    fn rv_clamp(&self, v: V) -> Result<(V, f32, f32), bool> {
        let V::Inst(i) = v else { return Err(false) };
        let Op::Select(c, nan_arm, arm) = self.insts[i as usize].op else {
            return Err(false);
        };
        if !self.rv_is_f32(v) {
            return Err(false);
        }
        let x = self.rv_nan_test(c).ok_or(false)?;
        let zero_bound = |v: V| {
            self.rv_float_bits(v)
                .is_some_and(|bits| bits & 0x7FFF_FFFF == 0)
        };
        let zeros = zeros_ordered();
        let (Some(of_nan), Some(tree)) = (
            self.rv_min_max(nan_arm, x, 6, zeros),
            self.rv_min_max(arm, x, 6, zeros),
        ) else {
            let mut zero = false;
            let mut work = vec![nan_arm, arm];
            let mut budget = 64;
            while let Some(v) = work.pop() {
                budget -= 1;
                if budget == 0 {
                    break;
                }
                zero |= zero_bound(v);
                if let Some((FMIN | FMAX, &[a, b])) = self.rv_dx(v, "dx.op.binary.f32") {
                    work.extend([a, b]);
                }
            }
            return Err(zero && !zeros);
        };
        let variable = tree.variable().ok_or(false)?;
        let (lo, hi) = (tree.at(f32::NEG_INFINITY), tree.at(f32::INFINITY));
        if !(lo.is_finite() && hi.is_finite() && lo <= hi)
            || of_nan.at(f32::NAN).to_bits() != lo.to_bits()
        {
            return Err(false);
        }
        let mut points = vec![
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::MAX,
            f32::MIN,
            0.0,
            -0.0,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::from_bits(0x8000_0001),
            1.0,
            -1.0,
        ];
        let mut constants = Vec::new();
        tree.constants(&mut constants);
        for k in constants {
            if k.is_finite() && k != 0.0 {
                points.extend([k, float_above(k), float_below(k)]);
            }
        }
        let clamp = |x: f32| host_min(host_max(x, lo), hi);
        points
            .iter()
            .all(|&p| tree.at(p).to_bits() == clamp(p).to_bits())
            .then_some((variable, lo, hi))
            .ok_or(false)
    }

    /// Rule 2: `select(isnan(x), ..min/max.., ..min/max..)` proven equal to `clamp(x, lo, hi)`
    /// becomes `FMin(FMax(x, lo), hi)`.
    pub(super) fn revert_clamp(&mut self) -> bool {
        let Some(binary) = self.funcs.iter().position(|f| f.name == "dx.op.binary.f32") else {
            return false;
        };
        if self.blocks.is_empty() {
            return false;
        }
        let reached = self.reached();
        let mut plans: Vec<(usize, u32, V, f32, f32)> = Vec::new();
        for (b, block) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &block.body {
                if !matches!(self.insts[i as usize].op, Op::Select(..)) {
                    continue;
                }
                match self.rv_clamp(V::Inst(i)) {
                    Ok((x, lo, hi)) => plans.push((b, i, x, lo, hi)),
                    Err(true) => count(3),
                    Err(false) => {}
                }
            }
        }
        if plans.is_empty() {
            return false;
        }
        let f32t = self.float();
        let (max, min) = (self.i32(FMAX as u32), self.i32(FMIN as u32));
        for &(b, i, x, lo, hi) in &plans {
            let Some(mut pos) = self.blocks[b].body.iter().position(|&at| at == i) else {
                continue;
            };
            let (lo, hi) = (self.f32(lo.to_bits()), self.f32(hi.to_bits()));
            let raised =
                self.rv_insert(b, &mut pos, f32t, Op::Call(binary as u32, vec![max, x, lo]));
            self.insts[i as usize].op = Op::Call(binary as u32, vec![min, raised, hi]);
            count(2);
        }
        true
    }

    fn rv_most(&self, v: V) -> Option<u32> {
        if !self.rv_is_i32(v) {
            return None;
        }
        let by_kind = self.rv_most_within(v, 12, &std::cell::Cell::new(PROOF_VISITS));
        let by_range = u32::try_from(self.unsigned_max(v, 32, 8))
            .ok()
            .filter(|&most| most != u32::MAX);
        match (by_kind, by_range) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    fn rv_most_within(&self, v: V, depth: u8, visits: &std::cell::Cell<u32>) -> Option<u32> {
        visits.set(visits.get().checked_sub(1)?);
        if let Some((bits, k)) = self.int_k(v) {
            return (bits <= 32).then_some(k as u32);
        }
        let V::Inst(i) = v else { return None };
        let inst = &self.insts[i as usize];
        if self.int_bits(inst.ty)? > 32 {
            return None;
        }
        let next = depth.checked_sub(1)?;
        let at = |x: V| self.rv_most_within(x, next, visits);
        let lower = |x: Option<u32>, y: Option<u32>| match (x, y) {
            (Some(x), Some(y)) => Some(x.min(y)),
            (x, y) => x.or(y),
        };
        let amount = |x: V| self.rv_known(x, visits).map(|k| k & 31);
        match &inst.op {
            Op::Bin(Bin::And, a, b) => lower(at(*a), at(*b)),
            Op::Bin(Bin::Or | Bin::Xor, a, b) => Some(
                u32::MAX
                    .checked_shr(at(*a)?.max(at(*b)?).leading_zeros())
                    .unwrap_or(0),
            ),
            Op::Bin(Bin::Add, a, b) => at(*a)?.checked_add(at(*b)?),
            Op::Bin(Bin::Mul, a, b) => at(*a)?.checked_mul(at(*b)?),
            Op::Bin(Bin::Shl, a, b) => {
                let (most, by) = (at(*a)?, amount(*b)?);
                (most.leading_zeros() >= by).then(|| most << by)
            }
            Op::Bin(Bin::LShr, a, b) => Some(at(*a).unwrap_or(u32::MAX) >> amount(*b).unwrap_or(0)),
            Op::Bin(Bin::UDiv, a, b) => {
                let by = self.rv_known(*b, visits).filter(|&by| by != 0)?;
                Some(at(*a).unwrap_or(u32::MAX) / by)
            }
            Op::Bin(Bin::URem, a, b) => {
                let by = self.rv_known(*b, visits).filter(|&by| by != 0)?;
                lower(at(*a), Some(by - 1))
            }
            Op::Cast(Cast::Bitcast, a) => at(*a),
            Op::Cast(Cast::ZExt, a) => {
                let bits = self.int_bits(self.type_of(*a))?;
                lower(at(*a), (bits < 32).then(|| (1u32 << bits) - 1))
            }
            Op::Select(_, a, b) => Some(at(*a)?.max(at(*b)?)),
            Op::Call(f, args) if self.funcs[*f as usize].name.starts_with("dx.op.") => {
                match self.int_value(*args.first()?)? {
                    UMAX => Some(at(*args.get(1)?)?.max(at(*args.get(2)?)?)),
                    UMIN => lower(at(*args.get(1)?), at(*args.get(2)?)),
                    // Countbits
                    31 => self.int_bits(self.type_of(*args.get(1)?)),
                    // Ubfe(width, offset, value)
                    52 => Some(u32::MAX.checked_shr(32 - amount(*args.get(1)?)?).unwrap_or(0)),
                    // ThreadId, GroupId, ThreadIdInGroup, FlattenedThreadIdInGroup, WaveGetLaneIndex.
                    93 => Some(65_535 * 1024 + 1023),
                    94 => Some(65_535),
                    95 | 96 => Some(1023),
                    111 => Some(127),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn rv_known(&self, v: V, visits: &std::cell::Cell<u32>) -> Option<u32> {
        visits.set(visits.get().checked_sub(1)?);
        if let Some((bits, k)) = self.int_k(v) {
            return (bits <= 32).then_some(k as u32);
        }
        let V::Inst(i) = v else { return None };
        let inst = &self.insts[i as usize];
        if self.int_bits(inst.ty)? != 32 {
            return None;
        }
        match inst.op {
            Op::Bin(Bin::And, a, b) => Some(self.rv_known(a, visits)? & self.rv_known(b, visits)?),
            Op::Bin(Bin::Add, a, b) => Some(
                self.rv_known(a, visits)?
                    .wrapping_add(self.rv_known(b, visits)?),
            ),
            _ => None,
        }
    }

    fn rv_needless_mask(&self, i: u32) -> Option<V> {
        let v = V::Inst(i);
        if !self.rv_is_i32(v) {
            return None;
        }
        match &self.insts[i as usize].op {
            &Op::Bin(op @ (Bin::LShr | Bin::AShr), t, n) => {
                let (32, n) = self.int_k(n)? else { return None };
                if !(1..32).contains(&n) {
                    return None;
                }
                let V::Inst(ti) = t else { return None };
                let Op::Bin(Bin::Shl, x, by) = self.insts[ti as usize].op else {
                    return None;
                };
                if self.int_k(by) != Some((32, n)) {
                    return None;
                }
                let fits = if op == Bin::LShr {
                    u32::MAX >> n
                } else {
                    // Guard `n == 31` (`AShr` by 31 sign-extends bit 0, so only 0 survives).
                    u32::MAX.checked_shr(n as u32 + 1).unwrap_or(0)
                };
                (self.rv_most(x)? <= fits).then_some(x)
            }
            &Op::Bin(Bin::And, a, b) => {
                let (x, mask) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((32, m))) => (a, m),
                    (Some((32, m)), None) => (b, m),
                    _ => return None,
                };
                if mask == 0 || mask & (mask + 1) != 0 {
                    return None;
                }
                (u64::from(self.rv_most(x)?) <= mask).then_some(x)
            }
            _ => None,
        }
    }

    fn rv_needless_bound(&self, i: u32) -> Option<V> {
        let Some((UMIN, &[l, r])) = self.rv_dx(V::Inst(i), "dx.op.binary.i32") else {
            return None;
        };
        let (x, k) = match (self.int_k(l), self.int_k(r)) {
            (None, Some((32, k))) => (l, k),
            (Some((32, k)), None) => (r, k),
            _ => return None,
        };
        (u64::from(self.rv_most(x)?) <= k).then_some(x)
    }

    /// Rules 3 and 4: drops proven-redundant low-bit shift/and masks and translator `UMin` bounds.
    pub(super) fn revert_masks_and_bounds(&mut self) -> bool {
        let reached = self.reached();
        let mut read = vec![false; self.insts.len()];
        for block in &self.blocks {
            if let Some(Term::CondBr(V::Inst(c), ..)) = block.term {
                read[c as usize] = true;
            }
            for &i in block.phis.iter().chain(&block.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(x) = v {
                        read[x as usize] = true;
                    }
                });
            }
        }
        let mut replace: FxHashMap<V, V> = FxHashMap::default();
        for (b, block) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &block.body {
                if !read[i as usize] {
                    continue;
                }
                if let Some(x) = self.rv_needless_mask(i) {
                    replace.insert(V::Inst(i), x);
                    count(4);
                } else if let Some(x) = self.rv_needless_bound(i) {
                    replace.insert(V::Inst(i), x);
                    count(5);
                }
            }
        }
        if replace.is_empty() {
            return false;
        }
        let resolve = |mut v: V| {
            while let Some(&to) = replace.get(&v) {
                v = to;
            }
            v
        };
        for b in 0..self.blocks.len() {
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                self.blocks[b].term = Some(Term::CondBr(resolve(c), t, f));
            }
            for at in 0..self.blocks[b].phis.len() + self.blocks[b].body.len() {
                let phis = self.blocks[b].phis.len();
                let i = if at < phis {
                    self.blocks[b].phis[at]
                } else {
                    self.blocks[b].body[at - phis]
                };
                map_operands(&mut self.insts[i as usize].op, resolve);
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Kit {
        m: Module,
        b: usize,
        i32t: Ty,
        f32t: Ty,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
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
        Kit {
            m,
            b,
            i32t,
            f32t,
            reads,
            writes,
        }
    }

    fn dx_call(m: &mut Module, b: usize, name: &str, ret: Ty, code: u32, args: &[V]) -> V {
        let mut params = vec![m.int(32)];
        params.extend(args.iter().map(|&v| m.type_of(v)));
        let fty = m.func_ty(ret, params);
        m.ptr(fty);
        let f = m.function(name, fty, Some(Attr::ReadNone), false);
        let mut full = vec![m.i32(code)];
        full.extend_from_slice(args);
        m.call(b, f, full)
    }

    fn build_umulh(k: &mut Kit, a: V, b: V, two_outs: bool) -> V {
        if two_outs {
            let pair = k.m.named_struct("dx.types.twoi32", vec![k.i32t; 2]);
            let prod = dx_call(
                &mut k.m,
                k.b,
                "dx.op.binaryWithTwoOuts.i32",
                pair,
                UMUL_HI as u32,
                &[a, b],
            );
            k.m.extract(k.b, prod, 0)
        } else {
            let i64t = k.m.int(64);
            let wa = k.m.cast(k.b, Cast::ZExt, a, i64t);
            let wb = k.m.cast(k.b, Cast::ZExt, b, i64t);
            let prod = k.m.bin(k.b, Bin::Mul, wa, wb);
            let c32 = k.m.k(i64t, 64, 32);
            let hi = k.m.bin(k.b, Bin::LShr, prod, c32);
            k.m.cast(k.b, Cast::Trunc, hi, k.i32t)
        }
    }

    fn build_reciprocal_div(k: &mut Kit, x: V, y: V, two_outs: bool) -> (V, V) {
        let zero = k.m.i32(0);
        let one = k.m.i32(1);
        let fone = k.m.f32(1.0f32.to_bits());
        let scale = k.m.f32(RCP_SCALE);
        let yf = k.m.cast(k.b, Cast::UiToFp, y, k.f32t);
        let rcp = k.m.bin(k.b, Bin::SDiv, fone, yf);
        let scaled = k.m.bin(k.b, Bin::Mul, scale, rcp);
        let z0 = k.m.cast(k.b, Cast::FpToUi, scaled, k.i32t);
        let neg_y = k.m.bin(k.b, Bin::Sub, zero, y);
        let t = k.m.bin(k.b, Bin::Mul, neg_y, z0);
        let h = build_umulh(k, z0, t, two_outs);
        let z = k.m.bin(k.b, Bin::Add, z0, h);
        let q0 = build_umulh(k, x, z, two_outs);
        let q0y = k.m.bin(k.b, Bin::Mul, q0, y);
        let r0 = k.m.bin(k.b, Bin::Sub, x, q0y);
        let c0 = k.m.cmp(k.b, pred::IULE, y, r0);
        let q0p = k.m.bin(k.b, Bin::Add, q0, one);
        let q1 = k.m.select(k.b, c0, q0p, q0);
        let r0m = k.m.bin(k.b, Bin::Sub, r0, y);
        let r1 = k.m.select(k.b, c0, r0m, r0);
        let c1 = k.m.cmp(k.b, pred::IULE, y, r1);
        let q1p = k.m.bin(k.b, Bin::Add, q1, one);
        let q = k.m.select(k.b, c1, q1p, q1);
        let r1m = k.m.bin(k.b, Bin::Sub, r1, y);
        let r = k.m.select(k.b, c1, r1m, r1);
        (q, r)
    }

    #[test]
    fn reverts_udiv_and_urem_for_both_mul_hi_forms() {
        for two_outs in [true, false] {
            for const_div in [false, true] {
                let mut k = kit();
                let zero = k.m.i32(0);
                let one = k.m.i32(1);
                let x = k.m.call(k.b, k.reads, vec![zero, zero]);
                let y = if const_div {
                    k.m.i32(7)
                } else {
                    k.m.call(k.b, k.reads, vec![one, zero])
                };
                let (q, r) = build_reciprocal_div(&mut k, x, y, two_outs);
                k.m.call(k.b, k.writes, vec![q, r]);
                k.m.terminate(k.b, Term::Ret);
                assert!(k.m.revert_udiv(), "two_outs={two_outs} const_div={const_div}");
                let has_udiv = k.m.blocks[k.b]
                    .body
                    .iter()
                    .any(|&id| matches!(k.m.insts[id as usize].op, Op::Bin(Bin::UDiv, ..)));
                let has_urem = k.m.blocks[k.b]
                    .body
                    .iter()
                    .any(|&id| matches!(k.m.insts[id as usize].op, Op::Bin(Bin::URem, ..)));
                assert!(has_udiv && has_urem);
                k.m.verify().expect("valid SSA after revert_udiv");
            }
        }
    }

    #[test]
    fn reverts_nonzero_med3_clamp_to_fmin_fmax() {
        let mut k = kit();
        let zero = k.m.i32(0);
        let raw = k.m.call(k.b, k.reads, vec![zero, zero]);
        let x = k.m.cast(k.b, Cast::Bitcast, raw, k.f32t);
        let lo = k.m.f32(1.0f32.to_bits());
        let hi = k.m.f32(4.0f32.to_bits());
        let raised = dx_call(&mut k.m, k.b, "dx.op.binary.f32", k.f32t, FMAX as u32, &[x, lo]);
        let clamped = dx_call(
            &mut k.m,
            k.b,
            "dx.op.binary.f32",
            k.f32t,
            FMIN as u32,
            &[raised, hi],
        );
        let i1t = k.m.int(1);
        let is_nan = dx_call(&mut k.m, k.b, "dx.op.isSpecialFloat.f32", i1t, 8, &[x]);
        let sel = k.m.select(k.b, is_nan, lo, clamped);
        let out = k.m.cast(k.b, Cast::Bitcast, sel, k.i32t);
        k.m.call(k.b, k.writes, vec![zero, out]);
        k.m.terminate(k.b, Term::Ret);
        assert!(k.m.revert_clamp());
        let Op::Call(f, args) = &k.m.insts[match sel { V::Inst(i) => i as usize, _ => panic!() }].op
        else {
            panic!("expected FMin call");
        };
        assert_eq!(k.m.funcs[*f as usize].name, "dx.op.binary.f32");
        assert_eq!(k.m.int_k(args[0]), Some((32, FMIN as u64)));
        k.m.verify().expect("valid SSA after revert_clamp");
    }

    #[test]
    fn reverts_proven_masks_bounds_and_handles_ashr_31_safely() {
        let mut k = kit();
        let zero = k.m.i32(0);
        let lane = dx_call(&mut k.m, k.b, "dx.op.waveGetLaneIndex.i32", k.i32t, 111, &[]);
        let k24 = k.m.i32(24);
        let shl = k.m.bin(k.b, Bin::Shl, lane, k24);
        let shr = k.m.bin(k.b, Bin::LShr, shl, k24);
        let k1023 = k.m.i32(1023);
        let bounded = dx_call(&mut k.m, k.b, "dx.op.binary.i32", k.i32t, UMIN as u32, &[shr, k1023]);
        // `AShr` by 31 must never panic on shift overflow.
        let k31 = k.m.i32(31);
        let unknown = k.m.call(k.b, k.reads, vec![zero, zero]);
        let s31 = k.m.bin(k.b, Bin::Shl, unknown, k31);
        let a31 = k.m.bin(k.b, Bin::AShr, s31, k31);
        k.m.call(k.b, k.writes, vec![bounded, a31]);
        k.m.terminate(k.b, Term::Ret);
        assert!(k.m.revert_masks_and_bounds());
        let wr_id = k.m.blocks[k.b].body.last().copied().unwrap();
        let Op::Call(_, args) = &k.m.insts[wr_id as usize].op else {
            panic!()
        };
        assert_eq!(args[0], lane);
        assert_eq!(args[1], a31);
        k.m.verify().expect("valid SSA after revert_masks_and_bounds");
    }
}
