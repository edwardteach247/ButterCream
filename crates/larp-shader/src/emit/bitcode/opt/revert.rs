//! Exact DXIL instruction reverter, part of [`super::FOLD`] (gated by `LARP_SHADER_REVERT`,
//! default `0x1F` = all 5 exact rules; `0`/`off`/`false`/`no` disables; legacy
//! `LARP_DXIL_REVERT=0` also disables when `LARP_SHADER_REVERT` is unset).
//!
//! Recognises sequences emitted when the console compiler lowered operations RDNA 2 lacks
//! by exact IR shape (never by program hash) and restores the equivalent operation with
//! identical results for every input:
//! - bit 0 (`0x01`): `UDIV` — 32-bit reciprocal unsigned divide/remainder
//! - bit 1 (`0x02`): `CLAMP` — median-of-three / min-max clamp canonicalization
//! - bit 2 (`0x04`): `MASK` — 24-bit mul `Ubfe(w, 0, x)` & redundant low-bit shift/and masks
//! - bit 3 (`0x08`): `WATERFALL` — repeatable full-wave and masked `WaveReadLaneFirst` loops
//! - bit 4 (`0x10`): `BOUND` — proven-redundant translator `UMin(x, K)` bounds
//!
//! **HARD SAFETY BLOCK:** Mask is strictly clamped `& 0x1F`. Unsound `PC_PLAIN_MUL`,
//! `PC_NO_OFFSET_BOUND`, and `PC_JOIN_READS` rules are intentionally NEVER implemented.
//!
//! Ported from `70-fidelity` (`8b7e6c5`) / Bandaid (`dasidk/bandaid`, `c42c70b` / `c885f91`),
//! exact rules only, extended to match ButterCream's `dx.op.binaryWithTwoOuts.i32(42, ...)`
//! `mul_hi` lowering as well as the 64-bit `trunc(lshr(mul(zext, zext), 32))` form.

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

/// Exact rule bitmask constants (`LARP_SHADER_REVERT`, strictly masked `& 0x1F`).
pub(crate) const REVERT_UDIV: u32 = 0x01;
pub(crate) const REVERT_CLAMP: u32 = 0x02;
pub(crate) const REVERT_MASK: u32 = 0x04;
pub(crate) const REVERT_WATERFALL: u32 = 0x08;
pub(crate) const REVERT_BOUND: u32 = 0x10;
pub(crate) const REVERT_ALL: u32 =
    REVERT_UDIV | REVERT_CLAMP | REVERT_MASK | REVERT_WATERFALL | REVERT_BOUND;

#[cfg(test)]
thread_local! {
    static TEST_REVERT_MASK: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// Parses `LARP_SHADER_REVERT` (or legacy `LARP_DXIL_REVERT`), strictly masking `& 0x1F`.
pub(super) fn parse_revert_mask(value: Option<&str>, legacy: Option<&str>) -> u32 {
    let raw = match value.map(str::trim).filter(|v| !v.is_empty()) {
        Some(v) => v,
        None => {
            if matches!(
                legacy.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
                Some("0" | "off" | "false" | "no")
            ) {
                return 0;
            }
            return REVERT_ALL;
        }
    };
    let lower = raw.to_ascii_lowercase();
    match lower.as_str() {
        "0" | "off" | "false" | "no" => 0,
        "1" | "on" | "all" | "true" | "yes" => REVERT_ALL,
        _ => {
            let parsed = if let Some(hex) = lower.strip_prefix("0x") {
                u32::from_str_radix(hex, 16).unwrap_or(0)
            } else {
                lower.parse::<u32>().unwrap_or(0)
            };
            // Hard block: never allow bits outside exact rules 0x1F.
            parsed & REVERT_ALL
        }
    }
}

/// Active exact rule bitmask (`LARP_SHADER_REVERT`, default `0x1F`; `0` disables).
pub(super) fn revert_mask() -> u32 {
    #[cfg(test)]
    if let Some(mask) = TEST_REVERT_MASK.get() {
        return mask & REVERT_ALL;
    }
    static MASK: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MASK.get_or_init(|| {
        parse_revert_mask(
            std::env::var("LARP_SHADER_REVERT").ok().as_deref(),
            std::env::var("LARP_DXIL_REVERT").ok().as_deref(),
        )
    })
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn with_revert_mask<R>(mask: u32, f: impl FnOnce() -> R) -> R {
    let prev = TEST_REVERT_MASK.replace(Some(mask & REVERT_ALL));
    let out = f();
    TEST_REVERT_MASK.set(prev);
    out
}

#[cfg(test)]
thread_local! {
    static TEST_REVERT_MAGIC_DIV: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `LARP_REVERT_MAGIC_DIV` (default ON; `0`/`off`/`false`/`no` disables magic-mul
/// constant `UDiv`/`URem` reverting for `shader_ab ~b` isolation).
fn revert_magic_div_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_REVERT_MAGIC_DIV.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_REVERT_MAGIC_DIV")
                .ok()
                .as_deref()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "off" | "false" | "no")
        )
    })
}

/// Exact `09-darner fe40dc72` proof for `high(a * m) >> s == a / d` across all `a in 0..=u32::MAX`.
/// With `whole = 2^(32+s)` and `d = ceil(whole / m)`, let `over = m * d - whole`.
/// For any `a = q * d + r` (`0 <= r < d`), `q * over + r * m < whole` holds whenever
/// `over * u32::MAX < whole`.
fn magic_div_exact(m: u32, s: u32) -> Option<u32> {
    if !(1..=31).contains(&s) || m < 2 || m.is_power_of_two() {
        return None;
    }
    let whole = 1u128 << (32 + s);
    let d = whole.div_ceil(u128::from(m));
    if d < 2 || d > u128::from(u32::MAX) {
        return None;
    }
    let over = u128::from(m) * d - whole;
    (over * u128::from(u32::MAX) < whole).then_some(d as u32)
}

/// Exact Granlund-Montgomery add-shift proof for
/// `(((a - high(a * m)) >> 1) + high(a * m)) >> s == a / d` across all `a in 0..=u32::MAX`
/// (covers divisors such as `d = 7` where `ceil(2^(32+s)/d)` overflows `u32`).
fn magic_add_shift_div_exact(m: u32, s: u32) -> Option<u32> {
    if !(1..=31).contains(&s) || m == 0 {
        return None;
    }
    let m_ext = (1u128 << 32) + u128::from(m);
    let whole = 1u128 << (33 + s);
    let d = whole.div_ceil(m_ext);
    if d < 2 || d > u128::from(u32::MAX) {
        return None;
    }
    let over = m_ext * d - whole;
    (over * u128::from(u32::MAX) < whole).then_some(d as u32)
}

#[cfg(test)]
thread_local! {
    /// Sites reverted on this thread: quotients, remainders, clamps, medians skipped for zero
    /// bounds on unordered-zero hosts, masks, bounds, divides skipped for non-uniform divisor,
    /// and waterfalls collapsed.
    pub(crate) static SITES: std::cell::Cell<[u32; 8]> = const { std::cell::Cell::new([0; 8]) };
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

/// A masked waterfall loop over a subset of active lanes (`Module::rv_masked_waterfall`).
struct MaskedWaterfall {
    pass: u32,
    v: V,
    todo: (u32, V),
    counter: Option<u32>,
    exit: usize,
    carried: Vec<(u32, V)>,
    taken: Vec<(u32, V)>,
}

impl Module {
    /// Runs every enabled exact reverter rule (`mask` clamped `& 0x1F`); returns whether changed.
    pub(super) fn revert_with_mask(&mut self, mask: u32) -> bool {
        let mask = mask & REVERT_ALL;
        if mask == 0 || self.blocks.is_empty() {
            return false;
        }
        let mut changed = false;
        if mask & REVERT_UDIV != 0 {
            changed |= self.revert_udiv();
        }
        if mask & REVERT_CLAMP != 0 {
            changed |= self.revert_clamp();
        }
        if mask & REVERT_MASK != 0 {
            changed |= self.revert_masks();
        }
        if mask & REVERT_WATERFALL != 0 {
            changed |= self.revert_waterfall();
        }
        if mask & REVERT_BOUND != 0 {
            changed |= self.revert_bounds();
        }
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

    /// Matches unsigned 32x32 high half in either ButterCream's native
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
    /// guard matching the console's `q = x == 0 ? 2 : x + 1`, `r = x` for dynamic divisors), plus
    /// exact magic-mul constant `UDiv`/`URem` reverting (`09-darner fe40dc72`,
    /// `LARP_REVERT_MAGIC_DIV`, default ON).
    pub(super) fn revert_udiv(&mut self) -> bool {
        let mut changed = self.revert_reciprocal_udiv();
        if revert_magic_div_enabled() && !self.blocks.is_empty() {
            changed |= self.revert_magic_udiv_and_urem();
        }
        changed
    }

    fn revert_reciprocal_udiv(&mut self) -> bool {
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

    /// Matches unsigned 32x32->64 high half with one non-constant `i32` operand and one `u32`
    /// constant multiplier `m`, without requiring `m` to exist as a separate `i32` constant.
    fn rv_umulh_magic(&self, v: V) -> Option<(V, u32)> {
        let v = self.rv_plain(v);
        let V::Inst(i) = v else { return None };
        if !self.rv_is_i32(v) {
            return None;
        }
        let pair_const = |x: V, y: V| -> Option<(V, u32)> {
            if let Some((32, m)) = self.int_k(y)
                && self.int_k(x).is_none()
            {
                return Some((self.rv_plain(x), m as u32));
            }
            if let Some((32, m)) = self.int_k(x)
                && self.int_k(y).is_none()
            {
                return Some((self.rv_plain(y), m as u32));
            }
            None
        };
        if let Op::Extract(prod, 0) = self.insts[i as usize].op
            && let Some((UMUL_HI, &[a, b])) = self.rv_dx(prod, "dx.op.binaryWithTwoOuts.i32")
            && self.rv_is_i32(a)
            && self.rv_is_i32(b)
        {
            return pair_const(a, b);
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
        let as_k32 = |x: V| -> Option<u32> {
            if let Some((64, k)) = self.int_k(x) {
                return u32::try_from(k).ok();
            }
            let V::Inst(xi) = x else { return None };
            let Op::Cast(Cast::ZExt, y) = self.insts[xi as usize].op else {
                return None;
            };
            self.int_k(y)
                .and_then(|(bits, k)| (bits == 32).then_some(k as u32))
        };
        let as_var = |x: V| -> Option<V> {
            let V::Inst(xi) = x else { return None };
            let Op::Cast(Cast::ZExt, y) = self.insts[xi as usize].op else {
                return None;
            };
            (self.rv_is_i32(y) && self.int_k(y).is_none()).then(|| self.rv_plain(y))
        };
        if let (Some(va), Some(m)) = (as_var(a), as_k32(b)) {
            Some((va, m))
        } else if let (Some(vb), Some(m)) = (as_var(b), as_k32(a)) {
            Some((vb, m))
        } else {
            None
        }
    }

    fn rv_match_magic_div(&self, i: u32) -> Option<(V, u32)> {
        if !self.rv_is_i32(V::Inst(i)) {
            return None;
        }
        let Op::Bin(Bin::LShr, inner, s_v) = self.insts[i as usize].op else {
            return None;
        };
        let Some((32, s)) = self.int_k(s_v) else {
            return None;
        };
        let s = s as u32;
        if let Some((a, m)) = self.rv_umulh_magic(inner)
            && let Some(d) = magic_div_exact(m, s)
        {
            return Some((a, d));
        }
        // Granlund-Montgomery add-shift: (((a - t) >> 1) + t) >> s where t = umulh(a, m).
        let (x, y) = self.rv_int_bin(inner, Bin::Add)?;
        for (shifted_diff, t) in [(x, y), (y, x)] {
            let (a, m) = match self.rv_umulh_magic(t) {
                Some(pair) => pair,
                None => continue,
            };
            let (diff, one) = match self.rv_int_bin(shifted_diff, Bin::LShr) {
                Some(pair) => pair,
                None => continue,
            };
            if self.int_k(one) != Some((32, 1)) {
                continue;
            }
            let (da, dt) = match self.rv_int_bin(diff, Bin::Sub) {
                Some(pair) => pair,
                None => continue,
            };
            if da == a
                && dt == self.rv_plain(t)
                && let Some(d) = magic_add_shift_div_exact(m, s)
            {
                return Some((a, d));
            }
        }
        None
    }

    fn revert_magic_udiv_and_urem(&mut self) -> bool {
        let reached = self.reached();
        let mut div_plans: Vec<(u32, V, u32)> = Vec::new();
        for (b, block) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &block.body {
                if let Some((a, d)) = self.rv_match_magic_div(i) {
                    div_plans.push((i, a, d));
                }
            }
        }
        let mut changed = !div_plans.is_empty();
        for (i, a, d) in div_plans {
            let d_val = self.i32(d);
            self.insts[i as usize].op = Op::Bin(Bin::UDiv, a, d_val);
            count(0);
        }

        // Fold `a - q * d` (and `a + q * (-d)`) -> `URem(a, d)` when `q = UDiv(a, d)` and
        // neither `q` nor `q * d` has any other reader.
        let mut uses = vec![0u32; self.insts.len()];
        for block in &self.blocks {
            for &i in block.phis.iter().chain(&block.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] = uses[u as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), _, _)) = block.term {
                uses[u as usize] = uses[u as usize].saturating_add(1);
            }
        }
        let mut rem_plans: Vec<(u32, V, V)> = Vec::new();
        for (b, block) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &block.body {
                if !self.rv_is_i32(V::Inst(i)) {
                    continue;
                }
                let match_prod = |a: V, prod_v: V, negated: bool| -> Option<(V, V)> {
                    let V::Inst(prod_id) = self.rv_plain(prod_v) else {
                        return None;
                    };
                    if prod_id == i || uses[prod_id as usize] != 1 {
                        return None;
                    }
                    let (p0, p1) = self.rv_int_bin(V::Inst(prod_id), Bin::Mul)?;
                    for (qv, kv) in [(p0, p1), (p1, p0)] {
                        let V::Inst(qid) = self.rv_plain(qv) else {
                            continue;
                        };
                        if qid == i || qid == prod_id || uses[qid as usize] != 1 {
                            continue;
                        }
                        let Some(&Op::Bin(Bin::UDiv, qa, qd)) = self.rv_op(V::Inst(qid)) else {
                            continue;
                        };
                        if self.rv_plain(qa) != self.rv_plain(a) {
                            continue;
                        }
                        let (Some((32, dk)), Some((32, fk))) = (self.int_k(qd), self.int_k(kv))
                        else {
                            continue;
                        };
                        let d32 = dk as u32;
                        let f32_k = fk as u32;
                        let ok = d32 != 0
                            && if negated {
                                f32_k.wrapping_neg() == d32
                            } else {
                                f32_k == d32
                            };
                        if ok {
                            return Some((self.rv_plain(a), qd));
                        }
                    }
                    None
                };
                let matched = match &self.insts[i as usize].op {
                    Op::Bin(Bin::Sub, a, prod) => match_prod(*a, *prod, false),
                    Op::Bin(Bin::Add, x, y) => {
                        match_prod(*x, *y, true).or_else(|| match_prod(*y, *x, true))
                    }
                    _ => None,
                };
                if let Some((a, d_val)) = matched {
                    rem_plans.push((i, a, d_val));
                }
            }
        }
        if !rem_plans.is_empty() {
            changed = true;
            for (i, a, d_val) in rem_plans {
                self.insts[i as usize].op = Op::Bin(Bin::URem, a, d_val);
                count(1);
            }
        }
        changed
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

    /// Rule 3 (`REVERT_MASK`, `0x04`): drops proven-redundant low-bit shift/and masks and
    /// `Ubfe(width, 0, x)` 24-bit multiply operand masks.
    pub(super) fn revert_masks(&mut self) -> bool {
        let mut changed = self.revert_ubfe_masks();
        changed |= self.revert_filtered_masks_and_bounds(true, false);
        changed
    }

    /// Rule 5 (`REVERT_BOUND`, `0x10`): drops proven-redundant translator `UMin(x, K)` bounds.
    pub(super) fn revert_bounds(&mut self) -> bool {
        self.revert_filtered_masks_and_bounds(false, true)
    }

    fn revert_ubfe_masks(&mut self) -> bool {
        if !self.funcs.iter().any(|f| f.name == "dx.op.tertiary.i32") || self.blocks.is_empty() {
            return false;
        }
        let reached = self.reached();
        let mut plans: Vec<(u32, V, u32, bool)> = Vec::new();
        for (b, block) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &block.body {
                let Some((52, &[width, offset, x])) = self.rv_dx(V::Inst(i), "dx.op.tertiary.i32")
                else {
                    continue;
                };
                let (Some(width @ 1..=31), Some(0)) = (self.int_value(width), self.int_value(offset))
                else {
                    continue;
                };
                let mask = (1u32 << width) - 1;
                if self.int_value(x).is_some() {
                    plans.push((i, x, mask, true));
                } else if self.rv_most(x).is_some_and(|most| most <= mask) {
                    plans.push((i, x, mask, false));
                }
            }
        }
        if plans.is_empty() {
            return false;
        }
        let zero = self.i32(0);
        for &(i, x, mask, is_const) in &plans {
            count(4);
            self.insts[i as usize].op = if is_const {
                let m = self.i32(mask);
                Op::Bin(Bin::And, x, m)
            } else {
                Op::Bin(Bin::Or, x, zero)
            };
        }
        true
    }

    fn revert_filtered_masks_and_bounds(&mut self, do_masks: bool, do_bounds: bool) -> bool {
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
                if do_masks && let Some(x) = self.rv_needless_mask(i) {
                    replace.insert(V::Inst(i), x);
                    count(4);
                } else if do_bounds && let Some(x) = self.rv_needless_bound(i) {
                    replace.insert(V::Inst(i), x);
                    count(5);
                }
            }
        }
        if replace.is_empty() {
            return false;
        }
        let resolve = |mut v: V| {
            for _ in 0..64 {
                match replace.get(&v) {
                    Some(&to) if to != v => v = to,
                    _ => break,
                }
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

    /// True if instruction `i` is repeatable with identical outputs per lane and zero
    /// memory/cross-lane/derivative side effects (safe to collapse a waterfall loop).
    fn rv_repeatable(&self, i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
            Op::Call(f, args) => {
                let Some(func) = self.funcs.get(*f as usize) else {
                    return false;
                };
                let derivative = func.name.starts_with("dx.op.unary.")
                    && !matches!(
                        args.first().and_then(|&code| self.int_value(code)),
                        Some(code) if !(83..=86).contains(&code)
                    );
                let lanes =
                    func.name.starts_with("dx.op.wave") || func.name.starts_with("dx.op.quad");
                !derivative && !lanes && matches!(effect(func), Effect::Pure | Effect::Reads)
            }
            _ => false,
        }
    }

    fn rv_lowest_lane(&self, any: V, lane: V, of: V) -> Option<Vec<u32>> {
        let word = |w: V, n: u32| -> Option<[u32; 2]> {
            let V::Inst(wi) = w else { return None };
            let Op::Extract(ballot, k) = self.insts[wi as usize].op else {
                return None;
            };
            let V::Inst(bi) = ballot else { return None };
            let over = matches!(
                self.rv_dx(ballot, "dx.op.waveActiveBallot"),
                Some((116, &[x])) if x == of
            );
            (k == n && over).then_some([wi, bi])
        };
        let some_in = |c: V| -> Option<(u32, V)> {
            let V::Inst(ci) = c else { return None };
            match self.insts[ci as usize].op {
                Op::Cmp(pred::NE, w, zero) if self.int_value(zero) == Some(0) => Some((ci, w)),
                _ => None,
            }
        };
        let lowest_in = |x: V, w: V| -> Option<u32> {
            let V::Inst(xi) = x else { return None };
            matches!(
                self.rv_dx(x, "dx.op.unaryBits.i32"),
                Some((32, &[y])) if y == w
            )
            .then_some(xi)
        };
        if let Some((any_i, lo)) = some_in(any) {
            let [word_i, ballot_i] = word(lo, 0)?;
            return Some(vec![any_i, word_i, ballot_i, lowest_in(lane, lo)?]);
        }
        let V::Inst(any_i) = any else { return None };
        let Op::Bin(Bin::Or, in_lo, in_hi) = self.insts[any_i as usize].op else {
            return None;
        };
        let ((lo_i, lo), (hi_i, hi)) = (some_in(in_lo)?, some_in(in_hi)?);
        let V::Inst(lane_i) = lane else { return None };
        let Op::Select(c, low, high) = self.insts[lane_i as usize].op else {
            return None;
        };
        let V::Inst(high_i) = high else { return None };
        let Op::Bin(Bin::Add, x, y) = self.insts[high_i as usize].op else {
            return None;
        };
        let high_of = match (self.int_value(x), self.int_value(y)) {
            (Some(32), None) => y,
            (None, Some(32)) => x,
            _ => return None,
        };
        if c != in_lo {
            return None;
        }
        let ([w0, b0], [w1, b1]) = (word(lo, 0)?, word(hi, 1)?);
        Some(vec![
            any_i,
            lo_i,
            hi_i,
            lane_i,
            high_i,
            w0,
            b0,
            w1,
            b1,
            lowest_in(low, lo)?,
            lowest_in(high_of, hi)?,
        ])
    }

    fn rv_first_lane_read(&self, p: V, of: V) -> Option<(V, Vec<u32>)> {
        let V::Inst(pi) = p else { return None };
        let Op::Select(any, at, first) = self.insts[pi as usize].op else {
            return None;
        };
        let (V::Inst(at_i), V::Inst(first_i)) = (at, first) else {
            return None;
        };
        let (117, &[read, lane]) = self.rv_dx(at, "dx.op.waveReadLaneAt.i32")? else {
            return None;
        };
        let V::Inst(lane_i) = lane else { return None };
        let Op::Select(lane_any, lane_first, _) = self.insts[lane_i as usize].op else {
            return None;
        };
        let (118, &[first_of]) = self.rv_dx(first, "dx.op.waveReadLaneFirst.i32")? else {
            return None;
        };
        if read != first_of || lane_any != any {
            return None;
        }
        let mut made_of = self.rv_lowest_lane(any, lane_first, of)?;
        made_of.extend([pi, at_i, first_i, lane_i]);
        Some((read, made_of))
    }

    fn rv_guarded_reads(
        &self,
        l: usize,
        form: Option<usize>,
        is_guard: impl Fn(V) -> bool,
    ) -> Option<(std::collections::HashSet<u32>, std::collections::HashSet<u32>, Vec<V>)> {
        let body = &self.blocks[l].body;
        let mut selects = std::collections::HashSet::new();
        let mut made_of = std::collections::HashSet::new();
        let mut read = Vec::new();
        for &i in body {
            let Op::Select(guard, _, f) = self.insts[i as usize].op else {
                continue;
            };
            if !is_guard(guard) {
                continue;
            }
            let Some((x, parts)) = self.rv_first_lane_read(f, guard) else {
                continue;
            };
            if !parts.iter().all(|part| body.contains(part))
                || form.is_some_and(|n| n != parts.len())
            {
                continue;
            }
            selects.insert(i);
            made_of.extend(parts);
            read.push(x);
        }
        if made_of.is_empty() {
            return Some((selects, made_of, read));
        }
        let mut elsewhere = false;
        for block in &self.blocks {
            if let Some(Term::CondBr(V::Inst(c), ..)) = block.term {
                elsewhere |= made_of.contains(&c);
            }
            for &i in block.phis.iter().chain(&block.body) {
                if made_of.contains(&i) {
                    continue;
                }
                if selects.contains(&i) {
                    if let Op::Select(guard, own, _) = self.insts[i as usize].op {
                        elsewhere |= [guard, own]
                            .iter()
                            .any(|x| matches!(x, V::Inst(d) if made_of.contains(d)));
                    }
                    continue;
                }
                for_each_operand(&self.insts[i as usize].op, |x| {
                    elsewhere |= matches!(x, V::Inst(d) if made_of.contains(&d));
                });
            }
        }
        (!elsewhere).then_some((selects, made_of, read))
    }

    fn rv_all_of(&self, c: V, l: usize) -> Option<Vec<V>> {
        let mut parts = Vec::new();
        let mut work = vec![c];
        while let Some(x) = work.pop() {
            if let V::Inst(i) = x
                && self.blocks[l].body.contains(&i)
                && let Op::Bin(Bin::And, a, b) = self.insts[i as usize].op
            {
                work.extend([a, b]);
                continue;
            }
            if !parts.contains(&x) {
                parts.push(x);
            }
            if parts.len() > 6 {
                return None;
            }
        }
        Some(parts)
    }

    #[allow(clippy::type_complexity)]
    fn rv_waterfall(&self, l: usize, preds: &[Vec<usize>]) -> Option<(u32, V, usize, Vec<(V, V)>, Vec<u32>)> {
        let block = &self.blocks[l];
        let Some(Term::CondBr(V::Inst(c), exit, again)) = block.term else {
            return None;
        };
        if again != l || exit == l || !block.body.contains(&c) {
            return None;
        }
        let Op::Cmp(pred::EQ, a, b) = self.insts[c as usize].op else {
            return None;
        };
        let first_lane = |r: V, v: V| -> Option<u32> {
            let V::Inst(ri) = r else { return None };
            let (118, &[of]) = self.rv_dx(r, "dx.op.waveReadLaneFirst.i32")? else {
                return None;
            };
            (of == v && block.body.contains(&ri)).then_some(ri)
        };
        let (r, v) = first_lane(a, b)
            .map(|r| (r, b))
            .or_else(|| first_lane(b, a).map(|r| (r, a)))?;
        let inside = |x: V| matches!(x, V::Inst(i) if block.body.contains(&i) || block.phis.contains(&i));
        if self.pixel || inside(v) || preds[l].len() != 2 || !preds[l].contains(&l) {
            return None;
        }
        let mut carried = Vec::new();
        for &p in &block.phis {
            let Op::Phi(incoming) = &self.insts[p as usize].op else {
                return None;
            };
            let (mut before, mut back) = (None, None);
            for &(value, from) in incoming {
                if from == l {
                    back = Some(value);
                } else {
                    before = Some(value);
                }
            }
            let (Some(before), Some(back), 2) = (before, back, incoming.len()) else {
                return None;
            };
            carried.push((V::Inst(p), before));
            if back == V::Inst(p) {
                continue;
            }
            let V::Inst(s) = back else { return None };
            match self.insts[s as usize].op {
                Op::Select(V::Inst(sc), new, old)
                    if sc == c && old == V::Inst(p) && block.body.contains(&s) =>
                {
                    carried.push((back, new));
                }
                _ => return None,
            }
        }
        let (owns, fallbacks, _) = self.rv_guarded_reads(l, None, |g| g == V::Inst(c))?;
        let repeatable = block
            .body
            .iter()
            .all(|&i| i == r || fallbacks.contains(&i) || self.rv_repeatable(i));
        (repeatable && !fallbacks.contains(&r))
            .then(|| (r, v, exit, carried, owns.into_iter().collect()))
    }

    fn rv_masked_waterfall(&self, l: usize, preds: &[Vec<usize>]) -> Option<MaskedWaterfall> {
        let block = &self.blocks[l];
        let Some(Term::CondBr(cont, again, exit)) = block.term else {
            return None;
        };
        if again != l || exit == l {
            return None;
        }
        let in_body = |x: V| matches!(x, V::Inst(i) if block.body.contains(&i));
        let phi_of = |x: V| match x {
            V::Inst(i) if block.phis.contains(&i) => Some(i),
            _ => None,
        };
        let incoming = |p: u32| -> Option<(V, V)> {
            let Op::Phi(inc) = &self.insts[p as usize].op else {
                return None;
            };
            let before = inc.iter().find(|&&(_, from)| from != l)?.0;
            let back = inc.iter().find(|&&(_, from)| from == l)?.0;
            (inc.len() == 2).then_some((before, back))
        };
        let parts = self.rv_all_of(cont, l)?;
        let mut todo = None;
        let mut served = None;
        let mut counter = None;
        for &part in &parts {
            let V::Inst(i) = part else { return None };
            if phi_of(part).is_some() {
                if todo.replace(i).is_some() {
                    return None;
                }
                continue;
            }
            if !in_body(part) {
                return None;
            }
            match self.insts[i as usize].op {
                Op::Cmp(pred::IULT, next, k) => {
                    let (Some(k), Some(phi)) =
                        (self.int_value(k), self.rv_plus_one(next).and_then(phi_of))
                    else {
                        return None;
                    };
                    let (from, back) = incoming(phi)?;
                    if (k as u32) < 256
                        || self.int_value(from) != Some(0)
                        || back != next
                        || counter.replace(phi).is_some()
                    {
                        return None;
                    }
                }
                _ => {
                    if served.replace(part).is_some() {
                        return None;
                    }
                }
            }
        }
        let (todo, not_served) = (todo?, served?);
        let is_true = |x: V| self.int_value(x).is_some_and(|k| k & 1 != 0);
        let not_of = |x: V| -> Option<V> {
            let V::Inst(i) = x else { return None };
            match self.insts[i as usize].op {
                Op::Bin(Bin::Xor, a, b) if is_true(b) => Some(a),
                Op::Bin(Bin::Xor, a, b) if is_true(a) => Some(b),
                _ => None,
            }
        };
        let V::Inst(ns) = not_served else { return None };
        let served = match self.insts[ns as usize].op {
            Op::Select(c, t, f) if is_true(f) && not_of(t) == Some(V::Inst(todo)) => c,
            _ => not_of(not_served)?,
        };
        let V::Inst(served_i) = served else { return None };
        let Op::Cmp(pred::EQ, a, b) = self.insts[served_i as usize].op else {
            return None;
        };
        let pass_of = |p: V, v: V| -> Option<u32> {
            let V::Inst(pi) = p else { return None };
            let (x, _) = self.rv_first_lane_read(p, V::Inst(todo))?;
            (x == v && in_body(p)).then_some(pi)
        };
        let (pass, v) = pass_of(a, b)
            .map(|p| (p, b))
            .or_else(|| pass_of(b, a).map(|p| (p, a)))?;
        let inside = |x: V| in_body(x) || phi_of(x).is_some();
        let (held, todo_back) = incoming(todo)?;
        if self.pixel || inside(v) || inside(held) || preds[l].len() != 2 || !preds[l].contains(&l)
        {
            return None;
        }
        let both = |x: V, p: V, q: V| {
            self.rv_all_of(x, l)
                .is_some_and(|ps| ps.len() == 2 && ps.contains(&p) && ps.contains(&q))
        };
        if todo_back != not_served && !both(todo_back, V::Inst(todo), not_served) {
            return None;
        }
        let mut carried = Vec::new();
        let mut taken = Vec::new();
        for &p in &block.phis {
            if p == todo || Some(p) == counter {
                continue;
            }
            let (before, back) = incoming(p)?;
            carried.push((p, before));
            if back == V::Inst(p) {
                continue;
            }
            let V::Inst(s) = back else { return None };
            match self.insts[s as usize].op {
                Op::Select(take, _, old)
                    if old == V::Inst(p)
                        && in_body(back)
                        && both(take, served, V::Inst(todo)) =>
                {
                    taken.push((s, before));
                }
                _ => return None,
            }
        }
        let form = self
            .rv_first_lane_read(V::Inst(pass), V::Inst(todo))
            .map(|(_, ps)| ps.len());
        let (owns, fallbacks, reads) =
            self.rv_guarded_reads(l, form, |g| both(g, served, V::Inst(todo)))?;
        if fallbacks.contains(&pass) {
            return None;
        }
        let mut steering: std::collections::HashSet<u32> =
            [todo].into_iter().chain(counter).collect();
        let mut from_pass: std::collections::HashSet<u32> = std::collections::HashSet::new();
        for &i in &block.body {
            let op = &self.insts[i as usize].op;
            if i == pass {
                from_pass.insert(i);
                continue;
            }
            if fallbacks.contains(&i) {
                continue;
            }
            if owns.contains(&i) {
                let Op::Select(_, own, _) = *op else { return None };
                if matches!(own, V::Inst(n) if steering.contains(&n)) {
                    return None;
                }
                continue;
            }
            if taken.iter().any(|&(s, _)| s == i) {
                let Op::Select(_, new, _) = *op else { return None };
                if matches!(new, V::Inst(n) if steering.contains(&n)) {
                    return None;
                }
                continue;
            }
            let lanes = matches!(
                op,
                Op::Call(f, _) if self.funcs.get(*f as usize).is_some_and(|f| {
                    matches!(
                        f.name.as_str(),
                        "dx.op.waveActiveBallot"
                            | "dx.op.waveReadLaneAt.i32"
                            | "dx.op.waveReadLaneFirst.i32"
                    )
                })
            );
            let (mut steers, mut passes) = (lanes, false);
            for_each_operand(op, |x| {
                if let V::Inst(d) = x {
                    steers |= steering.contains(&d);
                    passes |= from_pass.contains(&d);
                }
            });
            if !lanes && !self.rv_repeatable(i) {
                return None;
            }
            if steers {
                steering.insert(i);
            } else if passes {
                from_pass.insert(i);
            }
        }
        if reads
            .iter()
            .any(|&x| matches!(x, V::Inst(d) if steering.contains(&d)))
        {
            return None;
        }
        let stays: std::collections::HashSet<u32> =
            steering.iter().copied().filter(|&i| i != todo).collect();
        for (b, other) in self.blocks.iter().enumerate() {
            if b == l {
                continue;
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = other.term
                && stays.contains(&c)
            {
                return None;
            }
            for &i in other.phis.iter().chain(&other.body) {
                let mut leaks = false;
                for_each_operand(&self.insts[i as usize].op, |x| {
                    leaks |= matches!(x, V::Inst(d) if stays.contains(&d));
                });
                if leaks {
                    return None;
                }
            }
        }
        Some(MaskedWaterfall {
            pass,
            v,
            todo: (todo, held),
            counter,
            exit,
            carried,
            taken,
        })
    }

    /// Rule 4 (`REVERT_WATERFALL`, `0x08`): collapses repeatable single-block
    /// full-wave and masked `WaveReadLaneFirst` waterfall loops into one pass
    /// per lane, marking any `createHandleFromHeap` inside as `nonUniformIndex = true`.
    pub(super) fn revert_waterfall(&mut self) -> bool {
        if !self
            .funcs
            .iter()
            .any(|f| f.name == "dx.op.waveReadLaneFirst.i32")
            || self.blocks.is_empty()
        {
            return false;
        }
        let reached = self.reached();
        let preds = self.dominator_tree().preds;
        let mut plans = Vec::new();
        let mut masked = Vec::new();
        for l in 0..self.blocks.len() {
            if !reached[l] {
                continue;
            }
            if let Some(plan) = self.rv_waterfall(l, &preds) {
                plans.push((l, plan));
            } else if let Some(plan) = self.rv_masked_waterfall(l, &preds) {
                masked.push((l, plan));
            }
        }
        if plans.is_empty() && masked.is_empty() {
            return false;
        }
        let zero = self.i32(0);
        let differs = self.bool(true);
        let mut replace: FxHashMap<V, V> = FxHashMap::default();
        for (l, plan) in masked {
            let ty = self.insts[plan.pass as usize].ty;
            let op = self.insts[plan.pass as usize].op.clone();
            let mut at = self.blocks[l]
                .body
                .iter()
                .position(|&i| i == plan.pass)
                .expect("waterfall pass instruction present");
            let first_pass = self.rv_insert(l, &mut at, ty, op);
            self.insts[plan.pass as usize].op = Op::Select(plan.todo.1, plan.v, first_pass);
            for &(s, before) in &plan.taken {
                let Op::Select(_, new, _) = self.insts[s as usize].op else {
                    unreachable!("carried select");
                };
                self.insts[s as usize].op = Op::Select(plan.todo.1, new, before);
            }
            self.blocks[l].phis.clear();
            self.blocks[l].term = Some(Term::Br(plan.exit));
            replace.extend(plan.carried.iter().map(|&(p, before)| (V::Inst(p), before)));
            replace.insert(V::Inst(plan.todo.0), plan.todo.1);
            if let Some(counter) = plan.counter {
                replace.insert(V::Inst(counter), zero);
            }
            self.rv_mark_heap_nonuniform(l, differs);
            count(7);
        }
        for (l, (r, v, exit, carried, owns)) in plans {
            for own in owns {
                if let Op::Select(guard, value, _) = self.insts[own as usize].op {
                    self.insts[own as usize].op = Op::Select(guard, value, value);
                }
            }
            self.insts[r as usize].op = Op::Bin(Bin::Or, v, zero);
            self.blocks[l].phis.clear();
            self.blocks[l].term = Some(Term::Br(exit));
            replace.extend(carried);
            self.rv_mark_heap_nonuniform(l, differs);
            count(7);
        }
        let resolve = |mut v: V| {
            for _ in 0..64 {
                match replace.get(&v) {
                    Some(&to) if to != v => v = to,
                    _ => break,
                }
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

    fn rv_mark_heap_nonuniform(&mut self, l: usize, differs: V) {
        for at in 0..self.blocks[l].body.len() {
            let i = self.blocks[l].body[at] as usize;
            let heap = matches!(
                &self.insts[i].op,
                Op::Call(f, args)
                    if args.len() == 4
                        && self
                            .funcs
                            .get(*f as usize)
                            .is_some_and(|f| f.name == "dx.op.createHandleFromHeap")
            );
            if heap
                && let Op::Call(_, args) = &mut self.insts[i].op
            {
                args[3] = differs;
            }
        }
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
    fn reverts_magic_mul_udiv_and_urem_with_exact_edge_divisors() {
        // Verify exact mathematical validity across boundary inputs for 3, 5, 7, 10, 255, u32::MAX.
        let samples = [
            0u32,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            254,
            255,
            256,
            65_535,
            1_000_000,
            u32::MAX / 2,
            u32::MAX / 2 + 1,
            u32::MAX - 256,
            u32::MAX - 7,
            u32::MAX - 2,
            u32::MAX - 1,
            u32::MAX,
        ];
        for (m, s, want_d) in [
            (0xAAAA_AAABu32, 1u32, 3u32),
            (0xCCCC_CCCD, 2, 5),
            (0xCCCC_CCCD, 3, 10),
            (0x8080_8081, 7, 255),
            (0x8000_0001, 31, u32::MAX),
        ] {
            assert_eq!(magic_div_exact(m, s), Some(want_d));
            for &a in &samples {
                let hi = ((u64::from(a) * u64::from(m)) >> 32) as u32;
                assert_eq!(hi >> s, a / want_d, "d={want_d} a={a}");
            }
        }
        // `d = 7` via Granlund-Montgomery add-shift (`M = 0x2492_4925`, `s = 2`).
        assert_eq!(magic_add_shift_div_exact(0x2492_4925, 2), Some(7));
        for &a in &samples {
            let t = ((u64::from(a) * 0x2492_4925u64) >> 32) as u32;
            let q = (((a.wrapping_sub(t)) >> 1).wrapping_add(t)) >> 2;
            assert_eq!(q, a / 7, "d=7 a={a}");
        }
        // Reject invalid multiplier for `d = 7` direct form (overflows for large `a`).
        assert_eq!(magic_div_exact(0x9249_2493, 2), None);

        // Verify IR rewrites for both `two_outs` and 64-bit `mul` forms, plus `a - q * d -> URem`.
        for two_outs in [true, false] {
            let mut k = kit();
            let zero = k.m.i32(0);
            let x = k.m.call(k.b, k.reads, vec![zero, zero]);
            let m3 = k.m.i32(0xAAAA_AAAB);
            let hi3 = build_umulh(&mut k, x, m3, two_outs);
            let c1 = k.m.i32(1);
            let q3 = k.m.bin(k.b, Bin::LShr, hi3, c1);
            let d3 = k.m.i32(3);
            let prod3 = k.m.bin(k.b, Bin::Mul, q3, d3);
            let r3 = k.m.bin(k.b, Bin::Sub, x, prod3);
            // Also `d = 7` add-shift in the same block.
            let m7 = k.m.i32(0x2492_4925);
            let t7 = build_umulh(&mut k, x, m7, two_outs);
            let diff7 = k.m.bin(k.b, Bin::Sub, x, t7);
            let half7 = k.m.bin(k.b, Bin::LShr, diff7, c1);
            let sum7 = k.m.bin(k.b, Bin::Add, half7, t7);
            let c2 = k.m.i32(2);
            let q7 = k.m.bin(k.b, Bin::LShr, sum7, c2);
            k.m.call(k.b, k.writes, vec![r3, q7]);
            k.m.terminate(k.b, Term::Ret);
            let prev = TEST_REVERT_MAGIC_DIV.replace(Some(true));
            let changed = k.m.revert_udiv();
            TEST_REVERT_MAGIC_DIV.set(prev);
            assert!(changed, "two_outs={two_outs}");
            let has_urem3 = k.m.blocks[k.b].body.iter().any(|&id| {
                matches!(k.m.insts[id as usize].op, Op::Bin(Bin::URem, a, d) if a == x && k.m.int_k(d) == Some((32, 3)))
            });
            let has_udiv7 = k.m.blocks[k.b].body.iter().any(|&id| {
                matches!(k.m.insts[id as usize].op, Op::Bin(Bin::UDiv, a, d) if a == x && k.m.int_k(d) == Some((32, 7)))
            });
            assert!(has_urem3 && has_udiv7, "two_outs={two_outs}");
            k.m.verify().expect("valid SSA after magic udiv/urem");
        }

        // Kill-switch `LARP_REVERT_MAGIC_DIV=0` leaves magic-mul intact.
        let mut k = kit();
        let zero = k.m.i32(0);
        let x = k.m.call(k.b, k.reads, vec![zero, zero]);
        let m5 = k.m.i32(0xCCCC_CCCD);
        let hi5 = build_umulh(&mut k, x, m5, true);
        let c2 = k.m.i32(2);
        let q5 = k.m.bin(k.b, Bin::LShr, hi5, c2);
        k.m.call(k.b, k.writes, vec![zero, q5]);
        k.m.terminate(k.b, Term::Ret);
        let prev = TEST_REVERT_MAGIC_DIV.replace(Some(false));
        let changed = k.m.revert_udiv();
        TEST_REVERT_MAGIC_DIV.set(prev);
        assert!(!changed);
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
        assert!(k.m.revert_with_mask(REVERT_MASK | REVERT_BOUND));
        let wr_id = k.m.blocks[k.b].body.last().copied().unwrap();
        let Op::Call(_, args) = &k.m.insts[wr_id as usize].op else {
            panic!()
        };
        assert_eq!(args[0], lane);
        assert_eq!(args[1], a31);
        k.m.verify().expect("valid SSA after revert_masks_and_bounds");
    }

    #[test]
    fn shader_revert_env_masks_strictly_to_0x1f() {
        assert_eq!(parse_revert_mask(None, None), REVERT_ALL);
        assert_eq!(parse_revert_mask(None, Some("0")), 0);
        assert_eq!(parse_revert_mask(Some("0"), None), 0);
        assert_eq!(parse_revert_mask(Some("0x5800001f"), None), REVERT_ALL);
        assert_eq!(parse_revert_mask(Some("0xffffffff"), None), REVERT_ALL);
        assert_eq!(parse_revert_mask(Some("0x08"), None), REVERT_WATERFALL);
        assert_eq!(parse_revert_mask(Some("pc"), None), 0);
    }

    #[test]
    fn reverts_ubfe_24bit_mask_and_full_wave_waterfall_loop() {
        let mut k = kit();
        let entry = k.b;
        let wf = k.m.new_block();
        let exit = k.m.new_block();
        let zero = k.m.i32(0);
        let lane = dx_call(&mut k.m, entry, "dx.op.waveGetLaneIndex.i32", k.i32t, 111, &[]);
        let k24 = k.m.i32(24);
        let ubfe = dx_call(&mut k.m, entry, "dx.op.tertiary.i32", k.i32t, 52, &[k24, zero, lane]);
        k.m.terminate(entry, Term::Br(wf));

        let acc = k.m.phi(wf, k.i32t);
        let rlf = dx_call(&mut k.m, wf, "dx.op.waveReadLaneFirst.i32", k.i32t, 118, &[ubfe]);
        let hit = k.m.cmp(wf, pred::EQ, rlf, ubfe);
        let c5 = k.m.i32(5);
        let payload = k.m.bin(wf, Bin::Add, rlf, c5);
        let next_acc = k.m.select(wf, hit, payload, acc);
        k.m.set_phi(acc, vec![(zero, entry), (next_acc, wf)]);
        k.m.terminate(wf, Term::CondBr(hit, exit, wf));

        k.m.call(exit, k.writes, vec![next_acc, zero]);
        k.m.terminate(exit, Term::Ret);

        assert!(k.m.revert_with_mask(REVERT_MASK));
        assert!(k.m.revert_with_mask(REVERT_WATERFALL));
        assert!(matches!(k.m.blocks[wf].term, Some(Term::Br(t)) if t == exit));
        assert!(k.m.blocks[wf].phis.is_empty());
        k.m.verify().expect("valid SSA after mask+waterfall revert");
    }
}
