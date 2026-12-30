//! [`FPCLASS`](super::FPCLASS): the float classes and finite intervals of
//! values, sign-of-zero observability, and the guards of the lowering's float
//! rules they show need less.
//!
//! Ported from `funkyraptorzz/funk-larp` (`81dbdb2`, `07b81e2`, `9d316bd`, GPL-3.0-or-later).

use super::super::{
    Attr, Bin, Cast, Const, Module, Op, Term, Ty, TypeDef, V, for_each_operand, pred,
};
use super::{map_operands, resolve};

/// [`FPCLASS`]: the classes a 32-bit float can be in, one bit each, the
/// positive class of each pair on the even bit and its negative one above
/// it. A denormal is its own class: whether the host flushes it (to the
/// zero of its sign) is the driver's choice, per instruction as far as the
/// title can tell, so every transfer below gives the classes of both.
pub(super) mod fpc {
    pub const PZERO: u16 = 1 << 0;
    pub const NZERO: u16 = 1 << 1;
    pub const PDEN: u16 = 1 << 2;
    pub const NDEN: u16 = 1 << 3;
    pub const PNORM: u16 = 1 << 4;
    pub const NNORM: u16 = 1 << 5;
    pub const PINF: u16 = 1 << 6;
    pub const NINF: u16 = 1 << 7;
    pub const PNAN: u16 = 1 << 8;
    pub const NNAN: u16 = 1 << 9;
    /// Every float.
    pub const ALL: u16 = 0x3ff;
    pub const ZERO: u16 = PZERO | NZERO;
    pub const DEN: u16 = PDEN | NDEN;
    pub const NAN: u16 = PNAN | NNAN;
    pub const INF: u16 = PINF | NINF;
    /// The positive class of each pair.
    pub const POS: u16 = 0x155;
    /// Zeros, denormals and normals.
    pub const FINITE: u16 = ZERO | DEN | PNORM | NNORM;
    /// Finite values without denormals: zeros and normals.
    pub const PLAIN_FINITE: u16 = ZERO | PNORM | NNORM;
    /// Finite non-zero normals.
    pub const FINITE_NONZERO: u16 = PNORM | NNORM;
    /// Values that can never be denormal.
    pub const NO_DEN: u16 = ALL & !DEN;
    /// Never `== 0.0`, whether the compare flushes denormals or not.
    pub const NONZERO: u16 = PNORM | NNORM | INF | NAN;
    /// A legacy-multiply operand whose plain product is the legacy one
    /// with any other such operand: +0, or a positive normal.
    pub const PLAIN_POS: u16 = PZERO | PNORM;
}

/// [`FPCLASS`]: a float's possible classes together with a conservative finite
/// interval `[lo, hi]` when `class & (INF | NAN) == 0`. When `INF` or `NAN`
/// is possible, `lo = -inf` and `hi = +inf`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct FpInfo {
    pub class: u16,
    pub lo: f32,
    pub hi: f32,
}

impl FpInfo {
    pub const ALL: Self = Self {
        class: fpc::ALL,
        lo: f32::NEG_INFINITY,
        hi: f32::INFINITY,
    };

    fn from_class(class: u16) -> Self {
        if class & (fpc::INF | fpc::NAN) != 0 || class == 0 {
            return Self {
                class,
                lo: f32::NEG_INFINITY,
                hi: f32::INFINITY,
            };
        }
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for bit in 0..6 {
            if class & (1 << bit) != 0 {
                let (b_lo, b_hi) = fp_class_bounds(bit);
                lo = lo.min(b_lo);
                hi = hi.max(b_hi);
            }
        }
        Self { class, lo, hi }
    }

    fn from_bits(bits: u32) -> Self {
        let class = fp_class_of_bits(bits);
        if class & (fpc::INF | fpc::NAN) == 0 {
            let x = f32::from_bits(bits);
            Self { class, lo: x, hi: x }
        } else {
            Self {
                class,
                lo: f32::NEG_INFINITY,
                hi: f32::INFINITY,
            }
        }
    }

    fn with_bounds(class: u16, lo: f32, hi: f32) -> Self {
        if class & (fpc::INF | fpc::NAN) == 0 && lo.is_finite() && hi.is_finite() && lo <= hi {
            Self { class, lo, hi }
        } else {
            Self::from_class(class)
        }
    }

    fn is_finite(self) -> bool {
        self.class & (fpc::INF | fpc::NAN) == 0 && self.lo.is_finite() && self.hi.is_finite()
    }

    fn union(self, other: Self) -> Self {
        let class = self.class | other.class;
        if self.is_finite() && other.is_finite() {
            Self {
                class,
                lo: self.lo.min(other.lo),
                hi: self.hi.max(other.hi),
            }
        } else {
            Self::from_class(class)
        }
    }

    fn negate(self) -> Self {
        let class = fp_flush(fp_negate(fp_flush(self.class)));
        if self.is_finite() {
            Self {
                class,
                lo: -self.hi,
                hi: -self.lo,
            }
        } else {
            Self::from_class(class)
        }
    }

    fn abs(self) -> Self {
        let class = fp_abs(self.class);
        if self.is_finite() {
            let (lo, hi) = if self.lo >= 0.0 {
                (self.lo, self.hi)
            } else if self.hi <= 0.0 {
                (-self.hi, -self.lo)
            } else {
                (0.0, (-self.lo).max(self.hi))
            };
            Self { class, lo, hi }
        } else {
            Self::from_class(class)
        }
    }
}

/// Round an `f64` conservatively downwards to `f32` (never larger than `x`).
fn f64_to_f32_down(x: f64) -> f32 {
    if x < -(f32::MAX as f64) {
        return f32::NEG_INFINITY;
    }
    if x > f32::MAX as f64 {
        return f32::MAX;
    }
    let y = x as f32;
    if (y as f64) > x {
        y.next_down()
    } else {
        y
    }
}

/// Round an `f64` conservatively upwards to `f32` (never smaller than `x`).
fn f64_to_f32_up(x: f64) -> f32 {
    if x > f32::MAX as f64 {
        return f32::INFINITY;
    }
    if x < -(f32::MAX as f64) {
        return -f32::MAX;
    }
    let y = x as f32;
    if (y as f64) < x {
        y.next_up()
    } else {
        y
    }
}

/// Classify a finite-interval result `[lo, hi]` computed in `f64`, given
/// whether positive/negative zeros or denormals can occur if the interval
/// spans them.
fn interval_to_info(
    lo: f64,
    hi: f64,
    may_pzero: bool,
    may_nzero: bool,
    may_pden: bool,
    may_nden: bool,
) -> FpInfo {
    let f_lo = f64_to_f32_down(lo);
    let f_hi = f64_to_f32_up(hi);
    let mut c = 0u16;
    if f_lo == f32::NEG_INFINITY {
        c |= fpc::NINF;
    }
    if f_hi == f32::INFINITY {
        c |= fpc::PINF;
    }
    if f_hi >= f32::MIN_POSITIVE {
        c |= fpc::PNORM;
    }
    if f_lo <= -f32::MIN_POSITIVE {
        c |= fpc::NNORM;
    }
    if f_lo <= 0.0 && f_hi >= 0.0 {
        if may_pzero {
            c |= fpc::PZERO;
        }
        if may_nzero {
            c |= fpc::NZERO;
        }
    }
    if f_lo < f32::MIN_POSITIVE && f_hi > 0.0 && may_pden {
        c |= fpc::PDEN | fpc::PZERO;
    }
    if f_hi > -f32::MIN_POSITIVE && f_lo < 0.0 && may_nden {
        c |= fpc::NDEN | fpc::NZERO;
    }
    if c == 0 {
        c = fpc::PZERO;
    }
    FpInfo::with_bounds(fp_flush(c), f_lo, f_hi)
}

/// [`FPCLASS`]: the class of the float with bits `bits`.
pub(super) fn fp_class_of_bits(bits: u32) -> u16 {
    let (exp, man) = ((bits >> 23) & 0xff, bits & 0x7f_ffff);
    let pos = match (exp, man) {
        (0, 0) => fpc::PZERO,
        (0, _) => fpc::PDEN,
        (0xff, 0) => fpc::PINF,
        (0xff, _) => fpc::PNAN,
        _ => fpc::PNORM,
    };
    if bits >> 31 != 0 { pos << 1 } else { pos }
}

/// [`FPCLASS`]: each class with its sign flipped.
pub(super) fn fp_negate(c: u16) -> u16 {
    ((c & fpc::POS) << 1) | ((c & !fpc::POS & fpc::ALL) >> 1)
}

/// [`FPCLASS`]: each class with its sign cleared.
pub(super) fn fp_abs(c: u16) -> u16 {
    (c & fpc::POS) | ((c & !fpc::POS & fpc::ALL) >> 1)
}

/// [`FPCLASS`]: each class with its sign set.
pub(super) fn fp_neg_sign(c: u16) -> u16 {
    (c & !fpc::POS & fpc::ALL) | ((c & fpc::POS) << 1)
}

/// [`FPCLASS`]: `c`, and the zero of its sign for each denormal (the host
/// may flush an operand or a result of arithmetic).
pub(super) fn fp_flush(c: u16) -> u16 {
    c | (c & (fpc::PDEN | fpc::NDEN)) >> 2
}

/// [`FPCLASS`]: the least and greatest value of each non-NaN class, by
/// bit index (the zeros compare equal).
fn fp_class_bounds(bit: u32) -> (f32, f32) {
    let den_hi = f32::from_bits(0x007f_ffff);
    let den_lo = f32::from_bits(1);
    match 1u16 << bit {
        fpc::PZERO => (0.0, 0.0),
        fpc::NZERO => (-0.0, -0.0),
        fpc::PDEN => (den_lo, den_hi),
        fpc::NDEN => (-den_hi, -den_lo),
        fpc::PNORM => (f32::MIN_POSITIVE, f32::MAX),
        fpc::NNORM => (-f32::MAX, -f32::MIN_POSITIVE),
        fpc::PINF => (f32::INFINITY, f32::INFINITY),
        _ => (f32::NEG_INFINITY, f32::NEG_INFINITY),
    }
}

/// [`FPCLASS`]: the classes of `dx.op.unary.f32` `opcode` of a value in
/// `x` (every class for an operation not modelled).
pub(super) fn fp_unary_class(opcode: u64, x: u16) -> u16 {
    let x = fp_flush(x);
    let has = |m: u16| x & m != 0;
    let nan_if = |m: u16| if has(m) { fpc::NAN } else { 0 };
    let r = match opcode {
        // FAbs.
        6 => fp_abs(x),
        // Saturate: [0, 1], a NaN gives 0.
        7 => {
            let mut r = 0;
            if has(fpc::PZERO) {
                r |= fpc::PZERO;
            }
            if has(fpc::PDEN) {
                r |= fpc::PDEN | fpc::PZERO;
            }
            if has(fpc::PNORM | fpc::PINF) {
                r |= fpc::PNORM;
            }
            if has(fpc::NZERO | fpc::NDEN | fpc::NNORM | fpc::NINF | fpc::NAN) {
                r |= fpc::ZERO;
            }
            r
        }
        // Cos, Sin: in [-1, 1]; NaN of an infinity or a NaN.
        12 | 13 => fpc::FINITE | nan_if(fpc::INF | fpc::NAN),
        // Exp (2^x): never negative; NaN of a NaN only.
        21 => {
            let r = if has(!fpc::NAN & fpc::ALL) {
                fpc::PZERO | fpc::PDEN | fpc::PNORM | fpc::PINF
            } else {
                0
            };
            r | nan_if(fpc::NAN)
        }
        // Frc: in [0, 1].
        22 => fpc::ZERO | fpc::PDEN | fpc::PNORM | nan_if(fpc::INF | fpc::NAN),
        // Log (log2): NaN of negative non-zero or NaN; -Inf of zero; +Inf of +Inf.
        23 => {
            let mut r = 0;
            if has(fpc::ZERO | fpc::DEN) {
                r |= fpc::NINF;
            }
            if has(fpc::PDEN | fpc::PNORM) {
                r |= fpc::FINITE;
            }
            if has(fpc::PINF) {
                r |= fpc::PINF;
            }
            r | nan_if(fpc::NDEN | fpc::NNORM | fpc::NINF | fpc::NAN)
        }
        // Sqrt.
        24 => {
            let mut r = x & (fpc::ZERO | fpc::PNORM | fpc::PINF);
            if has(fpc::PDEN) {
                r |= fpc::PNORM;
            }
            r | nan_if(fpc::NDEN | fpc::NNORM | fpc::NINF | fpc::NAN)
        }
        // Rsqrt (1/sqrt(x)): 1/sqrt(f32::MAX) ~= 5.4e-20 (PNORM); never denormal.
        // Only +Inf gives +0.0.
        25 => {
            let mut r = 0;
            if has(fpc::PZERO | fpc::PDEN) {
                r |= fpc::PINF;
            }
            if has(fpc::NZERO | fpc::NDEN) {
                r |= fpc::NINF | fpc::NAN;
            }
            if has(fpc::PDEN | fpc::PNORM) {
                r |= fpc::PNORM;
            }
            if has(fpc::PINF) {
                r |= fpc::PZERO;
            }
            r | nan_if(fpc::NDEN | fpc::NNORM | fpc::NINF | fpc::NAN)
        }
        // Round_ne (26), Floor/Round_ni (27), Ceil/Round_pi (28), Trunc/Round_z (29):
        // integer results, NEVER denormal.
        26 | 27 | 28 | 29 => {
            let mut r = x & (fpc::ZERO | fpc::PNORM | fpc::NNORM | fpc::INF | fpc::NAN);
            if has(fpc::PDEN) {
                r |= fpc::PZERO | if opcode == 28 { fpc::PNORM } else { 0 };
            }
            if has(fpc::NDEN) {
                r |= fpc::NZERO | if opcode == 27 { fpc::NNORM } else { 0 };
            }
            if has(fpc::PNORM) && opcode != 28 {
                r |= fpc::PZERO;
            }
            if has(fpc::NNORM) && opcode != 27 {
                r |= fpc::NZERO;
            }
            // Floor of (-1, 0) -> -1 (NNORM); Ceil of (0, 1) -> +1 (PNORM).
            if has(fpc::PZERO) && opcode == 28 {
                r |= fpc::PZERO;
            }
            r
        }
        _ => fpc::ALL,
    };
    fp_flush(r)
}

/// [`FPCLASS`]: `FpInfo` for `dx.op.unary.f32`.
fn fp_unary_info(opcode: u64, x: FpInfo) -> FpInfo {
    let class = fp_unary_class(opcode, x.class);
    match opcode {
        6 => x.abs(),
        7 => FpInfo::with_bounds(class, 0.0, 1.0),
        12 | 13 => {
            if x.is_finite() {
                FpInfo::with_bounds(class, -1.0, 1.0)
            } else {
                FpInfo::from_class(class)
            }
        }
        21 => {
            if x.is_finite() {
                let lo = 2.0f64.powf(f64::from(x.lo));
                let hi = 2.0f64.powf(f64::from(x.hi));
                interval_to_info(lo, hi, true, false, true, false)
            } else {
                FpInfo::from_class(class)
            }
        }
        22 => {
            if x.is_finite() {
                FpInfo::with_bounds(class, 0.0, 1.0)
            } else {
                FpInfo::from_class(class)
            }
        }
        23 => {
            if x.is_finite() && x.class == fpc::PNORM && x.lo >= f32::MIN_POSITIVE {
                let lo = f64::from(x.lo).log2();
                let hi = f64::from(x.hi).log2();
                interval_to_info(lo, hi, true, true, true, true)
            } else {
                FpInfo::from_class(class)
            }
        }
        24 => {
            if x.is_finite() && (x.class & (fpc::NDEN | fpc::NNORM)) == 0 {
                let lo = f64::from(x.lo.max(0.0)).sqrt();
                let hi = f64::from(x.hi.max(0.0)).sqrt();
                let mut info = interval_to_info(lo, hi, true, x.class & fpc::NZERO != 0, false, false);
                info.class &= class;
                info
            } else {
                FpInfo::from_class(class)
            }
        }
        25 => {
            if x.is_finite() && x.class == fpc::PNORM && x.lo >= f32::MIN_POSITIVE {
                let lo = 1.0f64 / f64::from(x.hi).sqrt();
                let hi = 1.0f64 / f64::from(x.lo).sqrt();
                interval_to_info(lo, hi, false, false, false, false)
            } else {
                FpInfo::from_class(class)
            }
        }
        26 | 27 | 28 | 29 => {
            if x.is_finite() {
                let (lo, hi) = match opcode {
                    26 => (x.lo.round_ties_even(), x.hi.round_ties_even()),
                    27 => (x.lo.floor(), x.hi.floor()),
                    28 => (x.lo.ceil(), x.hi.ceil()),
                    _ => (x.lo.trunc(), x.hi.trunc()),
                };
                let mut info = interval_to_info(
                    f64::from(lo),
                    f64::from(hi),
                    class & fpc::PZERO != 0,
                    class & fpc::NZERO != 0,
                    false,
                    false,
                );
                info.class &= class;
                info
            } else {
                FpInfo::from_class(class)
            }
        }
        _ => FpInfo::from_class(class),
    }
}

/// [`FPCLASS`]: the classes of `dx.op.binary.f32` FMax (`max`) or FMin
/// of values in `a` and `b`, where `k` is `b`'s value if it is a constant.
/// Either operand is the result where the other is NaN (as D3D's).
pub(super) fn fp_max_min_class(max: bool, a: u16, b: u16, k: Option<f32>) -> u16 {
    let (a, b) = (fp_flush(a), fp_flush(b));
    let r = match k {
        Some(k) if !k.is_nan() => {
            // A denormal bound may be flushed: either value bounds.
            let kf = f32::from_bits(k.to_bits() & 0x8000_0000);
            let (k_lo, k_hi) = if k.is_subnormal() {
                (k.min(kf), k.max(kf))
            } else {
                (k, k)
            };
            let mut r = fp_flush(fp_class_of_bits(k.to_bits()));
            for bit in 0..8 {
                if a & 1 << bit == 0 {
                    continue;
                }
                let (lo, hi) = fp_class_bounds(bit);
                if (max && hi >= k_lo) || (!max && lo <= k_hi) {
                    r |= 1 << bit;
                }
            }
            r
        }
        _ => {
            let nan = if a & fpc::NAN != 0 && b & fpc::NAN != 0 {
                fpc::NAN
            } else {
                0
            };
            ((a | b) & !fpc::NAN) | nan
        }
    };
    fp_flush(r)
}

fn fp_max_min_info(max: bool, a: FpInfo, b: FpInfo, k: Option<f32>) -> FpInfo {
    let class = fp_max_min_class(max, a.class, b.class, k);
    if class & (fpc::INF | fpc::NAN) == 0 {
        if let Some(k) = k {
            if k.is_finite() {
                let (lo, hi) = if a.is_finite() {
                    if max {
                        (a.lo.max(k), a.hi.max(k))
                    } else {
                        (a.lo.min(k), a.hi.min(k))
                    }
                } else if max {
                    (k, f32::MAX)
                } else {
                    (-f32::MAX, k)
                };
                return FpInfo::with_bounds(class, lo, hi);
            }
        }
        if a.is_finite() && b.is_finite() {
            let (lo, hi) = if max {
                (a.lo.max(b.lo), a.hi.max(b.hi))
            } else {
                (a.lo.min(b.lo), a.hi.min(b.hi))
            };
            return FpInfo::with_bounds(class, lo, hi);
        }
    }
    FpInfo::from_class(class)
}

fn fp_add_info(a: FpInfo, b: FpInfo) -> FpInfo {
    let (ca, cb) = (fp_flush(a.class), fp_flush(b.class));
    if a.is_finite() && b.is_finite() {
        let lo = f64::from(a.lo) + f64::from(b.lo);
        let hi = f64::from(a.hi) + f64::from(b.hi);
        let both_neg_zero =
            (ca & (fpc::NZERO | fpc::NDEN)) != 0 && (cb & (fpc::NZERO | fpc::NDEN)) != 0;
        let may_cancel =
            ((ca & fpc::POS) != 0 && (cb & !fpc::POS) != 0)
                || ((cb & fpc::POS) != 0 && (ca & !fpc::POS) != 0);
        let may_den = (ca | cb) & fpc::DEN != 0 || may_cancel;
        let may_nzero = both_neg_zero || may_cancel;
        let may_pzero = true;
        return interval_to_info(lo, hi, may_pzero, may_nzero, may_den, may_den);
    }
    // Non-finite class propagation.
    let mut c = 0u16;
    if (ca | cb) & fpc::NAN != 0 {
        c |= fpc::NAN;
    }
    if (ca & fpc::PINF != 0 && cb & fpc::NINF != 0)
        || (ca & fpc::NINF != 0 && cb & fpc::PINF != 0)
    {
        c |= fpc::NAN;
    }
    if (ca | cb) & fpc::PINF != 0 {
        c |= fpc::PINF;
    }
    if (ca | cb) & fpc::NINF != 0 {
        c |= fpc::NINF;
    }
    if ca & fpc::FINITE != 0 && cb & fpc::FINITE != 0 {
        c |= fpc::FINITE;
        if ca & fpc::PNORM != 0 && cb & fpc::PNORM != 0 {
            c |= fpc::PINF;
        }
        if ca & fpc::NNORM != 0 && cb & fpc::NNORM != 0 {
            c |= fpc::NINF;
        }
    }
    // Both non-negative and no NaN/NInf -> strictly non-negative!
    let neg_or_nan = fpc::NZERO | fpc::NDEN | fpc::NNORM | fpc::NINF | fpc::NAN;
    if (ca | cb) & neg_or_nan == 0 {
        c &= !neg_or_nan;
    }
    // One operand strictly positive normal or +Inf, other non-negative finite/+Inf -> PNORM | PINF.
    if ((ca & !(fpc::PNORM | fpc::PINF) == 0 && cb & neg_or_nan == 0)
        || (cb & !(fpc::PNORM | fpc::PINF) == 0 && ca & neg_or_nan == 0))
        && (ca | cb) & fpc::NAN == 0
    {
        c = fpc::PNORM | fpc::PINF;
    }
    FpInfo::from_class(fp_flush(c))
}

fn fp_mul_info(a: FpInfo, b: FpInfo, legacy: bool) -> FpInfo {
    let (ca, cb) = (fp_flush(a.class), fp_flush(b.class));
    if a.is_finite() && b.is_finite() {
        let corners = [
            f64::from(a.lo) * f64::from(b.lo),
            f64::from(a.lo) * f64::from(b.hi),
            f64::from(a.hi) * f64::from(b.lo),
            f64::from(a.hi) * f64::from(b.hi),
        ];
        let lo = corners.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = corners.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let has_pos_a = ca & fpc::POS != 0;
        let has_neg_a = ca & !fpc::POS & fpc::ALL != 0;
        let has_pos_b = cb & fpc::POS != 0;
        let has_neg_b = cb & !fpc::POS & fpc::ALL != 0;
        let may_pos = (has_pos_a && has_pos_b) || (has_neg_a && has_neg_b);
        let may_neg = (has_pos_a && has_neg_b) || (has_neg_a && has_pos_b);
        let zero_a = ca & (fpc::ZERO | fpc::DEN) != 0;
        let zero_b = cb & (fpc::ZERO | fpc::DEN) != 0;
        let may_pzero = if legacy {
            zero_a || zero_b || may_pos
        } else {
            may_pos
        };
        let may_nzero = if legacy {
            // Only underflow of non-zero normals to -0.0 (not 0 * anything).
            may_neg && !(lo >= -f64::from(f32::MIN_POSITIVE) && hi <= f64::from(f32::MIN_POSITIVE) && (zero_a || zero_b))
        } else {
            may_neg
        };
        // Underflow to denormals is possible only if tiny values can multiply below MIN_POSITIVE.
        let both_no_den = (ca | cb) & fpc::DEN == 0;
        let min_nonzero_ge_one =
            both_no_den && (a.lo >= 1.0 || a.hi <= -1.0) && (b.lo >= 1.0 || b.hi <= -1.0);
        let may_pden = !min_nonzero_ge_one && may_pos;
        let may_nden = !min_nonzero_ge_one && may_neg;
        return interval_to_info(lo, hi, may_pzero, may_nzero, may_pden, may_nden);
    }
    let mut c = 0u16;
    if (ca | cb) & fpc::NAN != 0 {
        c |= fpc::NAN;
    }
    if !legacy
        && ((ca & (fpc::ZERO | fpc::DEN) != 0 && cb & fpc::INF != 0)
            || (cb & (fpc::ZERO | fpc::DEN) != 0 && ca & fpc::INF != 0))
    {
        c |= fpc::NAN;
    }
    let has_pos_a = ca & (fpc::PZERO | fpc::PDEN | fpc::PNORM | fpc::PINF) != 0;
    let has_neg_a = ca & (fpc::NZERO | fpc::NDEN | fpc::NNORM | fpc::NINF) != 0;
    let has_pos_b = cb & (fpc::PZERO | fpc::PDEN | fpc::PNORM | fpc::PINF) != 0;
    let has_neg_b = cb & (fpc::NZERO | fpc::NDEN | fpc::NNORM | fpc::NINF) != 0;
    let may_pos = (has_pos_a && has_pos_b) || (has_neg_a && has_neg_b);
    let may_neg = (has_pos_a && has_neg_b) || (has_neg_a && has_pos_b);
    if legacy && (ca | cb) & (fpc::ZERO | fpc::DEN) != 0 {
        c |= fpc::PZERO;
    }
    if may_pos {
        c |= fpc::PZERO | fpc::PDEN | fpc::PNORM | fpc::PINF;
    }
    if may_neg {
        c |= fpc::NZERO | fpc::NDEN | fpc::NNORM | fpc::NINF;
    }
    if ca & fpc::NONZERO == ca && cb & fpc::NONZERO == cb {
        // Both strictly nonzero: could still underflow normal*normal to zero/denorm
        // unless bounded, so keep finite non-NaN classes above.
    }
    FpInfo::from_class(fp_flush(c))
}

fn fp_div_info(a: FpInfo, b: FpInfo) -> FpInfo {
    if a.is_finite()
        && b.is_finite()
        && ((b.class == fpc::PNORM && b.lo >= f32::MIN_POSITIVE)
            || (b.class == fpc::NNORM && b.hi <= -f32::MIN_POSITIVE))
    {
        let corners = [
            f64::from(a.lo) / f64::from(b.lo),
            f64::from(a.lo) / f64::from(b.hi),
            f64::from(a.hi) / f64::from(b.lo),
            f64::from(a.hi) / f64::from(b.hi),
        ];
        let lo = corners.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = corners.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        return interval_to_info(lo, hi, true, true, true, true);
    }
    FpInfo::ALL
}

/// [`FPCLASS`]: what a legacy multiply (`0 × anything = +0`, `lower.rs`
/// `legacy_mul`) of operands in these classes may be made as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LegacyMul {
    /// The plain product: both operands +0 or positive normals (M1), or
    /// neither ever compares equal to zero (M2).
    Plain,
    /// One operand never compares equal to zero: only the other one's
    /// guard (M3), by operand index.
    GuardOf(usize),
}

/// [`FPCLASS`]: the bit-exact rewrite of a legacy multiply of operands in `a`
/// and `b`, if any (observing `-0.0` vs `+0.0`). A denormal is never taken for
/// a non-zero (a compare may flush it) nor for a plain operand of M1 (a
/// compare may flush it where the multiply does not: legacy +0, plain a
/// denormal or a normal).
pub(super) fn legacy_mul_rewrite(a: u16, b: u16) -> Option<LegacyMul> {
    let within = |c: u16, m: u16| c & !m == 0;
    if within(a | b, fpc::PLAIN_POS) {
        return Some(LegacyMul::Plain);
    }
    match (within(a, fpc::NONZERO), within(b, fpc::NONZERO)) {
        (true, true) => Some(LegacyMul::Plain),
        (true, false) => Some(LegacyMul::GuardOf(1)),
        (false, true) => Some(LegacyMul::GuardOf(0)),
        (false, false) => None,
    }
}

/// [`FPCLASS`]: extended rewrite of a 2-operand legacy multiply, taking into
/// account whether the result's `-0.0` vs `+0.0` sign bit is observable
/// (`zero_sign_sensitive`).
///
/// Soundness across all 4 host FTZ combinations:
/// - Bit-exact extensions (even when `zero_sign_sensitive == true`):
///   - `a ⊆ PNORM` and `b ⊆ NO_DEN & !NZERO`: `a` is finite positive non-zero,
///     `b` has no denormal and no `-0.0`; `a * (+0) = +0`, `a * ±Inf = ±Inf`,
///     `a * NaN = NaN` (identical bits for every value).
///   - `a ⊆ NNORM` and `b ⊆ NO_DEN & !PZERO`: `a` is finite negative non-zero,
///     `b` has no denormal and no `+0.0`; `a * (-0) = +0`.
///   - `a ⊆ NZERO|NNORM` and `b ⊆ NZERO|NNORM`: `(-0)*(-0)=+0`, `(-0)*(-norm)=+0`.
/// - Zero-sign-insensitive extensions (`!zero_sign_sensitive`):
///   - `a, b ⊆ PLAIN_FINITE`: no Inf, no NaN, no Denorm — only possible
///     difference is `-0.0` vs `+0.0`.
///   - `a ⊆ FINITE_NONZERO` and `b ⊆ NO_DEN` (or vice versa): `a` is finite
///     non-zero and `b` cannot be denormal — `b = ±0` differs at most in
///     zero's sign; `b = ±Inf/NaN` gives the same `±Inf/NaN`.
pub(super) fn legacy_mul_rewrite_ex(
    a: u16,
    b: u16,
    zero_sign_sensitive: bool,
) -> Option<LegacyMul> {
    let within = |c: u16, m: u16| c & !m == 0;
    if within(a | b, fpc::PLAIN_POS)
        || within(a | b, fpc::NZERO | fpc::NNORM)
        || (within(a, fpc::PNORM) && within(b, fpc::NO_DEN & !fpc::NZERO))
        || (within(b, fpc::PNORM) && within(a, fpc::NO_DEN & !fpc::NZERO))
        || (within(a, fpc::NNORM) && within(b, fpc::NO_DEN & !fpc::PZERO))
        || (within(b, fpc::NNORM) && within(a, fpc::NO_DEN & !fpc::PZERO))
    {
        return Some(LegacyMul::Plain);
    }
    if !zero_sign_sensitive
        && (within(a | b, fpc::PLAIN_FINITE)
            || (within(a, fpc::FINITE_NONZERO) && within(b, fpc::NO_DEN))
            || (within(b, fpc::FINITE_NONZERO) && within(a, fpc::NO_DEN)))
    {
        return Some(LegacyMul::Plain);
    }
    legacy_mul_rewrite(a, b)
}

/// [`FPCLASS`]: whether a 1-operand legacy guard `select(x == 0, +0, x * y)`
/// (left after M3 dropped `y`'s compare) can be stripped to plain `x * y`.
pub(super) fn legacy_mul_single_plain(
    cx: u16,
    cy: u16,
    zero_sign_sensitive: bool,
) -> bool {
    let within = |c: u16, m: u16| c & !m == 0;
    if within(cx, fpc::NONZERO) {
        return true;
    }
    if within(cx, fpc::NO_DEN & !fpc::NZERO) && within(cy, fpc::PNORM) {
        return true;
    }
    if within(cx, fpc::NO_DEN & !fpc::PZERO) && within(cy, fpc::NNORM) {
        return true;
    }
    if within(cx | cy, fpc::PLAIN_POS) || within(cx | cy, fpc::NZERO | fpc::NNORM) {
        return true;
    }
    if !zero_sign_sensitive
        && (within(cx | cy, fpc::PLAIN_FINITE)
            || (within(cx, fpc::NO_DEN) && within(cy, fpc::FINITE_NONZERO)))
    {
        return true;
    }
    false
}

/// Tags for pure DXIL float helper declarations in `Module::funcs`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FloatFn {
    Other = 0,
    Unary = 1,
    Binary = 2,
    Tertiary = 3,
    LegacyF16ToF32 = 4,
    Dot = 5,
}

impl Module {
    fn is_f32(&self, ty: Ty) -> bool {
        matches!(self.types[ty.0 as usize], TypeDef::Float)
    }

    /// Per function: which pure DXIL float helper it is, if any.
    fn float_op_funcs(&self) -> Vec<FloatFn> {
        self.funcs
            .iter()
            .map(|f| match (f.name.as_str(), f.attr) {
                ("dx.op.unary.f32", Some(Attr::ReadNone)) => FloatFn::Unary,
                ("dx.op.binary.f32", Some(Attr::ReadNone)) => FloatFn::Binary,
                ("dx.op.tertiary.f32", Some(Attr::ReadNone)) => FloatFn::Tertiary,
                ("dx.op.legacyF16ToF32", Some(Attr::ReadNone)) => FloatFn::LegacyF16ToF32,
                ("dx.op.dot2.f32" | "dx.op.dot3.f32" | "dx.op.dot4.f32", Some(Attr::ReadNone)) => {
                    FloatFn::Dot
                }
                _ => FloatFn::Other,
            })
            .collect()
    }

    /// [`FPCLASS`]: backward fixpoint computing which instructions' `-0.0` vs
    /// `+0.0` sign bit could change any observable output (memory/output
    /// store, raw bit-inspecting integer op, `1 / ±0`, `rsqrt(±0)`, or any
    /// unknown call).
    ///
    /// Transparent `i32` carriers (`bitcast float<->i32`, `select`, `phi`,
    /// sign-flip `xor 0x8000_0000`, `and 0x7fff_ffff`, and a `max_min`
    /// wrapper's own zero-sign helper ops) propagate sensitivity from their
    /// outputs rather than unconditionally marking their float inputs
    /// sensitive.
    fn compute_zero_sign_sensitive(&self, funcs: &[FloatFn]) -> Vec<bool> {
        let n = self.insts.len();
        // Identify internal helper instructions belonging to `max_min`
        // wrappers so their `ia | ib`, `ia & ib`, `(ia | ib) & 0x7fffffff`,
        // `icmp eq 0`, and `bitcast(sign)` propagate sensitivity from the
        // `max_min` select instead of forcing `a` and `b` sensitive.
        let mut mm_internal = vec![false; n];
        let mut mm_parents: Vec<(u32, V, V)> = Vec::new();
        for blk in &self.blocks {
            for &i in &blk.body {
                if let Some((_, a, b)) = self.max_min_parts(i, funcs) {
                    mm_parents.push((i, a, b));
                    if let Op::Select(V::Inst(ci), V::Inst(ti), _) = self.insts[i as usize].op {
                        mm_internal[ci as usize] = true;
                        mm_internal[ti as usize] = true;
                        if let Op::Cast(Cast::Bitcast, V::Inst(si)) = self.insts[ti as usize].op {
                            mm_internal[si as usize] = true;
                        }
                        if let Op::Cmp(_, V::Inst(ei), _) = self.insts[ci as usize].op {
                            mm_internal[ei as usize] = true;
                            if let Op::Bin(Bin::And, x, y) = self.insts[ei as usize].op {
                                for v in [x, y] {
                                    if let V::Inst(oi) = v
                                        && matches!(self.insts[oi as usize].op, Op::Bin(Bin::Or, ..))
                                    {
                                        mm_internal[oi as usize] = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let is_float_or_i32 = |idx: u32| -> bool {
            let ty = self.insts[idx as usize].ty;
            self.is_f32(ty) || self.int_bits(ty) == Some(32)
        };

        let mut sensitive = vec![false; n];
        let mut work = Vec::new();
        let mark = |v: V, sensitive: &mut [bool], work: &mut Vec<u32>| {
            if let V::Inst(idx) = v
                && is_float_or_i32(idx)
                && !sensitive[idx as usize]
            {
                sensitive[idx as usize] = true;
                work.push(idx);
            }
        };

        // Direct observers of `-0.0` vs `+0.0` (either float or i32 carrying float bits).
        for blk in &self.blocks {
            for &i in &blk.body {
                if mm_internal[i as usize] {
                    continue;
                }
                let ty = self.insts[i as usize].ty;
                match &self.insts[i as usize].op {
                    // Transparent carriers: only propagate when their own output is sensitive.
                    Op::Cast(Cast::Bitcast, _) => {}
                    Op::Cast(Cast::FpToSi | Cast::FpToUi, _) => {}
                    Op::Select(_, _, _) if self.is_f32(ty) || self.int_bits(ty) == Some(32) => {}
                    Op::Phi(_) if self.is_f32(ty) || self.int_bits(ty) == Some(32) => {}
                    // Float arithmetic propagates; float compare never observes -0 vs +0.
                    Op::Bin(Bin::Add | Bin::Sub | Bin::Mul, _, _) if self.is_f32(ty) => {}
                    Op::Bin(Bin::SDiv, _, d) if self.is_f32(self.type_of(*d)) => {
                        // 1 / +0 = +Inf, 1 / -0 = -Inf.
                        mark(*d, &mut sensitive, &mut work);
                    }
                    Op::Cmp(_, a, _) if self.is_f32(self.type_of(*a)) => {}
                    // i32 abs (`& 0x7fff_ffff`) drops sign bit; i32 neg (`^ 0x8000_0000`)
                    // and neg-sign (`| 0x8000_0000`) only propagate from output.
                    Op::Bin(Bin::And, a, b)
                        if self.int_k(*a) == Some((32, 0x7fff_ffff))
                            || self.int_k(*b) == Some((32, 0x7fff_ffff)) => {}
                    Op::Bin(Bin::Xor | Bin::Or, a, b)
                        if self.int_k(*a) == Some((32, 0x8000_0000))
                            || self.int_k(*b) == Some((32, 0x8000_0000)) => {}
                    // Pure DXIL float helpers.
                    Op::Call(f, args) => match funcs[*f as usize] {
                        FloatFn::Unary if args.len() == 2 => {
                            let op = self.int_k(args[0]).map(|(_, k)| k);
                            match op {
                                Some(6 | 7 | 12 | 13 | 21 | 22 | 23 | 24 | 26 | 27 | 28 | 29) => {}
                                // Rsqrt(±0) = ±Inf and any other unary op.
                                _ => mark(args[1], &mut sensitive, &mut work),
                            }
                        }
                        FloatFn::Binary if args.len() == 3 => {
                            if !matches!(self.int_k(args[0]), Some((_, 35 | 36))) {
                                mark(args[1], &mut sensitive, &mut work);
                                mark(args[2], &mut sensitive, &mut work);
                            }
                        }
                        FloatFn::Tertiary if args.len() == 4 => {
                            if self.int_k(args[0]) != Some((32, 46)) {
                                for &a in &args[1..] {
                                    mark(a, &mut sensitive, &mut work);
                                }
                            }
                        }
                        FloatFn::LegacyF16ToF32 | FloatFn::Dot => {}
                        _ => {
                            // Stores, outputs, texture ops, unknown calls: conservatively sensitive.
                            for &a in args {
                                mark(a, &mut sensitive, &mut work);
                            }
                        }
                    },
                    // LDS store: `Op::Store(ptr, val)`.
                    Op::Store(_, val) => {
                        mark(*val, &mut sensitive, &mut work);
                    }
                    // Any other integer/bit op (shifts, icmp, iadd, arbitrary masks, atomics, etc.)
                    // inspects raw i32 bits -> mark operands directly sensitive.
                    other => {
                        for_each_operand(other, |v| mark(v, &mut sensitive, &mut work));
                    }
                }
            }
        }

        // Index `max_min` parents so sensitivity on `max_min` propagates to its inputs.
        let mut mm_by_sel: std::collections::HashMap<u32, (V, V)> =
            mm_parents.into_iter().map(|(i, a, b)| (i, (a, b))).collect();

        // Backward propagation through sign-preserving float & transparent i32 ops.
        while let Some(u) = work.pop() {
            if mm_internal[u as usize] {
                for_each_operand(&self.insts[u as usize].op, |v| {
                    mark(v, &mut sensitive, &mut work);
                });
                continue;
            }
            if let Some((a, b)) = mm_by_sel.remove(&u) {
                mark(a, &mut sensitive, &mut work);
                mark(b, &mut sensitive, &mut work);
                continue;
            }
            let ty = self.insts[u as usize].ty;
            match &self.insts[u as usize].op {
                Op::Cast(Cast::Bitcast, x) => {
                    mark(*x, &mut sensitive, &mut work);
                }
                Op::Bin(Bin::Add | Bin::Sub | Bin::Mul, a, b) if self.is_f32(ty) => {
                    mark(*a, &mut sensitive, &mut work);
                    mark(*b, &mut sensitive, &mut work);
                }
                Op::Bin(Bin::SDiv, num, _) if self.is_f32(self.type_of(*num)) => {
                    mark(*num, &mut sensitive, &mut work);
                }
                Op::Bin(Bin::Xor, a, b) => {
                    if self.int_k(*a) == Some((32, 0x8000_0000)) {
                        mark(*b, &mut sensitive, &mut work);
                    } else if self.int_k(*b) == Some((32, 0x8000_0000)) {
                        mark(*a, &mut sensitive, &mut work);
                    }
                }
                Op::Bin(Bin::Or, a, b) => {
                    // `x | 0x8000_0000` forces sign bit to 1 regardless of input's sign bit,
                    // so input's `-0 vs +0` does not affect the result!
                    let _ = (a, b);
                }
                Op::Select(_, t, f) => {
                    mark(*t, &mut sensitive, &mut work);
                    mark(*f, &mut sensitive, &mut work);
                }
                Op::Phi(incoming) => {
                    for &(v, _) in incoming {
                        mark(v, &mut sensitive, &mut work);
                    }
                }
                Op::Call(f, args) => match funcs[*f as usize] {
                    FloatFn::Unary if args.len() == 2 => {
                        match self.int_k(args[0]).map(|(_, k)| k) {
                            // FAbs (6), Cos (12), Exp (21), Frc (22), Log (23) do not preserve -0.0.
                            Some(6 | 12 | 21 | 22 | 23) => {}
                            _ => mark(args[1], &mut sensitive, &mut work),
                        }
                    }
                    FloatFn::Binary if args.len() == 3 => {
                        mark(args[1], &mut sensitive, &mut work);
                        mark(args[2], &mut sensitive, &mut work);
                    }
                    FloatFn::Tertiary if args.len() == 4 => {
                        mark(args[1], &mut sensitive, &mut work);
                        mark(args[2], &mut sensitive, &mut work);
                        mark(args[3], &mut sensitive, &mut work);
                    }
                    FloatFn::Dot => {
                        for &a in &args[1..] {
                            mark(a, &mut sensitive, &mut work);
                        }
                    }
                    _ => {}
                },
                _ => {}
            }
        }
        sensitive
    }

    /// [`FPCLASS`]: the info of the float `v` (`infos` by instruction, `None`
    /// where not yet known: every class).
    fn fp_info(&self, infos: &[Option<FpInfo>], v: V) -> FpInfo {
        match v {
            V::Const(i) => match self.consts[i as usize] {
                (ty, Const::Float(bits)) if self.is_f32(ty) => FpInfo::from_bits(bits),
                _ => FpInfo::ALL,
            },
            V::Inst(i) => infos[i as usize].unwrap_or(FpInfo::ALL),
            _ => FpInfo::ALL,
        }
    }

    /// [`FPCLASS`]: the info of the float whose bits are the i32 `v`: a
    /// constant's, a float's bits, and those with the sign bit cleared, set
    /// or flipped (the lowering's `abs`/`neg` on bits, `max_min`).
    fn fp_info_of_int(&self, infos: &[Option<FpInfo>], v: V, depth: u32) -> FpInfo {
        if let Some((32, x)) = self.int_k(v) {
            return FpInfo::from_bits(x as u32);
        }
        let V::Inst(i) = v else { return FpInfo::ALL };
        if depth == 0 || self.int_bits(self.insts[i as usize].ty) != Some(32) {
            return FpInfo::ALL;
        }
        let of = |x: V| self.fp_info_of_int(infos, x, depth - 1);
        let k = |x: V| self.int_k(x).map(|(_, k)| k);
        match self.insts[i as usize].op {
            Op::Cast(Cast::Bitcast, x) if self.is_f32(self.type_of(x)) => self.fp_info(infos, x),
            Op::Bin(op @ (Bin::And | Bin::Or | Bin::Xor), x, y) => {
                let (x, kk) = match (k(x), k(y)) {
                    (_, Some(kk)) => (x, kk),
                    (Some(kk), _) => (y, kk),
                    _ => return FpInfo::ALL,
                };
                let inner = of(x);
                match (op, kk) {
                    (Bin::And, 0x7fff_ffff) => inner.abs(),
                    (Bin::Or, 0x8000_0000) => {
                        let c = fp_neg_sign(inner.class);
                        if inner.is_finite() {
                            let abs = inner.abs();
                            FpInfo::with_bounds(c, -abs.hi, -abs.lo)
                        } else {
                            FpInfo::from_class(c)
                        }
                    }
                    (Bin::Xor, 0x8000_0000) => inner.negate(),
                    _ => FpInfo::ALL,
                }
            }
            Op::Select(_, t, f) => of(t).union(of(f)),
            Op::Phi(ref incoming) => {
                let mut acc: Option<FpInfo> = None;
                for &(v, _) in incoming {
                    if v == V::Inst(i) {
                        continue;
                    }
                    let vi = of(v);
                    acc = Some(match acc {
                        Some(a) => a.union(vi),
                        None => vi,
                    });
                }
                acc.unwrap_or(FpInfo::ALL)
            }
            _ => FpInfo::ALL,
        }
    }

    /// [`FPCLASS`]: the bits `a` and `b` of two floats where `t`, picked by
    /// `c`, is one of their zeros: the lowering's `max_min` picks the bits
    /// of `a & b` (`max = true`) or `a | b` (`max = false`) where
    /// `(a | b) & 0x7fffffff == 0`.
    fn fp_zero_pick(&self, c: V, t: V) -> Option<(V, V, bool)> {
        let inst = |v: V| match v {
            V::Inst(i) => Some(&self.insts[i as usize].op),
            _ => None,
        };
        let pair = |v: V, ops: &[Bin]| match inst(v) {
            Some(&Op::Bin(op, x, y)) if ops.contains(&op) => {
                Some((if x <= y { (x, y) } else { (y, x) }, op))
            }
            _ => None,
        };
        let Some(&Op::Cast(Cast::Bitcast, s)) = inst(t) else {
            return None;
        };
        let (sign, sign_op) = pair(s, &[Bin::And, Bin::Or])?;
        let Some(&Op::Cmp(pred::EQ, e, zero)) = inst(c) else {
            return None;
        };
        if self.int_k(zero) != Some((32, 0)) {
            return None;
        }
        let Some(&Op::Bin(Bin::And, x, y)) = inst(e) else {
            return None;
        };
        let either = match (self.int_k(x), self.int_k(y)) {
            (_, Some((32, 0x7fff_ffff))) => x,
            (Some((32, 0x7fff_ffff)), _) => y,
            _ => return None,
        };
        (pair(either, &[Bin::Or]).map(|(p, _)| p) == Some(sign))
            .then_some((sign.0, sign.1, sign_op == Bin::And))
    }

    /// [`FPCLASS`]: the float `v` whose i32 bitcast is `iv`, if `iv` is a
    /// direct `bitcast float -> i32` or a constant.
    fn float_of_int_bits(&self, iv: V) -> Option<V> {
        if let V::Inst(i) = iv
            && let Op::Cast(Cast::Bitcast, x) = self.insts[i as usize].op
            && self.is_f32(self.type_of(x))
        {
            return Some(x);
        }
        None
    }

    /// [`FPCLASS`]: recognize `lower.rs::max_min` (general two-variable form):
    /// `select(zeros, bitcast(ia &/| ib), FMax/FMin(a, b))`. Returns
    /// `(fmax_or_fmin, a, b)`.
    fn max_min_parts(&self, i: u32, funcs: &[FloatFn]) -> Option<(V, V, V)> {
        let r = &self.insts[i as usize];
        let Op::Select(s, t, f) = r.op else {
            return None;
        };
        if !self.is_f32(r.ty) {
            return None;
        }
        let (ia, ib, is_max) = self.fp_zero_pick(s, t)?;
        let V::Inst(fi) = f else { return None };
        let Op::Call(fn_id, ref args) = self.insts[fi as usize].op else {
            return None;
        };
        if funcs[fn_id as usize] != FloatFn::Binary || args.len() != 3 {
            return None;
        }
        let want_op = if is_max { 35 } else { 36 };
        if self.int_k(args[0]) != Some((32, want_op)) {
            return None;
        }
        let (a, b) = (args[1], args[2]);
        let match_operand = |iv: V, fv: V| -> bool {
            if self.float_of_int_bits(iv) == Some(fv) {
                return true;
            }
            match (self.int_k(iv), self.float_k(fv)) {
                (Some((32, k)), Some(fk)) => (k as u32) == fk.to_bits(),
                _ => false,
            }
        };
        if (match_operand(ia, a) && match_operand(ib, b))
            || (match_operand(ia, b) && match_operand(ib, a))
        {
            Some((f, a, b))
        } else {
            None
        }
    }

    /// [`FPCLASS`]: recognize `lower.rs::max_min` constant-zero sign fixup:
    /// `bitcast(and(bitcast(FMax(a, +0.0)), 0x7fff_ffff))` (`is_max = true`)
    /// or `bitcast(or(bitcast(FMin(a, -0.0)), 0x8000_0000))` (`is_max = false`).
    /// Returns `(fmax_or_fmin, other_operand, is_max)`.
    fn max_min_k_parts(&self, i: u32, funcs: &[FloatFn]) -> Option<(V, V, bool)> {
        let r = &self.insts[i as usize];
        let Op::Cast(Cast::Bitcast, V::Inst(op_idx)) = r.op else {
            return None;
        };
        if !self.is_f32(r.ty) {
            return None;
        }
        let (is_max, inner_i) = match self.insts[op_idx as usize].op {
            Op::Bin(Bin::And, x, y) => match (self.int_k(x), self.int_k(y)) {
                (_, Some((32, 0x7fff_ffff))) => (true, x),
                (Some((32, 0x7fff_ffff)), _) => (true, y),
                _ => return None,
            },
            Op::Bin(Bin::Or, x, y) => match (self.int_k(x), self.int_k(y)) {
                (_, Some((32, 0x8000_0000))) => (false, x),
                (Some((32, 0x8000_0000)), _) => (false, y),
                _ => return None,
            },
            _ => return None,
        };
        let mm = self.float_of_int_bits(inner_i)?;
        let V::Inst(mm_idx) = mm else { return None };
        let Op::Call(fn_id, ref args) = self.insts[mm_idx as usize].op else {
            return None;
        };
        if funcs[fn_id as usize] != FloatFn::Binary || args.len() != 3 {
            return None;
        }
        let want_op = if is_max { 35 } else { 36 };
        if self.int_k(args[0]) != Some((32, want_op)) {
            return None;
        }
        let want_zero = if is_max { 0x0000_0000u32 } else { 0x8000_0000u32 };
        let is_want_zero = |v: V| self.float_k(v).map(f32::to_bits) == Some(want_zero);
        if is_want_zero(args[2]) {
            Some((mm, args[1], is_max))
        } else if is_want_zero(args[1]) {
            Some((mm, args[2], is_max))
        } else {
            None
        }
    }

    /// [`FPCLASS`]: recognize `lower.rs::fract`:
    /// `r = Frc(a); over = fcmp oge r, threshold; select(over, below_one, r)`
    /// where `threshold >= 1.0` (or `> below_one`) and `below_one == 0x3f7f_ffff`.
    fn fract_parts(&self, i: u32, funcs: &[FloatFn]) -> Option<(V, V)> {
        let r = &self.insts[i as usize];
        let Op::Select(V::Inst(ci), k, frc) = r.op else {
            return None;
        };
        if !self.is_f32(r.ty) || self.float_k(k).map(f32::to_bits) != Some(0x3f7f_ffff) {
            return None;
        }
        let Op::Cmp(pred::OGE, lhs, limit) = self.insts[ci as usize].op else {
            return None;
        };
        if lhs != frc || self.float_k(limit).is_none_or(|x| !(x >= 1.0)) {
            return None;
        }
        let V::Inst(fi) = frc else { return None };
        let Op::Call(fn_id, ref args) = self.insts[fi as usize].op else {
            return None;
        };
        if funcs[fn_id as usize] != FloatFn::Unary
            || args.len() != 2
            || self.int_k(args[0]) != Some((32, 22))
        {
            return None;
        }
        Some((frc, args[1]))
    }

    /// [`FPCLASS`]: recognize `lower.rs::is_nan_f32`:
    /// `icmp ugt (and (bitcast float x to i32), 0x7fff_ffff), 0x7f80_0000`.
    fn is_nan_check_operand(&self, i: u32) -> Option<V> {
        let Op::Cmp(pred::IUGT, V::Inst(ai), inf) = self.insts[i as usize].op else {
            return None;
        };
        if self.int_k(inf) != Some((32, 0x7f80_0000)) {
            return None;
        }
        let Op::Bin(Bin::And, x, y) = self.insts[ai as usize].op else {
            return None;
        };
        let bits = match (self.int_k(x), self.int_k(y)) {
            (_, Some((32, 0x7fff_ffff))) => x,
            (Some((32, 0x7fff_ffff)), _) => y,
            _ => return None,
        };
        self.float_of_int_bits(bits)
    }

    /// [`FPCLASS`]: the info of float instruction `i`'s result from its
    /// operands'. A join of a value not yet walked (a loop's back edge) is
    /// every class.
    fn fp_info_inst(&self, infos: &[Option<FpInfo>], i: u32, funcs: &[FloatFn]) -> FpInfo {
        let info = |v: V| self.fp_info(infos, v);
        match self.insts[i as usize].op {
            Op::Cast(Cast::Bitcast, x) => self.fp_info_of_int(infos, x, 8),
            Op::Cast(Cast::UiToFp, _) => FpInfo {
                class: fpc::PZERO | fpc::PNORM,
                lo: 0.0,
                hi: 4_294_967_296.0,
            },
            Op::Cast(Cast::SiToFp, _) => FpInfo {
                class: fpc::PZERO | fpc::PNORM | fpc::NNORM,
                lo: -2_147_483_648.0,
                hi: 2_147_483_648.0,
            },
            // The lowering's negation: `-0.0 - x`.
            Op::Bin(Bin::Sub, k, x) if self.float_k(k).map(f32::to_bits) == Some(0x8000_0000) => {
                info(x).negate()
            }
            Op::Bin(Bin::Add, a, b) => fp_add_info(info(a), info(b)),
            Op::Bin(Bin::Sub, a, b) => fp_add_info(info(a), info(b).negate()),
            Op::Bin(Bin::Mul, a, b) => fp_mul_info(info(a), info(b), false),
            Op::Bin(Bin::SDiv, a, b) => fp_div_info(info(a), info(b)),
            Op::Select(s, t, f) => {
                if let Some((_, [a, b], _)) = self.legacy_mul_parts(i) {
                    return fp_mul_info(info(a), info(b), true);
                }
                if let Some((_, a, b)) = self.legacy_mul_single_parts(i) {
                    // Single-guard `select(a == 0, +0, a * b)`: `b` is guarded or non-zero.
                    let prod = fp_mul_info(info(a), info(b), false);
                    let mut c = prod.class;
                    if info(a).class & (fpc::ZERO | fpc::DEN) != 0 {
                        c |= fpc::PZERO;
                    }
                    return FpInfo::with_bounds(
                        c,
                        if prod.is_finite() { prod.lo.min(0.0) } else { f32::NEG_INFINITY },
                        if prod.is_finite() { prod.hi.max(0.0) } else { f32::INFINITY },
                    );
                }
                match self.fp_zero_pick(s, t) {
                    Some((a, b, _)) => {
                        let of = |x: V| self.fp_info_of_int(infos, x, 8);
                        let fi = info(f);
                        let c = ((of(a).class | of(b).class) & fpc::ZERO) | fi.class;
                        if fi.is_finite() {
                            FpInfo::with_bounds(c, fi.lo.min(0.0), fi.hi.max(0.0))
                        } else {
                            FpInfo::from_class(c)
                        }
                    }
                    None => info(t).union(info(f)),
                }
            }
            Op::Phi(ref incoming) => {
                let mut acc: Option<FpInfo> = None;
                for &(v, _) in incoming {
                    if v == V::Inst(i) {
                        continue;
                    }
                    let vi = info(v);
                    acc = Some(match acc {
                        Some(a) => a.union(vi),
                        None => vi,
                    });
                }
                acc.unwrap_or(FpInfo::from_class(0))
            }
            Op::Call(f, ref args) => match funcs[f as usize] {
                FloatFn::Unary if args.len() == 2 => match self.int_k(args[0]) {
                    Some((_, opcode)) => fp_unary_info(opcode, info(args[1])),
                    None => FpInfo::ALL,
                },
                FloatFn::Binary if args.len() == 3 => {
                    let max = match self.int_k(args[0]) {
                        Some((_, 35)) => true,
                        Some((_, 36)) => false,
                        _ => return FpInfo::ALL,
                    };
                    let (a, b) = (args[1], args[2]);
                    match (self.float_k(a), self.float_k(b)) {
                        (_, Some(k)) => fp_max_min_info(max, info(a), info(b), Some(k)),
                        (Some(k), _) => fp_max_min_info(max, info(b), info(a), Some(k)),
                        _ => fp_max_min_info(max, info(a), info(b), None),
                    }
                }
                FloatFn::Tertiary if args.len() == 4 && self.int_k(args[0]) == Some((32, 46)) => {
                    fp_add_info(fp_mul_info(info(args[1]), info(args[2]), false), info(args[3]))
                }
                FloatFn::LegacyF16ToF32 => {
                    // f16 min subnormal = 2^-24 >> f32::MIN_POSITIVE: never produces f32 denormals.
                    FpInfo::from_class(fpc::NO_DEN)
                }
                _ => FpInfo::ALL,
            },
            _ => FpInfo::ALL,
        }
    }

    /// [`FPCLASS`]: the parts of a 2-operand legacy multiply
    /// `select(a == 0 | b == 0, +0, a * b)` at instruction `i`: the product,
    /// `a`, `b`, and the compares of `a` and of `b`.
    fn legacy_mul_parts(&self, i: u32) -> Option<(V, [V; 2], [V; 2])> {
        let inst = |v: V| match v {
            V::Inst(i) => Some(&self.insts[i as usize]),
            _ => None,
        };
        let r = &self.insts[i as usize];
        let Op::Select(z, zero, m) = r.op else {
            return None;
        };
        if !self.is_f32(r.ty) || self.float_k(zero).map(f32::to_bits) != Some(0) {
            return None;
        }
        let Op::Bin(Bin::Mul, a, b) = inst(m)?.op else {
            return None;
        };
        let Op::Bin(Bin::Or, x, y) = inst(z)?.op else {
            return None;
        };
        let compared = |c: V| match inst(c)?.op {
            Op::Cmp(pred::OEQ, v, k) if self.float_k(k).map(f32::to_bits) == Some(0) => Some(v),
            _ => None,
        };
        let (cx, cy) = (compared(x)?, compared(y)?);
        if (cx, cy) == (a, b) {
            Some((m, [a, b], [x, y]))
        } else if (cx, cy) == (b, a) {
            Some((m, [a, b], [y, x]))
        } else {
            None
        }
    }

    /// [`FPCLASS`]: the parts of a 1-operand legacy multiply
    /// `select(x == 0, +0, x * y)` left after M3 dropped `y`'s compare.
    /// Returns `(m, x, y)` where `x` is the guarded operand.
    fn legacy_mul_single_parts(&self, i: u32) -> Option<(V, V, V)> {
        let inst = |v: V| match v {
            V::Inst(i) => Some(&self.insts[i as usize]),
            _ => None,
        };
        let r = &self.insts[i as usize];
        let Op::Select(c, zero, m) = r.op else {
            return None;
        };
        if !self.is_f32(r.ty) || self.float_k(zero).map(f32::to_bits) != Some(0) {
            return None;
        }
        let Op::Bin(Bin::Mul, a, b) = inst(m)?.op else {
            return None;
        };
        let Op::Cmp(pred::OEQ, x, k) = inst(c)?.op else {
            return None;
        };
        if self.float_k(k).map(f32::to_bits) != Some(0) {
            return None;
        }
        if x == a {
            Some((m, a, b))
        } else if x == b {
            Some((m, b, a))
        } else {
            None
        }
    }

    /// [`FPCLASS`]: one walk over the blocks, each after those that
    /// dominate it, noting each float's classes/interval and rewriting
    /// legacy multiplies, `max_min` zero-sign wrappers, `fract` clamps,
    /// `is_nan_f32` checks, and impossible zero compares. Returns whether
    /// anything changed.
    pub(super) fn fold_fp_classes(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let funcs = self.float_op_funcs();
        if !funcs.iter().any(|&f| f != FloatFn::Other)
            && !self
                .insts
                .iter()
                .any(|i| matches!(i.op, Op::Select(..) | Op::Cmp(..)) && self.is_f32(i.ty))
        {
            return false;
        }
        let sensitive = self.compute_zero_sign_sensitive(&funcs);
        let tree = self.dominator_tree();
        let n = self.insts.len();
        // Flat CSR index of whether every reached use of an instruction floors NaN -> >= +0.0
        // (`FMax(x, k >= +0.0)` or `Saturate(x)`), for `A-40` floored-reader legacy_mul collapse.
        let mut use_count = vec![0u32; n];
        let mut floored_count = vec![0u32; n];
        let is_floor_use = |inst_id: u32, operand: V| -> bool {
            let Op::Call(fn_id, ref args) = self.insts[inst_id as usize].op else {
                return false;
            };
            match funcs[fn_id as usize] {
                FloatFn::Unary => {
                    args.len() == 2
                        && self.int_k(args[0]) == Some((32, 7)) // Saturate
                        && args[1] == operand
                }
                FloatFn::Binary => {
                    if args.len() != 3 || self.int_k(args[0]) != Some((32, 35)) {
                        return false;
                    }
                    let ok_floor = |k: V| {
                        self.float_k(k)
                            .is_some_and(|v| v.to_bits() == 0 || (v.is_finite() && v > 0.0))
                    };
                    (args[1] == operand && ok_floor(args[2]))
                        || (args[2] == operand && ok_floor(args[1]))
                }
                _ => false,
            }
        };
        for &b in &tree.order {
            for &p in &self.blocks[b].phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(u) = v {
                        use_count[u as usize] = use_count[u as usize].saturating_add(1);
                    }
                });
            }
            for &id in &self.blocks[b].body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        use_count[u as usize] = use_count[u as usize].saturating_add(1);
                        if is_floor_use(id, v) {
                            floored_count[u as usize] = floored_count[u as usize].saturating_add(1);
                        }
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), ..)) = self.blocks[b].term {
                use_count[u as usize] = use_count[u as usize].saturating_add(1);
            }
        }
        let all_users_floor = |id: u32| -> bool {
            let uc = use_count[id as usize];
            uc > 0 && uc == floored_count[id as usize]
        };
        let mut infos: Vec<Option<FpInfo>> = vec![None; n];
        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut deferred_ops: Vec<(u32, Op)> = Vec::new();
        let mut deferred_repl: Vec<(usize, u32, V)> = Vec::new();
        let mut changed = false;
        for &b in &tree.order {
            for k in 0..self.blocks[b].phis.len() {
                let p = self.blocks[b].phis[k];
                map_operands(&mut self.insts[p as usize].op, |v| resolve(&repl, v));
                if self.is_f32(self.insts[p as usize].ty) {
                    infos[p as usize] = Some(self.fp_info_inst(&infos, p, &funcs));
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| resolve(&repl, v));
                // 1. 2-operand legacy multiply.
                if let Some((m, ops, cmps)) = self.legacy_mul_parts(i) {
                    let [ca, cb] = ops.map(|v| self.fp_info(&infos, v).class);
                    match legacy_mul_rewrite_ex(ca, cb, sensitive[i as usize]) {
                        Some(LegacyMul::Plain) => {
                            repl[i as usize] = Some(m);
                            changed = true;
                            continue;
                        }
                        _ if !sensitive[i as usize]
                            && (ca | cb) & fpc::DEN == 0
                            && all_users_floor(i) =>
                        {
                            repl[i as usize] = Some(m);
                            changed = true;
                            continue;
                        }
                        Some(LegacyMul::GuardOf(k)) => {
                            if let Op::Select(z, _, _) = &mut self.insts[i as usize].op {
                                if *z != cmps[k] {
                                    *z = cmps[k];
                                    changed = true;
                                }
                            }
                        }
                        None => {}
                    }
                }
                // 2. 1-operand legacy multiply (left after M3 or lowered with 1 guard).
                else if let Some((m, x, y)) = self.legacy_mul_single_parts(i) {
                    let (cx, cy) = (self.fp_info(&infos, x).class, self.fp_info(&infos, y).class);
                    if legacy_mul_single_plain(cx, cy, sensitive[i as usize])
                        || (!sensitive[i as usize]
                            && (cx | cy) & fpc::DEN == 0
                            && all_users_floor(i))
                    {
                        repl[i as usize] = Some(m);
                        changed = true;
                        continue;
                    }
                }
                // 3. `max_min` zero-sign fixup (general 2-variable form).
                else if let Some((mm, a, b)) = self.max_min_parts(i, &funcs) {
                    let (ca, cb) = (self.fp_info(&infos, a).class, self.fp_info(&infos, b).class);
                    let no_zero =
                        ca & (fpc::ZERO | fpc::DEN) == 0 || cb & (fpc::ZERO | fpc::DEN) == 0;
                    let no_nzero = (ca | cb) & (fpc::NZERO | fpc::NDEN) == 0;
                    let no_pzero = (ca | cb) & (fpc::PZERO | fpc::PDEN) == 0;
                    if !sensitive[i as usize] || no_zero || no_nzero || no_pzero {
                        repl[i as usize] = Some(mm);
                        changed = true;
                        continue;
                    }
                }
                // 4. `max_min` constant-zero sign fixup (`& 0x7fffffff` / `| 0x80000000`).
                else if let Some((mm, a, is_max)) = self.max_min_k_parts(i, &funcs) {
                    let ca = self.fp_info(&infos, a).class;
                    let redundant = if is_max {
                        ca & (fpc::NZERO | fpc::NDEN) == 0
                    } else {
                        ca & (fpc::PZERO | fpc::PDEN) == 0
                    };
                    if !sensitive[i as usize] || redundant {
                        repl[i as usize] = Some(mm);
                        changed = true;
                        continue;
                    }
                }
                // 5. `fract` tiny-negative clamp (`select(frc >= 1.0, 0x3f7fffff, frc)`).
                else if let Some((frc, a)) = self.fract_parts(i, &funcs) {
                    let ca = self.fp_info(&infos, a).class;
                    if ca & (fpc::NZERO | fpc::NDEN | fpc::NNORM | fpc::NINF) == 0 {
                        repl[i as usize] = Some(frc);
                        changed = true;
                        continue;
                    }
                }
                // 6. `is_nan_f32` (`(bitcast(x) & 0x7fffffff) > 0x7f800000`, incl. `med3`).
                else if let Some(x) = self.is_nan_check_operand(i) {
                    if self.fp_info(&infos, x).class & fpc::NAN == 0 {
                        repl[i as usize] = Some(self.bool(false));
                        changed = true;
                        continue;
                    }
                }
                // 7. `fcmp oeq/one x, ±0.0`: impossible zero test or `select(c, nz_norm, ±0.0)`
                //    collapse (`A-40`: `select(c, nz, 0.0) == 0.0 -> !c`).
                else if let Op::Cmp(p @ (pred::OEQ | pred::ONE), lhs, rhs) =
                    self.insts[i as usize].op
                {
                    let is_any_zero = |x: V| self.float_k(x).is_some_and(|k| k == 0.0);
                    let tested = if is_any_zero(rhs) {
                        Some(lhs)
                    } else if is_any_zero(lhs) {
                        Some(rhs)
                    } else {
                        None
                    };
                    if let Some(v) = tested {
                        let vc = self.fp_info(&infos, v).class;
                        if p == pred::OEQ && vc & !fpc::NONZERO == 0 {
                            repl[i as usize] = Some(self.bool(false));
                            changed = true;
                            continue;
                        }
                        if let V::Inst(si) = v
                            && let Op::Select(c, t, f) = self.insts[si as usize].op
                        {
                            let allow_mask = if p == pred::OEQ {
                                fpc::NONZERO
                            } else {
                                fpc::NONZERO & !fpc::NAN
                            };
                            let nz = |x: V| self.fp_info(&infos, x).class & !allow_mask == 0;
                            if nz(t) && is_any_zero(f) {
                                if p == pred::OEQ {
                                    let t_k = self.bool(true);
                                    // Defer in-place op mutation until after `legacy_mul_parts`
                                    // inspects downstream users in this same pass (`A-40`).
                                    deferred_ops.push((i, Op::Bin(Bin::Xor, c, t_k)));
                                    changed = true;
                                } else {
                                    repl[i as usize] = Some(c);
                                    changed = true;
                                    continue;
                                }
                            } else if is_any_zero(t) && nz(f) {
                                if p == pred::OEQ {
                                    deferred_repl.push((b, i, c));
                                    changed = true;
                                } else {
                                    let t_k = self.bool(true);
                                    deferred_ops.push((i, Op::Bin(Bin::Xor, c, t_k)));
                                    changed = true;
                                }
                            }
                        }
                    }
                }

                if self.is_f32(self.insts[i as usize].ty) {
                    infos[i as usize] = Some(self.fp_info_inst(&infos, i, &funcs));
                }
                kept.push(i);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                self.blocks[b].term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        if !changed {
            return false;
        }
        for (id, op) in deferred_ops {
            self.insts[id as usize].op = op;
        }
        for (blk_idx, id, target) in deferred_repl {
            repl[id as usize] = Some(target);
            self.blocks[blk_idx].body.retain(|&x| x != id);
        }
        // Joins and branch terminators may read values rewritten or deferred above.
        let (blocks, insts) = (&mut self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        true
    }
}

#[cfg(test)]
mod fpclass_tests {
    use super::*;
    use std::collections::{BTreeMap, HashMap};

    /// Exhaustive verification of `legacy_mul_rewrite_ex` and
    /// `legacy_mul_single_plain` across every pair of the 10 float classes
    /// and all 4 host denormal-flush combinations.
    #[test]
    fn fpclass_extended_legacy_mul_is_sound_across_all_classes() {
        let reps: [f32; 20] = [
            0.0,
            -0.0,
            f32::from_bits(1),
            f32::from_bits(0x007f_ffff),
            f32::from_bits(0x8000_0001),
            f32::from_bits(0x807f_ffff),
            f32::MIN_POSITIVE,
            1.0,
            2.5,
            f32::MAX,
            -f32::MIN_POSITIVE,
            -1.0,
            -2.5,
            -f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc0_0000),
            f32::from_bits(0x7fc0_0001),
            f32::from_bits(0xffc0_0000),
            f32::from_bits(0xffc0_0001),
        ];
        let flush = |x: f32, on: bool| {
            if on && x.is_subnormal() {
                f32::from_bits(x.to_bits() & 0x8000_0000)
            } else {
                x
            }
        };
        let eq_zero = |x: f32, fc: bool| flush(x, fc) == 0.0;
        let mul = |a: f32, b: f32, fm: bool| flush(flush(a, fm) * flush(b, fm), fm);
        let same_bits = |x: f32, y: f32, sensitive: bool| -> bool {
            if x.is_nan() && y.is_nan() {
                return true;
            }
            if !sensitive && x == 0.0 && y == 0.0 {
                return true;
            }
            x.to_bits() == y.to_bits()
        };
        let by_class: [Vec<f32>; 10] = std::array::from_fn(|bit| {
            reps.iter()
                .copied()
                .filter(|x| fp_class_of_bits(x.to_bits()) == 1 << bit)
                .collect()
        });
        for sensitive in [true, false] {
            for ca in 0..10usize {
                for cb in 0..10usize {
                    let (ma, mb) = (1u16 << ca, 1u16 << cb);
                    if let Some(rw) = legacy_mul_rewrite_ex(ma, mb, sensitive) {
                        for fc in [false, true] {
                            for fm in [false, true] {
                                for &a in &by_class[ca] {
                                    for &b in &by_class[cb] {
                                        let want = if eq_zero(a, fc) || eq_zero(b, fc) {
                                            0.0f32
                                        } else {
                                            mul(a, b, fm)
                                        };
                                        let got = match rw {
                                            LegacyMul::Plain => mul(a, b, fm),
                                            LegacyMul::GuardOf(0) => {
                                                if eq_zero(a, fc) { 0.0 } else { mul(a, b, fm) }
                                            }
                                            LegacyMul::GuardOf(1) => {
                                                if eq_zero(b, fc) { 0.0 } else { mul(a, b, fm) }
                                            }
                                            _ => unreachable!(),
                                        };
                                        assert!(
                                            same_bits(want, got, sensitive),
                                            "mismatch sens={sensitive} fc={fc} fm={fm} a={a:e} b={b:e} want={want:e} got={got:e}"
                                        );
                                    }
                                }
                            }
                        }
                    }
                    if legacy_mul_single_plain(ma, mb, sensitive) {
                        for fc in [false, true] {
                            for fm in [false, true] {
                                for &a in &by_class[ca] {
                                    for &b in &by_class[cb] {
                                        let want = if eq_zero(a, fc) { 0.0f32 } else { mul(a, b, fm) };
                                        let got = mul(a, b, fm);
                                        assert!(
                                            same_bits(want, got, sensitive),
                                            "single mismatch sens={sensitive} fc={fc} fm={fm} a={a:e} b={b:e} want={want:e} got={got:e}"
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn fpclass_binary_and_unary_intervals_hold_for_samples() {
        let samples: [f32; 12] = [
            0.0, -0.0, 1e-40, -1e-40, 1e-10, -1e-10, 0.5, -0.5, 1.0, -1.0, 100.0, -100.0,
        ];
        for &a in &samples {
            let ia = FpInfo::from_bits(a.to_bits());
            for &b in &samples {
                let ib = FpInfo::from_bits(b.to_bits());
                let add = fp_add_info(ia, ib);
                let s = a + b;
                assert!(
                    fp_class_of_bits(s.to_bits()) & add.class != 0,
                    "add class missing for {a} + {b} = {s}"
                );
                if add.is_finite() {
                    assert!(s >= add.lo && s <= add.hi, "add interval failed for {a}+{b}={s} not in {:?}", (add.lo, add.hi));
                }
                let mul = fp_mul_info(ia, ib, false);
                let p = a * b;
                assert!(
                    fp_class_of_bits(p.to_bits()) & mul.class != 0,
                    "mul class missing for {a} * {b} = {p}"
                );
                if mul.is_finite() {
                    assert!(p >= mul.lo && p <= mul.hi, "mul interval failed for {a}*{b}={p} not in {:?}", (mul.lo, mul.hi));
                }
            }
            for op in [23u64, 25, 26, 27, 28, 29] {
                let r = fp_unary_info(op, ia);
                let y = match op {
                    23 => a.log2(),
                    25 => 1.0 / a.sqrt(),
                    26 => a.round_ties_even(),
                    27 => a.floor(),
                    28 => a.ceil(),
                    29 => a.trunc(),
                    _ => unreachable!(),
                };
                assert!(
                    fp_class_of_bits(y.to_bits()) & r.class != 0,
                    "unary {op} class missing for {a} -> {y} (class={:#x})",
                    r.class
                );
            }
        }
    }

    /// The guard sites of the lowering's float rules left in a program, from
    /// its `-print-module` text.
    #[derive(Debug, Default, Clone, Copy)]
    struct Sites {
        insts: usize,
        legacy2: usize,
        legacy1: usize,
        max_min: usize,
        max_min_k: usize,
        fract: usize,
        med3: usize,
    }

    impl std::ops::AddAssign for Sites {
        fn add_assign(&mut self, o: Self) {
            self.insts += o.insts;
            self.legacy2 += o.legacy2;
            self.legacy1 += o.legacy1;
            self.max_min += o.max_min;
            self.max_min_k += o.max_min_k;
            self.fract += o.fract;
            self.med3 += o.med3;
        }
    }

    /// What defines a value, in a word: the opcode, a `dx.op` call's name
    /// and opcode, or `const`.
    fn kind(defs: &HashMap<&str, &str>, v: &str) -> String {
        let Some(d) = defs.get(v.trim_end_matches(',')) else { return "const".into() };
        if let Some(at) = d.find('@') {
            let name: String = d[at + 1..].chars().take_while(|&c| c != '(').collect();
            let op: String = d[at..].split("(i32 ").nth(1).unwrap_or("").chars().take_while(char::is_ascii_digit).collect();
            return format!("{}:{op}", name.trim_start_matches("dx.op."));
        }
        let w: Vec<&str> = d.split_whitespace().take(2).collect();
        match w[0] {
            "bitcast" | "fcmp" | "icmp" => w.join(" "),
            _ => w[0].into(),
        }
    }

    fn sites(text: &str, operands: &mut BTreeMap<String, usize>) -> Sites {
        let mut s = Sites::default();
        let mut defs: HashMap<&str, &str> = HashMap::new();
        let mut lines = Vec::new();
        for line in text.lines() {
            let t = line.trim_start();
            if !line.starts_with("  ") || t.starts_with(';') || t.is_empty() {
                continue;
            }
            s.insts += 1;
            if let Some((name, rhs)) = t.split_once(" = ") {
                defs.insert(name, rhs);
                lines.push(rhs);
            }
        }
        let def = |v: &str| defs.get(v.trim_end_matches(',')).copied().unwrap_or("");
        let is_max_min = |d: &str| d.contains("@dx.op.binary.f32(i32 35,") || d.contains("@dx.op.binary.f32(i32 36,");
        for rhs in lines {
            let w: Vec<&str> = rhs.split_whitespace().collect();
            if w.first() == Some(&"bitcast") && w.get(1) == Some(&"i32") {
                let x = def(w[2]);
                if (x.starts_with("and i32") && x.ends_with(", 2147483647")) || (x.starts_with("or i32") && x.ends_with(", -2147483648")) {
                    let y = x.split_whitespace().nth(2).unwrap_or("");
                    let y = def(y);
                    if y.starts_with("bitcast float") && is_max_min(def(y.split_whitespace().nth(2).unwrap_or(""))) {
                        s.max_min_k += 1;
                    }
                }
            }
            // select i1 %c, float T, float F
            if w.len() != 7 || w[0] != "select" || w[3] != "float" || w[5] != "float" {
                continue;
            }
            let (c, t, f) = (def(w[2]), w[4].trim_end_matches(','), w[6]);
            if t == "0.000000e+00" && def(f).starts_with("fmul ") {
                let two = c.starts_with("or i1");
                if two {
                    s.legacy2 += 1;
                } else if c.starts_with("fcmp oeq") {
                    s.legacy1 += 1;
                } else {
                    continue;
                }
                let m: Vec<&str> = def(f).split_whitespace().collect();
                for v in [m[2], m[3]] {
                    *operands.entry(format!("{}{}", if two { "2 " } else { "1 " }, kind(&defs, v))).or_default() += 1;
                }
            } else if def(t).starts_with("bitcast i32") && is_max_min(def(f)) {
                s.max_min += 1;
                let m = def(f);
                let args: Vec<&str> = m.split(", float ").skip(1).map(|a| a.trim_end_matches(')')).collect();
                for v in args {
                    *operands.entry(format!("mm {}", kind(&defs, v))).or_default() += 1;
                }
            } else if c.starts_with("fcmp oge") && def(f).contains("@dx.op.unary.f32(i32 22,") {
                s.fract += 1;
                let a = def(f).split(", float ").nth(1).unwrap_or("").trim_end_matches(')').to_owned();
                *operands.entry(format!("fract {}", kind(&defs, &a))).or_default() += 1;
            } else if c.starts_with("or i1") && def(c.split_whitespace().nth(3).unwrap_or("")).ends_with(", 2139095040") {
                s.med3 += 1;
            }
        }
        s
    }

    const CORPUS: &str = "created-shaders.bin";
    const HOT: [&str; 15] = [
        "adc5c689b0552cc2", "64ea0f3428db6a24", "df4b2c7798c14c90", "d9fcb8a4425fc59b", "89a622617919c92a",
        "6539386abadf88c7", "776d835da5ffa646", "a6a6702e5c2a8ba9", "43fc2af1f70920f1", "34fb51b8a0312e82",
        "940c2635dc1312f4", "922e1d0ee1e19a85", "2dc364df5d3278b8", "df11dcd012cd7382", "f0c91b4d2578f5bf",
    ];

    /// The distinct shaders of the catalog `bytes` (`created-shaders.bin`)
    /// the corpus audits translate, by hash: the hot spots and a stride's
    /// sample (300) of the rest.
    fn chosen(bytes: &[u8]) -> Vec<(String, &[u8])> {
        let Some(mut rest) = bytes.strip_prefix(b"VICPSHD1") else { panic!("not a shader catalog") };
        let mut seen = std::collections::HashSet::new();
        let mut unique = Vec::new();
        while let Some((len, tail)) = rest.split_first_chunk::<4>() {
            let Some((c, tail)) = tail.split_at_checked(u32::from_le_bytes(*len) as usize) else { break };
            let h = blake3::hash(c).to_hex()[..16].to_owned();
            if seen.insert(h.clone()) {
                unique.push((h, c));
            }
            rest = tail;
        }
        let stride = (unique.len() / 300).max(1);
        unique.into_iter().enumerate().filter(|(i, (h, _))| HOT.contains(&h.as_str()) || i % stride == 0).map(|(_, x)| x).collect()
    }

    /// The guard sites left in real shaders (`created-shaders.bin`), the
    /// hot spots and a stride's sample (300) of the rest, each translation
    /// validated by `dxil.dll`. Run with `LARP_NV_FAST_FLOAT=0`.
    #[test]
    #[ignore = "reads a local shader corpus; run by hand"]
    fn fpclass_corpus_audit() {
        use crate::emit::validator::Validator;
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};
        let Ok(bytes) = std::fs::read(CORPUS) else {
            eprintln!("no corpus: skipped");
            return;
        };
        let chosen = chosen(&bytes);
        let next = AtomicUsize::new(0);
        let rows = Mutex::new(Vec::new());
        let operands = Mutex::new(BTreeMap::new());
        std::thread::scope(|scope| {
            for _ in 0..12 {
                scope.spawn(|| {
                    crate::emit::set_host_nvidia(true);
                    crate::emit::set_host_max_wave(32);
                    let mut val = Validator::load(Validator::default_path().as_deref()).expect("dxil.dll");
                    let mut ops = BTreeMap::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some((hash, c)) = chosen.get(i) else { break };
                        let Ok(shader) = crate::emit::translate(c) else { continue };
                        let mut container = shader.dxil.clone();
                        let text = crate::emit::dxc_opt::disassemble_dxil(&container).unwrap_or_default();
                        let s = sites(&text, &mut ops);
                        let valid = val.validate(&mut container);
                        rows.lock().unwrap().push((hash.clone(), s, valid.is_ok()));
                    }
                    let mut all = operands.lock().unwrap();
                    for (k, n) in ops {
                        *all.entry(k).or_insert(0) += n;
                    }
                });
            }
        });
        let mut rows = rows.into_inner().unwrap();
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        let mut total = Sites::default();
        let mut valid = 0;
        for (h, s, ok) in &rows {
            total += *s;
            valid += usize::from(*ok);
            if HOT.contains(&h.as_str()) {
                eprintln!("hot {h}: {s:?} valid {ok}");
            }
        }
        eprintln!("shaders {} (chosen {}), valid {valid}", rows.len(), chosen.len());
        eprintln!("total {total:?}");
        let mut ops: Vec<_> = operands.into_inner().unwrap().into_iter().collect();
        ops.sort_by(|a, b| b.1.cmp(&a.1));
        for (k, n) in ops.iter().take(60) {
            eprintln!("  {n:7} {k}");
        }
        if let Ok(p) = std::env::var("FPCLASS_AUDIT_OUT") {
            let lines: Vec<String> = rows.iter().map(|(h, s, ok)| format!("{h} {s:?} {ok}")).collect();
            std::fs::write(p, lines.join("\n")).unwrap();
        }
    }

    /// What `RANGE` and the load passes leave in
    /// a program, from its `-print-module` text.
    #[derive(Debug, Default, Clone, Copy)]
    struct Loads {
        insts: usize,
        blocks: usize,
        /// `shader.rs` `op`'s clamp below 2^31: `umin(x, 0x7fff_ffc0)`.
        clamps: usize,
        /// Every `icmp ult`, and those of a sum with one of its own terms
        /// (`lower.rs` `shifted`'s wrap guard).
        ult: usize,
        wrap_guards: usize,
        /// `rawBufferLoad`s by the lanes their mask asks: 1, 2, 3, 4.
        raw: [usize; 4],
        cbuffer: usize,
    }

    impl std::ops::AddAssign for Loads {
        fn add_assign(&mut self, o: Self) {
            self.insts += o.insts;
            self.blocks += o.blocks;
            self.clamps += o.clamps;
            self.ult += o.ult;
            self.wrap_guards += o.wrap_guards;
            for (a, b) in self.raw.iter_mut().zip(o.raw) {
                *a += b;
            }
            self.cbuffer += o.cbuffer;
        }
    }

    fn loads(text: &str) -> Loads {
        let mut s = Loads::default();
        let mut adds: HashMap<&str, (&str, &str)> = HashMap::new();
        let mut ults = Vec::new();
        for line in text.lines() {
            let t = line.trim_start();
            if line.starts_with("define ") {
                s.blocks += 1;
                continue;
            }
            if line.starts_with("; <label>:")
                || (!line.starts_with(' ') && !line.starts_with(';') && line.split_whitespace().next().is_some_and(|w| w.ends_with(':')))
            {
                s.blocks += 1;
                continue;
            }
            if !line.starts_with("  ") || t.starts_with(';') || t.is_empty() {
                continue;
            }
            s.insts += 1;
            let Some((name, rhs)) = t.split_once(" = ") else { continue };
            let rhs = rhs.split(", !").next().unwrap_or(rhs);
            if let Some(ops) = rhs.strip_prefix("add ").and_then(|r| r.split_once(' ')).map(|(_, r)| r)
                && let Some((a, b)) = ops.split_once(", ")
            {
                adds.insert(name, (a.trim(), b.trim()));
            } else if let Some(ops) = rhs.strip_prefix("icmp ult ").and_then(|r| r.split_once(' ')).map(|(_, r)| r)
                && let Some((a, b)) = ops.split_once(", ")
            {
                s.ult += 1;
                ults.push((a.trim(), b.trim()));
            } else if rhs.contains("@dx.op.binary.i32(i32 40,") && rhs.trim_end().ends_with("i32 2147483584)") {
                s.clamps += 1;
            } else if rhs.contains("@dx.op.rawBufferLoad.") {
                let lanes = rhs
                    .rsplit_once(" i8 ")
                    .and_then(|(_, m)| m.split(',').next()?.trim().parse::<u32>().ok())
                    .map_or(1, |m| (32 - (m & 15).leading_zeros()).max(1));
                s.raw[lanes as usize - 1] += 1;
            } else if rhs.contains("@dx.op.cbufferLoadLegacy.") {
                s.cbuffer += 1;
            }
        }
        for (a, b) in ults {
            let over = |sum: &str, term: &str| adds.get(sum).is_some_and(|&(x, y)| x == term || y == term);
            if over(a, b) || over(b, a) {
                s.wrap_guards += 1;
            }
        }
        s
    }

    /// The census of [`Loads`] over the corpus of [`fpclass_corpus_audit`],
    /// each translation validated by `dxil.dll`. Run with
    /// `LARP_NV_FAST_FLOAT=0 LARP_DXC_OPT=0`.
    #[test]
    #[ignore = "reads a local shader corpus; run by hand"]
    fn loads_corpus_audit() {
        use crate::emit::validator::Validator;
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};
        let Ok(bytes) = std::fs::read(CORPUS) else {
            eprintln!("no corpus: skipped");
            return;
        };
        let chosen = chosen(&bytes);
        let next = AtomicUsize::new(0);
        let rows = Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for _ in 0..12 {
                scope.spawn(|| {
                    crate::emit::set_host_nvidia(true);
                    crate::emit::set_host_max_wave(32);
                    let mut val = Validator::load(Validator::default_path().as_deref()).expect("dxil.dll");
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some((hash, c)) = chosen.get(i) else { break };
                        let Ok(shader) = crate::emit::translate(c) else { continue };
                        let mut container = shader.dxil.clone();
                        let text = crate::emit::dxc_opt::disassemble_dxil(&container).unwrap_or_default();
                        let s = loads(&text);
                        // Each program's text, to read what is left.
                        if let Ok(dir) = std::env::var("LOADS_AUDIT_DUMP") {
                            std::fs::write(std::path::Path::new(&dir).join(format!("{hash}.ll")), &text).unwrap();
                        }
                        let valid = val.validate(&mut container);
                        rows.lock().unwrap().push((hash.clone(), s, valid.is_ok()));
                    }
                });
            }
        });
        let mut rows = rows.into_inner().unwrap();
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        let mut total = Loads::default();
        let mut valid = 0;
        for (h, s, ok) in &rows {
            total += *s;
            valid += usize::from(*ok);
            if HOT.contains(&h.as_str()) {
                eprintln!("hot {h}: {s:?} valid {ok}");
            }
        }
        eprintln!("shaders {} (chosen {}), valid {valid}", rows.len(), chosen.len());
        eprintln!("total {total:?}");
        if let Ok(p) = std::env::var("LOADS_AUDIT_OUT") {
            let lines: Vec<String> = rows.iter().map(|(h, s, ok)| format!("{h} {s:?} {ok}")).collect();
            std::fs::write(p, lines.join("\n")).unwrap();
        }
    }

    #[test]
    fn a40_floored_reader_and_select_zero_test_simplify() {
        use crate::emit::shader::Shader;

        // 1. Floored-reader legacy_mul collapse when operands have no denorms and user is Saturate.
        {
            let mut s = Shader::new(false);
            let b = s.entry;
            let (f32t, i32t, voidt) = (s.t.f32, s.t.i32, s.t.void);
            let z_f = s.m.f32(0.0f32.to_bits());
            let srv = s.root_srv_handle(0);
            let (k0, undef, mask, align) = (s.m.i32(0), s.m.undef(i32t), s.m.i8(3), s.m.i32(4));
            let res_ty = s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
            let ld = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, res_ty, 139, &[srv, k0, undef, mask, align]);
            let raw_a = s.m.extract(b, ld, 0);
            let raw_b = s.m.extract(b, ld, 1);
            // `a` is `PZERO | PNORM | NNORM` (NO_DEN) and `b_val` is `PZERO | PINF` (NO_DEN).
            // `legacy_mul_rewrite_ex` returns `None`, so only the floored `Saturate` rule drops `leg`.
            let a = s.m.cast(b, Cast::SiToFp, raw_a, f32t);
            let cond = s.m.cmp(b, pred::NE, raw_b, k0);
            let inf_f = s.m.f32(f32::INFINITY.to_bits());
            let b_val = s.m.select(b, cond, inf_f, z_f);
            let za = s.m.cmp(b, pred::OEQ, a, z_f);
            let zb = s.m.cmp(b, pred::OEQ, b_val, z_f);
            let z = s.m.bin(b, Bin::Or, za, zb);
            let prod = s.m.bin(b, Bin::Mul, a, b_val);
            let leg = s.m.select(b, z, z_f, prod);
            let sat = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[leg]);
            let bits = s.m.cast(b, Cast::FpToUi, sat, i32t);
            let uav = s.root_uav_handle(0);
            s.op(b, "rawBufferStore.i32", Attr::NoUnwind, voidt, 140, &[uav, k0, undef, bits, bits, bits, bits, mask, align]);
            s.m.terminate(b, Term::Ret);
            let V::Inst(leg_id) = leg else { unreachable!() };
            assert!(s.m.fold_fp_classes());
            assert!(s.m.verify().is_ok());
            assert!(
                !s.m.blocks[b].body.contains(&leg_id),
                "floored Saturate consumer must eliminate NO_DEN legacy_mul guard"
            );
        }

        // 2. `fcmp oeq(select(c, nz_norm, ±0.0), 0.0) -> xor(c, true)` and `one -> c`.
        {
            let mut s = Shader::new(false);
            let b = s.entry;
            let (_f32t, i32t, voidt) = (s.t.f32, s.t.i32, s.t.void);
            let z_f = s.m.f32(0.0f32.to_bits());
            let one_f = s.m.f32(1.0f32.to_bits());
            let srv = s.root_srv_handle(0);
            let (k0, undef, mask, align) = (s.m.i32(0), s.m.undef(i32t), s.m.i8(1), s.m.i32(4));
            let res_ty = s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
            let ld = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, res_ty, 139, &[srv, k0, undef, mask, align]);
            let x = s.m.extract(b, ld, 0);
            let cond = s.m.cmp(b, pred::NE, x, k0);
            let sel = s.m.select(b, cond, one_f, z_f);
            let eq0 = s.m.cmp(b, pred::OEQ, sel, z_f);
            let ne0 = s.m.cmp(b, pred::ONE, sel, z_f);
            let eq_i = s.m.cast(b, Cast::ZExt, eq0, i32t);
            let ne_i = s.m.cast(b, Cast::ZExt, ne0, i32t);
            let uav = s.root_uav_handle(0);
            s.op(b, "rawBufferStore.i32", Attr::NoUnwind, voidt, 140, &[uav, k0, undef, eq_i, ne_i, eq_i, ne_i, mask, align]);
            s.m.terminate(b, Term::Ret);
            let V::Inst(eq_id) = eq0 else { unreachable!() };
            let V::Inst(ne_id) = ne0 else { unreachable!() };
            assert!(s.m.fold_fp_classes());
            assert!(s.m.verify().is_ok());
            assert!(matches!(s.m.insts[eq_id as usize].op, Op::Bin(Bin::Xor, c, _) if c == cond));
            assert!(!s.m.blocks[b].body.contains(&ne_id));
        }
    }
}
