//! Sound float-value fact propagation (`Mangrove` `legacy.rs`) consumed by
//! [`super::spec::Module::prove_maxmin_fixes`].

use std::collections::HashMap;

use super::{Bin, Cast, Const, Module, Op, TypeDef, V};

/// What is known of a float value for every input of the program.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Fact {
    /// Never an infinity or a NaN.
    pub finite: bool,
    /// The sign bit is clear for every value but a NaN (`+0` to `+infinity`).
    pub pos: bool,
    /// Never a denormal.
    pub no_denorm: bool,
    /// Never `-0.0`.
    pub plus_zero: bool,
    /// Never a zero or a denormal (never compares equal to zero on any host).
    pub nonzero: bool,
    /// Where `finite`: an upper bound on the magnitude.
    pub max: f64,
}

impl Fact {
    pub(crate) const UNKNOWN: Fact = Fact {
        finite: false,
        pos: false,
        no_denorm: false,
        plus_zero: false,
        nonzero: false,
        max: f64::INFINITY,
    };

    fn meet(self, o: Fact) -> Fact {
        Fact {
            finite: self.finite && o.finite,
            pos: self.pos && o.pos,
            no_denorm: self.no_denorm && o.no_denorm,
            plus_zero: self.plus_zero && o.plus_zero,
            nonzero: self.nonzero && o.nonzero,
            max: self.max.max(o.max),
        }
    }

    /// The fact of the float with these IEEE-754 bits.
    pub(crate) fn of_bits(bits: u32) -> Fact {
        let x = f32::from_bits(bits);
        let exp = (bits >> 23) & 0xFF;
        let mant = bits & 0x7F_FFFF;
        Fact {
            finite: x.is_finite(),
            pos: (bits >> 31) == 0 && !x.is_nan(),
            no_denorm: exp != 0 || mant == 0,
            plus_zero: bits != 0x8000_0000,
            nonzero: exp != 0,
            max: f64::from(x.abs()),
        }
    }

    fn bounded(max: f64) -> (bool, f64) {
        if max.is_finite() && max <= f64::from(f32::MAX) {
            (true, max)
        } else {
            (false, f64::INFINITY)
        }
    }
}

const FABS: i64 = 6;
const SATURATE: i64 = 7;
const COS: i64 = 12;
const SIN: i64 = 13;
const EXP: i64 = 21;
const FRC: i64 = 22;
const LOG: i64 = 23;
const SQRT: i64 = 24;
const FMAX: i64 = 35;
const FMIN: i64 = 36;
const FMAD: i64 = 46;

impl Module {
    fn legacy_is_float(&self, v: V) -> bool {
        self.types[self.type_of(v).0 as usize] == TypeDef::Float
    }

    fn legacy_float_bits(&self, v: V) -> Option<u32> {
        let V::Const(c) = v else { return None };
        match self.consts[c as usize].1 {
            Const::Float(bits) => Some(bits),
            _ => None,
        }
    }

    fn legacy_dx_op(&self, f: u32, args: &[V]) -> Option<i64> {
        if !self.funcs[f as usize].name.starts_with("dx.op.") {
            return None;
        }
        let V::Const(c) = *args.first()? else { return None };
        match self.consts[c as usize].1 {
            Const::Int(k) => Some(k),
            _ => None,
        }
    }

    /// The sound [`Fact`] of float value `v`.
    pub(crate) fn fact(&self, v: V, memo: &mut HashMap<V, Fact>, depth: u32) -> Fact {
        if let Some(bits) = self.legacy_float_bits(v) {
            return Fact::of_bits(bits);
        }
        let V::Inst(i) = v else { return Fact::UNKNOWN };
        if let Some(f) = memo.get(&v) {
            return *f;
        }
        if depth > 48 {
            return Fact::UNKNOWN;
        }
        memo.insert(v, Fact::UNKNOWN);
        let f = self.fact_of(i, memo, depth + 1);
        memo.insert(v, f);
        f
    }

    fn fact_of(&self, i: u32, memo: &mut HashMap<V, Fact>, depth: u32) -> Fact {
        let u = Fact::UNKNOWN;
        let inst = &self.insts[i as usize];
        match &inst.op {
            Op::Cast(Cast::UiToFp, _) => Fact {
                finite: true,
                pos: true,
                no_denorm: true,
                plus_zero: true,
                nonzero: false,
                max: 4_294_967_296.0,
            },
            Op::Cast(Cast::SiToFp, _) => Fact {
                finite: true,
                pos: false,
                no_denorm: true,
                plus_zero: true,
                nonzero: false,
                max: 2_147_483_648.0,
            },
            Op::Cast(Cast::Bitcast, x) => {
                if let V::Const(c) = *x
                    && let Const::Int(k) = self.consts[c as usize].1
                {
                    return Fact::of_bits(k as u32);
                }
                if let V::Inst(y) = *x
                    && let Op::Bin(Bin::And, p, q) = self.insts[y as usize].op
                    && let Some((_, k)) = self.int_k(q).or_else(|| self.int_k(p))
                {
                    let k = k as u32;
                    let pos = (k >> 31) == 0;
                    let (finite, max) = if k < 0x7F80_0000 {
                        (true, f64::from(f32::from_bits(k)))
                    } else {
                        (false, f64::INFINITY)
                    };
                    return Fact {
                        finite,
                        pos,
                        no_denorm: false,
                        plus_zero: pos,
                        nonzero: false,
                        max,
                    };
                }
                u
            }
            Op::Bin(Bin::Mul, a, b) if self.legacy_is_float(*a) => {
                let (x, y) = (self.fact(*a, memo, depth), self.fact(*b, memo, depth));
                let (finite, max) = if x.finite && y.finite {
                    Fact::bounded(x.max * y.max)
                } else {
                    (false, f64::INFINITY)
                };
                let pos = x.pos && y.pos;
                Fact {
                    finite,
                    pos,
                    no_denorm: false,
                    plus_zero: pos,
                    nonzero: false,
                    max,
                }
            }
            Op::Bin(Bin::Add, a, b) if self.legacy_is_float(*a) => {
                let (x, y) = (self.fact(*a, memo, depth), self.fact(*b, memo, depth));
                Self::fact_sum(x, y)
            }
            Op::Select(_, t, f) => {
                let (x, y) = (self.fact(*t, memo, depth), self.fact(*f, memo, depth));
                x.meet(y)
            }
            Op::Phi(incoming) => {
                let mut r: Option<Fact> = None;
                for &(v, _) in incoming {
                    let f = self.fact(v, memo, depth);
                    r = Some(r.map_or(f, |r| r.meet(f)));
                }
                r.unwrap_or(u)
            }
            Op::Call(f, args) => {
                let Some(op) = self.legacy_dx_op(*f, args) else {
                    return u;
                };
                let arg = |k: usize, memo: &mut HashMap<V, Fact>| {
                    args.get(k).map_or(u, |&a| self.fact(a, memo, depth))
                };
                match op {
                    FABS => {
                        let x = arg(1, memo);
                        Fact {
                            pos: true,
                            plus_zero: true,
                            ..x
                        }
                    }
                    SATURATE => Fact {
                        finite: true,
                        max: 1.0,
                        ..u
                    },
                    COS | SIN | FRC => {
                        let x = arg(1, memo);
                        Fact {
                            finite: x.finite,
                            max: if x.finite { 1.0 } else { f64::INFINITY },
                            ..u
                        }
                    }
                    EXP => {
                        let x = arg(1, memo);
                        let small = x.finite && x.max <= 126.0;
                        let (finite, max) = if small {
                            (true, x.max.exp2())
                        } else {
                            (false, f64::INFINITY)
                        };
                        Fact {
                            finite,
                            pos: true,
                            no_denorm: small,
                            plus_zero: true,
                            nonzero: small,
                            max,
                        }
                    }
                    LOG => Fact {
                        no_denorm: true,
                        plus_zero: true,
                        ..u
                    },
                    SQRT => {
                        let x = arg(1, memo);
                        Fact {
                            finite: x.finite && x.pos,
                            pos: x.pos,
                            no_denorm: x.no_denorm,
                            plus_zero: x.plus_zero,
                            nonzero: x.nonzero && x.pos,
                            max: x.max.sqrt(),
                        }
                    }
                    FMAX => {
                        let (x, y) = (arg(1, memo), arg(2, memo));
                        let floor = |a: Fact, b: Fact| a.pos && a.nonzero && a.finite && b.finite;
                        if floor(x, y) || floor(y, x) {
                            Fact {
                                finite: true,
                                pos: true,
                                no_denorm: true,
                                plus_zero: true,
                                nonzero: true,
                                max: x.max.max(y.max),
                            }
                        } else {
                            u
                        }
                    }
                    FMIN => {
                        let (x, y) = (arg(1, memo), arg(2, memo));
                        Fact {
                            finite: x.finite && y.finite,
                            pos: x.pos && y.pos,
                            no_denorm: x.no_denorm && y.no_denorm,
                            plus_zero: x.plus_zero && y.plus_zero,
                            nonzero: false,
                            max: x.max.min(y.max),
                        }
                    }
                    FMAD => {
                        let (a, b, c) = (arg(1, memo), arg(2, memo), arg(3, memo));
                        let (finite, max) = if a.finite && b.finite {
                            Fact::bounded(a.max * b.max)
                        } else {
                            (false, f64::INFINITY)
                        };
                        let pos = a.pos && b.pos;
                        let product = Fact {
                            finite,
                            pos,
                            no_denorm: false,
                            plus_zero: pos,
                            nonzero: false,
                            max,
                        };
                        Self::fact_sum(product, c)
                    }
                    _ => u,
                }
            }
            _ => u,
        }
    }

    fn fact_sum(x: Fact, y: Fact) -> Fact {
        let (finite, max) = if x.finite && y.finite {
            Fact::bounded(x.max + y.max)
        } else {
            (false, f64::INFINITY)
        };
        let pos = x.pos && y.pos;
        let no_denorm = pos && x.no_denorm && y.no_denorm;
        Fact {
            finite,
            pos,
            no_denorm,
            plus_zero: x.plus_zero || y.plus_zero,
            nonzero: no_denorm && (x.nonzero || y.nonzero),
            max,
        }
    }
}
