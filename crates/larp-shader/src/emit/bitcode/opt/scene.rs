// Contains work from Delusion (https://github.com/DelusionalWizard/Delusion, origin/experimental @ 214f32a), GPL-3.0-or-later.
//! Exact, per-program reductions for foliage and indirect lighting (`LARP_SCENE_OPT`).
//!
//! Upstream Delusion's `Module::redundant_limit` (`UMin` clamp elimination via `upper_word`)
//! is intentionally omitted here because [`Module::unsigned_max`] and
//! [`Module::simplify_integer`] in `opt.rs` strictly subsume it whenever `INT_RANGE` runs.

use super::{Cast, Const, Module, Op, V};

/// `PS_CompositeIndirectDrawBlend` (DoF composite pixel shader).
pub(crate) const COMPOSITE: u64 = 0x456f_02b5_2910_aabc;

#[cfg(test)]
thread_local! {
    static TEST_SCENE_OPT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `LARP_SCENE_OPT=1|on|true|yes` (default OFF; `Delusion` `214f32a`): enables exact
/// bit-mask primitive-index unpacking for the two foliage mesh shaders (`foliage_mesh.rs`)
/// and the NaN-preserving opposite-bound `med3` clamp for [`COMPOSITE`].
pub fn scene_opt_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_SCENE_OPT.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_SCENE_OPT").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
        })
    })
}

#[cfg(test)]
pub(super) fn with_scene_opt<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = TEST_SCENE_OPT.replace(Some(on));
    let out = f();
    TEST_SCENE_OPT.set(prev);
    out
}

impl Module {
    fn word_constant(&self, x: V) -> Option<u32> {
        self.int_k(x)
            .filter(|(n, _)| *n == 32)
            .map(|(_, k)| k as u32)
    }

    // The translator may be holding the bit pattern as an integer
    // until constant folding. Accept only literal 32-bit inputs.
    fn float_literal(&self, v: V) -> Option<f32> {
        let bits = match v {
            V::Const(n) => match self.consts[n as usize].1 {
                Const::Float(bits) => bits,
                _ => return None,
            },
            V::Inst(n) => match self.insts[n as usize].op {
                Op::Cast(Cast::Bitcast, bits) => self.word_constant(bits)?,
                _ => return None,
            },
            _ => return None,
        };
        Some(f32::from_bits(bits))
    }

    /// True when `lower` and `upper` are finite, normal 32-bit float literals with
    /// `lower < 0.0 < upper` so neither bound can tie `-0.0` or `+0.0`.
    pub(crate) fn ordered_bounds(&self, lower: V, upper: V) -> bool {
        let (Some(lo), Some(hi)) = (self.float_literal(lower), self.float_literal(upper)) else {
            return false;
        };
        lo.is_normal() && hi.is_normal() && lo < 0.0 && hi > 0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_bounds_keeps_signed_zero_nan_and_infinities() {
        let mut m = Module::default();
        let b0 = m.new_block();
        let mut seed = 1u32;
        for h in [1.0_f32, 23.0] {
            let l = -h;
            let a = m.f32(l.to_bits());
            let b = m.f32(h.to_bits());
            assert!(m.ordered_bounds(a, b));
            let f32t = m.float();
            let a_bits = m.i32(l.to_bits());
            let a_cast = m.cast(b0, Cast::Bitcast, a_bits, f32t);
            assert!(m.ordered_bounds(a_cast, b));
            for invalid in [0.0_f32, -0.0, f32::NAN, f32::INFINITY, f32::from_bits(1)] {
                let x = m.f32(invalid.to_bits());
                assert!(!m.ordered_bounds(x, b) && !m.ordered_bounds(a, x));
            }
            assert!(!m.ordered_bounds(b, a));
            let edges = [
                0.0_f32,
                -0.0,
                l,
                h,
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::from_bits(1),
            ];
            for x in edges.into_iter().chain((0..65536).map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                f32::from_bits(seed)
            })) {
                let baseline = if x.is_nan() {
                    x.min(l).min(h)
                } else {
                    x.min(l).max(x.max(l).min(h))
                };
                let fast = if x.is_nan() { l } else { x.max(l).min(h) };
                assert_eq!(fast.to_bits(), baseline.to_bits());
            }
        }
    }

    #[test]
    fn scene_opt_default_off_and_override() {
        assert!(!scene_opt_enabled());
        assert!(with_scene_opt(true, scene_opt_enabled));
        assert!(!with_scene_opt(false, scene_opt_enabled));
        assert!(!scene_opt_enabled());
    }
}
