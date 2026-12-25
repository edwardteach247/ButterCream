//! Strictly sound 0-ULP non-finiteness taint analysis (FLM3) and post-guard FMad fusion.
//!
//! Ported from `57-larp-more-better` `v0.8.1` (`GPL-3.0-or-later`, derived from
//! `Native-Runtime-AMD` / `larp-frontier`). Unsafe depth-3 `LARP_FLM3_FAST` is
//! intentionally excluded (causes RX 9070 dark smears; see `regressions-and-decisions.md`
//! §5.2). Both `simplify_legacy_mul_guards` and `fuse_fmad_candidates` retain the
//! defensive `class_check_cone()` guard and strictly sound `flm_bounds::exp_bounds()`
//! checks; `fuse_fmad_candidates` also skips `strict_fp_insts()`.

use std::sync::atomic::{AtomicU64, Ordering};

use super::flm_bounds::ExpBound;
use super::*;

static FLM3_SIMPLIFIED: AtomicU64 = AtomicU64::new(0);
static FLM3_FMAD_FUSED: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    static TEST_FLM3_RSQRT_FMAX: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `LARP_FLM3_RSQRT_FMAX` (default ON; `0`/`off`/`false`/`no` disables dropping
/// `select(c == 0.0, +0.0, c * rsqrt(fmax(dot, MIN_POSITIVE)))` when `!zero_sign`).
fn flm3_rsqrt_fmax_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_FLM3_RSQRT_FMAX.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_FLM3_RSQRT_FMAX")
                .ok()
                .as_deref()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "off" | "false" | "no")
        )
    })
}

/// Stage 0 counters for strictly sound `LARP_FLM3`: `(flm3_simplified, flm3_fmad_fused)`.
pub fn flm3_stage0_stats() -> (u64, u64) {
    (
        FLM3_SIMPLIFIED.load(Ordering::Relaxed),
        FLM3_FMAD_FUSED.load(Ordering::Relaxed),
    )
}

/// Condition and polarity known to hold on the active lane for a [`Module::may_produce_nonfinite`]
/// query (`want == true` on the true arm of `Select(cond, t, f)` / EXEC-guarded writes;
/// `want == false` on the false arm). Cleared across every `Phi` and cross-lane wave/quad op.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Guard {
    cond: V,
    want: bool,
}

/// Per-query deduplication and work budget for [`Module::may_produce_nonfinite`].
///
/// Key layout (`u64`):
/// - bits `61..63`: domain kind (`0` = float, `1` = `i32` bits, `2` = `f16` low bits, `3` = `f16` high bits)
/// - bits `29..61`: guard tag (`0` = unguarded, `((gi + 1) << 1) | want` for `V::Inst(gi)`)
/// - bits `0..29`: SSA instruction index (`V::Inst(i)`)
/// - bit `63` is always `0`, so `EMPTY = u64::MAX` is disjoint from every valid key.
///
/// Backed by a fixed-size 4096-slot open-addressed linear-probing table with a 2048-entry LIFO
/// `undo` stack (kept in a reusable thread-local scratch buffer so queries allocate 0 bytes on
/// stack or heap) for exact O(1) lookup and O(delta) `rollback(mark)`.
struct NonfiniteVisit {
    slots: Box<[u64; 4096]>,
    undo: Box<[u16; 2048]>,
    len: usize,
    refines: u8,
}

enum VisitEnter {
    /// Already visited in this query — monotone `||` reachability means skipping is exact.
    AlreadySeen,
    /// Newly entered — caller should inspect the instruction's operands.
    Proceed,
    /// Work budget exhausted or instruction index exceeds 29 bits — treat conservatively as tainted.
    Exhausted,
}

impl NonfiniteVisit {
    const MAX_INST: u32 = 1 << 29;
    const MAX_REFINES: u8 = 8;
    const EMPTY: u64 = u64::MAX;
    const MASK: usize = 4095;

    fn new() -> Self {
        Self {
            slots: Box::new([Self::EMPTY; 4096]),
            undo: Box::new([0; 2048]),
            len: 0,
            refines: 0,
        }
    }

    fn with_scratch<R>(f: impl FnOnce(&mut Self) -> R) -> R {
        thread_local! {
            static SCRATCH: std::cell::RefCell<NonfiniteVisit> =
                std::cell::RefCell::new(NonfiniteVisit::new());
        }
        SCRATCH.with(|cell| {
            let mut v = cell.borrow_mut();
            v.rollback(0);
            v.refines = 0;
            struct Reset<'a>(&'a mut NonfiniteVisit);
            impl Drop for Reset<'_> {
                fn drop(&mut self) {
                    self.0.rollback(0);
                    self.0.refines = 0;
                }
            }
            let guard = Reset(&mut *v);
            f(guard.0)
        })
    }

    #[inline]
    fn mark(&self) -> usize {
        self.len
    }

    #[inline]
    fn rollback(&mut self, mark: usize) {
        while self.len > mark {
            self.len -= 1;
            let slot = self.undo[self.len] as usize;
            self.slots[slot] = Self::EMPTY;
        }
    }

    #[inline]
    fn hash_slot(key: u64) -> usize {
        let mut x = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        x ^= x >> 32;
        (x as usize) & Self::MASK
    }

    fn enter(&mut self, kind: u32, guard: Option<Guard>, inst: u32) -> VisitEnter {
        if inst >= Self::MAX_INST {
            return VisitEnter::Exhausted;
        }
        let guard_tag: u64 = match guard {
            None => 0,
            Some(Guard {
                cond: V::Inst(gi),
                want,
            }) => {
                if gi >= Self::MAX_INST {
                    return VisitEnter::Exhausted;
                }
                (((gi as u64) + 1) << 1) | u64::from(want)
            }
            Some(Guard { want, .. }) => u64::from(want) + 1,
        };
        let key = ((kind as u64) << 61) | (guard_tag << 29) | (inst as u64);
        debug_assert_ne!(key, Self::EMPTY);
        let mut idx = Self::hash_slot(key);
        loop {
            let cur = self.slots[idx];
            if cur == key {
                return VisitEnter::AlreadySeen;
            }
            if cur == Self::EMPTY {
                break;
            }
            idx = (idx + 1) & Self::MASK;
        }
        if self.len >= self.undo.len() {
            return VisitEnter::Exhausted;
        }
        self.slots[idx] = key;
        self.undo[self.len] = idx as u16;
        self.len += 1;
        VisitEnter::Proceed
    }
}

/// Float domain fact requested from an active lane [`Guard`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum GuardReq {
    /// `x >= 0.0` (safe for `Sqrt`).
    NonNeg,
    /// `x > 0.0` (safe for `Rsqrt` / `Log`).
    Pos,
    /// `x != 0.0` (safe for `FDiv` denominator and `legacy_mul` nonzero finite factor).
    NonZero,
}

impl Module {
    #[inline]
    fn flm3_func_name(&self, f: u32) -> &str {
        self.funcs[f as usize].name.as_str()
    }

    #[inline]
    fn flm3_is_dx_op(&self, f: u32) -> bool {
        self.flm3_func_name(f).starts_with("dx.op.")
    }

    /// Strictly sound 0-ULP elimination of tagged `Lower::legacy_mul` zero-guards using
    /// overflow-safe `flm_bounds::exp_bounds()`, full `may_produce_nonfinite_g()`, and the
    /// defensive `class_check_cone()` guard.
    ///
    /// Returns `(changed, simplified_muls)` where `simplified_muls[mi]` is `true` for every
    /// `Bin::Mul` instruction `mi` exposed by eliminating a tagged `Select` guard.
    pub(super) fn simplify_legacy_mul_guards(&mut self, zero_sign: bool) -> (bool, Vec<bool>) {
        if self.legacy_mul_guards.is_empty() || self.blocks.is_empty() {
            return (false, Vec::new());
        }
        let mut is_guard = vec![false; self.insts.len()];
        for &id in &self.legacy_mul_guards {
            if let Some(slot) = is_guard.get_mut(id as usize) {
                *slot = true;
            }
        }
        // Keep `class_check_cone()` active defensively even in strictly sound mode.
        let class_protected = self.class_check_cone();
        let tree = self.dominator_tree();
        let mut simplified_muls = vec![false; self.insts.len()];
        let mut any_changed = false;
        let mut simplified_count = 0u64;

        for _ in 0..3 {
            let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
            let mut changed = false;
            let bounds = self.exp_bounds();

            #[allow(clippy::too_many_arguments)]
            fn walk(
                m: &Module,
                tree: &Tree,
                b: usize,
                mut dom_guard: Option<Guard>,
                bounds: &[Option<ExpBound>],
                zero_sign: bool,
                class_protected: &[bool],
                is_guard: &[bool],
                repl: &mut [Option<V>],
                simplified_muls: &mut [bool],
                changed: &mut bool,
                simplified_count: &mut u64,
            ) {
                if tree.preds[b].len() == 1 {
                    let p = tree.preds[b][0];
                    if let Some(Term::CondBr(cond, t, f)) = m.blocks[p].term
                        && t != f
                        && matches!(cond, V::Inst(_))
                    {
                        dom_guard = Some(Guard {
                            cond,
                            want: b == t,
                        });
                    }
                }
                for &i in &m.blocks[b].body {
                    if !is_guard[i as usize]
                        || class_protected.get(i as usize).copied().unwrap_or(false)
                    {
                        continue;
                    }
                    let Op::Select(cond, zero_v, mul_v) = m.insts[i as usize].op else {
                        continue;
                    };
                    if !m.float_k(zero_v).is_some_and(|k| k.to_bits() == 0) {
                        continue;
                    }
                    let V::Inst(mi) = mul_v else { continue };
                    let Op::Bin(Bin::Mul, a, b_op) = m.insts[mi as usize].op else {
                        continue;
                    };
                    let not_zero_k = |x: V| m.float_k(x).is_some_and(f32::is_normal);
                    let finite = |x: V| {
                        m.bounded_finite(x, bounds)
                            && !m.may_produce_nonfinite_g(x, 64, dom_guard)
                    };
                    let never_zero =
                        |x: V| not_zero_k(x) || (finite(x) && m.is_nonzero_float_g(x, 6, dom_guard));
                    let safe = if m.same_float_val_g(a, b_op, dom_guard) {
                        true
                    } else if zero_sign {
                        never_zero(a) && never_zero(b_op)
                    } else if not_zero_k(a) || not_zero_k(b_op) {
                        true
                    } else {
                        let fa = finite(a);
                        let fb = finite(b_op);
                        (fa && fb)
                            || (fa && m.is_nonzero_float_g(a, 6, dom_guard))
                            || (fb && m.is_nonzero_float_g(b_op, 6, dom_guard))
                            // `09-darner 1cbe1e10` (`LARP_FLM3_RSQRT_FMAX`, strictly `!zero_sign`
                            // so `-0.0` sign under `SOUND_LEGACY_MULS` is never altered).
                            || (flm3_rsqrt_fmax_enabled()
                                && m.guarded_normalize_parts(cond, zero_v, mul_v, dom_guard)
                                    .is_some_and(|(_, arg)| m.rsqrt_fmax_min_positive(arg, dom_guard)))
                    };
                    if safe {
                        repl[i as usize] = Some(mul_v);
                        simplified_muls[mi as usize] = true;
                        *changed = true;
                        *simplified_count += 1;
                    }
                }
                for &child in &tree.children[b] {
                    walk(
                        m,
                        tree,
                        child,
                        dom_guard,
                        bounds,
                        zero_sign,
                        class_protected,
                        is_guard,
                        repl,
                        simplified_muls,
                        changed,
                        simplified_count,
                    );
                }
            }

            walk(
                self,
                &tree,
                0,
                None,
                &bounds,
                zero_sign,
                &class_protected,
                &is_guard,
                &mut repl,
                &mut simplified_muls,
                &mut changed,
                &mut simplified_count,
            );
            if !changed {
                break;
            }
            any_changed = true;
            for blk in &mut self.blocks {
                blk.body.retain(|&i| repl[i as usize].is_none());
                if let Some(Term::CondBr(c, t, f)) = blk.term {
                    blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
            let (blocks, insts) = (&self.blocks, &mut self.insts);
            for blk in blocks {
                for &i in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
                }
            }
            self.forget_hints(|id| (id as usize) < repl.len() && repl[id as usize].is_some());
        }
        if simplified_count > 0 {
            FLM3_SIMPLIFIED.fetch_add(simplified_count, Ordering::Relaxed);
        }
        (any_changed, simplified_muls)
    }

    /// Fuses tagged `v_mad_legacy_f32`/`v_mac_legacy_f32` `Bin::Add` candidates whose `legacy_mul`
    /// guard was eliminated into a single-use `Bin::Mul(a, b)` by `simplify_legacy_mul_guards`.
    /// Replaces `Add(Mul(a, b), acc)` in-place with DXIL `FMad` (`dx.op.tertiary.f32(46)`),
    /// strictly skipping `strict_fp_insts()` (`SV_Position`, `SV_Depth*`, `SV_ClipDistance`,
    /// `SV_CullDistance`, `isSpecialFloat.*`, `ord`/`uno`, `strict_insts`) and
    /// `class_check_cone()`.
    pub(super) fn fuse_fmad_candidates(&mut self, simplified_muls: &[bool]) -> bool {
        if self.fmad_candidates.is_empty() || simplified_muls.is_empty() || self.blocks.is_empty() {
            return false;
        }
        let n = self.insts.len();
        let strict_fp = self.strict_fp_insts();
        let class_protected = self.class_check_cone();
        let reached = self.reached();
        let mut in_body = vec![false; n];
        let mut uses = vec![0u32; n];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.phis {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] = uses[u as usize].saturating_add(1);
                    }
                });
            }
            for &i in &blk.body {
                in_body[i as usize] = true;
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] = uses[u as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), _, _)) = blk.term {
                uses[u as usize] = uses[u as usize].saturating_add(1);
            }
        }
        let mut plan: Vec<(u32, V, V, V)> = Vec::new();
        let mut planned_add = vec![false; n];
        for &add_i in &self.fmad_candidates {
            let idx = add_i as usize;
            if idx >= n
                || planned_add[idx]
                || !in_body[idx]
                || strict_fp.get(idx).copied().unwrap_or(false)
                || class_protected.get(idx).copied().unwrap_or(false)
            {
                continue;
            }
            if !matches!(self.types[self.insts[idx].ty.0 as usize], TypeDef::Float) {
                continue;
            }
            let Op::Bin(Bin::Add, lhs, rhs) = self.insts[idx].op else {
                continue;
            };
            let pick = |cand: V, acc: V| -> Option<(V, V, V)> {
                let V::Inst(mi) = cand else { return None };
                if mi == add_i
                    || (mi as usize) >= simplified_muls.len()
                    || !simplified_muls[mi as usize]
                    || uses[mi as usize] != 1
                {
                    return None;
                }
                let Op::Bin(Bin::Mul, a, b) = self.insts[mi as usize].op else {
                    return None;
                };
                Some((a, b, acc))
            };
            if let Some((a, b, acc)) = pick(lhs, rhs).or_else(|| pick(rhs, lhs)) {
                planned_add[idx] = true;
                plan.push((add_i, a, b, acc));
            }
        }
        if plan.is_empty() {
            return false;
        }
        let f32t = self.float();
        let i32t = self.int(32);
        let fty = self.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
        self.ptr(fty);
        let V::Func(fmad_fn) =
            self.function("dx.op.tertiary.f32", fty, Some(Attr::ReadNone), false)
        else {
            unreachable!()
        };
        let op46 = self.i32(46);
        let fused_count = plan.len() as u64;
        for (add_i, a, b, acc) in plan {
            self.insts[add_i as usize].op = Op::Call(fmad_fn, vec![op46, a, b, acc]);
        }
        self.forget_hints(|id| planned_add[id as usize]);
        FLM3_FMAD_FUSED.fetch_add(fused_count, Ordering::Relaxed);
        true
    }

    /// Unwraps same-guard `i32` `Select`s matching `guard`.
    fn peel_guarded_bits(&self, mut v: V, guard: Option<Guard>) -> V {
        let Some(g) = guard else { return v };
        for _ in 0..4 {
            let V::Inst(i) = v else { break };
            if let Op::Select(c, a, b) = &self.insts[i as usize].op
                && *c == g.cond
            {
                v = if g.want { *a } else { *b };
                continue;
            }
            break;
        }
        v
    }

    /// Unwraps same-guard `f32`/`f16` `Select`s (and matching `Bitcast(Select(Bitcast))` pairs)
    /// when `guard` holds on the active lane. Caller must ensure `guard` has not crossed any
    /// `Phi` or cross-lane wave/quad op.
    fn peel_guarded_float(&self, mut v: V, guard: Option<Guard>) -> V {
        for _ in 0..8 {
            let V::Inst(i) = v else { break };
            match &self.insts[i as usize].op {
                Op::Select(c, a, _) if guard == Some(Guard { cond: *c, want: true }) => v = *a,
                Op::Select(c, _, b) if guard == Some(Guard { cond: *c, want: false }) => v = *b,
                Op::Cast(Cast::Bitcast, x) => {
                    let bx = self.peel_guarded_bits(*x, guard);
                    if let V::Inst(bi) = bx
                        && let Op::Cast(Cast::Bitcast, inner) = &self.insts[bi as usize].op
                        && self.type_of(*inner) == self.type_of(v)
                    {
                        v = *inner;
                        continue;
                    }
                    break;
                }
                _ => break,
            }
        }
        v
    }

    fn same_float_val_g(&self, a: V, b: V, guard: Option<Guard>) -> bool {
        let a = self.peel_guarded_float(a, guard);
        let b = self.peel_guarded_float(b, guard);
        if a == b {
            return true;
        }
        let unwrap_bc = |v: V| match v {
            V::Inst(i) => match self.insts[i as usize].op {
                Op::Cast(Cast::Bitcast, x) => Some((self.type_of(v), x)),
                _ => None,
            },
            _ => None,
        };
        unwrap_bc(a).is_some() && unwrap_bc(a) == unwrap_bc(b)
    }

    /// Walks boolean combinations in `g` (`Xor(_, true)`, `And`, `Or`, `Select` with const `i1`
    /// arms) to test whether `g.cond == g.want` implies a leaf `Op::Cmp` satisfying `check`.
    fn guard_implies_cmp(
        &self,
        g: Guard,
        depth: u32,
        check: &impl Fn(u8, V, V, bool) -> bool,
    ) -> bool {
        let Some(next) = depth.checked_sub(1) else {
            return false;
        };
        let V::Inst(i) = g.cond else { return false };
        match &self.insts[i as usize].op {
            Op::Cmp(p, lhs, rhs) => check(*p, *lhs, *rhs, g.want),
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(*a), self.int_k(*b)) {
                    (None, Some((1, k))) => (*a, k),
                    (Some((1, k)), None) => (*b, k),
                    _ => return false,
                };
                self.guard_implies_cmp(
                    Guard {
                        cond: x,
                        want: g.want != (k != 0),
                    },
                    next,
                    check,
                )
            }
            Op::Bin(Bin::And, a, b) => {
                if g.want {
                    self.guard_implies_cmp(Guard { cond: *a, want: true }, next, check)
                        || self.guard_implies_cmp(Guard { cond: *b, want: true }, next, check)
                } else {
                    self.guard_implies_cmp(Guard { cond: *a, want: false }, next, check)
                        && self.guard_implies_cmp(Guard { cond: *b, want: false }, next, check)
                }
            }
            Op::Bin(Bin::Or, a, b) => {
                if g.want {
                    self.guard_implies_cmp(Guard { cond: *a, want: true }, next, check)
                        && self.guard_implies_cmp(Guard { cond: *b, want: true }, next, check)
                } else {
                    self.guard_implies_cmp(Guard { cond: *a, want: false }, next, check)
                        || self.guard_implies_cmp(Guard { cond: *b, want: false }, next, check)
                }
            }
            Op::Select(c, t, f) => {
                if g.want {
                    if self.int_k(*t) == Some((1, 0)) {
                        return self.guard_implies_cmp(Guard { cond: *c, want: false }, next, check)
                            || self.guard_implies_cmp(Guard { cond: *f, want: true }, next, check);
                    }
                    if self.int_k(*f) == Some((1, 0)) {
                        return self.guard_implies_cmp(Guard { cond: *c, want: true }, next, check)
                            || self.guard_implies_cmp(Guard { cond: *t, want: true }, next, check);
                    }
                } else {
                    if self.int_k(*t) == Some((1, 1)) {
                        return self.guard_implies_cmp(Guard { cond: *c, want: false }, next, check)
                            || self.guard_implies_cmp(Guard { cond: *f, want: false }, next, check);
                    }
                    if self.int_k(*f) == Some((1, 1)) {
                        return self.guard_implies_cmp(Guard { cond: *c, want: true }, next, check)
                            || self.guard_implies_cmp(Guard { cond: *t, want: false }, next, check);
                    }
                }
                false
            }
            _ => false,
        }
    }

    /// Whether `guard` implies `req` (`x >= 0`, `x > 0`, or `x != 0`) assuming `x` is finite.
    fn guard_implies_rel(&self, guard: Option<Guard>, x: V, req: GuardReq) -> bool {
        let Some(g) = guard else { return false };
        let px = self.peel_guarded_float(x, guard);
        let check_target = |target: V| -> bool {
            self.guard_implies_cmp(g, 8, &|p, lhs, rhs, want| {
                let (mut lt, mut eq, mut gt) = match p {
                    pred::OEQ | pred::UEQ => (false, true, false),
                    pred::ONE | pred::UNE => (true, false, true),
                    pred::OGT | pred::UGT => (false, false, true),
                    pred::OGE | pred::UGE => (false, true, true),
                    pred::OLT | pred::ULT => (true, false, false),
                    pred::OLE | pred::ULE => (true, true, false),
                    _ => return false,
                };
                let unwrap_abs = |u: V| -> (V, bool) {
                    let pu = self.peel_guarded_float(u, guard);
                    if let V::Inst(ui) = pu
                        && let Op::Call(f, a) = &self.insts[ui as usize].op
                        && self.flm3_is_dx_op(*f)
                        && a.len() == 2
                        && self.int_k(a[0]).is_some_and(|(_, c)| c == 6)
                    {
                        (a[1], true)
                    } else {
                        (u, false)
                    }
                };
                let (val, is_abs, k) = if let Some(k) = self.float_k(rhs).filter(|k| k.is_finite())
                {
                    let (v, is_abs) = unwrap_abs(lhs);
                    (v, is_abs, k)
                } else if let Some(k) = self.float_k(lhs).filter(|k| k.is_finite()) {
                    std::mem::swap(&mut lt, &mut gt);
                    let (v, is_abs) = unwrap_abs(rhs);
                    (v, is_abs, k)
                } else {
                    return false;
                };
                if !self.same_float_val_g(val, target, guard) {
                    return false;
                }
                if !want {
                    lt = !lt;
                    eq = !eq;
                    gt = !gt;
                }
                match req {
                    GuardReq::NonNeg => !is_abs && k >= 0.0 && !lt,
                    GuardReq::Pos => !is_abs && !lt && (k > 0.0 || (k == 0.0 && !eq)),
                    GuardReq::NonZero => {
                        if is_abs {
                            (k == 0.0 && !eq) || (k > 0.0 && !lt)
                        } else {
                            (k == 0.0 && !eq) || (k > 0.0 && !lt) || (k < 0.0 && !gt)
                        }
                    }
                }
            })
        };
        if check_target(px) {
            return true;
        }
        let V::Inst(xi) = px else { return false };
        match &self.insts[xi as usize].op {
            Op::Bin(Bin::Add, a, b) if self.same_float_val_g(*a, *b, guard) => check_target(*a),
            Op::Bin(Bin::Sub, z, y)
                if req == GuardReq::NonZero && self.float_k(*z) == Some(0.0) =>
            {
                check_target(*y)
            }
            Op::Bin(Bin::Mul, a, b) => {
                let check_scale = |k: f32, y: V| {
                    if !k.is_finite() {
                        return false;
                    }
                    match req {
                        GuardReq::NonNeg | GuardReq::Pos => k >= 1.0 && check_target(y),
                        GuardReq::NonZero => k.abs() >= 1.0 && check_target(y),
                    }
                };
                self.float_k(*a).is_some_and(|k| check_scale(k, *b))
                    || self.float_k(*b).is_some_and(|k| check_scale(k, *a))
            }
            _ => false,
        }
    }

    /// Recognizes `copysign(k, x)` lowered as `select(x >= 0, +k, -k)` (float `Select` or
    /// `Bitcast(i32 Select)`) with `k_pos >= min_abs` and `k_neg <= -min_abs`.
    fn extract_sign_select(&self, v: V, min_abs: f32, guard: Option<Guard>) -> Option<V> {
        let pv = self.peel_guarded_float(v, guard);
        let V::Inst(vi) = pv else { return None };
        let (cond, kt, kf) = match &self.insts[vi as usize].op {
            Op::Select(c, t, f) => (*c, self.float_k(*t)?, self.float_k(*f)?),
            Op::Cast(Cast::Bitcast, bi) => {
                let V::Inst(bi_i) = self.peel_guarded_bits(*bi, guard) else {
                    return None;
                };
                let Op::Select(c, ti, fi) = &self.insts[bi_i as usize].op else {
                    return None;
                };
                let (wt, tbits) = self.int_k(*ti)?;
                let (wf, fbits) = self.int_k(*fi)?;
                if wt != 32 || wf != 32 {
                    return None;
                }
                (*c, f32::from_bits(tbits as u32), f32::from_bits(fbits as u32))
            }
            _ => return None,
        };
        if !kt.is_finite() || !kf.is_finite() {
            return None;
        }
        let V::Inst(ci) = cond else { return None };
        let Op::Cmp(p, lhs, rhs) = &self.insts[ci as usize].op else {
            return None;
        };
        let (x, true_nonneg) = if self.float_k(*rhs) == Some(0.0) {
            match *p {
                pred::OGE | pred::OGT | pred::UGE | pred::UGT => (*lhs, true),
                pred::OLE | pred::OLT | pred::ULE | pred::ULT => (*lhs, false),
                _ => return None,
            }
        } else if self.float_k(*lhs) == Some(0.0) {
            match *p {
                pred::OLE | pred::OLT | pred::ULE | pred::ULT => (*rhs, true),
                pred::OGE | pred::OGT | pred::UGE | pred::UGT => (*rhs, false),
                _ => return None,
            }
        } else {
            return None;
        };
        let ok = if true_nonneg {
            kt >= min_abs && kf <= -min_abs
        } else {
            kt <= -min_abs && kf >= min_abs
        };
        ok.then_some(x)
    }

    fn is_abs_lower_bounded_ge(&self, v: V, min_abs: f32, guard: Option<Guard>) -> bool {
        if self.is_lower_bounded_ge_g(v, min_abs, 6, guard)
            || self.is_upper_bounded_le_g(v, -min_abs, 6, guard)
        {
            return true;
        }
        let pv = self.peel_guarded_float(v, guard);
        let V::Inst(vi) = pv else { return false };
        if let Op::Bin(Bin::Add, a, b) = &self.insts[vi as usize].op {
            if let Some(x) = self.extract_sign_select(*a, min_abs, guard)
                && self.same_float_val_g(*b, x, guard)
            {
                return true;
            }
            if let Some(x) = self.extract_sign_select(*b, min_abs, guard)
                && self.same_float_val_g(*a, x, guard)
            {
                return true;
            }
        }
        false
    }

    fn is_nonzero_float_g(&self, v: V, depth: u32, guard: Option<Guard>) -> bool {
        let v = self.peel_guarded_float(v, guard);
        if let Some(k) = self.float_k(v) {
            return k.is_finite() && k.abs() >= 1e-18;
        }
        if self.is_abs_lower_bounded_ge(v, 1e-18, guard)
            || self.guard_implies_rel(guard, v, GuardReq::NonZero)
        {
            return true;
        }
        let Some(next) = depth.checked_sub(1) else {
            return false;
        };
        let V::Inst(i) = v else { return false };
        match &self.insts[i as usize].op {
            Op::Select(c, a, b) => {
                if guard == Some(Guard { cond: *c, want: true }) {
                    self.is_nonzero_float_g(*a, next, guard)
                } else if guard == Some(Guard { cond: *c, want: false }) {
                    self.is_nonzero_float_g(*b, next, guard)
                } else {
                    let ga = Some(Guard { cond: *c, want: true });
                    let gb = Some(Guard { cond: *c, want: false });
                    (self.is_nonzero_float_g(*a, next, guard)
                        || self.is_nonzero_float_g(*a, next, ga))
                        && (self.is_nonzero_float_g(*b, next, guard)
                            || self.is_nonzero_float_g(*b, next, gb))
                }
            }
            Op::Cast(Cast::Bitcast, x) => {
                self.is_nonzero_float_bits(*x, self.type_of(v), next, guard)
            }
            Op::Bin(Bin::Sub, z, y) if self.float_k(*z) == Some(0.0) => {
                self.is_nonzero_float_g(*y, next, guard)
            }
            Op::Call(f, args)
                if self.flm3_is_dx_op(*f)
                    && args.len() == 2
                    && self.int_k(args[0]).is_some_and(|(_, c)| c == 6) =>
            {
                self.is_nonzero_float_g(args[1], next, guard)
            }
            _ => false,
        }
    }

    fn is_nonzero_float_bits(
        &self,
        bits: V,
        float_ty: Ty,
        depth: u32,
        guard: Option<Guard>,
    ) -> bool {
        if let Some((w, k)) = self.int_k(bits) {
            if w != 32 {
                return false;
            }
            let f = f32::from_bits(k as u32);
            return f.is_finite() && f.abs() >= 1e-18;
        }
        let Some(next) = depth.checked_sub(1) else {
            return false;
        };
        let V::Inst(j) = bits else { return false };
        match &self.insts[j as usize].op {
            Op::Cast(Cast::Bitcast, y) if self.type_of(*y) == float_ty => {
                self.is_nonzero_float_g(*y, next, guard)
            }
            Op::Select(c, a, b) => {
                if guard == Some(Guard { cond: *c, want: true }) {
                    self.is_nonzero_float_bits(*a, float_ty, next, guard)
                } else if guard == Some(Guard { cond: *c, want: false }) {
                    self.is_nonzero_float_bits(*b, float_ty, next, guard)
                } else {
                    let ga = Some(Guard { cond: *c, want: true });
                    let gb = Some(Guard { cond: *c, want: false });
                    (self.is_nonzero_float_bits(*a, float_ty, next, guard)
                        || self.is_nonzero_float_bits(*a, float_ty, next, ga))
                        && (self.is_nonzero_float_bits(*b, float_ty, next, guard)
                            || self.is_nonzero_float_bits(*b, float_ty, next, gb))
                }
            }
            Op::Bin(Bin::Xor | Bin::Or, a, b) => {
                let sign_only =
                    |u: V| self.int_k(u).is_some_and(|(_, k)| k == 0 || k == 0x8000_0000);
                if sign_only(*a) {
                    self.is_nonzero_float_bits(*b, float_ty, next, guard)
                } else if sign_only(*b) {
                    self.is_nonzero_float_bits(*a, float_ty, next, guard)
                } else {
                    false
                }
            }
            Op::Bin(Bin::And, a, b) => {
                let abs_mask = |u: V| self.int_k(u).is_some_and(|(_, k)| k == 0x7fff_ffff);
                if abs_mask(*a) {
                    self.is_nonzero_float_bits(*b, float_ty, next, guard)
                } else if abs_mask(*b) {
                    self.is_nonzero_float_bits(*a, float_ty, next, guard)
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    fn is_negation_of(&self, neg: V, mag: V, guard: Option<Guard>) -> bool {
        let pn = self.peel_guarded_float(neg, guard);
        let V::Inst(ni) = pn else { return false };
        matches!(
            &self.insts[ni as usize].op,
            Op::Bin(Bin::Sub, z, y)
                if self.float_k(*z) == Some(0.0) && self.same_float_val_g(*y, mag, guard)
        )
    }

    fn safe_neg_sq_radius(kc: f32, min_val: f32) -> Option<f32> {
        let diff = (kc as f64) - (min_val as f64);
        if !diff.is_finite() || diff < 0.0 {
            return None;
        }
        let mut r = diff.sqrt() as f32;
        if !r.is_finite() {
            return None;
        }
        while r > 0.0 && (r as f64) * (r as f64) > diff {
            r = f32::from_bits(r.to_bits() - 1);
        }
        Some(r)
    }

    fn unwrap_fabs(&self, v: V, guard: Option<Guard>) -> Option<V> {
        let pv = self.peel_guarded_float(v, guard);
        let V::Inst(vi) = pv else { return None };
        match &self.insts[vi as usize].op {
            Op::Call(f, args)
                if self.flm3_is_dx_op(*f)
                    && args.len() == 2
                    && self.int_k(args[0]).is_some_and(|(_, c)| c == 6) =>
            {
                Some(args[1])
            }
            Op::Cast(Cast::Bitcast, x) => {
                let V::Inst(xi) = self.peel_guarded_bits(*x, guard) else {
                    return None;
                };
                let Op::Bin(Bin::And, a, b) = &self.insts[xi as usize].op else {
                    return None;
                };
                let other = if self.int_k(*a).is_some_and(|(_, k)| k == 0x7fff_ffff) {
                    *b
                } else if self.int_k(*b).is_some_and(|(_, k)| k == 0x7fff_ffff) {
                    *a
                } else {
                    return None;
                };
                let V::Inst(oi) = self.peel_guarded_bits(other, guard) else {
                    return None;
                };
                if let Op::Cast(Cast::Bitcast, inner) = &self.insts[oi as usize].op
                    && self.type_of(*inner) == self.type_of(pv)
                {
                    Some(*inner)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn collect_squared_terms(&self, v: V, depth: u32, guard: Option<Guard>, out: &mut Vec<V>) {
        if out.len() >= 8 {
            return;
        }
        let pv = self.peel_guarded_float(v, guard);
        let Some(next) = depth.checked_sub(1) else {
            return;
        };
        let V::Inst(vi) = pv else { return };
        match &self.insts[vi as usize].op {
            Op::Bin(Bin::Mul, a, b) if self.same_float_val_g(*a, *b, guard) => out.push(*a),
            Op::Bin(Bin::Add, a, b) => {
                if self.is_nonneg_float_g(*a, next, guard)
                    && self.is_nonneg_float_g(*b, next, guard)
                {
                    self.collect_squared_terms(*a, next, guard, out);
                    self.collect_squared_terms(*b, next, guard, out);
                }
            }
            Op::Call(f, args) if self.flm3_is_dx_op(*f) => {
                let Some((_, code)) = args.first().and_then(|&x| self.int_k(x)) else {
                    return;
                };
                if code == 46
                    && args.len() == 4
                    && self.same_float_val_g(args[1], args[2], guard)
                    && self.is_nonneg_float_g(args[3], next, guard)
                {
                    out.push(args[1]);
                    self.collect_squared_terms(args[3], next, guard, out);
                }
            }
            _ => {}
        }
    }

    fn unwrap_float_select(&self, v: V, guard: Option<Guard>) -> Option<(V, V, V)> {
        let pv = self.peel_guarded_float(v, guard);
        let V::Inst(vi) = pv else { return None };
        match &self.insts[vi as usize].op {
            Op::Select(c, t, f) => Some((*c, *t, *f)),
            Op::Cast(Cast::Bitcast, bi) => {
                let V::Inst(bi_i) = self.peel_guarded_bits(*bi, guard) else {
                    return None;
                };
                let Op::Select(c, ti, fi) = &self.insts[bi_i as usize].op else {
                    return None;
                };
                let to_float = |u: V| -> Option<V> {
                    let pu = self.peel_guarded_bits(u, guard);
                    if let V::Inst(ui) = pu
                        && let Op::Cast(Cast::Bitcast, inner) = &self.insts[ui as usize].op
                        && self.type_of(*inner) == self.type_of(pv)
                    {
                        Some(*inner)
                    } else {
                        None
                    }
                };
                Some((*c, to_float(*ti)?, to_float(*fi)?))
            }
            _ => None,
        }
    }

    /// Recognizes octahedron-encoded normal decode squared length `dot = x'^2 + y'^2 + z^2`
    /// (`dot >= 1/3` for every finite `(a, b)`).
    fn is_octahedron_dot(&self, dot: V, guard: Option<Guard>) -> bool {
        let mut terms = Vec::with_capacity(6);
        self.collect_squared_terms(dot, 8, guard, &mut terms);
        if terms.len() < 3 {
            return false;
        }
        let unwrap_oct_z = |zv: V| -> Option<(V, V)> {
            let pz = self.peel_guarded_float(zv, guard);
            let V::Inst(zi) = pz else { return None };
            let Op::Bin(Bin::Sub, lhs, rhs) = &self.insts[zi as usize].op else {
                return None;
            };
            if let Some(b) = self.unwrap_fabs(*rhs, guard)
                && let V::Inst(li) = self.peel_guarded_float(*lhs, guard)
                && let Op::Bin(Bin::Sub, k1, fa) = &self.insts[li as usize].op
                && self.float_k(*k1) == Some(1.0)
                && let Some(a) = self.unwrap_fabs(*fa, guard)
            {
                return Some((a, b));
            }
            if self.float_k(*lhs) == Some(1.0)
                && let V::Inst(ri) = self.peel_guarded_float(*rhs, guard)
                && let Op::Bin(Bin::Add, fa, fb) = &self.insts[ri as usize].op
                && let Some(a) = self.unwrap_fabs(*fa, guard)
                && let Some(b) = self.unwrap_fabs(*fb, guard)
            {
                return Some((a, b));
            }
            None
        };
        let is_oct_t = |tv: V, z: V| -> bool {
            let mut cur = self.peel_guarded_float(tv, guard);
            for _ in 0..4 {
                if self.is_negation_of(cur, z, guard) {
                    return true;
                }
                let V::Inst(ci) = cur else { return false };
                match &self.insts[ci as usize].op {
                    Op::Call(f, args) if self.flm3_is_dx_op(*f) => {
                        let Some((_, code)) = args.first().and_then(|&x| self.int_k(x)) else {
                            return false;
                        };
                        match (code, &args[1..]) {
                            (7, [u]) => cur = self.peel_guarded_float(*u, guard),
                            (35, [u, v])
                                if self.same_float_val_g(*u, *v, guard)
                                    || (self.is_negation_of(*u, z, guard)
                                        && self.is_negation_of(*v, z, guard)) =>
                            {
                                cur = self.peel_guarded_float(*u, guard);
                            }
                            (35, [u, v]) if self.float_k(*u) == Some(0.0) => {
                                cur = self.peel_guarded_float(*v, guard);
                            }
                            (35, [u, v]) if self.float_k(*v) == Some(0.0) => {
                                cur = self.peel_guarded_float(*u, guard);
                            }
                            (36, [u, v]) if self.float_k(*u) == Some(1.0) => {
                                cur = self.peel_guarded_float(*v, guard);
                            }
                            (36, [u, v]) if self.float_k(*v) == Some(1.0) => {
                                cur = self.peel_guarded_float(*u, guard);
                            }
                            _ => return false,
                        }
                    }
                    _ => return false,
                }
            }
            false
        };
        let matches_fold = |coord: V, orig: V, z: V| -> bool {
            let pc = self.peel_guarded_float(coord, guard);
            let V::Inst(ci) = pc else { return false };
            let Op::Bin(Bin::Add, x, y) = &self.insts[ci as usize].op else {
                return false;
            };
            let sel = if self.same_float_val_g(*x, orig, guard) {
                *y
            } else if self.same_float_val_g(*y, orig, guard) {
                *x
            } else {
                return false;
            };
            let Some((cond, t_arm, f_arm)) = self.unwrap_float_select(sel, guard) else {
                return false;
            };
            let V::Inst(cond_i) = cond else { return false };
            let Op::Cmp(p, lhs, rhs) = &self.insts[cond_i as usize].op else {
                return false;
            };
            let true_nonneg = if self.float_k(*lhs) == Some(0.0)
                && self.same_float_val_g(*rhs, orig, guard)
            {
                match *p {
                    pred::OLE | pred::OLT | pred::ULE | pred::ULT => true,
                    pred::OGE | pred::OGT | pred::UGE | pred::UGT => false,
                    _ => return false,
                }
            } else if self.float_k(*rhs) == Some(0.0) && self.same_float_val_g(*lhs, orig, guard) {
                match *p {
                    pred::OGE | pred::OGT | pred::UGE | pred::UGT => true,
                    pred::OLE | pred::OLT | pred::ULE | pred::ULT => false,
                    _ => return false,
                }
            } else {
                return false;
            };
            let (neg_t, pos_t) = if true_nonneg {
                (t_arm, f_arm)
            } else {
                (f_arm, t_arm)
            };
            self.is_negation_of(neg_t, pos_t, guard) && is_oct_t(pos_t, z)
        };
        for (zi, &z) in terms.iter().enumerate() {
            let Some((a, b)) = unwrap_oct_z(z) else {
                continue;
            };
            let mut has_a = false;
            let mut has_b = false;
            for (ti, &t) in terms.iter().enumerate() {
                if ti == zi {
                    continue;
                }
                if !has_a && matches_fold(t, a, z) {
                    has_a = true;
                } else if !has_b && matches_fold(t, b, z) {
                    has_b = true;
                }
            }
            if has_a && has_b {
                return true;
            }
        }
        false
    }

    fn is_nonneg_float_g(&self, v: V, depth: u32, guard: Option<Guard>) -> bool {
        let v = self.peel_guarded_float(v, guard);
        if let Some(k) = self.float_k(v) {
            return k.is_finite() && k >= 0.0;
        }
        if self.guard_implies_rel(guard, v, GuardReq::NonNeg) {
            return true;
        }
        let Some(next) = depth.checked_sub(1) else {
            return false;
        };
        let V::Inst(i) = v else { return false };
        match &self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp, _) => true,
            Op::Cast(Cast::Bitcast, x) => {
                let V::Inst(xi) = *x else { return false };
                match &self.insts[xi as usize].op {
                    Op::Bin(Bin::And, a, b) => {
                        self.int_k(*a).is_some_and(|(_, k)| (k & 0x8000_0000) == 0)
                            || self.int_k(*b).is_some_and(|(_, k)| (k & 0x8000_0000) == 0)
                    }
                    _ => false,
                }
            }
            Op::Bin(Bin::Mul, a, b) => {
                self.same_float_val_g(*a, *b, guard)
                    || (self.is_nonneg_float_g(*a, next, guard)
                        && self.is_nonneg_float_g(*b, next, guard))
                    || (self.is_upper_bounded_le_g(*a, 0.0, next, guard)
                        && self.is_upper_bounded_le_g(*b, 0.0, next, guard))
            }
            Op::Bin(Bin::Add, a, b) => {
                self.is_nonneg_float_g(*a, next, guard) && self.is_nonneg_float_g(*b, next, guard)
            }
            Op::Bin(Bin::Sub, a, b) => {
                if let Some(k) = self.float_k(*a).filter(|k| k.is_finite()) {
                    if self.is_upper_bounded_le_g(*b, k, next, guard) {
                        return true;
                    }
                    if k >= 0.0
                        && let V::Inst(bi) = self.peel_guarded_float(*b, guard)
                        && let Op::Bin(Bin::Mul, x, y) = &self.insts[bi as usize].op
                        && self.same_float_val_g(*x, *y, guard)
                        && let Some(r) = Self::safe_neg_sq_radius(k, 0.0)
                    {
                        return self.is_lower_bounded_ge_g(*x, -r, next, guard)
                            && self.is_upper_bounded_le_g(*x, r, next, guard);
                    }
                    false
                } else {
                    self.is_nonneg_float_g(*a, next, guard)
                        && self.is_upper_bounded_le_g(*b, 0.0, next, guard)
                }
            }
            Op::Bin(Bin::SDiv, a, b) => {
                self.is_nonneg_float_g(*a, next, guard)
                    && self.is_lower_bounded_ge_g(*b, 1e-30, next, guard)
            }
            Op::Select(c, a, b) => {
                if guard == Some(Guard { cond: *c, want: true }) {
                    self.is_nonneg_float_g(*a, next, guard)
                } else if guard == Some(Guard { cond: *c, want: false }) {
                    self.is_nonneg_float_g(*b, next, guard)
                } else {
                    self.is_nonneg_float_g(*a, next, guard)
                        && self.is_nonneg_float_g(*b, next, guard)
                }
            }
            Op::Call(f, args) if self.flm3_is_dx_op(*f) => {
                let Some((_, code)) = args.first().and_then(|&x| self.int_k(x)) else {
                    return false;
                };
                match (code, &args[1..]) {
                    (6 | 7 | 21 | 22 | 24 | 25, [_]) => true,
                    (35, [a, b]) => {
                        self.is_nonneg_float_g(*a, next, guard)
                            || self.is_nonneg_float_g(*b, next, guard)
                    }
                    (36, [a, b]) => {
                        self.is_nonneg_float_g(*a, next, guard)
                            && self.is_nonneg_float_g(*b, next, guard)
                    }
                    (46, [a, b, c]) => {
                        let prod_nonneg = self.same_float_val_g(*a, *b, guard)
                            || (self.is_nonneg_float_g(*a, next, guard)
                                && self.is_nonneg_float_g(*b, next, guard))
                            || (self.is_upper_bounded_le_g(*a, 0.0, next, guard)
                                && self.is_upper_bounded_le_g(*b, 0.0, next, guard));
                        if prod_nonneg && self.is_nonneg_float_g(*c, next, guard) {
                            return true;
                        }
                        if let Some(kc) = self.float_k(*c).filter(|k| k.is_finite() && *k >= 0.0)
                            && let Some(r) = Self::safe_neg_sq_radius(kc, 0.0)
                        {
                            let mag = if self.is_negation_of(*a, *b, guard) {
                                Some(*b)
                            } else if self.is_negation_of(*b, *a, guard) {
                                Some(*a)
                            } else {
                                None
                            };
                            if let Some(m) = mag {
                                return self.is_lower_bounded_ge_g(m, -r, next, guard)
                                    && self.is_upper_bounded_le_g(m, r, next, guard);
                            }
                        }
                        false
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn is_upper_bounded_le_g(
        &self,
        v: V,
        max_val: f32,
        depth: u32,
        guard: Option<Guard>,
    ) -> bool {
        let v = self.peel_guarded_float(v, guard);
        if let Some(k) = self.float_k(v) {
            return k.is_finite() && k <= max_val;
        }
        let Some(next) = depth.checked_sub(1) else {
            return false;
        };
        let V::Inst(i) = v else { return false };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Sub, a, b) => {
                if let Some(kb) = self.float_k(*b).filter(|k| k.is_finite()) {
                    let lim = max_val + kb;
                    if lim.is_finite() && self.is_upper_bounded_le_g(*a, lim, next, guard) {
                        return true;
                    }
                }
                if let Some(ka) = self.float_k(*a).filter(|k| k.is_finite()) {
                    let diff = (ka as f64) - (max_val as f64);
                    if diff.is_finite() {
                        let mut lim = diff as f32;
                        if lim.is_finite() {
                            if (ka as f64) - (lim as f64) > (max_val as f64) {
                                lim = lim.next_up();
                            }
                            if lim.is_finite()
                                && self.is_lower_bounded_ge_g(*b, lim, next, guard)
                            {
                                return true;
                            }
                        }
                    }
                }
                self.is_upper_bounded_le_g(*a, max_val, next, guard)
                    && self.is_nonneg_float_g(*b, next, guard)
            }
            Op::Bin(Bin::Add, a, b) => {
                if let Some(kb) = self.float_k(*b).filter(|k| k.is_finite()) {
                    let lim = max_val - kb;
                    if lim.is_finite() && self.is_upper_bounded_le_g(*a, lim, next, guard) {
                        return true;
                    }
                }
                if let Some(ka) = self.float_k(*a).filter(|k| k.is_finite()) {
                    let lim = max_val - ka;
                    if lim.is_finite() && self.is_upper_bounded_le_g(*b, lim, next, guard) {
                        return true;
                    }
                }
                (self.is_upper_bounded_le_g(*a, max_val, next, guard)
                    && self.is_upper_bounded_le_g(*b, 0.0, next, guard))
                    || (self.is_upper_bounded_le_g(*b, max_val, next, guard)
                        && self.is_upper_bounded_le_g(*a, 0.0, next, guard))
            }
            Op::Bin(Bin::Mul, a, b) => {
                if let Some(ka) = self.float_k(*a).filter(|k| k.is_finite() && *k != 0.0) {
                    let lim = max_val / ka;
                    if lim.is_finite() {
                        return if ka > 0.0 {
                            self.is_upper_bounded_le_g(*b, lim, next, guard)
                        } else {
                            self.is_lower_bounded_ge_g(*b, lim, next, guard)
                        };
                    }
                }
                if let Some(kb) = self.float_k(*b).filter(|k| k.is_finite() && *k != 0.0) {
                    let lim = max_val / kb;
                    if lim.is_finite() {
                        return if kb > 0.0 {
                            self.is_upper_bounded_le_g(*a, lim, next, guard)
                        } else {
                            self.is_lower_bounded_ge_g(*a, lim, next, guard)
                        };
                    }
                }
                if max_val >= 0.0 {
                    (self.is_upper_bounded_le_g(*a, 0.0, next, guard)
                        && self.is_nonneg_float_g(*b, next, guard))
                        || (self.is_upper_bounded_le_g(*b, 0.0, next, guard)
                            && self.is_nonneg_float_g(*a, next, guard))
                } else {
                    false
                }
            }
            Op::Select(c, a, b) => {
                if guard == Some(Guard { cond: *c, want: true }) {
                    self.is_upper_bounded_le_g(*a, max_val, next, guard)
                } else if guard == Some(Guard { cond: *c, want: false }) {
                    self.is_upper_bounded_le_g(*b, max_val, next, guard)
                } else {
                    self.is_upper_bounded_le_g(*a, max_val, next, guard)
                        && self.is_upper_bounded_le_g(*b, max_val, next, guard)
                }
            }
            Op::Call(f, args) if self.flm3_is_dx_op(*f) => {
                let Some((_, code)) = args.first().and_then(|&x| self.int_k(x)) else {
                    return false;
                };
                match (code, &args[1..]) {
                    (7 | 12 | 13 | 22, [_]) => max_val >= 1.0,
                    (36, [a, b]) => {
                        self.is_upper_bounded_le_g(*a, max_val, next, guard)
                            || self.is_upper_bounded_le_g(*b, max_val, next, guard)
                    }
                    (35, [a, b]) => {
                        self.is_upper_bounded_le_g(*a, max_val, next, guard)
                            && self.is_upper_bounded_le_g(*b, max_val, next, guard)
                    }
                    (46, [a, b, c]) => {
                        let prod_nonpos = (self.is_upper_bounded_le_g(*a, 0.0, next, guard)
                            && self.is_nonneg_float_g(*b, next, guard))
                            || (self.is_upper_bounded_le_g(*b, 0.0, next, guard)
                                && self.is_nonneg_float_g(*a, next, guard));
                        if prod_nonpos && self.is_upper_bounded_le_g(*c, max_val, next, guard) {
                            return true;
                        }
                        if let Some(kc) = self.float_k(*c).filter(|k| k.is_finite()) {
                            let rem = max_val - kc;
                            if rem.is_finite() {
                                if let Some(ka) =
                                    self.float_k(*a).filter(|k| k.is_finite() && *k != 0.0)
                                {
                                    let lim = rem / ka;
                                    if lim.is_finite() {
                                        return if ka > 0.0 {
                                            self.is_upper_bounded_le_g(*b, lim, next, guard)
                                        } else {
                                            self.is_lower_bounded_ge_g(*b, lim, next, guard)
                                        };
                                    }
                                }
                                if let Some(kb) =
                                    self.float_k(*b).filter(|k| k.is_finite() && *k != 0.0)
                                {
                                    let lim = rem / kb;
                                    if lim.is_finite() {
                                        return if kb > 0.0 {
                                            self.is_upper_bounded_le_g(*a, lim, next, guard)
                                        } else {
                                            self.is_lower_bounded_ge_g(*a, lim, next, guard)
                                        };
                                    }
                                }
                            }
                        }
                        false
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn is_lower_bounded_ge_g(
        &self,
        v: V,
        min_val: f32,
        depth: u32,
        guard: Option<Guard>,
    ) -> bool {
        let v = self.peel_guarded_float(v, guard);
        if let Some(k) = self.float_k(v) {
            return k.is_finite() && k >= min_val;
        }
        let Some(next) = depth.checked_sub(1) else {
            return false;
        };
        if min_val <= 0.0 && self.is_nonneg_float_g(v, next, guard) {
            return true;
        }
        if min_val <= 0.33 && self.is_octahedron_dot(v, guard) {
            return true;
        }
        let V::Inst(i) = v else { return false };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Add, a, b) => {
                if let Some(kb) = self.float_k(*b).filter(|k| k.is_finite()) {
                    let lim = min_val - kb;
                    if lim.is_finite() && self.is_lower_bounded_ge_g(*a, lim, next, guard) {
                        return true;
                    }
                }
                if let Some(ka) = self.float_k(*a).filter(|k| k.is_finite()) {
                    let lim = min_val - ka;
                    if lim.is_finite() && self.is_lower_bounded_ge_g(*b, lim, next, guard) {
                        return true;
                    }
                }
                (self.is_lower_bounded_ge_g(*a, min_val, next, guard)
                    && self.is_nonneg_float_g(*b, next, guard))
                    || (self.is_lower_bounded_ge_g(*b, min_val, next, guard)
                        && self.is_nonneg_float_g(*a, next, guard))
            }
            Op::Bin(Bin::Sub, a, b) => {
                if let Some(kb) = self.float_k(*b).filter(|k| k.is_finite()) {
                    let lim = min_val + kb;
                    if lim.is_finite() && self.is_lower_bounded_ge_g(*a, lim, next, guard) {
                        return true;
                    }
                }
                if let Some(ka) = self.float_k(*a).filter(|k| k.is_finite()) {
                    let diff = (ka as f64) - (min_val as f64);
                    if diff.is_finite() {
                        let mut lim = diff as f32;
                        if lim.is_finite() {
                            if (ka as f64) - (lim as f64) < (min_val as f64) {
                                lim = lim.next_down();
                            }
                            if lim.is_finite()
                                && self.is_upper_bounded_le_g(*b, lim, next, guard)
                            {
                                return true;
                            }
                        }
                    }
                    if let Some(r) = Self::safe_neg_sq_radius(ka, min_val)
                        && let V::Inst(bi) = self.peel_guarded_float(*b, guard)
                        && let Op::Bin(Bin::Mul, x, y) = &self.insts[bi as usize].op
                        && self.same_float_val_g(*x, *y, guard)
                        && self.is_lower_bounded_ge_g(*x, -r, next, guard)
                        && self.is_upper_bounded_le_g(*x, r, next, guard)
                    {
                        return true;
                    }
                }
                self.is_lower_bounded_ge_g(*a, min_val, next, guard)
                    && self.is_upper_bounded_le_g(*b, 0.0, next, guard)
            }
            Op::Bin(Bin::Mul, a, b) => {
                if let Some(ka) = self.float_k(*a).filter(|k| k.is_finite() && *k != 0.0) {
                    let lim = min_val / ka;
                    if lim.is_finite() {
                        return if ka > 0.0 {
                            self.is_lower_bounded_ge_g(*b, lim, next, guard)
                        } else {
                            self.is_upper_bounded_le_g(*b, lim, next, guard)
                        };
                    }
                }
                if let Some(kb) = self.float_k(*b).filter(|k| k.is_finite() && *k != 0.0) {
                    let lim = min_val / kb;
                    if lim.is_finite() {
                        return if kb > 0.0 {
                            self.is_lower_bounded_ge_g(*a, lim, next, guard)
                        } else {
                            self.is_upper_bounded_le_g(*a, lim, next, guard)
                        };
                    }
                }
                if min_val > 0.0 {
                    let root = min_val.sqrt();
                    self.is_lower_bounded_ge_g(*a, root, next, guard)
                        && self.is_lower_bounded_ge_g(*b, root, next, guard)
                } else {
                    false
                }
            }
            Op::Bin(Bin::SDiv, a, b) if min_val > 0.0 => {
                if let Some(ka) = self.float_k(*a).filter(|k| k.is_finite() && *k > 0.0) {
                    let max_b = ka / min_val;
                    if max_b.is_finite()
                        && max_b > 0.0
                        && self.is_lower_bounded_ge_g(*b, 1e-30, next, guard)
                        && self.is_upper_bounded_le_g(*b, max_b, next, guard)
                    {
                        return true;
                    }
                }
                false
            }
            Op::Select(c, a, b) => {
                if guard == Some(Guard { cond: *c, want: true }) {
                    self.is_lower_bounded_ge_g(*a, min_val, next, guard)
                } else if guard == Some(Guard { cond: *c, want: false }) {
                    self.is_lower_bounded_ge_g(*b, min_val, next, guard)
                } else {
                    self.is_lower_bounded_ge_g(*a, min_val, next, guard)
                        && self.is_lower_bounded_ge_g(*b, min_val, next, guard)
                }
            }
            Op::Call(f, args) if self.flm3_is_dx_op(*f) => {
                let Some((_, code)) = args.first().and_then(|&x| self.int_k(x)) else {
                    return false;
                };
                match (code, &args[1..]) {
                    (12 | 13, [_]) => min_val <= -1.0,
                    (35, [a, b]) => {
                        self.is_lower_bounded_ge_g(*a, min_val, next, guard)
                            || self.is_lower_bounded_ge_g(*b, min_val, next, guard)
                    }
                    (36, [a, b]) => {
                        self.is_lower_bounded_ge_g(*a, min_val, next, guard)
                            && self.is_lower_bounded_ge_g(*b, min_val, next, guard)
                    }
                    (24, [x]) if min_val > 0.0 => {
                        let sq = min_val * min_val;
                        sq > 0.0 && self.is_lower_bounded_ge_g(*x, sq, next, guard)
                    }
                    (46, [a, b, c]) => {
                        let prod_nonneg = self.same_float_val_g(*a, *b, guard)
                            || (self.is_nonneg_float_g(*a, next, guard)
                                && self.is_nonneg_float_g(*b, next, guard))
                            || (self.is_upper_bounded_le_g(*a, 0.0, next, guard)
                                && self.is_upper_bounded_le_g(*b, 0.0, next, guard));
                        if prod_nonneg && self.is_lower_bounded_ge_g(*c, min_val, next, guard) {
                            return true;
                        }
                        if let Some(kc) = self.float_k(*c).filter(|k| k.is_finite()) {
                            if let Some(r) = Self::safe_neg_sq_radius(kc, min_val) {
                                let mag = if self.is_negation_of(*a, *b, guard) {
                                    Some(*b)
                                } else if self.is_negation_of(*b, *a, guard) {
                                    Some(*a)
                                } else {
                                    None
                                };
                                if let Some(m) = mag
                                    && self.is_lower_bounded_ge_g(m, -r, next, guard)
                                    && self.is_upper_bounded_le_g(m, r, next, guard)
                                {
                                    return true;
                                }
                            }
                            let rem = min_val - kc;
                            if rem.is_finite() {
                                if let Some(ka) =
                                    self.float_k(*a).filter(|k| k.is_finite() && *k != 0.0)
                                {
                                    let lim = rem / ka;
                                    if lim.is_finite() {
                                        return if ka > 0.0 {
                                            self.is_lower_bounded_ge_g(*b, lim, next, guard)
                                        } else {
                                            self.is_upper_bounded_le_g(*b, lim, next, guard)
                                        };
                                    }
                                }
                                if let Some(kb) =
                                    self.float_k(*b).filter(|k| k.is_finite() && *k != 0.0)
                                {
                                    let lim = rem / kb;
                                    if lim.is_finite() {
                                        return if kb > 0.0 {
                                            self.is_lower_bounded_ge_g(*a, lim, next, guard)
                                        } else {
                                            self.is_upper_bounded_le_g(*a, lim, next, guard)
                                        };
                                    }
                                }
                            }
                        }
                        false
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn sum_of_squares_contains(&self, dot: V, comp: V, depth: u32, guard: Option<Guard>) -> bool {
        let dot = self.peel_guarded_float(dot, guard);
        let Some(next) = depth.checked_sub(1) else {
            return false;
        };
        let same_mag = |x: V| -> bool {
            if self.same_float_val_g(x, comp, guard) {
                return true;
            }
            let px = self.peel_guarded_float(x, guard);
            let V::Inst(xi) = px else { return false };
            match &self.insts[xi as usize].op {
                Op::Bin(Bin::Sub, z, y) if self.float_k(*z) == Some(0.0) => {
                    self.same_float_val_g(*y, comp, guard)
                }
                Op::Call(f, a)
                    if self.flm3_is_dx_op(*f)
                        && a.first()
                            .and_then(|&c| self.int_k(c))
                            .is_some_and(|(_, c)| c == 6)
                        && a.len() == 2 =>
                {
                    self.same_float_val_g(a[1], comp, guard)
                }
                _ => false,
            }
        };
        let V::Inst(i) = dot else { return false };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Mul, a, b) => self.same_float_val_g(*a, *b, guard) && same_mag(*a),
            Op::Bin(Bin::Add, a, b) => {
                (self.sum_of_squares_contains(*a, comp, next, guard)
                    && self.is_nonneg_float_g(*b, next, guard))
                    || (self.sum_of_squares_contains(*b, comp, next, guard)
                        && self.is_nonneg_float_g(*a, next, guard))
            }
            Op::Call(f, args) if self.flm3_is_dx_op(*f) => {
                let Some((_, code)) = args.first().and_then(|&x| self.int_k(x)) else {
                    return false;
                };
                match (code, &args[1..]) {
                    (46, [a, b, c]) if self.same_float_val_g(*a, *b, guard) => {
                        (same_mag(*a) && self.is_nonneg_float_g(*c, next, guard))
                            || self.sum_of_squares_contains(*c, comp, next, guard)
                    }
                    (35, [a, b]) => {
                        (self.sum_of_squares_contains(*a, comp, next, guard)
                            && self.is_nonneg_float_g(*b, next, guard))
                            || (self.sum_of_squares_contains(*b, comp, next, guard)
                                && self.is_nonneg_float_g(*a, next, guard))
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn guarded_normalize_parts(
        &self,
        cond: V,
        t_val: V,
        f_val: V,
        guard: Option<Guard>,
    ) -> Option<(V, V)> {
        if self.float_k(t_val) != Some(0.0) {
            return None;
        }
        let pf = self.peel_guarded_float(f_val, guard);
        let V::Inst(fi) = pf else { return None };
        let Op::Bin(Bin::Mul, x, y) = &self.insts[fi as usize].op else {
            return None;
        };
        let rsqrt_arg = |u: V| -> Option<V> {
            let pu = self.peel_guarded_float(u, guard);
            let V::Inst(ui) = pu else { return None };
            let Op::Call(f, args) = &self.insts[ui as usize].op else {
                return None;
            };
            if self.flm3_is_dx_op(*f)
                && args.len() == 2
                && self.int_k(args[0]).is_some_and(|(_, c)| c == 25)
            {
                Some(args[1])
            } else {
                None
            }
        };
        let (comp, dot) = if let Some(dot) = rsqrt_arg(*y) {
            (*x, dot)
        } else if let Some(dot) = rsqrt_arg(*x) {
            (*y, dot)
        } else {
            return None;
        };
        let V::Inst(ci) = cond else { return None };
        let Op::Cmp(pred::OEQ, lhs, rhs) = &self.insts[ci as usize].op else {
            return None;
        };
        let tested = if self.float_k(*rhs) == Some(0.0) {
            *lhs
        } else if self.float_k(*lhs) == Some(0.0) {
            *rhs
        } else {
            return None;
        };
        let covers_comp = |u: V| -> bool {
            if self.same_float_val_g(u, comp, guard) {
                return true;
            }
            let pu = self.peel_guarded_float(u, guard);
            let V::Inst(ui) = pu else { return false };
            matches!(
                &self.insts[ui as usize].op,
                Op::Call(f, a)
                    if self.flm3_is_dx_op(*f)
                        && a.len() == 2
                        && self.int_k(a[0]).is_some_and(|(_, c)| c == 6)
                        && self.same_float_val_g(a[1], comp, guard)
            )
        };
        let cond_ok = if covers_comp(tested) {
            true
        } else if let V::Inst(ti) = self.peel_guarded_float(tested, guard) {
            match &self.insts[ti as usize].op {
                Op::Call(f, a)
                    if self.flm3_is_dx_op(*f)
                        && a.len() == 3
                        && self.int_k(a[0]).is_some_and(|(_, c)| c == 36) =>
                {
                    covers_comp(a[1]) || covers_comp(a[2])
                }
                _ => false,
            }
        } else {
            false
        };
        if cond_ok && self.sum_of_squares_contains(dot, comp, 10, guard) {
            Some((comp, dot))
        } else {
            None
        }
    }

    /// True when `arg` is `fmax(dot, eps)` with a finite normal positive constant `eps`
    /// (`>= f32::MIN_POSITIVE`) and `dot` cannot produce NaN/Inf.
    fn rsqrt_fmax_min_positive(&self, arg: V, guard: Option<Guard>) -> bool {
        let V::Inst(ai) = self.peel_guarded_float(arg, guard) else {
            return false;
        };
        let Op::Call(f, args) = &self.insts[ai as usize].op else {
            return false;
        };
        if !self.flm3_is_dx_op(*f)
            || args.len() != 3
            || !self.int_k(args[0]).is_some_and(|(_, c)| c == 35)
        {
            return false;
        }
        let check_pair = |dot: V, eps_v: V| -> bool {
            self.float_k(eps_v)
                .is_some_and(|k| k.is_normal() && k > 0.0)
                && !self.may_produce_nonfinite_g(dot, 64, guard)
        };
        check_pair(args[1], args[2]) || check_pair(args[2], args[1])
    }

    fn zero_guard_covers(&self, asked: V, target: V, guard: Option<Guard>) -> bool {
        let is_target_or_abs = |v: V| -> bool {
            let pv = self.peel_guarded_float(v, guard);
            if self.same_float_val_g(pv, target, guard) {
                return true;
            }
            let V::Inst(vi) = pv else { return false };
            matches!(
                &self.insts[vi as usize].op,
                Op::Call(f, args)
                    if self.flm3_is_dx_op(*f)
                        && args.len() == 2
                        && self.int_k(args[0]).is_some_and(|(_, c)| c == 6)
                        && self.same_float_val_g(args[1], target, guard)
            )
        };
        if is_target_or_abs(asked) {
            return true;
        }
        let pa = self.peel_guarded_float(asked, guard);
        let V::Inst(ai) = pa else { return false };
        if let Op::Call(f, args) = &self.insts[ai as usize].op
            && self.flm3_is_dx_op(*f)
            && args.len() == 3
            && self.int_k(args[0]).is_some_and(|(_, c)| c == 36)
        {
            return (is_target_or_abs(args[1]) && self.is_nonneg_float_g(args[2], 4, guard))
                || (is_target_or_abs(args[2]) && self.is_nonneg_float_g(args[1], 4, guard));
        }
        false
    }

    fn is_finite_pow_exp_arg(
        &self,
        x: V,
        depth: u32,
        guard: Option<Guard>,
        visit: &mut NonfiniteVisit,
    ) -> bool {
        let px = self.peel_guarded_float(x, guard);
        let V::Inst(xi) = px else { return false };
        let (mul_v, guarded_var) = match &self.insts[xi as usize].op {
            Op::Bin(Bin::Mul, _, _) => (px, None),
            Op::Select(cond, t_val, f_val) if self.float_k(*t_val) == Some(0.0) => {
                let V::Inst(ci) = *cond else { return false };
                let Op::Cmp(pred::OEQ, lhs, rhs) = &self.insts[ci as usize].op else {
                    return false;
                };
                let asked = if self.float_k(*lhs) == Some(0.0) {
                    *rhs
                } else if self.float_k(*rhs) == Some(0.0) {
                    *lhs
                } else {
                    return false;
                };
                (self.peel_guarded_float(*f_val, guard), Some(asked))
            }
            _ => return false,
        };
        let V::Inst(mi) = mul_v else { return false };
        let Op::Bin(Bin::Mul, a, b) = &self.insts[mi as usize].op else {
            return false;
        };
        let log2_arg = |u: V| -> Option<V> {
            let pu = self.peel_guarded_float(u, guard);
            let V::Inst(ui) = pu else { return None };
            let Op::Call(f, args) = &self.insts[ui as usize].op else {
                return None;
            };
            if self.flm3_is_dx_op(*f)
                && args.len() == 2
                && self.int_k(args[0]).is_some_and(|(_, c)| c == 23)
            {
                Some(args[1])
            } else {
                None
            }
        };
        let (u, k) = if let Some(u) = log2_arg(*a) {
            (u, *b)
        } else if let Some(u) = log2_arg(*b) {
            (u, *a)
        } else {
            return false;
        };
        if !self.is_nonneg_float_g(u, 6, guard) {
            return false;
        }
        let guarded_zero = guarded_var.is_some_and(|asked| {
            self.zero_guard_covers(asked, k, guard) || self.zero_guard_covers(asked, u, guard)
        });
        let range_ok = (self.is_upper_bounded_le_g(u, 1.0, 6, guard)
            && ((guarded_zero && self.is_nonneg_float_g(k, 6, guard))
                || self.is_lower_bounded_ge_g(k, 1e-6, 6, guard)))
            || self
                .float_k(self.peel_guarded_float(k, guard))
                .is_some_and(|kk| kk > 0.0 && kk <= 0.98);
        if !range_ok {
            return false;
        }
        let mark = visit.mark();
        if self.may_produce_nonfinite_inner(u, depth, guard, visit)
            || self.may_produce_nonfinite_inner(k, depth, guard, visit)
        {
            visit.rollback(mark);
            return false;
        }
        true
    }

    /// Full exception-source non-finiteness taint check (FLM3 sound helper).
    #[cfg(test)]
    pub(crate) fn may_produce_nonfinite(&self, v: V, depth: u32, guard: Option<V>) -> bool {
        self.may_produce_nonfinite_g(v, depth, guard.map(|cond| Guard { cond, want: true }))
    }

    fn may_produce_nonfinite_g(&self, v: V, depth: u32, guard: Option<Guard>) -> bool {
        if let Some(k) = self.float_k(v) {
            return !k.is_finite();
        }
        if !matches!(v, V::Inst(_)) {
            return false;
        }
        NonfiniteVisit::with_scratch(|visit| {
            self.may_produce_nonfinite_inner(v, depth, guard, visit)
        })
    }

    /// Backward dataflow cone of every `dx.op.isSpecialFloat.*` and `fcmp ord` / `uno`
    /// (including through LDS loads/stores). Kept active defensively in strictly sound
    /// `LARP_FLM3` so zero NaN/Inf class-check cones ever lose exact legacy-mul semantics.
    pub(crate) fn class_check_cone(&self) -> Vec<bool> {
        let mut protected = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |v: V, protected: &mut [bool], work: &mut Vec<u32>| {
            if let V::Inst(idx) = v
                && !protected[idx as usize]
            {
                protected[idx as usize] = true;
                work.push(idx);
            }
        };
        let mut has_stores = false;
        for blk in &self.blocks {
            for &i in &blk.body {
                match &self.insts[i as usize].op {
                    Op::Store(..) => has_stores = true,
                    Op::Cmp(p, a, b) if matches!(*p, pred::ORD | pred::UNO) => {
                        mark(*a, &mut protected, &mut work);
                        mark(*b, &mut protected, &mut work);
                    }
                    Op::Call(f, args) => {
                        let name = self.flm3_func_name(*f);
                        if name.starts_with("dx.op.isSpecialFloat.")
                            && let Some(&val) = args.get(1)
                        {
                            mark(val, &mut protected, &mut work);
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut seeded_lds = false;
        while let Some(i) = work.pop() {
            if matches!(self.insts[i as usize].op, Op::Load(..)) && has_stores && !seeded_lds {
                seeded_lds = true;
                for blk in &self.blocks {
                    for &s in &blk.body {
                        if let Op::Store(_, val) = self.insts[s as usize].op {
                            mark(val, &mut protected, &mut work);
                        }
                    }
                }
            }
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(v, &mut protected, &mut work);
            });
        }
        protected
    }

    fn select_arms_tainted(
        c: V,
        a: V,
        b: V,
        next: u32,
        guard: Option<Guard>,
        visit: &mut NonfiniteVisit,
        mut check_arm: impl FnMut(V, u32, Option<Guard>, &mut NonfiniteVisit) -> bool,
    ) -> bool {
        let mut arm_ok = |arm: V, want: bool| -> bool {
            let mark = visit.mark();
            if !check_arm(arm, next, guard, visit) {
                return true;
            }
            visit.rollback(mark);
            if !matches!(c, V::Inst(_)) || visit.refines >= NonfiniteVisit::MAX_REFINES {
                return false;
            }
            let refined = Some(Guard { cond: c, want });
            if refined == guard {
                return false;
            }
            visit.refines += 1;
            let mark2 = visit.mark();
            if !check_arm(arm, next, refined, visit) {
                return true;
            }
            visit.rollback(mark2);
            false
        };
        !(arm_ok(a, true) && arm_ok(b, false))
    }

    fn may_produce_nonfinite_inner(
        &self,
        v: V,
        depth: u32,
        guard: Option<Guard>,
        visit: &mut NonfiniteVisit,
    ) -> bool {
        if let Some(k) = self.float_k(v) {
            return !k.is_finite();
        }
        if let Some(bits) = self.half_k(v) {
            return bits & 0x7c00 == 0x7c00;
        }
        let V::Inst(i) = v else { return false };
        match visit.enter(0, guard, i) {
            VisitEnter::AlreadySeen => return false,
            VisitEnter::Exhausted => return true,
            VisitEnter::Proceed => {}
        }
        let Some(next) = depth.checked_sub(1) else {
            return true;
        };
        if self.bounded(v, next.min(6)).is_some() {
            return false;
        }
        match &self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp | Cast::SiToFp, _) => false,
            Op::Cast(Cast::FpTrunc, _) => true,
            Op::Cast(Cast::FpExt, x) => self.may_produce_nonfinite_inner(*x, next, guard, visit),
            Op::Cast(Cast::Bitcast, x) => {
                let ty = self.type_of(v);
                if matches!(self.types[ty.0 as usize], TypeDef::Half) {
                    self.may_produce_nonfinite_f16_bits(*x, depth, guard, visit)
                } else {
                    self.may_produce_nonfinite_bits(*x, ty, depth, guard, visit)
                }
            }
            Op::Bin(Bin::SDiv, a, b) => {
                let safe_denom = self.is_lower_bounded_ge_g(*b, 1e-18, 6, guard)
                    || self.is_nonzero_float_g(*b, 4, guard);
                if safe_denom {
                    self.may_produce_nonfinite_inner(*a, next, guard, visit)
                        || self.may_produce_nonfinite_inner(*b, next, guard, visit)
                } else {
                    true
                }
            }
            Op::Bin(Bin::UDiv | Bin::URem, _, _) => true,
            Op::Bin(Bin::Add | Bin::Sub | Bin::Mul, a, b) => {
                self.may_produce_nonfinite_inner(*a, next, guard, visit)
                    || self.may_produce_nonfinite_inner(*b, next, guard, visit)
            }
            Op::Select(c, a, b) => {
                if guard == Some(Guard { cond: *c, want: true }) {
                    self.may_produce_nonfinite_inner(*a, depth, guard, visit)
                } else if guard == Some(Guard { cond: *c, want: false }) {
                    self.may_produce_nonfinite_inner(*b, depth, guard, visit)
                } else {
                    if let Some((comp, dot)) = self.guarded_normalize_parts(*c, *a, *b, guard) {
                        return self.may_produce_nonfinite_inner(comp, next, guard, visit)
                            || self.may_produce_nonfinite_inner(dot, next, guard, visit);
                    }
                    Self::select_arms_tainted(*c, *a, *b, next, guard, visit, |arm, d, g, vis| {
                        self.may_produce_nonfinite_inner(arm, d, g, vis)
                    })
                }
            }
            Op::Phi(inc) => inc
                .iter()
                .any(|&(x, _)| x != v && self.may_produce_nonfinite_inner(x, next, None, visit)),
            Op::Call(f, args) if self.flm3_is_dx_op(*f) => {
                let Some((_, code)) = args.first().and_then(|&x| self.int_k(x)) else {
                    return false;
                };
                match (code, &args[1..]) {
                    (7, [_]) => false,
                    (24, [x]) => {
                        if self.is_nonneg_float_g(*x, 6, guard) {
                            self.may_produce_nonfinite_inner(*x, next, guard, visit)
                        } else {
                            true
                        }
                    }
                    (25, [x]) => {
                        if self.is_lower_bounded_ge_g(*x, 1e-30, 6, guard)
                            || self.guard_implies_rel(guard, *x, GuardReq::Pos)
                        {
                            self.may_produce_nonfinite_inner(*x, next, guard, visit)
                        } else {
                            true
                        }
                    }
                    (21, [x]) => {
                        if self.is_finite_pow_exp_arg(*x, next, guard, visit) {
                            return false;
                        }
                        if self.is_upper_bounded_le_g(*x, 126.0, 6, guard) {
                            return self.may_produce_nonfinite_inner(*x, next, guard, visit);
                        }
                        true
                    }
                    (23, [x]) => {
                        if self.is_lower_bounded_ge_g(*x, 1e-30, 6, guard)
                            || self.guard_implies_rel(guard, *x, GuardReq::Pos)
                        {
                            self.may_produce_nonfinite_inner(*x, next, guard, visit)
                        } else {
                            true
                        }
                    }
                    (14..=20, _) => true,
                    (6 | 12 | 13 | 22 | 26..=29, [x]) => {
                        self.may_produce_nonfinite_inner(*x, next, guard, visit)
                    }
                    (35 | 36, [a, b]) => {
                        self.may_produce_nonfinite_inner(*a, next, guard, visit)
                            || self.may_produce_nonfinite_inner(*b, next, guard, visit)
                    }
                    (46, [a, b, c]) => {
                        self.may_produce_nonfinite_inner(*a, next, guard, visit)
                            || self.may_produce_nonfinite_inner(*b, next, guard, visit)
                            || self.may_produce_nonfinite_inner(*c, next, guard, visit)
                    }
                    (83..=86 | 117 | 118 | 119 | 121 | 122 | 123, [x, ..]) => {
                        self.may_produce_nonfinite_inner(*x, next, None, visit)
                    }
                    (131, [x]) => self.may_produce_nonfinite_f16_bits(*x, next, guard, visit),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn may_produce_nonfinite_bits(
        &self,
        bits: V,
        float_ty: Ty,
        depth: u32,
        guard: Option<Guard>,
        visit: &mut NonfiniteVisit,
    ) -> bool {
        if let Some((w, k)) = self.int_k(bits) {
            return w == 32 && !f32::from_bits(k as u32).is_finite();
        }
        let V::Inst(j) = bits else { return false };
        match visit.enter(1, guard, j) {
            VisitEnter::AlreadySeen => return false,
            VisitEnter::Exhausted => return true,
            VisitEnter::Proceed => {}
        }
        let Some(next) = depth.checked_sub(1) else {
            return true;
        };
        match &self.insts[j as usize].op {
            Op::Cast(Cast::Bitcast, y) if self.type_of(*y) == float_ty => {
                self.may_produce_nonfinite_inner(*y, depth, guard, visit)
            }
            Op::Select(c, a, b) => {
                if guard == Some(Guard { cond: *c, want: true }) {
                    self.may_produce_nonfinite_bits(*a, float_ty, depth, guard, visit)
                } else if guard == Some(Guard { cond: *c, want: false }) {
                    self.may_produce_nonfinite_bits(*b, float_ty, depth, guard, visit)
                } else {
                    Self::select_arms_tainted(*c, *a, *b, next, guard, visit, |arm, d, g, vis| {
                        self.may_produce_nonfinite_bits(arm, float_ty, d, g, vis)
                    })
                }
            }
            Op::Phi(inc) => inc.iter().any(|&(u, _)| {
                u != bits && self.may_produce_nonfinite_bits(u, float_ty, next, None, visit)
            }),
            Op::Bin(Bin::And, a, b) => {
                let check = |u: V, v: &mut NonfiniteVisit| {
                    self.int_k(u).is_none()
                        && self.may_produce_nonfinite_bits(u, float_ty, next, guard, v)
                };
                check(*a, visit) || check(*b, visit)
            }
            Op::Bin(Bin::Xor | Bin::Or, a, b) => {
                let sign_only =
                    |u: V| self.int_k(u).is_some_and(|(_, k)| k == 0 || k == 0x8000_0000);
                if sign_only(*a) {
                    self.may_produce_nonfinite_bits(*b, float_ty, next, guard, visit)
                } else if sign_only(*b) {
                    self.may_produce_nonfinite_bits(*a, float_ty, next, guard, visit)
                } else {
                    true
                }
            }
            Op::Call(f, args) if self.flm3_is_dx_op(*f) => {
                match args.first().and_then(|&c| self.int_k(c)) {
                    Some((_, 117 | 118 | 119 | 121 | 122 | 123)) if args.len() >= 2 => {
                        self.may_produce_nonfinite_bits(args[1], float_ty, next, None, visit)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn may_produce_nonfinite_f16_bits(
        &self,
        bits: V,
        depth: u32,
        guard: Option<Guard>,
        visit: &mut NonfiniteVisit,
    ) -> bool {
        if let Some((_, k)) = self.int_k(bits) {
            return ((k as u32) & 0x7c00) == 0x7c00;
        }
        let V::Inst(j) = bits else { return false };
        match visit.enter(2, guard, j) {
            VisitEnter::AlreadySeen => return false,
            VisitEnter::Exhausted => return true,
            VisitEnter::Proceed => {}
        }
        let Some(next) = depth.checked_sub(1) else {
            return true;
        };
        match &self.insts[j as usize].op {
            Op::Cast(Cast::Bitcast, y) => match self.types[self.type_of(*y).0 as usize] {
                TypeDef::Half => self.may_produce_nonfinite_inner(*y, next, guard, visit),
                TypeDef::Float => true,
                _ => self.may_produce_nonfinite_f16_bits(*y, next, guard, visit),
            },
            Op::Cast(Cast::Trunc, inner) => {
                self.may_produce_nonfinite_f16_bits(*inner, next, guard, visit)
            }
            Op::Cast(Cast::ZExt, inner) => {
                if self.int_bits(self.type_of(*inner)).is_some_and(|w| w < 15) {
                    false
                } else {
                    self.may_produce_nonfinite_f16_bits(*inner, next, guard, visit)
                }
            }
            Op::Cast(Cast::SExt, inner) => {
                if self.int_bits(self.type_of(*inner)).is_some_and(|w| w < 16) {
                    true
                } else {
                    self.may_produce_nonfinite_f16_bits(*inner, next, guard, visit)
                }
            }
            Op::Select(c, a, b) => {
                if guard == Some(Guard { cond: *c, want: true }) {
                    self.may_produce_nonfinite_f16_bits(*a, depth, guard, visit)
                } else if guard == Some(Guard { cond: *c, want: false }) {
                    self.may_produce_nonfinite_f16_bits(*b, depth, guard, visit)
                } else {
                    Self::select_arms_tainted(*c, *a, *b, next, guard, visit, |arm, d, g, vis| {
                        self.may_produce_nonfinite_f16_bits(arm, d, g, vis)
                    })
                }
            }
            Op::Phi(inc) => inc.iter().any(|&(u, _)| {
                u != bits && self.may_produce_nonfinite_f16_bits(u, next, None, visit)
            }),
            Op::Bin(Bin::And, a, b) => {
                let clears_exp =
                    |u: V| self.int_k(u).is_some_and(|(_, k)| ((k as u32) & 0x7c00) != 0x7c00);
                if clears_exp(*a) || clears_exp(*b) {
                    return false;
                }
                let check = |u: V, v: &mut NonfiniteVisit| {
                    self.int_k(u).is_none()
                        && self.may_produce_nonfinite_f16_bits(u, next, guard, v)
                };
                check(*a, visit) || check(*b, visit)
            }
            Op::Bin(Bin::Or, a, b) => {
                let low_zero = |u: V| (self.known_zero_bits(u, 32, 4) & 0xffff) == 0xffff;
                let sign_only = |u: V| {
                    self.int_k(u)
                        .is_some_and(|(_, k)| matches!((k as u32) & 0xffff, 0 | 0x8000))
                };
                if low_zero(*a) || sign_only(*a) {
                    self.may_produce_nonfinite_f16_bits(*b, next, guard, visit)
                } else if low_zero(*b) || sign_only(*b) {
                    self.may_produce_nonfinite_f16_bits(*a, next, guard, visit)
                } else {
                    true
                }
            }
            Op::Bin(Bin::Xor, a, b) => {
                let sign_only = |u: V| {
                    self.int_k(u)
                        .is_some_and(|(_, k)| matches!((k as u32) & 0xffff, 0 | 0x8000))
                };
                if sign_only(*a) {
                    self.may_produce_nonfinite_f16_bits(*b, next, guard, visit)
                } else if sign_only(*b) {
                    self.may_produce_nonfinite_f16_bits(*a, next, guard, visit)
                } else {
                    true
                }
            }
            Op::Bin(Bin::LShr, x, sh) => match self.int_k(*sh) {
                Some((_, 16)) => self.may_produce_nonfinite_f16_high_bits(*x, next, guard, visit),
                Some((_, 0)) => self.may_produce_nonfinite_f16_bits(*x, next, guard, visit),
                Some((32, s)) if s >= 22 => false,
                _ => true,
            },
            Op::Bin(Bin::Shl, x, sh) => match self.int_k(*sh) {
                Some((_, 0)) => self.may_produce_nonfinite_f16_bits(*x, next, guard, visit),
                Some((_, s)) if s >= 16 => false,
                _ => true,
            },
            Op::Extract(..) | Op::Load(..) | Op::Cmp(..) => false,
            Op::Call(f, args) if self.flm3_is_dx_op(*f) => {
                match args.first().and_then(|&c| self.int_k(c)) {
                    Some((_, 130)) => true,
                    Some((_, 117 | 118 | 119 | 121 | 122 | 123)) if args.len() >= 2 => {
                        self.may_produce_nonfinite_f16_bits(args[1], next, None, visit)
                    }
                    _ => false,
                }
            }
            _ => true,
        }
    }

    fn may_produce_nonfinite_f16_high_bits(
        &self,
        bits: V,
        depth: u32,
        guard: Option<Guard>,
        visit: &mut NonfiniteVisit,
    ) -> bool {
        if let Some((_, k)) = self.int_k(bits) {
            return (((k as u32) >> 16) & 0x7c00) == 0x7c00;
        }
        let V::Inst(j) = bits else { return false };
        match visit.enter(3, guard, j) {
            VisitEnter::AlreadySeen => return false,
            VisitEnter::Exhausted => return true,
            VisitEnter::Proceed => {}
        }
        let Some(next) = depth.checked_sub(1) else {
            return true;
        };
        match &self.insts[j as usize].op {
            Op::Bin(Bin::Shl, y, sh) => match self.int_k(*sh) {
                Some((_, 16)) => self.may_produce_nonfinite_f16_bits(*y, next, guard, visit),
                Some((_, 0)) => self.may_produce_nonfinite_f16_high_bits(*y, next, guard, visit),
                _ => true,
            },
            Op::Bin(Bin::LShr, y, sh) => match self.int_k(*sh) {
                Some((_, 0)) => self.may_produce_nonfinite_f16_high_bits(*y, next, guard, visit),
                Some((32, s)) if s >= 6 => false,
                _ => true,
            },
            Op::Bin(Bin::And, a, b) => {
                let clears_exp = |u: V| {
                    self.int_k(u)
                        .is_some_and(|(_, k)| (((k as u32) >> 16) & 0x7c00) != 0x7c00)
                };
                if clears_exp(*a) || clears_exp(*b) {
                    return false;
                }
                let check = |u: V, v: &mut NonfiniteVisit| {
                    self.int_k(u).is_none()
                        && self.may_produce_nonfinite_f16_high_bits(u, next, guard, v)
                };
                check(*a, visit) || check(*b, visit)
            }
            Op::Bin(Bin::Or, a, b) => {
                let high_zero = |u: V| (self.known_zero_bits(u, 32, 4) & 0xffff_0000) == 0xffff_0000;
                let sign_only = |u: V| {
                    self.int_k(u)
                        .is_some_and(|(_, k)| matches!((k as u32) >> 16, 0 | 0x8000))
                };
                if high_zero(*a) || sign_only(*a) {
                    self.may_produce_nonfinite_f16_high_bits(*b, next, guard, visit)
                } else if high_zero(*b) || sign_only(*b) {
                    self.may_produce_nonfinite_f16_high_bits(*a, next, guard, visit)
                } else {
                    true
                }
            }
            Op::Bin(Bin::Xor, a, b) => {
                let sign_only = |u: V| {
                    self.int_k(u)
                        .is_some_and(|(_, k)| matches!((k as u32) >> 16, 0 | 0x8000))
                };
                if sign_only(*a) {
                    self.may_produce_nonfinite_f16_high_bits(*b, next, guard, visit)
                } else if sign_only(*b) {
                    self.may_produce_nonfinite_f16_high_bits(*a, next, guard, visit)
                } else {
                    true
                }
            }
            Op::Cast(Cast::ZExt, inner) => {
                if self.int_bits(self.type_of(*inner)).is_some_and(|w| w <= 16) {
                    false
                } else {
                    self.may_produce_nonfinite_f16_high_bits(*inner, next, guard, visit)
                }
            }
            Op::Cast(Cast::Bitcast, y) => match self.types[self.type_of(*y).0 as usize] {
                TypeDef::Float => true,
                _ => self.may_produce_nonfinite_f16_high_bits(*y, next, guard, visit),
            },
            Op::Select(c, a, b) => {
                if guard == Some(Guard { cond: *c, want: true }) {
                    self.may_produce_nonfinite_f16_high_bits(*a, depth, guard, visit)
                } else if guard == Some(Guard { cond: *c, want: false }) {
                    self.may_produce_nonfinite_f16_high_bits(*b, depth, guard, visit)
                } else {
                    Self::select_arms_tainted(*c, *a, *b, next, guard, visit, |arm, d, g, vis| {
                        self.may_produce_nonfinite_f16_high_bits(arm, d, g, vis)
                    })
                }
            }
            Op::Phi(inc) => inc.iter().any(|&(u, _)| {
                u != bits && self.may_produce_nonfinite_f16_high_bits(u, next, None, visit)
            }),
            Op::Extract(..) | Op::Load(..) | Op::Cmp(..) => false,
            Op::Call(f, args) if self.flm3_is_dx_op(*f) => {
                match args.first().and_then(|&c| self.int_k(c)) {
                    Some((_, 130)) => false,
                    Some((_, 117 | 118 | 119 | 121 | 122 | 123)) if args.len() >= 2 => {
                        self.may_produce_nonfinite_f16_high_bits(args[1], next, None, visit)
                    }
                    _ => false,
                }
            }
            _ => true,
        }
    }

    /// Bits within `mask(bits)` that are provably zero for integer value `v`.
    fn known_zero_bits(&self, v: V, bits: u32, depth: u32) -> u64 {
        let all = mask(bits);
        if let Some((_, k)) = self.int_k(v) {
            return (!k) & all;
        }
        let V::Inst(id) = v else { return 0 };
        let Some(next) = depth.checked_sub(1) else {
            return 0;
        };
        match self.insts[id as usize].op {
            Op::Cast(Cast::ZExt, src) => {
                let Some(sb) = self.int_bits(self.type_of(src)) else {
                    return 0;
                };
                let high_zeros = (!mask(sb)) & all;
                let low_zeros = self.known_zero_bits(src, sb, next) & mask(sb);
                (high_zeros | low_zeros) & all
            }
            Op::Bin(Bin::And, x, y) => {
                (self.known_zero_bits(x, bits, next) | self.known_zero_bits(y, bits, next)) & all
            }
            Op::Bin(Bin::Or, x, y) => {
                (self.known_zero_bits(x, bits, next) & self.known_zero_bits(y, bits, next)) & all
            }
            Op::Bin(Bin::Shl, x, sh) => {
                if let Some((_, s)) = self.int_k(sh)
                    && s < u64::from(bits)
                {
                    let s = s as u32;
                    let low = if s == 0 { 0 } else { mask(s) };
                    ((self.known_zero_bits(x, bits, next) << s) | low) & all
                } else {
                    0
                }
            }
            Op::Bin(Bin::LShr, x, sh) => {
                if let Some((_, s)) = self.int_k(sh)
                    && s < u64::from(bits)
                {
                    let s = s as u32;
                    let high = (!mask(bits - s)) & all;
                    ((self.known_zero_bits(x, bits, next) >> s) | high) & all
                } else {
                    0
                }
            }
            Op::Select(_, t, f) => {
                (self.known_zero_bits(t, bits, next) & self.known_zero_bits(f, bits, next)) & all
            }
            _ => 0,
        }
    }
}

#[cfg(test)]
mod flm3_tests {
    use super::*;
    use crate::emit::{parse_flm3, with_flm3};

    fn make_unary(m: &mut Module, b: usize, op_code: u32, x: V) -> V {
        let f32t = m.float();
        let i32t = m.int(32);
        let fty = m.func_ty(f32t, vec![i32t, f32t]);
        let f = m.function("dx.op.unary.f32", fty, Some(Attr::ReadNone), false);
        let c = m.i32(op_code);
        m.call(b, f, vec![c, x])
    }

    fn make_binary(m: &mut Module, b: usize, op_code: u32, a: V, bb: V) -> V {
        let f32t = m.float();
        let i32t = m.int(32);
        let fty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        let f = m.function("dx.op.binary.f32", fty, Some(Attr::ReadNone), false);
        let c = m.i32(op_code);
        m.call(b, f, vec![c, a, bb])
    }

    #[test]
    fn sound_log_of_positive_lower_bound_is_proven_finite() {
        let mut m = Module::default();
        let b = m.new_block();
        let f32t = m.float();
        let ptr = m.global("in", f32t, 3);
        let x = m.load(b, ptr);
        let eps = m.f32(1e-6f32.to_bits());
        let clamped = make_binary(&mut m, b, 35, x, eps); // FMax(x, 1e-6)
        let lg_clamped = make_unary(&mut m, b, 23, clamped); // Log(max(x, 1e-6))
        let lg_raw = make_unary(&mut m, b, 23, x); // Log(x) — unbounded, may be -Inf/NaN

        assert!(!m.may_produce_nonfinite(lg_clamped, 64, None));
        assert!(m.may_produce_nonfinite(lg_raw, 64, None));
    }

    #[test]
    fn class_cone_mul_defensively_preserves_legacy_mul_guard_feeding_is_special_float() {
        let mut s = crate::emit::shader::Shader::new(false);
        let b = s.entry;
        let ptr = s.m.global("in", s.t.f32, 3);
        let [a, x, y, z] = std::array::from_fn(|_| s.m.load(b, ptr));
        let zero = s.m.f32(0);

        // Even with finite saturated operands, g1 feeds dx.op.isSpecialFloat.f32 -> protected!
        let sa = make_unary(&mut s.m, b, 7, a);
        let sx = make_unary(&mut s.m, b, 7, x);
        let m1 = s.m.bin(b, Bin::Mul, sa, sx);
        let c1 = s.m.cmp(b, pred::OEQ, sa, zero);
        let g1 = s.m.select(b, c1, zero, m1);
        s.m.mark_legacy_mul_guard(g1);
        let chk = s.op(b, "isSpecialFloat.f32", Attr::ReadNone, s.t.i1, 10, &[g1]);

        // Unprotected legacy mul over finite operands outside class cone -> stripped soundly!
        let sy = make_unary(&mut s.m, b, 7, y);
        let sz = make_unary(&mut s.m, b, 7, z);
        let sum = s.m.bin(b, Bin::Add, sy, sz);
        let m2 = s.m.bin(b, Bin::Mul, sum, sz);
        let c2 = s.m.cmp(b, pred::OEQ, sum, zero);
        let g2 = s.m.select(b, c2, zero, m2);
        s.m.mark_legacy_mul_guard(g2);

        let kept = s.m.select(b, chk, g1, g2);
        let zero_i32 = s.m.i32(0);
        let col0 = s.m.i8(0);
        s.op(
            b,
            "storeOutput.f32",
            Attr::NoUnwind,
            s.t.void,
            5,
            &[zero_i32, zero_i32, col0, kept],
        );
        s.m.terminate(b, Term::Ret);

        let cone = s.m.class_check_cone();
        let V::Inst(i1) = g1 else { unreachable!() };
        let V::Inst(i2) = g2 else { unreachable!() };
        assert!(cone[i1 as usize], "g1 must be inside class_check_cone");
        assert!(!cone[i2 as usize], "g2 must be outside class_check_cone");

        let before = flm3_stage0_stats();
        let (changed, simplified) = s.m.simplify_legacy_mul_guards(false);
        let after = flm3_stage0_stats();
        assert!(changed);
        assert!(after.0 > before.0, "FLM3_SIMPLIFIED must increment");
        let V::Inst(mi1) = m1 else { unreachable!() };
        let V::Inst(mi2) = m2 else { unreachable!() };
        assert!(
            !simplified[mi1 as usize],
            "defensive class-cone legacy_mul must NOT be stripped"
        );
        assert!(
            simplified[mi2 as usize],
            "finite unprotected legacy_mul outside cone must be stripped"
        );
    }

    #[test]
    fn flm3_policy_default_on_with_kill_switch() {
        assert!(parse_flm3(None));
        assert!(parse_flm3(Some("")));
        assert!(parse_flm3(Some("   ")));
        assert!(parse_flm3(Some("1")));
        assert!(parse_flm3(Some("on")));
        assert!(parse_flm3(Some("true")));
        assert!(parse_flm3(Some("yes")));
        assert!(!parse_flm3(Some("0")));
        assert!(!parse_flm3(Some("off")));
        assert!(!parse_flm3(Some("OFF")));
        assert!(!parse_flm3(Some("false")));
        assert!(!parse_flm3(Some("no")));
    }

    #[test]
    fn fuse_fmad_candidates_forgets_hint_and_respects_strict_fp() {
        let mut s = crate::emit::shader::Shader::new(false);
        let b = s.entry;
        let ptr = s.m.global("in", s.t.f32, 3);
        let [a, x, acc, b2] = std::array::from_fn(|_| s.m.load(b, ptr));
        let prod = s.m.bin(b, Bin::Mul, a, x);
        let sum = s.m.bin(b, Bin::Add, prod, acc);
        s.m.mark_fmad_candidate(sum);

        let prod_strict = s.m.bin(b, Bin::Mul, a, b2);
        let sum_strict = s.m.bin(b, Bin::Add, prod_strict, acc);
        s.m.mark_fmad_candidate(sum_strict);
        s.m.keep_strict(sum_strict);

        let (zero, col) = (s.m.i32(0), s.m.i8(0));
        let out = s.m.bin(b, Bin::Add, sum, sum_strict);
        s.op(
            b,
            "storeOutput.f32",
            Attr::NoUnwind,
            s.t.void,
            5,
            &[zero, zero, col, out],
        );
        s.m.terminate(b, Term::Ret);
        let V::Inst(prod_id) = prod else { unreachable!() };
        let V::Inst(prod_strict_id) = prod_strict else {
            unreachable!()
        };
        let V::Inst(sum_id) = sum else { unreachable!() };
        let V::Inst(sum_strict_id) = sum_strict else {
            unreachable!()
        };
        let mut simplified = vec![false; s.m.insts.len()];
        simplified[prod_id as usize] = true;
        simplified[prod_strict_id as usize] = true;
        assert_eq!(s.m.verify(), Ok(()));

        let before = flm3_stage0_stats();
        assert!(s.m.fuse_fmad_candidates(&simplified));
        let after = flm3_stage0_stats();
        assert!(after.1 > before.1, "FLM3_FMAD_FUSED must increment");
        assert!(matches!(s.m.insts[sum_id as usize].op, Op::Call(..)));
        assert!(matches!(
            s.m.insts[sum_strict_id as usize].op,
            Op::Bin(Bin::Add, ..)
        ));
        assert!(!s.m.fmad_candidates.contains(&sum_id));
        assert!(s.m.fmad_candidates.contains(&sum_strict_id));
        assert_eq!(s.m.verify(), Ok(()));
    }

    #[test]
    fn with_flm3_disables_flm3_in_optimise() {
        let build = || {
            let mut s = crate::emit::shader::Shader::new(false);
            let b = s.entry;
            let ptr = s.m.global("in", s.t.f32, 3);
            let [a, x] = std::array::from_fn(|_| s.m.load(b, ptr));
            // Signed finite operand: existing FOLD `both_nonneg_finite` cannot strip it;
            // only FLM3 `exp_bounds()` strips it when `LARP_FLM3` is enabled.
            let lo = s.m.f32((-2.0f32).to_bits());
            let hi = s.m.f32(4.0f32.to_bits());
            let floored = make_binary(&mut s.m, b, 35, a, lo);
            let clamped = make_binary(&mut s.m, b, 36, floored, hi);
            let sx = make_unary(&mut s.m, b, 7, x);
            let prod = s.m.bin(b, Bin::Mul, clamped, sx);
            let zero = s.m.f32(0);
            let c = s.m.cmp(b, pred::OEQ, clamped, zero);
            let g = s.m.select(b, c, zero, prod);
            s.m.mark_legacy_mul_guard(g);
            let (zero_i32, col) = (s.m.i32(0), s.m.i8(0));
            s.op(
                b,
                "storeOutput.f32",
                Attr::NoUnwind,
                s.t.void,
                5,
                &[zero_i32, zero_i32, col, g],
            );
            s.m.terminate(b, Term::Ret);
            let V::Inst(gid) = g else { unreachable!() };
            (s.m, b, gid)
        };
        let (mut m_off, b_off, gid_off) = build();
        with_flm3(false, || m_off.optimise(FOLD | FACTS));
        assert!(
            m_off.blocks[b_off].body.contains(&gid_off),
            "LARP_FLM3=0 must keep guard untouched"
        );

        let (mut m_on, b_on, gid_on) = build();
        let before = flm3_stage0_stats();
        with_flm3(true, || m_on.optimise(FOLD | FACTS));
        let after = flm3_stage0_stats();
        assert!(
            !m_on.blocks[b_on].body.contains(&gid_on),
            "LARP_FLM3=1 must strip signed finite guard via exp_bounds"
        );
        assert!(after.0 > before.0, "FLM3_SIMPLIFIED must increment");
    }

    #[test]
    fn rsqrt_fmax_min_positive_drops_zero_select_only_when_sound() {
        let build = |taint_dot: bool| {
            let mut s = crate::emit::shader::Shader::new(false);
            let b = s.entry;
            let ptr = s.m.global("in", s.t.f32, 3);
            let [cx, cy] = std::array::from_fn(|_| s.m.load(b, ptr));
            let cx2 = s.m.bin(b, Bin::Mul, cx, cx);
            let cy_term = if taint_dot {
                let d = s.m.bin(b, Bin::SDiv, cy, cx);
                s.m.bin(b, Bin::Mul, d, d)
            } else {
                s.m.bin(b, Bin::Mul, cy, cy)
            };
            let dot = s.m.bin(b, Bin::Add, cx2, cy_term);
            let eps = s.m.f32(f32::MIN_POSITIVE.to_bits());
            let clamped = make_binary(&mut s.m, b, 35, dot, eps);
            let r = make_unary(&mut s.m, b, 25, clamped);
            let prod = s.m.bin(b, Bin::Mul, cx, r);
            let zero = s.m.f32(0);
            let c = s.m.cmp(b, pred::OEQ, cx, zero);
            let g = s.m.select(b, c, zero, prod);
            s.m.mark_legacy_mul_guard(g);
            let (zero_i32, col) = (s.m.i32(0), s.m.i8(0));
            s.op(
                b,
                "storeOutput.f32",
                Attr::NoUnwind,
                s.t.void,
                5,
                &[zero_i32, zero_i32, col, g],
            );
            s.m.terminate(b, Term::Ret);
            let V::Inst(gid) = g else { unreachable!() };
            (s.m, b, gid)
        };

        // Default ON + `!zero_sign` + finite dot: zero-select dropped.
        let (mut m_ok, b_ok, gid_ok) = build(false);
        let prev = TEST_FLM3_RSQRT_FMAX.replace(Some(true));
        let (changed_ok, _) = m_ok.simplify_legacy_mul_guards(false);
        TEST_FLM3_RSQRT_FMAX.set(prev);
        assert!(changed_ok && !m_ok.blocks[b_ok].body.contains(&gid_ok));
        assert_eq!(m_ok.verify(), Ok(()));

        // Kill-switch `LARP_FLM3_RSQRT_FMAX=0`: guard kept.
        let (mut m_off, b_off, gid_off) = build(false);
        let prev = TEST_FLM3_RSQRT_FMAX.replace(Some(false));
        let (changed_off, _) = m_off.simplify_legacy_mul_guards(false);
        TEST_FLM3_RSQRT_FMAX.set(prev);
        assert!(!changed_off && m_off.blocks[b_off].body.contains(&gid_off));

        // `SOUND_LEGACY_MULS` (`zero_sign == true`): guard kept to preserve `-0.0` sign.
        let (mut m_zs, b_zs, gid_zs) = build(false);
        let prev = TEST_FLM3_RSQRT_FMAX.replace(Some(true));
        let (changed_zs, _) = m_zs.simplify_legacy_mul_guards(true);
        TEST_FLM3_RSQRT_FMAX.set(prev);
        assert!(!changed_zs && m_zs.blocks[b_zs].body.contains(&gid_zs));

        // Tainted non-finite dot (`SDiv`): guard kept.
        let (mut m_taint, b_taint, gid_taint) = build(true);
        let prev = TEST_FLM3_RSQRT_FMAX.replace(Some(true));
        let (changed_taint, _) = m_taint.simplify_legacy_mul_guards(false);
        TEST_FLM3_RSQRT_FMAX.set(prev);
        assert!(!changed_taint && m_taint.blocks[b_taint].body.contains(&gid_taint));
    }
}
