//! Compute groups of several rows declared as one row on native Windows AMD
//! (`S-23`, ported from `02-larpcity de33f7df2` `#1449` by `gamingwithhomie`,
//! idea `cokko22` `Heatwave`, GPL-3.0-or-later).
//!
//! A console wave takes its threads row by row. AMD's compiler assigns threads
//! of a 2D/3D compute group (`8x8`) to waves in 2x2 quads (for compute
//! derivatives), placing lanes differently across the screen than the console
//! shader assumed. Declaring an eligible group as `[numthreads(X*Y*Z, 1, 1)]`
//! restores console row-major wave coherence (`101.5 -> 57.9 us`, `-43%` on
//! RX 6650 XT).
//!
//! Each thread reconstructs its `(x, y, z)` coordinates from
//! `dx.op.flattenedThreadIdInGroup.i32` (opcode `96`), which Direct3D numbers
//! row by row (`z * X * Y + y * X + x`).
//!
//! **CRITICAL EXCLUSIONS:** Any program that could observe wave/quad lane
//! membership or thread execution order keeps its original group shape:
//! - `SEE_LANES` ops (`wave*`, `quad*`, `isHelperLane`, implicit-LOD `sample.*`,
//!   `threadId.*`, `atomicCompareExchange`, `bufferUpdateCounter`)
//! - DXIL `unary.*` opcodes `83..=86` (`DerivCoarseX/Y`, `DerivFineX/Y`)
//! - Any write or atomic on group shared memory (`addrspace(3)` LDS)
//! - Any `atomicBinOp` whose old value is used, any exchange (`op >= 8`), or
//!   any shader mixing distinct atomic op kinds.

use super::*;

/// DXIL operations whose result or side effect depends on lane layout or thread
/// ordering, matched by prefix after stripping `"dx.op."`.
/// Derivatives are encoded as `unary.*` opcodes `83..=86` (`DERIVATIVES`).
const SEE_LANES: &[&str] = &[
    "wave",
    "quad",
    "isHelperLane",
    "sample.",
    "sampleBias",
    "sampleCmp.",
    "sampleCmpBias",
    "calculateLOD",
    "threadId.",
    "atomicCompareExchange",
    "bufferUpdateCounter",
    "barrier",
];

/// DXIL `unary.*` opcodes for coarse/fine screen-space derivatives (`ddx`/`ddy`).
const DERIVATIVES: std::ops::RangeInclusive<i64> = 83..=86;

impl Module {
    /// Rewrites a multi-row compute module (`x >= 2 && y >= 2 && z >= 1`) so its
    /// threadgroup can be declared as `[x * y * z, 1, 1]`. Returns `true` iff the
    /// module is safe to linearize (and has been rewritten with unused
    /// `threadIdInGroup` declarations cleaned up).
    pub(in crate::emit) fn one_row(&mut self, threads: [u32; 3]) -> bool {
        let [x, y, z] = threads;
        let Some(total) = x.checked_mul(y).and_then(|xy| xy.checked_mul(z)) else {
            return false;
        };
        if x < 2 || y < 2 || z == 0 || total == 0 || !self.order_unseen() {
            return false;
        }
        let reached = self.reached();
        let mut asked = Vec::new();
        for (b, _) in reached.iter().enumerate().filter(|&(_, &r)| r) {
            for &i in &self.blocks[b].body {
                if let Op::Call(f, args) = &self.insts[i as usize].op
                    && self.funcs[*f as usize].name == "dx.op.threadIdInGroup.i32"
                {
                    let Some(c @ 0..=2) = args.get(1).and_then(|&c| self.int_value(c)) else {
                        return false;
                    };
                    asked.push((b, i, c as usize));
                }
            }
        }
        if asked.is_empty() {
            return true;
        }

        let i32t = self.int(32);
        let ty = self.func_ty(i32t, vec![i32t]);
        self.ptr(ty);
        let flat = self.function(
            "dx.op.flattenedThreadIdInGroup.i32",
            ty,
            Some(Attr::ReadNone),
            false,
        );
        let opcode = self.i32(96);
        let at = self.new_block();
        let index = self.call(at, flat, vec![opcode]);
        let mut place = [None; 3];
        let mut repl: FxHashMap<u32, V> = FxHashMap::default();
        for (b, i, c) in asked {
            let own = *place[c].get_or_insert_with(|| {
                let (below, size, more) = [(1, x, y * z), (x, y, z), (x * y, z, 1)][c];
                self.place_in_group(at, index, below, size, more > 1)
            });
            self.blocks[b].body.retain(|&other| other != i);
            repl.insert(i, own);
        }
        for inst in &mut self.insts {
            map_operands(&mut inst.op, |v| {
                if let V::Inst(id) = *v
                    && let Some(&own) = repl.get(&id)
                {
                    *v = own;
                }
            });
        }
        let made = self.blocks.pop().expect("temporary prologue block").body;
        self.blocks[0].body.splice(0..0, made);
        self.drop_unused_functions();
        true
    }

    /// Computes `(index / below) % size` (omitting `% size` when `more == false`).
    fn place_in_group(&mut self, at: usize, index: V, below: u32, size: u32, more: bool) -> V {
        if size == 1 {
            return self.i32(0);
        }
        let mut v = index;
        if below > 1 {
            let (op, by) = if below.is_power_of_two() {
                (Bin::LShr, below.trailing_zeros())
            } else {
                (Bin::UDiv, below)
            };
            let by = self.i32(by);
            v = self.bin(at, op, v, by);
        }
        if more {
            let (op, by) = if size.is_power_of_two() {
                (Bin::And, size - 1)
            } else {
                (Bin::URem, size)
            };
            let by = self.i32(by);
            v = self.bin(at, op, v, by);
        }
        v
    }

    /// Whether reachable code neither observes lane membership/derivatives nor
    /// depends on inter-thread execution order (LDS writes, stateful atomics).
    fn order_unseen(&self) -> bool {
        let reached = self.reached();
        let blocks = || {
            self.blocks
                .iter()
                .zip(&reached)
                .filter(|(_, r)| **r)
                .map(|(b, _)| b)
        };
        let mut read = vec![false; self.insts.len()];
        for &i in blocks().flat_map(|b| b.phis.iter().chain(&b.body)) {
            for_each_operand(&self.insts[i as usize].op, |v| {
                if let V::Inst(id) = v {
                    read[id as usize] = true;
                }
            });
        }
        for b in blocks() {
            if let Some(Term::CondBr(V::Inst(id), ..)) = b.term {
                read[id as usize] = true;
            }
        }
        let shared = |p: V| matches!(self.types[self.type_of(p).0 as usize], TypeDef::Ptr(_, 3));
        let mut kind = None;
        blocks().flat_map(|b| &b.body).all(|&i| match &self.insts[i as usize].op {
            Op::Store(p, _) | Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, ..) => !shared(*p),
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if name.starts_with("atomicBinOp") {
                    // Add, And, Or, Xor, IMin, IMax, UMin, UMax (0..=7): order-independent
                    // only when the previous value is unused and no other atomic op kind mixes in.
                    let op = args.get(2).and_then(|&op| self.int_value(op));
                    return !read[i as usize]
                        && matches!(op, Some(0..=7))
                        && *kind.get_or_insert(op) == op;
                }
                let derivative = name.starts_with("unary.")
                    && args
                        .first()
                        .and_then(|&op| self.int_value(op))
                        .is_some_and(|op| DERIVATIVES.contains(&op));
                !derivative && !SEE_LANES.iter().any(|start| name.starts_with(start))
            }
            _ => true,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::emit::shader::Shader;

    fn places(threads: [u32; 3]) -> (Shader, [u32; 3]) {
        let mut s = Shader::new(false);
        s.threads = Some(threads);
        let (b, i32t, zero) = (s.entry, s.t.i32, s.m.i32(0));
        let uses = [0, 1, 2].map(|c| {
            let c = s.m.i32(c);
            let id = s.op(b, "threadIdInGroup.i32", Attr::ReadNone, i32t, 95, &[c]);
            let V::Inst(sum) = s.m.bin(b, Bin::Add, id, zero) else {
                unreachable!()
            };
            sum
        });
        s.m.terminate(b, Term::Ret);
        (s, uses)
    }

    fn eval_block(m: &Module, block: usize, n: u32) -> HashMap<u32, Vec<u32>> {
        let mut all = HashMap::<u32, Vec<u32>>::new();
        for &i in &m.blocks[block].body {
            let own = match &m.insts[i as usize].op {
                Op::Call(_, args) if m.int_value(args[0]) == Some(96) => (0..n).collect(),
                Op::Bin(op, a, b) => {
                    let b = m.int_value(*b).expect("constant rhs") as u32;
                    let of = |v: u32| match op {
                        Bin::Add => v + b,
                        Bin::And => v & b,
                        Bin::LShr => v >> b,
                        Bin::UDiv => v / b,
                        Bin::URem => v % b,
                        other => panic!("unexpected op {other:?}"),
                    };
                    match a {
                        V::Inst(a) => all[a].iter().map(|&v| of(v)).collect(),
                        a => vec![of(m.int_value(*a).expect("constant lhs") as u32); n as usize],
                    }
                }
                other => panic!("unexpected inst {other:?}"),
            };
            all.insert(i, own);
        }
        all
    }

    /// Exhaustive verification over all 16,076 multi-row D3D12 compute shapes
    /// (`x >= 2, y >= 2, 1 <= z <= 64, x * y * z <= 1024`).
    #[test]
    fn every_multi_row_shape_gives_the_same_coordinates() {
        let mut shapes = 0usize;
        for x in 2..=512u32 {
            for y in 2..=(1024 / x) {
                for z in 1..=(1024 / (x * y)).min(64) {
                    let threads = [x, y, z];
                    let n = x * y * z;
                    let (mut s, uses) = places(threads);
                    assert!(s.m.one_row(threads), "{threads:?}");
                    assert!(s.m.verify().is_ok(), "{threads:?}");
                    assert!(
                        !s.m.funcs.iter().any(|f| f.name == "dx.op.threadIdInGroup.i32"),
                        "unused threadIdInGroup declaration must be dropped for {threads:?}"
                    );
                    let got = eval_block(&s.m, s.entry, n);
                    for flat in 0..n {
                        let ex = flat % x;
                        let ey = (flat / x) % y;
                        let ez = flat / (x * y);
                        assert_eq!(got[&uses[0]][flat as usize], ex, "{threads:?} #{flat}");
                        assert_eq!(got[&uses[1]][flat as usize], ey, "{threads:?} #{flat}");
                        assert_eq!(got[&uses[2]][flat as usize], ez, "{threads:?} #{flat}");
                    }
                    shapes += 1;
                }
            }
        }
        assert_eq!(shapes, 16_076);
    }

    #[test]
    fn groups_without_two_rows_are_left_alone() {
        for threads in [[64, 1, 1], [1, 64, 1], [1, 1, 64], [8, 1, 8], [1, 8, 8]] {
            let (mut s, _) = places(threads);
            let before = s.m.write();
            assert!(!s.m.one_row(threads), "{threads:?}");
            assert_eq!(s.m.write(), before);
        }
    }

    #[test]
    fn programs_that_see_lanes_derivatives_lds_or_order_keep_their_rows() {
        type Extra = fn(&mut Shader, usize);
        fn op(s: &mut Shader, b: usize, name: &str, attr: Attr, code: u32, args: usize) {
            let (i32t, zero) = (s.t.i32, s.m.i32(0));
            s.op(b, name, attr, i32t, code, &vec![zero; args]);
        }
        fn unary(s: &mut Shader, b: usize, code: u32) {
            let (f32t, one) = (s.t.f32, s.m.f32(1f32.to_bits()));
            s.op(b, "unary.f32", Attr::ReadNone, f32t, code, &[one]);
        }
        fn atomic(s: &mut Shader, b: usize, kinds: &[u32], used: bool) {
            let (i32t, zero, undef) = (s.t.i32, s.m.i32(0), s.m.undef(s.t.i32));
            let h = s.root_uav_handle(0);
            for &kind in kinds {
                let kind = s.m.i32(kind);
                let was = s.op(
                    b,
                    "atomicBinOp.i32",
                    Attr::NoUnwind,
                    i32t,
                    78,
                    &[h, kind, zero, undef, undef, zero],
                );
                if used {
                    s.m.bin(b, Bin::Add, was, zero);
                }
            }
        }
        fn group_memory(s: &mut Shader, b: usize, write: bool) {
            s.lds_dwords = 16;
            let (lds, zero) = (s.lds(), s.m.i32(0));
            let at = s.m.element(b, lds, zero);
            if write {
                s.m.store(b, at, zero);
            } else {
                s.m.load(b, at);
            }
        }
        let cases: [(&str, bool, Extra); 23] = [
            ("nothing more", true, |_, _| {}),
            ("a wave operation", false, |s, b| op(s, b, "waveReadLaneFirst.i32", Attr::NoUnwind, 118, 1)),
            ("a lane number", false, |s, b| op(s, b, "waveGetLaneIndex", Attr::ReadOnly, 111, 0)),
            ("a quad operation", false, |s, b| op(s, b, "quadOp.i32", Attr::NoUnwind, 123, 2)),
            ("coarse ddx (unary 83)", false, |s, b| unary(s, b, 83)),
            ("coarse ddy (unary 84)", false, |s, b| unary(s, b, 84)),
            ("fine ddx (unary 85)", false, |s, b| unary(s, b, 85)),
            ("fine ddy (unary 86)", false, |s, b| unary(s, b, 86)),
            ("fabs (unary 6)", true, |s, b| unary(s, b, 6)),
            ("implicit-LOD sample", false, |s, b| op(s, b, "sample.f32", Attr::ReadOnly, 60, 10)),
            ("sampleBias", false, |s, b| op(s, b, "sampleBias.f32", Attr::ReadOnly, 61, 11)),
            ("sampleCmp", false, |s, b| op(s, b, "sampleCmp.f32", Attr::ReadOnly, 64, 11)),
            ("calculateLOD", false, |s, b| op(s, b, "calculateLOD.f32", Attr::ReadOnly, 81, 6)),
            ("sampleLevel", true, |s, b| op(s, b, "sampleLevel.f32", Attr::ReadOnly, 62, 10)),
            ("sampleCmpLevelZero", true, |s, b| op(s, b, "sampleCmpLevelZero.f32", Attr::ReadOnly, 65, 10)),
            ("dispatch threadId", false, |s, b| op(s, b, "threadId.i32", Attr::ReadNone, 93, 1)),
            ("groupId", true, |s, b| op(s, b, "groupId.i32", Attr::ReadNone, 94, 1)),
            ("unused same-kind atomics", true, |s, b| atomic(s, b, &[0, 0], false)),
            ("used atomic old value", false, |s, b| atomic(s, b, &[0], true)),
            ("mixed atomic kinds", false, |s, b| atomic(s, b, &[0, 7], false)),
            ("atomic exchange (8)", false, |s, b| atomic(s, b, &[8], false)),
            ("LDS write", false, |s, b| group_memory(s, b, true)),
            ("LDS read only", true, |s, b| group_memory(s, b, false)),
        ];
        for (what, taken, extra) in cases {
            let (mut s, _) = places([8, 8, 1]);
            let b = s.m.new_block();
            s.m.terminate(s.entry, Term::Br(b));
            extra(&mut s, b);
            s.m.terminate(b, Term::Ret);
            let before = s.m.write();
            assert_eq!(s.m.one_row([8, 8, 1]), taken, "{what}");
            assert!(s.m.verify().is_ok(), "{what}");
            assert_eq!(s.m.write() == before, !taken, "{what}");
        }
    }

    #[test]
    fn unreachable_code_does_not_block_one_row() {
        let (mut s, _) = places([8, 8, 1]);
        let dead = s.m.new_block();
        let (i32t, zero) = (s.t.i32, s.m.i32(0));
        s.op(dead, "quadOp.i32", Attr::NoUnwind, i32t, 123, &[zero, zero]);
        s.m.terminate(dead, Term::Ret);
        assert!(s.m.one_row([8, 8, 1]));
        assert!(s.m.verify().is_ok());
    }
}
