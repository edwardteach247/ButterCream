//! Mesh programs that write each of their outputs in one place on AMD
//! (`02-larpcity 54f3bc575`, GPL-3.0-or-later).
//!
//! The host draws every primitive of the count it was given, so the lowering writes a lane's
//! primitive culled at the top and again where the program exports it, and an output the console
//! program exports in several places is written in each. Only a lane's last write counts. AMD's
//! compiler sends an output on straight from the lane's registers where the program writes it
//! once, at the lane's own index; an output with more writes is gathered in group memory and
//! copied out at the end (11-31 KB LDS -> ~1 KB on RX 6650 XT).
//!
//! The pass removes duplicate writes of such an output, carries their values along the program's
//! CFG (inserting phis where ways meet), and emits a single write per output at the end:
//!
//! - an output no write reached holds 0: a primitive a lane never exported stays culled, and a
//!   vertex output nothing wrote had no value before;
//! - the consolidated write at the end is guarded by `lane < count` (unless `count >= threads`),
//!   which are the only lanes whose outputs the host reads;
//! - a path that returns before any of those writes (e.g. an empty meshlet or loop limit ahead
//!   of the counts) returns as it did.
//!
//! Strictly guarded on `host_amd()` (and caller MUST also guard `self.mesh.is_some() &&
//! !self.corner_mesh`). Compatible with `mesh_fold.rs` and `mesh_link::apply` (preserves the
//! single `setMeshOutputCounts` and emits exactly one `storeVertexOutput`/`storePrimitiveOutput`/
//! `emitIndices` call per output slot).

use std::collections::BTreeMap;
use std::ops::Range;

use super::{Module, Op, Term, TypeDef, V, pred, successors};

const SET_COUNTS: i64 = 168;
const EMIT_INDICES: i64 = 169;
const STORE_VERTEX: i64 = 171;
const STORE_PRIMITIVE: i64 = 172;

/// Which output a call writes: its opcode, then the signature element, row and column (0 for a
/// primitive's indices).
type Slot = (i64, i64, i64, i64);

/// The values of one write; slots past the call's own repeat its first.
type Values = [V; 3];

/// An output written in several places.
struct Output {
    /// The call, as its first write has it.
    func: u32,
    args: Vec<V>,
    /// Where in `args` the values and the lane's index are.
    values: Range<usize>,
    index: usize,
    /// The writes: block and instruction, in RPO order.
    writes: Vec<(usize, u32)>,
    /// Every write is a call of `func`.
    alike: bool,
}

/// The program's blocks as [`Module::analyze`] gives them, plus dominance frontiers.
struct Ways {
    rpo: Vec<usize>,
    preds: Vec<Vec<usize>>,
    idom: Vec<usize>,
    /// The block the counts are set in, and the blocks dominated by it.
    top: usize,
    under: Vec<bool>,
    /// Dominance frontier per block.
    frontier: Vec<Vec<usize>>,
}

impl Output {
    fn of(&self, args: &[V]) -> Values {
        let given = &args[self.values.clone()];
        std::array::from_fn(|k| given.get(k).copied().unwrap_or(given[0]))
    }
}

impl Module {
    /// Writes every output of this mesh program of `threads` lanes once on AMD
    /// (see module docs). Returns whether the program changed.
    ///
    /// Caller (e.g. `Shader::prepare_with`) must guard `self.mesh.is_some() && !self.corner_mesh`
    /// and run after `try_fold_mesh_wave32` / `early_mesh_counts` and before `mesh_link::apply`.
    pub(crate) fn write_mesh_outputs_once(&mut self, threads: u32) -> bool {
        if !crate::emit::lower::host_amd() || self.blocks.is_empty() {
            return false;
        }
        let (rpo, preds, idom) = self.analyze();
        let mut counts = None;
        let mut outputs = BTreeMap::<Slot, Output>::new();
        for &b in &rpo {
            for (at, &i) in self.blocks[b].body.iter().enumerate() {
                let Op::Call(func, args) = &self.insts[i as usize].op else {
                    continue;
                };
                let k = |n: usize| args.get(n).and_then(|&a| self.int_value(a));
                let (slot, values, index) = match k(0) {
                    Some(SET_COUNTS) => {
                        if counts.replace((b, at, args[1], args[2])).is_some() {
                            return false;
                        }
                        continue;
                    }
                    Some(EMIT_INDICES) => ((EMIT_INDICES, 0, 0, 0), 2..5, 1),
                    Some(code @ (STORE_VERTEX | STORE_PRIMITIVE)) => {
                        let (Some(id), Some(row), Some(col)) = (k(1), k(2), k(3)) else {
                            return false;
                        };
                        ((code, id, row, col), 4..5, 5)
                    }
                    _ => continue,
                };
                // A write at another lane's index could overwrite another lane's slot.
                if !self.is_lane_index(args[index]) {
                    return false;
                }
                let output = outputs.entry(slot).or_insert_with(|| Output {
                    func: *func,
                    args: args.clone(),
                    values,
                    index,
                    writes: Vec::new(),
                    alike: true,
                });
                output.alike &= output.func == *func;
                output.writes.push((b, i));
            }
        }
        let Some((top, at, vertices, primitives)) = counts else {
            return false;
        };
        outputs.retain(|_, o| o.alike && o.writes.len() > 1 && self.is_word(o.args[o.values.start]));
        if outputs.is_empty() {
            return false;
        }

        let mut under = vec![false; self.blocks.len()];
        for &b in &rpo {
            under[b] = b == top || (b != 0 && idom[b] != usize::MAX && under[idom[b]]);
        }
        let written = outputs.values().flat_map(|o| &o.writes);
        if written.clone().any(|&(b, i)| {
            !under[b]
                || (b == top
                    && self.blocks[b].body.iter().position(|&x| x == i) < Some(at))
        }) {
            return false;
        }
        if self.flood(successors(self.blocks[top].term).to_vec())[top] {
            return false; // Counts set in a loop.
        }
        let reached = self.flood(written.map(|&(b, _)| b).collect());
        let ends: Vec<usize> = rpo
            .iter()
            .copied()
            .filter(|&b| reached[b] && matches!(self.blocks[b].term, Some(Term::Ret)))
            .collect();
        if ends.is_empty() || ends.iter().any(|&b| !under[b]) {
            return false;
        }

        let mut frontier = vec![Vec::new(); self.blocks.len()];
        for &b in rpo.iter().filter(|&&b| preds[b].len() > 1) {
            for &p in &preds[b] {
                let mut up = p;
                while up != idom[b] && up != usize::MAX {
                    if frontier[up].last() != Some(&b) {
                        frontier[up].push(b);
                    }
                    up = idom[up];
                }
            }
        }
        let ways = Ways {
            rpo,
            preds,
            idom,
            top,
            under,
            frontier,
        };

        let end = self.new_block();
        let mut finals = Vec::with_capacity(outputs.len());
        for output in outputs.values() {
            let out = self.values_at_exits(output, &ways);
            let first = out[ends[0]].expect("an end behind the counts");
            finals.push(if ends.len() == 1 {
                first
            } else {
                let incoming = |k: usize| {
                    ends.iter()
                        .map(|&b| (out[b].expect("an end behind the counts")[k], b))
                        .collect()
                };
                self.joined(end, output.values.len(), &first, incoming)
            });
        }
        for &b in &ends {
            self.blocks[b].term = Some(Term::Br(end));
        }
        for output in outputs.values() {
            for &(b, i) in &output.writes {
                self.blocks[b].body.retain(|&x| x != i);
            }
        }

        // Re-emit the lane index in `end`: the original writes' index need not dominate `end`.
        let index = outputs.values().next().map(|o| o.args[o.index]);
        let Some(V::Inst(index)) = index else {
            unreachable!("a lane index is a call")
        };
        let Op::Call(f, args) = self.insts[index as usize].op.clone() else {
            unreachable!("a lane index is a call")
        };
        let lane = self.call(end, V::Func(f), args);
        let mut cur = end;
        for primitive in [false, true] {
            let mut own = outputs
                .iter()
                .zip(&finals)
                .filter(|((slot, _), _)| (slot.0 != STORE_VERTEX) == primitive)
                .peekable();
            if own.peek().is_none() {
                continue;
            }
            let count = if primitive { primitives } else { vertices };
            let all = self.int_value(count).is_some_and(|n| n >= i64::from(threads));
            let place = if all {
                cur
            } else {
                let (write, next) = (self.new_block(), self.new_block());
                let within = self.cmp(cur, pred::IULT, lane, count);
                self.blocks[cur].term = Some(Term::CondBr(within, write, next));
                self.blocks[write].term = Some(Term::Br(next));
                cur = next;
                write
            };
            for ((_, output), values) in own {
                let mut args = output.args.clone();
                args[output.values.clone()].copy_from_slice(&values[..output.values.len()]);
                args[output.index] = lane;
                self.call(place, V::Func(output.func), args);
            }
        }
        self.blocks[cur].term = Some(Term::Ret);
        true
    }

    /// Computes what `output` holds at the end of every block dominated by the counts,
    /// inserting phis at dominance frontiers.
    fn values_at_exits(&mut self, output: &Output, ways: &Ways) -> Vec<Option<Values>> {
        let Ways {
            rpo,
            preds,
            idom,
            top,
            under,
            frontier,
        } = ways;
        let mut last = vec![None; under.len()];
        for &(b, i) in &output.writes {
            let Op::Call(_, args) = &self.insts[i as usize].op else {
                unreachable!("a write is a call")
            };
            last[b] = Some(output.of(args));
        }
        let mut meets = vec![false; under.len()];
        let mut work: Vec<usize> = output.writes.iter().map(|w| w.0).collect();
        while let Some(b) = work.pop() {
            for &f in &frontier[b] {
                if under[f] && !std::mem::replace(&mut meets[f], true) {
                    work.push(f);
                }
            }
        }
        let zero = self.zero_like(output.args[output.values.start]);
        let mut out: Vec<Option<Values>> = vec![None; under.len()];
        let mut phis = Vec::new();
        for &b in rpo.iter().filter(|&&b| under[b]) {
            let start = if b == *top {
                [zero; 3]
            } else if meets[b] {
                let own = self.joined(b, output.values.len(), &[zero; 3], |_| Vec::new());
                phis.push((b, own));
                own
            } else {
                out[idom[b]].expect("a block's dominator comes before it")
            };
            out[b] = Some(last[b].unwrap_or(start));
        }
        for (b, own) in phis {
            for (k, &phi) in own.iter().enumerate().take(output.values.len()) {
                let incoming = preds[b]
                    .iter()
                    .map(|&p| (out[p].expect("the ways in are behind the counts too")[k], p))
                    .collect();
                self.set_phi(phi, incoming);
            }
        }
        out
    }

    /// Creates `len` phis at the top of `block`, typed like `like`.
    fn joined(
        &mut self,
        block: usize,
        len: usize,
        like: &Values,
        incoming: impl Fn(usize) -> Vec<(V, usize)>,
    ) -> Values {
        let phis: Vec<V> = (0..len)
            .map(|k| {
                let ty = self.type_of(like[k]);
                let phi = self.phi(block, ty);
                self.set_phi(phi, incoming(k));
                phi
            })
            .collect();
        std::array::from_fn(|k| phis.get(k).copied().unwrap_or(phis[0]))
    }

    /// Whether `v` is `i32` or `f32`.
    fn is_word(&self, v: V) -> bool {
        matches!(
            self.types[self.type_of(v).0 as usize],
            TypeDef::Int(32) | TypeDef::Float
        )
    }

    /// Zero constant matching `v`'s type ([`Self::is_word`]).
    fn zero_like(&mut self, v: V) -> V {
        match self.types[self.type_of(v).0 as usize] {
            TypeDef::Float => self.f32(0),
            _ => self.i32(0),
        }
    }

    /// Whether `v` is the lane's flattened index in its group.
    fn is_lane_index(&self, v: V) -> bool {
        let V::Inst(i) = v else { return false };
        matches!(
            &self.insts[i as usize].op,
            Op::Call(f, _) if self.funcs[*f as usize].name == "dx.op.flattenedThreadIdInGroup.i32"
        )
    }

    /// Reachable blocks starting from `from`.
    fn flood(&self, mut from: Vec<usize>) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        while let Some(b) = from.pop() {
            if !std::mem::replace(&mut seen[b], true) {
                from.extend(successors(self.blocks[b].term).iter());
            }
        }
        seen
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::{Attr, Bin};
    use crate::emit::shader::Shader;

    const THREADS: u32 = 8;

    struct AmdGuard(Option<bool>);
    impl AmdGuard {
        fn set(amd: bool) -> Self {
            Self(crate::emit::lower::TEST_HOST_AMD.replace(Some(amd)))
        }
    }
    impl Drop for AmdGuard {
        fn drop(&mut self) {
            crate::emit::lower::TEST_HOST_AMD.set(self.0);
        }
    }

    fn started() -> (Shader, usize, V, V) {
        let mut s = Shader::new(false);
        s.threads = Some([THREADS, 1, 1]);
        let (b, i32t) = (s.entry, s.t.i32);
        let lane = s.op(b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
        let zero = s.m.i32(0);
        (s, b, lane, zero)
    }

    fn set_counts(s: &mut Shader, b: usize, verts: u32, prims: u32) {
        let (void, v, p) = (s.t.void, s.m.i32(verts), s.m.i32(prims));
        s.op(b, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[v, p]);
    }

    fn indices(s: &mut Shader, b: usize, at: V, v: V) {
        let void = s.t.void;
        s.op(b, "emitIndices", Attr::NoUnwind, void, 169, &[at, v, v, v]);
    }

    fn places(m: &Module) -> BTreeMap<Slot, usize> {
        let mut all = BTreeMap::new();
        for (b, _) in m.reached().iter().enumerate().filter(|(_, r)| **r) {
            for &i in &m.blocks[b].body {
                let Op::Call(_, args) = &m.insts[i as usize].op else {
                    continue;
                };
                let k = |n: usize| m.int_value(args[n]).unwrap();
                match k(0) {
                    EMIT_INDICES => *all.entry((EMIT_INDICES, 0, 0, 0)).or_default() += 1,
                    code @ (STORE_VERTEX | STORE_PRIMITIVE) => {
                        *all.entry((code, k(1), k(2), k(3))).or_default() += 1;
                    }
                    _ => {}
                }
            }
        }
        all
    }

    #[test]
    fn skips_when_not_amd() {
        let _g = AmdGuard::set(false);
        let (mut s, b, lane, zero) = started();
        set_counts(&mut s, b, THREADS, THREADS);
        indices(&mut s, b, lane, zero);
        indices(&mut s, b, lane, lane);
        s.m.terminate(b, Term::Ret);
        assert!(!s.m.write_mesh_outputs_once(THREADS));
        assert_eq!(places(&s.m)[&(EMIT_INDICES, 0, 0, 0)], 2);
    }

    #[test]
    fn consolidates_branches_and_early_returns_on_amd() {
        let _g = AmdGuard::set(true);
        let (mut s, b, lane, zero) = started();
        let (yes, no, end) = (s.m.new_block(), s.m.new_block(), s.m.new_block());
        set_counts(&mut s, b, THREADS, 5);
        indices(&mut s, b, lane, zero);
        let four = s.m.i32(4);
        let c = s.m.cmp(b, pred::IULT, lane, four);
        s.m.terminate(b, Term::CondBr(c, yes, no));
        let k1 = s.m.i32(1);
        let v_yes = s.m.bin(yes, Bin::Add, lane, k1);
        indices(&mut s, yes, lane, v_yes);
        let (void, col) = (s.t.void, s.m.i8(0));
        s.op(yes, "storeVertexOutput.i32", Attr::NoUnwind, void, 171, &[zero, zero, col, v_yes, lane]);
        s.op(yes, "storePrimitiveOutput.i32", Attr::NoUnwind, void, 172, &[zero, zero, col, k1, lane]);
        s.m.terminate(yes, Term::Br(end));
        s.op(no, "storeVertexOutput.i32", Attr::NoUnwind, void, 171, &[zero, zero, col, zero, lane]);
        s.op(no, "storePrimitiveOutput.i32", Attr::NoUnwind, void, 172, &[zero, zero, col, zero, lane]);
        s.m.terminate(no, Term::Ret);
        s.m.terminate(end, Term::Ret);

        assert!(s.m.write_mesh_outputs_once(THREADS));
        assert!(s.m.verify().is_ok());
        assert_eq!(
            places(&s.m),
            BTreeMap::from([
                ((EMIT_INDICES, 0, 0, 0), 1),
                ((STORE_VERTEX, 0, 0, 0), 1),
                ((STORE_PRIMITIVE, 0, 0, 0), 1),
            ])
        );
        // Second run is idempotent.
        assert!(!s.m.write_mesh_outputs_once(THREADS));
    }

    #[test]
    fn rejects_other_lane_index_loop_counts_and_uncounted_return() {
        let _g = AmdGuard::set(true);
        // Write at another lane's index.
        let (mut s, b, lane, zero) = started();
        set_counts(&mut s, b, THREADS, 2 * THREADS);
        indices(&mut s, b, lane, zero);
        let k = s.m.i32(THREADS);
        let past = s.m.bin(b, Bin::Add, lane, k);
        indices(&mut s, b, past, zero);
        s.m.terminate(b, Term::Ret);
        assert!(!s.m.write_mesh_outputs_once(THREADS));

        // Counts set in a loop.
        let (mut s, b, lane, zero) = started();
        let (body, end) = (s.m.new_block(), s.m.new_block());
        s.m.terminate(b, Term::Br(body));
        set_counts(&mut s, body, THREADS, THREADS);
        indices(&mut s, body, lane, zero);
        indices(&mut s, body, lane, lane);
        let c = s.m.cmp(body, pred::EQ, lane, zero);
        s.m.terminate(body, Term::CondBr(c, body, end));
        s.m.terminate(end, Term::Ret);
        assert!(!s.m.write_mesh_outputs_once(THREADS));

        // Return reachable with and without counts.
        let (mut s, b, lane, zero) = started();
        let (with, end) = (s.m.new_block(), s.m.new_block());
        let c = s.m.cmp(b, pred::EQ, lane, zero);
        s.m.terminate(b, Term::CondBr(c, with, end));
        set_counts(&mut s, with, THREADS, THREADS);
        indices(&mut s, with, lane, zero);
        indices(&mut s, with, lane, lane);
        s.m.terminate(with, Term::Br(end));
        s.m.terminate(end, Term::Ret);
        assert!(!s.m.write_mesh_outputs_once(THREADS));
    }

    #[test]
    fn mixed_output_types_keep_their_writes_while_other_outputs_fold() {
        let _g = AmdGuard::set(true);
        let (mut s, b, lane, zero) = started();
        set_counts(&mut s, b, THREADS, THREADS);
        let (void, col, half) = (s.t.void, s.m.i8(0), s.m.f32(0.5f32.to_bits()));
        s.op(b, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &[zero, zero, col, half, lane]);
        s.op(b, "storeVertexOutput.i32", Attr::NoUnwind, void, 171, &[zero, zero, col, lane, lane]);
        indices(&mut s, b, lane, zero);
        indices(&mut s, b, lane, lane);
        s.m.terminate(b, Term::Ret);
        assert!(s.m.write_mesh_outputs_once(THREADS));
        assert!(s.m.verify().is_ok());
        assert_eq!(
            places(&s.m),
            BTreeMap::from([
                ((EMIT_INDICES, 0, 0, 0), 1),
                ((STORE_VERTEX, 0, 0, 0), 2),
            ])
        );
    }
}
