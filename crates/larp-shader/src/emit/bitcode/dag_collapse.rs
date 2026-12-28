//! Collapses jump-threaded acyclic pure-read boolean decision DAGs (such as
//! unrolled 8-corner voxel/grid occupancy tests with early-out) back into a
//! structured linear sequence of guarded loads.
//!
//! Why: when a console shader compiler jump-threads an 8-check early-exit OR
//! loop across its 2^8 bounds combinations, the resulting CFG has ~700 blocks
//! and ~200-predecessor joins. On PC, `amdxc64`'s `StructurizeCFG` linearizes
//! that non-tree DAG with dozens of live synthetic flow-state variables,
//! blowing VGPRs (49 -> 256), spilling scratch (0 -> ~2 KiB), and emitting
//! ~20,000 `v_readfirstlane_b32`.
//!
//! Soundness: this pass is 100% shader-agnostic and **self-verifying**. For
//! every candidate pure-read acyclic region `R`, it symbolically normalizes
//! every load address (exact 32-bit wrapping polynomial over entry-dominating
//! values) and leaf integer predicate, runs an exhaustive DFS over ALL
//! reachable truth assignments of the leaf predicates (`M <= 14`), verifies
//! that every path produces one of two outcomes (`HIT` / `MISS`), verifies
//! that every `HIT` load exits unconditionally to `HIT` with zero further
//! side effects, synthesizes a minimal guard conjunction for each unique load
//! atom (`K <= 16`), and verifies `guard_k(a) == reached_k(a)` across EVERY
//! truth assignment `a in 0..2^M` before rewriting a single instruction.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::opt::Tree;
use super::{Bin, Cast, Module, Op, Term, TypeDef, V, pred, successors};

const MIN_REGION_BLOCKS: usize = 32;
const MAX_REGION_BLOCKS: usize = 2048;
const MAX_LEAF_PREDS: usize = 14;
const MAX_LOAD_ATOMS: usize = 16;
const MAX_DFS_LEAVES: usize = 16384;

/// Canonical 32-bit wrapping polynomial in entry-external SSA values:
/// `sum_i (coeff_i * prod(vars_i)) mod 2^32`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Poly32 {
    terms: BTreeMap<Vec<V>, u32>,
}

impl Poly32 {
    fn constant(c: u32) -> Self {
        let mut terms: BTreeMap<Vec<V>, u32> = BTreeMap::new();
        if c != 0 {
            terms.insert(Vec::new(), c);
        }
        Self { terms }
    }

    fn var(v: V) -> Self {
        let mut terms: BTreeMap<Vec<V>, u32> = BTreeMap::new();
        terms.insert(vec![v], 1);
        Self { terms }
    }

    fn as_const(&self) -> Option<u32> {
        if self.terms.is_empty() {
            Some(0)
        } else if self.terms.len() == 1 {
            self.terms.get(&Vec::new()).copied()
        } else {
            None
        }
    }

    fn add(&self, other: &Self) -> Self {
        let mut terms = self.terms.clone();
        for (k, &v) in &other.terms {
            let e = terms.entry(k.clone()).or_insert(0);
            *e = e.wrapping_add(v);
            if *e == 0 {
                terms.remove(k);
            }
        }
        Self { terms }
    }

    fn sub(&self, other: &Self) -> Self {
        let mut terms = self.terms.clone();
        for (k, &v) in &other.terms {
            let e = terms.entry(k.clone()).or_insert(0);
            *e = e.wrapping_sub(v);
            if *e == 0 {
                terms.remove(k);
            }
        }
        Self { terms }
    }

    fn mul(&self, other: &Self) -> Option<Self> {
        if self.terms.len() * other.terms.len() > 64 {
            return None;
        }
        let mut terms: BTreeMap<Vec<V>, u32> = BTreeMap::new();
        for (k1, &v1) in &self.terms {
            for (k2, &v2) in &other.terms {
                let mut k = Vec::with_capacity(k1.len() + k2.len());
                k.extend_from_slice(k1);
                k.extend_from_slice(k2);
                k.sort();
                let prod = v1.wrapping_mul(v2);
                if prod != 0 {
                    let e = terms.entry(k.clone()).or_insert(0);
                    *e = e.wrapping_add(prod);
                    if *e == 0 {
                        terms.remove(&k);
                    }
                }
            }
        }
        Some(Self { terms })
    }
}

/// Canonical heap descriptor index (e.g. `clamp((base + off) >> shift, lim, fallback)`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum HeapIdxExpr {
    /// Already computed before region entry.
    External(V),
    /// `let raw = (base + off) >> shift; select(raw >=u lim, fallback, raw)`
    ClampedShift {
        base: Poly32,
        shift: u32,
        lim: u32,
        fallback: u32,
    },
}

/// Canonical atomic boolean predicate over entry-dominating `Poly32` expressions.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum LeafPred {
    /// `lhs <pred> rhs` (normalized so `IUGE`/`IUGT` -> `IULE`/`IULT`, etc.)
    Cmp(u8, Poly32, Poly32),
    /// Sign bit test `s32(p) < 0` (allows exact decomposition of `(a | b | c) <s 0`).
    IsNeg(Poly32),
}

/// Canonical heap handle used by `bufferLoad` inside region `R`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum HeapHandle {
    /// Already annotated outside `R` (dominates `entry`).
    Existing(V),
    /// Created inside `R` from `(heap_idx, sampler_heap, non_uniform, props)`.
    Created {
        heap_idx: HeapIdxExpr,
        sampler_heap: bool,
        non_uniform: bool,
        props: V,
    },
}

/// Canonical buffer-load + bitmask-test atom.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct LoadAtom {
    handle: HeapHandle,
    load_fn: u32,
    load_op: V,
    load_undef: V,
    extract_idx: u32,
    rfl_fn: u32,
    rfl_op: V,
    addr: Poly32,
    mask: u32,
    /// `true` => HIT when `(val & mask) == 0`; `false` => HIT when `(val & mask) != 0`.
    hit_when_zero: bool,
}

#[derive(Debug, Clone)]
enum SymVal {
    Poly(Poly32),
    /// Bitwise OR of `Poly32` terms (used to decompose `(a | b | c) <s 0`).
    BitOr(Vec<Poly32>),
    /// `(base) >> shift` intermediate for heap-index clamping.
    LShr(Poly32, u32),
    /// `icmp uge (LShr(base, shift)), lim` intermediate for heap-index clamping.
    ClampCmp(Poly32, u32, u32),
    /// Canonical clamped heap index expression.
    HeapIdx(HeapIdxExpr),
    /// Raw handle from `createHandleFromHeap`.
    RawHandle(HeapIdxExpr, bool, bool),
    /// Annotated handle from `annotateHandle`.
    AnnHandle(HeapHandle),
    /// Pure boolean (already resolved under current DFS assignment).
    Bool(bool),
    /// Result of `bufferLoad` (struct), `extractvalue`, `bitcast`, or `waveReadLaneFirst`.
    LoadRaw {
        handle: HeapHandle,
        load_fn: u32,
        load_op: V,
        load_undef: V,
        addr: Poly32,
    },
    LoadExtracted {
        handle: HeapHandle,
        load_fn: u32,
        load_op: V,
        load_undef: V,
        extract_idx: u32,
        addr: Poly32,
    },
    LoadRfl {
        handle: HeapHandle,
        load_fn: u32,
        load_op: V,
        load_undef: V,
        extract_idx: u32,
        rfl_fn: u32,
        rfl_op: V,
        addr: Poly32,
    },
    LoadMasked {
        atom_base: Box<LoadAtom>,
    },
    /// Boolean result of `(rfl(load) & mask) == 0` (or `!= 0`).
    LoadCond {
        atom: LoadAtom,
        /// `true` if `LoadCond == true` corresponds to `atom.hit_when_zero`.
        true_is_hit: bool,
    },
    /// Bitwise OR of an external value with a constant (`or %flags, 8`) for exit-outcome matching.
    ExtOrConst(V, u32),
}

/// Canonical observable exit outcome of a path leaving region `R`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ExitOutcome {
    /// Jumps directly to external join `target` passing `phi_vals` for `target`'s phis.
    Join {
        target: usize,
        phi_vals: Vec<ExitPhiVal>,
    },
    /// Ends at a dispatcher `CondBr(ext_cond, t, f)` feeding `t`/`f`'s phis.
    Dispatch {
        cond: V,
        t: usize,
        f: usize,
        t_phis: Vec<ExitPhiVal>,
        f_phis: Vec<ExitPhiVal>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ExitPhiVal {
    External(V),
    OrConst(V, u32),
}

struct FnIds {
    heap_fn: u32,
    ann_fn: u32,
    buf_load_fn: u32,
    rfl_fn: u32,
}

struct DfsState {
    preds: Vec<LeafPred>,
    pred_id: HashMap<LeafPred, usize>,
    atoms: Vec<LoadAtom>,
    atom_id: HashMap<LoadAtom, usize>,
    /// Collected leaves: `(assignment_mask, assignment_val, reached_atoms_bitmask)`.
    /// Bit `j` in `assignment_mask` is 1 iff `preds[j]` was constrained on this path,
    /// and bit `j` in `assignment_val` is its assigned value.
    leaves: Vec<(u32, u32, u32)>,
    miss_outcome: Option<ExitOutcome>,
    hit_outcome: Option<ExitOutcome>,
    /// Representative concrete exit block for `miss_outcome` and `hit_outcome` (when Dispatch).
    miss_exit_blk: Option<usize>,
    hit_exit_blk: Option<usize>,
    aborted: bool,
}

impl DfsState {
    fn new() -> Self {
        Self {
            preds: Vec::new(),
            pred_id: HashMap::new(),
            atoms: Vec::new(),
            atom_id: HashMap::new(),
            leaves: Vec::new(),
            miss_outcome: None,
            hit_outcome: None,
            miss_exit_blk: None,
            hit_exit_blk: None,
            aborted: false,
        }
    }

    fn intern_pred(&mut self, p: LeafPred) -> Option<usize> {
        if let Some(&id) = self.pred_id.get(&p) {
            return Some(id);
        }
        if self.preds.len() >= MAX_LEAF_PREDS {
            self.aborted = true;
            return None;
        }
        let id = self.preds.len();
        self.preds.push(p.clone());
        self.pred_id.insert(p, id);
        Some(id)
    }

    fn intern_atom(&mut self, a: LoadAtom) -> Option<usize> {
        let mut key = a.clone();
        let orig_nu = match &mut key.handle {
            HeapHandle::Created { non_uniform, .. } => std::mem::replace(non_uniform, false),
            HeapHandle::Existing(_) => false,
        };
        if let Some(&id) = self.atom_id.get(&key) {
            if orig_nu
                && let HeapHandle::Created { non_uniform, .. } = &mut self.atoms[id].handle
            {
                *non_uniform = true;
            }
            return Some(id);
        }
        if self.atoms.len() >= MAX_LOAD_ATOMS {
            self.aborted = true;
            return None;
        }
        let id = self.atoms.len();
        self.atoms.push(a);
        self.atom_id.insert(key, id);
        Some(id)
    }
}

fn dominates(idom: &[usize], a: usize, mut b: usize) -> bool {
    loop {
        if b == a {
            return true;
        }
        if b >= idom.len() || idom[b] == b || idom[b] == usize::MAX {
            return false;
        }
        b = idom[b];
    }
}

impl Module {
    /// Collapses jump-threaded acyclic pure-read boolean OR-of-guarded-loads DAGs
    /// into structured linear load chains after exhaustive truth-table verification.
    pub(crate) fn collapse_pure_any_load_dags(&mut self) -> bool {
        self.collapse_pure_any_load_dags_min(MIN_REGION_BLOCKS, 16)
    }

    fn collapse_pure_any_load_dags_min(
        &mut self,
        min_region_blocks: usize,
        min_join_preds: usize,
    ) -> bool {
        if self.blocks.len() < min_region_blocks + 2 {
            return false;
        }
        let Some(&heap_fn) = self.func_ids.get("dx.op.createHandleFromHeap") else {
            return false;
        };
        let Some(&ann_fn) = self.func_ids.get("dx.op.annotateHandle") else {
            return false;
        };
        let Some(&buf_load_fn) = self.func_ids.get("dx.op.bufferLoad.f32") else {
            return false;
        };
        let Some(&rfl_fn) = self.func_ids.get("dx.op.waveReadLaneFirst.i32") else {
            return false;
        };
        let fns = FnIds {
            heap_fn,
            ann_fn,
            buf_load_fn,
            rfl_fn,
        };

        let mut any_changed = false;
        for _pass in 0..8 {
            let tree = self.dominator_tree();
            if !self.has_large_join(&tree, min_join_preds) {
                break;
            }
            let idom = self.build_idom_table(&tree);
            let mut def_blk = vec![usize::MAX; self.insts.len()];
            for &b in &tree.order {
                for &i in &self.blocks[b].phis {
                    def_blk[i as usize] = b;
                }
                for &i in &self.blocks[b].body {
                    def_blk[i as usize] = b;
                }
            }

            let mut changed_round = false;
            // Scan blocks in reverse post-order for candidate entries.
            let candidates: Vec<usize> = tree.order.clone();
            for entry in candidates {
                if self.try_collapse_from_entry(entry, &idom, &def_blk, &fns, min_region_blocks) {
                    changed_round = true;
                    any_changed = true;
                    break;
                }
            }
            if !changed_round {
                break;
            }
        }
        any_changed
    }

    fn has_large_join(&self, tree: &Tree, min_join_preds: usize) -> bool {
        tree.preds.iter().any(|p| p.len() >= min_join_preds)
    }

    fn build_idom_table(&self, tree: &Tree) -> Vec<usize> {
        let mut idom = vec![usize::MAX; self.blocks.len()];
        if !tree.order.is_empty() {
            idom[tree.order[0]] = tree.order[0];
        }
        for (p, kids) in tree.children.iter().enumerate() {
            for &c in kids {
                idom[c] = p;
            }
        }
        idom
    }

    fn is_whitelisted_region_inst(&self, i: u32, fns: &FnIds) -> bool {
        match &self.insts[i as usize].op {
            Op::Phi(_) => true,
            Op::Bin(op, _, _) => matches!(
                op,
                Bin::Add
                    | Bin::Sub
                    | Bin::Mul
                    | Bin::Or
                    | Bin::And
                    | Bin::Xor
                    | Bin::LShr
                    | Bin::Shl
            ),
            Op::Cmp(p, _, _) => *p >= 32, // integer icmp only
            Op::Select(_, _, _) => true,
            Op::Cast(Cast::Bitcast, _) => true,
            Op::Extract(_, _) | Op::ExtractElement(_, _) => true,
            Op::Call(f, _) => {
                *f == fns.heap_fn
                    || *f == fns.ann_fn
                    || *f == fns.buf_load_fn
                    || *f == fns.rfl_fn
            }
            _ => false,
        }
    }

    /// True if block `b` is a region exit dispatcher: strictly dominated by `entry`,
    /// ends with `CondBr(ext_cond, t, f)` where `ext_cond` is defined strictly BEFORE
    /// `entry` (not in `entry` or inside `R`), and has `<= 1` pure op (`or ext, C`).
    fn is_dispatch_exit(&self, b: usize, entry: usize, def_blk: &[usize], idom: &[usize]) -> bool {
        if !self.blocks[b].phis.is_empty() || self.blocks[b].body.len() > 1 {
            return false;
        }
        let Some(Term::CondBr(c, _, _)) = self.blocks[b].term else {
            return false;
        };
        let V::Inst(ci) = c else { return false };
        let cb = def_blk.get(ci as usize).copied().unwrap_or(usize::MAX);
        // Defined strictly above `entry` (dominates `entry` and != `entry`).
        cb != entry && cb != usize::MAX && dominates(idom, cb, entry)
    }

    fn try_collapse_from_entry(
        &mut self,
        entry: usize,
        idom: &[usize],
        def_blk: &[usize],
        fns: &FnIds,
        min_region_blocks: usize,
    ) -> bool {
        let Some(Term::CondBr(entry_cond, entry_t, entry_f)) = self.blocks[entry].term else {
            return false;
        };
        // Quick filter: `entry_cond` must be a pure integer/bool op defined in `entry`.
        if let V::Inst(ci) = entry_cond {
            if def_blk.get(ci as usize).copied() != Some(entry) {
                return false;
            }
            if !self.is_whitelisted_region_inst(ci, fns) {
                return false;
            }
        } else {
            return false;
        }

        // BFS from `{entry_t, entry_f}` to collect candidate pure-read region `R`.
        let mut region: HashSet<usize> = HashSet::new();
        let mut boundary: HashSet<usize> = HashSet::new();
        let mut queue = vec![entry_t, entry_f];
        while let Some(b) = queue.pop() {
            if b == entry || region.contains(&b) || boundary.contains(&b) {
                continue;
            }
            // Must be strictly dominated by `entry` to be internal to `R`.
            if !dominates(idom, entry, b) {
                boundary.insert(b);
                continue;
            }
            if self.is_dispatch_exit(b, entry, def_blk, idom) {
                boundary.insert(b);
                continue;
            }
            let pure = self.blocks[b]
                .body
                .iter()
                .all(|&i| self.is_whitelisted_region_inst(i, fns));
            if !pure || matches!(self.blocks[b].term, None | Some(Term::Ret)) {
                boundary.insert(b);
                continue;
            }
            region.insert(b);
            if region.len() > MAX_REGION_BLOCKS {
                return false;
            }
            for &s in &*successors(self.blocks[b].term) {
                if !region.contains(&s) && !boundary.contains(&s) {
                    queue.push(s);
                }
            }
        }

        if region.len() < min_region_blocks {
            return false;
        }

        // Verify `R` is strictly acyclic (Kahn's algorithm).
        let mut in_deg: HashMap<usize, usize> = region.iter().map(|&b| (b, 0)).collect();
        for &b in &region {
            for &s in &*successors(self.blocks[b].term) {
                if let Some(d) = in_deg.get_mut(&s) {
                    *d += 1;
                }
            }
        }
        let mut stack: Vec<usize> = in_deg
            .iter()
            .filter_map(|(&b, &d)| (d == 0).then_some(b))
            .collect();
        let mut visited = 0usize;
        while let Some(u) = stack.pop() {
            visited += 1;
            for &s in &*successors(self.blocks[u].term) {
                if let Some(d) = in_deg.get_mut(&s) {
                    *d -= 1;
                    if *d == 0 {
                        stack.push(s);
                    }
                }
            }
        }
        if visited != region.len() {
            return false;
        }

        // Verify NO value defined in `region` is used outside `region` except as a
        // phi incoming operand from a `region` predecessor in a `boundary` block.
        let mut region_insts: HashSet<u32> = HashSet::new();
        for &b in &region {
            for &i in &self.blocks[b].phis {
                region_insts.insert(i);
            }
            for &i in &self.blocks[b].body {
                region_insts.insert(i);
            }
        }
        for (bi, blk) in self.blocks.iter().enumerate() {
            if region.contains(&bi) {
                continue;
            }
            for &i in &blk.body {
                let mut leaked = false;
                super::for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(id) = v
                        && region_insts.contains(&id)
                    {
                        leaked = true;
                    }
                });
                if leaked {
                    return false;
                }
            }
            if let Some(Term::CondBr(V::Inst(id), _, _)) = blk.term
                && region_insts.contains(&id)
            {
                return false;
            }
            for &i in &blk.phis {
                if let Op::Phi(pairs) = &self.insts[i as usize].op {
                    for &(v, p) in pairs {
                        if let V::Inst(id) = v
                            && region_insts.contains(&id)
                            && !(boundary.contains(&bi) && region.contains(&p))
                        {
                            return false;
                        }
                    }
                }
            }
        }

        // Seed entry-defined pure values (unfolding entry's pure integer/bool tail).
        let mut dfs = DfsState::new();
        let mut base_env: HashMap<V, SymVal> = HashMap::new();
        // Run DFS starting at `entry`'s terminator (evaluating `entry_cond` symbolically).
        self.dfs_eval_cond_and_step(
            entry,
            entry_cond,
            entry_t,
            entry_f,
            entry,
            &region,
            &boundary,
            def_blk,
            fns,
            &mut base_env,
            0,
            0,
            0,
            false,
            &mut dfs,
        );

        if dfs.aborted || dfs.atoms.is_empty() || dfs.leaves.is_empty() {
            return false;
        }
        let (Some(miss_out), Some(hit_out)) = (dfs.miss_outcome.clone(), dfs.hit_outcome.clone())
        else {
            return false;
        };
        if miss_out == hit_out {
            return false;
        }

        // Build exact truth tables over `0..2^M` and synthesize minimal guard cubes.
        let m = dfs.preds.len();
        let k = dfs.atoms.len();
        let n_assign = 1usize << m;
        let mut atom_tables = vec![vec![false; n_assign]; k];
        let mut covered = vec![false; n_assign];
        for &(amask, aval, reached) in &dfs.leaves {
            // Fill every assignment `a` matching `(a & amask) == aval`.
            let free = ((1u32 << m) - 1) & !amask;
            let mut sub = free;
            loop {
                let a = (aval | sub) as usize;
                if covered[a] {
                    // Overlapping cubes with different reached sets would mean non-determinism!
                    for ai in 0..k {
                        if atom_tables[ai][a] != ((reached & (1 << ai)) != 0) {
                            return false;
                        }
                    }
                } else {
                    covered[a] = true;
                    for ai in 0..k {
                        atom_tables[ai][a] = (reached & (1 << ai)) != 0;
                    }
                }
                if sub == 0 {
                    break;
                }
                sub = (sub - 1) & free;
            }
        }
        if !covered.iter().all(|&c| c) {
            return false;
        }

        // Synthesize and EXHAUSTIVELY VERIFY a single-cube guard `(req_mask, req_val)` for each atom!
        let mut atom_guards: Vec<(u32, u32)> = Vec::with_capacity(k);
        for ai in 0..k {
            let tbl = &atom_tables[ai];
            let mut seen_true = 0u32;
            let mut seen_false = 0u32;
            let mut any_true = false;
            for (a, &on) in tbl.iter().enumerate() {
                if on {
                    any_true = true;
                    let au = a as u32;
                    seen_true |= au;
                    seen_false |= (!au) & ((1u32 << m) - 1);
                }
            }
            if !any_true {
                // Atom never reached — impossible since we interned it on a path.
                return false;
            }
            // Bit `j` must be 1 if `seen_true[j]==1 && seen_false[j]==0`;
            // must be 0 if `seen_true[j]==0 && seen_false[j]==1`;
            // don't-care if both are 1.
            let must_1 = seen_true & !seen_false;
            let must_0 = seen_false & !seen_true;
            let req_mask = must_1 | must_0;
            let req_val = must_1;
            // EXHAUSTIVE PROOF: verify `((a & req_mask) == req_val) == tbl[a]` for EVERY `a in 0..2^M`!
            for (a, &expected) in tbl.iter().enumerate() {
                let got = ((a as u32) & req_mask) == req_val;
                if got != expected {
                    return false;
                }
            }
            atom_guards.push((req_mask, req_val));
        }

        // PROOF PASSED 100%! Rewrite `entry` -> structured linear chain of `K` guarded loads!
        self.emit_collapsed_chain(
            entry,
            idom,
            &region,
            &boundary,
            &dfs.preds,
            &dfs.atoms,
            &atom_guards,
            &miss_out,
            &hit_out,
            dfs.miss_exit_blk,
            dfs.hit_exit_blk,
        )
    }

    /// Canonicalizes an external `annotateHandle(createHandleFromHeap(...))` defined before `entry`
    /// into the same `HeapHandle::Created` representation as an identical in-region handle chain,
    /// so CSE-hoisted and in-region duplicates of the same resource unify to one `LoadAtom`.
    fn canonicalize_ext_handle(&self, v: V, fns: &FnIds) -> HeapHandle {
        let V::Inst(ann_i) = v else {
            return HeapHandle::Existing(v);
        };
        let Op::Call(af, ref aargs) = self.insts[ann_i as usize].op else {
            return HeapHandle::Existing(v);
        };
        if af != fns.ann_fn || aargs.len() != 3 {
            return HeapHandle::Existing(v);
        }
        let V::Inst(raw_i) = aargs[1] else {
            return HeapHandle::Existing(v);
        };
        let Op::Call(rf, ref rargs) = self.insts[raw_i as usize].op else {
            return HeapHandle::Existing(v);
        };
        if rf != fns.heap_fn || rargs.len() != 4 {
            return HeapHandle::Existing(v);
        }
        let props = aargs[2];
        let hidx_v = rargs[1];
        let Some(sh_c) = self.int_value(rargs[2]) else {
            return HeapHandle::Existing(v);
        };
        let Some(nu_c) = self.int_value(rargs[3]) else {
            return HeapHandle::Existing(v);
        };
        let heap_idx = self
            .canonicalize_ext_heap_idx(hidx_v)
            .unwrap_or(HeapIdxExpr::External(hidx_v));
        HeapHandle::Created {
            heap_idx,
            sampler_heap: sh_c != 0,
            non_uniform: nu_c != 0,
            props,
        }
    }

    fn canonicalize_ext_poly(&self, v: V, depth: u32) -> Poly32 {
        if let Some(c) = self.int_value(v) {
            return Poly32::constant(c as u32);
        }
        if depth > 0
            && let V::Inst(i) = v
        {
            match self.insts[i as usize].op {
                Op::Bin(Bin::Add, a, b) => {
                    return self
                        .canonicalize_ext_poly(a, depth - 1)
                        .add(&self.canonicalize_ext_poly(b, depth - 1));
                }
                Op::Bin(Bin::Sub, a, b) => {
                    return self
                        .canonicalize_ext_poly(a, depth - 1)
                        .sub(&self.canonicalize_ext_poly(b, depth - 1));
                }
                _ => {}
            }
        }
        Poly32::var(v)
    }

    fn canonicalize_ext_heap_idx(&self, v: V) -> Option<HeapIdxExpr> {
        let V::Inst(si) = v else { return None };
        let Op::Select(c, t, f) = self.insts[si as usize].op else {
            return None;
        };
        let fallback = self.int_value(t)? as u32;
        let V::Inst(ci) = c else { return None };
        let Op::Cmp(pred::IUGE, cmp_l, cmp_r) = self.insts[ci as usize].op else {
            return None;
        };
        let lim = self.int_value(cmp_r)? as u32;
        if cmp_l != f {
            return None;
        }
        let V::Inst(li) = f else { return None };
        let Op::Bin(Bin::LShr, base_v, sh_v) = self.insts[li as usize].op else {
            return None;
        };
        let shift = self.int_value(sh_v)? as u32;
        let base = self.canonicalize_ext_poly(base_v, 4);
        Some(HeapIdxExpr::ClampedShift {
            base,
            shift,
            lim,
            fallback,
        })
    }

    fn is_entry_unfoldable(&self, i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Bin(op, _, _) => matches!(
                op,
                Bin::Add
                    | Bin::Sub
                    | Bin::Mul
                    | Bin::Or
                    | Bin::And
                    | Bin::Xor
                    | Bin::LShr
                    | Bin::Shl
            ),
            Op::Cmp(p, _, _) => *p >= 32,
            Op::Select(_, _, _) => true,
            _ => false,
        }
    }

    fn resolve_val_sym(
        &self,
        v: V,
        entry: usize,
        region: &HashSet<usize>,
        def_blk: &[usize],
        fns: &FnIds,
        env: &HashMap<V, SymVal>,
        assign_mask: u32,
        assign_val: u32,
        dfs: &mut DfsState,
        depth: u32,
    ) -> Option<SymVal> {
        if depth > 16 {
            dfs.aborted = true;
            return None;
        }
        if let Some(sv) = env.get(&v) {
            return Some(sv.clone());
        }
        if let Some(c) = self.int_value(v) {
            return Some(match self.types[self.type_of(v).0 as usize] {
                TypeDef::Int(1) => SymVal::Bool(c != 0),
                _ => SymVal::Poly(Poly32::constant(c as u32)),
            });
        }
        if let V::Inst(i) = v {
            let db = def_blk.get(i as usize).copied().unwrap_or(usize::MAX);
            // Unfold pure integer/bool combinators defined in `entry` (never Calls/Casts/Extracts,
            // which are entry-level input variables like `W`, `D`, `x0`, `y0`, `z0`, `casc`).
            if db == entry && self.is_entry_unfoldable(i) {
                return self.eval_inst_pure(
                    i,
                    entry,
                    region,
                    def_blk,
                    fns,
                    env,
                    assign_mask,
                    assign_val,
                    dfs,
                    depth + 1,
                );
            }
        }
        Some(SymVal::Poly(Poly32::var(v)))
    }

    /// Evaluates a single pure instruction (may return `Err(LeafPred)` if an unassigned
    /// leaf predicate must be split by DFS).
    #[allow(clippy::too_many_arguments)]
    fn eval_inst_step(
        &self,
        i: u32,
        entry: usize,
        region: &HashSet<usize>,
        def_blk: &[usize],
        fns: &FnIds,
        env: &HashMap<V, SymVal>,
        assign_mask: u32,
        assign_val: u32,
        dfs: &mut DfsState,
        depth: u32,
    ) -> Result<SymVal, Option<LeafPred>> {
        if depth > 16 {
            dfs.aborted = true;
            return Err(None);
        }
        let get = |v: V, dfs: &mut DfsState| -> Result<SymVal, Option<LeafPred>> {
            if let Some(sv) = env.get(&v) {
                return Ok(sv.clone());
            }
            if let Some(c) = self.int_value(v) {
                return Ok(match self.types[self.type_of(v).0 as usize] {
                    TypeDef::Int(1) => SymVal::Bool(c != 0),
                    _ => SymVal::Poly(Poly32::constant(c as u32)),
                });
            }
            if let V::Inst(id) = v {
                let db = def_blk.get(id as usize).copied().unwrap_or(usize::MAX);
                if db == entry && self.is_entry_unfoldable(id) {
                    return self.eval_inst_step(
                        id,
                        entry,
                        region,
                        def_blk,
                        fns,
                        env,
                        assign_mask,
                        assign_val,
                        dfs,
                        depth + 1,
                    );
                }
            }
            Ok(SymVal::Poly(Poly32::var(v)))
        };

        let eval_leaf = |p: LeafPred, dfs: &mut DfsState| -> Result<bool, Option<LeafPred>> {
            let Some(pid) = dfs.intern_pred(p.clone()) else {
                return Err(None);
            };
            if (assign_mask & (1u32 << pid)) != 0 {
                Ok((assign_val & (1u32 << pid)) != 0)
            } else {
                Err(Some(p))
            }
        };

        let inst = &self.insts[i as usize];
        match &inst.op {
            Op::Bin(op, a, b) => {
                let sa = get(*a, dfs)?;
                let sb = get(*b, dfs)?;
                match op {
                    Bin::Add => match (sa, sb) {
                        (SymVal::Poly(pa), SymVal::Poly(pb)) => Ok(SymVal::Poly(pa.add(&pb))),
                        _ => {
                            dfs.aborted = true;
                            Err(None)
                        }
                    },
                    Bin::Sub => match (sa, sb) {
                        (SymVal::Poly(pa), SymVal::Poly(pb)) => Ok(SymVal::Poly(pa.sub(&pb))),
                        _ => {
                            dfs.aborted = true;
                            Err(None)
                        }
                    },
                    Bin::Mul => match (sa, sb) {
                        (SymVal::Poly(pa), SymVal::Poly(pb)) => match pa.mul(&pb) {
                            Some(p) => Ok(SymVal::Poly(p)),
                            None => {
                                dfs.aborted = true;
                                Err(None)
                            }
                        },
                        _ => {
                            dfs.aborted = true;
                            Err(None)
                        }
                    },
                    Bin::LShr => match (sa, sb) {
                        (SymVal::Poly(pa), SymVal::Poly(pb)) => {
                            if let Some(sh) = pb.as_const() {
                                if let Some(ca) = pa.as_const() {
                                    Ok(SymVal::Poly(Poly32::constant(ca.wrapping_shr(sh))))
                                } else {
                                    Ok(SymVal::LShr(pa, sh))
                                }
                            } else {
                                dfs.aborted = true;
                                Err(None)
                            }
                        }
                        _ => {
                            dfs.aborted = true;
                            Err(None)
                        }
                    },
                    Bin::Shl => match (sa, sb) {
                        (SymVal::Poly(pa), SymVal::Poly(pb)) => {
                            if let Some(sh) = pb.as_const() {
                                let factor = Poly32::constant(1u32.wrapping_shl(sh));
                                match pa.mul(&factor) {
                                    Some(p) => Ok(SymVal::Poly(p)),
                                    None => {
                                        dfs.aborted = true;
                                        Err(None)
                                    }
                                }
                            } else {
                                dfs.aborted = true;
                                Err(None)
                            }
                        }
                        _ => {
                            dfs.aborted = true;
                            Err(None)
                        }
                    },
                    Bin::Or => match (sa, sb) {
                        (SymVal::Bool(ba), SymVal::Bool(bb)) => Ok(SymVal::Bool(ba || bb)),
                        (SymVal::Poly(pa), SymVal::Poly(pb)) => {
                            if let Some(cb) = pb.as_const()
                                && pa.terms.len() == 1
                                && let Some((vars, &1)) = pa.terms.iter().next()
                                && vars.len() == 1
                            {
                                // Preserve `or %flags, 8` for exit phi matching, while
                                // still allowing `(a | b)` sign decomposition if needed.
                                return Ok(SymVal::ExtOrConst(vars[0], cb));
                            }
                            if let Some(ca) = pa.as_const()
                                && pb.terms.len() == 1
                                && let Some((vars, &1)) = pb.terms.iter().next()
                                && vars.len() == 1
                            {
                                return Ok(SymVal::ExtOrConst(vars[0], ca));
                            }
                            Ok(SymVal::BitOr(vec![pa, pb]))
                        }
                        (SymVal::BitOr(mut va), SymVal::Poly(pb)) => {
                            va.push(pb);
                            Ok(SymVal::BitOr(va))
                        }
                        (SymVal::Poly(pa), SymVal::BitOr(mut vb)) => {
                            vb.push(pa);
                            Ok(SymVal::BitOr(vb))
                        }
                        (SymVal::BitOr(mut va), SymVal::BitOr(vb)) => {
                            va.extend(vb);
                            Ok(SymVal::BitOr(va))
                        }
                        (SymVal::ExtOrConst(v, c), SymVal::Poly(pb))
                        | (SymVal::Poly(pb), SymVal::ExtOrConst(v, c)) => {
                            Ok(SymVal::BitOr(vec![Poly32::var(v), Poly32::constant(c), pb]))
                        }
                        _ => {
                            dfs.aborted = true;
                            Err(None)
                        }
                    },
                    Bin::And => match (sa, sb) {
                        (SymVal::Bool(ba), SymVal::Bool(bb)) => Ok(SymVal::Bool(ba && bb)),
                        (
                            SymVal::LoadRfl {
                                handle,
                                load_fn,
                                load_op,
                                load_undef,
                                extract_idx,
                                rfl_fn,
                                rfl_op,
                                addr,
                            },
                            SymVal::Poly(pm),
                        )
                        | (
                            SymVal::Poly(pm),
                            SymVal::LoadRfl {
                                handle,
                                load_fn,
                                load_op,
                                load_undef,
                                extract_idx,
                                rfl_fn,
                                rfl_op,
                                addr,
                            },
                        ) => {
                            let Some(mask) = pm.as_const() else {
                                dfs.aborted = true;
                                return Err(None);
                            };
                            Ok(SymVal::LoadMasked {
                                atom_base: Box::new(LoadAtom {
                                    handle,
                                    load_fn,
                                    load_op,
                                    load_undef,
                                    extract_idx,
                                    rfl_fn,
                                    rfl_op,
                                    addr,
                                    mask,
                                    hit_when_zero: true,
                                }),
                            })
                        }
                        _ => {
                            dfs.aborted = true;
                            Err(None)
                        }
                    },
                    Bin::Xor => match (sa, sb) {
                        (SymVal::Bool(ba), SymVal::Bool(bb)) => Ok(SymVal::Bool(ba ^ bb)),
                        (SymVal::LoadCond { atom, true_is_hit }, SymVal::Bool(bb))
                        | (SymVal::Bool(bb), SymVal::LoadCond { atom, true_is_hit }) => {
                            Ok(SymVal::LoadCond {
                                atom,
                                true_is_hit: true_is_hit ^ bb,
                            })
                        }
                        _ => {
                            dfs.aborted = true;
                            Err(None)
                        }
                    },
                    _ => {
                        dfs.aborted = true;
                        Err(None)
                    }
                }
            }
            Op::Cmp(p, a, b) => {
                let sa = get(*a, dfs)?;
                let sb = get(*b, dfs)?;
                // 1. Heap-index clamp compare: `icmp uge (LShr(base, sh)), lim`
                if let (SymVal::LShr(base, sh), SymVal::Poly(plim)) = (&sa, &sb)
                    && *p == pred::IUGE
                    && let Some(lim) = plim.as_const()
                {
                    return Ok(SymVal::ClampCmp(base.clone(), *sh, lim));
                }
                // 2. Load mask test: `icmp eq/ne (rfl(load) & mask), 0`
                if let (SymVal::LoadMasked { atom_base }, SymVal::Poly(pz))
                | (SymVal::Poly(pz), SymVal::LoadMasked { atom_base }) = (&sa, &sb)
                    && pz.as_const() == Some(0)
                    && matches!(*p, pred::EQ | pred::NE)
                {
                    let mut atom = (**atom_base).clone();
                    atom.hit_when_zero = true;
                    return Ok(SymVal::LoadCond {
                        atom,
                        true_is_hit: *p == pred::EQ,
                    });
                }
                // 3. Sign test on BitOr: `(a | b | c) <s 0` or `>s -1`
                let bitor_sign = match (&sa, &sb, *p) {
                    (SymVal::BitOr(ts), SymVal::Poly(k), pred::SLT) if k.as_const() == Some(0) => {
                        Some((ts.as_slice(), true))
                    }
                    (SymVal::BitOr(ts), SymVal::Poly(k), pred::SGT)
                        if k.as_const() == Some(u32::MAX) =>
                    {
                        Some((ts.as_slice(), false))
                    }
                    (SymVal::BitOr(ts), SymVal::Poly(k), pred::SGE) if k.as_const() == Some(0) => {
                        Some((ts.as_slice(), false))
                    }
                    (SymVal::Poly(k), SymVal::BitOr(ts), pred::SGT) if k.as_const() == Some(0) => {
                        Some((ts.as_slice(), true))
                    }
                    (SymVal::Poly(k), SymVal::BitOr(ts), pred::SLT)
                        if k.as_const() == Some(u32::MAX) =>
                    {
                        Some((ts.as_slice(), false))
                    }
                    _ => None,
                };
                if let Some((terms, true_if_any_neg)) = bitor_sign {
                    let mut any_neg = false;
                    for t in terms {
                        if let Some(c) = t.as_const() {
                            if (c as i32) < 0 {
                                any_neg = true;
                                break;
                            }
                            continue;
                        }
                        if eval_leaf(LeafPred::IsNeg(t.clone()), dfs)? {
                            any_neg = true;
                            break;
                        }
                    }
                    return Ok(SymVal::Bool(if true_if_any_neg {
                        any_neg
                    } else {
                        !any_neg
                    }));
                }
                // 4. General integer comparison on two polynomials
                if let (SymVal::Poly(pa), SymVal::Poly(pb)) = (sa, sb) {
                    if let (Some(ca), Some(cb)) = (pa.as_const(), pb.as_const()) {
                        let r = match *p {
                            pred::EQ => ca == cb,
                            pred::NE => ca != cb,
                            pred::IUGT => ca > cb,
                            pred::IUGE => ca >= cb,
                            pred::IULT => ca < cb,
                            pred::IULE => ca <= cb,
                            pred::SGT => (ca as i32) > (cb as i32),
                            pred::SGE => (ca as i32) >= (cb as i32),
                            pred::SLT => (ca as i32) < (cb as i32),
                            pred::SLE => (ca as i32) <= (cb as i32),
                            _ => {
                                dfs.aborted = true;
                                return Err(None);
                            }
                        };
                        return Ok(SymVal::Bool(r));
                    }
                    // Normalize `x <s 0` / `x >s -1` / `x >=s 0` to `LeafPred::IsNeg(x)`!
                    if pb.as_const() == Some(0) && *p == pred::SLT {
                        return Ok(SymVal::Bool(eval_leaf(LeafPred::IsNeg(pa), dfs)?));
                    }
                    if pb.as_const() == Some(u32::MAX) && *p == pred::SGT {
                        return Ok(SymVal::Bool(!eval_leaf(LeafPred::IsNeg(pa), dfs)?));
                    }
                    if pb.as_const() == Some(0) && *p == pred::SGE {
                        return Ok(SymVal::Bool(!eval_leaf(LeafPred::IsNeg(pa), dfs)?));
                    }
                    // Normalize flipped/negated comparisons so `W <=u x` and `x >=u W` and `x <u W` share ONE predicate!
                    let (canon, invert) = match *p {
                        pred::IULE => (LeafPred::Cmp(pred::IULE, pa, pb), false),
                        pred::IUGT => (LeafPred::Cmp(pred::IULE, pa, pb), true),
                        pred::IUGE => (LeafPred::Cmp(pred::IULE, pb, pa), false),
                        pred::IULT => (LeafPred::Cmp(pred::IULE, pb, pa), true),
                        pred::SLE => (LeafPred::Cmp(pred::SLE, pa, pb), false),
                        pred::SGT => (LeafPred::Cmp(pred::SLE, pa, pb), true),
                        pred::SGE => (LeafPred::Cmp(pred::SLE, pb, pa), false),
                        pred::SLT => (LeafPred::Cmp(pred::SLE, pb, pa), true),
                        pred::EQ => {
                            if pa <= pb {
                                (LeafPred::Cmp(pred::EQ, pa, pb), false)
                            } else {
                                (LeafPred::Cmp(pred::EQ, pb, pa), false)
                            }
                        }
                        pred::NE => {
                            if pa <= pb {
                                (LeafPred::Cmp(pred::EQ, pa, pb), true)
                            } else {
                                (LeafPred::Cmp(pred::EQ, pb, pa), true)
                            }
                        }
                        _ => {
                            dfs.aborted = true;
                            return Err(None);
                        }
                    };
                    let v = eval_leaf(canon, dfs)?;
                    return Ok(SymVal::Bool(v ^ invert));
                }
                dfs.aborted = true;
                Err(None)
            }
            Op::Select(c, t, f) => {
                let sc = get(*c, dfs)?;
                // Heap-index clamp select: `select(ClampCmp(base, sh, lim), fallback, LShr(base, sh))`
                if let SymVal::ClampCmp(base, sh, lim) = sc {
                    let st = get(*t, dfs)?;
                    let sf = get(*f, dfs)?;
                    if let (SymVal::Poly(pfb), SymVal::LShr(b2, sh2)) = (st, sf)
                        && let Some(fallback) = pfb.as_const()
                        && b2 == base
                        && sh2 == sh
                    {
                        return Ok(SymVal::HeapIdx(HeapIdxExpr::ClampedShift {
                            base,
                            shift: sh,
                            lim,
                            fallback,
                        }));
                    }
                    dfs.aborted = true;
                    return Err(None);
                }
                if let SymVal::Bool(cond) = sc {
                    // Short-circuit: ONLY evaluate the taken branch so unused predicates don't split!
                    if cond {
                        get(*t, dfs)
                    } else {
                        get(*f, dfs)
                    }
                } else {
                    dfs.aborted = true;
                    Err(None)
                }
            }
            Op::Extract(agg, idx) => match get(*agg, dfs)? {
                SymVal::LoadRaw {
                    handle,
                    load_fn,
                    load_op,
                    load_undef,
                    addr,
                } => Ok(SymVal::LoadExtracted {
                    handle,
                    load_fn,
                    load_op,
                    load_undef,
                    extract_idx: *idx,
                    addr,
                }),
                _ => {
                    dfs.aborted = true;
                    Err(None)
                }
            },
            Op::Cast(Cast::Bitcast, src) => get(*src, dfs),
            Op::Call(f, args) => {
                if *f == fns.heap_fn && args.len() == 4 {
                    let idx_sym = get(args[1], dfs)?;
                    let hidx = match idx_sym {
                        SymVal::HeapIdx(h) => h,
                        SymVal::Poly(p) => {
                            if p.terms.len() == 1
                                && let Some((vars, &1)) = p.terms.iter().next()
                                && vars.len() == 1
                            {
                                self.canonicalize_ext_heap_idx(vars[0])
                                    .unwrap_or(HeapIdxExpr::External(vars[0]))
                            } else {
                                dfs.aborted = true;
                                return Err(None);
                            }
                        }
                        _ => {
                            dfs.aborted = true;
                            return Err(None);
                        }
                    };
                    let (Some(sh_c), Some(nu_c)) =
                        (self.int_value(args[2]), self.int_value(args[3]))
                    else {
                        dfs.aborted = true;
                        return Err(None);
                    };
                    Ok(SymVal::RawHandle(hidx, sh_c != 0, nu_c != 0))
                } else if *f == fns.ann_fn && args.len() == 3 {
                    let SymVal::RawHandle(heap_idx, sampler_heap, non_uniform) =
                        get(args[1], dfs)?
                    else {
                        dfs.aborted = true;
                        return Err(None);
                    };
                    Ok(SymVal::AnnHandle(HeapHandle::Created {
                        heap_idx,
                        sampler_heap,
                        non_uniform,
                        props: args[2],
                    }))
                } else if *f == fns.buf_load_fn && args.len() == 4 {
                    let handle = match get(args[1], dfs)? {
                        SymVal::AnnHandle(h) => h,
                        SymVal::Poly(_) => {
                            // External annotated handle defined outside `region` (dominating `entry`).
                            let V::Inst(hi) = args[1] else {
                                dfs.aborted = true;
                                return Err(None);
                            };
                            let hb = def_blk.get(hi as usize).copied().unwrap_or(usize::MAX);
                            if region.contains(&hb) {
                                dfs.aborted = true;
                                return Err(None);
                            }
                            self.canonicalize_ext_handle(args[1], fns)
                        }
                        _ => {
                            dfs.aborted = true;
                            return Err(None);
                        }
                    };
                    let SymVal::Poly(addr) = get(args[2], dfs)? else {
                        dfs.aborted = true;
                        return Err(None);
                    };
                    Ok(SymVal::LoadRaw {
                        handle,
                        load_fn: *f,
                        load_op: args[0],
                        load_undef: args[3],
                        addr,
                    })
                } else if *f == fns.rfl_fn && args.len() == 2 {
                    let SymVal::LoadExtracted {
                        handle,
                        load_fn,
                        load_op,
                        load_undef,
                        extract_idx,
                        addr,
                    } = get(args[1], dfs)?
                    else {
                        dfs.aborted = true;
                        return Err(None);
                    };
                    Ok(SymVal::LoadRfl {
                        handle,
                        load_fn,
                        load_op,
                        load_undef,
                        extract_idx,
                        rfl_fn: *f,
                        rfl_op: args[0],
                        addr,
                    })
                } else {
                    dfs.aborted = true;
                    Err(None)
                }
            }
            _ => {
                dfs.aborted = true;
                Err(None)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_inst_pure(
        &self,
        i: u32,
        entry: usize,
        region: &HashSet<usize>,
        def_blk: &[usize],
        fns: &FnIds,
        env: &HashMap<V, SymVal>,
        assign_mask: u32,
        assign_val: u32,
        dfs: &mut DfsState,
        depth: u32,
    ) -> Option<SymVal> {
        self.eval_inst_step(
            i,
            entry,
            region,
            def_blk,
            fns,
            env,
            assign_mask,
            assign_val,
            dfs,
            depth,
        )
        .ok()
    }

    #[allow(clippy::too_many_arguments)]
    fn dfs_eval_cond_and_step(
        &self,
        cur_blk: usize,
        cond_v: V,
        t_blk: usize,
        f_blk: usize,
        entry: usize,
        region: &HashSet<usize>,
        boundary: &HashSet<usize>,
        def_blk: &[usize],
        fns: &FnIds,
        env: &mut HashMap<V, SymVal>,
        assign_mask: u32,
        assign_val: u32,
        reached_atoms: u32,
        expect_hit_only: bool,
        dfs: &mut DfsState,
    ) {
        if dfs.aborted {
            return;
        }
        let res = match cond_v {
            V::Inst(ci) if !env.contains_key(&cond_v) => self.eval_inst_step(
                ci,
                entry,
                region,
                def_blk,
                fns,
                env,
                assign_mask,
                assign_val,
                dfs,
                0,
            ),
            _ => match self.resolve_val_sym(
                cond_v,
                entry,
                region,
                def_blk,
                fns,
                env,
                assign_mask,
                assign_val,
                dfs,
                0,
            ) {
                Some(sv) => Ok(sv),
                None => Err(None),
            },
        };
        match res {
            Ok(SymVal::Bool(b)) => {
                let next = if b { t_blk } else { f_blk };
                self.dfs_step_block(
                    cur_blk,
                    next,
                    entry,
                    region,
                    boundary,
                    def_blk,
                    fns,
                    env,
                    assign_mask,
                    assign_val,
                    reached_atoms,
                    expect_hit_only,
                    dfs,
                );
            }
            Ok(SymVal::LoadCond { atom, true_is_hit }) => {
                if expect_hit_only {
                    // A HIT path must NOT execute any additional loads before reaching EXIT_HIT!
                    dfs.aborted = true;
                    return;
                }
                let Some(aid) = dfs.intern_atom(atom) else {
                    return;
                };
                let (hit_blk, miss_blk) = if true_is_hit {
                    (t_blk, f_blk)
                } else {
                    (f_blk, t_blk)
                };
                // 1. Verify HIT side reaches EXIT_HIT unconditionally with zero further loads!
                let mut hit_env = env.clone();
                self.dfs_step_block(
                    cur_blk,
                    hit_blk,
                    entry,
                    region,
                    boundary,
                    def_blk,
                    fns,
                    &mut hit_env,
                    assign_mask,
                    assign_val,
                    reached_atoms | (1u32 << aid),
                    true,
                    dfs,
                );
                if dfs.aborted {
                    return;
                }
                // 2. Continue along MISS side, recording this load atom as reached!
                self.dfs_step_block(
                    cur_blk,
                    miss_blk,
                    entry,
                    region,
                    boundary,
                    def_blk,
                    fns,
                    env,
                    assign_mask,
                    assign_val,
                    reached_atoms | (1u32 << aid),
                    false,
                    dfs,
                );
            }
            Err(Some(p)) => {
                let Some(pid) = dfs.intern_pred(p) else {
                    return;
                };
                let bit = 1u32 << pid;
                let mut env_t = env.clone();
                self.dfs_eval_cond_and_step(
                    cur_blk,
                    cond_v,
                    t_blk,
                    f_blk,
                    entry,
                    region,
                    boundary,
                    def_blk,
                    fns,
                    &mut env_t,
                    assign_mask | bit,
                    assign_val | bit,
                    reached_atoms,
                    expect_hit_only,
                    dfs,
                );
                if dfs.aborted {
                    return;
                }
                self.dfs_eval_cond_and_step(
                    cur_blk,
                    cond_v,
                    t_blk,
                    f_blk,
                    entry,
                    region,
                    boundary,
                    def_blk,
                    fns,
                    env,
                    assign_mask | bit,
                    assign_val,
                    reached_atoms,
                    expect_hit_only,
                    dfs,
                );
            }
            _ => {
                dfs.aborted = true;
            }
        }
    }

    fn classify_exit_phi_val(&self, v: V, env: &HashMap<V, SymVal>) -> Option<ExitPhiVal> {
        if let Some(sv) = env.get(&v) {
            match sv {
                SymVal::ExtOrConst(base, c) => return Some(ExitPhiVal::OrConst(*base, *c)),
                SymVal::Poly(p) => {
                    if p.terms.len() == 1
                        && let Some((vars, &1)) = p.terms.iter().next()
                        && vars.len() == 1
                    {
                        return Some(ExitPhiVal::External(vars[0]));
                    }
                    return None;
                }
                _ => return None,
            }
        }
        Some(ExitPhiVal::External(v))
    }

    fn compute_exit_outcome(
        &self,
        prev_blk: usize,
        exit_blk: usize,
        entry: usize,
        region: &HashSet<usize>,
        def_blk: &[usize],
        fns: &FnIds,
        env: &HashMap<V, SymVal>,
        assign_mask: u32,
        assign_val: u32,
        dfs: &mut DfsState,
    ) -> Option<ExitOutcome> {
        // Case 1: `exit_blk` is a dispatch block (e.g. `6514`/`3781`/`6516`) with `CondBr(ext_cond, t, f)`.
        if let Some(Term::CondBr(cond, t, f)) = self.blocks[exit_blk].term
            && self.blocks[exit_blk].phis.is_empty()
            && self.blocks[exit_blk].body.len() <= 1
        {
            let mut tmp_env = env.clone();
            for &i in &self.blocks[exit_blk].body {
                if !self.is_whitelisted_region_inst(i, fns) {
                    return None;
                }
                let sv = self
                    .eval_inst_step(
                        i,
                        entry,
                        region,
                        def_blk,
                        fns,
                        &tmp_env,
                        assign_mask,
                        assign_val,
                        dfs,
                        0,
                    )
                    .ok()?;
                tmp_env.insert(V::Inst(i), sv);
            }
            let collect_phis = |succ: usize| -> Option<Vec<ExitPhiVal>> {
                let mut out = Vec::new();
                for &pi in &self.blocks[succ].phis {
                    let Op::Phi(pairs) = &self.insts[pi as usize].op else {
                        return None;
                    };
                    let &v = pairs
                        .iter()
                        .find_map(|(v, p)| (*p == exit_blk).then_some(v))?;
                    out.push(self.classify_exit_phi_val(v, &tmp_env)?);
                }
                Some(out)
            };
            return Some(ExitOutcome::Dispatch {
                cond,
                t,
                f,
                t_phis: collect_phis(t)?,
                f_phis: collect_phis(f)?,
            });
        }
        // Case 2: `exit_blk` is an external join block (e.g. `11703`).
        let mut phi_vals = Vec::new();
        for &pi in &self.blocks[exit_blk].phis {
            let Op::Phi(pairs) = &self.insts[pi as usize].op else {
                return None;
            };
            let &v = pairs
                .iter()
                .find_map(|(v, p)| (*p == prev_blk).then_some(v))?;
            phi_vals.push(self.classify_exit_phi_val(v, env)?);
        }
        Some(ExitOutcome::Join {
            target: exit_blk,
            phi_vals,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn dfs_step_block(
        &self,
        prev_blk: usize,
        cur_blk: usize,
        entry: usize,
        region: &HashSet<usize>,
        boundary: &HashSet<usize>,
        def_blk: &[usize],
        fns: &FnIds,
        env: &mut HashMap<V, SymVal>,
        assign_mask: u32,
        assign_val: u32,
        reached_atoms: u32,
        expect_hit_only: bool,
        dfs: &mut DfsState,
    ) {
        if dfs.aborted {
            return;
        }
        if boundary.contains(&cur_blk) || !region.contains(&cur_blk) {
            let Some(out) = self.compute_exit_outcome(
                prev_blk,
                cur_blk,
                entry,
                region,
                def_blk,
                fns,
                env,
                assign_mask,
                assign_val,
                dfs,
            ) else {
                dfs.aborted = true;
                return;
            };
            if expect_hit_only {
                match &dfs.hit_outcome {
                    Some(prev) if prev != &out => {
                        dfs.aborted = true;
                    }
                    None => {
                        dfs.hit_outcome = Some(out);
                        dfs.hit_exit_blk = Some(cur_blk);
                    }
                    _ => {}
                }
            } else {
                match &dfs.miss_outcome {
                    Some(prev) if prev != &out => {
                        dfs.aborted = true;
                    }
                    None => {
                        dfs.miss_outcome = Some(out);
                        dfs.miss_exit_blk = Some(cur_blk);
                    }
                    _ => {}
                }
                if dfs.leaves.len() >= MAX_DFS_LEAVES {
                    dfs.aborted = true;
                    return;
                }
                dfs.leaves.push((assign_mask, assign_val, reached_atoms));
            }
            return;
        }

        // Resolve phis at top of `cur_blk` using `prev_blk`.
        let mut phi_vals: Vec<(V, SymVal)> = Vec::new();
        for &pi in &self.blocks[cur_blk].phis {
            let Op::Phi(pairs) = &self.insts[pi as usize].op else {
                dfs.aborted = true;
                return;
            };
            let Some(&in_v) = pairs
                .iter()
                .find_map(|(v, p)| (*p == prev_blk).then_some(v))
            else {
                dfs.aborted = true;
                return;
            };
            let Some(sv) = self.resolve_val_sym(
                in_v,
                entry,
                region,
                def_blk,
                fns,
                env,
                assign_mask,
                assign_val,
                dfs,
                0,
            ) else {
                dfs.aborted = true;
                return;
            };
            phi_vals.push((V::Inst(pi), sv));
        }
        for (k, v) in phi_vals {
            env.insert(k, v);
        }

        // Evaluate body instructions of `cur_blk` starting at index 0.
        self.dfs_step_body(
            cur_blk,
            0,
            entry,
            region,
            boundary,
            def_blk,
            fns,
            env,
            assign_mask,
            assign_val,
            reached_atoms,
            expect_hit_only,
            dfs,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn dfs_step_body(
        &self,
        cur_blk: usize,
        start_idx: usize,
        entry: usize,
        region: &HashSet<usize>,
        boundary: &HashSet<usize>,
        def_blk: &[usize],
        fns: &FnIds,
        env: &mut HashMap<V, SymVal>,
        assign_mask: u32,
        assign_val: u32,
        reached_atoms: u32,
        expect_hit_only: bool,
        dfs: &mut DfsState,
    ) {
        if dfs.aborted {
            return;
        }
        let body = &self.blocks[cur_blk].body;
        for idx in start_idx..body.len() {
            let i = body[idx];
            match self.eval_inst_step(
                i,
                entry,
                region,
                def_blk,
                fns,
                env,
                assign_mask,
                assign_val,
                dfs,
                0,
            ) {
                Ok(sv) => {
                    env.insert(V::Inst(i), sv);
                }
                Err(Some(p)) => {
                    let Some(pid) = dfs.intern_pred(p) else {
                        return;
                    };
                    let bit = 1u32 << pid;
                    let mut env_t = env.clone();
                    self.dfs_step_body(
                        cur_blk,
                        idx,
                        entry,
                        region,
                        boundary,
                        def_blk,
                        fns,
                        &mut env_t,
                        assign_mask | bit,
                        assign_val | bit,
                        reached_atoms,
                        expect_hit_only,
                        dfs,
                    );
                    if dfs.aborted {
                        return;
                    }
                    self.dfs_step_body(
                        cur_blk,
                        idx,
                        entry,
                        region,
                        boundary,
                        def_blk,
                        fns,
                        env,
                        assign_mask | bit,
                        assign_val,
                        reached_atoms,
                        expect_hit_only,
                        dfs,
                    );
                    return;
                }
                Err(None) => {
                    dfs.aborted = true;
                    return;
                }
            }
        }
        match self.blocks[cur_blk].term {
            Some(Term::Br(next)) => {
                self.dfs_step_block(
                    cur_blk,
                    next,
                    entry,
                    region,
                    boundary,
                    def_blk,
                    fns,
                    env,
                    assign_mask,
                    assign_val,
                    reached_atoms,
                    expect_hit_only,
                    dfs,
                );
            }
            Some(Term::CondBr(c, t, f)) => {
                self.dfs_eval_cond_and_step(
                    cur_blk,
                    c,
                    t,
                    f,
                    entry,
                    region,
                    boundary,
                    def_blk,
                    fns,
                    env,
                    assign_mask,
                    assign_val,
                    reached_atoms,
                    expect_hit_only,
                    dfs,
                );
            }
            _ => {
                dfs.aborted = true;
            }
        }
    }

    fn emit_poly32(&mut self, blk: usize, p: &Poly32, cache: &mut HashMap<Poly32, V>) -> V {
        if let Some(&v) = cache.get(p) {
            return v;
        }
        if let Some(c) = p.as_const() {
            return self.i32(c);
        }
        let mut acc: Option<V> = None;
        for (vars, &coeff) in &p.terms {
            let mut term: Option<V> = None;
            for &var in vars {
                term = Some(match term {
                    None => var,
                    Some(prev) => self.bin(blk, Bin::Mul, prev, var),
                });
            }
            let term_v = match term {
                None => self.i32(coeff),
                Some(t) if coeff == 1 => t,
                Some(t) => {
                    let kc = self.i32(coeff);
                    self.bin(blk, Bin::Mul, t, kc)
                }
            };
            acc = Some(match acc {
                None => term_v,
                Some(prev) => self.bin(blk, Bin::Add, prev, term_v),
            });
        }
        let out = acc.unwrap_or_else(|| self.i32(0));
        cache.insert(p.clone(), out);
        out
    }

    fn emit_heap_idx(
        &mut self,
        blk: usize,
        expr: &HeapIdxExpr,
        poly_cache: &mut HashMap<Poly32, V>,
    ) -> V {
        match expr {
            HeapIdxExpr::External(v) => *v,
            HeapIdxExpr::ClampedShift {
                base,
                shift,
                lim,
                fallback,
            } => {
                let bv = self.emit_poly32(blk, base, poly_cache);
                let sh = self.i32(*shift);
                let raw = self.bin(blk, Bin::LShr, bv, sh);
                let kl = self.i32(*lim);
                let oob = self.cmp(blk, pred::IUGE, raw, kl);
                let kfb = self.i32(*fallback);
                self.select(blk, oob, kfb, raw)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_collapsed_chain(
        &mut self,
        entry: usize,
        idom: &[usize],
        region: &HashSet<usize>,
        boundary: &HashSet<usize>,
        preds: &[LeafPred],
        atoms: &[LoadAtom],
        atom_guards: &[(u32, u32)],
        miss_out: &ExitOutcome,
        hit_out: &ExitOutcome,
        miss_exit_blk: Option<usize>,
        hit_exit_blk: Option<usize>,
    ) -> bool {
        let pre_blk = self.new_block();
        let mut poly_cache: HashMap<Poly32, V> = HashMap::new();

        // Determine which predicates are referenced by any guard and emit them once in `pre_blk`.
        let used_preds: u32 = atom_guards.iter().fold(0u32, |a, &(m, _)| a | m);
        let mut pred_vals: Vec<Option<V>> = vec![None; preds.len()];
        for (pi, p) in preds.iter().enumerate() {
            if (used_preds & (1u32 << pi)) == 0 {
                continue;
            }
            let pv = match p {
                LeafPred::Cmp(cmp_pred, pa, pb) => {
                    let va = self.emit_poly32(pre_blk, pa, &mut poly_cache);
                    let vb = self.emit_poly32(pre_blk, pb, &mut poly_cache);
                    self.cmp(pre_blk, *cmp_pred, va, vb)
                }
                LeafPred::IsNeg(pa) => {
                    let va = self.emit_poly32(pre_blk, pa, &mut poly_cache);
                    let z = self.i32(0);
                    self.cmp(pre_blk, pred::SLT, va, z)
                }
            };
            pred_vals[pi] = Some(pv);
        }

        // Precompute shared heap indices once in `pre_blk`.
        let mut heap_cache: HashMap<HeapIdxExpr, V> = HashMap::new();
        for atom in atoms {
            if let HeapHandle::Created { heap_idx, .. } = &atom.handle
                && !heap_cache.contains_key(heap_idx)
            {
                let hv = self.emit_heap_idx(pre_blk, heap_idx, &mut poly_cache);
                heap_cache.insert(heap_idx.clone(), hv);
            }
        }

        // Create/identify concrete `hit_target` and `miss_target` blocks and update exit phis!
        let (hit_target, miss_target) = match (hit_out, miss_out) {
            (ExitOutcome::Dispatch { .. }, ExitOutcome::Dispatch { .. }) => {
                let (Some(hb), Some(mb)) = (hit_exit_blk, miss_exit_blk) else {
                    return false;
                };
                if let ExitOutcome::Dispatch { t, f, .. } = hit_out {
                    for &succ in &[*t, *f] {
                        for &pi in &self.blocks[succ].phis {
                            if let Op::Phi(pairs) = &mut self.insts[pi as usize].op {
                                pairs.retain(|&(_, p)| {
                                    p == hb
                                        || p == mb
                                        || !(region.contains(&p)
                                            || (boundary.contains(&p) && dominates(idom, entry, p)))
                                });
                            }
                        }
                    }
                }
                (hb, mb)
            }
            (
                ExitOutcome::Join {
                    target: ht,
                    phi_vals: hpv,
                },
                ExitOutcome::Join {
                    target: mt,
                    phi_vals: mpv,
                },
            ) if ht == mt => {
                let join = *ht;
                let hb = self.new_block();
                let mb = self.new_block();
                let mut h_vals = Vec::with_capacity(hpv.len());
                for pv in hpv {
                    let v = match pv {
                        ExitPhiVal::External(x) => *x,
                        ExitPhiVal::OrConst(x, c) => {
                            let kc = self.i32(*c);
                            self.bin(hb, Bin::Or, *x, kc)
                        }
                    };
                    h_vals.push(v);
                }
                self.blocks[hb].term = Some(Term::Br(join));

                let mut m_vals = Vec::with_capacity(mpv.len());
                for pv in mpv {
                    let v = match pv {
                        ExitPhiVal::External(x) => *x,
                        ExitPhiVal::OrConst(x, c) => {
                            let kc = self.i32(*c);
                            self.bin(mb, Bin::Or, *x, kc)
                        }
                    };
                    m_vals.push(v);
                }
                self.blocks[mb].term = Some(Term::Br(join));

                // Strip all old `region` predecessors from `join`'s phis and add `(hb, mb)`.
                let join_phis = self.blocks[join].phis.clone();
                for (idx, pi) in join_phis.into_iter().enumerate() {
                    if let Op::Phi(pairs) = &mut self.insts[pi as usize].op {
                        pairs.retain(|&(_, p)| !region.contains(&p));
                        pairs.push((h_vals[idx], hb));
                        pairs.push((m_vals[idx], mb));
                    }
                }
                (hb, mb)
            }
            _ => return false,
        };

        // Emit `K` sequential structured blocks: `check_0 -> load_0 -> check_1 -> ... -> miss_target`.
        let k = atoms.len();
        let mut check_blks = Vec::with_capacity(k + 1);
        for _ in 0..k {
            check_blks.push(self.new_block());
        }
        check_blks.push(miss_target);

        self.blocks[entry].term = Some(Term::Br(pre_blk));
        self.blocks[pre_blk].term = Some(Term::Br(check_blks[0]));

        let heap_fn = *self.func_ids.get("dx.op.createHandleFromHeap").unwrap();
        let ann_fn = *self.func_ids.get("dx.op.annotateHandle").unwrap();
        let op_218 = self.i32(218);
        let op_216 = self.i32(216);
        let t_i32 = self.int(32);
        let z_i32 = self.i32(0);

        for ai in 0..k {
            let chk = check_blks[ai];
            let next_chk = check_blks[ai + 1];
            let ld = self.new_block();
            let (req_mask, req_val) = atom_guards[ai];

            // Build conjunction of required literals in `chk`.
            let mut guard_v: Option<V> = None;
            for pi in 0..preds.len() {
                let bit = 1u32 << pi;
                if (req_mask & bit) == 0 {
                    continue;
                }
                let p_v = pred_vals[pi].unwrap();
                let lit = if (req_val & bit) != 0 {
                    p_v
                } else {
                    let t1 = self.bool(true);
                    self.bin(chk, Bin::Xor, p_v, t1)
                };
                guard_v = Some(match guard_v {
                    None => lit,
                    Some(prev) => self.bin(chk, Bin::And, prev, lit),
                });
            }
            match guard_v {
                Some(gv) => self.blocks[chk].term = Some(Term::CondBr(gv, ld, next_chk)),
                None => self.blocks[chk].term = Some(Term::Br(ld)),
            }

            // Emit load + waveReadLaneFirst + mask test in `ld`.
            let atom = &atoms[ai];
            let h_ann = match &atom.handle {
                HeapHandle::Existing(v) => *v,
                HeapHandle::Created {
                    heap_idx,
                    sampler_heap,
                    non_uniform,
                    props,
                } => {
                    let hidx_v = heap_cache[heap_idx];
                    let sh_v = self.bool(*sampler_heap);
                    let nu_v = self.bool(*non_uniform);
                    let h_raw = self.call(
                        ld,
                        V::Func(heap_fn),
                        vec![op_218, hidx_v, sh_v, nu_v],
                    );
                    self.call(ld, V::Func(ann_fn), vec![op_216, h_raw, *props])
                }
            };
            let mut ld_poly_cache = poly_cache.clone();
            let addr_v = self.emit_poly32(ld, &atom.addr, &mut ld_poly_cache);
            let raw_res = self.call(
                ld,
                V::Func(atom.load_fn),
                vec![atom.load_op, h_ann, addr_v, atom.load_undef],
            );
            let ext = self.extract(ld, raw_res, atom.extract_idx);
            let as_i32 = if self.type_of(ext) == t_i32 {
                ext
            } else {
                self.cast(ld, Cast::Bitcast, ext, t_i32)
            };
            let rfl = self.call(ld, V::Func(atom.rfl_fn), vec![atom.rfl_op, as_i32]);
            let km = self.i32(atom.mask);
            let masked = self.bin(ld, Bin::And, rfl, km);
            let cmp_p = if atom.hit_when_zero {
                pred::EQ
            } else {
                pred::NE
            };
            let is_hit = self.cmp(ld, cmp_p, masked, z_i32);
            self.blocks[ld].term = Some(Term::CondBr(is_hit, hit_target, next_chk));
        }

        // Disconnect all old `region` blocks so `drop_dead()` removes them completely.
        for &b in region {
            self.blocks[b].phis.clear();
            self.blocks[b].body.clear();
            self.blocks[b].term = Some(Term::Ret);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::Attr;
    use crate::emit::shader::Shader;

    #[test]
    fn poly32_canonicalizes_wrapping_algebra() {
        let a = Poly32::var(V::Inst(1));
        let b = Poly32::var(V::Inst(2));
        let c = Poly32::var(V::Inst(3));
        // (a + 1) * b + c  ==  b * a + b + c
        let lhs = a.add(&Poly32::constant(1)).mul(&b).unwrap().add(&c);
        let rhs = b.mul(&a).unwrap().add(&b).add(&c);
        assert_eq!(lhs, rhs);
        // x + (-x) == 0
        assert_eq!(a.sub(&a).as_const(), Some(0));
    }

    fn emit_guarded_voxel_load(
        s: &mut Shader,
        blk: usize,
        heap_idx: V,
        addr: V,
        hit_blk: usize,
        miss_blk: usize,
    ) {
        let i32t = s.t.i32;
        let iu = s.m.undef(i32t);
        let h = s.heap_handle(blk, heap_idx, false, false, (10, 0));
        let raw = s.op(
            blk,
            "bufferLoad.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            68,
            &[h, addr, iu],
        );
        let f = s.m.extract(blk, raw, 0);
        let bits = s.m.cast(blk, Cast::Bitcast, f, i32t);
        let rfl = s.op(blk, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[bits]);
        let mask = s.m.i32(0x2000_0000);
        let masked = s.m.bin(blk, Bin::And, rfl, mask);
        let zero = s.m.i32(0);
        let is_hit = s.m.cmp(blk, pred::EQ, masked, zero);
        s.m.terminate(blk, Term::CondBr(is_hit, hit_blk, miss_blk));
    }

    #[test]
    fn collapses_jump_threaded_dag_with_duplicated_loads() {
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let entry = s.entry;
        let (i32t, void) = (s.t.i32, s.t.void);
        let (k0, k4, k8, k12) = (s.m.i32(0), s.m.i32(4), s.m.i32(8), s.m.i32(12));
        let mask1 = s.m.i8(1);
        let iu = s.m.undef(i32t);
        let uav = s.root_uav_handle(0);

        let load_arg = |s: &mut Shader, off: V| -> V {
            let l = s.op(entry, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret, 139, &[uav, off, iu, mask1, k4]);
            s.m.extract(entry, l, 0)
        };
        let x = load_arg(&mut s, k0);
        let y = load_arg(&mut s, k4);
        let flags = load_arg(&mut s, k8);
        let hidx = load_arg(&mut s, k12);

        // Build a jump-threaded 2-predicate DAG:
        //   atom0 (addr = x) guarded by (x >= 0)
        //   atom1 (addr = x + y) guarded by (y >= 0), duplicated along BOTH:
        //     - branch `x < 0` -> check `y >= 0` -> ld1_a
        //     - branch `x >= 0` -> ld0 -> miss -> check `y >= 0` -> ld1_b
        //   Any hit -> flags | 8 -> join; all miss -> flags -> join.
        let p0 = s.m.cmp(entry, pred::SLT, x, k0); // true => x < 0 (skip atom0)
        let b_no_x = s.m.new_block();
        let b_ld0 = s.m.new_block();
        let b_after_ld0 = s.m.new_block();
        let b_ld1_a = s.m.new_block();
        let b_ld1_b = s.m.new_block();
        let b_hit = s.m.new_block();
        let b_join = s.m.new_block();

        s.m.terminate(entry, Term::CondBr(p0, b_no_x, b_ld0));

        // Branch x < 0: check y < 0
        let p1_a = s.m.cmp(b_no_x, pred::SLT, y, k0);
        s.m.terminate(b_no_x, Term::CondBr(p1_a, b_join, b_ld1_a));

        // Branch x >= 0: load atom0 at x
        emit_guarded_voxel_load(&mut s, b_ld0, hidx, x, b_hit, b_after_ld0);

        // After atom0 miss: check y < 0
        let p1_b = s.m.cmp(b_after_ld0, pred::SLT, y, k0);
        s.m.terminate(b_after_ld0, Term::CondBr(p1_b, b_join, b_ld1_b));

        // Duplicated atom1 (addr = x + y) in b_ld1_a and (addr = y + x) in b_ld1_b!
        let addr1_a = s.m.bin(b_ld1_a, Bin::Add, x, y);
        emit_guarded_voxel_load(&mut s, b_ld1_a, hidx, addr1_a, b_hit, b_join);

        let addr1_b = s.m.bin(b_ld1_b, Bin::Add, y, x);
        emit_guarded_voxel_load(&mut s, b_ld1_b, hidx, addr1_b, b_hit, b_join);

        // Hit block: flags | 8 -> join
        let hit_flags = s.m.bin(b_hit, Bin::Or, flags, k8);
        s.m.terminate(b_hit, Term::Br(b_join));

        // Join phi (5 predecessors!) -> store -> ret
        let out_phi = s.m.phi(b_join, i32t);
        s.m.set_phi(
            out_phi,
            vec![
                (flags, b_no_x),
                (flags, b_after_ld0),
                (flags, b_ld1_a),
                (flags, b_ld1_b),
                (hit_flags, b_hit),
            ],
        );
        let k16 = s.m.i32(16);
        s.op(b_join, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, k16, iu, out_phi, iu, iu, iu, mask1, k4]);
        s.m.terminate(b_join, Term::Ret);

        let changed = s.m.collapse_pure_any_load_dags_min(4, 4);
        assert!(changed, "jump-threaded 2-atom DAG must collapse");

        // Count live bufferLoad.f32 calls across reachable blocks (must drop from 3 to 2!).
        let tree = s.m.dominator_tree();
        let live_loads: usize = tree
            .order
            .iter()
            .map(|&b| {
                s.m.blocks[b]
                    .body
                    .iter()
                    .filter(|&&id| {
                        matches!(&s.m.insts[id as usize].op, Op::Call(f, _)
                            if s.m.funcs[*f as usize].name == "dx.op.bufferLoad.f32")
                    })
                    .count()
            })
            .sum();
        assert_eq!(live_loads, 2, "3 jump-threaded loads must deduplicate to 2 unique load atoms");
        if let Op::Phi(pairs) = &s.m.insts[match out_phi { V::Inst(i) => i as usize, _ => unreachable!() }].op {
            assert_eq!(pairs.len(), 2, "join phi must collapse from 5 preds to 2 (hit + miss)");
        } else {
            panic!("expected join phi");
        }
    }

    #[test]
    fn rejects_non_cube_xor_reachability_dag() {
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let entry = s.entry;
        let (i32t, void) = (s.t.i32, s.t.void);
        let (k0, k4, k8, k12) = (s.m.i32(0), s.m.i32(4), s.m.i32(8), s.m.i32(12));
        let mask1 = s.m.i8(1);
        let iu = s.m.undef(i32t);
        let uav = s.root_uav_handle(0);

        let load_arg = |s: &mut Shader, off: V| -> V {
            let l = s.op(entry, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret, 139, &[uav, off, iu, mask1, k4]);
            s.m.extract(entry, l, 0)
        };
        let x = load_arg(&mut s, k0);
        let y = load_arg(&mut s, k4);
        let flags = load_arg(&mut s, k8);
        let hidx = load_arg(&mut s, k12);

        // atom0 (addr = x) is reached iff `(x < 0) XOR (y < 0)` — NOT a single conjunction cube!
        let p0 = s.m.cmp(entry, pred::SLT, x, k0);
        let b_t = s.m.new_block();
        let b_f = s.m.new_block();
        let b_ld_a = s.m.new_block();
        let b_ld_b = s.m.new_block();
        let b_hit = s.m.new_block();
        let b_join = s.m.new_block();

        s.m.terminate(entry, Term::CondBr(p0, b_t, b_f));
        let p1_t = s.m.cmp(b_t, pred::SLT, y, k0);
        s.m.terminate(b_t, Term::CondBr(p1_t, b_join, b_ld_a)); // p0=1, p1=0 -> load
        let p1_f = s.m.cmp(b_f, pred::SLT, y, k0);
        s.m.terminate(b_f, Term::CondBr(p1_f, b_ld_b, b_join)); // p0=0, p1=1 -> load

        emit_guarded_voxel_load(&mut s, b_ld_a, hidx, x, b_hit, b_join);
        emit_guarded_voxel_load(&mut s, b_ld_b, hidx, x, b_hit, b_join);

        let hit_flags = s.m.bin(b_hit, Bin::Or, flags, k8);
        s.m.terminate(b_hit, Term::Br(b_join));

        let out_phi = s.m.phi(b_join, i32t);
        s.m.set_phi(
            out_phi,
            vec![
                (flags, b_t),
                (flags, b_f),
                (flags, b_ld_a),
                (flags, b_ld_b),
                (hit_flags, b_hit),
            ],
        );
        let k16 = s.m.i32(16);
        s.op(b_join, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, k16, iu, out_phi, iu, iu, iu, mask1, k4]);
        s.m.terminate(b_join, Term::Ret);

        let changed = s.m.collapse_pure_any_load_dags_min(4, 4);
        assert!(!changed, "XOR reachability cannot be expressed as a single conjunction cube and MUST be rejected");
    }
}

